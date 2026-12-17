#!/usr/bin/env python3
"""Zero-update 32-image selection-gradient diagnostic with unchanged hard forward values."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy
from tools.c_selection_gradient_probe import (
    SelectionGradientProbeContext, prepare_fixed_final_loss, fixed_final_loss, dynamic_final_loss,
)
from tools.diagnose_c_shared_training import prepare_sample
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext, check_repeat
from tools.diagnose_c_coarse_geometry_transfer import coverage_masks, transition_counts
from tools.evaluate_c_native_class_ranking import check_source
from tools.evaluate_c_reranking_strength import build_model, write_json
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state
from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

METHOD = 'cutoff_same_class_geometry_pair_hard_forward_score_only_gradient_diagnostic'
EPSILON = .001
LOSS_KEYS = ('loss_vfl', 'loss_bbox', 'loss_giou', 'total')
BRANCHES = ('content', 'reference', 'evidence')


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu(item) for item in value)
    return value


def scalar_losses(losses):
    result = {key: float(losses[key].detach()) for key in LOSS_KEYS}
    if not bool(torch.isfinite(torch.tensor(list(result.values()))).all()):
        raise RuntimeError('Nonfinite final diagnostic loss')
    return result


def difference(first, second):
    return {key: first[key]-second[key] for key in LOSS_KEYS}


def final_record(output):
    logits = output['pred_logits'][0]
    return dict(pred_logits=logits.detach().cpu(), pred_boxes=output['pred_boxes'][0].detach().cpu(),
                top300_indices=logits.sigmoid().flatten().topk(300).indices.detach().cpu())


def exact_predictions(first, second, label):
    for key in ('pred_logits', 'pred_boxes'):
        if not torch.equal(first[key], second[key]):
            raise RuntimeError(f'{label}: {key} changed')


def direction_statistics(predicted, observed):
    """Compare signed loss changes against constant-direction baselines on the same images."""
    x, y = torch.tensor(predicted, dtype=torch.float64), torch.tensor(observed, dtype=torch.float64)
    if x.shape != y.shape or not bool(torch.isfinite(x).all() & torch.isfinite(y).all()):
        raise ValueError('Expected equal-length finite directional observations')
    negative, positive = y < 0, y > 0
    valid = negative | positive
    count = int(valid.sum())
    norm = float(x.norm()*y.norm())
    centered_x, centered_y = x-x.mean() if x.numel() else x, y-y.mean() if y.numel() else y
    centered_norm = float(centered_x.norm()*centered_y.norm())
    improving_recall = float((x[negative] < 0).double().mean()) if bool(negative.any()) else None
    worsening_recall = float((x[positive] > 0).double().mean()) if bool(positive.any()) else None
    return dict(count=len(x), nonzero_observation_count=count,
        observed_improvement=int(negative.sum()), observed_worsening=int(positive.sum()),
        observed_zero=int((y == 0).sum()), predicted_improvement=int((x < 0).sum()),
        predicted_worsening=int((x > 0).sum()), predicted_zero=int((x == 0).sum()),
        cosine_similarity=float(torch.dot(x, y))/norm if norm > 0 else None,
        pearson_correlation=float(torch.dot(centered_x, centered_y))/centered_norm if centered_norm > 0 else None,
        sign_agreement_nonzero_observation=float((x[valid].sign() == y[valid].sign()).double().mean()) if count else None,
        always_predict_improvement_accuracy=int(negative.sum())/count if count else None,
        always_predict_worsening_accuracy=int(positive.sum())/count if count else None,
        majority_direction_accuracy=max(int(negative.sum()), int(positive.sum()))/count if count else None,
        improvement_direction_recall=improving_recall, worsening_direction_recall=worsening_recall,
        balanced_direction_accuracy=(improving_recall+worsening_recall)/2
            if improving_recall is not None and worsening_recall is not None else None)


class QPassAudit:
    """Observe the existing evidence-cache and sampler consumers without adding a model branch."""
    def __init__(self, model):
        self.model, self.handles = model, []
        self.reset()

    def reset(self):
        self.frontend_calls = self.sampler_calls = self.first_layer_calls = 0
        self.evidence_requires_grad = False

    def frontend(self, _module, _args, output):
        self.frontend_calls += 1
        expected = output['pool']['selected_boundary_evidence'].flatten(2)
        cached = self.model.boundary_content._evidence
        if cached is None or not torch.equal(cached, expected) or cached.requires_grad != expected.requires_grad:
            raise RuntimeError('Q cache must consume the actual selected evidence without an extra detach')
        self.evidence_requires_grad = expected.requires_grad

    def sampler(self, _module, args):
        self.sampler_calls += 1
        if not torch.equal(args[0].flatten(2), self.model.boundary_content._evidence):
            raise RuntimeError('Original sampler and content Q must read the same selected evidence')

    def first_layer(self, _module, _args, _output):
        self.first_layer_calls += 1
        stats = self.model.boundary_content.last_stats
        if not stats['enabled'] or stats['dn_queries'] != 0 or not stats['dn_exact']:
            raise RuntimeError('Expected original Q on300 ordinary queries and unchanged DN behavior')

    def report(self):
        if (self.frontend_calls, self.sampler_calls, self.first_layer_calls) != (1, 1, 1):
            raise RuntimeError('Expected one C/Q cache/sampler/first-layer execution per pass')
        return dict(frontend_calls=1, sampler_calls=1, first_layer_calls=1,
                    q_cache_values_exact=True, q_cache_preserves_requires_grad=True,
                    q_evidence_requires_grad=self.evidence_requires_grad)

    def __enter__(self):
        self.handles = [self.model.frontend.register_forward_hook(self.frontend),
            self.model.first_sampling_head.register_forward_pre_hook(self.sampler),
            self.model.decoder.decoder.layers[0].register_forward_hook(self.first_layer)]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def forward_pass(model, images, audit, *, gradients=False):
    audit.reset()
    with torch.set_grad_enabled(gradients), torch.autocast(device_type='cuda', enabled=False), \
            wide_training_context(model, checkpoint_encoding=False) as execution:
        output = model(images)
        if output['pred_boxes'].shape != (1, 300, 4):
            raise RuntimeError('Expected exactly300 query predictions for one fixed training image')
        report = dict(g5=validate_cache_counts(execution.report()), q=audit.report())
    return output, report


def gradient_record(losses, context):
    inputs = [context.score_leaves, context.alpha, *[context.branch_alphas[key] for key in BRANCHES]]
    result = {}
    for position, key in enumerate(LOSS_KEYS):
        grads = torch.autograd.grad(losses[key], inputs, retain_graph=position+1 < len(LOSS_KEYS), allow_unused=True)
        values = [torch.zeros_like(value) if grad is None else grad.detach()
                  for value, grad in zip(inputs, grads)]
        if any(not bool(torch.isfinite(value).all()) for value in values):
            raise RuntimeError('Nonfinite score/tuple gradient')
        if context.score_leaves.shape != (1, 2) or context.alpha.numel() != 1:
            raise RuntimeError('Expected exactly one GT-free candidate pair for this image')
        branch = {name: float(value.sum()) for name, value in zip(BRANCHES, values[2:])}
        total = float(values[1].sum())
        if not torch.allclose(values[1].sum(), sum(value.sum() for value in values[2:]), atol=1e-6, rtol=1e-5):
            raise RuntimeError('Tuple branch contributions do not sum to the shared-alpha derivative')
        score = values[0][0]
        result[key] = dict(dloss_dscore_out=float(score[0]), dloss_dscore_in=float(score[1]),
            proposed_descent_score_gap_change=float(score[0]-score[1]),
            dloss_dalpha=total, branch_dloss_dalpha=branch,
            unused_inputs=[name for name, grad in zip(('score_leaves', 'alpha', *BRANCHES), grads) if grad is None])
    return result


def coverage_summary(base, swap, target, small):
    gt_xyxy = box_cxcywh_to_xyxy(target['boxes']).cpu()
    labels = target['labels'].cpu()
    cases = {name: coverage_masks(value['pred_boxes'], value['pred_logits'], gt_xyxy, labels,
                                 top_indices=value['top300_indices'])
             for name, value in (('baseline', base), ('swap', swap))}
    result = {}
    for size, subset in (('all', torch.ones_like(small, dtype=torch.bool)), ('small', small.bool())):
        result[size] = {}
        for kind in cases['baseline']:
            result[size][kind] = {}
            for threshold in cases['baseline'][kind]:
                row = transition_counts(cases['baseline'][kind][threshold], cases['swap'][kind][threshold], subset)
                row.pop('old_final_already_covered_fraction')
                result[size][kind][threshold] = row
    return result


def add_counts(first, second):
    return {key: add_counts(first.get(key, {}), value) if isinstance(value, dict)
            else first.get(key, 0)+value for key, value in second.items()}


def summarize(records):
    valid = [row for row in records.values() if row['pair_available']]
    directions = {}
    for key in LOSS_KEYS:
        predicted = [row['gradients'][key]['dloss_dalpha'] for row in valid]
        directions[key] = {name: direction_statistics(predicted, [row[field][key] for row in valid])
            for name, field in (('autograd_vs_numeric_fixed_fd', 'finite_difference_directional'),
                                ('autograd_vs_fixed_endpoint', 'endpoint_fixed_delta'),
                                ('autograd_vs_dynamic_endpoint', 'endpoint_dynamic_delta'))}
    coverage = {}
    for row in valid:
        coverage = add_counts(coverage, row['coverage'])
    return dict(images=len(records), pairs=len(valid), no_pair_images=len(records)-len(valid),
        direction_statistics=directions, coverage=coverage,
        sign_convention='Positive alpha moves the cutoff slot toward the entrant; negative loss derivative/change '
            'predicts/favors the entrant. Majority baselines share the same nonzero-observation denominator. '
            'Zero predictions count as wrong against nonzero observations; single-class balanced accuracy is null.',
        intentional_stop_gradient='Existing decoder/G5 geometry detach makes actual whole-forward finite '
            'differences different from the autograd surrogate; no equality assertion or detach change.')


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    criterion = cfg.criterion.to(device).eval()
    check_source(model, criterion, metadata)
    if criterion.boxes_weight_format is not None or criterion.alpha != .75 or criterion.gamma != 2.:
        raise ValueError('Final-loss diagnostic requires boxes_weight_format=None and VFL alpha.75/gamma2')
    frozen = snapshot_frozen_state(model)
    model.to(device).eval()
    for key in ('img_folder', 'ann_file'):
        cfg.yaml_cfg['val_dataloader']['dataset'][key] = cfg.yaml_cfg['train_dataloader']['dataset'][key]
    dataset = cfg.val_dataloader.dataset
    chosen = random.Random(0).sample(range(len(dataset)), 32)
    records, start = {}, time.monotonic()
    with QPassAudit(model) as audit:
        for index in chosen[rank::8]:
            images, target, small = prepare_sample(dataset, index, device)
            image_id, normalizer = int(target['image_id']), max(len(target['labels']), 1)
            execution = {}
            with SelectionGradientProbeContext(model) as context:
                context.mode = 'off'
                baseline, execution['baseline'] = forward_pass(model, images, audit)
                original_pool, original_evidence = dict(context.original_pool), context.raw_evidence
                pairs, override = cpu(context.pairs), context.selected_override.detach().clone()
                with torch.no_grad():
                    dynamic_base, indices = dynamic_final_loss(baseline, [target], criterion, normalizer)
                    fixed = prepare_fixed_final_loss(baseline, [target], indices, normalizer,
                                                     alpha=criterion.alpha, gamma=criterion.gamma)
                    fixed_base = fixed_final_loss(baseline, fixed)
                for key in LOSS_KEYS:
                    if not torch.allclose(fixed_base[key], dynamic_base[key], atol=1e-6, rtol=1e-5):
                        raise RuntimeError(f'Fixed baseline loss differs from native final loss: {key}')
                row = dict(image_id=image_id, dataset_index=index, pair_available=bool(len(pairs['batch_indices'])),
                    pairs=pairs, target=cpu(target), small=small.cpu(),
                    pool={key: cpu(original_pool[key]) for key in
                          ('ids', 'boxes', 'base_logits', 'logits', 'selected_local', 'selection_scores')},
                    fixed_matching=cpu(indices), baseline_dynamic_loss=scalar_losses(dynamic_base),
                    baseline_fixed_loss=scalar_losses(fixed_base), final=dict(baseline=final_record(baseline)))
                if not row['pair_available']:
                    row['execution'] = execution
                    records[image_id] = row
                    continue
                context.mode = 'bridge'
                bridged, execution['bridge'] = forward_pass(model, images, audit, gradients=True)
                check_repeat(context, original_pool, original_evidence)
                exact_predictions(bridged, baseline, 'Zero-forward bridge')
                loss = fixed_final_loss(bridged, fixed)
                row['gradients'] = gradient_record(loss, context)
                row['bridge_fixed_loss'] = scalar_losses(loss)
                row['branch_endpoint_delta_norms'] = {key: float(context.directions[key].norm()) for key in BRANCHES}
                numeric_losses = {}
                for name, alpha in (('minus', -EPSILON), ('plus', EPSILON), ('endpoint', 1.)):
                    context.mode, context.numeric_alpha = 'numeric', alpha
                    numeric, execution[name] = forward_pass(model, images, audit)
                    check_repeat(context, original_pool, original_evidence)
                    with torch.no_grad():
                        numeric_losses[name] = scalar_losses(fixed_final_loss(numeric, fixed))
                    if name == 'endpoint':
                        endpoint = {key: value.detach() for key, value in numeric.items()
                                    if key in ('pred_logits', 'pred_boxes')}
                row['numeric_fixed_losses'] = numeric_losses
                row['finite_difference_directional'] = {
                    key: (numeric_losses['plus'][key]-numeric_losses['minus'][key])/(2*EPSILON) for key in LOSS_KEYS}
                row['endpoint_fixed_delta'] = difference(numeric_losses['endpoint'], row['baseline_fixed_loss'])
            # The original swap context runs independently, after removing all bridge hooks.
            with QualifiedSwapContext(model) as actual_swap:
                actual_swap.selected_override = override
                swapped, execution['actual_swap'] = forward_pass(model, images, audit)
                check_repeat(actual_swap, original_pool, original_evidence)
                exact_predictions(swapped, endpoint, 'Numeric alpha1 versus original actual selection swap')
                with torch.no_grad():
                    swap_loss, swap_indices = dynamic_final_loss(swapped, [target], criterion, normalizer)
                row['swap_dynamic_loss'] = scalar_losses(swap_loss)
                row['endpoint_dynamic_delta'] = difference(row['swap_dynamic_loss'], row['baseline_dynamic_loss'])
                row['dynamic_swap_matching'] = cpu(swap_indices)
                row['final']['swap'] = final_record(swapped)
                row['selected_swap'] = override[0].cpu()
            row.update(coverage=coverage_summary(row['final']['baseline'], row['final']['swap'], target, small),
                execution=execution, original_pool_and_evidence_exact=True,
                bridge_predictions_exact=True, numeric_endpoint_actual_swap_exact=True)
            records[image_id] = row
            if any(parameter.grad is not None or parameter.requires_grad for parameter in model.parameters()):
                raise RuntimeError('Zero-update probe must not accumulate or enable any model parameter gradient')
            if rank == 0:
                print(json.dumps(dict(image_id=image_id, pair=True,
                    autograd_total=row['gradients']['total']['dloss_dalpha'],
                    finite_difference_total=row['finite_difference_directional']['total'],
                    dynamic_endpoint_total=row['endpoint_dynamic_delta']['total'])), flush=True)
    check_frozen_state(model, frozen)
    if any(parameter.grad is not None or parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError('Original model gradient/freeze invariant failed')
    shards = [None] * 8 if rank == 0 else None
    torch.distributed.gather_object(records, object_gather_list=shards, dst=0)
    if rank == 0:
        combined = {}
        for shard in shards:
            if combined.keys() & shard.keys():
                raise RuntimeError('Training image identities overlap between ranks')
            combined.update(shard)
        if len(combined) != 32 or set(row['dataset_index'] for row in combined.values()) != set(chosen):
            raise RuntimeError('Expected exactly the fixed32 seed0 training images, without replacement samples')
        metadata.update(method=METHOD, source_entry=str(Path(__file__).resolve()),
            helper=str(ROOT/'tools/c_selection_gradient_probe.py'), updates=0, images=32, seed=0,
            dataset_indices=chosen, dataset='training annotations through original fixed640 validation transforms',
            dtype='float32', autocast=False, original_parameters_and_buffers_frozen=True,
            epsilon=EPSILON, proposal='GT-free cutoff rank300 versus highest coarse-IoU unselected same-C-class candidate',
            gradients='independent score leaves and three tuple paths; no model parameter gradients',
            loss_scope='final VFL1/L1=5/GIoU=2 only, not complete auxiliary/DN criterion',
            finite_difference_targets='baseline final Hungarian, quality and focal weights frozen',
            dynamic_endpoint_targets='recomputed final Hungarian and native final three losses',
            geometry_stop_gradients_preserved=True, no_parameter_update=True, ap_evaluated=False)
        summary = summarize(combined)
        report = dict(passed=True, initialization=metadata, images=32, updates=0, summary=summary,
            frozen_state_exact=True, original_pool_and_evidence_exact=True,
            bridge_hard_forward_exact=True, numeric_alpha1_actual_selection_swap_exact=True,
            per_image=[{key: value for key, value in row.items()
                if key not in ('target', 'small', 'pool', 'pairs', 'fixed_matching', 'dynamic_swap_matching',
                               'final', 'selected_swap')} for row in combined.values()],
            elapsed_seconds=time.monotonic()-start,
            interpretation='Training-image causal/gradient diagnostic only, not AP or a trained selector. '
                'Actual finite differences include intentionally detached decoder/G5 geometric effects; '
                'agreement is measured rather than asserted. Majority-direction accuracy alone is not evidence of usefulness.')
        torch.save(dict(initialization=metadata, images=combined), args.output/'records.pt')
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, images=32, pairs=summary['pairs'],
            total_direction_statistics=summary['direction_statistics']['total'])), flush=True)
    torch.distributed.barrier()
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
