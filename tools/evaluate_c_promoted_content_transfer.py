#!/usr/bin/env python3
"""Fixed alpha-one transfer only to C-promoted queries absent from same-pool base Top300."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_promoted_content_transfer import CPromotedContentTransfer
from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.evaluate_c_native_class_ranking import check_source, normalized_targets
from tools.evaluate_c_reranking_strength import build_model, RecordingLoader, write_json
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state

METHOD = 'fixed_alpha1_c_promoted_only_score_feature_to_query_content'
MODES = ('off', 'on')
POOL_FIELDS = ('ids', 'boxes', 'base_logits', 'logits', 'selected_local', 'selection_scores')
STAT_FIELDS = ('selected_delta_memory_l2_ratio', 'selected_delta_memory_cosine',
               'selected_original_transferred_content_cosine')


def check_content_only(context, output):
    """The frontend hook must replace only content, preserving references and all evidence objects."""
    original = context.original_output
    if original.keys() != output.keys():
        raise RuntimeError('Content transfer must retain all original frontend fields')
    for name in original:
        if name != 'content' and output[name] is not original[name]:
            raise RuntimeError(f'Content transfer changed original frontend field: {name}')
    if output['content'].requires_grad or output['boxes_unact'].requires_grad:
        raise RuntimeError('Content and reference detach interfaces must be preserved')
    if not torch.equal(output['content'], context.new_content):
        raise RuntimeError('Actual frontend content differs from the declared transfer')
    if not context.enabled and output is not original:
        raise RuntimeError('OFF must return the unchanged original frontend output')
    pool = output['pool']
    base_selected = pool['base_logits'].amax(-1).argsort(dim=1, descending=True, stable=True)[:, :300]
    promoted = ~(pool['selected_local'][..., None] == base_selected[:, None, :]).any(-1)
    if (not torch.equal(context.base_selected, base_selected)
            or not torch.equal(context.promoted_mask, promoted)):
        raise RuntimeError('Promoted gate must mean selected by C but absent from same-pool base Top300')
    actual_gate = promoted if context.enabled else torch.zeros_like(promoted)
    if not torch.equal(output['content'][~actual_gate], original['content'][~actual_gate]):
        raise RuntimeError('Content of every nongated query must remain exactly native memory')



def verify_off_reference(records, reference):
    """Reuse the original full-validation candidate/GT correspondence; never rematch final outputs."""
    if records.keys() != reference.keys():
        raise RuntimeError('Original reference image identities differ')
    for image_id, row in records.items():
        old = reference[image_id]
        checks = [(f'pool.{key}', row['pool'][key], old['pool'][key])
                  for key in ('ids', 'boxes', 'base_logits', 'logits')]
        checks += [(key, row[key], old[key]) for key in
                   ('matched_pool_local', 'matched_gt', 'gt_labels', 'gt_boxes')]
        checks += [(f'off.{key}', row['modes']['off'][key], old['modes']['original'][key])
                   for key in ('selected_local', 'selected_ids', 'pred_logits', 'pred_boxes')]
        for name, actual, expected in checks:
            if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                raise RuntimeError(f'Original cache mismatch: image={image_id}, field={name}')
    return True


class ContentRecorder:
    def __init__(self, model, criterion, context, rank):
        self.model, self.criterion, self.context, self.rank = model, criterion, context, rank
        self.records, self.handles = {}, []
        self.targets = self.mode = self.image_size = None
        self.batch_index = -1
        self.padding = []
        self.padding_counts = {}

    def begin(self, mode):
        self.mode, self.batch_index = mode, -1
        self.padding_counts[mode] = 0

    def capture_input(self, _module, inputs):
        self.batch_index += 1
        self.image_size = tuple(inputs[0].shape[-2:])
        if self.image_size != (640, 640) or self.targets is None:
            raise RuntimeError('Expected fixed640 validation and aligned targets')
        self.padding = distributed_padding_mask(self.rank, self.batch_index, 4, 8, 548, len(self.targets))
        self.padding_counts[self.mode] += sum(self.padding)

    def capture_pool(self, _module, _inputs, output):
        check_content_only(self.context, output)
        pool = output['pool']
        if (pool['logits'].shape[1:] != (1200, 10) or pool['selected_local'].shape[1:] != (300,)
                or pool['selected_boundary_evidence'].shape[1:] != (300, 4, 3, 32)):
            raise RuntimeError('Expected original C pool1200, query300 and Q boundary evidence384')
        scores = pool['logits'].amax(-1)
        if (not torch.equal(pool['selection_scores'], scores)
                or not torch.equal(pool['selected_local'], scores.argsort(dim=1, descending=True, stable=True)[:, :300])):
            raise RuntimeError('Original C maximum-class scoring and query selection must remain intact')
        targets = normalized_targets(self.targets, self.image_size, scores.device)
        matching = (self.criterion.matcher(dict(pred_logits=pool['logits'], pred_boxes=pool['boxes']),
                                           targets)['indices'] if self.mode == 'off' else None)
        for i, target in enumerate(self.targets):
            if self.padding[i]:
                continue
            image_id = int(target['image_id'])
            current = {name: pool[name][i].detach().cpu() for name in POOL_FIELDS}
            if self.mode == 'off':
                if image_id in self.records:
                    raise RuntimeError('Real validation images must be unique per rank')
                source, destination = (value.detach().cpu() for value in matching[i])
                self.records[image_id] = dict(pool=current, matched_pool_local=source,
                    matched_gt=destination, gt_labels=targets[i]['labels'].cpu(),
                    gt_boxes=targets[i]['boxes'].cpu(), modes={})
            row = self.records[image_id]
            if (any(not torch.equal(value, row['pool'][name]) for name, value in current.items())
                    or not torch.equal(targets[i]['labels'].cpu(), row['gt_labels'])
                    or not torch.equal(targets[i]['boxes'].cpu(), row['gt_boxes'])):
                raise RuntimeError('Content transfer changed original pool, selection or GT inputs')
            local = current['selected_local']
            promoted = self.context.promoted_mask[i].detach().cpu()
            base_selected = self.context.base_selected[i].detach().cpu()
            if self.mode == 'on' and (not torch.equal(promoted, row['modes']['off']['promoted_mask'])
                    or not torch.equal(base_selected, row['modes']['off']['base_selected'])):
                raise RuntimeError('Content intervention must not change the GT-free promotion gate')
            actual_gate = promoted if self.context.enabled else torch.zeros_like(promoted)
            row['modes'][self.mode] = dict(selected_local=local, selected_ids=current['ids'][local],
                base_selected=base_selected, promoted_mask=promoted, promoted_count=int(promoted.sum()),
                actual_gate_mask=actual_gate, actual_gate_count=int(actual_gate.sum()), nongated_content_exact=True,
                content_stats={name: float(self.context.last_stats[name][i]) for name in STAT_FIELDS},
                score_feature_max_abs_error=self.context.last_stats['score_feature_max_abs_error'])

    def capture_final(self, _module, _inputs, output):
        if output['pred_boxes'].shape[1:] != (300, 4):
            raise RuntimeError('Final predictions must retain all 300 queries')
        for i, target in enumerate(self.targets):
            if self.padding[i]:
                continue
            row = self.records[int(target['image_id'])]['modes'][self.mode]
            row.update({name: output[name][i].detach().cpu() for name in ('pred_logits', 'pred_boxes')})
            # Preserve native per-image device topk, including its tie behavior.
            row['top300_indices'] = output['pred_logits'][i].sigmoid().flatten().topk(300).indices.cpu()

    def __enter__(self):
        self.handles = [self.model.register_forward_pre_hook(self.capture_input),
                        self.model.frontend.register_forward_hook(self.capture_pool),
                        self.model.register_forward_hook(self.capture_final)]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.targets = None


def summarize_content(records):
    summary = {}
    for field in STAT_FIELDS:
        values = torch.tensor([row['modes']['on']['content_stats'][field] for row in records.values()],
                              dtype=torch.float64)
        summary[field] = dict(mean=float(values.mean()), min=float(values.min()), max=float(values.max()))
    summary['score_feature_max_abs_error'] = max(row['modes'][mode]['score_feature_max_abs_error']
        for row in records.values() for mode in MODES)
    summary['statistic_definition'] = ('Inherited norm/cosine statistics use the complete unmasked selected300 delta. '
        'The memory-versus-memory+delta cosine describes hypothetical transfer to all300, not the actual promoted-only output. '
        'Actual intervention scope is reported separately by the exact promotion masks and gate counts.')
    summary['promoted_gate'] = dict(
        selected_query_occurrences=len(records)*300,
        promoted_query_occurrences=sum(row['modes']['on']['promoted_count'] for row in records.values()),
        images_with_promoted_queries=sum(row['modes']['on']['promoted_count'] > 0 for row in records.values()),
        mean_promoted_per_image=sum(row['modes']['on']['promoted_count'] for row in records.values())/len(records),
        max_promoted_per_image=max(row['modes']['on']['promoted_count'] for row in records.values()),
        actual_gate_counts={mode:sum(row['modes'][mode]['actual_gate_count'] for row in records.values()) for mode in MODES},
        nongated_content_exact=True)
    return summary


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
    frozen = snapshot_frozen_state(model)
    model.to(device).eval()
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    results, start = {}, time.monotonic()
    with CPromotedContentTransfer(model) as context, ContentRecorder(model, criterion, context, rank) as recorder:
        try:
            for mode in MODES:
                recorder.begin(mode)
                context.enabled = mode == 'on'
                loader.generator = torch.Generator().manual_seed(100000+rank)
                result = evaluate_model(cfg, model, criterion, RecordingLoader(loader, recorder), device, 85)
                result.update(content_transfer_enabled=context.enabled, alpha=1 if context.enabled else 0, gate='C selected but absent from same-pool base Top300')
                if mode == 'off' and result['metrics12'] != metadata['expected_metrics']:
                    raise RuntimeError('OFF must exactly reproduce all twelve original EMA metrics')
                check_frozen_state(model, frozen)
                results[mode] = result
        finally:
            context.enabled = False
        shards = [None] * 8 if rank == 0 else None
        torch.distributed.gather_object(dict(records=recorder.records, padding=recorder.padding_counts),
                                        object_gather_list=shards, dst=0)
    check_frozen_state(model, frozen)
    if rank == 0:
        records, padding = {}, {mode: 0 for mode in MODES}
        for shard in shards:
            if records.keys() & shard['records'].keys():
                raise RuntimeError('Real image identities overlap after explicit padding exclusion')
            records.update(shard['records'])
            for mode in MODES:
                padding[mode] += shard['padding'][mode]
        if len(records) != 548 or padding != dict(off=4, on=4):
            raise RuntimeError('Expected548 real images and four excluded sampler entries per mode')
        baseline = torch.load(args.baseline_cache, map_location='cpu', weights_only=False)
        if (baseline['initialization']['epoch'] != 85
                or baseline['initialization']['expected_metrics'] != metadata['expected_metrics']):
            raise RuntimeError('Expected the original epoch86 EMA baseline cache')
        verify_off_reference(records, baseline['images'])
        metadata.update(method=METHOD, source_entry=str(Path(__file__).resolve()),
            context_module=str(ROOT/'tools/c_promoted_content_transfer.py'), alpha_on=1,
            alpha_sweep=False, training_updates=0, additional_parameters=0, additional_image_sampling=False,
            reference=str(args.reference.resolve()), baseline_cache=str(args.baseline_cache.resolve()),
            seed=0, dtype='float32', frozen_parameters_and_bn_exact=True,
            score_feature_reconstruction_tolerance=dict(atol=1e-5, rtol=1e-5),
            content_formula='promoted: gather(memory+boundary_delta, selected).detach(); all other queries: original gathered memory exactly',
            gate='selected by original C but absent from same-pool base_logits max Top300',
            gate_uses_gt=False, gate_alpha=1, nongated_content_exact=True,
            score_reference_q_evidence_unchanged=True, original_q_and_six_wide_g5=True, ddf=False,
            matcher='Original C pool logits/boxes Hungarian computed in OFF, fixed for ON; no final rematching',
            interpretation='Promoted-only content-initialization compatibility counterfactual, not pure C ranking gain. '
                'The original Q sampling/content refinement and six G5 layers still run. '
                'The diagnostic score-feature identity check adds one linear calculation but no image sampling; '
                'this run does not measure inference latency. Inherited delta norm/cosine statistics refer to all300 unmasked deltas, not actual gated content changes.')
        comparison = dict(direction='ON minus OFF, percentage points',
            delta_points=[100*(a-b) for a, b in zip(results['on']['metrics12'], results['off']['metrics12'])])
        report = dict(passed=True, initialization=metadata, cases=results, comparison=comparison,
            images=548, padding_excluded=padding, original_metrics12_exact=True,
            baseline548_off_predictions_exact=True, fixed_pool_matching_exact=True,
            original_pool_and_selection_exact=True, only_content_frontend_field_replaced=True, only_promoted_query_content_changed=True, nongated_content_exact=True,
            original_reference_and_q_evidence_objects_preserved=True, content_and_reference_detached=True,
            frozen_state_exact=True, context_closed=True, content_statistics=summarize_content(records),
            elapsed_seconds=time.monotonic()-start)
        torch.save(dict(initialization=metadata, images=records), args.output/'records.pt')
        write_json(args.output/'comparison.json', comparison)
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, comparison=comparison)), flush=True)
    torch.distributed.barrier()
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--baseline-cache', type=Path, default=Path(
        '/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217/results/records.pt'))
    run(parser.parse_args())


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
