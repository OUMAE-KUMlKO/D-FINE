#!/usr/bin/env python3
"""Zero-update individual insertion of qualified missed C candidates on32 fixed training images."""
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
from tools.c_targeted_swap import targeted_feedback
from tools.c_independent_missed_ranking import build_independent_missed_pairs
from tools.diagnose_c_selection_gradient_probe import QPassAudit, forward_pass, final_record, cpu
from tools.diagnose_c_shared_training import prepare_sample
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext, check_repeat
from tools.evaluate_c_native_class_ranking import check_source
from tools.evaluate_c_reranking_strength import build_model, write_json
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state

METHOD = 'fixed32_original_c_qualified_missed_individual_targeted_swap'
POOL_FIELDS = ('ids', 'boxes', 'base_logits', 'logits', 'selected_local', 'selection_scores')


def verify_baseline(records, cached, metadata, chosen):
    reference = cached['initialization']
    if (reference['epoch'] != 85 or reference['expected_metrics'] != metadata['expected_metrics']
            or reference['checkpoint'] != metadata['checkpoint']
            or reference['dataset_indices'] != chosen or records.keys() != cached['images'].keys()):
        raise RuntimeError('Expected24975 identical original weights and fixed32 training-image cache')
    for image_id, row in records.items():
        old = cached['images'][image_id]
        if row['dataset_index'] != old['dataset_index']:
            raise RuntimeError('Training dataset indices differ from24975')
        checks = [(f'pool.{key}', row['pool'][key], old['pool'][key]) for key in POOL_FIELDS]
        checks += [(f'final.{key}', row['final']['baseline'][key], old['final']['baseline'][key])
                   for key in ('pred_boxes', 'pred_logits', 'top300_indices')]
        checks += [('gt_boxes', row['gt_boxes'], old['target']['boxes']),
                   ('gt_labels', row['gt_labels'], old['target']['labels']),
                   ('gt_small', row['gt_small'], old['small'])]
        for name, actual, expected in checks:
            if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                raise RuntimeError(f'24975 baseline mismatch: image={image_id}, field={name}')
    return True


def trial_summary(rows):
    result = dict(trials=len(rows), favor_in=0, favor_out=0, ties=0, guarded=0,
                  target_cost_improved=0, target_cost_worsened=0, target_cost_equal=0,
                  target_cost_unavailable=0, both_budget_margins_valid=0, budget_margin_delta_sum=0.,
                  target_cost_delta_sum=0., coverage={})
    for row in rows:
        feedback = row['feedback']
        result[{1: 'favor_in', -1: 'favor_out', 0: 'ties'}[feedback['label']]] += 1
        result['guarded'] += int(feedback['guard'])
        delta = feedback['target_cost_delta']
        if delta is None:
            result['target_cost_unavailable'] += 1
        else:
            result['target_cost_delta_sum'] += delta
            result['target_cost_improved' if delta < 0 else 'target_cost_worsened' if delta > 0
                   else 'target_cost_equal'] += 1
        margin = feedback['budget_margin_delta']
        if margin is not None:
            result['both_budget_margins_valid'] += 1
            result['budget_margin_delta_sum'] += margin
        for threshold, coverage in feedback['coverage'].items():
            dest = result['coverage'].setdefault(threshold, dict(gain=0, loss=0, target_before=0, target_after=0))
            for key in dest:
                dest[key] += int(coverage[key])
    return result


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
    if (metadata['epoch'] != 85 or round(100*metadata['expected_metrics'][0], 6) != 30.354534
            or getattr(model.frontend, 'quality_rank_head', None) is not None):
        raise ValueError('Expected original epoch86 EMA, no trained selection head')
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
            image_id = int(target['image_id'])
            with QualifiedSwapContext(model) as context:
                baseline, execution = forward_pass(model, images, audit)
                original_pool, original_evidence = dict(context.original_pool), context.raw_evidence
                original_selected = original_pool['selected_local'].detach().clone()
                with torch.no_grad():
                    matching = criterion.matcher(dict(pred_logits=original_pool['logits'],
                                                       pred_boxes=original_pool['boxes']), [target])['indices']
                    pairs = build_independent_missed_pairs(original_pool, baseline, [target], matching)
                row = dict(image_id=image_id, dataset_index=index, gt_boxes=cpu(target['boxes']),
                    gt_labels=cpu(target['labels']), gt_small=small.cpu(),
                    pool={key: cpu(original_pool[key]) for key in POOL_FIELDS},
                    original_pool_matching=cpu(matching), qualified_pairs=cpu(pairs),
                    final=dict(baseline=final_record(baseline)), baseline_execution=execution, trials=[])
                source, destination = (value.detach().to(device) for value in matching[0])
                for pair_index in range(pairs['batch_indices'].numel()):
                    if int(pairs['batch_indices'][pair_index]) != 0:
                        raise RuntimeError('Each trial must refer to this single image')
                    positive = int(pairs['pos_pool_indices'][pair_index])
                    negative = int(pairs['neg_pool_indices'][pair_index])
                    matched = torch.where(source == positive)[0]
                    slots = torch.where(original_selected[0] == negative)[0]
                    if matched.numel() != 1 or slots.numel() != 1 or bool((original_selected == positive).any()):
                        raise RuntimeError('Expected one pool-matched unselected positive and one original selected negative')
                    gt_index, slot = int(destination[matched[0]]), int(slots[0])
                    if int(target['labels'][gt_index]) != int(pairs['pos_labels'][pair_index]):
                        raise RuntimeError('Qualified pair GT ownership differs from original pool matching')
                    override = original_selected.clone()
                    override[0, slot] = positive
                    if context.selected_override is not None:
                        raise RuntimeError('Previous trial override leaked into the next independent trial')
                    try:
                        context.selected_override = override
                        swapped, swap_execution = forward_pass(model, images, audit)
                        check_repeat(context, original_pool, original_evidence)
                        if not torch.equal(context.pool['selected_local'], override):
                            raise RuntimeError('Actual full-tuple selection differs from the independent override')
                        feedback = targeted_feedback(baseline, swapped, target, gt_index, criterion.matcher)
                        trial = dict(pair_index=pair_index, positive_pool_local=positive,
                            negative_pool_local=negative, positive_candidate_id=int(original_pool['ids'][0, positive]),
                            negative_candidate_id=int(original_pool['ids'][0, negative]), gt_index=gt_index,
                            gt_label=int(target['labels'][gt_index]), gt_small=bool(small[gt_index]), slot=slot,
                            selected=override[0].cpu(), feedback=cpu(feedback), final=final_record(swapped),
                            execution=swap_execution, original_pool_and_evidence_exact=True,
                            full_tuple_regather=True, independent_from_original_selection=True)
                        row['trials'].append(trial)
                    finally:
                        context.selected_override = None
                row['overrides_cleared'] = context.selected_override is None
                records[image_id] = row
            if any(parameter.grad is not None or parameter.requires_grad for parameter in model.parameters()):
                raise RuntimeError('Zero-update diagnostic must never enable or accumulate model gradients')
            if rank == 0:
                print(json.dumps(dict(image_id=image_id, qualified_trials=len(row['trials']))), flush=True)
    check_frozen_state(model, frozen)
    if len(model.state_dict()) != 1284:
        raise RuntimeError('Targeted diagnostic must not add model state or a head')
    shards = [None]*8 if rank == 0 else None
    torch.distributed.gather_object(records, object_gather_list=shards, dst=0)
    if rank == 0:
        combined = {}
        for shard in shards:
            if combined.keys() & shard.keys():
                raise RuntimeError('Training image identities overlap across ranks')
            combined.update(shard)
        if len(combined) != 32 or {row['dataset_index'] for row in combined.values()} != set(chosen):
            raise RuntimeError('Expected exactly the same32 seed0 training images with no replacement')
        cached = torch.load(args.baseline_cache, map_location='cpu', weights_only=False)
        verify_baseline(combined, cached, metadata, chosen)
        trials = [trial for row in combined.values() for trial in row['trials']]
        small_trials = [trial for trial in trials if trial['gt_small']]
        metadata.update(method=METHOD, source_entry=str(Path(__file__).resolve()),
            helper=str(ROOT/'tools/c_targeted_swap.py'), baseline_cache=str(args.baseline_cache.resolve()),
            updates=0, images=32, seed=0, dataset_indices=chosen,
            dataset='training annotations through original fixed640 validation transforms',
            dtype='float32', autocast=False, original_parameters_and_buffers_frozen=True,
            trained_selection_head=False, proposal='original pool Hungarian: unselected IoU>=.5/C-class-correct target missed by original final GPU Top300/perclass100; lowest-score legal selected noncontributor as negative',
            proposal_uses_gt=True, deployment_selector=False,
            trial='each positive inserted separately into the original selection; never joint or cumulative swaps',
            target_objective='target GT native final-Hungarian matched-query matcher cost; independently recomputed, not whole-image background loss or VFL soft targets',
            target_budget_margin='helper-defined geometric candidate GT-logit versus global/per-class budgets; invalid geometry has no fabricated infinite margin',
            coverage='all-GT native GPU Top300 and per-class100 atIoU.5/.75; original coverage guard',
            original_q_six_wide_g5_300queries=True, ddf=False,
            no_parameter_update=True, ap_evaluated=False,
            saved_data='all baseline/swap final predictions and original-device Top300, pool IDs/logits/boxes/original matches and GT; no memory/image features')
        summary = dict(images=32, images_with_trials=sum(bool(row['trials']) for row in combined.values()),
            images_with_small_trials=sum(any(t['gt_small'] for t in row['trials']) for row in combined.values()),
            all=trial_summary(trials), small=trial_summary(small_trials),
            aggregation='Coverage totals sum independent swap trials, potentially repeating other GT in the same image; not joint swaps, unique recall or AP.')
        report = dict(passed=True, initialization=metadata, summary=summary, images=32, updates=0,
            baseline24975_predictions_pool_gt_top300_exact=True, frozen_state_exact=True,
            original_pool_and_evidence_exact=True, all_overrides_cleared=True,
            per_image=[dict(image_id=row['image_id'], dataset_index=row['dataset_index'],
                trials=[{key:value for key,value in trial.items() if key not in ('final','selected')}
                        for trial in row['trials']], baseline_execution=row['baseline_execution'])
                       for row in combined.values()],
            elapsed_seconds=time.monotonic()-start,
            interpretation='GT-assisted32-training-image diagnosis of individually inserted qualified candidates. Target cost, margin and coverage are separate evidence; no AP, trained selector or deployment benefit is established.')
        torch.save(dict(initialization=metadata, images=combined), args.output/'records.pt')
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, summary=summary)), flush=True)
    torch.distributed.barrier()
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--baseline-cache', type=Path, default=Path(
        '/cluster/home/zzy/D-FINE/output/c_selection_gradient_probe_20261217/results/records.pt'))
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
