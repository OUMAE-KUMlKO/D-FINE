#!/usr/bin/env python3
"""Record C ON/OFF candidate identities and their final detection contributions."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prediction_query_indices(output, predictions):
    """Recover query identities through the actual flattened multiclass top-k."""
    logits = output['pred_logits']
    classes = logits.shape[-1]
    scores, indices = logits.sigmoid().flatten(1).topk(len(predictions[0]['scores']), dim=1)
    for i, prediction in enumerate(predictions):
        if (not torch.equal(prediction['scores'], scores[i])
                or not torch.equal(prediction['labels'], indices[i] % classes)):
            raise ValueError('Predictions must use the native focal top-k without category remapping')
    return indices // classes


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


class PoolCapture:
    def __init__(self):
        self.pool = None

    def __call__(self, module, inputs, output):
        self.pool = {key: output['pool'][key].detach()
                     for key in ('ids', 'boxes', 'selected_local')}


def merge_records(shards):
    merged = {}
    for records in shards:
        for image_id, record in records.items():
            if image_id not in merged:
                merged[image_id] = record
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--prior-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from src.misc import dist_utils
    from tools.evaluate_c_reranking_strength import build_model
    from tools.c_reranking_strength import CScoreStrength
    from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Use one complete 8-GPU node')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if dist_utils.is_main_process():
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    model.to(device)
    postprocessor = cfg.postprocessor.to(device).eval()
    if not postprocessor.use_focal_loss or postprocessor.remap_mscoco_category:
        raise ValueError('Expected the existing VisDrone focal postprocessor')
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(loader.dataset) != 548 or loader.batch_size != 4:
        raise ValueError('Expected 548 images and batch4 per rank')
    capture = PoolCapture()
    cases, execution = {}, {}
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        with wide_training_context(model, checkpoint_encoding=False) as context:
            images = next(iter(loader))[0].to(device)
            original = model(images)
            handle = model.frontend.register_forward_hook(capture)
            try:
                with CScoreStrength(model.frontend, 1):
                    observed = model(images)
                if not all(torch.equal(original[key], observed[key])
                           for key in ('pred_logits', 'pred_boxes')):
                    raise RuntimeError('Observer must preserve original predictions exactly')
            finally:
                handle.remove()
            validate_cache_counts(context.report())
            del images, original, observed
            capture.pool = None
        for label, alpha in [('on', 1), ('off', 0)]:
            records = {}
            handle = model.frontend.register_forward_hook(capture)
            try:
                with wide_training_context(model, checkpoint_encoding=False) as context:
                    with CScoreStrength(model.frontend, alpha):
                        for samples, targets in loader:
                            output = model(samples.to(device))
                            if output['pred_logits'].shape[1:] != (300, 10):
                                raise ValueError('Expected final 300 queries and ten classes')
                            sizes = torch.stack([target['orig_size'] for target in targets]).to(device)
                            predictions = postprocessor(output, sizes)
                            query_indices = prediction_query_indices(output, predictions)
                            pool = capture.pool
                            for i, target in enumerate(targets):
                                image_id = int(target['image_id'])
                                records[image_id] = dict(
                                    pool_ids=pool['ids'][i].cpu(),
                                    pool_boxes=pool['boxes'][i].cpu(),
                                    selected_local=pool['selected_local'][i].cpu(),
                                    logits=output['pred_logits'][i].cpu(),
                                    boxes=output['pred_boxes'][i].cpu(),
                                    prediction={k: v.cpu() for k, v in predictions[i].items()},
                                    prediction_query=query_indices[i].cpu())
                            capture.pool = None
                    execution[label] = validate_cache_counts(context.report())
            finally:
                handle.remove()
            shards = [None] * dist_utils.get_world_size()
            torch.distributed.all_gather_object(shards, records)
            if dist_utils.is_main_process():
                cases[label] = merge_records(shards)
                if len(cases[label]) != 548:
                    raise RuntimeError('Expected 548 unique image IDs after DDP padding removal')
                torch.save(cases[label], args.output / f'{label}_records.pt')
                print(json.dumps(dict(case=label, unique_images=548, captured=True)), flush=True)
            del shards, records
    # Release GPU workers before rank-zero's offline COCO analysis.
    is_main = dist_utils.is_main_process()
    torch.distributed.barrier()
    dist_utils.cleanup()
    if not is_main:
        return
    for image_id in cases['on']:
        on, off = cases['on'][image_id], cases['off'][image_id]
        for key in ('pool_ids', 'pool_boxes'):
            if not torch.equal(on[key], off[key]):
                raise RuntimeError(f'Pool changed for image {image_id}: {key}')
        for record in (on, off):
            if len(record['selected_local']) != 300 or len(record['selected_local'].unique()) != 300:
                raise RuntimeError('Each case must retain 300 distinct candidate identities')
    from tools.c_query_contribution_stats import analyze_contributions
    report = analyze_contributions(loader.dataset.coco, cases['on'], cases['off'])
    prior = json.loads(args.prior_report.read_text())
    checks = {}
    for label, alpha in [('on', '1'), ('off', '0')]:
        actual = report['cases'][label]['metrics12']
        reference = prior['cases'][alpha]['metrics12']
        delta = [float(a - b) for a, b in zip(actual, reference)]
        if len(delta) != 12 or not all(torch.isfinite(torch.tensor(delta))):
            raise RuntimeError('Need twelve finite metrics per case')
        checks[label] = dict(max_abs_difference=max(map(abs, delta)), delta_metrics=delta,
                             exact=all(value == 0 for value in delta))
    report['verification'] = dict(checks, original_predictions_exact=True,
                                  candidate_pool_exact=True, images=548)
    report['metadata'] = dict(metadata, execution=execution, training_steps=0,
                             world_size=8, global_batch_size=32, precision='float32')
    report['passed'] = all(check['max_abs_difference'] <= 1e-8 for check in checks.values())
    save_json(args.output / 'report.json', report)
    print(json.dumps(dict(passed=report['passed'], on_AP=report['cases']['on']['metrics12'][0]*100,
                          off_AP=report['cases']['off']['metrics12'][0]*100)), flush=True)
    if not report['passed']:
        raise RuntimeError('Captured COCO metrics did not reproduce the existing ON/OFF references')


if __name__ == '__main__':
    main()
