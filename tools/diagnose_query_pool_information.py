#!/usr/bin/env python3
"""One frozen validation pass: inspect unselected C candidates without training."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import torch

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))
from tools.query_pool_information import analyze_image, summarize_images


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def numpy(value):
    return value.detach().as_subclass(torch.Tensor).float().cpu().numpy().copy()


def finish(root):
    unique, observed = {}, 0
    for rank in range(8):
        with gzip.open(root/f'images_rank{rank}.json.gz', 'rt') as handle:
            rows = json.load(handle)
        for row in rows:
            observed += 1
            unique.setdefault(row['image_id'], row)
    rows = [unique[key] for key in sorted(unique)]
    if len(rows) != 548 or sum(len(row['gt_rows']) for row in rows) != 38759:
        raise ValueError('Expected 548 unique images and 38759 GT instances')
    summary = summarize_images(rows)
    summary.update(unique_images=len(rows), observed_images=observed,
        padding_images=observed-len(rows), trained=False, modified_predictions=False,
        interpretation='Observational candidate information and offline encoder-classifier probes; no reconstructed-query detection result')
    write_json(root/'summary.json', summary)
    with gzip.open(root/'images.json.gz', 'wt') as handle:
        json.dump(rows, handle, allow_nan=False)
    manifest = json.loads((root/'manifest.json').read_text())
    manifest.update(status='completed', unique_images=len(rows), original_metrics_reproduced=True)
    write_json(root/'manifest.json', manifest)
    print(json.dumps(dict(phase='completed', images=len(rows), output=str(root))), flush=True)


@torch.no_grad()
def run(args):
    frozen = Path(args.frozen_source).resolve()
    sys.path.insert(0, str(frozen))
    from src.core import YAMLConfig
    from src.misc import dist_utils
    import src
    if not Path(src.__file__).resolve().is_relative_to(frozen):
        raise ValueError('Model code must come from the retained frozen source')
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one full eight-GPU node')
    root = Path(args.output_dir).resolve()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    handle = None
    failed = False
    try:
        cfg = YAMLConfig(str(frozen/'configs/final_boxes40.yml'))
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        options = cfg.yaml_cfg['DFINEBoundaryScore']
        if (not options['first_sampling'] or not options['use_boundary_score']
                or options['second_sampling'] or options['use_query_content']
                or cfg.yaml_cfg['DFINETransformer']['num_queries'] != 300
                or cfg.yaml_cfg['DFINETransformer']['num_layers'] != 6
                or cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0):
            raise ValueError('Expected unchanged C, first sampling, 300 queries and six G5 layers')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        expected = checkpoint['raw_metrics']['coco_eval_bbox']
        if (abs(expected[0]-.303033556226) > 1e-8 or checkpoint['epoch'] != 5
                or len(checkpoint['model']) != 1272):
            raise ValueError('Expected retained AP30.3034 raw checkpoint')
        model = cfg.model
        model.load_state_dict(checkpoint['model'], strict=True)
        del checkpoint
        model.float().to(device).eval().requires_grad_(False)
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548:
            raise ValueError('Expected the full 548-image validation set')
        postprocessor = cfg.postprocessor.to(device).eval()
        evaluator = cfg.evaluator
        evaluator.cleanup()
        captured = {}

        def capture(_module, _inputs, output):
            pool = output['pool']
            for key in ('memory', 'boxes', 'base_logits', 'logits'):
                captured[key] = numpy(pool[key])
            captured['selected_local'] = pool['selected_local'].detach().cpu().numpy().copy()

        handle = model.frontend.register_forward_hook(capture)
        records = []
        for batch, (samples, targets) in enumerate(loader):
            captured.clear()
            samples = samples.to(device)
            output = model(samples)
            final_boxes, final_logits = numpy(output['pred_boxes']), numpy(output['pred_logits'])
            sizes = torch.stack([target['orig_size'] for target in targets]).to(device)
            results = postprocessor(output, sizes)
            for index, target in enumerate(targets):
                height, width = samples.shape[-2:]
                row = dict(image_id=int(target['image_id'].item()), input_hw=(height, width),
                    pool_boxes=captured['boxes'][index], pool_logits=captured['logits'][index],
                    base_logits=captured['base_logits'][index], memory=captured['memory'][index],
                    selected_indices=captured['selected_local'][index],
                    gt_boxes=numpy(target['boxes'])/[width, height, width, height],
                    gt_labels=target['labels'].cpu().numpy(), gt_area=numpy(target['area']),
                    final_boxes=final_boxes[index], final_logits=final_logits[index])
                records.append(analyze_image(row))
            evaluator.update({int(target['image_id'].item()): result
                              for target, result in zip(targets, results)})
            if batch % 5 == 0:
                print(json.dumps(dict(phase='capture', batch=batch+1, batches=len(loader),
                                      rank_images=len(records))), flush=True)
        handle.remove()
        handle = None
        with gzip.open(root/f'images_rank{dist_utils.get_rank()}.json.gz', 'wt') as cache:
            json.dump(records, cache, allow_nan=False)
        evaluator.synchronize_between_processes()
        evaluator.accumulate()
        evaluator.summarize()
        actual = evaluator.coco_eval['bbox'].stats.tolist()
        deviation = max(abs(a-b) for a,b in zip(actual, expected))
        if len(actual) != 12 or deviation > 1e-8:
            raise ValueError(f'Original raw metrics did not reproduce: {deviation}')
        torch.distributed.barrier()
        if dist_utils.is_main_process():
            write_json(root/'capture_report.json', dict(passed=True, checkpoint=args.checkpoint,
                component='model', source=str(frozen), source_module=src.__file__,
                strict_load=True, state_tensors=1272, precision='FP32', world_size=8,
                original_coco_eval_bbox=actual, expected_coco_eval_bbox=expected,
                max_metric_deviation=deviation, trained=False, modified_predictions=False))
            finish(root)
        torch.distributed.barrier()
    except BaseException as error:
        failed = True
        write_json(root/f'failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        if handle is not None:
            handle.remove()
        if failed:
            torch.distributed.destroy_process_group()
        else:
            dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-source', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--finalize-cached', action='store_true')
    args = parser.parse_args()
    if args.finalize_cached:
        report = json.loads((Path(args.output_dir)/'capture_report.json').read_text())
        if not report['passed']:
            raise ValueError('Frozen capture must pass before cache-only summarization')
        finish(Path(args.output_dir).resolve())
    else:
        run(args)
