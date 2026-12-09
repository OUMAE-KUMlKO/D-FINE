#!/usr/bin/env python3
"""Fixed-weight G5 grid/evidence reuse: full validation and matched FP32 timing."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODES = ('baseline', 'fixed_grid', 'shared_evidence')
METRIC_NAMES = ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl',
                'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def evaluate_modes(evaluate_one, expected):
    if len(expected) != 12 or not all(math.isfinite(v) for v in expected):
        raise ValueError('Expected all12 finite reference metrics')
    rows = {}
    for mode in MODES:
        metrics, execution = evaluate_one(mode)
        if len(metrics) != 12 or not all(math.isfinite(v) for v in metrics):
            raise RuntimeError(f'Nonfinite or incomplete metrics: {mode}')
        rows[mode] = dict(metrics=metrics, points=dict(zip(METRIC_NAMES,
            [100 * value for value in metrics])), execution=execution)
        if mode == 'baseline':
            deviation = max(abs(a - b) for a, b in zip(metrics, expected))
            if deviation > 1e-8:
                raise RuntimeError(f'Baseline reproduction failed: {deviation}')
    result = dict(passed=True, modes=rows, expected_metrics=expected,
                  max_reproduction_deviation=deviation, metric_tolerance=1e-8)
    for left, right in (('fixed_grid', 'baseline'), ('shared_evidence', 'baseline'),
                        ('shared_evidence', 'fixed_grid')):
        result[f'{left}_minus_{right}_points'] = dict(zip(METRIC_NAMES,
            [100 * (a - b) for a, b in zip(rows[left]['metrics'], rows[right]['metrics'])]))
    return result


def check_execution(report, mode):
    count = report['forwards']
    if count <= 0 or len(report['layers']) != 6:
        raise RuntimeError('Expected completed forwards through all six G5 heads')
    for index, layer in enumerate(report['layers']):
        shared = mode == 'shared_evidence' and index > 0
        fixed = mode != 'baseline' and index > 0
        expected = dict(head_calls=count, query_projection_calls=count, score_head_calls=count,
            grid_builds=0 if fixed else count, grid_cache_hits=count if fixed else 0,
            projection_calls=0 if shared else count, projection_skips=count if shared else 0,
            encode_calls=0 if shared else count, evidence_cache_hits=count if shared else 0)
        if any(layer[key] != value for key, value in expected.items()):
            raise RuntimeError(f'Unexpected {mode} layer{index} execution: {layer}')
        for key in ('grid_sample_calls', 'strip_encoder_calls', 'edge_fusion_calls'):
            if (shared and layer[key] != 0) or (not shared and layer[key] <= 0):
                raise RuntimeError(f'{mode} layer{index} did not execute/skip {key} as intended')


@torch.no_grad()
def preflight(model, device):
    from tools.g5_cache_diagnostic import G5CacheDiagnostic
    images = torch.rand((1, 3, 640, 640), device=device,
                        generator=torch.Generator(device=device).manual_seed(0))
    captured = []
    def capture(_module, _inputs, result):
        captured.append(result['calibrated_corners'].detach().clone())
    handle = model.refiner.heads[0].register_forward_hook(capture)
    try:
        native = model(images)
        first_layer = captured.pop()
        reports = {}
        for mode in MODES:
            with G5CacheDiagnostic(model, mode) as diagnostic:
                output = model(images)
            if not torch.equal(captured.pop(), first_layer):
                raise RuntimeError(f'{mode} changed the first G5 layer')
            if mode == 'baseline' and any(not torch.equal(output[key], native[key])
                                         for key in ('pred_boxes', 'pred_logits')):
                raise RuntimeError('Baseline instrumentation changed predictions')
            if not all(bool(torch.isfinite(output[key]).all()) for key in ('pred_boxes', 'pred_logits')):
                raise RuntimeError(f'{mode} produced nonfinite predictions')
            reports[mode] = diagnostic.report()
            check_execution(reports[mode], mode)
        return dict(passed=True, baseline_predictions_identical=True,
                    first_g5_identical_in_all_modes=True, execution=reports)
    finally:
        handle.remove()


def load(args):
    from tools.benchmark_query_variants import load_model
    spec = json.loads(Path(args.model_spec).read_text())
    if Path(spec['source']).resolve() != ROOT:
        raise ValueError('Run the diagnostic from its own frozen experiment source')
    model, postprocessor, loaded = load_model(spec)
    return model, postprocessor, loaded, spec


@torch.no_grad()
def run_evaluation(args):
    model, postprocessor, loaded, spec = load(args)
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.g5_cache_diagnostic import G5CacheDiagnostic
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected exactly eight evaluation ranks')
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        model = model.float().to(device).eval().requires_grad_(False)
        postprocessor = postprocessor.to(device).eval()
        cfg = YAMLConfig(spec['config'])
        criterion = cfg.criterion.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548:
            raise ValueError('Expected all548 validation images')
        evaluator = cfg.evaluator
        reference = json.loads(Path(args.reference).read_text())['on_metrics']
        startup = preflight(model, device)

        def evaluate_one(mode):
            with G5CacheDiagnostic(model, mode) as diagnostic, torch.autocast('cuda', enabled=False):
                metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator,
                                      device, epoch=87, use_wandb=False)
            execution = diagnostic.report()
            check_execution(execution, mode)
            values = [float(value) for value in metrics['coco_eval_bbox']]
            if dist_utils.is_main_process():
                write_json(Path(args.output_dir) / f'{mode}_accuracy.json',
                           dict(metrics=values, execution=execution))
                print(json.dumps(dict(mode=mode, metric_points=[100*v for v in values])), flush=True)
            return values, execution

        report = evaluate_modes(evaluate_one, reference)
        report.update(model_spec=spec, loaded=loaded, preflight=startup, trained=False,
                      precision='FP32_no_autocast', images=548, world_size=8,
                      c_selection_unchanged=True, first_sampling_unchanged=True,
                      original_content_enabled=True, six_g5_scoring_heads_preserved=True,
                      cache_lifetime='one_model_forward', source=str(ROOT))
        if dist_utils.is_main_process():
            write_json(Path(args.output_dir) / 'accuracy.json', report)
    except BaseException:
        failed = True
        raise
    finally:
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        else:
            dist_utils.cleanup()


def run_benchmark(args):
    model, postprocessor, loaded, spec = load(args)
    from tools.benchmark_query_variants import time_precision
    from tools.g5_cache_diagnostic import G5CacheDiagnostic
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    model = model.float().to('cuda:0').eval().requires_grad_(False)
    postprocessor = postprocessor.to('cuda:0').eval()
    images = torch.rand((1, 3, 640, 640), device='cuda:0',
                        generator=torch.Generator(device='cuda:0').manual_seed(0))
    sizes = torch.tensor([[640, 640]], device='cuda:0', dtype=torch.long)
    rows = {}
    for mode in MODES:
        with G5CacheDiagnostic(model, mode) as diagnostic:
            rows[mode] = time_precision(model, postprocessor, images, sizes, 'fp32', 30, 100, 3)
        rows[mode]['execution'] = diagnostic.report()
        check_execution(rows[mode]['execution'], mode)
        print(json.dumps(dict(mode=mode, timing=rows[mode]['forward_and_postprocess'])), flush=True)
    report = dict(passed=True, modes=rows, loaded=loaded, model_spec=spec,
        environment=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
            cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
            host=os.environ.get('SLURMD_NODENAME'), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
            tf32=False, cudnn_benchmark=True, cudnn_deterministic=False),
        protocol=dict(precision='FP32', batch_size=1, image_size=[640, 640], warmup=30,
            iterations=100, repeats=3, timers='CUDA events', postprocess='native GPU',
            input='GPU-resident uniform random seed0', backend='PyTorch eager',
            instrumentation='same counting wrappers in all three modes',
            excluded=['I/O', 'CPU preprocessing', 'input transfer', 'loading', 'warmup']))
    write_json(Path(args.output_dir) / 'timing.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('evaluate', 'benchmark'), required=True)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    try:
        (run_evaluation if args.phase == 'evaluate' else run_benchmark)(args)
    except BaseException as error:
        write_json(Path(args.output_dir) / f'{args.phase}_failure_rank{os.environ.get("RANK", "0")}.json',
                   dict(passed=False, error=repr(error)))
        raise
