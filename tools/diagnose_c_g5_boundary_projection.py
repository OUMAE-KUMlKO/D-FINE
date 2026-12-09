#!/usr/bin/env python3
"""Compare uniform and boundary-fitted C-to-G5 maps at held-out G5 grid points."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive
from tools.diagnose_c_g5_projection import affine_metrics, fit_ridge, read_images

POINTS, SEED, RIDGE = 512, 0, 1e-4


def sample_boundary_points(c_map, g5_map, grid, point_valid, count, generator):
    valid = torch.nonzero(point_valid.flatten(), as_tuple=True)[0]
    if len(valid) < count:
        raise ValueError(f'Expected at least {count} valid G5 sampling points')
    indices = torch.randperm(len(valid), generator=generator)[:count].to(valid.device)
    coordinates = grid.reshape(-1, 2)[valid[indices]].reshape(1, 1, count, 2)
    if (c_map.shape[0] != 1 or g5_map.shape[0] != 1 or c_map.shape[2:] != g5_map.shape[2:]):
        raise ValueError('Expected aligned C and G5 maps for a single image')
    sampled = F.grid_sample(torch.cat((c_map, g5_map), dim=1), coordinates,
                            mode='bilinear', padding_mode='border', align_corners=False)
    rows = sampled[0, :, 0].T.cpu().double()
    return rows.split((c_map.shape[1], g5_map.shape[1]), dim=1)


def prepare(spec, device):
    source = Path(spec['source'])
    sys.path.insert(0, str(source))
    loader = archive.frozen_module('tools.benchmark_query_variants', source)
    model, _, loaded = loader.load_model(spec)
    cfg = archive.frozen_module('src.core', source).YAMLConfig(spec['config']).yaml_cfg
    compose = archive.frozen_module('src.data.transforms.container', source).Compose
    preprocess = compose(deepcopy(cfg['val_dataloader']['dataset']['transforms']['ops']))
    cache = archive.frozen_module('tools.g5_cache_diagnostic', source).G5CacheDiagnostic
    if model.feature_level != 0 or model.encoder.out_strides[0] != 8:
        raise ValueError('Expected C and G5 to use the same stride-8 encoder level')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = model.float().to(device).eval().requires_grad_(False)
    return model, loaded, cache, preprocess, cfg['train_dataloader']['dataset']


@torch.inference_mode()
def collect_boundary_activations(model, cache, preprocess, image_root, records, device, generator):
    from PIL import Image

    first = model.refiner.heads[0]
    head_module = sys.modules[type(first).__module__]
    c_map, sampled = None, None
    rows = []

    def capture_c(_module, _inputs, output):
        nonlocal c_map
        c_map = output

    with cache(model, 'shared_evidence'), model.frontend.projection.register_forward_hook(capture_c):
        original_encode = head_module.encode_distribution_candidates

        def capture_grid(projected, grid, point_valid, batch_indices, strip_encoder, *args):
            nonlocal c_map, sampled
            if strip_encoder is first.strip_encoder:
                if c_map is None or sampled is not None or c_map.shape[1] != 32 or projected.shape[1] != 64:
                    raise RuntimeError('Expected one C32 and first-layer G5 64 map per forward')
                sampled = sample_boundary_points(c_map, projected, grid, point_valid, POINTS, generator)
                c_map = None
            return original_encode(projected, grid, point_valid, batch_indices, strip_encoder, *args)

        head_module.encode_distribution_candidates = capture_grid
        try:
            for record in records:
                sampled, c_map = None, None
                with Image.open(image_root / record['file_name']) as image:
                    inputs = preprocess(image.convert('RGB')).unsqueeze(0).to(device)
                if inputs.shape != (1, 3, 640, 640):
                    raise ValueError('Expected one archive-preprocessed 640px image')
                model(inputs)
                if sampled is None or c_map is not None:
                    raise RuntimeError('First-layer G5 grid capture did not complete')
                rows.append(sampled)
        finally:
            head_module.encode_distribution_candidates = original_encode
    result = tuple(torch.cat(projection_rows) for projection_rows in zip(*rows))
    if not all(torch.isfinite(samples).all() for samples in result):
        raise ValueError('Expected finite boundary projection activations')
    return result


def run(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    uniform_path = Path(args.uniform_report).resolve()
    uniform = json.loads(uniform_path.read_text())
    spec = archive.read_spec(args.model_spec)
    fit_ids = uniform['fit']['image_ids']
    holdout_ids = uniform['holdout']['image_ids']
    if (uniform['model_spec']['checkpoint'] != spec['checkpoint']
            or uniform['model_spec']['component'] != spec['component']
            or (uniform['seed'], uniform['points_per_image'], uniform['ridge_strength']) != (SEED, POINTS, RIDGE)
            or (len(fit_ids), len(holdout_ids), len(set(fit_ids + holdout_ids))) != (64, 32, 96)):
        raise ValueError('Expected matching EMA and the uniform report for the 64/32-image protocol')
    weight = torch.tensor(uniform['activation_ridge_affine']['weight'], dtype=torch.float64)
    bias = torch.tensor(uniform['activation_ridge_affine']['bias'], dtype=torch.float64)
    if weight.shape != (64, 32) or bias.shape != (64,):
        raise ValueError('Expected uniform C32-to-G5 64 affine coefficients')

    torch.set_num_threads(4)
    model, loaded, cache, preprocess, train_data = prepare(spec, args.device)
    manifest = Path(train_data['ann_file']).resolve()
    image_root = Path(train_data['img_folder']).resolve()
    by_id = {record['id']: record for record in read_images(manifest)}
    generator = torch.Generator().manual_seed(SEED)
    fit = collect_boundary_activations(model, cache, preprocess, image_root,
                                       [by_id[index] for index in fit_ids], args.device, generator)
    print(f'Captured {len(fit[0])} first-layer boundary points for fitting.', flush=True)
    boundary = fit_ridge(*fit, RIDGE)
    holdout = collect_boundary_activations(model, cache, preprocess, image_root,
                                           [by_id[index] for index in holdout_ids], args.device, generator)
    metrics = dict(uniform_ridge=affine_metrics(*holdout, (weight.T, bias)),
                   boundary_ridge=affine_metrics(*holdout, boundary))
    result = dict(model_spec=spec, loaded=loaded, uniform_report=str(uniform_path), image_manifest=str(manifest),
        device=args.device, seed=SEED, points_per_image=POINTS, ridge_strength=RIDGE,
        sampling='Uniform over valid first-layer G5 candidate grid entries, without replacement per image',
        execution='Original shared G5, whose candidate grid precedes wide-band encoding',
        fit=dict(image_ids=fit_ids, sampled_points=len(fit[0])),
        holdout=dict(image_ids=holdout_ids, sampled_points=len(holdout[0])),
        activation_ridge_affine=dict(weight=boundary[0].T.tolist(), bias=boundary[1].tolist()),
        holdout_metrics=metrics)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({name: {key: row[key] for key in ('mse', 'relative_l2')}
                      for name, row in metrics.items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--uniform-report', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args())
