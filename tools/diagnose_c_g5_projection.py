#!/usr/bin/env python3
"""Measure C32-to-G5 affine prediction on held-out stride-8 image activations."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive


def read_images(manifest):
    """Decode the archive's leading image index without parsing annotations."""
    decoder = json.JSONDecoder()
    with manifest.open(encoding='utf-8') as handle:
        contents = handle.read(65536)
        prefix = re.match(r'^\s*\{\s*"images"\s*:\s*(?=\[)', contents)
        if prefix is None:
            raise ValueError('Expected the archive COCO manifest to start with an images array')
        while True:
            try:
                return decoder.raw_decode(contents, prefix.end())[0]
            except json.JSONDecodeError:
                chunk = handle.read(65536)
                if not chunk:
                    raise
                contents += chunk


def split_images(images, fit_count, holdout_count, seed):
    images = sorted(images, key=lambda image: image['id'])
    if (min(fit_count, holdout_count) < 1 or fit_count + holdout_count > len(images)
            or len({image['id'] for image in images}) != len(images)
            or len({image['file_name'] for image in images}) != len(images)):
        raise ValueError('Expected distinct images and nonempty, disjoint fit and holdout splits')
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed)).tolist()
    fit, holdout = order[:fit_count], order[fit_count:fit_count + holdout_count]
    return [images[index] for index in fit], [images[index] for index in holdout]


def weight_affine(c_projection, g5_projection):
    c = c_projection.weight.detach().flatten(1).double().cpu()
    g5 = g5_projection.weight.detach().flatten(1).double().cpu()
    coefficient = (g5 @ torch.linalg.pinv(c)).T
    c_bias = c_projection.bias.detach().double().cpu()
    g5_bias = g5_projection.bias.detach().double().cpu()
    return coefficient, g5_bias - c_bias @ coefficient


def fit_ridge(source, target, regularization):
    """Fit with standardized C channels and an unregularized intercept."""
    source_mean, target_mean = source.mean(0), target.mean(0)
    centered = source - source_mean
    std = centered.square().mean(0).sqrt()
    scale = torch.where(std > 0, std, 1.)
    x = centered / scale
    count = len(x)
    identity = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    coefficient = torch.linalg.solve(
        x.T @ x / count + regularization * identity,
        x.T @ (target - target_mean) / count,
    ) / scale[:, None]
    return coefficient, target_mean - source_mean @ coefficient


def affine_metrics(source, target, affine):
    weight, bias = affine
    residual = source @ weight + bias - target
    error = residual.square().sum(0)
    energy = target.square().sum(0)

    def relative_l2(squared_error, squared_reference):
        return float((squared_error / squared_reference).sqrt()) if squared_reference > 0 else None

    return dict(mse=float(error.mean() / len(source)),
                relative_l2=relative_l2(error.sum(), energy.sum()),
                channel_mse=(error / len(source)).tolist(),
                channel_relative_l2=[relative_l2(e, y) for e, y in zip(error, energy)])


@contextmanager
def reuse_c_projection(model, affine):
    """Temporarily rebuild G5 head 0's projection from C's spatial map in FP32 eval."""
    c_projection = model.frontend.projection
    g5_projection = model.refiner.heads[0].projection
    device = g5_projection.weight.device
    weight = torch.as_tensor(affine['weight'], dtype=torch.float32, device=device)
    bias = torch.as_tensor(affine['bias'], dtype=torch.float32, device=device)
    if (weight.shape != (g5_projection.out_channels, c_projection.out_channels)
            or bias.shape != (g5_projection.out_channels,)
            or not (torch.isfinite(weight).all() and torch.isfinite(bias).all())):
        raise ValueError('Expected a finite C-to-G5 affine with matching channel counts')
    kernel = weight[:, :, None, None]
    cached = None
    stats = dict(c_projections=0, g5_reconstructions=0)

    def capture(_module, _inputs, output):
        nonlocal cached
        cached = output
        stats['c_projections'] += 1

    def clear(_module, _inputs, _output):
        nonlocal cached
        cached = None

    def reconstruct(source):
        nonlocal cached
        if model.training or torch.is_grad_enabled():
            raise RuntimeError('C projection reuse requires eval mode and disabled gradients')
        if cached is None:
            raise RuntimeError('Expected C projection in the same detector forward')
        c_features, cached = cached, None
        if (c_features.shape[0] != source.shape[0] or c_features.shape[2:] != source.shape[2:]
                or c_features.device != device or c_features.dtype != torch.float32):
            raise RuntimeError('Expected aligned C and G5 projection grids in FP32')
        stats['g5_reconstructions'] += 1
        return F.conv2d(c_features, kernel, bias)

    previous_forward = vars(g5_projection).get('forward')
    with c_projection.register_forward_hook(capture), model.register_forward_hook(clear, always_call=True):
        g5_projection.forward = reconstruct
        try:
            yield stats
        finally:
            if previous_forward is None:
                del g5_projection.forward
            else:
                g5_projection.forward = previous_forward


@torch.inference_mode()
def collect_activations(model, projections, preprocess, image_root, records, args, generator):
    from PIL import Image

    c_rows, g5_rows = [], []
    for start in range(0, len(records), args.batch_size):
        batch = []
        for record in records[start:start + args.batch_size]:
            with Image.open(image_root / record['file_name']) as image:
                batch.append(preprocess(image.convert('RGB')))
        images = torch.stack(batch).to(args.device)
        features = model.encoder(model.backbone(images))[0]
        if images.shape[1:] != (3, 640, 640) or features.shape[1:] != (256, 80, 80):
            raise ValueError('Expected 640px images and 256-channel stride-8 encoder features')
        points = torch.stack([
            torch.randperm(80 * 80, generator=generator)[:args.points_per_image]
            for _ in batch
        ]).to(features.device)
        batch_indices = torch.arange(len(batch), device=features.device)[:, None]
        for projection, destination in zip(projections, (c_rows, g5_rows)):
            grid = projection(features).flatten(2).transpose(1, 2)
            destination.append(grid[batch_indices, points].flatten(0, 1).cpu().double())
    samples = torch.cat(c_rows), torch.cat(g5_rows)
    if not all(torch.isfinite(sample).all() for sample in samples):
        raise ValueError('Expected finite C and G5 activations')
    return samples


def run(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if (args.batch_size < 1 or min(args.fit_images, args.holdout_images) < 1
            or not 1 <= args.points_per_image <= 80 * 80
            or not math.isfinite(args.ridge) or args.ridge <= 0):
        raise ValueError('Expected positive batches, split sizes, point counts and finite ridge strength')
    torch.set_num_threads(4)
    spec = archive.read_spec(args.model_spec)
    source = Path(spec['source'])
    sys.path.insert(0, str(source))
    loader = archive.frozen_module('tools.benchmark_query_variants', source)
    model, _, loaded = loader.load_model(spec)
    cfg = archive.frozen_module('src.core', source).YAMLConfig(spec['config']).yaml_cfg
    compose = archive.frozen_module('src.data.transforms.container', source).Compose
    preprocess = compose(deepcopy(cfg['val_dataloader']['dataset']['transforms']['ops']))
    train_data = cfg['train_dataloader']['dataset']
    image_manifest = Path(train_data['ann_file']).resolve()
    image_root = Path(train_data['img_folder']).resolve()
    images = read_images(image_manifest)
    fit, holdout = split_images(images, args.fit_images, args.holdout_images, args.seed)

    model.eval().requires_grad_(False)
    projections = model.frontend.projection, model.refiner.heads[0].projection
    if (model.feature_level != 0 or model.encoder.out_strides[0] != 8
            or [tuple(projection.weight.shape) for projection in projections]
            != [(32, 256, 1, 1), (64, 256, 1, 1)]):
        raise ValueError('Expected C and G5 head 0 to project the same stride-8 features')
    fixed = weight_affine(*projections)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for module in (model.backbone, model.encoder, *projections):
        module.float().to(args.device)

    generator = torch.Generator().manual_seed(args.seed)
    fit_rows = collect_activations(model, projections, preprocess, image_root, fit, args, generator)
    ridge = fit_ridge(*fit_rows, args.ridge)
    fit_mean = torch.zeros_like(ridge[0]), fit_rows[1].mean(0)
    holdout_rows = collect_activations(model, projections, preprocess, image_root, holdout, args, generator)
    report = dict(model_spec=spec, loaded=loaded, image_manifest=str(image_manifest),
        device=args.device, seed=args.seed, feature_stride=8, points_per_image=args.points_per_image,
        preprocessing='Archived validation transforms applied to training images',
        activation_precision='FP32 without TF32', fit_precision='CPU FP64',
        ridge_strength=args.ridge, ridge_standardization='Fit split only',
        activation_ridge_affine=dict(weight=ridge[0].T.tolist(), bias=ridge[1].tolist()),
        relative_l2_reference='Uncentered holdout teacher norm; fit_mean isolates mean prediction',
        holdout_metrics=dict(weight_pinv=affine_metrics(*holdout_rows, fixed),
                             activation_ridge=affine_metrics(*holdout_rows, ridge),
                             fit_mean=affine_metrics(*holdout_rows, fit_mean)),
        interpretation='Dense-grid projection activations, without GT supervision, AP or speed measurement')
    for name, records, rows in (('fit', fit, fit_rows), ('holdout', holdout, holdout_rows)):
        report[name] = dict(image_ids=[image['id'] for image in records], sampled_points=len(rows[0]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Projection diagnostics saved to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--fit-images', type=int, default=64)
    parser.add_argument('--holdout-images', type=int, default=32)
    parser.add_argument('--points-per-image', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--ridge', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    run(parser.parse_args())
