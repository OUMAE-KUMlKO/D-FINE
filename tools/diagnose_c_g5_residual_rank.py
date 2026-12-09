#!/usr/bin/env python3
"""Measure how many fit-ranked residual directions recover held-out G5 activations."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive
from tools.diagnose_c_g5_projection import collect_activations, fit_ridge, read_images, split_images


def residual_rank_metrics(fit, holdout, regularization, ranks):
    fit_c, fit_g5 = fit
    holdout_c, holdout_g5 = holdout
    coefficient, bias = fit_ridge(fit_c, fit_g5, regularization)
    fit_error = fit_g5 - (fit_c @ coefficient + bias)
    error_mean = fit_error.mean(0)
    centered_fit_error = fit_error - error_mean
    eigenvalues, eigenvectors = torch.linalg.eigh(centered_fit_error.T @ centered_fit_error / len(fit_error))
    eigenvalues = eigenvalues.clamp_min(0)
    total_fit_residual_energy = eigenvalues.sum()

    holdout_error = holdout_g5 - (holdout_c @ coefficient + bias)
    centered_holdout_error = holdout_error - error_mean
    fit_mean_mse = (holdout_g5 - fit_g5.mean(0)).square().mean()
    teacher_mean_square = holdout_g5.square().mean()

    def metrics(error, fit_residual_energy_fraction):
        mse = error.square().mean()
        return dict(mse=float(mse), relative_l2=float((mse / teacher_mean_square).sqrt()),
                    unexplained_variation_fraction=float(mse / fit_mean_mse),
                    fit_residual_energy_fraction=fit_residual_energy_fraction)

    results = {0: metrics(holdout_error, 0.)}
    for rank in ranks:
        basis = eigenvectors[:, -rank:]
        correction = (centered_holdout_error @ basis) @ basis.T
        fit_coverage = float(eigenvalues[-rank:].sum() / total_fit_residual_energy)
        results[rank] = metrics(centered_holdout_error - correction, fit_coverage)
    report = dict(fit_mean_mse=float(fit_mean_mse), by_extra_channels=results)
    if 16 in ranks:
        report.update(activation_ridge_affine=dict(weight=coefficient.T.tolist(), bias=bias.tolist()),
                      residual_basis_16=eigenvectors[:, -16:].tolist(),
                      fit_residual_mean=error_mean.tolist())
    return report


def run(model_spec, destination):
    output = Path(destination).resolve()
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    spec = archive.read_spec(model_spec)
    source = Path(spec['source'])
    sys.path.insert(0, str(source))
    loader = archive.frozen_module('tools.benchmark_query_variants', source)
    model, _, loaded = loader.load_model(spec)
    cfg = archive.frozen_module('src.core', source).YAMLConfig(spec['config']).yaml_cfg
    compose = archive.frozen_module('src.data.transforms.container', source).Compose
    preprocess = compose(deepcopy(cfg['val_dataloader']['dataset']['transforms']['ops']))
    train_data = cfg['train_dataloader']['dataset']
    manifest = Path(train_data['ann_file']).resolve()
    image_root = Path(train_data['img_folder']).resolve()
    fit, holdout = split_images(read_images(manifest), 64, 32, seed=0)

    model.float().eval().requires_grad_(False)
    projections = model.frontend.projection, model.refiner.heads[0].projection
    if (model.feature_level != 0 or model.encoder.out_strides[0] != 8
            or [tuple(projection.weight.shape) for projection in projections]
            != [(32, 256, 1, 1), (64, 256, 1, 1)]):
        raise ValueError('Expected C and G5 head 0 to project the same stride-8 features')
    settings = SimpleNamespace(device='cpu', batch_size=4, points_per_image=512)
    generator = torch.Generator().manual_seed(0)
    sample_started = time.monotonic()
    first = collect_activations(model, projections, preprocess, image_root, fit[:8], settings, generator)
    elapsed = time.monotonic() - sample_started
    estimate = time.monotonic() - started + elapsed / 8 * (len(fit) + len(holdout) - 8)
    print(f'Projected CPU runtime from the first eight images is {estimate:.0f} seconds.', flush=True)
    if estimate > 300:
        raise RuntimeError('Stopped after eight images because the CPU runtime estimate exceeds five minutes')
    remainder = collect_activations(model, projections, preprocess, image_root, fit[8:], settings, generator)
    fit_rows = tuple(torch.cat((initial, rest)) for initial, rest in zip(first, remainder))
    holdout_rows = collect_activations(model, projections, preprocess, image_root, holdout, settings, generator)
    metrics = residual_rank_metrics(fit_rows, holdout_rows, 1e-4, (4, 8, 16, 24))
    report = dict(model_spec=spec, loaded=loaded, image_manifest=str(manifest),
        seed=0, points_per_image=512, batch_size=4, cpu_threads=torch.get_num_threads(),
        ridge_strength=1e-4, preprocessing='Archived validation transforms on training images',
        activation_precision='CPU FP32', fit_precision='CPU FP64',
        variation_reference='Holdout MSE of predicting the fit split teacher mean',
        fit=dict(image_ids=[row['id'] for row in fit], points=len(fit_rows[0])),
        holdout=dict(image_ids=[row['id'] for row in holdout], points=len(holdout_rows[0])),
        elapsed_seconds=time.monotonic() - started, **metrics)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: metrics[key] for key in ('fit_mean_mse', 'by_extra_channels')},
                     indent=2, allow_nan=False), flush=True)
    print(f'Residual rank report saved to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.model_spec, args.output)
