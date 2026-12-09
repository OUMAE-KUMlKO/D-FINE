#!/usr/bin/env python3
"""Fit only the first wide G5 encoder to the retained EMA's pre-gate evidence."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive
from tools import profile_shared_g5_inference as stage1
from tools.diagnose_c_g5_projection import read_images, split_images
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_wide_band import _band_geometry, encode_wide_band
from tools.validate_shared_g5_fastpath import state_stamp

FIT_IMAGES, HOLDOUT_IMAGES, WORLD_SIZE = 128, 32, 8
SEED, LR, CLIP = 0, 5e-5, .1
STEP_PX, WIDE_CHUNK_SIZE, BUCKETS = 2., 128, (32, 64, 128)
IMAGE_SIZE = (640, 640)
COMPONENTS = ('projection', 'strip_encoder', 'edge_fusion')
METHOD = 'g5_wide_encoder_calibration'


class TeacherSample(NamedTuple):
    source: torch.Tensor
    grid: torch.Tensor
    point_valid: torch.Tensor
    batch_indices: torch.Tensor
    target: torch.Tensor


def image_split(manifest, expected_images=None):
    images = read_images(manifest)
    if expected_images is not None and len(images) != expected_images:
        raise ValueError(f'Expected the native training index of {expected_images} images')
    return split_images(images, FIT_IMAGES, HOLDOUT_IMAGES, SEED)


@torch.no_grad()
def capture_teacher_sample(teacher, *inputs):
    head = teacher.refiner.heads[0]
    module = sys.modules[type(head).__module__]
    captured, sources = [], []
    handle = head.projection.register_forward_pre_hook(lambda _module, args: sources.append(args[0]))
    try:
        with G5CacheDiagnostic(teacher, 'shared_evidence') as cache:
            original = module.encode_distribution_candidates

            def encode(*args, **kwargs):
                encoded = original(*args, **kwargs)
                if args[4] is head.strip_encoder:
                    captured.append((*args[1:4], encoded))
                return encoded

            module.encode_distribution_candidates = encode
            try:
                teacher(*inputs)
            finally:
                module.encode_distribution_candidates = original
    finally:
        handle.remove()
    if len(captured) != 1 or len(sources) != 1 or cache.report()['layers'][0]['encode_calls'] != 1:
        raise RuntimeError('Expected exactly one shared first-layer evidence tensor')
    sample = TeacherSample(*(tensor.detach().cpu() for tensor in (sources[0], *captured[0])))
    if any(tensor.is_inference() or tensor.requires_grad for tensor in sample):
        raise RuntimeError('Expected ordinary detached teacher tensors for student backward')
    if any(tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()
           for tensor in (sample.source, sample.grid, sample.target)):
        raise RuntimeError('Expected finite FP32 teacher inputs and evidence')
    return sample


class WideEncoder(nn.Module):
    def __init__(self, head, image_size=IMAGE_SIZE):
        super().__init__()
        for name in COMPONENTS:
            module = deepcopy(getattr(head, name)).eval().requires_grad_(True)
            if any(isinstance(layer, nn.modules.batchnorm._BatchNorm) for layer in module.modules()):
                raise ValueError('Expected stateless calibration layers without batch normalization')
            setattr(self, name, module)
        self.hidden_dim = head.hidden_dim
        self.num_points = head.num_points
        self.query_chunk_size = head.query_chunk_size
        self.image_size = image_size
        self.fallback_encode = sys.modules[type(head).__module__].encode_distribution_candidates

    def forward(self, source, grid, point_valid, batch_indices):
        return encode_wide_band(self.projection(source), grid, point_valid, batch_indices,
            self.strip_encoder, self.edge_fusion, self.hidden_dim, self.num_points, self.query_chunk_size,
            step_px=STEP_PX, image_size=self.image_size, fallback_encode=self.fallback_encode,
            buckets=BUCKETS, wide_chunk_size=WIDE_CHUNK_SIZE)


def fallback_mask(grid, point_valid, image_size):
    edges = torch.arange(grid.shape[1], device=grid.device)
    vertical = edges.remainder(2) == 0
    outward = torch.where(edges < 2, -1, 1)
    lengths = _band_geometry(grid, point_valid, image_size, STEP_PX, vertical, outward)[2]
    return lengths.amax(dim=1) > BUCKETS[-1]


def relative_squared_error(prediction, target):
    return (prediction - target).square().sum() / target.square().sum().clamp_min(1e-12)


def holdout_error_sums(prediction, target, fallback):
    prediction, target = prediction.double(), target.double()
    rows = []
    for selected in (slice(None), ~fallback, fallback):
        candidate, reference = prediction[selected], target[selected]
        rows.append(torch.stack((
            reference.new_tensor(len(reference)), reference.new_tensor(reference.numel()),
            (candidate - reference).square().sum(), reference.square().sum(),
            candidate.square().sum(), (candidate * reference).sum(),
        )))
    return torch.stack(rows)


def summarize_errors(errors):
    report = {}
    for name, (queries, count, error, target_energy, output_energy, dot) in zip(
        ('all', 'wide', 'fallback'), errors.tolist()
    ):
        report[name] = dict(queries=int(queries), rmse=math.sqrt(error / count) if count else None,
            relative_rmse=math.sqrt(error / target_energy) if target_energy else None,
            cosine_similarity=dot / math.sqrt(target_energy * output_energy)
                if target_energy and output_energy else None)
    return report


def calibrated_state(teacher, student):
    updates = {f'refiner.heads.0.{name}': value for name, value in student.state_dict().items()}
    original = teacher.state_dict()
    if any(name not in original or original[name].shape != value.shape or original[name].dtype != value.dtype
           for name, value in updates.items()):
        raise ValueError('Calibration tensors do not match original first-layer model keys')
    state = {name: updates.get(name, value).detach().cpu() for name, value in original.items()}
    return state, sorted(updates)


def collect_samples(teacher, preprocess, image_root, records, device):
    from PIL import Image

    samples = []
    for record in records:
        with Image.open(image_root / record['file_name']) as image:
            images = preprocess(image.convert('RGB')).unsqueeze(0).to(device)
        if images.shape != (1, 3, *IMAGE_SIZE) or images.dtype != torch.float32:
            raise ValueError('Expected one 640x640 FP32 training image per rank')
        sample = capture_teacher_sample(teacher, images)
        if sample.target.shape != (300, 4, 33, 64):
            raise ValueError('Expected first-G5 evidence for 300 queries, four edges and 33 candidates')
        samples.append(sample)
    return samples


@torch.no_grad()
def evaluate_holdout(student, samples, device):
    totals = torch.zeros(3, 6, dtype=torch.float64, device=device)
    for sample in samples:
        source, grid, mask, rows, target = (tensor.to(device) for tensor in sample)
        prediction = student(source, grid, mask, rows)
        totals += holdout_error_sums(prediction, target, fallback_mask(grid, mask, IMAGE_SIZE))
    torch.distributed.all_reduce(totals)
    if not bool(torch.isfinite(totals).all()) or int(totals[0, 0]) != HOLDOUT_IMAGES * 300:
        raise RuntimeError('Incomplete or nonfinite holdout evidence measurements')
    return summarize_errors(totals)


def train_pass(student, parallel, optimizer, samples, device):
    losses = torch.zeros((), dtype=torch.float64, device=device)
    gradient_norms = []
    for sample in samples:
        source, grid, mask, rows, target = (tensor.to(device) for tensor in sample)
        optimizer.zero_grad(set_to_none=True)
        loss = relative_squared_error(parallel(source, grid, mask, rows), target)
        loss.backward()
        if any(parameter.grad is None for parameter in student.parameters()):
            raise RuntimeError('All three first-layer calibration modules must receive gradients')
        gradient_norms.append(float(torch.nn.utils.clip_grad_norm_(
            student.parameters(), CLIP, error_if_nonfinite=True)))
        optimizer.step()
        losses += loss.detach()
    torch.distributed.all_reduce(losses)
    if not bool(torch.isfinite(losses)):
        raise RuntimeError('Nonfinite calibration loss')
    return dict(steps=len(samples), relative_squared_error=float(losses) / (WORLD_SIZE * len(samples)),
                gradient_norm_min=min(gradient_norms), gradient_norm_max=max(gradient_norms))


def run(args, output, spec, rank, device):
    # Match the evaluation backend used for the retained wide-band reference.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    entry = stage1.benchmark_entry()
    teacher, _, loaded = entry.load_model(spec)
    teacher.float().to(device).eval().requires_grad_(False)
    if not loaded['strict_load'] or loaded['component'] != 'ema.module' or loaded['state_tensors'] != 1284:
        raise ValueError('Calibration requires the complete retained EMA teacher')
    teacher.checkpoint_strips = False
    head = teacher.refiner.heads[0]
    if len(teacher.refiner.heads) != 6 or head.query_chunk_size != 32:
        raise ValueError('Expected six shared G5 heads with the original fallback chunk32')
    teacher_before = state_stamp(teacher)
    student = WideEncoder(head)
    parallel = DistributedDataParallel(student, device_ids=[device.index], broadcast_buffers=False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=1e-4)
    initial_student = {name: value.detach().clone() for name, value in student.named_parameters()}

    from src.core import YAMLConfig
    from src.data.transforms.container import Compose

    cfg = YAMLConfig(spec['config']).yaml_cfg
    preprocess = Compose(deepcopy(cfg['val_dataloader']['dataset']['transforms']['ops']))
    train_data = cfg['train_dataloader']['dataset']
    manifest, image_root = Path(train_data['ann_file']), Path(train_data['img_folder'])
    fit, holdout = image_split(manifest, expected_images=6471)
    rank_fit = fit[rank::WORLD_SIZE]
    fit_samples = collect_samples(teacher, preprocess, image_root, rank_fit[:2] if args.preflight else rank_fit, device)
    if rank == 0:
        print(f'Cached {len(fit_samples)} FP32 fit samples per rank', flush=True)
    protocol = dict(training_method=METHOD, source_checkpoint=spec['checkpoint'], source_component='ema.module',
        initialization_component='ema', evaluation_component='model', source_metadata=loaded['checkpoint_metadata'],
        cache_mode='shared_evidence', evidence_mode='wide_band', wide_band_step_px=STEP_PX,
        wide_chunk_size=WIDE_CHUNK_SIZE, fallback_chunk_size=head.query_chunk_size,
        trainable_components=list(COMPONENTS), trainable_parameters=sum(p.numel() for p in student.parameters()),
        training_target='teacher first-layer pre-gate evidence at the identical native grid',
        loss='squared evidence error divided by teacher evidence energy', clip_grad_norm=CLIP,
        optimizer='AdamW', learning_rate=LR, weight_decay=1e-4, precision='fp32_no_tf32',
        indexes=dict(fit=[record['id'] for record in fit], holdout=[record['id'] for record in holdout]),
        image_manifest=str(manifest), seed=SEED, world_size=WORLD_SIZE, per_rank_batch_size=1,
        fit_steps_per_pass=FIT_IMAGES // WORLD_SIZE, ordinary_queries=300, shared_g5_heads=6,
        candidates_per_edge=33, new_ema=False)
    if args.preflight:
        report = train_pass(student, parallel, optimizer, fit_samples, device)
        changed = any(not torch.equal(value, initial_student[name]) for name, value in student.named_parameters())
        if (report['steps'] != 2 or report['gradient_norm_max'] <= 0 or not changed
                or state_stamp(teacher) != teacher_before):
            raise RuntimeError('Two-step calibration preflight failed the gradient or frozen teacher check')
        if rank == 0:
            archive.write_json(output/'preflight.json', dict(passed=True, updates_discarded=True,
                teacher_unchanged=True, fit=report, protocol=protocol))
        return

    holdout_samples = collect_samples(teacher, preprocess, image_root, holdout[rank::WORLD_SIZE], device)
    initial = evaluate_holdout(student, holdout_samples, device)
    if rank == 0:
        archive.write_json(output/'initial_holdout.json', dict(passed=True, holdout=initial, protocol=protocol))
        print(json.dumps(dict(initial_holdout=initial)), flush=True)
    for pass_number in range(1, args.passes + 1):
        fit_stats = train_pass(student, parallel, optimizer, fit_samples, device)
        metrics = evaluate_holdout(student, holdout_samples, device)
        if state_stamp(teacher) != teacher_before:
            raise RuntimeError('The EMA teacher changed during calibration')
        if rank == 0:
            state, calibrated_names = calibrated_state(teacher, student)
            if len(state) != 1284:
                raise RuntimeError('Expected the full raw 1284-tensor calibrated model')
            checkpoint = output/f'pass_{pass_number:02d}.pth'
            row = dict(passed=True, calibration_pass=pass_number, completed_passes=pass_number,
                teacher_unchanged=True, holdout_before=initial, holdout_after=metrics, fit=fit_stats,
                checkpoint=str(checkpoint), calibrated_names=calibrated_names, **protocol)
            torch.save(dict(model=state, **row), checkpoint)
            archive.write_json(checkpoint.with_suffix('.json'), row)
            print(json.dumps(dict(calibration_pass=pass_number, fit=fit_stats, holdout=metrics)), flush=True)
        torch.distributed.barrier()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--passes', type=int, default=2)
    parser.add_argument('--preflight', action='store_true', help='Run exactly two disposable DDP updates')
    args = parser.parse_args(argv)
    if args.passes < 1:
        parser.error('--passes must be positive')
    if int(os.environ.get('WORLD_SIZE', '1')) != WORLD_SIZE:
        raise ValueError('Run calibration with torchrun on one complete eight-GPU node')
    output = Path(args.output_dir).resolve()
    if ((args.preflight and (output/'preflight.json').exists())
            or (not args.preflight and ((output/'initial_holdout.json').exists() or any(output.glob('pass_*.pth'))))):
        raise FileExistsError(f'Refusing to replace an existing calibration result in {output}')
    spec = archive.read_spec(args.model_spec)
    if Path(spec['source']) != ROOT:
        raise ValueError('Run the calibration from the frozen source selected in the EMA spec')

    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.distributed.init_process_group(backend='nccl')
    try:
        rank = torch.distributed.get_rank()
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        torch.distributed.barrier()
        run(args, output, spec, rank, device)
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
