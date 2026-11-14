#!/usr/bin/env python3
"""Compare boundary ranking with original Top300 or geometric soft ranking.

Selection sees predictions only. GT enters CPU diagnostics after each completed
forward/evaluation batch. Both modes use the same parameters and postprocessor.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


EXPECTED_IMAGES = 548
NUM_QUERIES = 300
POOL_SIZE = 1200
THRESHOLDS = (.5, .75)
STAT_NAMES = ('AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large',
              'AR_maxDets_1', 'AR_maxDets_10', 'AR_maxDets_100',
              'AR_small', 'AR_medium', 'AR_large')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _finish_moments(count, total, square, absolute, minimum, maximum):
    mean = total / count if count else None
    return dict(count=count, sum=total, sum_square=square, sum_abs=absolute,
                mean=mean, std=max(0., square / count - mean * mean) ** .5 if count else None,
                mean_abs=absolute / count if count else None,
                min=minimum, max=maximum,
                max_abs=max(abs(minimum), abs(maximum)) if count else None)


def _moments(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    require(bool(np.isfinite(values).all()), 'Nonfinite diagnostic values')
    return _finish_moments(len(values), float(values.sum()), float(np.square(values).sum()),
                           float(np.abs(values).sum()), float(values.min()) if len(values) else None,
                           float(values.max()) if len(values) else None)


def _combine_moments(items):
    nonempty = [item for item in items if item['count']]
    return _finish_moments(sum(item['count'] for item in items), sum(item['sum'] for item in items),
                           sum(item['sum_square'] for item in items), sum(item['sum_abs'] for item in items),
                           min(item['min'] for item in nonempty) if nonempty else None,
                           max(item['max'] for item in nonempty) if nonempty else None)


def _validate_selection(selected, count, num_queries):
    require(selected.ndim == 1 and len(selected) == num_queries and selected.dtype == torch.long,
            'Expected one Long[num_queries] selection')
    require(bool(((selected >= 0) & (selected < count)).all()), 'Selected indices out of range')
    require(len(selected.unique()) == num_queries, 'Selected query indices must be unique')


def _iou(boxes, gt_boxes):
    size, gt_size = boxes[:, 2:].clamp_min(0), gt_boxes[:, 2:].clamp_min(0)
    lower = torch.maximum((boxes[:, :2] - size / 2)[:, None], (gt_boxes[:, :2] - gt_size / 2)[None])
    upper = torch.minimum((boxes[:, :2] + size / 2)[:, None], (gt_boxes[:, :2] + gt_size / 2)[None])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    union = size.prod(-1)[:, None] + gt_size.prod(-1)[None] - intersection
    return (intersection / union.clamp_min(torch.finfo(boxes.dtype).tiny)).clamp(0, 1)


@torch.no_grad()
def image_statistics(boxes, base_logits, logits, selected, gt_boxes, gt_area, num_queries=300,
                     previous_selected=None, penalty=None, preserve_native_anchors=True,
                     representative_indices=None):
    """Pure post-selection statistics; geometry is normalized cxcywh.

    Coverage uses every qualifying candidate-GT edge. Duplicate counts instead
    assign each candidate to its highest-IoU GT (first GT on a tie).
    """
    boxes, base_logits, logits, gt_boxes, gt_area = [
        value.detach().cpu().float() for value in (boxes, base_logits, logits, gt_boxes, gt_area)]
    selected = selected.detach().cpu()
    count = len(boxes)
    require(count >= num_queries and boxes.shape == (count, 4), 'Invalid candidate boxes')
    require(gt_boxes.shape == (len(gt_area), 4), 'GT box/area dimensions disagree')
    require(base_logits.shape == logits.shape and len(logits) == count, 'Candidate score dimensions disagree')
    require(bool(torch.isfinite(boxes).all() and torch.isfinite(gt_boxes).all()), 'Nonfinite boxes')
    _validate_selection(selected, count, num_queries)
    chosen = torch.zeros(count, dtype=torch.bool)
    chosen[selected] = True
    indices = dict(original_top300=torch.arange(num_queries), boundary_top300=selected,
                   pool1200=torch.arange(count), incoming=selected[selected >= num_queries],
                   outgoing=torch.arange(num_queries)[~chosen[:num_queries]])
    iou = _iou(boxes, gt_boxes)
    if len(gt_boxes):
        best, owner = iou.max(1)
    else:
        best, owner = torch.zeros(count), torch.full((count,), -1, dtype=torch.long)
    coverage = {}
    for threshold in THRESHOLDS:
        hit = iou >= threshold
        original, current, pool = hit[:num_queries].any(0), hit[selected].any(0), hit.any(0)
        coverage[f'{threshold:.2f}'] = {}
        for name, mask in (('all', torch.ones(len(gt_area), dtype=torch.bool)), ('small', gt_area < 32**2)):
            gained, lost = int((current & ~original & mask).sum()), int((original & ~current & mask).sum())
            coverage[f'{threshold:.2f}'][name] = dict(
                gt_total=int(mask.sum()), original=int((original & mask).sum()),
                selected=int((current & mask).sum()), pool=int((pool & mask).sum()),
                gained=gained, lost=lost, net=gained - lost)
    cohorts = {}
    for name, index in indices.items():
        thresholds = {}
        for threshold in THRESHOLDS:
            matching = owner[index][best[index] >= threshold]
            hits, unique = len(matching), len(matching.unique())
            thresholds[f'{threshold:.2f}'] = dict(hit_candidates=hits, nearest_hit_gt=unique,
                                                  duplicates=hits - unique)
        cohorts[name] = dict(count=len(index), best_gt_iou=_moments(best[index].numpy()), thresholds=thresholds)
    base_score, enhanced_score = base_logits.amax(-1), logits.amax(-1)
    base_sorted, enhanced_sorted = base_score.sort(descending=True).values, enhanced_score.sort(descending=True).values
    scores = dict(class_logit_residual=_moments((logits - base_logits).numpy()),
                  selection_score_residual=_moments((enhanced_score - base_score).numpy()),
                  base_cutoff=float(base_sorted[num_queries - 1]), enhanced_cutoff=float(enhanced_sorted[num_queries - 1]),
                  base_top300_gap=float(base_sorted[num_queries - 1] - base_sorted[num_queries]) if count > num_queries else None,
                  enhanced_top300_gap=float(enhanced_sorted[num_queries - 1] - enhanced_sorted[num_queries]) if count > num_queries else None)
    result = dict(pool_size=count, num_queries=num_queries, gt_count=len(gt_boxes),
                  small_gt_count=int((gt_area < 32**2).sum()), replacement_count=len(indices['incoming']),
                  scores=scores, coverage=coverage, cohorts=cohorts)
    if previous_selected is not None:
        previous = previous_selected.detach().cpu()
        _validate_selection(previous, count, num_queries)
        anchors = previous[previous < num_queries]
        anchor_losses = int((~torch.isin(anchors, selected)).sum())
        if preserve_native_anchors:
            require(anchor_losses == 0, 'Trusted anchors were removed')
        penalty = torch.zeros(count) if penalty is None else penalty.detach().cpu().float()
        require(penalty.shape == (count,) and bool(torch.isfinite(penalty).all() and (penalty >= 0).all()),
                'Invalid selection penalty')
        comparison = {}
        for threshold in THRESHOLDS:
            hit = iou >= threshold
            old, current = hit[previous].any(0), hit[selected].any(0)
            comparison[f'{threshold:.2f}'] = {}
            for name, mask in (('all', torch.ones(len(gt_area), dtype=torch.bool)), ('small', gt_area < 32**2)):
                gained, lost = int((current & ~old & mask).sum()), int((old & ~current & mask).sum())
                comparison[f'{threshold:.2f}'][name] = dict(
                    gt_total=int(mask.sum()), previous=int((old & mask).sum()), selected=int((current & mask).sum()),
                    gained=gained, lost=lost, net=gained - lost)
        nonzero = penalty.nonzero(as_tuple=True)[0]
        result.update(coverage_against_previous=comparison,
                      changed_count=int((~torch.isin(selected, previous)).sum()),
                      penalty_count=len(nonzero), trusted_anchor_count=len(anchors),
                      trusted_anchors_preserved=anchor_losses == 0, native_retained_anchor_loss_count=anchor_losses,
                      previous_selected_indices=previous.tolist(), selected_indices=selected.tolist(),
                      penalized_indices=nonzero.tolist(), penalty_values=penalty[nonzero].tolist())
        if representative_indices is not None:
            representatives = representative_indices.detach().cpu()
            require(representatives.ndim == 1 and representatives.dtype == torch.long
                    and len(representatives.unique()) == len(representatives)
                    and bool(torch.isin(representatives, previous).all()), 'Invalid representative indices')
            require(bool(torch.isin(representatives, selected).all()), 'A selected representative was removed')
            result.update(representative_indices=representatives.tolist(), representative_count=len(representatives),
                          representatives_preserved=True)
    return result


def aggregate_records(records):
    if not records:
        return {'images': 0}
    replacements = [record['replacement_count'] for record in records]
    distribution = _moments(replacements)
    values, counts = np.unique(replacements, return_counts=True)
    distribution.update(histogram={str(int(value)): int(count) for value, count in zip(values, counts)},
                        p50=float(np.percentile(replacements, 50)), p90=float(np.percentile(replacements, 90)),
                        p99=float(np.percentile(replacements, 99)), images_with_replacements=sum(value > 0 for value in replacements))
    coverage = {}
    for threshold in records[0]['coverage']:
        coverage[threshold] = {}
        for stratum in ('all', 'small'):
            values = {key: sum(record['coverage'][threshold][stratum][key] for record in records)
                      for key in records[0]['coverage'][threshold][stratum]}
            for key in ('original', 'selected', 'pool'):
                values[key + '_recall'] = values[key] / values['gt_total'] if values['gt_total'] else None
            coverage[threshold][stratum] = values
    cohorts = {}
    for name in records[0]['cohorts']:
        parts = [record['cohorts'][name] for record in records]
        cohorts[name] = dict(count=sum(part['count'] for part in parts),
                             best_gt_iou=_combine_moments([part['best_gt_iou'] for part in parts]),
                             thresholds={threshold: {key: sum(part['thresholds'][threshold][key] for part in parts)
                                                     for key in parts[0]['thresholds'][threshold]}
                                         for threshold in parts[0]['thresholds']})
    scores = {name: _combine_moments([record['scores'][name] for record in records])
              for name in ('class_logit_residual', 'selection_score_residual')}
    for name in ('base_cutoff', 'enhanced_cutoff', 'base_top300_gap', 'enhanced_top300_gap'):
        scores[name] = _moments([record['scores'][name] for record in records if record['scores'][name] is not None])
    result = dict(images=len(records), replacement_count=distribution, coverage=coverage, cohorts=cohorts, scores=scores)
    if 'coverage_against_previous' in records[0]:
        require(all('coverage_against_previous' in record for record in records), 'Mixed comparison records')
        comparison = {}
        for threshold in records[0]['coverage_against_previous']:
            comparison[threshold] = {}
            for stratum in ('all', 'small'):
                values = {key: sum(record['coverage_against_previous'][threshold][stratum][key] for record in records)
                          for key in records[0]['coverage_against_previous'][threshold][stratum]}
                for key in ('previous', 'selected'):
                    values[key + '_recall'] = values[key] / values['gt_total'] if values['gt_total'] else None
                comparison[threshold][stratum] = values
        result.update(coverage_against_previous=comparison,
                      changed_count=_moments([record['changed_count'] for record in records]),
                      penalty_count=_moments([record['penalty_count'] for record in records]),
                      trusted_anchor_count=sum(record['trusted_anchor_count'] for record in records),
                      trusted_anchors_preserved=all(record['trusted_anchors_preserved'] for record in records),
                      native_retained_anchor_loss_count=sum(record.get('native_retained_anchor_loss_count', 0) for record in records))
        if 'representative_count' in records[0]:
            result.update(representative_count=sum(record['representative_count'] for record in records),
                          representatives_preserved=all(record['representatives_preserved'] for record in records))
        if 'penalty_explanation_verified' in records[0]:
            result['penalty_explanation_verified'] = all(record['penalty_explanation_verified'] for record in records)
    return result


def _replace_selection(output, selected):
    pool = output['pool']
    return dict(output, pool=dict(pool, selected_local=selected),
                content=pool['memory'].gather(1, selected[..., None].expand(-1, -1, pool['memory'].shape[-1])).detach(),
                boxes_unact=pool['coarse_unact'].gather(1, selected[..., None].expand(-1, -1, 4)).detach())


def original_top300(output, num_queries=300):
    """Prediction-only override: preserve all scores, parameters and pool values."""
    pool = output['pool']
    selected = torch.arange(num_queries, device=pool['memory'].device)[None].expand(len(pool['memory']), -1)
    return _replace_selection(output, selected)


class RetainedSoftOverride:
    """Call the frozen prediction-only rule; exclude audit/statistics from timing."""

    def __init__(self, strength=.5, iou_threshold=.8, num_queries=300, mode='retained_soft'):
        require(mode in ('retained_soft', 'representative_soft'), 'Unknown soft selection mode')
        self.strength, self.iou_threshold, self.num_queries = strength, iou_threshold, num_queries
        self.mode = mode
        self.events = []

    def __call__(self, frontend, inputs, output):
        if self.mode == 'retained_soft':
            from src.zoo.dfine.boundary_score import retained_set_selection as selector
        else:
            from src.zoo.dfine.boundary_score import representative_set_selection as selector, _representative_mask

        pool = output['pool']
        scores, previous = pool['logits'].amax(-1), pool['selected_local']
        if scores.is_cuda:
            torch.cuda.synchronize(scores.device)
        started = time.perf_counter()
        selected, penalty = selector(
            scores, pool['boxes'], previous, num_queries=self.num_queries,
            strength=self.strength, iou_threshold=self.iou_threshold)
        if scores.is_cuda:
            torch.cuda.synchronize(scores.device)
        self.events.append(((time.perf_counter() - started) * 1000, len(selected)))
        result = _replace_selection(output, selected)
        result['pool'].update(previous_selected=previous, selection_penalty=penalty)
        if self.mode == 'representative_soft':
            # Prediction-only audit, deliberately outside the selector timing.
            mask = _representative_mask(scores, pool['boxes'], previous,
                                        num_queries=self.num_queries, iou_threshold=self.iou_threshold)
            for row in range(len(selected)):
                representatives = previous[row][mask[row]]
                require(bool(torch.isin(representatives, selected[row]).all()), 'A selected representative was removed')
                penalized = (penalty[row] > 0).nonzero(as_tuple=True)[0]
                if len(penalized):
                    overlap = _iou(pool['boxes'][row, penalized].float(), pool['boxes'][row, representatives].float())
                    higher = ((scores[row, representatives][None] > scores[row, penalized][:, None])
                              | ((scores[row, representatives][None] == scores[row, penalized][:, None])
                                 & (representatives[None] < penalized[:, None])))
                    cross_set = (representatives[None] < self.num_queries) != (penalized[:, None] < self.num_queries)
                    require(bool(((overlap >= self.iou_threshold) & higher & cross_set).any(-1).all()),
                            'Penalty lacks a retained higher-ranked cross-set representative')
            result['pool'].update(representative_mask=mask, penalty_explanation_verified=True)
        return result

    def timing(self):
        durations = [elapsed for elapsed, _ in self.events]
        return dict(batches=len(durations), mean_batch_ms=float(np.mean(durations)),
                    p95_batch_ms=float(np.percentile(durations, 95)),
                    amortized_ms_per_image=sum(durations) / sum(count for _, count in self.events),
                    scope=f'Additional {self.mode} selector only, CUDA synchronized before/after; excludes base frontend, output gathering, representative audit and CPU GT statistics.')


def normalized_gt(target, image_size):
    boxes = target['boxes']
    require(getattr(getattr(boxes, 'format', None), 'name', None) == 'XYXY', 'Expected validation XYXY box metadata')
    require(tuple(boxes.canvas_size) == tuple(image_size), 'GT canvas differs from resized image')
    boxes = boxes.as_subclass(torch.Tensor).detach().cpu().float().reshape(-1, 4)
    height, width = image_size
    return torch.cat(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]), -1) / torch.tensor([width, height, width, height])


class FrontendAudit:
    def __init__(self, mode, output_dir, progress):
        self.mode, self.output_dir, self.progress = mode, output_dir, progress
        self.pending_ids = self.pending_pool = None
        self.called = False
        self.image_ids, self.records = [], []
        self.next_progress = 50

    def start(self, image_ids):
        require(self.pending_ids is None, 'Previous validation batch unfinished')
        self.pending_ids, self.called = image_ids, False

    def __call__(self, frontend, inputs, output):
        require(self.pending_ids is not None and not self.called, 'Expected one frontend call per batch')
        require(not torch.is_grad_enabled() and not frontend.training, 'Expected eval/no_grad inference')
        memory, logits = inputs[:2]
        require(memory.dtype == logits.dtype == torch.float32, 'Expected FP32 frontend inputs')
        pool, selected = output['pool'], output['pool']['selected_local']
        require(pool['ids'].shape == (len(self.pending_ids), POOL_SIZE), 'Expected 1200 pool candidates')
        require(selected.shape == (len(self.pending_ids), NUM_QUERIES), 'Expected 300 decoder queries')
        require(torch.equal(pool['ids'][:, :NUM_QUERIES], logits.amax(-1).topk(NUM_QUERIES, 1).indices),
                'Pool prefix differs from original Top300')
        require(torch.equal(pool['memory'], memory.gather(1, pool['ids'][..., None].expand(-1, -1, memory.shape[-1]))),
                'Pool memory differs from original encoder memory')
        for row in selected:
            _validate_selection(row, POOL_SIZE, NUM_QUERIES)
        require(torch.equal(output['content'], pool['memory'].gather(1, selected[..., None].expand(-1, -1, memory.shape[-1]))),
                'Decoder content changed beyond candidate indices')
        require(torch.equal(output['boxes_unact'], pool['coarse_unact'].gather(1, selected[..., None].expand(-1, -1, 4))),
                'Decoder references changed beyond candidate indices')
        if self.mode == 'original_top300':
            require(torch.equal(selected, torch.arange(NUM_QUERIES, device=selected.device)[None].expand_as(selected)),
                    'Original selection did not preserve prefix order')
        else:
            self.pending_pool = {key: pool[key].detach().cpu() for key in ('boxes', 'base_logits', 'logits', 'selected_local')}
            if self.mode in ('retained_soft', 'representative_soft'):
                previous = pool['previous_selected']
                expected = pool['logits'].amax(-1).argsort(dim=1, descending=True, stable=True)[:, :NUM_QUERIES]
                require(torch.equal(previous, expected), 'Soft comparison must start from unchanged C ranking')
                penalty = pool['selection_penalty']
                require(penalty.shape == pool['ids'].shape, 'Unexpected penalty shape')
                if self.mode == 'retained_soft':
                    for old, current in zip(previous, selected):
                        require(bool(torch.isin(old[old < NUM_QUERIES], current).all()), 'Trusted anchors were removed')
                    require(not bool(penalty[:, :NUM_QUERIES].any()),
                            'Retained penalty must leave the native prefix unchanged')
                else:
                    self.pending_pool.update(representative_mask=pool['representative_mask'].detach().cpu(),
                                             penalty_explanation_verified=pool['penalty_explanation_verified'])
                self.pending_pool.update(previous_selected=previous.detach().cpu(),
                                         selection_penalty=penalty.detach().cpu())
        self.called = True

    def finish(self, targets, image_size, stream):
        require(self.called, 'Frontend was not observed')
        # GT is first accessed here, after model selection and postprocessing.
        if self.pending_pool is not None:
            for row, (image_id, target) in enumerate(zip(self.pending_ids, targets)):
                pool = self.pending_pool
                extra = (dict(previous_selected=pool['previous_selected'][row], penalty=pool['selection_penalty'][row])
                         if 'previous_selected' in pool else {})
                if self.mode == 'representative_soft':
                    extra.update(preserve_native_anchors=False,
                                 representative_indices=pool['previous_selected'][row][pool['representative_mask'][row]])
                record = image_statistics(pool['boxes'][row], pool['base_logits'][row], pool['logits'][row],
                                          pool['selected_local'][row], normalized_gt(target, image_size), target['area'], **extra)
                if self.mode == 'representative_soft':
                    record['penalty_explanation_verified'] = bool(pool['penalty_explanation_verified'])
                record['image_id'] = image_id
                self.records.append(record)
                stream.write(json.dumps(record, allow_nan=False) + '\n')
        else:
            for image_id in self.pending_ids:
                stream.write(json.dumps(dict(image_id=image_id, replacement_count=0,
                                             selected_original_prefix=True)) + '\n')
        stream.flush()
        self.image_ids.extend(self.pending_ids)
        self.pending_ids = self.pending_pool = None
        if len(self.image_ids) >= self.next_progress:
            self.progress(self)
            self.next_progress += 50


class AuditedLoader:
    def __init__(self, loader, audit, stream):
        self.loader, self.audit, self.stream = loader, audit, stream

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for samples, targets in self.loader:
            self.audit.start([int(target['image_id'].item()) for target in targets])
            yield samples, targets
            self.audit.finish(targets, samples.shape[-2:], self.stream)


def run(args):
    source = args.source.resolve(strict=True)
    require((source / 'src' / '__init__.py').is_file(), '--source must contain frozen src/')
    sys.path.insert(0, str(source))
    from src.core import YAMLConfig
    from src.solver.det_engine import evaluate

    for name, module in list(sys.modules.items()):
        if name == 'src' or name.startswith('src.'):
            require(Path(module.__file__).resolve().is_relative_to(source / 'src'), f'Imported {name} outside frozen source')
    require(not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1, 'Single-process evaluation required')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(0)
    cfg = YAMLConfig(str(args.config.resolve(strict=True)))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    val_cfg = cfg.yaml_cfg['val_dataloader']
    val_cfg.pop('batch_size', None)
    val_cfg.update(total_batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
    model = cfg.model
    require(type(model).__name__ == 'DFINEBoundaryScore' and model.frontend.use_boundary_score,
            'Expected the C boundary-score model')
    require(not getattr(model, 'requires_gt', False), 'Model must not require GT')
    require(getattr(model.frontend, 'selection_penalty', 0.) == 0.,
            'Diagnosis requires the original C config with retained penalty disabled')
    require(model.decoder.num_queries == 300 and model.decoder.num_layers == 6 and model.decoder.eval_idx == 5,
            'Expected the six-layer, 300-query G5 decoder')
    checkpoint = torch.load(args.checkpoint.resolve(strict=True), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['ema']['module'], strict=True)
    reference = [float(value) for value in checkpoint['metrics']['coco_eval_bbox']]
    require(len(reference) == 12, 'Expected 12 checkpoint COCO reference metrics')
    epoch = int(checkpoint.get('epoch', checkpoint.get('last_epoch', -1)))
    del checkpoint
    state_before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    flags_before = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    model = model.to(device).float().eval()
    criterion, postprocessor = cfg.criterion.to(device).eval(), cfg.postprocessor.to(device).eval()
    loader, evaluator = cfg.val_dataloader, cfg.evaluator
    expected_ids = [int(value) for value in loader.dataset.ids]
    require(len(expected_ids) == len(set(expected_ids)) == EXPECTED_IMAGES, 'Expected exactly 548 unique validation images')
    require(loader.batch_size == args.batch_size and not loader.drop_last
            and isinstance(loader.sampler, torch.utils.data.SequentialSampler), 'Expected sequential validation without dropped images')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison = getattr(args, 'comparison', 'original_top300')
    strength, iou_threshold = getattr(args, 'strength', .5), getattr(args, 'iou_threshold', .8)
    require(comparison in ('original_top300', 'retained_soft', 'representative_soft'), 'Unknown comparison mode')
    require(np.isfinite(strength) and strength >= 0 and np.isfinite(iou_threshold) and 0 <= iou_threshold < 1,
            'Invalid retained-soft strength or IoU threshold')
    modes = ('boundary_score', comparison)
    summary = dict(source=str(source), config=str(args.config.resolve()), checkpoint=str(args.checkpoint.resolve()),
                   checkpoint_epoch=epoch, reference_metrics=dict(zip(STAT_NAMES, reference)), modes={}, status='running',
                   protocol=dict(precision='float32', tf32=False, batch_size=args.batch_size, num_workers=args.num_workers,
                                 image_count=EXPECTED_IMAGES, image_ids=expected_ids, gt_used_for_selection=False,
                                 annotation_file=val_cfg['dataset']['ann_file'], image_folder=val_cfg['dataset']['img_folder'],
                                 optimizer_updates=0, checkpoint_load='strict ema.module', mode_order=list(modes),
                                 comparison=comparison, retained_strength=strength if comparison == 'retained_soft' else None,
                                 retained_iou_threshold=iou_threshold if comparison == 'retained_soft' else None,
                                 elapsed_scope='Full validation wall time including audit, CPU GT statistics and evaluator; not pure model latency.'),
                   definitions=dict(coverage='Class-free union of every candidate-GT edge with IoU >= threshold; counts sum over images.',
                                    small='Valid noncrowd GT with original-image annotation area < 32^2 pixels.',
                                    duplicates='Assign each candidate to its nearest (maximum-IoU) GT, first GT on ties. Among threshold hits, duplicate count = hit candidates minus distinct assigned GT. Counts sum per image and cohort.',
                                    nonhit='IoU below threshold does not imply background.',
                                    score='Selection score is maximum class logit. Residual = enhanced minus base; gap = sorted position 300 minus 301.',
                                    comparison_change='changed_count counts new set members against old C selection, not changed query-slot order; penalty_count counts all pool candidates with positive penalty.',
                                    retained_rule='Anchors are old C selected candidates in the native prefix; only non-prefix candidates receive penalties. Anchors must remain selected.',
                                    iou='Candidate best-GT IoU uses every valid noncrowd GT, without class filtering; empty-GT images assign zero.',
                                    units='COCO metrics/differences are fractions; AP_points = AP * 100.'))
    if comparison == 'representative_soft':
        summary['protocol'].update(representative_strength=strength, representative_iou_threshold=iou_threshold)
        summary['definitions'].pop('retained_rule')
        summary['definitions']['representative_rule'] = (
            'Representatives are old C selected local peaks across native-prefix versus incoming candidates; '
            'only retained, higher-ranked cross-set representatives may penalize candidates. '
            'Native retained-anchor losses are counted, not forbidden.')

    def progress(audit):
        partial = dict(summary, active_mode=audit.mode, processed_images=len(audit.image_ids))
        diagnostics = None
        if audit.records:
            diagnostics = aggregate_records(audit.records)
            partial['diagnostics' if audit.mode == 'boundary_score' else 'comparison_diagnostics'] = diagnostics
        write_json(args.output_dir / 'partial_summary.json', partial)
        detail = ''
        if diagnostics is not None:
            detail = (f" replacements={diagnostics['replacement_count']['sum']:.0f}"
                      f" net50={diagnostics['coverage']['0.50']['all']['net']}"
                      f" net75={diagnostics['coverage']['0.75']['all']['net']}")
        print(f"{audit.mode}: {len(audit.image_ids)}/{EXPECTED_IMAGES}{detail}", flush=True)

    for mode in modes:
        audit = FrontendAudit(mode, args.output_dir, progress)
        hooks = []
        override = None
        if mode == 'original_top300':
            hooks.append(model.frontend.register_forward_hook(lambda _module, _inputs, output: original_top300(output)))
        elif mode in ('retained_soft', 'representative_soft'):
            override = RetainedSoftOverride(strength=strength, iou_threshold=iou_threshold, mode=mode)
            hooks.append(model.frontend.register_forward_hook(override))
        hooks.append(model.frontend.register_forward_hook(audit))
        started = time.perf_counter()
        print(f'Starting {mode}', flush=True)
        try:
            with (args.output_dir / f'{mode}_images.jsonl').open('w') as stream:
                audited_loader = AuditedLoader(loader, audit, stream)
                with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                    stats, _ = evaluate(model, criterion, postprocessor, audited_loader, evaluator,
                                        device=device, epoch=epoch, use_wandb=False, num_visualization_sample_batch=0)
        finally:
            for hook in hooks:
                hook.remove()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        require(audit.image_ids == expected_ids and audit.pending_ids is None, 'Validation order/coverage mismatch')
        require(all(torch.equal(value.detach().cpu(), state_before[name]) for name, value in model.state_dict().items()),
                'Model state changed during evaluation')
        require(flags_before == {name: parameter.requires_grad for name, parameter in model.named_parameters()},
                'Model requires_grad flags changed')
        metrics = [float(value) for value in stats['coco_eval_bbox']]
        require(len(metrics) == 12, 'Expected 12 COCO evaluation metrics')
        result = dict(metrics=dict(zip(STAT_NAMES, metrics)), coco_eval_bbox=metrics, AP_points=100 * metrics[0],
                      image_count=len(audit.image_ids), elapsed_seconds=elapsed,
                      model_state_unchanged=True, requires_grad_flags_unchanged=True,
                      pool_size=POOL_SIZE, selected_queries=NUM_QUERIES, selected_indices_unique=True,
                      content_and_references_unchanged=True)
        if mode == 'boundary_score':
            result['minus_checkpoint_reference'] = dict(zip(STAT_NAMES, [a - b for a, b in zip(metrics, reference)]))
        if audit.records:
            diagnostics = aggregate_records(audit.records)
            result['diagnostics'] = diagnostics
            write_json(args.output_dir / f'{mode}_diagnostics.json', diagnostics)
            summary['diagnostics' if mode == 'boundary_score' else 'comparison_diagnostics'] = diagnostics
        if override is not None:
            result[f'{mode}_helper_timing'] = override.timing()
            result['trusted_anchors_preserved'] = diagnostics['trusted_anchors_preserved']
            result['native_retained_anchor_loss_count'] = diagnostics['native_retained_anchor_loss_count']
            if mode == 'representative_soft':
                result['representatives_preserved'] = diagnostics['representatives_preserved']
                result['penalty_explanation_verified'] = diagnostics['penalty_explanation_verified']
        summary['modes'][mode] = result
        write_json(args.output_dir / f'{mode}_metrics.json', result)
        write_json(args.output_dir / 'summary.json', summary)
        progress(audit)
        if mode == 'boundary_score' and abs(metrics[0] - reference[0]) > .001:
            summary['status'] = 'checkpoint_ap_reproduction_mismatch'
            write_json(args.output_dir / 'summary.json', summary)
            raise RuntimeError('Boundary AP differs from checkpoint by more than 0.001; inspect reproduction before interpreting ranking')
    boundary = summary['modes']['boundary_score']['coco_eval_bbox']
    compared = summary['modes'][comparison]['coco_eval_bbox']
    summary['comparison_minus_boundary'] = dict(zip(STAT_NAMES, [a - b for a, b in zip(compared, boundary)]))
    if comparison == 'original_top300':
        summary['boundary_minus_original'] = dict(zip(STAT_NAMES, [a - b for a, b in zip(boundary, compared)]))
    summary['status'] = 'complete'
    write_json(args.output_dir / 'summary.json', summary)
    write_json(args.output_dir / 'partial_summary.json', summary)
    final = dict(status=summary['status'], boundary_AP=boundary[0], comparison=comparison,
                 comparison_AP=compared[0], output_dir=str(args.output_dir))
    if comparison == 'original_top300':
        final['original_AP'] = compared[0]
    print(json.dumps(final, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'config', 'checkpoint', 'output-dir'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--batch-size', type=int, choices=(1, 2), default=1)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--comparison', choices=('original_top300', 'retained_soft', 'representative_soft'), default='original_top300')
    parser.add_argument('--strength', type=float, default=.5)
    parser.add_argument('--iou-threshold', type=float, default=.8)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error('num-workers must be nonnegative')
    run(args)
