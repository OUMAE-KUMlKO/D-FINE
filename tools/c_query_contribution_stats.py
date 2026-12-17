"""Offline query-origin attribution with standard COCO matching.

This observes predictions from two complete forwards. Filtering their outputs
does not simulate removing queries before decoder self-attention.
"""
import contextlib
import copy
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


THRESHOLDS = {'0.5': .5, '0.75': .75}
REASONS = ('duplicate', 'wrong_class', 'localization', 'background_or_unassigned')


def _array(value, dtype=None):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _make_coco(dataset, cls=COCO):
    result = cls()
    result.dataset = copy.deepcopy(dataset)
    result.dataset.setdefault('info', {})
    result.createIndex()
    return result


def _load_results(coco, predictions):
    if predictions:
        return coco.loadRes(copy.deepcopy(predictions))
    data = dict(info={}, images=list(coco.imgs.values()),
                categories=list(coco.cats.values()), annotations=[])
    return _make_coco(data, type(coco))


def _evaluate(coco, predictions, image_ids, *, fast_metrics=False):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = _load_results(coco, predictions)
        evaluation = COCOeval(coco, dt, 'bbox')
        evaluation.params.imgIds = image_ids
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
        python_metrics = evaluation.stats.tolist()
        metrics = python_metrics
        if fast_metrics:
            from faster_coco_eval import COCO as FasterCOCO, COCOeval_faster
            fast_gt = _make_coco(coco.dataset, FasterCOCO)
            fast_dt = _load_results(fast_gt, predictions)
            fast = COCOeval_faster(fast_gt, fast_dt, 'bbox', print_function=lambda *args: None,
                                  separate_eval=True)
            fast.params.imgIds = image_ids
            fast.evaluate()
            fast.accumulate()
            fast.summarize()
            metrics = fast.stats.tolist()
    return evaluation, [float(x) for x in metrics], [float(x) for x in python_metrics]


def _predictions(records, groups):
    rows = []
    for image_id in sorted(records):
        record = records[image_id]
        selected_ids = _array(record['pool_ids'])[_array(record['selected_local'], np.int64)]
        query_indices = _array(record['prediction_query'], np.int64)
        pred = record['prediction']
        boxes, labels, scores = (_array(pred[key]) for key in ('boxes', 'labels', 'scores'))
        # Match the native evaluator: subtract in the tensor's original dtype
        # before converting coordinates to Python floats (typically float32).
        xywh = boxes.copy()
        xywh[:, 2:] -= xywh[:, :2]
        if not (len(query_indices) == len(boxes) == len(labels) == len(scores)):
            raise ValueError('Prediction and query-index lengths differ')
        if np.any(query_indices < 0) or np.any(query_indices >= len(selected_ids)):
            raise ValueError('Postprocessor query index is outside selected queries')
        for index, (box, label, score) in enumerate(zip(boxes, labels, scores)):
            query = int(query_indices[index])
            encoder_id = int(selected_ids[query])
            x1, y1, x2, y2 = map(float, box)
            if not np.isfinite([x1, y1, x2, y2, score]).all():
                raise ValueError('Nonfinite prediction')
            rows.append(dict(image_id=int(image_id), category_id=int(label),
                             bbox=list(map(float, xywh[index])), score=float(score),
                             query_index=query, encoder_id=encoder_id,
                             origin_group=groups[image_id][encoder_id]))
    return rows


def _blank(groups):
    return dict(detected_gt=0, tp=0, fp=0, ignored=0,
                fp_reasons=dict.fromkeys(REASONS, 0),
                by_group={g: dict(tp=0, fp=0, ignored=0,
                                  fp_reasons=dict.fromkeys(REASONS, 0)) for g in groups})


def _image_overlaps(evaluation):
    """Reuse a per-image overlap matrix for all categories and both thresholds."""
    cache = {}
    for image_id in evaluation.params.imgIds:
        gt = [x for x in evaluation.cocoGt.imgToAnns[image_id]
              if not x.get('iscrowd', 0) and not x.get('ignore', 0)]
        dt = evaluation.cocoDt.imgToAnns.get(image_id, [])
        g = np.asarray([x['bbox'] for x in gt], dtype=np.float64).reshape(-1, 4)
        d = np.asarray([x['bbox'] for x in dt], dtype=np.float64).reshape(-1, 4)
        lower = np.maximum(d[:, None, :2], g[None, :, :2])
        upper = np.minimum((d[:, :2] + d[:, 2:])[:, None], (g[:, :2] + g[:, 2:])[None])
        inter = np.maximum(upper - lower, 0).prod(-1)
        union = d[:, 2:].prod(-1)[:, None] + g[:, 2:].prod(-1)[None] - inter
        cache[image_id] = dict(
            iou=inter / np.maximum(union, np.finfo(np.float64).tiny),
            dt_index={x['id']: i for i, x in enumerate(dt)},
            gt_ids=np.asarray([x['id'] for x in gt], dtype=np.int64),
            gt_labels=np.asarray([x['category_id'] for x in gt], dtype=np.int64))
    return cache


def _fp_reason(detection, claimed_gt, threshold, overlaps):
    ious = overlaps['iou'][overlaps['dt_index'][detection['id']]]
    same_class = overlaps['gt_labels'] == detection['category_id']
    strong_same = np.flatnonzero(same_class & (ious >= threshold))
    if any(int(overlaps['gt_ids'][i]) in claimed_gt for i in strong_same):
        return 'duplicate'
    if np.any((~same_class) & (ious >= threshold)):
        return 'wrong_class'
    if np.any(same_class & (ious >= .1)):
        return 'localization'
    return 'background_or_unassigned'


def _summarize(evaluation, groups):
    stats = {label: {area: _blank(groups) for area in ('all', 'small')}
             for label in THRESHOLDS}
    owners = {label: {area: {} for area in ('all', 'small')} for label in THRESHOLDS}
    overlaps = _image_overlaps(evaluation)
    for item in evaluation.evalImgs:
        if item is None or item['aRng'] != evaluation.params.areaRng[0]:
            continue
        image_id = int(item['image_id'])
        for label, threshold in THRESHOLDS.items():
            t = int(np.flatnonzero(np.isclose(evaluation.params.iouThrs, threshold))[0])
            claimed_gt = set()
            for i, detection_id in enumerate(item['dtIds']):
                detection = evaluation.cocoDt.anns[int(detection_id)]
                group = detection['origin_group']
                gt_id = int(item['dtMatches'][t, i])
                ignored = bool(item['dtIgnore'][t, i])
                size = evaluation.cocoGt.anns[gt_id]['area'] if gt_id else detection['area']
                status = 'ignored' if ignored else ('tp' if gt_id else 'fp')
                reason = _fp_reason(detection, claimed_gt, threshold, overlaps[image_id]) if status == 'fp' else None
                for area in ('all', 'small') if size < 1024 else ('all',):
                    row = stats[label][area]
                    row[status] += 1
                    row['by_group'][group][status] += 1
                    if reason:
                        row['fp_reasons'][reason] += 1
                        row['by_group'][group]['fp_reasons'][reason] += 1
                    if status == 'tp':
                        owners[label][area][(image_id, gt_id)] = group
                if status == 'tp':
                    claimed_gt.add(gt_id)
    for label in THRESHOLDS:
        for area in ('all', 'small'):
            stats[label][area]['detected_gt'] = len(owners[label][area])
    return stats, owners


def _compare(on, off, on_groups, off_groups):
    result = {}
    for label in THRESHOLDS:
        result[label] = {}
        for area in ('all', 'small'):
            a, b = on[label][area], off[label][area]
            gained, lost, common = a.keys() - b.keys(), b.keys() - a.keys(), a.keys() & b.keys()
            row = dict(gained=len(gained), lost=len(lost), common=len(common),
                       gained_by_on_group={g: sum(a[k] == g for k in gained) for g in on_groups},
                       lost_by_off_group={g: sum(b[k] == g for k in lost) for g in off_groups},
                       common_group_transitions={f'{x}->{y}': sum(b[k] == x and a[k] == y for k in common)
                                                 for x in off_groups for y in on_groups})
            result[label][area] = row
    return result


def analyze_contributions(coco, on_records, off_records):
    """Compare two captured forwards without using GT to change selection."""
    image_ids = sorted(on_records)
    if not image_ids or image_ids != sorted(off_records) or not set(image_ids) <= coco.imgs.keys():
        raise ValueError('ON/OFF must contain the same nonempty unique COCO image IDs')
    groups = {'on': {}, 'off': {}}
    counts = {'on': dict(retained=0, added=0), 'off': dict(retained=0, removed=0)}
    changes = dict(count=0, box_sum=0., probability_sum=0., max_score_sum=0., classes=None)
    for image_id in image_ids:
        on, off = on_records[image_id], off_records[image_id]
        for key in ('pool_ids', 'pool_boxes'):
            if not np.array_equal(_array(on[key]), _array(off[key])):
                raise ValueError(f'ON/OFF differ in {key} for image {image_id}')
        a = _array(on['pool_ids'])[_array(on['selected_local'], np.int64)].tolist()
        b = _array(off['pool_ids'])[_array(off['selected_local'], np.int64)].tolist()
        if len(a) != len(b) or len(a) != len(set(a)) or len(b) != len(set(b)):
            raise ValueError('Selected query sets must be unique and equal in size')
        retained = set(a) & set(b)
        groups['on'][image_id] = {k: 'retained' if k in retained else 'added' for k in a}
        groups['off'][image_id] = {k: 'retained' if k in retained else 'removed' for k in b}
        for case in ('on', 'off'):
            for group in groups[case][image_id].values():
                counts[case][group] += 1
        ai, bi = {k: i for i, k in enumerate(a)}, {k: i for i, k in enumerate(b)}
        common = sorted(retained)
        ia, ib = [ai[k] for k in common], [bi[k] for k in common]
        pa = 1 / (1 + np.exp(-np.clip(_array(on['logits'], np.float64), -80, 80)))
        pb = 1 / (1 + np.exp(-np.clip(_array(off['logits'], np.float64), -80, 80)))
        if pa.shape != pb.shape or len(pa) != len(a):
            raise ValueError('ON/OFF query logit shapes differ')
        changes['classes'] = pa.shape[1]
        if common:
            changes['count'] += len(common)
            changes['box_sum'] += float(np.abs(_array(on['boxes'])[ia] - _array(off['boxes'])[ib]).sum())
            changes['probability_sum'] += float(np.abs(pa[ia] - pb[ib]).sum())
            changes['max_score_sum'] += float(np.abs(pa[ia].max(-1) - pb[ib].max(-1)).sum())
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = _make_coco(coco.dataset)
    result = dict(methodology={
        'images': len(image_ids), 'matching': 'COCO category-aware greedy one-to-one, all area, maxDets=100',
        'metrics_backend': 'faster_coco_eval; pycocotools metrics also retained for matching cross-check',
        'negative_extents': 'Finite negative-width/height predictions are preserved exactly as in the native evaluator, without clamping or dropping; counts use postprocessed predictions with width<0 or height<0',
        'small': 'TP and detected GT use annotation area <1024; unmatched FP use detection area <1024; all-area matching stratified by size, not a separate COCO APs matching',
        'fp_reason_priority': 'duplicate of an already matched same-class GT at threshold; other-class GT at threshold; same-class IoU>=0.1; background_or_unassigned',
        'output_removal': 'Filter fixed full-forward predictions to retained queries, without refilling the postprocessor top300 or rerunning the decoder; not a query-removal causal intervention',
        'shared_queries': 'Encoder identity aligns retained queries; self-attention can change their predictions when the selected set changes',
    }, cases={}, comparison={}, output_removal={})
    owners, predictions = {}, {}
    for case, records in (('on', on_records), ('off', off_records)):
        predictions[case] = _predictions(records, groups[case])
        evaluation, metrics, python_metrics = _evaluate(ground_truth, predictions[case], image_ids, fast_metrics=True)
        stats, owners[case] = _summarize(evaluation, counts[case])
        result['cases'][case] = dict(metrics12=metrics, matching_metrics12=python_metrics,
                                     candidate_counts=counts[case], at_iou=stats,
                                     negative_extent_predictions=sum(row['bbox'][2] < 0 or row['bbox'][3] < 0
                                                                     for row in predictions[case]),
                                     postprocessed_predictions=len(predictions[case]))
    result['comparison']['at_iou'] = _compare(owners['on'], owners['off'], counts['on'], counts['off'])
    for case, removed in (('on', 'added'), ('off', 'removed')):
        filtered = [row for row in predictions[case] if row['origin_group'] == 'retained']
        evaluation, metrics, _ = _evaluate(ground_truth, filtered, image_ids)
        _, filtered_owners = _summarize(evaluation, ('retained',))
        delta = _compare(filtered_owners, owners[case], ('retained',), counts[case])
        result['output_removal'][f'{case}_without_{removed}'] = dict(
            metrics12=metrics, at_iou=delta, postprocessed_predictions=len(filtered),
            metrics_backend='pycocotools')
    n = changes['count']
    result['retained_candidate_changes'] = dict(
        count=n, mean_abs_box_delta_normalized=changes['box_sum'] / (n * 4) if n else 0.,
        mean_abs_class_probability_delta=changes['probability_sum'] / (n * changes['classes']) if n else 0.,
        mean_abs_max_score_delta=changes['max_score_sum'] / n if n else 0.)
    return result
