"""Bounded experiments against the selected, frozen six-layer G5 checkpoint."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

REPO = Path(os.environ.get('G5_REPO', Path(__file__).resolve().parents[2]))
ARCHIVE = Path('/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_ddf_off_seed0_ap28.5186')
SOURCE = ARCHIVE / 'source'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def load_runtime(device='cuda'):
    if 'src' in sys.modules:
        raise RuntimeError('Use a fresh process to load the archived model.')
    sys.path.insert(0, str(SOURCE))
    import src
    from src.core import YAMLConfig
    assert Path(src.__file__).resolve().is_relative_to(SOURCE.resolve())
    cfg = YAMLConfig(str(ARCHIVE / 'archive_eval.yml'), HGNetv2={'pretrained': False},
                     val_dataloader={'total_batch_size': 1, 'num_workers': 0,
                                     'dataset': {'ann_file': str(ARCHIVE / 'annotations/val.json')}})
    model = cfg.model
    checkpoint = torch.load(ARCHIVE / 'training/best_stg2.pth', map_location='cpu')
    model.load_state_dict(checkpoint['ema']['module'], strict=True)
    epoch = checkpoint.get('last_epoch', checkpoint.get('epoch'))
    del checkpoint
    model.to(device).eval()
    assert model.decoder.num_queries == 300 and len(model.refiner.heads) == 6
    assert cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] == 0
    return cfg, model, epoch


def get_dataset(split):
    from src.core import YAMLConfig
    cfg = YAMLConfig(str(ARCHIVE / 'archive_eval.yml'), HGNetv2={'pretrained': False},
                     val_dataloader={'total_batch_size': 1, 'num_workers': 0,
                                     'dataset': {'ann_file': str(ARCHIVE / f'annotations/{split}.json'),
                                                 'img_folder': f'/home/zzy/datasets/visdrone/VisDrone2019-DET-{split}/images'}})
    return cfg.val_dataloader.dataset


def choose_train(dataset, count, seed):
    groups = defaultdict(list)
    for image_id in sorted(dataset.ids):
        n = sum(not a.get('iscrowd', 0) and not a.get('ignore', 0)
                for a in dataset.coco.imgToAnns.get(image_id, []))
        groups[min(n // 50, 3)].append(image_id)
    rng = np.random.default_rng(seed)
    for ids in groups.values():
        rng.shuffle(ids)
    result = []
    offset = 0
    while len(result) < count:
        for key in sorted(groups):
            if offset < len(groups[key]):
                result.append(int(groups[key][offset]))
                if len(result) == count:
                    break
        offset += 1
    return result


def ground_truth(dataset, image_id):
    info = dataset.coco.imgs[image_id]
    boxes, labels = [], []
    for ann in dataset.coco.imgToAnns.get(image_id, []):
        if ann.get('iscrowd', 0) or ann.get('ignore', 0):
            continue
        x, y, w, h = ann['bbox']
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(info['width'], x + w), min(info['height'], y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([(x1 + x2) / (2 * info['width']), (y1 + y2) / (2 * info['height']),
                      (x2 - x1) / info['width'], (y2 - y1) / info['height']])
        labels.append(ann['category_id'])
    return np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(labels, np.int64)


@torch.no_grad()
def encoder_candidates(model, images):
    features = model.encoder(model.backbone(images))
    decoder = model.decoder
    memory, shapes = decoder._get_encoder_input(features)
    if decoder.training or decoder.eval_spatial_size is None:
        anchors, valid = decoder._generate_anchors(shapes, device=images.device)
    else:
        # The archived EMA includes evaluation anchors. Regenerating them can
        # differ numerically; use exactly the production evaluation buffers.
        anchors, valid = decoder.anchors, decoder.valid_mask
    memory = decoder.enc_output(memory * valid.to(memory.dtype))
    logits = decoder.enc_score_head(memory)
    boxes_unact = decoder.enc_bbox_head(memory) + anchors
    return dict(memory=memory, logits=logits, anchors=anchors,
                boxes_unact=boxes_unact, feature=features[0], features=features,
                valid=valid[..., 0], shapes=shapes)


def extract(args):
    cfg, model, epoch = load_runtime(args.device)
    old = json.loads((REPO / 'output/tiny_query_topk_attribution_20261023/visdrone/manifest.json').read_text())
    val_ids = old['image_ids'][:args.val_images]
    train_data = get_dataset('train')
    train_ids = choose_train(train_data, args.train_images, args.seed)
    root = Path(args.output)
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        raise FileExistsError(f'Extraction already initialized: {manifest_path}')
    manifest = dict(checkpoint=str(ARCHIVE / 'training/best_stg2.pth'), weights='ema',
                    source=str(SOURCE), checkpoint_epoch=epoch, seed=args.seed,
                    train_ids=train_ids, val_ids=val_ids, input_size=[640, 640],
                    cache_feature_precision='float16; candidates and geometry float32',
                    old_cache_reused='image IDs only; different checkpoint',
                    torch=torch.__version__, cuda=torch.version.cuda,
                    extraction_device=args.device,
                    gpu=torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
                    python=platform.python_version(),
                    command=sys.argv, probe_cache_candidates=2400)
    write_json(manifest_path, manifest)
    import yaml
    (root / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
    checked = False
    for split, dataset, ids in [('val', get_dataset('val'), val_ids), ('train', train_data, train_ids)]:
        indices = {int(image_id): i for i, image_id in enumerate(dataset.ids)}
        cache = root / 'candidates' / split
        feature_cache = root / 'features' / split
        cache.mkdir(parents=True, exist_ok=True)
        feature_cache.mkdir(parents=True, exist_ok=True)
        for number, image_id in enumerate(ids, 1):
            start = time.monotonic()
            image, _ = dataset[indices[image_id]]
            image = image.unsqueeze(0).to(args.device)
            with torch.inference_mode():
                data = encoder_candidates(model, image)
                selected = data['logits'].max(-1).values.topk(300, dim=1).indices
                if not checked:
                    decoder = model.decoder
                    content, box, _, _ = decoder._get_decoder_input(
                        *decoder._get_encoder_input(data['features']))
                    gather = selected.unsqueeze(-1)
                    torch.testing.assert_close(content, data['memory'].gather(1, gather.expand(-1, -1, 256)))
                    torch.testing.assert_close(box.sigmoid(), data['boxes_unact'].gather(1, gather.expand(-1, -1, 4)).sigmoid(), rtol=1e-5, atol=1e-6)
                    checked = True
                gt_boxes, gt_labels = ground_truth(dataset, image_id)
                valid = (data['valid'][0] & torch.isfinite(data['boxes_unact'][0]).all(-1)).cpu().numpy()
                np.savez_compressed(cache / f'{image_id}.npz',
                                    boxes=data['boxes_unact'][0].sigmoid().cpu().numpy(),
                                    logits=data['logits'][0].cpu().numpy(),
                                    anchors=data['anchors'][0].sigmoid().cpu().numpy(),
                                    selected_indices=selected[0].cpu().numpy(), valid=valid,
                                    spatial_shapes=np.asarray(data['shapes']),
                                    gt_boxes=gt_boxes, gt_labels=gt_labels)
                ids_2400 = data['logits'].max(-1).values.topk(2400, dim=1).indices[0]
                torch.save(dict(memory=data['memory'][0, ids_2400].half().cpu(),
                                logits=data['logits'][0, ids_2400].cpu(),
                                anchors=data['anchors'][0, ids_2400].cpu(),
                                feature=data['feature'][0].half().cpu(),
                                global_ids=ids_2400.cpu(), shapes=data['shapes'],
                                gt_boxes=torch.from_numpy(gt_boxes), gt_labels=torch.from_numpy(gt_labels)),
                           feature_cache / f'{image_id}.pt')
            if number % 8 == 0 or number == len(ids):
                print(f'extract {split} {number}/{len(ids)} last={time.monotonic()-start:.2f}s', flush=True)
    manifest['initialization_equivalence_passed'] = checked
    manifest['extraction_complete'] = True
    write_json(manifest_path, manifest)


def make_labels(boxes, logits, gt_boxes, gt_labels, device):
    """Detached GT association is exclusively a training/diagnostic operation."""
    from g5_query_geometry import associate, representatives
    association = associate(boxes, gt_boxes, rule='hybrid')
    reps = representatives(boxes, logits, gt_boxes, gt_labels, association, mode='geometry')
    owner = association['owner']
    positive = association['eligible'].any(1)
    best = np.where(association['eligible'], association['iou'], -1).argmax(1) if len(gt_boxes) else np.zeros(len(boxes), int)
    counts = np.bincount(best[positive], minlength=max(1, len(gt_boxes))).clip(1)
    exists_weight = np.ones(len(boxes), np.float32)
    exists_weight[positive] = 1 / counts[best[positive]]
    representative = np.zeros(len(boxes), np.float32)
    representative[reps['candidate_indices']] = 1
    rep_weight = np.ones(len(boxes), np.float32)
    negative_group = np.where(owner >= 0, owner, len(gt_boxes))
    negative = (representative == 0) & (owner != -2)
    counts = np.bincount(negative_group[negative], minlength=len(gt_boxes) + 1).clip(1)
    rep_weight[negative] = 1 / counts[negative_group[negative]]
    rep_weight[(owner == -2) & (representative == 0)] = 0
    anchor_weight = np.zeros(len(boxes), np.float32)
    counts = np.bincount(owner[owner >= 0], minlength=max(1, len(gt_boxes))).clip(1)
    anchor_weight[owner >= 0] = 1 / counts[owner[owner >= 0]]
    return {key: torch.as_tensor(value, device=device) for key, value in dict(
        exists=positive.astype(np.float32), exists_weight=exists_weight,
        representative=representative, rep_weight=rep_weight, owner=owner,
        anchor_weight=anchor_weight).items()}


def balanced_bce(logits, targets, weights):
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    positive = weights * (targets > 0)
    negative = weights * (targets == 0)
    return ((losses * positive).sum() / positive.sum().clamp(min=1e-8)
            + (losses * negative).sum() / negative.sum().clamp(min=1e-8)) / 2


def auxiliary_loss(pool, labels, with_representative=True):
    # Labels use the incoming candidate order; the frontend preserves Top300
    # tie order separately, so gather by its explicit pool IDs every time.
    ids = pool['ids'][0]
    labels = {key: value[ids] for key, value in labels.items()}
    existence = balanced_bce(pool['exists_logits'][0], labels['exists'], labels['exists_weight'])
    representative = balanced_bce(pool['representative_logits'][0], labels['representative'], labels['rep_weight'])
    owner = labels['owner']
    neighbors = pool['neighbor_indices'][0]
    neighbor_owner = owner[neighbors]
    valid = pool['neighbor_valid'][0] & (owner[:, None] >= 0) & (neighbor_owner >= 0)
    target = (owner[:, None] == neighbor_owner).float()
    weights = valid * labels['anchor_weight'][:, None]
    relation = balanced_bce(pool['relation_logits'][0], target, weights)
    loss = existence + .25 * relation
    if with_representative:
        loss = loss + representative
    return loss, dict(existence=existence, representative=representative, relation=relation)


def cached_inputs(row, device):
    return [row[key].unsqueeze(0).to(device=device, dtype=torch.float32)
            for key in ('memory', 'logits', 'anchors', 'feature')]


def geometric_metrics(boxes, gt_boxes):
    from g5_query_geometry import pairwise_iou
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    iou = pairwise_iou(boxes, gt_boxes)
    sizes = np.sqrt(gt_boxes[:, 2] * gt_boxes[:, 3]) * 640
    result = {}
    for threshold in (.1, .3, .5):
        for name, mask in [('all', np.ones(len(gt_boxes), bool)), ('<=8', sizes <= 8),
                           ('8-16', (sizes > 8) & (sizes <= 16)), ('16-32', (sizes > 16) & (sizes <= 32)), ('>32', sizes > 32)]:
            edges = iou[:, mask] >= threshold
            matching = maximum_bipartite_matching(csr_matrix(edges.T), perm_type='column') if edges.size else np.empty(0)
            result[f'{threshold}/{name}'] = dict(gt=int(mask.sum()), covered=int(edges.any(0).sum()),
                                                matched=int((matching >= 0).sum()))
    return result


def add_metrics(total, values):
    for key, row in values.items():
        if key not in total:
            total[key] = {field: 0 for field in row}
        for field, value in row.items():
            total[key][field] += value


def run_learning(args, model):
    from g5_query_frontend import BoundaryQueryFrontEnd
    root = Path(args.output)
    manifest = json.loads((root / 'manifest.json').read_text())
    # Keep features on CPU; a single image is moved to GPU for each probe step.
    records = {}
    for split in ('train', 'val'):
        records[split] = []
        for image_id in manifest[f'{split}_ids']:
            row = torch.load(root / 'features' / split / f'{image_id}.pt', map_location='cpu')
            with np.load(root / 'candidates' / split / f'{image_id}.npz') as data:
                row['all_boxes'] = data['boxes'].copy()
                row['baseline_indices'] = data['selected_indices'].copy()
            # Build labels over the 1200 highest original scores; incoming cache
            # keeps 2400 candidates for cost experiments. Pad unused labels.
            original_ids = row['global_ids'][:1200].numpy()
            labels = make_labels(row['all_boxes'][original_ids], row['logits'][:1200].numpy(),
                                 row['gt_boxes'].numpy(), row['gt_labels'].numpy(), 'cpu')
            row['labels'] = {key: torch.cat((value, torch.zeros(1200, dtype=value.dtype))) for key, value in labels.items()}
            row['labels']['owner'][1200:] = -1
            row['image_id'] = image_id
            records[split].append(row)
    original_grad_flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    model.requires_grad_(False)
    baseline = {}
    for row in records['val']:
        add_metrics(baseline, geometric_metrics(row['all_boxes'][row['baseline_indices']], row['gt_boxes'].numpy()))
    report = dict(device=args.device, epochs=args.probe_epochs, seed=args.seed, train_images=len(records['train']),
                  val_images=len(records['val']), pool_size=1200,
                  association='hybrid', representative_cost='geometry',
                  frozen_detector=True, selected_checkpoint='last epoch, no validation selection',
                  learning_rate=.001, baseline=baseline, arms={})
    trained = {}
    for name, boundary, representative in [('existence', False, False), ('representative', False, True), ('boundary_representative', True, True)]:
        torch.manual_seed(args.seed)
        frontend = BoundaryQueryFrontEnd(use_boundary=boundary, use_relation=True).to(args.device)
        if not representative:
            frontend.representative_head.requires_grad_(False)
        frontend.delta_content_head.requires_grad_(False)
        frontend.delta_box_head.requires_grad_(False)
        optimizer = torch.optim.AdamW([p for p in frontend.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
        history = []
        rng = np.random.default_rng(args.seed)
        frontend.train()
        for epoch in range(args.probe_epochs):
            sums = defaultdict(float)
            for index in rng.permutation(len(records['train'])):
                row = records['train'][index]
                inputs = cached_inputs(row, args.device)
                optimizer.zero_grad(set_to_none=True)
                output = frontend(*inputs, model.decoder.enc_bbox_head, row['shapes'])
                labels = {key: value.to(args.device) for key, value in row['labels'].items()}
                loss, parts = auxiliary_loss(output['pool'], labels, representative)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite probe loss in {name}/{epoch}')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(frontend.parameters(), 1)
                optimizer.step()
                for key, value in parts.items():
                    sums[key] += float(value.detach())
            history.append({key: value / len(records['train']) for key, value in sums.items()})
            print(f'probe {name} epoch={epoch+1}/{args.probe_epochs} {history[-1]}', flush=True)
        frontend.eval()
        total, per_image, validation_loss = {}, [], defaultdict(float)
        with torch.no_grad():
            for row in records['val']:
                output = frontend(*cached_inputs(row, args.device), model.decoder.enc_bbox_head, row['shapes'])
                pool = output['pool']
                labels = {key: value.to(args.device) for key, value in row['labels'].items()}
                _, parts = auxiliary_loss(pool, labels, representative)
                for key, value in parts.items():
                    validation_loss[key] += float(value)
                local_ids = pool['ids'][0, pool['selected_local'][0]].cpu()
                global_ids = row['global_ids'][local_ids].numpy()
                metrics = geometric_metrics(row['all_boxes'][global_ids], row['gt_boxes'].numpy())
                add_metrics(total, metrics)
                per_image.append(dict(image_id=row['image_id'], metrics=metrics,
                                      overlap_original=int(np.intersect1d(global_ids, row['baseline_indices']).size)))
        report['arms'][name] = dict(history=history, validation_loss={key: value / len(records['val']) for key, value in validation_loss.items()},
                                   metrics=total, per_image=per_image,
                                   params=sum(p.numel() for p in frontend.parameters()))
        torch.save(frontend.state_dict(), root / f'probe_{name}.pth')
        write_json(root / 'learning.json', report)
        frontend.last_output = None
        trained[name] = frontend.cpu()
        del optimizer
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(original_grad_flags[name])
    return trained


def real_image(root, split, image_id, device):
    dataset = get_dataset(split)
    image, _ = dataset[dataset.ids.index(image_id)]
    boxes, labels = ground_truth(dataset, image_id)
    target = {'boxes': torch.from_numpy(boxes).to(device), 'labels': torch.from_numpy(labels).to(device)}
    return image.unsqueeze(0).to(device), [target]


def run_calibration(args, model):
    """Post-hoc score diagnostic: choose only on train, then evaluate once."""
    from g5_query_frontend import BoundaryQueryFrontEnd
    from g5_query_geometry import pairwise_iou
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    root = Path(args.output)
    manifest = json.loads((root / 'manifest.json').read_text())
    report = dict(device=args.device, posthoc=True, retraining=False,
                  selection='maximize training total IoU>=0.3 matching; ties prefer native/earlier rule',
                  validation_used_for_rule_selection=False, arms={})
    all_selections = {}
    for name in ('existence', 'representative', 'boundary_representative'):
        frontend = BoundaryQueryFrontEnd(use_boundary=name == 'boundary_representative').to(args.device).eval()
        frontend.load_state_dict(torch.load(root / f'probe_{name}.pth', map_location=args.device), strict=True)
        rules = [('joint', a) for a in (0., .1, .25, .5, 1.)]
        if name != 'existence':
            rules += [('representative_only', a) for a in (.1, .25, .5, 1.)]
            rules += [('probability_product', 1.)]
        training_counts = [0] * len(rules)
        validation = {}
        selections = {}
        unexpected_tail = 0
        chosen = None
        for split in ('train', 'val'):
            if split == 'val':
                chosen = int(np.argmax(training_counts))
            for image_id in manifest[f'{split}_ids']:
                row = torch.load(root / 'features' / split / f'{image_id}.pt', map_location='cpu')
                with torch.no_grad():
                    output = frontend(*cached_inputs(row, args.device), model.decoder.enc_bbox_head, row['shapes'])
                    pool = output['pool']
                    base = pool['logits'][0].amax(-1).cpu().numpy()
                    existence = pool['exists_logits'][0].cpu().numpy()
                    representative = pool['representative_logits'][0].cpu().numpy()
                    input_ids = pool['ids'][0].cpu()
                    unexpected_tail += int((input_ids >= 1200).sum())
                    global_ids = row['global_ids'][input_ids].numpy()
                with np.load(root / 'candidates' / split / f'{image_id}.npz') as cache:
                    boxes = cache['boxes'][global_ids]
                overlaps = pairwise_iou(boxes, row['gt_boxes'].numpy())
                for index in range(len(rules)) if split == 'train' else (chosen,):
                    mode, strength = rules[index]
                    if mode == 'joint':
                        score = base + strength * (existence + representative)
                    elif mode == 'representative_only':
                        score = base + strength * representative
                    else:
                        score = -np.logaddexp(0, -existence) - np.logaddexp(0, -representative)
                    selected = np.argsort(-score, kind='stable')[:300]
                    if split == 'train':
                        edges = overlaps[selected] >= .3
                        matched = maximum_bipartite_matching(csr_matrix(edges.T), perm_type='column') if edges.size else np.empty(0)
                        training_counts[index] += int((matched >= 0).sum())
                    else:
                        add_metrics(validation, geometric_metrics(boxes[selected], row['gt_boxes'].numpy()))
                        selections[str(image_id)] = global_ids[selected].tolist()
            print(f'calibration {name} {split} complete', flush=True)
        report['arms'][name] = dict(training_rules=[dict(mode=mode, strength=strength, matched=count)
                                                   for (mode, strength), count in zip(rules, training_counts)],
                                   selected_rule=dict(mode=rules[chosen][0], strength=rules[chosen][1]),
                                   validation=validation, cache_pool_ids_beyond_labelled_1200=unexpected_tail)
        all_selections[name] = selections
        write_json(root / 'calibration.json', report)
        write_json(root / 'calibrated_selections.json', all_selections)
        frontend.last_output = None


def run_replay(args, cfg, model):
    """Replay learned, GT-free selections through the unchanged six-layer G5."""
    from g5_query_geometry import pairwise_iou
    root = Path(args.output)
    manifest = json.loads((root / 'manifest.json').read_text())
    selections = json.loads((root / 'calibrated_selections.json').read_text())
    dataset = get_dataset('val')
    lookup = {image_id: index for index, image_id in enumerate(dataset.ids)}
    model.eval()
    processor = cfg.postprocessor.to(args.device).eval()
    results = []
    settings = [(score, iou) for score in (.05, .30) for iou in (.50, .75)]
    started = time.monotonic()
    with torch.no_grad():
        for image_id in manifest['val_ids'][:16]:
            image, _ = dataset[lookup[image_id]]
            image = image.unsqueeze(0).to(args.device)
            features = model.encoder(model.backbone(image))
            gt_boxes, gt_labels = ground_truth(dataset, image_id)

            def refine(layer, queries, boxes, distribution):
                return model.refiner(layer, features[model.feature_level], queries, boxes,
                                     image.shape[-2:], distribution, model.checkpoint_strips)

            row = dict(image_id=image_id, gt=len(gt_boxes), results={})
            for name in ('baseline', 'representative', 'boundary_representative'):
                decoder = model.decoder
                old_selector = decoder._select_topk
                selected = None if name == 'baseline' else torch.tensor(selections[name][str(image_id)], device=args.device)

                def select(memory, logits, anchors, count):
                    return memory[:, selected], logits[:, selected], anchors[:, selected]

                try:
                    if selected is not None:
                        decoder._select_topk = select
                    output = decoder(features, distribution_refiner=refine)
                finally:
                    if selected is not None:
                        # Restore the class method instead of retaining a bound
                        # method attribute and a self-reference on the decoder.
                        del decoder._select_topk
                prediction = processor(output, torch.tensor([[640, 640]], device=args.device))[0]
                xyxy = prediction['boxes'].cpu().numpy() / 640
                boxes = np.concatenate(((xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]), axis=-1)
                overlaps = pairwise_iou(boxes, gt_boxes)
                scores = prediction['scores'].cpu().numpy()
                labels = prediction['labels'].cpu().numpy()
                matched_by_setting = {}
                for threshold, iou_threshold in settings:
                    matched = set()
                    detections = 0
                    for index in np.argsort(-scores):
                        if scores[index] < threshold:
                            continue
                        detections += 1
                        eligible = np.flatnonzero((gt_labels == labels[index]) & (overlaps[index] >= iou_threshold))
                        eligible = [gt for gt in eligible if int(gt) not in matched]
                        if eligible:
                            gt = max(eligible, key=lambda item: overlaps[index, item])
                            matched.add(int(gt))
                    matched_by_setting[f's{threshold}_iou{iou_threshold}'] = dict(matched_gt=sorted(matched), tp=len(matched), detections=detections)
                row['results'][name] = matched_by_setting
            results.append(row)
            print(f'replay image={image_id} {len(results)}/16', flush=True)
    totals = {}
    for name in ('baseline', 'representative', 'boundary_representative'):
        totals[name] = {}
        for threshold, iou_threshold in settings:
            key = f's{threshold}_iou{iou_threshold}'
            tp = recovered = lost = detections = 0
            for row in results:
                current = row['results'][name][key]
                before = set(row['results']['baseline'][key]['matched_gt'])
                after = set(current['matched_gt'])
                tp += current['tp']
                detections += current['detections']
                recovered += len(after - before)
                lost += len(before - after)
            totals[name][key] = dict(tp=tp, detections=detections, recovered=recovered, lost=lost, net=recovered-lost)
    write_json(root / 'replay.json', dict(device=args.device, images=16, gt=sum(row['gt'] for row in results),
                                        selection_source='fixed trained probe + train-selected score fusion; cached feature precision float16',
                                        decoder_source=str(SOURCE), decoder_query_count=300,
                                        query_content_or_box_residual_trained=False,
                                        limitations='First 16 prespecified validation IDs; score-threshold counts, not official AP; ignore/crowd excluded from GT.',
                                        elapsed_seconds=time.monotonic()-started, totals=totals, per_image=results))


def labels_for_live_pool(pool, targets):
    # live pool order differs from the full encoder order. Label builder returns
    # pool labels; aux helper then gathers identity IDs for this already gathered pool.
    labels = make_labels(pool['boxes'][0].detach().cpu().numpy(), pool['logits'][0].detach().cpu().numpy(),
                         targets[0]['boxes'].detach().cpu().numpy(), targets[0]['labels'].detach().cpu().numpy(),
                         pool['boxes'].device)
    identity_pool = dict(pool, ids=torch.arange(pool['ids'].shape[1], device=pool['ids'].device)[None])
    return identity_pool, labels


def run_interfaces(args, cfg, model, image, targets):
    from g5_query_frontend import BoundaryQueryFrontEnd, attach_frontend
    frontend = BoundaryQueryFrontEnd().to(args.device)
    model.eval()
    frontend.eval()
    with torch.no_grad():
        baseline = model(image)
        with attach_frontend(model, frontend):
            candidate = model(image)
        delta = {key: float((candidate[key] - baseline[key]).abs().max()) for key in ('pred_boxes', 'pred_logits')}
        for key in delta:
            torch.testing.assert_close(candidate[key], baseline[key], rtol=1e-5, atol=1e-5)
    model.train()
    frontend.train()
    criterion = cfg.criterion.to(args.device)
    with attach_frontend(model, frontend):
        torch.manual_seed(args.seed)
        output = model(image, targets)
        pool = frontend.last_output['pool']
        assert output['enc_aux_outputs'][0]['pred_boxes'].shape[1] == 300
        torch.testing.assert_close(output['enc_aux_outputs'][0]['pred_boxes'], frontend.last_output['enc_boxes'])
        detection_loss = sum(criterion(output, targets).values())
        tensors = [pool[key] for key in ('delta_content', 'delta_box', 'exists_logits', 'representative_logits')]
        gradients = torch.autograd.grad(detection_loss, tensors, retain_graph=True, allow_unused=True)
        gradient_norms = {key: None if grad is None else float(grad.norm()) for key, grad in zip(
            ('delta_content', 'delta_box', 'exists_logits', 'representative_logits'), gradients)}
        assert gradient_norms['delta_content'] > 0 and gradient_norms['delta_box'] > 0
        assert gradient_norms['exists_logits'] is None and gradient_norms['representative_logits'] is None
        identity_pool, labels = labels_for_live_pool(pool, targets)
        aux_loss, _ = auxiliary_loss(identity_pool, labels)
        aux_grad = torch.autograd.grad(aux_loss, pool['exists_logits'], retain_graph=True)[0]
        selected_mask = torch.zeros_like(aux_grad, dtype=torch.bool).scatter_(1, pool['selected_local'], True)
        unselected_nonzero = int((aux_grad[~selected_mask].abs() > 0).sum())
        assert unselected_nonzero > 0
        dn_count = int(output['dn_meta']['dn_num_split'][0])
        assert dn_count > 0
    del output, pool, tensors, gradients, aux_grad, identity_pool, detection_loss, aux_loss
    frontend.last_output = None
    gc.collect()
    original_forward = frontend.forward

    def detached_forward(*values, **kwargs):
        result = original_forward(*values, **kwargs)
        result['content'] = result['content'].detach()
        result['boxes_unact'] = result['boxes_unact'].detach()
        return result

    frontend.forward = detached_forward
    with attach_frontend(model, frontend):
        output = model(image, targets)
        loss = sum(criterion(output, targets).values())
        bad = torch.autograd.grad(loss, [frontend.last_output['pool']['delta_content'], frontend.last_output['pool']['delta_box']], allow_unused=True)
        assert all(value is None for value in bad)
    frontend.forward = original_forward
    result = dict(device=args.device, zero_residual_max_absolute_error=delta, detection_gradient_norms=gradient_norms,
                  pool_size=1200, enc_aux_count=300, ordinary_query_count=300, dn_count=dn_count,
                  unselected_existence_logits_with_gradient=unselected_nonzero,
                  detached_construction_negative_control='both gradients absent',
                  selector_decoder_only_gradient='absent; pool auxiliary supervision required',
                  all_passed=True)
    write_json(Path(args.output) / 'interfaces.json', result)
    print('interfaces passed', result, flush=True)
    model.zero_grad(set_to_none=True)
    model.eval()
    frontend.last_output = None
    del output, loss, bad, frontend
    gc.collect()


def summarize_times(values):
    return dict(median_ms=float(np.median(values)), p90_ms=float(np.percentile(values, 90)),
                samples_ms=values)


def run_costs(args, cfg, model, image, targets):
    from g5_query_frontend import BoundaryQueryFrontEnd, attach_frontend
    configurations = [('baseline', None), ('m600', dict(pool_size=600)),
                      ('m1200', dict(pool_size=1200)), ('m2400', dict(pool_size=2400)),
                      ('m1200_p15', dict(pool_size=1200, along=5)),
                      ('m1200_c64', dict(pool_size=1200, evidence_dim=64)),
                      ('m1200_k16', dict(pool_size=1200, neighbors=16))]
    criterion = cfg.criterion.to(args.device)
    original_buffers = {name: buffer.detach().clone() for name, buffer in model.named_buffers()}
    report = dict(gpu=torch.cuda.get_device_name(), input=[1, 3, 640, 640], precision='float32',
                  inference_warmup=3, inference_repeats=12, training_warmup=2, training_repeats=5,
                  training='full model + original criterion/DN + live GT association + pool aux + backward + AdamW(lr=0)',
                  limits=dict(inference_ratio=1.10, training_ratio=1.15, memory_ratio=1.15), configurations={})
    for name, config in configurations:
        with torch.no_grad():
            for buffer_name, buffer in model.named_buffers():
                buffer.copy_(original_buffers[buffer_name])
        frontend = BoundaryQueryFrontEnd(**config).to(args.device) if config else None
        context = attach_frontend(model, frontend) if frontend else nullcontext()
        with context:
            model.eval()
            if frontend:
                frontend.eval()
            with torch.no_grad():
                for _ in range(3):
                    model(image)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                elapsed = []
                for _ in range(12):
                    start = time.perf_counter()
                    model(image)
                    torch.cuda.synchronize()
                    elapsed.append((time.perf_counter() - start) * 1000)
                inference = summarize_times(elapsed)
                inference['peak_mib'] = torch.cuda.max_memory_allocated() / 2**20
            model.train()
            if frontend:
                frontend.train()
            parameters = list(model.parameters()) + (list(frontend.parameters()) if frontend else [])
            optimizer = torch.optim.AdamW(parameters, lr=0)
            elapsed = []
            association_times = []
            for step in range(7):
                optimizer.zero_grad(set_to_none=True)
                torch.manual_seed(args.seed)
                torch.cuda.synchronize()
                if step == 2:
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                output = model(image, targets)
                loss = sum(criterion(output, targets).values())
                if frontend:
                    associate_start = time.perf_counter()
                    pool, labels = labels_for_live_pool(frontend.last_output['pool'], targets)
                    association_ms = (time.perf_counter() - associate_start) * 1000
                    aux, _ = auxiliary_loss(pool, labels)
                    loss = loss + aux
                else:
                    association_ms = 0
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize()
                if step >= 2:
                    elapsed.append((time.perf_counter() - start) * 1000)
                    association_times.append(association_ms)
            training = summarize_times(elapsed)
            training['peak_mib'] = torch.cuda.max_memory_allocated() / 2**20
            training['association_median_ms'] = float(np.median(association_times))
        report['configurations'][name] = dict(config=config, inference=inference, training=training,
                                             added_parameters=sum(p.numel() for p in frontend.parameters()) if frontend else 0)
        baseline = report['configurations']['baseline']
        row = report['configurations'][name]
        row['ratios'] = dict(inference=inference['median_ms'] / baseline['inference']['median_ms'],
                             training=training['median_ms'] / baseline['training']['median_ms'],
                             inference_memory=inference['peak_mib'] / baseline['inference']['peak_mib'],
                             training_memory=training['peak_mib'] / baseline['training']['peak_mib'])
        row['within_provisional_budget'] = (row['ratios']['inference'] <= 1.10
                                            and row['ratios']['training'] <= 1.15
                                            and max(row['ratios']['inference_memory'], row['ratios']['training_memory']) <= 1.15)
        write_json(Path(args.output) / 'costs.json', report)
        print(f'cost {name}: {row["ratios"]}', flush=True)
        model.zero_grad(set_to_none=True)
        if frontend:
            frontend.last_output = None
        del optimizer, output, loss, parameters, frontend
        if config:
            del pool, labels, aux
        gc.collect()
        torch.cuda.empty_cache()
    model.eval()
    report['complete'] = True
    write_json(Path(args.output) / 'costs.json', report)


def experiments(args):
    root = Path(args.output)
    assert json.loads((root / 'manifest.json').read_text()).get('extraction_complete')
    cfg, model, _ = load_runtime(args.device)
    manifest = json.loads((root / 'manifest.json').read_text())
    image, targets = real_image(root, 'train', manifest['train_ids'][1], args.device)
    run_interfaces(args, cfg, model, image, targets)
    run_learning(args, model)
    run_costs(args, cfg, model, image, targets)
    write_json(root / 'completed.json', dict(phases=['interfaces', 'learning', 'costs'], complete=True))


def single_phase(args):
    root = Path(args.output)
    manifest = json.loads((root / 'manifest.json').read_text())
    cfg, model, _ = load_runtime(args.device)
    if args.phase == 'learning':
        assert manifest.get('extraction_complete')
        run_learning(args, model)
    elif args.phase == 'calibration':
        assert manifest.get('extraction_complete')
        run_calibration(args, model)
    elif args.phase == 'replay':
        run_replay(args, cfg, model)
    else:
        image, targets = real_image(root, 'train', manifest['train_ids'][1], args.device)
        if args.phase == 'interfaces':
            run_interfaces(args, cfg, model, image, targets)
        else:
            if not args.device.startswith('cuda'):
                raise ValueError('GPU cost experiment requires CUDA; CPU timings are not substitutes.')
            run_costs(args, cfg, model, image, targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['extract', 'interfaces', 'learning', 'calibration', 'replay', 'costs', 'experiments'], required=True)
    parser.add_argument('--output', default=str(REPO / 'output/g5_query_preflight_20261106'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-images', type=int, default=96)
    parser.add_argument('--val-images', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20261106)
    parser.add_argument('--probe-epochs', type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    if args.phase == 'extract':
        extract(args)
    elif args.phase == 'experiments':
        experiments(args)
    else:
        single_phase(args)


if __name__ == '__main__':
    main()
