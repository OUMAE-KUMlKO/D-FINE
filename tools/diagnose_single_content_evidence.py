#!/usr/bin/env python3
"""Evaluate correct versus matched-stratum C evidence, changing only the content bridge."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cpu(value):
    return value.detach().as_subclass(torch.Tensor).cpu().clone()


def xyxy(boxes):
    return torch.cat((boxes[..., :2]-boxes[..., 2:]/2, boxes[..., :2]+boxes[..., 2:]/2), -1)


def iou(a, b, aligned=False):
    if not aligned:
        a, b = a[:, None], b[None]
    intersection = (torch.minimum(a[..., 2:], b[..., 2:])-torch.maximum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
    area_a = (a[..., 2:]-a[..., :2]).clamp_min(0).prod(-1)
    area_b = (b[..., 2:]-b[..., :2]).clamp_min(0).prod(-1)
    return intersection/(area_a+area_b-intersection).clamp_min(1e-12)


def grouped_permutation(logits, boxes, input_hw, image_id, seed):
    """Bins use normalized coarse w/h, independent of input pixel dimensions."""
    logits, boxes = cpu(logits), cpu(boxes)
    confidence = logits.sigmoid().amax(-1)
    scale = boxes[:, 2:].prod(-1).clamp_min(1e-24).sqrt().log2()
    keys = torch.stack((logits.argmax(-1), (scale/.5).floor().long(),
                        (confidence/.1).floor().long().clamp_max(9)), -1)
    groups = {}
    for index, key in enumerate(keys.tolist()): groups.setdefault(tuple(key), []).append(index)
    generator = torch.Generator().manual_seed((int(image_id)*1000003+int(seed)*9176) % (2**63-1))
    permutation = torch.arange(len(boxes))
    for key in sorted(groups):
        members = torch.tensor(groups[key])
        if len(members) > 1:
            order = members[torch.randperm(len(members), generator=generator)]
            permutation[order] = order.roll(1)
    if not torch.equal(keys, keys[permutation]): raise RuntimeError('Evidence crossed a matching stratum')
    return permutation, keys


def replace_bridge_evidence(bridge, output, permutations):
    original = output['pool']['selected_boundary_evidence'].flatten(2)
    if not torch.equal(bridge._evidence, original):
        raise RuntimeError('Intervention must run after the original evidence capture hook')
    indices = permutations.to(original.device)[..., None].expand_as(original)
    bridge._evidence = original.gather(1, indices)
    if bridge._evidence.data_ptr() == original.data_ptr():
        raise RuntimeError('Evidence intervention must allocate new storage')


def fixed_coarse_pairs(coarse, target, input_hw):
    from scipy.optimize import linear_sum_assignment
    gt_boxes = cpu(target['boxes']).float()/torch.tensor([input_hw[1], input_hw[0]]*2)
    overlaps = iou(xyxy(cpu(coarse)), gt_boxes)
    query_ids, gt_ids = linear_sum_assignment(-overlaps.numpy())
    query_ids, gt_ids = torch.as_tensor(query_ids), torch.as_tensor(gt_ids)
    return dict(query_ids=query_ids, gt_ids=gt_ids, gt_boxes=gt_boxes[gt_ids],
        gt_labels=cpu(target['labels'])[gt_ids], gt_area=cpu(target['area'])[gt_ids],
        coarse_iou=overlaps[query_ids, gt_ids])


def fixed_pair_metrics(boxes, logits, pairs):
    query_ids, labels = pairs['query_ids'], pairs['gt_labels']
    probabilities = cpu(logits).sigmoid()
    scores = probabilities[query_ids, labels]
    return dict(final_iou=iou(xyxy(cpu(boxes))[query_ids], pairs['gt_boxes'], aligned=True).tolist(),
        gt_score=scores.tolist(), gt_rank=((probabilities[:, labels] > scores).sum(0)+1).tolist(),
        class_correct=(cpu(logits).argmax(-1)[query_ids] == labels).tolist())


def unique_records(shards):
    unique, observed = {}, 0
    for rows in shards:
        for row in rows:
            observed += 1
            unique.setdefault(row['image_id'], row)
    return [unique[key] for key in sorted(unique)], observed


class EvidenceProbe:
    def __init__(self, model):
        self.model, self.cache, self.records = model, {}, {}
        self.handles = [model.frontend.register_forward_hook(self.frontend),
            model.boundary_content.head.register_forward_pre_hook(self.head_before),
            model.boundary_content.head.register_forward_hook(self.head_after),
            model.register_forward_hook(self.after_model)]

    def begin_arm(self, label, seed):
        self.arm, self.seed = label, seed

    def start_batch(self, targets, input_hw, index):
        self.targets, self.input_hw, self.batch_index = targets, input_hw, index
        self.c_calls = self.head_calls = 0
        self.image_ids = [int(target['image_id'].item()) for target in targets]

    def frontend(self, _module, _inputs, output):
        self.c_calls += 1
        if self.c_calls != 1: raise RuntimeError('C must run once per detector forward')
        selected = cpu(output['pool']['selected_local'])
        coarse = cpu(output['boxes_unact'].sigmoid())
        logits = cpu(output['enc_logits'].gather(1, output['pool']['selected_local'][..., None].expand(
            -1, -1, output['enc_logits'].shape[-1])))
        permutations = []
        for index, image_id in enumerate(self.image_ids):
            values = dict(selected=selected[index], coarse=coarse[index], logits=logits[index])
            if self.arm == 'correct':
                self.cache.setdefault(image_id, values)
            else:
                for key, value in values.items():
                    if not torch.equal(value, self.cache[image_id][key]):
                        raise RuntimeError(f'C {key} changed under the content-only intervention')
            permutation, keys = grouped_permutation(logits[index], coarse[index], self.input_hw,
                image_id, 0 if self.seed is None else self.seed)
            if self.arm == 'correct': permutation = torch.arange(len(permutation))
            permutations.append(permutation)
            self.records.setdefault(image_id, dict(image_id=image_id, group_keys=keys.tolist(), arms={}))
        self.permutations = torch.stack(permutations)
        original = self.model.boundary_content._evidence
        if self.arm != 'correct': replace_bridge_evidence(self.model.boundary_content, output, self.permutations)
        altered = self.model.boundary_content._evidence
        relative = cpu((altered-original).float().norm(dim=-1)/original.float().norm(dim=-1).clamp_min(1e-12))
        changed = cpu((altered != original).any(-1))
        self.changed = changed
        for index, image_id in enumerate(self.image_ids):
            permutation = self.permutations[index]
            moved = permutation != torch.arange(len(permutation))
            donor_iou = iou(xyxy(coarse[index]), xyxy(coarse[index][permutation]), aligned=True)[moved]
            self.records[image_id]['arms'][self.arm] = dict(permutation=permutation.tolist(),
                queries=len(permutation), moved_queries=int(moved.sum()),
                evidence_changed_queries=int(changed[index].sum()),
                evidence_relative_l2_sum=float(relative[index][moved].sum()),
                donor_iou_sum=float(donor_iou.sum()), donor_iou_hist=torch.histc(donor_iou, bins=10, min=0, max=1).int().tolist(),
                donor_iou_ge_05=int((donor_iou >= .5).sum()), donor_iou_ge_09=int((donor_iou >= .9).sum()))

    def head_before(self, _module, inputs):
        self.head_calls += 1
        if self.batch_index != 0: return
        current = (cpu(inputs[0]), cpu(inputs[1]))
        if self.arm == 'correct':
            self.first_inputs, self.first_image_ids = current, list(self.image_ids)
        elif self.first_image_ids != self.image_ids or any(not torch.equal(a, b) for a, b in zip(current, self.first_inputs)):
            raise RuntimeError('First-layer query/native scale content changed before content reconstruction')

    def head_after(self, _module, _inputs, output):
        if self.batch_index != 0: return
        actual = cpu(output)
        if self.arm == 'correct':
            self.first_output = actual
            return
        delta = (actual-self.first_output).norm(dim=-1)
        correct_update = self.first_output-self.first_inputs[0]
        relative_q = delta/self.first_output.norm(dim=-1).clamp_min(1e-12)
        relative_update = delta/correct_update.norm(dim=-1).clamp_min(1e-12)
        cosine = torch.nn.functional.cosine_similarity(actual, self.first_output, dim=-1)
        for index, image_id in enumerate(self.image_ids):
            moved = self.permutations[index] != torch.arange(self.permutations.shape[1])
            self.records[image_id]['arms'][self.arm]['head_response'] = dict(inputs_identical=True,
                measured_queries=int(moved.sum()), changed_outputs=int((delta[index][moved] > 0).sum()),
                relative_q_l2_sum=float(relative_q[index][moved].sum()),
                relative_update_l2_sum=float(relative_update[index][moved].sum()),
                cosine_sum=float(cosine[index][moved].sum()))

    def after_model(self, _module, _inputs, output):
        if self.c_calls != 1 or self.head_calls != 1:
            raise RuntimeError('Expected one C selection and one content reconstruction per forward')
        for index, (image_id, target) in enumerate(zip(self.image_ids, self.targets)):
            cached, record = self.cache[image_id], self.records[image_id]
            if self.arm == 'correct' and 'pairs' not in cached:
                cached['pairs'] = fixed_coarse_pairs(cached['coarse'], target, self.input_hw)
                record['pairs'] = {key: value.tolist() for key, value in cached['pairs'].items() if key != 'gt_boxes'}
                record['gt_count'] = len(target['labels'])
            pairs = cached['pairs']
            metrics = fixed_pair_metrics(output['pred_boxes'][index], output['pred_logits'][index], pairs)
            permutation = self.permutations[index]
            metrics.update(pair_moved=(permutation != torch.arange(len(permutation)))[pairs['query_ids']].tolist(),
                pair_evidence_changed=self.changed[index][pairs['query_ids']].tolist())
            record['arms'][self.arm].update(metrics)

    def close(self):
        for handle in self.handles: handle.remove()


class ContextLoader:
    def __init__(self, loader, probe): self.loader, self.probe = loader, probe
    def __len__(self): return len(self.loader)
    def __getattr__(self, name): return getattr(self.loader, name)
    def __iter__(self):
        for index, (samples, targets) in enumerate(self.loader):
            self.probe.start_batch(targets, samples.shape[-2:], index)
            yield samples, targets


def summarize(records, metrics):
    comparisons = {}
    for arm in ('perm0', 'perm1'):
        rows = [row['arms'][arm] for row in records]
        queries = sum(row['queries'] for row in rows)
        moved = sum(row['moved_queries'] for row in rows)
        coverage = dict(queries=queries, moved_queries=moved, moved_fraction=moved/queries,
            evidence_changed_queries=sum(row['evidence_changed_queries'] for row in rows),
            mean_evidence_relative_l2_moved=sum(row['evidence_relative_l2_sum'] for row in rows)/moved if moved else None,
            mean_donor_coarse_iou=sum(row['donor_iou_sum'] for row in rows)/moved if moved else None,
            donor_coarse_iou_histogram_edges=[index/10 for index in range(11)],
            donor_coarse_iou_histogram_counts=[sum(row['donor_iou_hist'][index] for row in rows) for index in range(10)],
            donor_iou_ge_05_fraction=sum(row['donor_iou_ge_05'] for row in rows)/moved if moved else None,
            donor_iou_ge_09_fraction=sum(row['donor_iou_ge_09'] for row in rows)/moved if moved else None)
        groups = {}
        for group in ('all_pairs', 'small_all', 'small_coarse_iou_lt_0_5', 'small_coarse_iou_ge_0_5'):
            values = {key: [] for key in ('final_iou', 'gt_score', 'gt_rank', 'class_correct')}
            before, after, pair_moved, pair_changed = [], [], [], []
            for record in records:
                area, coarse = torch.tensor(record['pairs']['gt_area']), torch.tensor(record['pairs']['coarse_iou'])
                mask = torch.ones(len(area), dtype=torch.bool) if group == 'all_pairs' else area < 1024
                if group.endswith('lt_0_5'): mask &= coarse < .5
                if group.endswith('ge_0_5'): mask &= coarse >= .5
                a, b = record['arms']['correct'], record['arms'][arm]
                for key in values:
                    values[key].extend((torch.tensor(a[key], dtype=torch.float64)-torch.tensor(b[key], dtype=torch.float64))[mask].tolist())
                before.extend(torch.tensor(a['final_iou'])[mask].tolist())
                after.extend(torch.tensor(b['final_iou'])[mask].tolist())
                pair_moved.extend(torch.tensor(b['pair_moved'], dtype=torch.bool)[mask].tolist())
                pair_changed.extend(torch.tensor(b['pair_evidence_changed'], dtype=torch.bool)[mask].tolist())
            count = len(before)
            changes = torch.tensor(values['final_iou'])
            groups[group] = dict(pairs=count, moved_pairs=sum(pair_moved), evidence_changed_pairs=sum(pair_changed),
                correct_mean_final_iou=sum(before)/count if count else None,
                permuted_mean_final_iou=sum(after)/count if count else None,
                correct_minus_permuted={key: sum(value)/count if count else None for key, value in values.items()},
                correct_iou_better_fraction=float((changes > 1e-8).sum())/count if count else None,
                correct_iou_worse_fraction=float((changes < -1e-8).sum())/count if count else None)
        samples = [row['head_response'] for row in rows if 'head_response' in row]
        measured = sum(row['measured_queries'] for row in samples)
        head = dict(scope='first validation batch on each GPU only', images=len(samples),
            measured_moved_queries=measured, inputs_query_and_scale_content_identical=True,
            changed_outputs=sum(row['changed_outputs'] for row in samples),
            **{f'mean_{key}': sum(row[f'{key}_sum'] for row in samples)/measured if measured else None
               for key in ('relative_q_l2', 'relative_update_l2', 'cosine')})
        comparisons[arm] = dict(coverage=coverage, fixed_pairs=groups, head_response_sample=head,
            correct_minus_permuted_metric_points=[100*(a-b) for a, b in zip(metrics['correct'], metrics[arm])])
    return comparisons


def write_records(path, records):
    with gzip.open(path, 'wt') as stream:
        for row in records: stream.write(json.dumps(row, allow_nan=False)+'\n')


@torch.no_grad()
def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.query_boundary_content_live import install_boundary_content
    from tools.train_query_full80 import validate_protocol
    from tools.train_boundary_query import write_json
    dist_utils.setup_distributed(seed=0)
    output, failed, probe = Path(args.output_dir), False, None
    try:
        if dist_utils.get_world_size() != 8: raise ValueError('Expected one eight-GPU evaluation node')
        if dist_utils.is_main_process(): output.mkdir(parents=True, exist_ok=False)
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        model = cfg.model
        install_boundary_content(model)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        expected, weights = checkpoint['metrics']['coco_eval_bbox'], checkpoint['ema']['module']
        if checkpoint.get('epoch') != 87 or len(weights) != 1284 or len(expected) != 12:
            raise ValueError('Expected the fixed single-layer epoch88 best EMA')
        model.load_state_dict(weights, strict=True)
        del weights, checkpoint
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', dist_utils.get_rank())))
        model.float().to(device).eval().requires_grad_(False)
        criterion, postprocessor = cfg.criterion.to(device).eval(), cfg.postprocessor.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548: raise ValueError('Expected all548 validation images')
        probe = EvidenceProbe(model)
        contextual = ContextLoader(loader, probe)
        metrics = {}
        for arm, seed in (('correct', None), ('perm0', 0), ('perm1', 1)):
            probe.begin_arm(arm, seed)
            result, _ = evaluate(model, criterion, postprocessor, contextual, cfg.evaluator,
                                  device, epoch=87, use_wandb=False)
            metrics[arm] = result['coco_eval_bbox']
            if arm == 'correct' and max(abs(a-b) for a, b in zip(metrics[arm], expected)) > 1e-8:
                raise RuntimeError('Correct evidence failed exact12-metric source reproduction')
            if dist_utils.is_main_process():
                write_json(output/f'{arm}_metrics.json', dict(arm=arm, seed=seed, metrics=metrics[arm]))
        write_records(output/f'records_rank{dist_utils.get_rank()}.jsonl.gz', list(probe.records.values()))
        torch.distributed.barrier()
        if dist_utils.is_main_process():
            shards = []
            for rank in range(8):
                with gzip.open(output/f'records_rank{rank}.jsonl.gz', 'rt') as stream:
                    shards.append([json.loads(line) for line in stream])
            records, observed = unique_records(shards)
            if len(records) != 548: raise RuntimeError('Unique-image analysis coverage must be548')
            write_records(output/'records.jsonl.gz', records)
            write_json(output/'summary.json', dict(passed=True, checkpoint=args.checkpoint, component='ema',
                source_epoch=87, trained=False, precision='FP32_no_autocast', images=548,
                observed_rank_images=observed, padding_images_removed=observed-len(records),
                padding_policy='First occurrence in rank order, matching native COCO image deduplication',
                metrics=metrics, expected_metrics=expected,
                max_reproduction_deviation=max(abs(a-b) for a, b in zip(metrics['correct'], expected)),
                intervention='Only rebind boundary_content._evidence to a new within-image gathered tensor',
                strata=dict(predicted_class='argmax C selected logits',
                    scale='floor(log2(sqrt(normalized_w*normalized_h))/0.5)',
                    confidence='floor(max(sigmoid(C logits))/0.1), with1.0 in last bin'),
                seeds=[0, 1], singleton_policy='unchanged',
                invariants=dict(c_calls_per_forward=1, c_selection_boxes_logits_identical=True,
                    frontend_evidence_unmodified=True, first_batch_precontent_query_and_scale_content_identical=True),
                matching='C coarse-box IoU Hungarian, fixed on correct arm and reused; GT analysis only',
                paired_targets=sum(len(row['pairs']['query_ids']) for row in records),
                total_gt=sum(row['gt_count'] for row in records),
                interpretation='Fixed pairs are not independent object coverage; low permutation or donor diversity limits conclusions',
                comparisons=summarize(records, metrics)))
        torch.distributed.barrier()
    except BaseException as error:
        failed = True
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/f'failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        if probe is not None: probe.close()
        if failed and torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
        else: dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
