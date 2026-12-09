#!/usr/bin/env python3
"""Permute evidence only at the trained new content head's fourth argument."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.diagnose_single_content_evidence import (
    EvidenceProbe, ContextLoader, cpu, summarize, unique_records, write_records)


class NewContentEvidenceProbe(EvidenceProbe):
    def __init__(self, model):
        super().__init__(model)
        self.real_bridge = model.boundary_content
        # Reuse the original permutation/coverage recorder on an independent holder.
        # Assigning holder._evidence never changes the real bridge or frontend output.
        self.model = SimpleNamespace(boundary_content=SimpleNamespace(_evidence=None))
        self.handles.extend([
            self.real_bridge.point_head.register_forward_pre_hook(self.point_before),
            self.real_bridge.point_head.register_forward_hook(self.point_after)])

    def start_batch(self, targets, input_hw, index):
        super().start_batch(targets, input_hw, index)
        self.point_calls = 0

    def frontend(self, module, inputs, output):
        self.original_evidence = self.real_bridge._evidence
        self.model.boundary_content._evidence = self.original_evidence
        super().frontend(module, inputs, output)
        self.new_evidence_argument = self.model.boundary_content._evidence
        if self.real_bridge._evidence is not self.original_evidence:
            raise RuntimeError('The shared evidence cache must never be rebound by this diagnosis')

    def head_after(self, _module, _inputs, output):
        if self.batch_index != 0: return
        actual = cpu(output)
        if self.arm == 'correct': self.first_old_output = actual
        elif not torch.equal(actual, self.first_old_output):
            raise RuntimeError('The retained content head output changed under a new-head-only intervention')

    def point_before(self, _module, inputs):
        self.point_calls += 1
        if len(inputs) != 4 or not torch.equal(inputs[3], self.original_evidence):
            raise RuntimeError('Expected the original evidence at the new head input boundary')
        if self.batch_index == 0:
            actual = tuple(cpu(value) for value in inputs[:3])
            if self.arm == 'correct': self.first_point_inputs = actual
            elif any(not torch.equal(a, b) for a, b in zip(actual, self.first_point_inputs)):
                raise RuntimeError('New head q, points or attention changed before evidence replacement')
        return (*inputs[:3], self.new_evidence_argument)

    def point_after(self, _module, _inputs, output):
        if self.batch_index != 0: return
        actual = cpu(output)
        if self.arm == 'correct':
            self.first_delta = actual
            return
        difference = (actual-self.first_delta).norm(dim=-1)
        correct_query = self.first_old_output+self.first_delta
        relative_q = difference/correct_query.norm(dim=-1).clamp_min(1e-12)
        relative_delta = difference/self.first_delta.norm(dim=-1).clamp_min(1e-12)
        cosine = torch.nn.functional.cosine_similarity(actual, self.first_delta, dim=-1)
        for index, image_id in enumerate(self.image_ids):
            moved = self.permutations[index] != torch.arange(self.permutations.shape[1])
            self.records[image_id]['arms'][self.arm]['head_response'] = dict(
                branch='new_point_head_only', inputs_identical=True, old_head_output_identical=True,
                measured_queries=int(moved.sum()), changed_outputs=int((difference[index][moved] > 0).sum()),
                relative_q_l2_sum=float(relative_q[index][moved].sum()),
                relative_update_l2_sum=float(relative_delta[index][moved].sum()),
                cosine_sum=float(cosine[index][moved].sum()))

    def after_model(self, module, inputs, output):
        if self.point_calls != 1: raise RuntimeError('Expected one new content head call per forward')
        super().after_model(module, inputs, output)


def summarize_new_head(records, metrics):
    result = summarize(records, metrics)
    for comparison in result.values():
        response = comparison.pop('head_response_sample')
        response['mean_delta_difference_relative_updated_query'] = response.pop('mean_relative_q_l2')
        response['mean_delta_difference_relative_correct_delta'] = response.pop('mean_relative_update_l2')
        response['mean_delta_cosine'] = response.pop('mean_cosine')
        response.update(old_head_output_exact=True, native_query_points_attention_exact=True,
            query_denominator='Retained old-head output plus correct new-head delta',
            update_denominator='Correct new-head delta only')
        comparison['new_head_response_sample'] = response
    return result


@torch.no_grad()
def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.preflight_query_boundary_point_content import restore_retained_weights
    from tools.query_boundary_point_content import install_boundary_point_content
    from tools.train_boundary_query import write_json
    from tools.train_query_full80 import validate_protocol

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
        bridge = install_boundary_point_content(model)
        base = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if base.get('epoch') != 87 or len(base['ema']['module']) != 1284:
            raise ValueError('Expected the retained single-layer epoch88 EMA baseline')
        restore_retained_weights(model, base['ema']['module'])
        del base
        head = torch.load(args.head_checkpoint, map_location='cpu', weights_only=False)
        completed = head.get('completed_epochs', 0)
        if (head.get('aggregation_order') != 'pooled' or head.get('arm') != 'pooled'
                or not isinstance(completed, int) or completed <= 0 or head.get('epoch') != completed-1
                or head.get('data_epoch') != 88+completed-1
                or head.get('initialization_component') != 'ema' or head.get('seed') != 0
                or Path(head.get('source_checkpoint', '')).resolve() != Path(args.checkpoint).resolve()
                or not isinstance(head.get('head_state'), dict)
                or not isinstance(head.get('metrics'), list) or len(head['metrics']) != 12):
            raise ValueError('Selected pooled head source/epoch/mode is inconsistent')
        bridge.point_head.load_state_dict(head['head_state'], strict=True)
        bridge.point_head.aggregation_order = 'pooled'
        expected, data_epoch = head['metrics'], head['data_epoch']
        del head
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', dist_utils.get_rank())))
        model.float().to(device).eval().requires_grad_(False)
        criterion, postprocessor = cfg.criterion.to(device).eval(), cfg.postprocessor.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548: raise ValueError('Expected all548 validation images')
        probe = NewContentEvidenceProbe(model)
        contextual = ContextLoader(loader, probe)
        metrics = {}
        for arm, seed in (('correct', None), ('perm0', 0), ('perm1', 1)):
            probe.begin_arm(arm, seed)
            result, _ = evaluate(model, criterion, postprocessor, contextual, cfg.evaluator,
                                  device, epoch=data_epoch, use_wandb=False)
            metrics[arm] = result['coco_eval_bbox']
            if len(metrics[arm]) != 12: raise RuntimeError('Expected all12 diagnostic metrics')
            if arm == 'correct' and max(abs(a-b) for a, b in zip(metrics[arm], expected)) > 1e-8:
                raise RuntimeError('Correct new-head evidence failed exact source-head reproduction')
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
            if len(records) != 548: raise RuntimeError('Expected548 unique images after padding removal')
            write_records(output/'records.jsonl.gz', records)
            write_json(output/'summary.json', dict(passed=True, trained=False, precision='FP32_no_autocast',
                base_checkpoint=args.checkpoint, head_checkpoint=args.head_checkpoint,
                aggregation_order='pooled', head_completed_epochs=completed,
                head_selection='Selected by existing validation AP; exploratory same-weight diagnosis, not an independent generalization claim',
                intervention='Only replace the fourth positional argument E of boundary_content.point_head',
                original_shared_evidence_cache_unmodified=True, original_content_head_kept_on_correct_evidence=True,
                c_calls_per_forward=1, c_selection_boxes_logits_identical=True,
                old_head_output_identity_scope='First validation batch on each rank',
                images=548, observed_rank_images=observed, padding_images_removed=observed-548,
                padding_policy='First occurrence in rank order', seeds=[0, 1],
                grouping='Same image/predicted C class; normalized log2sqrt(w*h) bins0.5 and sigmoid-confidence bins0.1',
                singleton_policy='unchanged', metrics=metrics, expected_head_metrics=expected,
                max_reproduction_deviation=max(abs(a-b) for a, b in zip(metrics['correct'], expected)),
                matching='C coarse-box IoU Hungarian fixed on correct and reused; GT used for analysis only',
                paired_targets=sum(len(row['pairs']['query_ids']) for row in records),
                total_gt=sum(row['gt_count'] for row in records),
                interpretation='Fixed pairs are not independent object coverage; limited permutation/donor diversity limits conclusions',
                comparisons=summarize_new_head(records, metrics)))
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
    parser.add_argument('--head-checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
