#!/usr/bin/env python3
"""Zero-training replay with one fixed original-C-class residual-centering rule."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_class_center_replay import ClassCenterReplayContext
from tools.c_independent_missed_ranking import install_independent_missed_head
from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.evaluate_c_native_class_ranking import check_source
from tools.evaluate_c_reranking_strength import build_model, RecordingLoader, write_json
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state

METHOD = 'frozen_actual_swap_feedback_head_original_c_class_residual_centering'
HEAD_METHOD = 'frozen_c_independent_pool_proxy_vfl_vs_protected_actual_swap_feedback'
MODES = ('original', 'global', 'centered')


def selection_statistics(source, actual):
    removed = ~torch.isin(source, actual)
    added = ~torch.isin(actual, source)
    if source.numel() != 300 or actual.numel() != 300 or actual.unique().numel() != 300:
        raise RuntimeError('Expected300 unique actual and original C candidates')
    if int(removed.sum()) != int(added.sum()):
        raise RuntimeError('Fixed query budget requires equal removed and added counts')
    return dict(removed_count=int(removed.sum()), added_count=int(added.sum()),
        removed_source_ranks=(torch.where(removed)[0]+1).tolist(),
        removed_pool_local=source[removed].tolist(), added_pool_local=actual[added].tolist(),
        **{f'removed_top{k}': int(removed[:k].sum()) for k in (100, 200, 250)})


def residual_statistics(learned_scores, base_scores):
    residual = learned_scores.detach().double()-base_scores.detach().double()
    if not bool(torch.isfinite(residual).all()):
        raise RuntimeError('Expected finite head score residuals')
    centered = residual-residual.mean()
    return dict(mean=float(residual.mean()), centered_std=float(centered.square().mean().sqrt()),
                range=float(residual.max()-residual.min()))


def class_statistics(classes, source, actual, residual=None):
    counts = torch.bincount(classes, minlength=10)
    original = torch.bincount(classes[source], minlength=10)
    selected = torch.bincount(classes[actual], minlength=10)
    result = dict(pool_class_counts=counts.cpu(), source_selected_class_counts=original.cpu(),
                  selected_class_counts=selected.cpu(), selected_class_count_delta=(selected-original).cpu())
    if residual is not None:
        values = residual.detach().double()
        means = values.new_zeros(10).scatter_add_(0, classes, values)/counts.clamp_min(1)
        total = (values-values.mean()).square().mean()
        between = (means[classes]-values.mean()).square().mean()
        result['residual_variance'] = dict(total=float(total), between_classes=float(between),
            between_over_total=float(between/total) if float(total) > 0 else 0.)
    return result


def check_frontend(context, output):
    original = context.original_output
    if output['content'].requires_grad or output['boxes_unact'].requires_grad:
        raise RuntimeError('Reference and content detach interfaces changed')
    if context.mode != 'centered':
        if output is not original:
            raise RuntimeError('Original/global modes must preserve native frontend outputs')
        return
    retained = output['pool']['selected_local'] == context.original_pool['selected_local']
    if not context.retained_tuple_exact or not torch.equal(retained.sum(-1), context.retained_count):
        raise RuntimeError('Centered regather retained-slot bookkeeping changed')
    for key in ('content', 'boxes_unact'):
        if not torch.equal(output[key][retained], original[key][retained]):
            raise RuntimeError(f'Centering changed retained {key}')
    if not torch.equal(output['pool']['selected_boundary_evidence'][retained],
                       original['pool']['selected_boundary_evidence'][retained]):
        raise RuntimeError('Centering changed retained Q evidence')
    for key, value in original.items():
        if key not in ('content', 'boxes_unact', 'pool') and output[key] is not value:
            raise RuntimeError(f'Centering changed original frontend field: {key}')
    if not torch.equal(output['pool']['selection_scores'], context.centered_scores):
        raise RuntimeError('Actual centered selection scores differ from the declared rule')


class ReplayRecorder:
    def __init__(self, model, context, rank):
        self.model, self.context, self.rank = model, context, rank
        self.targets, self.mode = None, None
        self.records, self.padding_counts, self.handles = {}, {}, []

    def begin(self, mode):
        self.mode, self.batch_index = mode, -1
        self.padding_counts[mode] = 0

    def capture_input(self, _module, inputs):
        self.batch_index += 1
        if tuple(inputs[0].shape[-2:]) != (640, 640) or self.targets is None:
            raise RuntimeError('Expected aligned fixed640 validation inputs')
        self.padding = distributed_padding_mask(self.rank, self.batch_index, 4, 8, 548, len(self.targets))
        self.padding_counts[self.mode] += sum(self.padding)

    def capture_pool(self, _module, _inputs, output):
        context, pool = self.context, output['pool']
        check_frontend(context, output)
        if (pool['logits'].shape[1:] != (1200, 10)
                or pool['selected_local'].shape[1:] != (300,)
                or pool['selected_boundary_evidence'].shape[1:] != (300, 4, 3, 32)):
            raise RuntimeError('Original C1200/Q300/evidence384 interface changed')
        if not torch.equal(pool['selected_local'], context.actual_selected):
            raise RuntimeError('Recorded and actual candidate selections differ')
        if not torch.equal(context.classes, pool['logits'].argmax(-1)):
            raise RuntimeError('Centering groups must use original C predicted classes')
        for index, target in enumerate(self.targets):
            if self.padding[index]:
                continue
            image_id = int(target['image_id'])
            ids = pool['ids'][index].detach().cpu()
            source = context.source_selected[index].detach().cpu()
            actual = context.actual_selected[index].detach().cpu()
            classes = context.classes[index].detach()
            if self.mode == 'original':
                if image_id in self.records or not torch.equal(source, actual):
                    raise RuntimeError('Original mode must uniquely record the native C selection')
                self.records[image_id] = dict(pool_ids=ids, source_selected=source,
                    source_selected_ids=ids[source], classes=classes.cpu(), modes={})
            row = self.records[image_id]
            if (not torch.equal(ids, row['pool_ids']) or not torch.equal(source, row['source_selected'])
                    or not torch.equal(classes.cpu(), row['classes'])):
                raise RuntimeError('Original C identities, predicted classes or source ranking changed')
            residual = (context.learned_scores[index]-context.base_scores[index]
                        if context.learned_scores is not None else None)
            item = dict(selected_local=actual, selected_ids=ids[actual], selection=selection_statistics(source, actual),
                **class_statistics(classes, source.to(classes.device), actual.to(classes.device), residual))
            if residual is not None:
                item.update(residual_values=residual.detach().cpu(),
                    centered_scores=context.centered_scores[index].detach().cpu(),
                    class_means=context.class_means[index].detach().cpu(),
                    same_class_gap_max_abs_error=float(context.gap_error[index]),
                    residual=residual_statistics(context.learned_scores[index], context.base_scores[index]))
                if not torch.equal(item['pool_class_counts'], context.class_counts[index].cpu()):
                    raise RuntimeError('Class residual statistics do not cover the original full pool')
            if self.mode == 'global':
                if not torch.equal(context.global_selected[index], context.actual_selected[index]):
                    raise RuntimeError('Global case must retain the trained head native Top300')
            elif self.mode == 'centered':
                expected = context.centered_scores[index].argsort(descending=True, stable=True)[:300]
                if not torch.equal(expected, context.actual_selected[index]):
                    raise RuntimeError('Centered case must use the fixed centered-score Top300')
                item.update(retained_tuple_exact=True, retained_count_vs_global=int(context.retained_count[index]))
            row['modes'][self.mode] = item

    def capture_final(self, _module, _inputs, output):
        if output['pred_boxes'].shape[1:] != (300, 4) or output['pred_logits'].shape[1:] != (300, 10):
            raise RuntimeError('Original final300-query interface changed')

    def __enter__(self):
        self.handles = [self.model.register_forward_pre_hook(self.capture_input),
                        self.model.frontend.register_forward_hook(self.capture_pool),
                        self.model.register_forward_hook(self.capture_final)]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.targets = None


def summarize(records):
    summary = {}
    for mode in MODES:
        rows = [row['modes'][mode] for row in records.values()]
        stats = dict(images=len(rows), images_with_exchange=sum(row['selection']['removed_count'] > 0 for row in rows))
        for key in ('removed_count', 'added_count', 'removed_top100', 'removed_top200', 'removed_top250'):
            stats[key] = sum(row['selection'][key] for row in rows)
        stats['removed_per_image'] = stats['removed_count']/len(rows)
        stats['removed_source_rank_histogram'] = torch.bincount(torch.tensor(
            [rank for row in rows for rank in row['selection']['removed_source_ranks']],
            dtype=torch.long), minlength=301)[1:].tolist()
        for key in ('pool_class_counts', 'source_selected_class_counts', 'selected_class_counts', 'selected_class_count_delta'):
            stats[key] = torch.stack([row[key] for row in rows]).sum(0).tolist()
        if mode != 'original':
            stats['residual_per_image'], stats['residual_variance_per_image'] = {}, {}
            for destination, source_key, fields in (
                    ('residual_per_image', 'residual', ('mean', 'centered_std', 'range')),
                    ('residual_variance_per_image', 'residual_variance', ('total', 'between_classes', 'between_over_total'))):
                for key in fields:
                    values = torch.tensor([row[source_key][key] for row in rows], dtype=torch.float64)
                    stats[destination][key] = dict(mean=float(values.mean()), min=float(values.min()), max=float(values.max()))
            stats['same_class_gap_max_abs_error'] = max(row['same_class_gap_max_abs_error'] for row in rows)
        if mode == 'centered':
            stats.update(retained_tuple_exact=all(row['retained_tuple_exact'] for row in rows),
                         minimum_same_slot_retained_vs_global=min(row['retained_count_vs_global'] for row in rows))
        summary[mode] = stats
    return summary


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    criterion = cfg.criterion.to(device).eval()
    check_source(model, criterion, metadata)
    saved = torch.load(args.head_checkpoint, map_location='cpu', weights_only=False)
    if (saved['method'] != HEAD_METHOD or saved['arm'] != 'feedback' or saved['step'] != 200
            or saved['head_mode'] != 'joint_mlp' or saved['source_component'] != 'ema.module'
            or saved['source_checkpoint'] != metadata['checkpoint']
            or metadata['epoch'] != 85 or round(metadata['expected_metrics'][0]*100, 6) != 30.354534):
        raise ValueError('Expected original epoch86 EMA plus24979 feedback200 head')
    head = install_independent_missed_head(model)
    if sum(p.numel() for p in head.parameters()) != 9281:
        raise RuntimeError('Expected existing9,281-parameter head')
    head.load_state_dict(saved['head'], strict=True)
    model.float().eval().requires_grad_(False).to(device)
    frozen = snapshot_frozen_state(model)
    global_expected = saved['metrics']['metrics12']
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    results, start = {}, time.monotonic()
    with ClassCenterReplayContext(model) as context, ReplayRecorder(model, context, rank) as recorder:
        for mode in MODES:
            context.mode = mode
            recorder.begin(mode)
            loader.generator = torch.Generator().manual_seed(100000+rank)
            result = evaluate_model(cfg, model, criterion, RecordingLoader(loader, recorder), device, 85)
            result.update(action_mode=mode, scoring_intervention=mode != 'original', training_updates=0)
            expected = metadata['expected_metrics'] if mode == 'original' else global_expected if mode == 'global' else None
            if expected is not None and result['metrics12'] != expected:
                raise RuntimeError(f'{mode}: all twelve source metrics must reproduce exactly')
            check_frozen_state(model, frozen)
            results[mode] = result
        shards = [None]*8 if rank == 0 else None
        torch.distributed.gather_object(dict(records=recorder.records, padding=recorder.padding_counts),
                                       object_gather_list=shards, dst=0)
    check_frozen_state(model, frozen)
    if rank == 0:
        records, padding = {}, {mode: 0 for mode in MODES}
        for shard in shards:
            if records.keys() & shard['records'].keys():
                raise RuntimeError('Real image identities overlap after explicit padding exclusion')
            records.update(shard['records'])
            for mode in MODES:
                padding[mode] += shard['padding'][mode]
        if len(records) != 548 or any(count != 4 for count in padding.values()):
            raise RuntimeError('Expected548 real images and four excluded sampler entries per mode')
        metadata.update(method=METHOD, source_entry=str(Path(__file__).resolve()),
            helper=str(ROOT/'tools/c_class_center_replay.py'), head_checkpoint=str(args.head_checkpoint.resolve()),
            head_source_method=saved['method'], head_source_arm='feedback', head_source_step=200,
            head_parameters=9281, new_training_updates=0, seed=0, dtype='float32',
            reference=str(args.reference.resolve()), global_expected_metrics=global_expected,
            original_and_head_frozen=True, optimizer_created=False, additional_image_sampling=False,
            centered_rule='Cmax + head_residual - per-image mean head_residual for original-C argmax class, computed over fullpool1200',
            class_quota=False, gt_frequency_weighting=False, gt_free_selection=True,
            original_q_six_wide_g5_300queries=True, ddf=False,
            statistics='only548 real images; raw residual over fullpool1200. Between-class variance is count-weighted class-mean variance, divided by total population residual variance; reports contain per-image summaries.',
            saved_records='pool IDs, original C predicted classes, complete raw residual and centered score vectors, class means/counts and selected IDs; no image/memory features or final prediction cache',
            interpretation='Single-rule zero-training centering of the same learned head. Same-class score differences retained up to floating-point tolerance; no GT, class quotas or frequency weights.')
        comparison = {f'{a}_minus_{b}_points': [100*(x-y) for x,y in
            zip(results[a]['metrics12'], results[b]['metrics12'])]
            for a,b in (('global','original'), ('centered','original'), ('centered','global'))}
        report = dict(passed=True, initialization=metadata, cases=results, comparison=comparison,
            images=548, padding_excluded=padding, original_metrics12_exact=True,
            global_trained_head_metrics12_exact=True, frozen_original_and_head_state_exact=True,
            context_closed=True, training_updates=0, selection_statistics=summarize(records),
            elapsed_seconds=time.monotonic()-start)
        torch.save(dict(initialization=metadata, images=records), args.output/'records.pt')
        write_json(args.output/'comparison.json', comparison)
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, images=548, comparison=comparison)), flush=True)
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'head-checkpoint', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
