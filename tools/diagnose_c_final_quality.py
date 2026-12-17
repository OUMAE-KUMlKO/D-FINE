#!/usr/bin/env python3
"""Check final-quality C targets and isolated gradients on 32 training images."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.c_final_quality import CFinalQualityContext
from tools.diagnose_c_shared_training import prepare_sample, gradient_relation
from tools.evaluate_c_reranking_strength import write_json
from tools.train_c_native_anchor_pair import training_mode

PREFIXES = ('frontend.boundary_encoder.', 'frontend.fusion.', 'frontend.delta_projection.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from tools.query_boundary_content_live import install_boundary_content
    from tools.train_g5_wide_evidence_full120 import freeze_unused_encoders, wide_training_context, validate_cache_counts
    from tools.train_query_full80 import criterion_fp32_inputs
    from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, snapshot_frozen_state, check_frozen_state
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one full eight-GPU node')
    rank = dist_utils.get_rank()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(str(args.config))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    model = cfg.model
    install_boundary_content(model)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint['epoch'] != 85 or len(checkpoint['ema']['module']) != 1284:
        raise ValueError('Expected the same epoch86 EMA used by previous C diagnostics')
    model.load_state_dict(checkpoint['ema']['module'], strict=True)
    del checkpoint
    if freeze_unused_encoders(model) != 249920:
        raise ValueError('Inactive later G5 encoder count changed')
    frozen = snapshot_frozen_state(model)
    model.float().to(device)
    training_mode(model)
    criterion = cfg.criterion.to(device).train()
    criterion.register_forward_pre_hook(criterion_fp32_inputs, with_kwargs=True)
    active = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    scored = [(name, p) for name, p in active if name.startswith(PREFIXES)]
    score_parameters = tuple(p for _, p in scored)
    if sum(p.numel() for p in score_parameters) != 20832:
        raise ValueError('Expected only the existing 20,832 C scoring parameters')
    before = [p.detach().clone() for p in score_parameters]
    for key in ('img_folder', 'ann_file'):
        cfg.yaml_cfg['val_dataloader']['dataset'][key] = cfg.yaml_cfg['train_dataloader']['dataset'][key]
    dataset = cfg.val_dataloader.dataset
    chosen = random.Random(0).sample(range(len(dataset)), 32)
    rows = []
    for index in chosen[rank::8]:
        images, target, small = prepare_sample(dataset, index, device)
        rng = capture_torch_rng()
        original = None
        if not rows:
            with torch.no_grad(), wide_training_context(model, checkpoint_encoding=False):
                output = model(images, targets=[target])
                loss = criterion(output, [target], epoch=85, step=0, global_step=85*404, epoch_step=404)
                original = dict(pred_logits=output['pred_logits'].cpu(), pred_boxes=output['pred_boxes'].cpu(),
                                losses={key: value.detach().cpu() for key, value in loss.items()})
            del output, loss
            restore_torch_rng(rng)
        with CFinalQualityContext(model, criterion, weight=.1) as context:
            with wide_training_context(model, checkpoint_encoding=False) as execution:
                with torch.autocast('cuda', enabled=False):
                    output = model(images, targets=[target])
                    losses = criterion(output, [target], epoch=85, step=0, global_step=85*404, epoch_step=404)
                    if original is not None:
                        for key in ('pred_logits', 'pred_boxes'):
                            if not torch.equal(output[key].detach().cpu(), original[key]):
                                raise RuntimeError('Auxiliary context changed the original forward')
                        old = {key: value for key, value in losses.items() if key != 'loss_c_final_quality'}
                        if old.keys() != original['losses'].keys() or not all(
                                torch.equal(value.detach().cpu(), original['losses'][key]) for key, value in old.items()):
                            raise RuntimeError('An original criterion loss changed')
                    all_aux_grads = torch.autograd.grad(context.last_auxiliary,
                        tuple(p for _, p in active), allow_unused=True, retain_graph=True)
                    leaking = [name for (name, _), grad in zip(active, all_aux_grads)
                               if not name.startswith(PREFIXES) and grad is not None]
                    if leaking:
                        raise RuntimeError(f'Auxiliary gradient escaped C scoring: {leaking}')
                    aux = torch.cat([grad.detach().flatten() for (name, _), grad in zip(active, all_aux_grads)
                                     if name.startswith(PREFIXES) and grad is not None]).double()
                    gradients = {'quality': aux}
                    for name, loss in [('pool', losses['loss_vfl_enc_0']),
                                       ('selected_original', context.last_selected_original)]:
                        values = torch.autograd.grad(loss, score_parameters, retain_graph=True, allow_unused=True)
                        gradients[name] = torch.cat([torch.zeros_like(p).flatten() if value is None
                            else value.detach().flatten() for p, value in zip(score_parameters, values)]).double()
                    if not all(torch.isfinite(g).all() and g.norm() > 0 for g in gradients.values()):
                        raise RuntimeError('Missing or nonfinite score-branch gradient')
                    old_gradient = gradients['selected_original']
                    row = dict(image_id=int(target['image_id']), dataset_index=index,
                        gt_count=len(small), small_gt_count=int(small.sum()), target_stats=dict(context.last_stats),
                        gradient_relations=dict(pool_vs_quality=gradient_relation(gradients['pool'], aux),
                            selected_original_vs_quality=gradient_relation(old_gradient, aux)),
                        relative_selected_gradient_change=float((aux-old_gradient).norm()/old_gradient.norm()),
                        weighted_aux_over_pool_norm=float(.1*aux.norm()/gradients['pool'].norm()),
                        gradient_norms={k: float(v.norm()) for k,v in gradients.items()},
                        direct_auxiliary_gradient_isolated=True,
                        original_forward_and_losses_exact=original is not None,
                        execution=validate_cache_counts(execution.report()))
                    rows.append(row)
                    print(json.dumps(dict(rank=rank, image_id=row['image_id'],
                        selected_cosine=row['gradient_relations']['selected_original_vs_quality']['cosine'],
                        weighted_aux_ratio=row['weighted_aux_over_pool_norm'])), flush=True)
        del output, losses, gradients, all_aux_grads, images, target
    check_frozen_state(model, frozen)
    if not all(torch.equal(p, value) for p,value in zip(score_parameters,before)):
        raise RuntimeError('A probe changed a scoring parameter')
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('Read-only autograd.grad probe must not accumulate parameter gradients')
    shards = dist_utils.all_gather(rows)
    if rank == 0:
        rows = [row for shard in shards for row in shard]
        if len(rows) != 32 or len({row['image_id'] for row in rows}) != 32:
            raise RuntimeError('Need 32 unique training images')
        scalar_keys = [k for k,v in rows[0]['target_stats'].items()
                       if (isinstance(v, int) and not isinstance(v,bool)) or k in ('quality_l1', 'target_l1')]
        summary = dict(images=32, gt_count=sum(r['gt_count'] for r in rows),
            small_gt_count=sum(r['small_gt_count'] for r in rows),
            target_stat_sums={k:sum(r['target_stats'][k] for r in rows) for k in scalar_keys},
            mean_target_stats={k:sum(r['target_stats'][k] for r in rows)/32 for k in rows[0]['target_stats'] if k not in scalar_keys},
            mean_selected_target_gradient_cosine=sum(r['gradient_relations']['selected_original_vs_quality']['cosine'] for r in rows)/32,
            mean_pool_gradient_cosine=sum(r['gradient_relations']['pool_vs_quality']['cosine'] for r in rows)/32,
            mean_relative_selected_gradient_change=sum(r['relative_selected_gradient_change'] for r in rows)/32,
            mean_weighted_aux_over_pool_norm=sum(r['weighted_aux_over_pool_norm'] for r in rows)/32,
            max_weighted_aux_over_pool_norm=max(r['weighted_aux_over_pool_norm'] for r in rows))
        # Admission is a local responsiveness check, not evidence of AP improvement.
        distinct = (summary['mean_selected_target_gradient_cosine'] < .98
                    and summary['mean_relative_selected_gradient_change'] > .1)
        bounded = summary['mean_weighted_aux_over_pool_norm'] <= 1
        report = dict(passed=True, proceed_to_short_pair=bool(distinct and bounded),
            gate=dict(selected_target_cosine_below=.98, relative_gradient_change_above=.1,
                      mean_weighted_aux_over_pool_norm_at_most=1, target_gradient_distinct=distinct,
                      auxiliary_scale_bounded=bounded),
            initialization=dict(checkpoint=str(args.checkpoint),component='ema.module',epoch=85),
            weight=.1, training_steps=0, auxiliary_parameters=20832, all_direct_auxiliary_gradients_isolated=True,
            original_forward_and_losses_exact_on_first_image_each_rank=True, frozen_and_bn_unchanged=True,
            all_parameters_unchanged=True, seed=0, training_image_indices=chosen,
            model_mode='train with frozen BN and original DN/aux; no optimizer', summary=summary, per_image=rows)
        write_json(args.output/'report.json',report)
        print(json.dumps(dict(proceed_to_short_pair=report['proceed_to_short_pair'],summary=summary)),flush=True)
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
