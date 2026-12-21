"""Resume the frozen joint-C training at epoch 61, including all optimizer state."""
import argparse
import json
from itertools import islice
from pathlib import Path
import sys
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import train_c_joint_direct_resume60 as base
from tools.c_joint_recovery import check_checkpoint, Guard
from tools.train_c_level_stage2 import validate_progress

dist_utils = base.dist_utils


def restore(args, output):
    cfg, _, _ = base.build_fresh_model(args.config, args.initialization)
    for key, value in dict(output_dir=str(output), summary_dir=str(output / 'summary'),
                           device='cuda', seed=0).items():
        setattr(cfg, key, value)
        cfg.yaml_cfg[key] = value
    solver = base.WideEvidenceFull120Solver(cfg)
    solver.train()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    check_checkpoint(state)
    solver.load_state_dict(state)
    solver.resume_start = solver.successful_updates = state['optimizer_updates']
    base.check_projection_group(dist_utils.de_parallel(solver.model), solver.optimizer)
    validate_progress(60, state['attempted_updates'], solver.successful_updates, state['skipped_updates'],
                      solver.lr_scheduler.last_epoch, solver.ema.updates)
    if (solver.last_epoch != 59 or not solver.optimizer.state
            or len(solver.optimizer.state) != len(state['optimizer']['state'])
            or [g['lr'] for g in solver.optimizer.param_groups] != state['learning_rates']
            or solver.scaler.state_dict() != state['scaler']
            or solver.lr_warmup_scheduler.last_step != state['lr_warmup_scheduler']['last_step']):
        raise RuntimeError('Incomplete training state after restoration')
    solver.provenance = dict(state['initialization'], continuation=str(args.checkpoint),
                             resumed_after=60, source_job=25228)
    progress = {k:state[k] for k in ('best_ap','optimizer_updates','skipped_updates',
                'attempted_updates','ema_updates','elapsed_seconds','learning_rates','completed_epochs')}
    rank = dist_utils.get_rank()
    rng = state['rank_rng'][rank]
    del state
    checks = dist_utils.all_gather(dict(rank=rank, epoch=solver.last_epoch+1,
        updates=solver.successful_updates, ema=solver.ema.updates, scale=solver.scaler.get_scale(),
        scheduler=solver.lr_scheduler.last_epoch, warmup=solver.lr_warmup_scheduler.last_step))
    if dist_utils.is_main_process():
        (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg,sort_keys=False))
        base.write_json(output/'provenance.json',dict(progress, checkpoint=str(args.checkpoint),
            restored=checks, from_job=25228, phase=args.phase, next_epoch=61, epochs=120, world_size=8,
            total_batch_size=16, preflight_discarded=args.phase=='train',worker_rng_saved=False))
        base.write_json(output/'status.json',dict(progress,status='restored'))
        print('restored', checks[0], flush=True)
    base.restore_rng(solver, rng, rank)
    return solver, progress


class TwoBatches:
    def __init__(self, loader): self.loader = loader
    def __iter__(self): return islice(self.loader, 2)
    def __len__(self): return 2


def smoke(solver):
    """One simulated rank-4 invalid box plus one clean AMP batch. Nothing is saved for training."""
    loader=solver.train_dataloader
    loader.set_epoch(60)
    loader.sampler.set_epoch(60)
    raw=dist_utils.de_parallel(solver.model)
    with (base.wide_training_context(raw) as diagnostic,
          base.DirectSelection(raw,solver.c_selector,solver.c_weight) as selection,
          Guard(raw,selection,60,solver.output_dir) as guard):
        solver.active_diagnostic=diagnostic
        if dist_utils.get_rank() == 4:
            original=guard.forward
            def inject_once(*args, **kwargs):
                out=original(*args, **kwargs)
                guard.forward=original
                return dict(out, pred_boxes=torch.full_like(out['pred_boxes'], float('nan')))
            guard.forward=inject_once
        stats=base.train_one_epoch(solver.model,solver.criterion,TwoBatches(loader),solver.optimizer,
            solver.device,60,epochs=120,use_wandb=False,max_norm=solver.cfg.clip_max_norm,
            print_freq=2,ema=solver.ema,scaler=solver.scaler,lr_warmup_scheduler=solver.lr_warmup_scheduler,
            log_optimizer_updates=True,grad_clip_fn=base.clip_detector)
        counts=base.validate_cache_counts(diagnostic.report())
        row=dict(rank=dist_utils.get_rank(), retries=guard.retries, calls=selection.calls,
                 forwards=counts['forwards'], updates=solver.successful_updates-solver.resume_start,
                 skips=stats['optimizer_skipped_steps'], ema_updates=solver.ema.updates)
        if (row['retries'],row['calls'],row['forwards'],row['updates'],row['skips'],row['ema_updates']) != (1,2,3,2,0,24242):
            raise RuntimeError(f'Unexpected preflight outcome {row}')
    ranks=dist_utils.all_gather(row)
    if dist_utils.is_main_process():
        base.write_json(solver.output_dir/'preflight.json',dict(passed=True,ranks=ranks,simulated_rank=4))
        print('resume preflight passed',ranks[0],flush=True)


def main():
    ap=argparse.ArgumentParser()
    for key in ('config','checkpoint','initialization','output-dir'):
        ap.add_argument('--'+key,required=True)
    ap.add_argument('--phase',choices=('smoke','train'),required=True)
    args=ap.parse_args()
    output=Path(args.output_dir)
    if args.phase=='train':
        report=json.loads((output.parent/'probe/preflight.json').read_text())
        if not report['passed'] or len(report['ranks'])!=8:
            raise RuntimeError('Recovery preflight incomplete')
    dist_utils.setup_distributed(seed=0)
    failed=False
    try:
        if dist_utils.get_world_size()!=8:
            raise ValueError('Expected one complete eight GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True,exist_ok=False)
        torch.distributed.barrier()
        solver,progress=restore(args,output)
        if args.phase=='smoke':
            smoke(solver)
        else:
            solver.run_epochs(progress)
            if solver.last_epoch!=119:
                raise RuntimeError('Incomplete continuation')
    except BaseException as error:
        failed=True
        if output.is_dir():
            base.write_json(output/f'failure_rank{dist_utils.get_rank()}.json',dict(error=repr(error)))
        raise
    finally:
        base.single.cleanup(failed)


if __name__=='__main__': main()
