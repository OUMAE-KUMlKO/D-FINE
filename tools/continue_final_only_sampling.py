#!/usr/bin/env python3
"""Continue 23404 from its latest complete native state, with sampler gradient routing."""
import argparse
import json
from pathlib import Path
import sys
import time
import shutil

import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver.det_engine import train_one_epoch
from tools.continue_query_full80 import ContinuationSolver, load_references
from tools.train_final_only_sampling_full80 import RoutedSolver, POLICY
from tools.train_query_full80 import validate_protocol
from tools.train_boundary_query import write_json
from tools.evaluate_query_content_ablation import metric_vector, METRIC_TOLERANCE


def preserve_learning_rates(optimizer,scheduler,warmup):
    """Continue at the restored epoch80 rates without modifying scheduling state."""
    rates=[group['lr'] for group in optimizer.param_groups]
    if not warmup.finished() or set(rates)!={1.25e-5,2.5e-4}:
        raise ValueError('Expected finished warmup and original epoch80 learning rates')
    if list(scheduler.base_lrs)!=[group['initial_lr'] for group in optimizer.param_groups]:
        raise ValueError('Restored scheduler and optimizer base rates differ')
    return dict(factor=1.,before=rates,after=list(rates),policy='preserve_epoch80_lr')


def resume_metadata(state):
    required=('model','ema','optimizer','scaler','lr_scheduler','lr_warmup_scheduler')
    epoch=state.get('last_epoch',-1)
    continuation=state.get('checkpoint_role')=='final_only_sampling_continuation'
    if not 0<=epoch<119 or (epoch>79 and not continuation) or any(not isinstance(state.get(k),dict) or not state[k] for k in required):
        raise ValueError('Expected complete original80 or unfinished continuation state')
    attempts=(epoch+1)*404
    if not isinstance(state['ema'].get('module'),dict) or state['ema'].get('updates')!=attempts:
        raise ValueError('Native epoch/EMA attempt counters disagree')
    steps=[int(s['step']) for s in state['optimizer']['state'].values() if 'step' in s]
    if not steps or len(steps)!=len(state['optimizer']['state']) or min(steps)!=max(steps) or not 0<steps[0]<=attempts:
        raise ValueError('Inconsistent optimizer update counters')
    warm=state['lr_warmup_scheduler']
    if warm.get('last_step',-1)<500 or warm.get('warmup_duration')!=500:
        raise ValueError('Warmup must already be complete')
    carried_updates=carried_skips=0
    if continuation:
        completed=epoch+1-80
        carried_updates=state.get('continuation_optimizer_updates',-1)
        carried_skips=state.get('continuation_skipped_updates',-1)
        if (completed<0 or state.get('source_completed_epochs')!=80
                or state.get('completed_epochs')!=epoch+1 or state.get('continued_epochs')!=completed
                or min(carried_updates,carried_skips)<0 or carried_updates+carried_skips!=completed*404):
            raise ValueError('Continuation counters disagree with the saved epoch')
    return dict(source_epoch=epoch,source_completed_epochs=epoch+1,start_epoch=epoch+1,
                end_epoch_exclusive=120 if continuation else epoch+41,
                optimizer_updates=steps[0],ema_updates=attempts,skipped_updates=attempts-steps[0],
                resuming_continuation=continuation,carried_updates=carried_updates,carried_skips=carried_skips)


def select_candidate(candidates):
    if not candidates:
        raise ValueError('No complete native resume checkpoint')
    return max(candidates,key=lambda row:row['source_epoch'])


def select_source(source,output):
    status=json.loads((source/'results/status.json').read_text())
    if status['status']!='completed' or status['completed_epochs']!=80:
        raise ValueError('23404 must finish all80 epochs first')
    for component in ('ema','model'):
        if not json.loads((source/f'final_ablation_{component}.json').read_text())['passed']:
            raise ValueError('Original final ON/OFF must complete successfully')
    candidates=[]
    for name in ('best_stg2.pth','best_stg1.pth','last.pth'):
        path=source/'results'/name
        if path.exists():
            state=torch.load(path,map_location='cpu',weights_only=False)
            candidates.append(dict(path=str(path),**resume_metadata(state)))
            del state
    chosen=select_candidate(candidates)
    write_json(output/'resume_selection.json',dict(chosen=chosen,candidates=candidates,
        exact_epoch80_resume=chosen['source_epoch']==79))
    return chosen


class FinalOnlyContinuation(RoutedSolver):
    evaluate_components=ContinuationSolver.evaluate_components

    def load_resume_state(self,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        self.resume_info=resume_metadata(state)
        self.resume_metrics=({'ema':state['metrics'],'raw':state['raw_metrics']}
                             if self.resume_info['resuming_continuation'] else None)
        self.resume_best=state.get('best_ap_including_source',{})
        self.load_state_dict(state)
        for label,module,expected in (('model',dist_utils.de_parallel(self.model),state['model']),
                                      ('ema',self.ema.module,state['ema']['module'])):
            actual=module.state_dict()
            if actual.keys()!=expected.keys() or any(not torch.equal(v.detach().cpu(),expected[k]) for k,v in actual.items()):
                raise ValueError(f'{label} state not restored exactly')
        return self.resume_info

    def verify_first_steps(self,*_args):
        if self.successful_updates>=3:
            return
        expected=self.sampling_route.last_target.clone()
        torch.distributed.all_reduce(expected)
        expected/=dist_utils.get_world_size()*self.scaler.get_scale()
        actual=self.sampling_route.weight.grad
        # Native global clipping scales all gradients uniformly after DDP.
        norm2=expected.square().sum()
        coefficient=(actual*expected).sum()/norm2 if norm2>0 else expected.new_tensor(1.)
        if not 0<float(coefficient)<=1.0001:
            raise RuntimeError('Unexpected clipping scale for routed sampler gradient')
        torch.testing.assert_close(actual,expected*coefficient,atol=1e-7,rtol=1e-4)
        if self.sampling_route.pending is not None:
            raise RuntimeError('Sampler leaf replacement did not run')
        if dist_utils.is_main_process():
            print(json.dumps(dict(phase='continued_gradient_check',update=self.successful_updates+1,
                                  passed=True,clip_coefficient=float(coefficient))),flush=True)

    def continue40(self,source):
        self.train()
        info=self.resume_info
        if info['source_epoch']!=79 and not info['resuming_continuation']:
            raise ValueError('Expected epoch80 or a complete same-LR continuation state')
        lr_change=preserve_learning_rates(self.optimizer,self.lr_scheduler,self.lr_warmup_scheduler)
        self.check_hook=self.optimizer.register_step_pre_hook(self.verify_first_steps)
        initial=self.evaluate_components(self.last_epoch)
        exact=info['source_epoch']==79
        if self.resume_metrics is not None:
            if any(max(abs(a-b) for a,b in zip(metric_vector(initial[k]),metric_vector(self.resume_metrics[k])))>METRIC_TOLERANCE for k in initial):
                raise ValueError('Restored continuation raw/EMA metrics not reproduced')
        elif exact:
            evaluated=torch.load(source/'results/evaluated/last.pth',map_location='cpu',weights_only=False)
            for actual,expected in ((dist_utils.de_parallel(self.model).state_dict(),evaluated['model']),
                                    (self.ema.module.state_dict(),evaluated['ema']['module'])):
                if actual.keys()!=expected.keys() or any(not torch.equal(v.detach().cpu(),expected[k]) for k,v in actual.items()):
                    raise ValueError('Epoch80 full state differs from evaluated endpoint')
            del evaluated
            refs=load_references(source/'final_ablation_ema.json',source/'final_ablation_model.json')
            if any(max(abs(a-b) for a,b in zip(metric_vector(initial[k]),metric_vector(refs[k])))>METRIC_TOLERANCE for k in refs):
                raise ValueError('Epoch80 raw/EMA metrics not reproduced')
        protocol=dict(POLICY,epochs=info['end_epoch_exclusive'],continuation_epochs=40,
            checkpoint=self.cfg.resume,**info,learning_rate_change=lr_change,
            optimizer_scaler_ema_restored=True,warmup_restarted=False,augmentation_restarted=False,
            stage2_rollback=False,rng='Rebuilt seed0; source has no RNG state',
            exact_epoch80_resume=exact,initial_components=initial)
        if dist_utils.is_main_process():
            write_json(self.output_dir/'provenance.json',protocol)
            write_json(self.output_dir/'gradient_protocol.json',protocol)
            write_json(self.output_dir/'initial_validation.json',dict(passed=True,components=initial,
                exact_epoch80_reproduction=exact,source_completed_epochs=info['source_completed_epochs']))
        dist_utils.setup_seed(0)
        best={k:metric_vector(v)[0] for k,v in initial.items()}
        if info['resuming_continuation']:
            best={k:max(best[k],self.resume_best[k]) for k in best}
        updates,skips=info['carried_updates'],info['carried_skips']
        started=time.monotonic()
        if dist_utils.is_main_process():
            state=self.state_dict()
            state.update(checkpoint_role='final_only_sampling_continuation',metrics=initial['ema'],
                         raw_metrics=initial['raw'],continued_epochs=info['start_epoch']-80,
                         epoch=self.last_epoch,completed_epochs=self.last_epoch+1,source_completed_epochs=80,
                         continuation_optimizer_updates=updates,continuation_skipped_updates=skips,
                         best_ap_including_source=best)
            torch.save(state,self.output_dir/'initial.pth')
            for component in best:
                name=f'best_{component}.pth'
                if best[component]==metric_vector(initial[component])[0]:
                    torch.save(state,self.output_dir/name)
                else:
                    previous=Path(self.cfg.resume).parent/name
                    old=torch.load(previous,map_location='cpu',weights_only=False)
                    metric_key='metrics' if component=='ema' else 'raw_metrics'
                    if abs(metric_vector(old[metric_key])[0]-best[component])>1e-10:
                        raise ValueError('Historical best metric and checkpoint disagree')
                    del old
                    shutil.copy2(previous,self.output_dir/name)
            del state
        for epoch in range(info['start_epoch'],info['end_epoch_exclusive']):
            self.train_dataloader.set_epoch(epoch)
            self.train_dataloader.sampler.set_epoch(epoch)
            stats=train_one_epoch(self.model,self.criterion,self.train_dataloader,self.optimizer,self.device,epoch,
                use_wandb=False,epochs=info['end_epoch_exclusive'],max_norm=self.cfg.clip_max_norm,
                print_freq=self.cfg.print_freq,ema=self.ema,scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,writer=self.writer,output_dir=self.output_dir,
                log_optimizer_updates=True)
            if stats['optimizer_updates']+stats['optimizer_skipped_steps']!=404:
                raise RuntimeError('Wrong epoch update budget')
            updates+=stats['optimizer_updates'];skips+=stats['optimizer_skipped_steps']
            self.lr_scheduler.step();self.last_epoch=epoch
            if [group['lr'] for group in self.optimizer.param_groups]!=lr_change['before']:
                raise RuntimeError('Learning rate changed during same-LR continuation')
            metrics=self.evaluate_components(epoch)
            continued=epoch+1-80
            improved={k:metric_vector(metrics[k])[0]>best[k] for k in best}
            best={k:max(best[k],metric_vector(metrics[k])[0]) for k in best}
            record=dict(epoch=epoch,completed_epochs=epoch+1,continued_epochs=continued,
                metrics=metrics['ema'],raw_metrics=metrics['raw'],source_completed_epochs=80,
                restart_completed_epochs=info['source_completed_epochs'],
                continuation_optimizer_updates=updates,continuation_skipped_updates=skips,ema_updates=self.ema.updates,
                best_ap_including_source=best,train=stats,elapsed_seconds=time.monotonic()-started)
            if dist_utils.is_main_process():
                state=self.state_dict();state.update(record,checkpoint_role='final_only_sampling_continuation')
                torch.save(state,self.output_dir/'last.pth')
                for component in best:
                    if improved[component]:torch.save(state,self.output_dir/f'best_{component}.pth')
                with (self.output_dir/'metrics.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
                write_json(self.output_dir/'status.json',dict(record,status='completed' if continued==40 else 'training'))
            torch.distributed.barrier()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--source-run',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--resume-checkpoint',help='Complete interrupted same-LR continuation checkpoint')
    args=parser.parse_args();dist_utils.setup_distributed(seed=0)
    output=Path(args.output_dir);source=Path(args.source_run)
    failed=False
    try:
        if dist_utils.get_world_size()!=8:raise ValueError('Expected eight GPUs')
        if dist_utils.is_main_process():
            output.mkdir(parents=True,exist_ok=False)
            if args.resume_checkpoint:
                path=Path(args.resume_checkpoint).resolve()
                saved=torch.load(path,map_location='cpu',weights_only=False)
                metadata=resume_metadata(saved)
                if not metadata['resuming_continuation']:
                    raise ValueError('--resume-checkpoint requires a continuation checkpoint')
                write_json(output/'resume_selection.json',dict(chosen=dict(path=str(path),**metadata),
                    exact_epoch80_resume=False,interrupted_run=str(path.parent.parent)))
                del saved
            else:
                select_source(source,output)
        torch.distributed.barrier()
        chosen=json.loads((output/'resume_selection.json').read_text())['chosen']
        cfg=YAMLConfig(args.config);validate_protocol(cfg,'sampling')
        for key,value in dict(resume=chosen['path'],epochs=chosen['end_epoch_exclusive'],device='cuda',seed=0,
                              output_dir=str(output),summary_dir=str(output/'summary')).items():
            setattr(cfg,key,value);cfg.yaml_cfg[key]=value
        cfg.yaml_cfg['HGNetv2']['pretrained']=False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0);cfg.model
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg,sort_keys=False))
        FinalOnlyContinuation(cfg).continue40(source)
    except BaseException as error:
        failed=True
        if dist_utils.is_main_process():
            output.mkdir(parents=True,exist_ok=True)
            write_json(output/'failure.json',dict(error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        if failed:torch.distributed.destroy_process_group()
        else:dist_utils.cleanup()


if __name__=='__main__':main()
