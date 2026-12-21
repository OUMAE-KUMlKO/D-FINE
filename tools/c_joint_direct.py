"""Joint C projection training, with the same evidence used for pool classification and Q."""
import torch

def check_projection_group(raw,opt):
    groups=[g for g in opt.param_groups if g.get('c_projection')]
    params=list(raw.frontend.projection.parameters())
    if (len(groups)!=1 or groups[0].get('initial_lr')!=5e-5 or
            set(map(id,groups[0]['params']))!=set(map(id,params)) or
            sum(p.numel() for p in params if p.requires_grad)!=8224):
        raise ValueError('Expected a dedicated trainable 8224-parameter C projection')

def clip_detector(opt,max_norm):
    for separate in (False,True):
        params=[p for g in opt.param_groups if bool(g.get('c_projection'))==separate for p in g['params']]
        if not params:raise RuntimeError('Missing projection or detector group')
        torch.nn.utils.clip_grad_norm_(params,max_norm)

class Probe:
    """Measure the two outgoing branches separately in the disposable DDP preflight."""
    def __init__(self):
        self.norms={}
    def watch(self,key,tensor):
        assert tensor.requires_grad
        def record(g):
            if g is not None:
                self.norms[key]=float(g.detach().float().norm())
        tensor.register_hook(record)
    def branch(self,module,args):
        # LevelContext captures the original raw evidence first. Only this view enters pool scoring.
        view=args[0].view_as(args[0])
        self.watch('pool',view)
        return (view,)
    def handoff(self,module,args,out):
        self.watch('q',out['pool']['selected_boundary_evidence'])
