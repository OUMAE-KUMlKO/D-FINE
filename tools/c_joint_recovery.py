"""Resume 25228 and retry a nonfinite prediction before DDP prepares backward."""
import json
import random
import numpy as np
import torch
import torch.distributed as dist


def check_checkpoint(state):
    if (state.get('completed_epochs') != 60 or state['epoch'] != 59 or state['last_epoch'] != 59
            or state['checkpoint_role'] != 'c_joint_direct_scratch120'
            or not state['c_projection_joint'] or state['evidence_mode'] != 'wide_band'
            or len(state['rank_rng']) != 8 or state['attempted_updates'] != 60*404
            or state['optimizer_updates'] + state['skipped_updates'] != state['attempted_updates']
            or state['ema']['updates'] != state['attempted_updates']
            or state['lr_scheduler']['last_epoch'] != 60):
        raise ValueError('Expected the complete epoch 60 state from job 25228')


def predictions(out, prefix=''):
    for key, value in out.items():
        if key in ('pred_boxes', 'pred_logits'):
            yield prefix + key, value
        elif isinstance(value, dict):
            yield from predictions(value, prefix + key + '.')
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                if isinstance(item, dict):
                    yield from predictions(item, f'{prefix}{key}.{i}.')


class Guard:
    """Wrap the raw model inside DDP, so a retry has only one reducer/backward pass."""
    def __init__(self, model, selection, epoch, output):
        self.model, self.selection = model, selection
        self.epoch, self.output = epoch, output
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.retries = 0
        self.buffers = [buf for m in model.modules()
                        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                        for buf in m.buffers(recurse=False)]

    def __enter__(self):
        self.local_forward = vars(self.model).get('forward')
        self.forward = self.model.forward
        self.model.forward = self.checked
        return self

    def __exit__(self, *_):
        if self.local_forward is None:
            del self.model.forward
        else:
            self.model.forward = self.local_forward

    @torch.no_grad()
    def bad(self, out, targets, retry):
        fields = dict(predictions(out))
        flags = torch.stack([~torch.isfinite(t).all() for t in fields.values()])
        bad = flags.any().to(torch.int32)
        if dist.is_initialized():
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if not bad.item():
            return False
        record = dict(epoch=self.epoch+1, batch=self.selection.calls, rank=self.rank,
                      precision='fp32_retry' if retry else 'amp',
                      invalid=[k for k,v in zip(fields, flags.tolist()) if v],
                      images=[int(t['image_id'].item()) for t in targets if 'image_id' in t])
        with (self.output / f'nonfinite_rank{self.rank}.jsonl').open('a') as stream:
            print(json.dumps(record), file=stream)
        return True

    def checked(self, *args, **kwargs):
        images = args[0]
        targets = kwargs.get('targets', ())
        sel = self.selection
        before = sel.calls, sel.count, sel.members
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state(images.device) if images.is_cuda else None
        buffers = [b.detach().clone() for b in self.buffers]
        out = self.forward(*args, **kwargs)
        if not self.bad(out, targets, False):
            return out
        del out
        self.retries += 1
        sel.calls, sel.count, sel.members = before
        with torch.no_grad():
            for buf, saved in zip(self.buffers, buffers):
                buf.copy_(saved)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if gpu_rng is not None:
            torch.cuda.set_rng_state(gpu_rng, images.device)
        with torch.autocast(device_type=images.device.type, enabled=False):
            out = self.forward(*args, **kwargs)
        if self.bad(out, targets, True):
            raise FloatingPointError(f'Nonfinite predictions after FP32 retry at epoch {self.epoch+1}, batch {sel.calls}')
        return out
