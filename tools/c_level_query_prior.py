"""Optional level-aware C selection and six-feature priors for FP32 640px evaluation."""

from contextlib import contextmanager
import json
from pathlib import Path

import torch

from tools.c_level_selection import level_c_selection, _take, level_limits


def load_query_prior(device, *, source='E86'):
    files = {'E86': 'c_query_prior_25075.json', 'W1': 'c_query_prior_25122.json'}
    if source not in files:
        raise ValueError(f'Unknown C prior source: {source}')
    path = Path(__file__).resolve().parents[1] / 'configs/query_research' / files[source]
    return torch.tensor(json.loads(path.read_text())['weight'], dtype=torch.float32, device=device)


def query_features(pool):
    """Read the six features in the order supplied by selected_local."""
    ids = pool['selected_local']
    anchors = pool['ids'].gather(1, ids)
    p4, p5 = level_limits(pool)
    top = _take(pool['base_logits'], ids).topk(2, dim=2).values
    size = _take(pool['boxes'], ids)[:, :, 2:]
    return torch.cat(
        [
            top[:, :, :1],
            top[:, :, :1] - top[:, :, 1:],
            (size * pool.get('image_size', 640)).clamp_min(0.01).log(),
            (anchors >= p4)[..., None],
            (anchors >= p5)[..., None],
        ],
        dim=2,
    )


@contextmanager
def query_prior(model, weight):
    """Compute once in the frontend and add to each query's final logits after LQE."""
    delta = None

    def capture(module, args, output):
        nonlocal delta
        delta = query_features(output['pool']) @ weight

    def deliver(module, args, output):
        nonlocal delta
        if delta is None or delta.shape != output['pred_logits'].shape[:2]:
            raise RuntimeError('Unaligned C query prior')
        scores = output['pred_logits'] + delta[..., None]
        delta = None
        return dict(output, pred_logits=scores)

    capture_handle = model.frontend.register_forward_hook(capture)
    deliver_handle = model.register_forward_hook(deliver)
    try:
        yield
    finally:
        deliver_handle.remove()
        capture_handle.remove()


@contextmanager
def level_c_with_prior(model):
    """Use inside the usual shared-wide G5 evaluation context, on the unwrapped model."""
    weight = load_query_prior(next(model.parameters()).device)
    with level_c_selection(model), query_prior(model, weight):
        yield


def admission_pool(pool, raw_evidence, weight):
    """Give the C competition a temporary ranking with its original cutoff score."""
    old = pool['selected_local']
    n = old.shape[1]
    ids = torch.arange(pool['ids'].shape[1], device=old.device)[None].expand_as(pool['ids'])
    delta = query_features(dict(pool, selected_local=ids)) @ weight
    score = pool['logits'].amax(-1)
    cutoff = (score + delta).topk(n, dim=1).values[:, -1:]
    offset = cutoff - score.gather(1, old[:, -1:])
    logits = pool['logits'] + (delta - offset)[..., None]
    # Sort the actual FP32 scores used by LevelSelection, including ties at the cutoff.
    selected = logits.amax(-1).argsort(dim=1, descending=True, stable=True)[:, :n]
    evidence = _take(raw_evidence, selected).reshape_as(pool['selected_boundary_evidence'])
    return dict(pool, logits=logits, selected_local=selected, selected_boundary_evidence=evidence)


@contextmanager
def level_c_with_admission(model, *, admission_prior='E86', ranking_prior=None):
    """Use one prior for both stages unless a separate final ranking prior is specified."""
    device = next(model.parameters()).device
    weight = load_query_prior(device, source=admission_prior)
    ranking = weight if ranking_prior is None else load_query_prior(device, source=ranking_prior)

    def prepare(pool, raw):
        return admission_pool(pool, raw, weight)

    with level_c_selection(model, prepare_pool=prepare), query_prior(model, ranking):
        yield
