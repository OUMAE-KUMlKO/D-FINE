"""Optional level-aware C selection and the frozen 25075 query prior for FP32 640px evaluation."""

from contextlib import contextmanager
import json
from pathlib import Path

import torch

from tools.c_level_selection import level_c_selection, _take


def load_query_prior(device):
    path = Path(__file__).resolve().parents[1] / 'configs/query_research/c_query_prior_25075.json'
    return torch.tensor(json.loads(path.read_text())['weight'], dtype=torch.float32, device=device)


def query_features(pool):
    """Read the six features in decoder order, after the final C selection."""
    ids = pool['selected_local']
    anchors = pool['ids'].gather(1, ids)
    top = _take(pool['base_logits'], ids).topk(2, dim=2).values
    size = _take(pool['boxes'], ids)[:, :, 2:]
    return torch.cat(
        [
            top[:, :, :1],
            top[:, :, :1] - top[:, :, 1:],
            (size * 640).clamp_min(0.01).log(),
            (anchors >= 6400)[..., None],
            (anchors >= 8000)[..., None],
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
