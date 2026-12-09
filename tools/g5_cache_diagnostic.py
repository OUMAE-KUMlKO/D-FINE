"""Temporary G5 grid/evidence cache diagnostic with differentiable reuse.

The frozen model source is left untouched. Example::

    with G5CacheDiagnostic(model, "shared_evidence") as diagnostic:
        output = model(images)
    print(diagnostic.report())

Counters accumulate across forwards; tensors are cleared at both forward
boundaries. This context patches Python call sites and must be used with one
model at a time, outside torch.compile or concurrent model execution.
For training, disable model.checkpoint_strips and optionally enable
checkpoint_encoding here. Only the encoder is recomputed during backward;
it receives saved tensor arguments and never reads the cleared cache.
"""

from contextvars import ContextVar
from copy import deepcopy
import sys

import torch
from torch.utils.checkpoint import checkpoint


class G5CacheDiagnostic:
    MODES = ("baseline", "fixed_grid", "shared_evidence")
    _owner = None
    _COUNTERS = (
        "head_calls", "grid_builds", "grid_cache_hits", "projection_calls",
        "projection_skips", "encode_calls", "evidence_cache_hits",
        "grid_sample_calls", "strip_encoder_calls", "edge_fusion_calls",
        "query_projection_calls", "score_head_calls",
    )

    def __init__(self, model, mode, checkpoint_encoding=False):
        if mode not in self.MODES:
            raise ValueError(f"Unknown G5 diagnostic mode: {mode!r}")
        self.model = model
        self.mode = mode
        self.checkpoint_encoding = checkpoint_encoding
        self.heads = list(model.refiner.heads)
        if len(self.heads) != 6:
            raise ValueError("G5 diagnostic requires the six independent layer heads")
        self.stats = {
            "mode": mode, "forwards": 0,
            "layers": [{name: 0 for name in self._COUNTERS} for _ in self.heads],
        }
        self._active_layer = ContextVar("g5_diagnostic_layer", default=None)
        self._encoding_layer = ContextVar("g5_diagnostic_encoding", default=None)
        self._restores = []
        self._forward_active = False
        self._grid = None
        self._evidence = None

    def report(self):
        """Return a JSON-serializable, independent snapshot of the counters."""
        return deepcopy(self.stats)

    def _replace(self, owner, name, value):
        existed = name in vars(owner)
        previous = vars(owner).get(name)
        setattr(owner, name, value)
        self._restores.append((owner, name, existed, previous))

    def _count(self, layer, counter):
        if self._forward_active:
            self.stats["layers"][layer][counter] += 1

    def _clear_cache(self):
        self._grid = None
        self._evidence = None

    def _install(self):
        head_module = sys.modules[type(self.heads[0]).__module__]
        prediction_class = head_module.PredictionStripHead
        prediction_module = sys.modules[prediction_class.__module__]
        original_model_forward = self.model.forward
        original_grid = prediction_class._candidate_grid
        original_encode = head_module.encode_distribution_candidates
        original_grid_sample = prediction_module.F.grid_sample

        def model_forward(*args, **kwargs):
            if (self.model.training and torch.is_grad_enabled()
                    and getattr(self.model, "checkpoint_strips", False)):
                raise RuntimeError(
                    "G5 cache training requires model.checkpoint_strips=False; "
                    "use checkpoint_encoding=True to checkpoint only the encoder"
                )
            self._clear_cache()
            self._forward_active = True
            self.stats["forwards"] += 1
            try:
                return original_model_forward(*args, **kwargs)
            finally:
                self._forward_active = False
                self._clear_cache()

        def candidate_grid(head, positions, *args, **kwargs):
            layer = self._active_layer.get()
            if layer is None or head is not self.heads[layer]:
                return original_grid(head, positions, *args, **kwargs)
            if self.mode != "baseline" and layer > 0:
                if self._grid is None or self._grid[0].shape[:3] != positions.shape:
                    raise RuntimeError("G5 grid cache is absent or has incompatible query dimensions")
                self._count(layer, "grid_cache_hits")
                return self._grid
            self._count(layer, "grid_builds")
            result = original_grid(head, positions, *args, **kwargs)
            if self.mode != "baseline":
                self._grid = result
            return result

        def encode_candidates(
            projected, grid, point_valid, batch_indices, strip_encoder, edge_fusion,
            hidden_dim, num_points, query_chunk_size,
        ):
            layer = self._active_layer.get()
            args = (projected, grid, point_valid, batch_indices, strip_encoder,
                    edge_fusion, hidden_dim, num_points, query_chunk_size)
            if layer is None or strip_encoder is not self.heads[layer].strip_encoder:
                return original_encode(*args)
            if self.mode == "shared_evidence" and layer > 0:
                expected = (*grid.shape[:3], hidden_dim)
                if self._evidence is None or self._evidence.shape != expected:
                    raise RuntimeError("G5 evidence cache is absent or has incompatible dimensions")
                self._count(layer, "evidence_cache_hits")
                return self._evidence
            self._count(layer, "encode_calls")
            token = self._encoding_layer.set(layer)
            try:
                if self.checkpoint_encoding and torch.is_grad_enabled():
                    result = checkpoint(original_encode, *args, use_reentrant=False)
                else:
                    result = original_encode(*args)
            finally:
                self._encoding_layer.reset(token)
            if self.mode == "shared_evidence":
                # The original head applies its query gate out of place. Keep
                # the raw candidate tensor, before that layer-specific gate.
                self._evidence = result
            return result

        def grid_sample(*args, **kwargs):
            layer = self._encoding_layer.get()
            if layer is not None:
                self._count(layer, "grid_sample_calls")
            return original_grid_sample(*args, **kwargs)

        self._replace(self.model, "forward", model_forward)
        self._replace(prediction_class, "_candidate_grid", candidate_grid)
        self._replace(head_module, "encode_distribution_candidates", encode_candidates)
        self._replace(prediction_module.F, "grid_sample", grid_sample)
        for layer, head in enumerate(self.heads):
            self._install_head(layer, head)

    def _install_head(self, layer, head):
        original_forward = head.forward
        original_projection = head.projection.forward

        def head_forward(*args, **kwargs):
            if not self._forward_active:
                return original_forward(*args, **kwargs)
            self._count(layer, "head_calls")
            token = self._active_layer.set(layer)
            try:
                return original_forward(*args, **kwargs)
            finally:
                self._active_layer.reset(token)

        def projection(*args, **kwargs):
            if self._active_layer.get() != layer:
                return original_projection(*args, **kwargs)
            if self.mode == "shared_evidence" and layer > 0:
                if self._evidence is None:
                    raise RuntimeError("G5 first-layer evidence must precede projection reuse")
                self._count(layer, "projection_skips")
                # Only encode_candidates consumes this temporary placeholder;
                # its cached branch does not read projected feature maps.
                return None
            self._count(layer, "projection_calls")
            return original_projection(*args, **kwargs)

        self._replace(head, "forward", head_forward)
        self._replace(head.projection, "forward", projection)
        for name, counter in (
            ("strip_encoder", "strip_encoder_calls"),
            ("edge_fusion", "edge_fusion_calls"),
            ("query_projection", "query_projection_calls"),
            ("score_head", "score_head_calls"),
        ):
            module = getattr(head, name)
            original = module.forward

            def counted(*args, original=original, counter=counter, **kwargs):
                if self._active_layer.get() == layer:
                    self._count(layer, counter)
                return original(*args, **kwargs)

            self._replace(module, "forward", counted)

    def __enter__(self):
        if G5CacheDiagnostic._owner is not None:
            raise RuntimeError("Only one G5CacheDiagnostic context may be installed at a time")
        G5CacheDiagnostic._owner = self
        try:
            self._install()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        while self._restores:
            owner, name, existed, previous = self._restores.pop()
            if existed:
                setattr(owner, name, previous)
            else:
                delattr(owner, name)
        self._forward_active = False
        self._clear_cache()
        if G5CacheDiagnostic._owner is self:
            G5CacheDiagnostic._owner = None
        return False
