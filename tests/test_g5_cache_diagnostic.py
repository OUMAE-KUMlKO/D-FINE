"""Small CPU checks against the frozen, evaluated G5 implementation."""

import importlib
import json
from contextlib import contextmanager
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output/g5_single_content_ap30458_validation_20261206/source"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOURCE))
from src.zoo.dfine.strip_probability_head import StripProbabilityHead


class SixHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([
            StripProbabilityHead(
                4, 4, hidden_dim=64, num_points=3, query_chunk_size=2,
                query_fusion="channel_gate", detach_inputs=False,
            ) for _ in range(6)
        ])
        for index, head in enumerate(self.refiner.heads):
            nn.init.normal_(head.score_head[-1].weight, std=0.03)
            nn.init.normal_(head.query_projection.weight, std=0.1)
            nn.init.constant_(head.query_projection.bias, 0.1 * index)
        self.fail_after_first = False

    def forward(self, feature, query, boxes):
        outputs = []
        for index, head in enumerate(self.refiner.heads):
            current_boxes = boxes + boxes.new_tensor([0.015 * index, 0, 0.01 * index, 0])
            prior = torch.linspace(-0.4, 0.5, 132, device=feature.device)
            prior = prior.expand(*query.shape[:2], -1) * (1 + index * 0.1)
            outputs.append(head(feature, query + index * 0.2, current_boxes, (64, 64), {
                "pred_corners": prior, "ref_points": boxes,
                "up": feature.new_tensor([0.5]), "reg_scale": feature.new_tensor([4.0]),
            }))
            if self.fail_after_first and index == 0:
                raise RuntimeError("deliberate forward failure")
        return outputs


@contextmanager
def setup_model():
    torch.manual_seed(7)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model = SixHeads().eval()
    feature = torch.randn(1, 4, 8, 9)
    query = torch.randn(1, 3, 4)
    boxes = torch.tensor([[[0.40, 0.45, 0.2, 0.25],
                           [0.55, 0.60, 0.3, 0.2],
                           [0.65, 0.30, 0.25, 0.2]]])
    yield model, (feature, query, boxes)
    torch.set_num_threads(previous_threads)


def diagnostic_class():
    assert (ROOT / "tools/g5_cache_diagnostic.py").is_file(), "G5 cache diagnostic is not implemented"
    return importlib.import_module("tools.g5_cache_diagnostic").G5CacheDiagnostic


def observe(model):
    """Observe actual modules, independently of diagnostic counters."""
    counts = [{name: 0 for name in (
        "projection", "strip_encoder", "edge_fusion", "query_projection", "score_head",
    )} for _ in range(6)]
    score_inputs, query_outputs, handles = {}, {}, []
    for index, head in enumerate(model.refiner.heads):
        for name in counts[index]:
            def count(_module, _args, _output, index=index, name=name):
                counts[index][name] += 1
            # A forward hook also fires for a skipped projection wrapper. Count
            # convolution execution separately below instead.
            if name != "projection":
                handles.append(getattr(head, name).register_forward_hook(count))
        handles.append(head.score_head.register_forward_pre_hook(
            lambda _m, args, index=index: score_inputs.__setitem__(index, args[0].detach().clone())
        ))
        handles.append(head.query_projection.register_forward_hook(
            lambda _m, _a, output, index=index: query_outputs.__setitem__(index, output.detach().clone())
        ))
    return counts, score_inputs, query_outputs, handles


def test_modes_execute_required_work_and_preserve_first_layer(setup_model, mode):
    model, inputs = setup_model
    Diagnostic = diagnostic_class()
    with torch.no_grad():
        original = model(*inputs)
    counts, score_inputs, query_outputs, handles = observe(model)
    head_module = sys.modules[StripProbabilityHead.__module__]
    prediction_class = head_module.PredictionStripHead
    encode = head_module.encode_distribution_candidates
    grid_fn = prediction_class._candidate_grid
    encoded, grids = {}, {}
    encoder_indices = {id(h.strip_encoder): i for i, h in enumerate(model.refiner.heads)}
    head_indices = {id(h): i for i, h in enumerate(model.refiner.heads)}

    def record_encode(*args, **kwargs):
        result = encode(*args, **kwargs)
        encoded[encoder_indices[id(args[4])]] = result.detach().clone()
        return result

    def record_grid(head, *args, **kwargs):
        result = grid_fn(head, *args, **kwargs)
        grids[head_indices[id(head)]] = tuple(t.clone() for t in result)
        return result

    # Wrap the actual Conv2d implementation, beneath any diagnostic wrapper.
    projection_calls = [0] * 6
    saved_forwards = []
    for index, head in enumerate(model.refiner.heads):
        saved_forwards.append(head.projection.forward)
        def projection(*args, index=index, **kwargs):
            projection_calls[index] += 1
            return saved_forwards[index](*args, **kwargs)
        head.projection.forward = projection

    with patch.object(head_module, "encode_distribution_candidates", record_encode), \
            patch.object(prediction_class, "_candidate_grid", record_grid), torch.no_grad():
        with Diagnostic(model, mode) as diagnostic:
            actual = model(*inputs)
            report = diagnostic.report()
            assert json.loads(json.dumps(diagnostic.stats)) == report
    for handle in handles:
        handle.remove()
    for key in original[0]:
        torch.testing.assert_close(actual[0][key], original[0][key], rtol=0, atol=0)
    if mode == "baseline":
        for expected_layer, actual_layer in zip(original, actual):
            for key in expected_layer:
                torch.testing.assert_close(actual_layer[key], expected_layer[key], rtol=0, atol=0)
    assert projection_calls == ([1] * 6 if mode != "shared_evidence" else [1, 0, 0, 0, 0, 0])
    assert len(grids) == (6 if mode == "baseline" else 1)
    assert len(encoded) == (1 if mode == "shared_evidence" else 6)
    assert report["forwards"] == 1
    for index, layer in enumerate(report["layers"]):
        reuse = index > 0 and mode == "shared_evidence"
        assert layer["head_calls"] == 1
        assert layer["grid_builds"] == int(index == 0 or mode == "baseline")
        assert layer["grid_cache_hits"] == int(index > 0 and mode != "baseline")
        assert layer["projection_calls"] == int(not reuse)
        assert layer["projection_skips"] == int(reuse)
        assert layer["encode_calls"] == int(not reuse)
        assert layer["evidence_cache_hits"] == int(reuse)
        assert layer["grid_sample_calls"] == (0 if reuse else 2)
        assert layer["strip_encoder_calls"] == counts[index]["strip_encoder"] == (0 if reuse else 2)
        assert layer["edge_fusion_calls"] == counts[index]["edge_fusion"] == (0 if reuse else 2)
        assert layer["query_projection_calls"] == counts[index]["query_projection"] == 1
        assert layer["score_head_calls"] == counts[index]["score_head"] == 1
        evidence = encoded[0 if reuse else index]
        gate = 1 + query_outputs[index][:, None, None].tanh()
        torch.testing.assert_close(score_inputs[index][..., :64], evidence * gate)
        # Offsets and priors must still use this layer's current values.
        current_boxes = inputs[2].reshape(-1, 4) + inputs[2].new_tensor([0.015 * index, 0, 0.01 * index, 0])
        edges = torch.cat((current_boxes[:, :2] - current_boxes[:, 2:] / 2,
                           current_boxes[:, :2] + current_boxes[:, 2:] / 2), -1)
        positions = actual[index]["candidate_positions"].reshape(3, 4, 33)
        offsets = (positions - edges[..., None]) / current_boxes[:, 2:].repeat(1, 2)[..., None]
        torch.testing.assert_close(score_inputs[index][..., 72], offsets)
        prior = torch.linspace(-0.4, 0.5, 132).reshape(4, 33) * (1 + index * 0.1)
        torch.testing.assert_close(score_inputs[index][..., 73], prior.log_softmax(-1).expand(3, -1, -1))
        if mode != "baseline":
            torch.testing.assert_close(actual[index]["candidate_valid"], actual[0]["candidate_valid"])
    if mode == "fixed_grid":
        assert not torch.allclose(encoded[0], encoded[1])


def test_cache_resets_for_new_batch_and_context_restores(setup_model, mode):
    model, inputs = setup_model
    Diagnostic = diagnostic_class()
    head_module = sys.modules[StripProbabilityHead.__module__]
    original_encode = head_module.encode_distribution_candidates
    original_grid = head_module.PredictionStripHead._candidate_grid
    originals = [model.forward] + [h.forward for h in model.refiner.heads] + [h.projection.forward for h in model.refiner.heads]
    second_inputs = tuple(value.repeat(2, *([1] * (value.ndim - 1))) for value in inputs)
    second_inputs = (second_inputs[0] + 2, second_inputs[1] - 0.5, second_inputs[2])
    with Diagnostic(model, mode) as diagnostic, torch.no_grad():
        model(*inputs)
        second = model(*second_inputs)
        assert diagnostic.stats["forwards"] == 2
        assert diagnostic.stats["layers"][0]["encode_calls"] == 2
    assert head_module.encode_distribution_candidates is original_encode
    assert head_module.PredictionStripHead._candidate_grid is original_grid
    restored = [model.forward] + [h.forward for h in model.refiner.heads] + [h.projection.forward for h in model.refiner.heads]
    assert originals == restored
    assert "forward" not in model.__dict__
    assert all("forward" not in h.__dict__ and "forward" not in h.projection.__dict__ for h in model.refiner.heads)
    with Diagnostic(model, mode), torch.no_grad():
        fresh = model(*second_inputs)
    for previous, new in zip(second, fresh):
        for key in previous:
            torch.testing.assert_close(previous[key], new[key], rtol=0, atol=0)


def test_failure_restores_and_does_not_capture_unrelated_head(setup_model):
    model, inputs = setup_model
    Diagnostic = diagnostic_class()
    unrelated = StripProbabilityHead(4, 4, hidden_dim=64, num_points=3, query_fusion="channel_gate").eval()
    feature, query, boxes = inputs
    distribution = {"pred_corners": torch.zeros(1, 3, 132), "ref_points": boxes,
                    "up": torch.tensor([0.5]), "reg_scale": torch.tensor([4.0])}
    with torch.no_grad():
        expected = unrelated(feature, query, boxes, (64, 64), distribution)
    head_module = sys.modules[StripProbabilityHead.__module__]
    original_encode = head_module.encode_distribution_candidates
    original_grid = head_module.PredictionStripHead._candidate_grid
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "deliberate forward failure"):
        with Diagnostic(model, "shared_evidence") as diagnostic, torch.no_grad():
            model(*inputs)
            actual = unrelated(feature, query, boxes, (64, 64), distribution)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            assert diagnostic.stats["layers"][0]["head_calls"] == 1
            model.fail_after_first = True
            model(*inputs)
    assert head_module.encode_distribution_candidates is original_encode
    assert head_module.PredictionStripHead._candidate_grid is original_grid
    assert "forward" not in model.__dict__
    assert all("forward" not in h.__dict__ and "forward" not in h.projection.__dict__ for h in model.refiner.heads)


class G5CacheDiagnosticTests(unittest.TestCase):
    def test_baseline(self):
        with setup_model() as value:
            test_modes_execute_required_work_and_preserve_first_layer(value, "baseline")

    def test_fixed_grid(self):
        with setup_model() as value:
            test_modes_execute_required_work_and_preserve_first_layer(value, "fixed_grid")

    def test_shared_evidence(self):
        with setup_model() as value:
            test_modes_execute_required_work_and_preserve_first_layer(value, "shared_evidence")

    def test_fixed_grid_cache_reset(self):
        with setup_model() as value:
            test_cache_resets_for_new_batch_and_context_restores(value, "fixed_grid")

    def test_shared_evidence_cache_reset(self):
        with setup_model() as value:
            test_cache_resets_for_new_batch_and_context_restores(value, "shared_evidence")

    def test_failure_and_unrelated_head(self):
        with setup_model() as value:
            test_failure_restores_and_does_not_capture_unrelated_head(value)


if __name__ == "__main__":
    unittest.main()
