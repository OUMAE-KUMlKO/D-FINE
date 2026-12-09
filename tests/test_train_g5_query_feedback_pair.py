import importlib

import unittest
import torch
from torch import nn


def protocol():
    name = 'tools.g5_query_feedback_experiment'
    assert importlib.util.find_spec(name) is not None, 'paired feedback protocol is not implemented'
    return importlib.import_module(name)


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.decoder = nn.Module()
        self.decoder.decoder.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])
        self.first_sampling_head = nn.Linear(2, 2)
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([nn.Linear(2, 2) for _ in range(6)])
        self.g5_query_feedback_head = nn.Module()
        for name, shape in [('query_projection', (256, 64)), ('key_projection', (64, 64)),
                            ('value_projection', (64, 64)), ('output_projection', (64, 256))]:
            setattr(self.g5_query_feedback_head, name, nn.Linear(*shape, bias=False))
        self.g5_query_feedback_head.edge_embedding = nn.Embedding(4, 64)
        nn.init.zeros_(self.g5_query_feedback_head.output_projection.weight)


def check_only_second_decoder_and_enabled_feedback_are_trainable():
    p = protocol()
    model = Fixture()
    control = p.configure_trainable(model, 'control')
    assert set(control) == {'decoder.decoder.layers.1.weight', 'decoder.decoder.layers.1.bias'}
    assert not model.g5_query_feedback_enabled
    feedback = p.configure_trainable(model, 'feedback')
    assert set(feedback) == set(control) | set(p.HEAD_SHAPES)
    assert model.g5_query_feedback_enabled and model.refiner.first_layer_enabled
    assert all(not param.requires_grad for name, param in model.named_parameters()
               if name not in feedback)


def check_head_gradient_does_not_change_existing_decoder_clipping():
    p = protocol()
    model = Fixture()
    selected = p.configure_trainable(model, 'feedback')
    for name, parameter in selected.items():
        parameter.grad = torch.full_like(parameter, 10000. if name.startswith(p.HEAD_PREFIX) else 2.)
    p.clip_groups(selected)
    expected = .1 / (24. ** .5 + 1e-6) * 2.
    assert torch.allclose(model.decoder.decoder.layers[1].weight.grad,
                          torch.full((2, 2), expected))
    optimizer = p.optimizer_for(selected)
    assert [(g['name'], g['lr']) for g in optimizer.param_groups] == [('decoder', 1e-5), ('feedback', 1e-4)]


def check_source_loading_allows_only_five_zero_start_head_tensors():
    p = protocol()
    model = Fixture()
    original = {key: value.clone() for key, value in model.state_dict().items()
                if not key.startswith(p.HEAD_PREFIX)}
    assert set(p.load_source_state(model, original)) == set(p.HEAD_SHAPES)
    broken = dict(original)
    broken.pop('first_sampling_head.weight')
    with unittest.TestCase().assertRaisesRegex(ValueError, 'Only.*feedback'):
        p.load_source_state(model, broken)
    model.g5_query_feedback_head.output_projection.weight.data.fill_(1.)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'zero'):
        p.load_source_state(model, original)


class ProtocolTests(unittest.TestCase):
    test_trainable = staticmethod(check_only_second_decoder_and_enabled_feedback_are_trainable)
    test_separate_clipping = staticmethod(check_head_gradient_does_not_change_existing_decoder_clipping)
    test_source_load = staticmethod(check_source_loading_allows_only_five_zero_start_head_tensors)


if __name__ == '__main__':
    unittest.main()
