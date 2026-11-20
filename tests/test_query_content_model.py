"""Selected boundary evidence changes content without changing C selection."""

import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from tests.test_boundary_score_model import FeatureEncoder, gather, tiny_decoder


def frontend_case():
    torch.manual_seed(19)
    original = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=4, pool_size=360,
                                     evidence_dim=8, query_conditioned=True)
    with torch.no_grad():
        original.delta_projection.weight.normal_(std=.3)
        original.query_gate.weight.normal_(std=.1)
    content = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=4, pool_size=360,
                                    evidence_dim=8, query_conditioned=True,
                                    use_query_content=True)
    missing, unexpected = content.load_state_dict(original.state_dict(), strict=False)
    assert missing and all(key.startswith('content_head.') for key in missing)
    assert not unexpected
    memory = torch.randn(2, 400, 16, requires_grad=True)
    feature = torch.randn(2, 16, 20, 20, requires_grad=True)
    logits = torch.randn(2, 400, 4, requires_grad=True)
    anchors = torch.randn(1, 400, 4, requires_grad=True)
    bbox_head, score_head = nn.Linear(16, 4), nn.Linear(16, 4)

    def run(frontend):
        return frontend(memory, logits, anchors, feature, bbox_head, score_head, [[20, 20]])

    return original, content, run, (memory, feature, logits, anchors, bbox_head, score_head)


def test_content_head_shape_initialization_and_default_state_compatibility():
    original = BoundaryScoreFrontEnd()
    content = BoundaryScoreFrontEnd(use_query_content=True)
    assert original.content_head is None
    assert not original.content_enabled
    assert content.content_enabled
    head = content.content_head
    assert isinstance(head[0], nn.LayerNorm) and head[0].normalized_shape == (384,)
    assert isinstance(head[1], nn.Linear) and (head[1].in_features, head[1].out_features) == (384, 32)
    assert isinstance(head[2], nn.GELU)
    assert (head[3].in_features, head[3].out_features) == (32, 256)
    assert sum(p.numel() for p in head.parameters()) == 21536
    assert not head[3].weight.count_nonzero() and not head[3].bias.count_nonzero()
    assert all(key.startswith('content_head.') for key in set(content.state_dict()) - set(original.state_dict()))
    torch.manual_seed(8)
    reference = BoundaryScoreFrontEnd()
    torch.manual_seed(8)
    enabled = BoundaryScoreFrontEnd(use_query_content=True)
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(enabled.state_dict()[key], value, rtol=0, atol=0)


def test_nonzero_c_score_zero_content_preserves_every_frontend_value():
    original, content, run, _ = frontend_case()
    reference, actual = run(original), run(content)
    assert reference['pool']['boundary_delta'].count_nonzero()
    for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes'):
        torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
    for key, value in reference['pool'].items():
        torch.testing.assert_close(actual['pool'][key], value, rtol=0, atol=0)
    assert 'content_delta' not in reference['pool'] and 'selected_evidence' not in reference['pool']
    assert actual['pool']['selected_evidence'].shape == (2, 300, 4, 3, 8)
    assert not actual['pool']['selected_evidence'].requires_grad
    assert not actual['pool']['content_delta'].count_nonzero()
    assert actual['content'].requires_grad and not actual['boxes_unact'].requires_grad


def test_nonzero_content_preserves_sorting_boxes_and_runtime_disable_restores_c():
    original, content, run, _ = frontend_case()
    with torch.no_grad():
        content.content_head[-1].weight.normal_(std=.1)
        content.content_head[-1].bias.fill_(.2)
    reference, actual = run(original), run(content)
    for key in ('boxes_unact', 'enc_logits', 'enc_boxes'):
        torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
    for key in ('ids', 'selected_local', 'selection_scores', 'boundary_delta'):
        torch.testing.assert_close(actual['pool'][key], reference['pool'][key], rtol=0, atol=0)
    delta = content.content_head(actual['pool']['selected_evidence'].flatten(2))
    torch.testing.assert_close(actual['content'], reference['content'] + delta, rtol=0, atol=0)
    assert delta.count_nonzero()
    state = copy.deepcopy(content.state_dict())
    content.content_enabled = False
    disabled = run(content)
    torch.testing.assert_close(disabled['content'], reference['content'], rtol=0, atol=0)
    assert not disabled['content'].requires_grad
    for key, value in state.items():
        torch.testing.assert_close(content.state_dict()[key], value, rtol=0, atol=0)


def test_content_reuses_one_projection_and_grid_sample_and_selected_structured_evidence():
    original, content, run, inputs = frontend_case()
    captured = []
    handle = content.projection.register_forward_hook(lambda *_: captured.append(True))
    try:
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            output = run(content)
    finally:
        handle.remove()
    assert len(captured) == 1 and sample.call_count == 1
    # Independently reconstruct the structured source before its C encoder.
    original.projection.load_state_dict(content.projection.state_dict())
    evidence = []
    handle = original.boundary_encoder.register_forward_pre_hook(lambda _m, args: evidence.append(args[0]))
    try:
        run(original)
    finally:
        handle.remove()
    expected = gather(evidence[0], output['pool']['selected_local']).reshape(2, 300, 4, 3, 8)
    torch.testing.assert_close(output['pool']['selected_evidence'], expected, rtol=0, atol=0)


def test_content_gradient_is_detached_from_c_and_zero_last_layer_opens_next_step():
    _, content, run, inputs = frontend_case()
    optimizer = torch.optim.SGD(content.content_head.parameters(), lr=.1)
    for step in range(2):
        content.zero_grad(set_to_none=True)
        output = run(content)
        output['content'].square().mean().backward()
        assert content.content_head[-1].weight.grad.abs().sum() > 0
        for layer in (content.content_head[0], content.content_head[1]):
            for parameter in layer.parameters():
                assert parameter.grad is not None
                assert (parameter.grad.abs().sum() > 0) if step else (parameter.grad.count_nonzero() == 0)
        for name, parameter in content.named_parameters():
            if not name.startswith('content_head.'):
                assert parameter.grad is None
        for value in inputs[:4]:
            assert value.grad is None
        for module in inputs[4:]:
            assert all(parameter.grad is None for parameter in module.parameters())
        optimizer.step()


def test_full_pool_losses_do_not_train_content_head():
    _, content, run, _ = frontend_case()
    output = run(content)
    (output['enc_logits'].square().mean() + output['enc_boxes'].square().mean()).backward()
    assert all(parameter.grad is None for parameter in content.content_head.parameters())
    assert content.projection.weight.grad.abs().sum() > 0


def check_real_decoder(loss_kind):
    torch.manual_seed(27)
    model = DFINEBoundaryScore(nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
                               query_pool_size=360, query_evidence_dim=8,
                               checkpoint_strips=False, use_query_content=True).train()
    with torch.no_grad():
        model.frontend.delta_projection.weight.normal_(std=.2)
        # A trained C has nonzero localization output projections.
        model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
        for head in model.decoder.dec_bbox_head:
            head.layers[-1].weight.normal_(std=.03)
    feature = torch.randn(1, 16, 20, 20)
    targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
    model.frontend.content_enabled = False
    rng = torch.get_rng_state()
    with torch.no_grad():
        baseline = model(feature, targets)
    model.frontend.content_enabled = True
    torch.set_rng_state(rng)
    output = model(feature, targets)
    for actual, reference in [(output, baseline), (output['dn_pre_outputs'], baseline['dn_pre_outputs'])]:
        for key in ('pred_logits', 'pred_boxes'):
            torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
    assert output['pred_boxes'].shape == (1, 300, 4)
    assert len(output['aux_outputs']) == 5 and len(output['dn_outputs']) == 6
    assert output['dn_meta']['dn_num_split'][1] == 300
    assert output['enc_aux_outputs'][0]['pred_logits'].shape == (1, 360, 4)
    if loss_kind == 'classification':
        loss = output['pred_logits'].square().mean()
    elif loss_kind == 'localization':
        loss = output['pred_boxes'].square().mean()
    else:
        loss = sum(item['pred_logits'].square().mean() for item in output['dn_outputs'])
    loss.backward()
    assert model.frontend.content_head[-1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for name, parameter in model.frontend.named_parameters()
               if not name.startswith('content_head.'))
    if loss_kind == 'denoising':
        assert model.decoder.denoising_class_embed.weight.grad.abs().sum() > 0


def test_real_decoder_classification_gradient():
    check_real_decoder('classification')


def test_real_decoder_localization_gradient():
    check_real_decoder('localization')


def test_real_decoder_denoising_gradient():
    check_real_decoder('denoising')


def load_tests(_loader, _tests, _pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(value)
                              for name, value in globals().items() if name.startswith('test_'))
