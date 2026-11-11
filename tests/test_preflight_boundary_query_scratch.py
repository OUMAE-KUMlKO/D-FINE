import copy
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import preflight_boundary_query_scratch as scratch
from preflight_boundary_query_scratch import (
    build_seeded_model, check_backbone_pretraining, compare_config_pair, compare_initial_states,
    check_selection_only_output, frontend_heads,
)
from src.zoo.dfine.boundary_query_frontend import BoundaryQueryFrontEnd


class ToyConfig:
    def __init__(self, frontend=False):
        self.frontend = frontend

    @property
    def model(self):
        model = nn.Module()
        model.backbone = nn.Linear(3, 2)
        if self.frontend:
            model.frontend = nn.Linear(2, 1)
        return model


class ScratchPreflightTest(unittest.TestCase):
    @staticmethod
    def selection_frontend():
        frontend = nn.Module()
        frontend.selection_only = True
        frontend.delta_content_head = None
        frontend.delta_box_head = None
        return frontend

    def test_full_mode_default_and_required_selection_mode(self):
        frontend = nn.Module()
        selection_only, heads = frontend_heads(frontend)
        self.assertFalse(selection_only)
        self.assertIn('delta_content_head', heads)
        self.assertIn('delta_box_head', heads)
        with self.assertRaisesRegex(AssertionError, 'selection-only'):
            frontend_heads(frontend, require_selection_only=True)
        selection_only, heads = frontend_heads(self.selection_frontend(), require_selection_only=True)
        self.assertTrue(selection_only)
        self.assertEqual(heads, ('exists_head', 'representative_head', 'relation_head'))

    def test_selection_mode_rejects_construction_parameters(self):
        frontend = self.selection_frontend()
        frontend.delta_content_head = nn.Linear(4, 4)
        with self.assertRaisesRegex(AssertionError, 'delta_content_head'):
            frontend_heads(frontend)

    def test_original_selection_mode_rejects_missing_or_incompatible_config(self):
        check = getattr(scratch, 'check_original_selection_mode', None)
        self.assertIsNotNone(check, 'Original-selection mode validation is required')
        self.assertFalse(check({}))
        with self.assertRaisesRegex(AssertionError, 'original-selection config'):
            check({'query_selection_only': True}, required=True)
        with self.assertRaisesRegex(AssertionError, 'selection-only config'):
            check({'query_force_original_selection': True}, required=True)

    def test_original_selection_mode_checks_actual_flag_and_construction_heads(self):
        check = getattr(scratch, 'check_original_selection_mode', None)
        self.assertIsNotNone(check, 'Original-selection mode validation is required')
        config = {'query_selection_only': True, 'query_force_original_selection': True}
        model = nn.Module()
        model.frontend = self.selection_frontend()
        model.query_force_original_selection = False
        with self.assertRaisesRegex(AssertionError, 'configured mode'):
            check(config, model, required=True)
        model.query_force_original_selection = True
        self.assertTrue(check(config, model, required=True))
        with self.assertRaisesRegex(AssertionError, 'configured mode'):
            check({'query_selection_only': True}, model)
        model.frontend.delta_box_head = nn.Linear(4, 4)
        with self.assertRaisesRegex(AssertionError, 'delta_box_head'):
            check(config, model, required=True)

    def test_selected_values_are_unchanged_and_detached_after_reranking(self):
        frontend = self.selection_frontend()
        memory = torch.randn(2, 5, 4, requires_grad=True)
        coarse = torch.randn(2, 5, 4, requires_grad=True)
        selected = torch.tensor([[4, 1, 3], [2, 4, 0]])
        gather = selected[..., None].expand(-1, -1, 4)
        expected_content = memory.gather(1, gather)
        expected_reference = coarse.gather(1, gather)
        output = {'content': expected_content.detach(), 'boxes_unact': expected_reference.detach(),
                  'pool': {'memory': memory, 'coarse_unact': coarse, 'selected_local': selected,
                           'delta_content': torch.zeros_like(expected_content),
                           'delta_box': torch.zeros_like(expected_reference)}}
        checked = check_selection_only_output(frontend, output)
        self.assertTrue(checked['content_detached'])
        self.assertTrue(checked['references_exact'])
        output['content'] = expected_content
        with self.assertRaisesRegex(AssertionError, 'detached'):
            check_selection_only_output(frontend, output)
        output['content'] = expected_content.detach() + 0.01
        with self.assertRaisesRegex(AssertionError, 'content'):
            check_selection_only_output(frontend, output)
        output['content'] = expected_content.detach()
        output['pool']['delta_box'][0, 0, 0] = 0.01
        with self.assertRaisesRegex(AssertionError, 'delta_box'):
            check_selection_only_output(frontend, output)

    def test_seeded_construction_preserves_rng_and_common_weights(self):
        torch.manual_seed(129)
        before = torch.get_rng_state().clone()
        experimental, experimental_rng = build_seeded_model(ToyConfig(True))
        control, control_rng = build_seeded_model(ToyConfig())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(experimental_rng['cpu_rng_unchanged'])
        self.assertTrue(control_rng['cpu_rng_unchanged'])
        result = compare_initial_states(experimental, control, expected_shared=2)
        self.assertEqual(result['shared_tensors'], 2)
        self.assertEqual(result['frontend_tensors'], 2)

    def test_changed_shared_tensor_is_rejected(self):
        experimental, _ = build_seeded_model(ToyConfig(True))
        control, _ = build_seeded_model(ToyConfig())
        with torch.no_grad():
            control.backbone.weight[0, 0] += 1
        with self.assertRaisesRegex(AssertionError, 'backbone.weight'):
            compare_initial_states(experimental, control, expected_shared=2)

    def test_config_pair_rejects_nonfrontend_architecture_change(self):
        control = {'model': 'DFINEAllLayerStrip', 'criterion': 'DFINECriterion',
                   'DFINEAllLayerStrip': {'offset_pixels': 8.0}, 'epochs': 80}
        experimental = copy.deepcopy(control)
        experimental.update(model='DFINEBoundaryQuery', criterion='BoundaryQueryCriterion',
                            DFINEBoundaryQuery={'offset_pixels': 8.0, 'query_pool_size': 1200},
                            BoundaryQueryCriterion={'base_criterion': 'DFINECriterion'})
        compare_config_pair(experimental, control)
        experimental['DFINEBoundaryQuery']['offset_pixels'] = 4.0
        with self.assertRaisesRegex(AssertionError, 'offset_pixels'):
            compare_config_pair(experimental, control)

    def test_pretrained_check_uses_actual_backbone_keys_and_values(self):
        model, _ = build_seeded_model(ToyConfig(True))
        checkpoint = copy.deepcopy(model.backbone.state_dict())
        checkpoint['norm.num_batches_tracked'] = torch.tensor(0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'backbone.pth'
            torch.save(checkpoint, path)
            report = check_backbone_pretraining(model, path)
            self.assertEqual(report['checkpoint_only_tensors'], 1)
            with torch.no_grad():
                model.backbone.weight[0, 0] += 1
            with self.assertRaisesRegex(AssertionError, 'backbone tensor differs: weight'):
                check_backbone_pretraining(model, path)


class OriginalSelectionPreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.check = getattr(scratch, 'check_original_selection_output', None)
        self.assertIsNotNone(self.check, 'Original-selection output validation is required')
        torch.manual_seed(42)
        self.frontend = BoundaryQueryFrontEnd(hidden_dim=16, num_classes=4, pool_size=360,
                                              evidence_dim=8, selection_only=True)
        with torch.no_grad():
            self.frontend.representative_head[-1].weight.normal_(std=100)
        self.inputs = (torch.randn(1, 400, 16, requires_grad=True),
                       torch.randn(1, 400, 4, requires_grad=True),
                       torch.randn(1, 400, 4), torch.randn(1, 16, 20, 20),
                       nn.Linear(16, 4), [[20, 20]])
        self.output = self.frontend(*self.inputs, force_original_selection=True)

    def test_nonzero_scores_preserve_original_selection(self):
        self.assertGreater(torch.count_nonzero(self.output['pool']['representative_logits']), 0)
        checked = self.check(self.frontend, self.inputs, self.output)
        self.assertTrue(checked['passed'])
        self.assertTrue(checked['original_top300_exact'])
        self.assertTrue(checked['selected_local_first300'])
        self.assertTrue(checked['encoder_logits_exact'])
        self.assertTrue(checked['encoder_boxes_exact'])

    def test_reranked_candidates_are_rejected(self):
        reranked = self.frontend(*self.inputs)
        self.assertTrue(bool((reranked['pool']['selected_local'] >= 300).any()))
        with self.assertRaisesRegex(AssertionError, 'selected_local'):
            self.check(self.frontend, self.inputs, reranked)

    def test_wrong_global_candidate_ids_are_rejected(self):
        ids = self.output['pool']['ids'].clone()
        self.output['pool']['ids'][:, :2] = ids[:, :2].flip(1)
        with self.assertRaisesRegex(AssertionError, 'original Top300'):
            self.check(self.frontend, self.inputs, self.output)

    def test_modified_encoder_supervision_is_rejected(self):
        for key in ('enc_logits', 'enc_boxes'):
            with self.subTest(key=key):
                changed = dict(self.output)
                changed[key] = self.output[key] + 0.01
                with self.assertRaisesRegex(AssertionError, key):
                    self.check(self.frontend, self.inputs, changed)


if __name__ == '__main__':
    unittest.main()
