import unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
import io

import torch


class UltimateEntryTests(unittest.TestCase):
    def test_all_variant_configs_keep_one_training_protocol(self):
        from tools.run_ultimate_ablation import read_config, validate_config
        from tools.ultimate_ablation_model import VARIANTS
        root = Path(__file__).resolve().parents[1]
        for variant in VARIANTS:
            cfg = read_config(root / 'configs/ultimate' / f'{variant}.yml')
            self.assertEqual(validate_config(cfg), variant)
            self.assertEqual(cfg.epochs, 120)
            self.assertEqual(cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'], 0)
            self.assertEqual(cfg.yaml_cfg['DFINETransformer']['num_queries'], 300)
        # Sequential config loading must not retain another variant.
        self.assertEqual(validate_config(read_config(root / 'configs/ultimate/baseline.yml')), 'baseline')

    def test_checkpoint_component_is_explicit_and_never_falls_back(self):
        from tools.run_ultimate_ablation import checkpoint_state
        raw = {'value': torch.tensor(1.)}
        ema = {'value': torch.tensor(2.)}
        checkpoint = {'model': raw, 'ema': {'module': ema}}
        self.assertIs(checkpoint_state(checkpoint, 'model'), raw)
        self.assertIs(checkpoint_state(checkpoint, 'ema'), ema)
        for component in (None, 'raw', 'auto'):
            with self.assertRaises(ValueError):
                checkpoint_state(checkpoint, component)
        with self.assertRaises(ValueError):
            checkpoint_state({'model': raw}, 'ema')

    def test_fresh_training_rejects_trained_checkpoint_as_initialization(self):
        from tools.run_ultimate_ablation import validate_initialization
        with self.assertRaises(ValueError):
            validate_initialization({'model': {}, 'epoch': 87, 'optimizer': {}})
        with self.assertRaises(ValueError):
            validate_initialization({'checkpoint_role': 'backbone_only_random_detector_initialization',
                                     'optimization_steps': 1, 'seed': 0, 'variant': 'sampling', 'model': {}})

    def test_preflight_observes_gradients_before_native_loop_clears_them(self):
        from tools.run_ultimate_ablation import UltimateSolver
        solver = object.__new__(UltimateSolver)
        solver.model = torch.nn.ModuleDict({name: torch.nn.Linear(2, 2)
                                           for name in ('backbone', 'encoder', 'decoder')})
        solver.flags = dict(g5=False, c=False, q=False)
        solver.successful_updates = 0
        solver.preflight_gradient_probe = True
        optimizer = torch.optim.SGD(solver.model.parameters(), lr=.01)
        optimizer.register_step_post_hook(solver.record_step)
        sum(p.square().sum() for p in solver.model.parameters()).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.assertTrue(all(p.grad is None for p in solver.model.parameters()))
        self.assertTrue(all(value > 0 for value in solver.preflight_gradient_norms.values()))

    def test_original_training_loop_routes_all_eight_variants(self):
        from test_ultimate_ablation_model import source_model
        from src.optim.ema import ModelEMA
        from src.zoo.dfine.dfine_criterion import DFINECriterion
        from src.zoo.dfine.matcher import HungarianMatcher
        from tools.run_ultimate_ablation import UltimateSolver, native, wide, FinalOnlySamplingGradient
        from tools.ultimate_ablation_model import VARIANTS, component_flags, configure_ablation
        torch.set_num_threads(1)
        for variant in VARIANTS:
            with self.subTest(variant=variant), redirect_stdout(io.StringIO()):
                torch.manual_seed(7)
                solver = object.__new__(UltimateSolver)
                solver.variant, solver.flags = variant, component_flags(variant)
                solver.model = configure_ablation(source_model(), variant)
                if solver.flags['g5']:
                    wide.freeze_unused_encoders(solver.model)
                solver.criterion = DFINECriterion(HungarianMatcher(
                    dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True),
                    dict(loss_vfl=1, loss_bbox=5, loss_giou=2, loss_fgl=.15, loss_ddf=0),
                    ['vfl', 'boxes', 'local'], num_classes=3)
                solver.criterion.register_forward_pre_hook(native.criterion_fp32_inputs, with_kwargs=True)
                solver.cfg = SimpleNamespace(epochs=120, clip_max_norm=.1, print_freq=1000)
                solver.device = torch.device('cpu')
                solver.writer = solver.output_dir = solver.lr_warmup_scheduler = None
                solver.scaler = torch.cuda.amp.GradScaler(enabled=False)
                solver.ema = ModelEMA(solver.model)
                solver.optimizer = torch.optim.AdamW(
                    [p for p in solver.model.parameters() if p.requires_grad], lr=1e-5)
                solver.optimizer.register_step_post_hook(solver.record_step)
                solver.successful_updates = 0
                solver.sampling_route = solver.route_hook = None
                if solver.flags['q']:
                    solver.sampling_route = FinalOnlySamplingGradient(
                        solver.model.first_sampling_head.projection.weight)
                    solver.sampling_route.__enter__()
                    solver.route_hook = solver.criterion.register_forward_hook(solver.prepare_sampling_gradient)
                images = torch.rand(1, 1, 128, 128)
                targets = [dict(labels=torch.tensor([1]), boxes=torch.tensor([[.5, .5, .2, .2]]))]
                try:
                    stats, counts = solver.train_batches([(images, targets)] * 2, 0)
                    self.assertEqual(stats['optimizer_updates'], 2)
                    self.assertEqual(stats['optimizer_skipped_steps'], 0)
                    self.assertEqual(solver.ema.updates, 2)
                    self.assertEqual(solver.successful_updates, 2)
                    self.assertEqual(counts is not None, solver.flags['g5'])
                    if solver.flags['q']:
                        self.assertEqual(solver.sampling_route.replacements, 2)
                finally:
                    solver.close_routes()


if __name__ == '__main__':
    unittest.main()
