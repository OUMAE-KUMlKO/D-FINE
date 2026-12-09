import importlib
import unittest

import torch


class RunnerTests(unittest.TestCase):
    def runner(self):
        name = 'tools.train_query_instance_pair'
        self.assertIsNotNone(importlib.util.find_spec(name), 'instance runner is not implemented')
        return importlib.import_module(name)

    def test_calibration_uses_training_gradient_ratio(self):
        r = self.runner()
        self.assertAlmostEqual(r.choose_instance_weight([
            dict(detector_norm=2., instance_norm=.5),
            dict(detector_norm=4., instance_norm=1.)]), .4)
        with self.assertRaises(ValueError):
            r.choose_instance_weight([dict(detector_norm=2., instance_norm=0.)])

    def test_empty_and_nonempty_instance_normalization_preserve_gradients(self):
        r = self.runner()
        x = torch.tensor(6., requires_grad=True)
        loss, count = r.normalize_instance_sum(x, torch.tensor(3.))
        self.assertEqual(float(loss), 2.)
        loss.backward()
        self.assertAlmostEqual(float(x.grad), 1/3, places=6)
        zero, count = r.normalize_instance_sum(x*0., torch.tensor(0.))
        self.assertEqual(float(zero), 0.)
        self.assertTrue(zero.requires_grad)

    def test_signature_excludes_added_loss_but_checks_detector_gradient(self):
        r = self.runner()
        pred = dict(pred_boxes=torch.ones(1), pred_logits=torch.ones(1))
        gradients = dict(a=torch.ones(2))
        a = r.signature(pred, dict(loss_bbox=torch.ones(1), loss_instance=torch.zeros(1)), gradients)
        b = r.signature(pred, dict(loss_bbox=torch.ones(1), loss_instance=torch.ones(1)), gradients)
        self.assertEqual(r.compare_initial_signatures(a,b),
                         dict(predictions=0., losses=0., decoder_gradients=0.))


if __name__ == '__main__':
    unittest.main()
