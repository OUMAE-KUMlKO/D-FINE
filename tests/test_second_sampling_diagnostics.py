"""Second-layer diagnostics preserve early stages and use their own gradients."""
from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from tests.test_evaluate_boundary_first_sampling import snapshot


class SecondSamplingDiagnosticsTests(unittest.TestCase):
    def evaluator(self):
        return importlib.import_module('tools.evaluate_second_sampling')

    def probe(self):
        return importlib.import_module('tools.probe_second_sampling')

    def test_second_sampling_comparison_protects_pre_and_first_layer_boxes(self):
        off, on = snapshot(), snapshot()
        for item in (off,on):
            item.update(pre_boxes=torch.ones(1,2,4), first_g5=torch.ones(1,2,4))
        on['delta_pixels'][...,0] = 1.
        on['locations'][...,:3,0] += 1/640
        checks,_ = self.evaluator().compare_second_sampling(on,off,(640,640))
        self.assertTrue(all(checks.values()),checks)
        on['first_g5'][0,0,0] += .01
        checks,_ = self.evaluator().compare_second_sampling(on,off,(640,640))
        self.assertFalse(checks['first_g5_equal'])

    def test_four_stage_geometry_reuses_one_explicit_assignment(self):
        ev = self.evaluator()
        target=dict(image_id=torch.tensor([7]),boxes=torch.tensor([[40.,40.,60.,60.]]),
                    labels=torch.tensor([0]),area=torch.tensor([400.]),orig_size=torch.tensor([100,100]))
        coarse=torch.tensor([[[.5,.5,.2,.2],[.7,.5,.2,.2]]])
        off={k:coarse.clone() for k in ev.STAGES};on=deepcopy(off)
        on['second_g5'][0,1,0]=.6;on['final'][0,1,0]=.5
        rec=ev.stage_geometry_records([target],(100,100),coarse,off,on,
                                     [(torch.tensor([1]),torch.tensor([0]))])[0]
        self.assertEqual(set(rec['stages']),set(ev.STAGES))
        self.assertTrue(all(x['query_indices']==[1] for x in rec['stages'].values()))
        self.assertEqual(rec['stages']['pre_boxes']['on_iou'],rec['stages']['pre_boxes']['off_iou'])
        self.assertGreater(rec['stages']['final']['on_iou'][0],rec['stages']['second_g5']['on_iou'][0])

    def test_raw_metrics_are_not_confused_with_ema_and_loading_is_strict(self):
        ev=self.evaluator();model=nn.Linear(1,1,bias=False)
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'last.pth'
            torch.save(dict(model={'weight':torch.ones(1,1)},ema={'module':{'weight':torch.zeros(1,1)}},
                metrics={'coco_eval_bbox':[.3]*12},raw_metrics={'coco_eval_bbox':[.2]*12},epoch=3),p)
            raw=ev.load_component(model,p,'model')
            self.assertEqual(raw['expected_metrics']['coco_eval_bbox'],[.2]*12)
            self.assertEqual(model.weight.item(),1.)
            ema=ev.load_component(model,p,'ema')
            self.assertEqual(ema['expected_metrics']['coco_eval_bbox'],[.3]*12)
            self.assertEqual(model.weight.item(),0.)
            torch.save({'model':{},'raw_metrics':{'coco_eval_bbox':[.2]*12}},p)
            with self.assertRaises(RuntimeError):ev.load_component(model,p,'model')

    def test_gradient_groups_are_zero_before_second_layer_and_nonzero_after(self):
        probe=self.probe();weight=torch.ones(2,requires_grad=True)
        losses={k:torch.tensor(1.) for k in ('loss_bbox_pre','loss_giou_pre','loss_bbox_aux_0','loss_giou_aux_0')}
        for k in ('loss_bbox_aux_1','loss_giou_aux_1','loss_bbox','loss_giou'):
            losses[k]=weight.square().sum()
        class Scaler:
            def scale(self,x):return x*128
            def get_scale(self):return 128
        report=probe.localization_gradient_report(losses,weight,Scaler())
        self.assertEqual(report['pre_boxes']['norm'],0.)
        self.assertEqual(report['first_g5']['norm'],0.)
        self.assertGreater(report['second_g5']['norm'],0.)
        self.assertGreater(report['final']['norm'],0.)
        losses['loss_bbox']=weight.sum()*0;losses['loss_giou']=weight.sum()*0
        with self.assertRaises(AssertionError):probe.localization_gradient_report(losses,weight,Scaler())

    def test_observer_captures_second_attention_and_each_layer_without_overwrite(self):
        probe=self.probe();observer=probe.SecondObserver(detached=True)
        value=torch.ones(2,requires_grad=True)
        observer('sampling_input',{'evidence':value})
        observer('second_attention',{'output':value,'num_denoising':3})
        for i in range(6):observer('layer_boxes',{'layer_index':i,'boxes':value*i})
        self.assertFalse(observer.events['sampling_input']['evidence'].requires_grad)
        self.assertEqual(set(observer.layers),set(range(6)))
        with self.assertRaises(AssertionError):observer('second_attention',{'output':value})
        observer.clear();self.assertFalse(observer.events);self.assertFalse(observer.layers)

    def test_frozen_state_audit_checks_buffers_and_parameters(self):
        probe=self.probe()
        model=nn.Module();model.old=nn.Linear(2,2);model.register_buffer('counter',torch.tensor(1))
        model.second_sampling_head=nn.Linear(2,2)
        reference=probe.frozen_snapshot(model)
        model.second_sampling_head.weight.data.add_(1)
        self.assertTrue(probe.assert_frozen_state(model,reference))
        model.counter.add_(1)
        with self.assertRaises(AssertionError):probe.assert_frozen_state(model,reference)

    def test_real_model_identity_and_four_stage_capture(self):
        from tests.test_second_boundary_sampling import SecondBoundarySamplingTest
        from src.zoo.dfine.matcher import HungarianMatcher
        ev=self.evaluator();model=SecondBoundarySamplingTest().make_model()
        images=torch.randn(1,16,160,192)
        flags=[p.requires_grad for p in model.parameters()]
        identity=self.probe().check_initial_identity(model,images)
        self.assertTrue(identity['passed'])
        self.assertEqual([p.requires_grad for p in model.parameters()],flags)
        model.eval().requires_grad_(False)
        model.second_sampling_head.projection.weight.normal_(std=.01)
        loader=SimpleNamespace(input_size_hw=(160,192),targets=[dict(image_id=torch.tensor([3]),
            boxes=torch.tensor([[50.,40.,65.,55.]]),labels=torch.tensor([1]),area=torch.tensor([225.]),
            orig_size=torch.tensor([192,160]))])
        matcher=HungarianMatcher(dict(cost_class=2,cost_bbox=5,cost_giou=2),use_focal_loss=True)
        capture=ev.SecondSamplingCapture(loader,matcher)
        handles=[model.frontend.register_forward_hook(capture.frontend),
                 model.decoder.query_pos_head.register_forward_hook(capture.qpos),
                 model.register_forward_hook(capture.finish)]
        model.second_sampling_observer=capture.observe
        try:
            with torch.no_grad(),patch.object(matcher,'forward',wraps=matcher.forward) as matching:
                model(images);capture.begin_disabled();model.second_sampling_enabled=False;model(images)
            result=capture.result()
            self.assertTrue(result['passed'],result)
            self.assertEqual(matching.call_count,1)
            self.assertEqual(set(result['records'][0]['stages']),set(ev.STAGES))
            self.assertTrue(result['input_invariants']['pre_boxes_equal'])
            self.assertTrue(result['input_invariants']['first_g5_equal'])
        finally:
            for handle in handles:handle.remove()


if __name__=='__main__':unittest.main()
