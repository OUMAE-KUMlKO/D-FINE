import importlib
import importlib.util
import unittest

import torch
from torch import nn


class OldHead(nn.Module):
    def forward(self, q, content, evidence):
        self.seen_evidence = evidence
        return q+evidence


class NewHead(nn.Module):
    def forward(self, q, points, attention, evidence):
        self.seen_evidence = evidence
        return evidence*2


class NewEvidenceIsolationTests(unittest.TestCase):
    def test_only_new_head_argument_changes_while_old_head_and_shared_storage_stay_exact(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.diagnose_new_content_evidence'),
                             'new-head-only evidence diagnosis is missing')
        module = importlib.import_module('tools.diagnose_new_content_evidence')
        model = nn.Module()
        model.frontend = nn.Identity()
        model.boundary_content = nn.Module()
        model.boundary_content.head = OldHead()
        model.boundary_content.point_head = NewHead()
        bridge = model.boundary_content
        def capture(_module, _inputs, output):
            bridge._evidence = output['pool']['selected_boundary_evidence'].flatten(2)
        model.frontend.register_forward_hook(capture)
        original = torch.arange(8.).reshape(1, 4, 1, 1, 2)
        source = dict(pool=dict(selected_boundary_evidence=original,
                               selected_local=torch.arange(4)[None]),
            boxes_unact=torch.logit(torch.tensor([[[.5, .5, .04, .04]]*4])),
            enc_logits=torch.tensor([[[2., 0.]]*4]))
        before = original.clone()
        q, content = torch.ones(1, 4, 2), torch.ones(1, 4, 3, 2)
        points, attention = torch.ones(1, 4, 8, 12, 2), torch.ones(1, 4, 8, 12)/12
        probe = module.NewContentEvidenceProbe(model)
        outputs = {}
        try:
            for arm, seed in (('correct', None), ('perm0', 0)):
                probe.begin_arm(arm, seed)
                probe.start_batch([dict(image_id=torch.tensor([17]))], (640, 640), 0)
                model.frontend(source)
                self.assertEqual(bridge._evidence.data_ptr(), original.data_ptr())
                self.assertTrue(torch.equal(original, before))
                old = bridge.head(q, content, bridge._evidence)
                new = bridge.point_head(q, points, attention, bridge._evidence)
                outputs[arm] = (old, new)
                self.assertTrue(torch.equal(bridge.head.seen_evidence, before.flatten(2)))
                self.assertEqual(bridge._evidence.data_ptr(), original.data_ptr())
            self.assertTrue(torch.equal(outputs['correct'][0], outputs['perm0'][0]))
            self.assertFalse(torch.equal(outputs['correct'][1], outputs['perm0'][1]))
            self.assertNotEqual(bridge.point_head.seen_evidence.data_ptr(), original.data_ptr())
            self.assertTrue(torch.equal(original, before))
        finally:
            probe.close()


if __name__ == '__main__':
    unittest.main()
