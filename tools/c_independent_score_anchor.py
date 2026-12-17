"""C base-score anchoring with its own pool Hungarian targets."""
from tools.c_native_score_anchor import CNativeScoreAnchor


class CIndependentScoreAnchor(CNativeScoreAnchor):
    """Change only the base VFL targets; retain C matching and all other losses."""

    def _loss(self, outputs, targets, indices, num_boxes, values=None):
        corrected = self._original_loss(outputs, targets, indices, num_boxes, values=values)
        if outputs['pred_logits'] is not self._encoder_logits:
            return corrected
        self._calls += 1
        if self._calls != 1:
            raise RuntimeError('Encoder candidate-pool VFL must be evaluated exactly once')
        base_outputs = dict(outputs, pred_logits=self._base_logits.float())
        # The original matcher is no-grad. Its extra result remains local and
        # never changes cached encoder matches or the decoder localization union.
        own_indices = self.criterion.matcher(base_outputs, targets)['indices']
        # Recompute GT classes and IoU targets for the new pairs. C's optional
        # soft values belong to its original pairs and cannot be reused here.
        base = self._original_loss(base_outputs, targets, own_indices, num_boxes, values=None)
        mixed = (corrected['loss_vfl'] if self.weight == 0 else
                 (1-self.weight) * corrected['loss_vfl'] + self.weight * base['loss_vfl'])
        matched, common, same = 0, 0, 0
        for (own_source, own_target), (source, target) in zip(own_indices, indices):
            own = dict(zip(own_target.tolist(), own_source.tolist()))
            original = dict(zip(target.tolist(), source.tolist()))
            shared_targets = own.keys() & original.keys()
            matched += len(own)
            common += len(shared_targets)
            same += sum(own[index] == original[index] for index in shared_targets)
        self.last_stats = dict(weight=self.weight, encoder_calls=self._calls,
            matching='independent_pool_hungarian', matched_gt=matched,
            common_matched_gt=common, same_gt_candidate=same,
            base_vfl=float(base['loss_vfl'].detach()), corrected_vfl=float(corrected['loss_vfl'].detach()),
            mixed_vfl=float(mixed.detach()))
        return corrected if self.weight == 0 else dict(corrected, loss_vfl=mixed)
