"""Reuse native final matching while retaining the original union normalizer."""
import math

import torch

from tools.train_boundary_query import require_finite


class FinalMatchingCapture:
    """Observe a complete native criterion call without changing its returned losses."""
    def __init__(self, criterion):
        self.criterion = criterion
        self.original_boxes = criterion.loss_boxes
        self.closed = False
        self.active = False
        self.final_indices = self.union_indices = self.union_normalizer = None
        self.final_boxes = None
        self.matcher_handle = criterion.matcher.register_forward_hook(self._capture_match)
        criterion.loss_boxes = self._capture_boxes

    def begin(self):
        if self.closed:
            raise RuntimeError('Cannot restart a closed final-matching capture')
        self.final_indices = self.union_indices = self.union_normalizer = None
        self.final_boxes = None
        self.active = True

    @staticmethod
    def _copy_indices(indices):
        return [(source.detach().clone(), target.detach().clone()) for source, target in indices]

    def _capture_match(self, module, inputs, result):
        if self.active and self.final_indices is None:
            boxes = inputs[0]['pred_boxes']
            if boxes.ndim != 3 or boxes.shape[1:] != (300, 4):
                raise RuntimeError('First matcher call must contain ordinary final300 boxes')
            self.final_indices = self._copy_indices(result['indices'])
            self.final_boxes = boxes.detach()

    def _same_final_boxes(self, outputs):
        boxes = outputs['pred_boxes']
        return (self.final_boxes is not None and boxes.shape == self.final_boxes.shape
                and torch.equal(boxes.detach(), self.final_boxes))

    def _capture_boxes(self, outputs, targets, indices, num_boxes, **kwargs):
        if self.active and self.union_indices is None:
            if self.final_indices is None or not self._same_final_boxes(outputs):
                raise RuntimeError('First boxes loss does not belong to the captured final output')
            normalizer = float(num_boxes)
            if not math.isfinite(normalizer) or normalizer < 1:
                raise RuntimeError('Expected the original clamped cross-rank union normalizer')
            self.union_indices = self._copy_indices(indices)
            self.union_normalizer = normalizer
        return self.original_boxes(outputs, targets, indices, num_boxes, **kwargs)

    def _require_ready(self):
        if not self.active or self.final_indices is None or self.union_indices is None:
            raise RuntimeError('A complete native criterion call is required after begin()')

    def weighted_losses(self, outputs, targets):
        self._require_ready()
        if outputs['pred_boxes'].dtype != torch.float32 or not self._same_final_boxes(outputs):
            raise RuntimeError('Expected the same FP32 final outputs used by the native criterion')
        meta = self.criterion.get_loss_meta_info('boxes', outputs, targets, self.final_indices)
        raw = self.original_boxes(outputs, targets, self.final_indices, self.union_normalizer, **meta)
        require_finite(raw, 'final_matched_raw_loss')
        weighted = {key+'_final_match': raw[key]*self.criterion.weight_dict[key]
                    for key in ('loss_bbox', 'loss_giou')}
        require_finite(weighted, 'final_matched_weighted_loss')
        return weighted

    def assignment_stats(self, targets):
        """Counts describe supervision sets, not box coverage or detection recall."""
        self._require_ready()
        if len(targets) != len(self.final_indices) or len(targets) != len(self.union_indices):
            raise RuntimeError('Target and captured matching batch sizes differ')
        totals = dict(images=0, target_gt_count=0, final_pairs=0, union_pairs=0,
            shared_queries=0, shared_query_gt_conflicts=0, union_extra_queries=0,
            final_queries_absent_from_union=0, final_unique_gt=0, union_unique_gt=0,
            shared_unique_gt=0, final_gt_absent_from_union=0, union_gt_absent_from_final=0,
            images_gt_over_query_capacity=0)
        capacity = self.final_boxes.shape[1]
        for target, final, union in zip(targets, self.final_indices, self.union_indices):
            final_source, final_target = (part.tolist() for part in final)
            union_source, union_target = (part.tolist() for part in union)
            f, u = dict(zip(final_source, final_target)), dict(zip(union_source, union_target))
            if (len(f) != len(final_source) or len(u) != len(union_source)
                    or len(set(final_target)) != len(final_target)):
                raise RuntimeError('Expected one-to-one final matches and unique union query slots')
            if not set(f).issubset(u):
                raise RuntimeError('Native union unexpectedly dropped a final query')
            gt_count = len(target['labels'])
            if (any(q < 0 or q >= capacity for q in set(f) | set(u))
                    or any(g < 0 or g >= gt_count for g in set(f.values()) | set(u.values()))):
                raise RuntimeError('Captured matching indexes outside query/GT bounds')
            fq, uq, fg, ug = set(f), set(u), set(f.values()), set(u.values())
            values = dict(images=1, target_gt_count=gt_count, final_pairs=len(f), union_pairs=len(u),
                shared_queries=len(fq & uq), shared_query_gt_conflicts=sum(f[q] != u[q] for q in fq & uq),
                union_extra_queries=len(uq-fq), final_queries_absent_from_union=len(fq-uq),
                final_unique_gt=len(fg), union_unique_gt=len(ug), shared_unique_gt=len(fg & ug),
                final_gt_absent_from_union=len(fg-ug), union_gt_absent_from_final=len(ug-fg),
                images_gt_over_query_capacity=int(gt_count > capacity))
            for key, value in values.items():
                totals[key] += value
        return totals

    def close(self):
        if not self.closed:
            self.matcher_handle.remove()
            self.criterion.loss_boxes = self.original_boxes
            self.active = False
            self.closed = True
            self.final_boxes = None
