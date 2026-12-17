"""Query ablations on the native six-layer decoder, initialized from the shared detector."""
import torch

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, _gather
from src.zoo.dfine.dfine import DFINE
from tools.query_boundary_content_live import install_boundary_content


class NativeQueryFrontEnd(BoundaryScoreFrontEnd):
    """Gather native encoder queries and extract boundary evidence only for those boxes."""

    def __init__(self, original):
        super().__init__(hidden_dim=original.hidden_dim, num_classes=original.num_classes,
                         pool_size=original.num_queries, evidence_dim=original.evidence_dim,
                         along=original.along, normal=original.normal, use_boundary_score=False)
        self.projection = original.projection
        self.tangent_positions = original.tangent_positions
        self.normal_offsets = original.normal_offsets

    def forward(self, memory, logits, anchors_unact, feature, bbox_head, score_head, spatial_shapes):
        ids = torch.topk(logits.max(-1).values, self.num_queries, dim=-1).indices
        content = _gather(memory, ids)
        anchors = _gather(anchors_unact.expand(memory.shape[0], -1, -1), ids)
        coarse_unact = bbox_head(content) + anchors
        boxes = coarse_unact.sigmoid()
        height, width = spatial_shapes[0]
        evidence = self._structured_boundary_evidence(
            feature, boxes.detach(), (height * self.feature_stride, width * self.feature_stride))
        return dict(content=content.detach(), boxes_unact=coarse_unact.detach(),
                    enc_logits=_gather(logits, ids), enc_boxes=boxes,
                    pool=dict(ids=ids, selected_boundary_evidence=evidence))


class QueryAblationDetector(DFINE):
    def __init__(self, model, variant):
        super().__init__(model.backbone, model.encoder, model.decoder)
        self.frontend = model.frontend if variant == 'cq' else NativeQueryFrontEnd(model.frontend)
        self.first_sampling_head = model.first_sampling_head
        self.first_sampling_enabled = True
        self.first_sampling_observer = None
        self.second_sampling_head = self.g5_query_feedback_head = None

    def forward(self, images, targets=None):
        features = self.encoder(self.backbone(images))
        offsets = selected = None

        def initialize(memory, logits, anchors, bbox_head, spatial_shapes):
            nonlocal offsets, selected
            inputs = self.frontend(memory, logits, anchors, features[0], bbox_head,
                                   self.decoder.enc_score_head, spatial_shapes)
            pool = inputs['pool']
            selected = pool.get('selected_local')
            evidence = pool['selected_boundary_evidence']
            delta = (self.first_sampling_head(evidence) if self.first_sampling_enabled
                     else evidence.new_zeros((*evidence.shape[:2], 8, 3, 2)))
            offsets = delta.float() / delta.new_tensor(
                [images.shape[-1], images.shape[-2]], dtype=torch.float32)
            if self.first_sampling_observer is not None:
                self.first_sampling_observer('sampling_input', dict(
                    evidence=evidence, delta_pixels=delta, content=inputs['content'],
                    boxes_unact=inputs['boxes_unact'], selected_indices=selected,
                    input_size=images.shape[-2:]))
            return inputs

        output = self.decoder(features, targets, query_initializer=initialize,
                              first_sampling_provider=lambda: offsets,
                              first_sampling_observer=self.first_sampling_observer)
        # A larger C pool needs the criterion's query-to-pool correspondence.
        # Native Q has the original one-to-one encoder/decoder order and loss routing.
        if self.training and selected is not None:
            output.setdefault('enc_meta', {})['selected_indices'] = selected
        return output


def configure_query_ablation(model, variant):
    """Reuse initialized common modules and install the seed-0 content bridge."""
    if variant not in ('cq', 'q'):
        raise ValueError('Expected cq or q')
    if hasattr(model, 'boundary_content') or not model.first_sampling_enabled:
        raise ValueError('Expected an initialized first-sampling detector without a content bridge')
    detector = QueryAblationDetector(model, variant)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        install_boundary_content(detector)
    return detector.train(model.training)
