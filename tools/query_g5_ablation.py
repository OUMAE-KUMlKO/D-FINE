"""Combine native Q initialization and content reconstruction with six G5 refiners."""
import torch

from tools.query_ablation_no_g5 import QueryAblationDetector
from tools.query_boundary_content_live import install_boundary_content


class QueryG5Detector(QueryAblationDetector):
    def __init__(self, model):
        super().__init__(model, 'q')
        self.refiner = model.refiner
        self.feature_level = model.feature_level
        self.checkpoint_strips = False

    def forward(self, images, targets=None):
        features = self.encoder(self.backbone(images))
        image_size = images.shape[-2:]
        offsets = None

        def initialize(memory, logits, anchors, bbox_head, spatial_shapes):
            nonlocal offsets
            inputs = self.frontend(memory, logits, anchors, features[0], bbox_head,
                                   self.decoder.enc_score_head, spatial_shapes)
            evidence = inputs['pool']['selected_boundary_evidence']
            delta = (self.first_sampling_head(evidence) if self.first_sampling_enabled
                     else evidence.new_zeros((*evidence.shape[:2], 8, 3, 2)))
            offsets = delta.float() / delta.new_tensor(
                [image_size[1], image_size[0]], dtype=torch.float32)
            if self.first_sampling_observer is not None:
                self.first_sampling_observer('sampling_input', dict(
                    evidence=evidence, delta_pixels=delta, content=inputs['content'],
                    boxes_unact=inputs['boxes_unact'], selected_indices=None,
                    input_size=image_size))
            return inputs

        def refine(layer_index, queries, boxes, distribution):
            return self.refiner(layer_index, features[self.feature_level], queries, boxes,
                                image_size, distribution, self.checkpoint_strips)

        return self.decoder(features, targets, query_initializer=initialize,
                            distribution_refiner=refine, first_sampling_provider=lambda: offsets,
                            first_sampling_observer=self.first_sampling_observer)


def configure_g5_query_ablation(model):
    """Convert the strictly initialized source detector before constructing EMA."""
    if hasattr(model, 'boundary_content') or not model.first_sampling_enabled:
        raise ValueError('Expected an initialized first-sampling detector without a content bridge')
    detector = QueryG5Detector(model)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        install_boundary_content(detector)
    return detector.train(model.training)
