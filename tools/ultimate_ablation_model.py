"""Assemble the eight G5/C/Q combinations from one initialized detector."""

import torch

from src.zoo.dfine.all_layer_strip import DFINEAllLayerStrip
from src.zoo.dfine.dfine import DFINE
from tools.query_ablation_no_g5 import configure_query_ablation
from tools.query_boundary_content_live import install_boundary_content
from tools.query_g5_ablation import configure_g5_query_ablation


VARIANTS = ('baseline', 'c', 'q', 'g5', 'cq', 'g5_c', 'g5_q', 'g5_cq')


def component_flags(variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown ablation variant: {variant}')
    return dict(g5=variant.startswith('g5'),
                c=variant in ('c', 'cq', 'g5_c', 'g5_cq'),
                q=variant in ('q', 'cq', 'g5_q', 'g5_cq'))


class G5OnlyDetector(DFINEAllLayerStrip):
    """Use the native initializer and the source's six existing G5 heads."""

    def __init__(self, source):
        DFINE.__init__(self, source.backbone, source.encoder, source.decoder)
        self.refiner = source.refiner
        self.feature_level = source.feature_level
        self.checkpoint_strips = False


class COnlyDetector(DFINE):
    """C pool reranking, optionally followed by G5, without either Q head."""

    def __init__(self, source, use_g5):
        super().__init__(source.backbone, source.encoder, source.decoder)
        self.frontend = source.frontend
        self.frontend.export_boundary_evidence = False
        self.frontend.export_boundary_spatial = False
        if use_g5:
            self.refiner = source.refiner
            self.feature_level = source.feature_level
            self.checkpoint_strips = False

    def forward(self, images, targets=None):
        features = self.encoder(self.backbone(images))
        selected = None

        def initialize(memory, logits, anchors, bbox_head, spatial_shapes):
            nonlocal selected
            inputs = self.frontend(memory, logits, anchors, features[0], bbox_head,
                                   self.decoder.enc_score_head, spatial_shapes)
            selected = inputs['pool']['selected_local']
            return inputs

        kwargs = {}
        if hasattr(self, 'refiner'):
            def refine(layer_index, queries, boxes, distribution):
                return self.refiner(layer_index, features[self.feature_level], queries,
                                    boxes, images.shape[-2:], distribution,
                                    self.checkpoint_strips)
            kwargs['distribution_refiner'] = refine
        output = self.decoder(features, targets, query_initializer=initialize, **kwargs)
        if self.training:
            output.setdefault('enc_meta', {})['selected_indices'] = selected
        return output


def configure_ablation(source, variant):
    """Reuse loaded modules; construct EMA only after this one-time conversion.

    Wide G5 execution, unused-encoder freezing and DDF loss settings belong to
    the common training entry point. No checkpoint is loaded by this factory.
    """
    flags = component_flags(variant)
    if hasattr(source, 'boundary_content'):
        raise ValueError('Configure ablations before installing boundary content')
    if source.decoder.num_queries != 300 or source.decoder.num_layers != 6:
        raise ValueError('Expected the common six-layer, 300-query detector')
    if variant == 'g5_cq':
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            install_boundary_content(source)
        return source
    if variant in ('q', 'cq'):
        return configure_query_ablation(source, variant)
    if variant == 'g5_q':
        return configure_g5_query_ablation(source)
    if flags['c']:
        detector = COnlyDetector(source, use_g5=flags['g5'])
    elif flags['g5']:
        detector = G5OnlyDetector(source)
    else:
        detector = DFINE(source.backbone, source.encoder, source.decoder)
    return detector.train(source.training)
