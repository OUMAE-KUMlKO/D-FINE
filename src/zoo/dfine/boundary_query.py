"""G5 with a trainable boundary-aware query initializer."""

from ...core import register
from .all_layer_strip import DFINEAllLayerStrip
from .boundary_query_frontend import BoundaryQueryFrontEnd


@register()
class DFINEBoundaryQuery(DFINEAllLayerStrip):
    """Preserve all six G5 strip layers and native 300-query/DN supervision."""

    __inject__ = ['backbone', 'encoder', 'decoder']

    def __init__(
        self, backbone, encoder, decoder, feature_level=0, hidden_dim=64,
        num_points=5, kernel_size=3, offset_pixels=1.0, query_chunk_size=32,
        checkpoint_strips=True, normal_points=3, normal_kernel_size=1,
        use_log_prior=True, query_fusion="concat", query_pool_size=1200,
        query_evidence_dim=32, query_along=3, query_normal=3, query_neighbors=8,
        query_selection_only=False, query_force_original_selection=False,
    ):
        if decoder.num_queries != 300 or decoder.num_layers != 6:
            raise ValueError('Boundary query requires the six-layer, 300-query G5 decoder')
        if decoder.learn_query_content or decoder.query_select_method != 'default':
            raise ValueError('Boundary query requires default selection and learn_query_content=False')
        super().__init__(
            backbone, encoder, decoder, feature_level=feature_level, hidden_dim=hidden_dim,
            num_points=num_points, kernel_size=kernel_size, offset_pixels=offset_pixels,
            query_chunk_size=query_chunk_size, checkpoint_strips=checkpoint_strips,
            normal_points=normal_points, normal_kernel_size=normal_kernel_size,
            use_log_prior=use_log_prior, query_fusion=query_fusion,
        )
        self.frontend = BoundaryQueryFrontEnd(
            hidden_dim=decoder.hidden_dim, num_classes=decoder.num_classes,
            pool_size=query_pool_size, evidence_dim=query_evidence_dim,
            along=query_along, normal=query_normal, neighbors=query_neighbors,
            selection_only=query_selection_only,
        )
        self.query_force_original_selection = query_force_original_selection

    def forward(self, images, targets=None):
        features = self.encoder(self.backbone(images))
        if self.feature_level >= len(features):
            raise ValueError('feature_level is outside the Encoder output list')
        query_aux = {}

        def initialize(memory, logits, anchors, bbox_head, spatial_shapes):
            initialized = self.frontend(
                memory, logits, anchors, features[0], bbox_head, spatial_shapes,
                force_original_selection=self.query_force_original_selection,
            )
            if self.training:
                query_aux.update(initialized['pool'])
            return initialized

        def refine(layer_index, queries, boxes, distribution):
            return self.refiner(
                layer_index, features[self.feature_level], queries, boxes,
                images.shape[-2:], distribution, self.checkpoint_strips,
            )

        output = self.decoder(features, targets, distribution_refiner=refine, query_initializer=initialize)
        if self.training:
            output['query_aux_outputs'] = query_aux
        return output
