"""Use independent content reconstruction in the first two decoder layers."""
from tools.query_boundary_content_live import BoundaryContentBridge, install_boundary_content


def install_second_boundary_content(model):
    """Add a zero-output second head without rerunning C or image sampling.

    Both bridges read the same selected C evidence from the single frontend
    forward. Each bridge owns its own cache and consumes its own layer's native
    cross-attention content, after that layer's Gate/FFN and before its G5.
    The original first head and its state names are preserved.
    """
    if hasattr(model, 'boundary_content_second'):
        return model.boundary_content_second
    layers = model.decoder.decoder.layers
    if len(layers) != 6:
        raise ValueError('Expected the original six decoder layers')
    for layer in layers[:2]:
        attention = layer.cross_attn
        if (attention.method != 'default' or attention.embed_dim != 256
                or attention.num_heads != 8 or attention.head_dim != 32
                or list(attention.num_points_list) != [3, 6, 3]):
            raise ValueError('Expected dim256, heads8 and points[3,6,3] in both early layers')
    install_boundary_content(model)
    bridge = BoundaryContentBridge().to(device=next(model.parameters()).device)
    model.boundary_content_second = bridge
    model.frontend.register_forward_hook(bridge.capture_evidence)
    layers[1].cross_attn.ms_deformable_attn_core = bridge.core
    layers[1].register_forward_hook(bridge.reconstruct)
    return bridge
