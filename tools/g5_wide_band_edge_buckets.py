"""Experimental edge-level width buckets for the 2 px G5 wide band."""

import sys

import torch

from . import g5_wide_band


STEP_PX = 2
QUERY_CHUNK_SIZE = 128
EDGE_CHUNK_SIZE = 512


def encode_edge_buckets(
    projected, grid, point_valid, batch_indices, strip_encoder, edge_fusion,
    hidden_dim, num_points, query_chunk_size, *, step_px, image_size,
    fallback_encode, buckets=(32, 64, 128), stats=None, wide_chunk_size=128,
):
    if (step_px, wide_chunk_size) != (STEP_PX, QUERY_CHUNK_SIZE):
        raise ValueError('Edge buckets require the 2 px band and 128-query configuration')
    n, edge_count, candidate_count = grid.shape[:3]
    result = projected.new_zeros((n * edge_count, candidate_count, hidden_dim))
    if stats is not None:
        stats['encode_calls'] += 1
        stats['total_queries'] += n
        stats['fallback_chunk_size'] = query_chunk_size
    if not n:
        return result.reshape(n, edge_count, candidate_count, hidden_dim)

    edges = torch.arange(edge_count, device=grid.device)
    vertical = edges.remainder(2) == 0
    outward = torch.where(edges < 2, -1, 1)
    geometry = g5_wide_band._band_geometry(grid, point_valid, image_size, step_px, vertical, outward)
    _, _, lengths, _, tangent_valid, _, _ = geometry
    bucket_count = len(buckets)
    edge_buckets = torch.bucketize(lengths, lengths.new_tensor(buckets))
    query_buckets = edge_buckets.amax(dim=1)
    fallback = query_buckets == bucket_count
    fallback_group = len(projected) * bucket_count
    groups = (batch_indices[:, None] * bucket_count + edge_buckets)
    groups = groups.masked_fill(fallback[:, None], fallback_group).flatten()
    order = groups.argsort(stable=True)
    boundaries = torch.arange(1, fallback_group + 1, device=grid.device)
    metadata = [torch.searchsorted(groups[order], boundaries)]
    if stats is not None:
        indices = torch.arange(bucket_count, device=grid.device)
        metadata.append((query_buckets[:, None] == indices).sum(dim=0))
        if stats['encoded_points'] is not None:
            points = lengths * tangent_valid.sum(dim=-1)
            metadata.append(points.masked_fill(fallback[:, None], 0).sum().reshape(1))
    # Transfer group boundaries and optional counters together.
    host = torch.cat(metadata).tolist()
    flat_geometry = tuple(value.flatten(0, 1) for value in geometry)

    start = 0
    for group, end in enumerate(host[:fallback_group]):
        if start == end:
            continue
        image_index, bucket_index = divmod(group, bucket_count)
        width = buckets[bucket_index]
        image = projected[image_index:image_index + 1]
        for offset in range(start, end, EDGE_CHUNK_SIZE):
            rows = order[offset:min(end, offset + EDGE_CHUNK_SIZE)]
            directions = rows.remainder(edge_count)
            # The shared encoder accepts an edge axis with separate orientations.
            chunk_geometry = tuple(value[rows].unsqueeze(0) for value in flat_geometry)
            band = g5_wide_band._encode_chunk(
                image, chunk_geometry, width, strip_encoder, edge_fusion, hidden_dim,
                vertical[directions], outward[directions],
            )
            result.index_copy_(0, rows, band.squeeze(0))
        if stats is not None:
            stats['bucket_edges'][str(width)] += end - start
            stats['padded_points'] += (end - start) * num_points * width
        start = end

    # The stable sort keeps the four fallback edges contiguous in query order.
    fallback_edges = order[start:]
    fallback_rows = fallback_edges[::edge_count] // edge_count
    if len(fallback_rows):
        encoded = fallback_encode(
            projected, grid[fallback_rows], point_valid[fallback_rows],
            batch_indices[fallback_rows], strip_encoder, edge_fusion,
            hidden_dim, num_points, query_chunk_size,
        )
        result.index_copy_(0, fallback_edges, encoded.flatten(0, 1))
    if stats is not None:
        stats['encoded_queries'] += n - len(fallback_rows)
        stats['fallback_queries'] += len(fallback_rows)
        stats['fallback_points'] += (
            len(fallback_edges) * candidate_count * num_points * grid.shape[-2]
        )
        for index, width in enumerate(buckets):
            stats['bucket_queries'][str(width)] += host[fallback_group + index]
        if stats['encoded_points'] is not None:
            stats['encoded_points'] += host[-1]
    return result.reshape(n, edge_count, candidate_count, hidden_dim)


class EdgeBucketWideBandEvidence(g5_wide_band.WideBandEvidence):
    """Install edge buckets before entering the G5 shared-evidence cache."""

    def __init__(self, model, *, image_size=(640, 640), collect_stats=True):
        super().__init__(model, STEP_PX, image_size=image_size, collect_stats=collect_stats,
                         wide_chunk_size=QUERY_CHUNK_SIZE)
        self.stats['edge_chunk_size'] = EDGE_CHUNK_SIZE
        self.stats['bucket_edges'] = dict.fromkeys(map(str, self.buckets), 0)

    def __enter__(self):
        super().__enter__()
        try:
            self._replace(g5_wide_band, 'encode_wide_band', encode_edge_buckets)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self
