"""Byte ranges of KV host pages, in the order a layer-wise load reads them."""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import torch


class KVRanges(NamedTuple):
    """Ranges grouped into one segment per host layer (``seg_ends`` exclusive)."""

    ptrs: torch.Tensor  # int64 [num_ranges], absolute host addresses
    lens: torch.Tensor  # int64 [num_ranges], bytes
    seg_ends: torch.Tensor  # int64 [num_segments]

    @property
    def total_bytes(self) -> int:
        return int(self.lens.sum().item()) if self.lens.numel() else 0

    @classmethod
    def empty(cls, num_segments: int = 1) -> "KVRanges":
        z = torch.zeros(0, dtype=torch.int64)
        return cls(z, z.clone(), torch.zeros(num_segments, dtype=torch.int64))


def pages_of(host_indices: torch.Tensor, page_size: int) -> torch.Tensor:
    """Sorted unique host page ids covered by token indices."""
    if host_indices.numel() == 0:
        return torch.zeros(0, dtype=torch.int64)
    return torch.unique(host_indices.to("cpu", torch.int64) // page_size)


def kv_page_ranges(
    *,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    layout: str,
    page_size: int,
    pages: torch.Tensor,
    host_layer_ids: Optional[Sequence[int]] = None,
) -> KVRanges:
    """K and V ranges of ``pages`` for each host layer, one segment per layer.

    ``k_buffer`` / ``v_buffer`` are one half of an MHA host pool buffer:
    ``page_first_direct`` is [page, layer, page_size, head, dim] and
    ``layer_first`` is [layer, token, head, dim]. Within a segment, ranges are
    page-major with K before V, matching the per-layer direct copy.
    """
    if layout == "page_first_direct":
        num_layers = k_buffer.shape[1]
        seg_bytes = k_buffer[0, 0].numel() * k_buffer.element_size()
        page_stride = num_layers * seg_bytes

        def offsets(layer: int) -> torch.Tensor:
            return pages * page_stride + layer * seg_bytes

    elif layout == "layer_first":
        num_layers, num_tokens = k_buffer.shape[0], k_buffer.shape[1]
        token_bytes = k_buffer[0, 0].numel() * k_buffer.element_size()
        seg_bytes = page_size * token_bytes

        def offsets(layer: int) -> torch.Tensor:
            return layer * num_tokens * token_bytes + pages * seg_bytes

    else:
        raise ValueError(f"touch-ahead does not support host layout {layout!r}")

    layers = list(range(num_layers)) if host_layer_ids is None else list(host_layer_ids)
    if pages.numel() == 0:
        return KVRanges.empty(len(layers))
    pages = pages.to(torch.int64)
    k_base, v_base = k_buffer.data_ptr(), v_buffer.data_ptr()
    per_layer = []
    for layer in layers:
        off = offsets(layer)
        # Interleave K and V of the same page: [k0, v0, k1, v1, ...].
        per_layer.append(torch.stack([off + k_base, off + v_base], dim=1).reshape(-1))
    ptrs = torch.cat(per_layer)
    lens = torch.full_like(ptrs, seg_bytes)
    n = 2 * pages.numel()
    seg_ends = torch.arange(1, len(layers) + 1, dtype=torch.int64) * n
    return KVRanges(ptrs, lens, seg_ends)


def merge_segments(r: KVRanges) -> KVRanges:
    """The same ranges as a single segment."""
    return KVRanges(r.ptrs, r.lens, torch.tensor([r.ptrs.numel()], dtype=torch.int64))
