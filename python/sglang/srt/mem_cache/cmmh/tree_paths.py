"""Radix-tree queries the CMM-H warm scheduler needs (scheduler thread only)."""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.cmmh.kv_ranges import pages_of
from sglang.srt.mem_cache.cmmh.session_warm import Collected
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType


def collect_session_path(*, tree_core, leaf_id: int, page_size: int, bytes_per_token: int) -> Collected:
    """Host pages of the evicted part of ``leaf_id``'s path, the path's node ids and KV bytes.

    A leaf that no longer exists (evicted from both tiers) yields nothing.
    """
    try:
        node = tree_core.node_by_id(leaf_id)
    except KeyError:
        return Collected(torch.zeros(0, dtype=torch.int64), [], 0)
    host_values, node_ids, tokens = [], [], 0
    while node is not None and node.parent is not None:
        node_ids.append(node.id)
        cd = node.component_data[ComponentType.FULL]
        if node.key is not None:
            tokens += len(node.key)
        if cd.value is None and cd.host_value is not None:
            host_values.append(cd.host_value)
        node = node.parent
    pages = pages_of(torch.cat(host_values), page_size) if host_values else torch.zeros(0, dtype=torch.int64)
    return Collected(pages, node_ids, tokens * bytes_per_token)
