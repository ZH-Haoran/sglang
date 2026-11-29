# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the hierarchical KV cache."""

from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    resolving_view,
    use_mla_backend,
)

logger = logging.getLogger(__name__)


def handle_hicache(server_args: Any):
    """Normalize hicache-related knobs into a valid runtime configuration.

    Resolution order:
    1) Layout <-> I/O compatibility for direct conflicts.
    2) Storage <-> layout compatibility (may rewrite layout).
    """
    cfg = resolving_view(server_args)
    # Skip all normalization when neither hicache nor decode-offload path is active.
    if not (
        cfg.enable_hierarchical_cache
        or cfg.disaggregation_decode_enable_offload_kvcache
        or (
            cfg.disaggregation_mode == "decode"
            and cfg.disaggregation_decode_retraction_backup in (None, "host_pool")
        )
    ):
        return

    validate_hicache_host_memory_mode(server_args)
    validate_hicache_buffer_device(server_args)
    validate_hicache_numa_node(server_args)
    validate_hicache_mamba_size(server_args)

    # Step 1: Initial layout-io compatibility normalization.
    resolve_layout_io_compatibility(server_args)

    # Step 2: Storage-layout normalization without changing io backend.
    resolve_storage_layout_compatibility(server_args)

    # Step 3: DCP compatibility for the L2 (device<->host) path.
    resolve_hicache_dcp_compatibility(server_args)


def handle_hicache_ratio_default(server_args: Any):
    """Default the host/device ratio per host memory mode.

    Runs before the dummy-model boundary: direct HostKVCache consumers
    (unit fixtures, dummy-model launches) must never see a None ratio.
    buffer_only stages in flight rather than retaining, so it needs only
    enough to cover the write backlog plus parked prefetches.

    A decode server keeps the ratio unset here: kv_cache_builder resolves
    it against the retraction-backup backend (1.0 for host_pool, else 2.0).
    """
    cfg = resolving_view(server_args)
    if cfg.hicache_ratio is None and cfg.disaggregation_mode != "decode":
        declare_resolution(
            server_args,
            "_handle_hicache_ratio_default",
            hicache_ratio=(
                1.2 if cfg.hicache_host_memory_mode == "buffer_only" else 2.0
            ),
        )


def validate_hicache_buffer_device(server_args: Any):
    """Gate --hicache-buffer-device gpu on the stack it actually works with."""
    cfg = resolving_view(server_args)
    if cfg.hicache_buffer_device == "cpu":
        return
    if cfg.hicache_buffer_device != "gpu":
        raise ValueError(
            "hicache_buffer_device must be 'cpu' or 'gpu', "
            f"got {cfg.hicache_buffer_device!r}"
        )

    # The VRAM pool must never hold a second copy of what the device pool
    # already has. Two shapes satisfy that:
    #   buffer_only -- each staged page is freed at the transfer ack, so the
    #     pool is a transient window, not a tier.
    #   cache + write_back -- eviction *moves* a node into the pool (the
    #     device slots are freed by the demote that follows the backup), so
    #     the VRAM spend is a relocation, not a duplicate. The retained tier
    #     is what makes the demote legal: buffer_only frees the slot at ack,
    #     which would leave the demoted node pointing at reclaimed staging.
    # cache + write_through/_selective is the real duplicate: the node stays
    # device-resident and is copied into VRAM as well.
    if (
        cfg.hicache_host_memory_mode != "buffer_only"
        and cfg.hicache_write_policy != "write_back"
    ):
        raise ValueError(
            "--hicache-buffer-device gpu in --hicache-host-memory-mode cache "
            f"requires --hicache-write-policy write_back; got "
            f"{cfg.hicache_write_policy!r}. A write-through node stays "
            "device-resident, so the VRAM pool would hold a second copy of KV "
            "the device pool already has. Use write_back (pages move to the "
            "pool on eviction), or --hicache-host-memory-mode buffer_only."
        )
    if cfg.hicache_storage_backend is None:
        raise ValueError(
            "--hicache-buffer-device gpu requires a storage backend "
            "(--hicache-storage-backend): with no L3 there is nothing for the "
            "device buffer to stage to."
        )
    # Only the page-contiguous layouts yield one descriptor per page; the pool
    # class re-checks this, but failing here gives a better message.
    if cfg.hicache_mem_layout not in ("page_first", "page_first_direct"):
        raise ValueError(
            "--hicache-buffer-device gpu requires --hicache-mem-layout "
            "page_first or page_first_direct; got "
            f"{cfg.hicache_mem_layout!r}."
        )


def validate_hicache_mamba_size(server_args: Any):
    """Reject a non-positive --hicache-mamba-size.

    MambaPoolHost reads a size of 0 as "derive from --hicache-ratio", which
    would silently undo the explicit per-pool split.
    """
    cfg = resolving_view(server_args)
    if cfg.hicache_mamba_size is not None and cfg.hicache_mamba_size <= 0:
        raise ValueError(
            f"--hicache-mamba-size must be positive; got {cfg.hicache_mamba_size}."
        )


def validate_hicache_numa_node(server_args: Any):
    """Reject a NUMA pin this host or this pool shape cannot honor.

    Checks both --hicache-numa-node (KV pool) and --hicache-mamba-numa-node
    (Mamba state pool); each pin is validated on its own.
    """
    cfg = resolving_view(server_args)
    for flag, node in (
        ("--hicache-numa-node", cfg.hicache_numa_node),
        ("--hicache-mamba-numa-node", cfg.hicache_mamba_numa_node),
    ):
        if node is not None:
            _validate_one_hicache_numa_pin(cfg, flag, node)


def _validate_one_hicache_numa_pin(cfg: Any, flag: str, node: int):
    from sglang.srt.utils.numa_utils import bind_host_memory_to_node, numa_node_count

    if cfg.hicache_buffer_device != "cpu":
        raise ValueError(
            f"{flag} pins host pages, but --hicache-buffer-device "
            f"{cfg.hicache_buffer_device!r} keeps the pool in device memory. "
            "Drop one of the two."
        )
    node_count = numa_node_count()
    if node < 0 or (node_count and node >= node_count):
        raise ValueError(
            f"{flag} {node} is not a NUMA node on this host; it "
            f"exposes {node_count} node(s) under /sys/devices/system/node."
        )
    # Apply and immediately restore the policy: a pin rejected by seccomp or by
    # the cgroup's cpuset.mems must fail here, not hours later when a host pool
    # allocation trips over it.
    try:
        with bind_host_memory_to_node(node):
            pass
    except RuntimeError as exc:
        raise ValueError(f"{flag} {node} cannot be applied: {exc}") from exc


def resolve_hicache_dcp_compatibility(server_args: Any):

    cfg = resolving_view(server_args)
    if cfg.dcp_size <= 1 or not cfg.enable_hierarchical_cache:
        return
    if cfg.hicache_storage_backend is not None:
        raise NotImplementedError(
            "--hicache-storage-backend (L3) with --dcp-size > 1 is not "
            "supported yet: under DCP each rank holds a distinct "
            "interleaved MLA KV shard, so the rank-0-only replicated-MLA "
            "backup and the storage keys must become dcp_rank-aware "
            "first. Run HiCache+DCP with L1/L2 only."
        )
    if cfg.speculative_algorithm not in (None, "DSPARK"):
        raise NotImplementedError(
            "HiCache with --dcp-size > 1 only supports DSPARK speculative "
            "decoding; other draft-model host pools have no DCP index "
            "translation."
        )
    if cfg.enable_lmcache:
        raise NotImplementedError(
            "--enable-lmcache with --dcp-size > 1 is not supported: "
            "LMCache has no DCP-aware index translation."
        )
    if cfg.enable_hisparse:
        raise NotImplementedError(
            "--enable-hisparse with --dcp-size > 1 is not supported: the "
            "HiSparse host pool is constructed without DCP translation."
        )
    if not use_mla_backend(server_args):
        raise NotImplementedError(
            "HiCache with --dcp-size > 1 is only supported for MLA models: "
            "the index translation lives in MLATokenToKVPoolHost, and the "
            "MHA host pool has none."
        )
    logger.info(
        "HiCache + DCP enabled (L1/L2 only): host pool uses widened "
        "logical slot accounting with per-rank physical translation at "
        "the transfer boundary (dcp_size=%d).",
        cfg.dcp_size,
    )


def resolve_layout_io_compatibility(server_args: Any):
    cfg = resolving_view(server_args)
    if (
        cfg.hicache_mem_layout == "page_first_direct"
        and cfg.hicache_io_backend == "kernel"
    ):
        declare_resolution(
            server_args,
            "_resolve_layout_io_compatibility",
            hicache_io_backend="direct",
        )
        logger.warning(
            "Kernel io backend does not support page first direct layout, switching to direct io backend"
        )

    if cfg.hicache_mem_layout == "page_first" and cfg.hicache_io_backend == "direct":
        declare_resolution(
            server_args,
            "_resolve_layout_io_compatibility",
            hicache_mem_layout="page_first_direct",
        )
        logger.warning(
            "Page first layout is not supported with direct IO backend, switching to page first direct layout"
        )


def resolve_storage_layout_compatibility(server_args: Any):
    cfg = resolving_view(server_args)
    if (
        cfg.hicache_storage_backend != "mooncake"
        or cfg.hicache_mem_layout != "layer_first"
    ):
        return

    if cfg.hicache_io_backend == "direct":
        new_layout = "page_first_direct"
    elif cfg.hicache_io_backend == "kernel":
        new_layout = "page_first"
    else:
        # Keep current behavior for unknown backends (e.g., kernel_ascend).
        new_layout = cfg.hicache_mem_layout

    declare_resolution(
        server_args,
        "_resolve_storage_layout_compatibility",
        hicache_mem_layout=new_layout,
    )
    logger.warning(
        f"Mooncake storage backend does not support layer_first layout, "
        f"switching to {new_layout} layout for {cfg.hicache_io_backend} io backend"
    )


def validate_hicache_host_memory_mode(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.hicache_host_memory_mode not in ("cache", "buffer_only"):
        raise ValueError(
            "hicache_host_memory_mode must be 'cache' or 'buffer_only', "
            f"got {cfg.hicache_host_memory_mode!r}"
        )

    # Both modes are defaulted upstream (a decode server resolves the
    # ratio later, in kv_cache_builder), so this fires only if that
    # defaulting regresses -- never build an unsized host pool.
    if (
        cfg.hicache_size <= 0
        and cfg.hicache_ratio is None
        and cfg.disaggregation_mode != "decode"
    ):
        raise ValueError(
            f"--hicache-host-memory-mode {cfg.hicache_host_memory_mode} "
            "requires a host pool size: pass --hicache-size or "
            "--hicache-ratio."
        )

    if cfg.hicache_host_memory_mode == "cache":
        return

    if cfg.hicache_storage_backend is None:
        raise ValueError(
            "--hicache-host-memory-mode buffer_only requires a storage backend "
            "(--hicache-storage-backend): host memory is only a staging buffer "
            "and all cached data lives in storage."
        )
    if cfg.hicache_write_policy == "write_back":
        raise ValueError(
            "--hicache-host-memory-mode buffer_only does not support "
            "--hicache-write-policy write_back; use write_through or "
            "write_through_selective."
        )
    if cfg.disaggregation_mode == "decode":
        raise ValueError(
            "--hicache-host-memory-mode buffer_only is not supported on "
            "decode instances: the decode-side prefetch and offload paths "
            "bypass the buffer-mode pipeline, fetching without its prefix "
            "context and never consuming its staged holds. Prefill "
            "instances share the standard scheduler path and are supported."
        )
