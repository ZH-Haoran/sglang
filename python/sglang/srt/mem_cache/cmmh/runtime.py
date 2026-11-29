"""Host-side CMM-H runtime attached to a HiCache controller.

Owns everything that treats the KV host pool as CXL-SSD-backed memory rather
than plain DRAM: CPU touch-ahead in front of layer-wise loads, and the
bookkeeping of loads in flight that later features gate on.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Callable, List, Optional

import msgspec
import torch

from sglang.srt.mem_cache.cmmh import touch_ahead
from sglang.srt.mem_cache.cmmh.kv_ranges import KVRanges, kv_page_ranges, pages_of

logger = logging.getLogger(__name__)

# Arbitrary; a stats line at most this often, and only after activity.
_STATS_LOG_INTERVAL_S = 10.0


class CmmhConfig(msgspec.Struct, frozen=True, kw_only=True):
    touch_threads: int = 0
    touch_cpu_node: Optional[int] = 0

    @property
    def touch_enabled(self) -> bool:
        return self.touch_threads > 0

    @property
    def any_enabled(self) -> bool:
        return self.touch_enabled


class CmmhCounters(msgspec.Struct, kw_only=True):
    loads: int = 0
    load_bytes_touched: int = 0
    touch_jobs_done: int = 0
    touch_busy_s: float = 0.0


class _LoadToucher:
    """Touches the CMM-H pages of a load one layer ahead of the H2D copy."""

    def __init__(self, *, kv_host_pool, threads: int, cpu_node: Optional[int]):
        self.kv_host_pool = kv_host_pool
        self.threads = threads
        self.cpu_node = cpu_node
        self._pending: List[int] = []

    def ranges(self, host_indices: torch.Tensor, host_layer_ids: List[int]) -> KVRanges:
        pool = self.kv_host_pool
        return kv_page_ranges(
            k_buffer=pool.k_buffer,
            v_buffer=pool.v_buffer,
            layout=pool.layout,
            page_size=pool.page_size,
            pages=pages_of(host_indices, pool.page_size),
            host_layer_ids=host_layer_ids,
        )

    def start(
        self, host_indices: torch.Tensor, layer_mapper, layer_num: int
    ) -> tuple[Optional[Callable[[int], None]], int]:
        """Submit the touch job; returns a per-layer stream-wait hook and bytes."""
        segment_of_layer: dict[int, int] = {}
        host_layer_ids: List[int] = []
        for layer_id in range(layer_num):
            host_layer = layer_mapper(layer_id) if layer_mapper is not None else layer_id
            if host_layer is None or host_layer >= self.kv_host_pool.layer_num:
                continue
            segment_of_layer[layer_id] = len(host_layer_ids)
            host_layer_ids.append(host_layer)
        r = self.ranges(host_indices, host_layer_ids)
        if r.ptrs.numel() == 0:
            return None, 0
        handle = touch_ahead.warm_ranges(
            r.ptrs,
            r.lens,
            r.seg_ends,
            self.threads,
            cpu_node=self.cpu_node,
            priority=touch_ahead.PRIORITY_RESUME,
        )
        self._pending.append(handle)

        def before_layer(layer_id: int) -> None:
            seg = segment_of_layer.get(layer_id)
            if seg is not None:
                touch_ahead.enqueue_stream_wait(handle, seg, torch.cuda.current_stream())

        return before_layer, r.total_bytes

    def reap(self, counters: CmmhCounters) -> None:
        still = []
        for handle in self._pending:
            if touch_ahead.is_done(handle):
                s = touch_ahead.job_stats(handle)
                counters.touch_jobs_done += 1
                counters.touch_busy_s += max(0, s.done_ns - s.first_ns) / 1e9
                touch_ahead.release(handle)
            else:
                still.append(handle)
        self._pending = still


class CmmhRuntime:
    """Called from the scheduler thread by the HiCache controller."""

    def __init__(self, *, kv_host_pool, config: CmmhConfig):
        self.kv_host_pool = kv_host_pool
        self.config = config
        self.counters = CmmhCounters()
        self._toucher = (
            _LoadToucher(
                kv_host_pool=kv_host_pool,
                threads=config.touch_threads,
                cpu_node=config.touch_cpu_node,
            )
            if config.touch_enabled
            else None
        )
        self._inflight_lock = threading.Lock()
        self._inflight_loads: List[torch.cuda.Event] = []
        self._last_stats_log = time.monotonic()
        self._last_logged: Optional[dict] = None
        logger.info("CMM-H runtime on the KV host pool: %s", config)

    def _kv_transfer_index(self, transfers) -> Optional[int]:
        for i, t in enumerate(transfers):
            if t.host_pool is self.kv_host_pool and not t.is_draft:
                return i
        return None

    # ---- load path ----

    def prepare_load(self, transfers, *, layer_num: int):
        """Returns (transfers, before_layer hook or None) for one H2D load."""
        before_layer = None
        self.counters.loads += 1
        i = self._kv_transfer_index(transfers)
        if i is None:
            return transfers, None
        kv = transfers[i]
        home_host = kv.host_indices
        if self._toucher is not None and home_host.numel() > 0:
            before_layer, nbytes = self._toucher.start(home_host, kv.layer_mapper, layer_num)
            self.counters.load_bytes_touched += nbytes
        return transfers, before_layer

    def note_load_submitted(self, finish_event) -> None:
        with self._inflight_lock:
            self._inflight_loads.append(finish_event)

    def resume_reads_in_flight(self) -> bool:
        """Thread-safe: whether any submitted load has not finished on the GPU."""
        with self._inflight_lock:
            self._inflight_loads = [e for e in self._inflight_loads if not e.query()]
            return bool(self._inflight_loads)

    # ---- periodic ----

    def tick(self) -> None:
        if self._toucher is not None:
            self._toucher.reap(self.counters)
        now = time.monotonic()
        if now - self._last_stats_log >= _STATS_LOG_INTERVAL_S:
            self._last_stats_log = now
            stats = self.stats()
            if stats != self._last_logged:
                self._last_logged = stats
                logger.info("CMMH_STATS %s", json.dumps(stats))

    def stats(self) -> dict:
        return msgspec.to_builtins(self.counters)


def build_cmmh_runtime(*, host_pool_group, memory) -> Optional[CmmhRuntime]:
    """A runtime on the KV host pool when any --cmmh-* feature is on, else None."""
    from sglang.srt.mem_cache.hicache_storage import PoolName

    config = CmmhConfig(
        touch_threads=memory.cmmh_touch_threads,
        touch_cpu_node=memory.cmmh_touch_cpu_node,
    )
    if not config.any_enabled:
        return None

    entry = host_pool_group.entry_map.get(PoolName.KV)
    if entry is None:
        raise ValueError("--cmmh-* features need a KV host pool.")
    return CmmhRuntime(kv_host_pool=entry.host_pool, config=config)
