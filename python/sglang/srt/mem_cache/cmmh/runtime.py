"""Host-side CMM-H runtime attached to a HiCache controller.

Owns everything that treats the KV host pool as CXL-SSD-backed memory rather
than plain DRAM: CPU touch-ahead in front of layer-wise loads, the DDR write
buffer in front of backups, the bookkeeping of loads in flight that the
flusher gates on, session warming and stage before admit.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import msgspec
import torch

from sglang.srt.mem_cache.cmmh import touch_ahead
from sglang.srt.mem_cache.cmmh.kv_ranges import (
    KVRanges,
    kv_page_ranges,
    merge_segments,
    pages_of,
)
from sglang.srt.mem_cache.cmmh.session_warm import (
    Collected,
    SessionWarmScheduler,
    WarmHooks,
    make_predictor,
)
from sglang.srt.mem_cache.cmmh.stage_admit import AdmissionStager, StageConfig, StageHooks
from sglang.srt.mem_cache.cmmh.write_buffer import KVWriteBuffer

logger = logging.getLogger(__name__)

# Arbitrary; a stats line at most this often, and only after activity.
_STATS_LOG_INTERVAL_S = 10.0


class CmmhConfig(msgspec.Struct, frozen=True, kw_only=True):
    touch_threads: int = 0
    touch_cpu_node: Optional[int] = 0
    write_buffer_bytes: int = 0
    flush_rate_bytes_per_s: float = 0.25e9
    write_buffer_numa_node: Optional[int] = 0
    warm_predictor: Optional[str] = None
    warm_quantile_table: Optional[str] = None
    warm_budget_bytes: int = 32 << 30
    warm_rate_bytes_per_s: float = 2e9
    warm_lead_extra_s: float = 2.0
    warm_expire_s: float = 30.0
    stage_before_admit: bool = False
    stage_min_bytes: int = 128 << 20
    stage_max_inflight: int = 2
    stage_budget_bytes: int = 24 << 30
    stage_max_hold_s: float = 3.0
    stage_lookahead: int = 8

    @property
    def touch_enabled(self) -> bool:
        return self.touch_threads > 0

    @property
    def write_buffer_enabled(self) -> bool:
        return self.write_buffer_bytes > 0

    @property
    def warm_enabled(self) -> bool:
        return self.warm_predictor is not None

    @property
    def stage_enabled(self) -> bool:
        return self.stage_before_admit

    @property
    def any_enabled(self) -> bool:
        return self.touch_enabled or self.write_buffer_enabled or self.warm_enabled or self.stage_enabled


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

    def __init__(self, *, kv_host_pool, config: CmmhConfig, write_buffer=None):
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
        self.write_buffer = write_buffer
        if self.write_buffer is None and config.write_buffer_enabled:
            self.write_buffer = KVWriteBuffer(
                kv_host_pool=kv_host_pool,
                capacity_bytes=config.write_buffer_bytes,
                flush_rate_bytes_per_s=config.flush_rate_bytes_per_s,
                numa_node=config.write_buffer_numa_node,
                is_reading=self.resume_reads_in_flight,
            )
        if self.write_buffer is not None:
            kv_host_pool.free_listener = self.write_buffer.on_free
        # Set by the tree cache: session leaf node id -> Collected (whole path).
        self._tree_collect: Optional[Callable[[int], Collected]] = None
        self.warm: Optional[SessionWarmScheduler] = None
        if config.warm_enabled:
            if not config.touch_enabled:
                raise ValueError("--cmmh-warm-predictor needs --cmmh-touch-threads > 0.")
            self.warm = SessionWarmScheduler(
                predictor=make_predictor(config.warm_predictor, config.warm_quantile_table),
                budget_bytes=config.warm_budget_bytes,
                page_bytes=kv_host_pool.page_size * kv_host_pool.size_per_token,
                warm_rate_bytes_per_s=config.warm_rate_bytes_per_s,
                lead_extra_s=config.warm_lead_extra_s,
                expire_s=config.warm_expire_s,
                hooks=WarmHooks(
                    collect=self._collect,
                    start=self._start_warm,
                    is_done=touch_ahead.is_done,
                    release=touch_ahead.release,
                ),
            )
            if self.write_buffer is not None:
                self.write_buffer.flush_priority = self.warm.flush_priority
        # Set by the tree cache: look-ahead match of a queued request, host pin / unpin of a node.
        self._tree_stage_match: Optional[Callable[[Any], Optional[int]]] = None
        self._tree_pin: Optional[Callable[[int], Any]] = None
        self._tree_unpin: Optional[Callable[[int, Any], None]] = None
        self.stager: Optional[AdmissionStager] = None
        if config.stage_enabled:
            if not config.touch_enabled:
                raise ValueError("--cmmh-stage-before-admit needs --cmmh-touch-threads > 0.")
            self.stager = AdmissionStager(
                config=StageConfig(
                    min_bytes=config.stage_min_bytes,
                    max_inflight=config.stage_max_inflight,
                    budget_bytes=config.stage_budget_bytes,
                    max_hold_s=config.stage_max_hold_s,
                    lookahead=config.stage_lookahead,
                ),
                page_bytes=kv_host_pool.page_size * kv_host_pool.size_per_token,
                hooks=StageHooks(
                    match=lambda req: self._tree_stage_match(req),
                    collect=self._stage_collect,
                    pin=lambda node: self._tree_pin(node),
                    unpin=lambda node, tok: self._tree_unpin(node, tok),
                    start=self._start_stage,
                    is_done=touch_ahead.is_done,
                    cancel=touch_ahead.cancel,
                    release=touch_ahead.release,
                    busy_s=_job_busy_s,
                ),
            )
        # Extra sections of the CMMH_STATS line (e.g. the tree's host evictions).
        self._stats_sources: Dict[str, Callable[[], dict]] = {}
        # Handed from prepare_* to the matching note_*_submitted call.
        self._pending_load_seq: Optional[int] = None
        self._pending_batch: Optional[int] = None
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
        if self.write_buffer is not None:
            split, self._pending_load_seq = self.write_buffer.split_load(
                kv.host_indices, kv.device_indices
            )
            home_host = split.home_host
            parts = []
            if split.home_host.numel() > 0:
                parts.append(
                    kv._replace(host_indices=split.home_host, device_indices=split.home_device)
                )
            if split.staged_host.numel() > 0:
                parts.append(
                    kv._replace(
                        host_pool=self.write_buffer.view,
                        host_indices=split.staged_host,
                        device_indices=split.staged_device,
                    )
                )
            transfers = list(transfers[:i]) + parts + list(transfers[i + 1 :])
        if self._toucher is not None and home_host.numel() > 0:
            before_layer, nbytes = self._toucher.start(home_host, kv.layer_mapper, layer_num)
            self.counters.load_bytes_touched += nbytes
        return transfers, before_layer

    def note_load_submitted(self, finish_event) -> None:
        with self._inflight_lock:
            self._inflight_loads.append(finish_event)
        if self._pending_load_seq is not None:
            self.write_buffer.note_load_submitted(self._pending_load_seq, finish_event)
            self._pending_load_seq = None

    def resume_reads_in_flight(self) -> bool:
        """Thread-safe: whether any submitted load has not finished on the GPU."""
        with self._inflight_lock:
            self._inflight_loads = [e for e in self._inflight_loads if not e.query()]
            return bool(self._inflight_loads)

    # ---- backup path ----

    def prepare_backup(self, transfers, *, node_ids):
        """Redirects the KV part of a D2H backup into the DDR write buffer."""
        if self.write_buffer is None:
            return transfers
        i = self._kv_transfer_index(transfers)
        if i is None:
            return transfers
        kv = transfers[i]
        split, self._pending_batch = self.write_buffer.stage_backup(
            kv.host_indices, kv.device_indices, node_ids
        )
        parts = []
        if split.home_host.numel() > 0:
            parts.append(kv._replace(host_indices=split.home_host, device_indices=split.home_device))
        if split.staged_host.numel() > 0:
            parts.append(
                kv._replace(
                    host_pool=self.write_buffer.view,
                    host_indices=split.staged_host,
                    device_indices=split.staged_device,
                )
            )
        return list(transfers[:i]) + parts + list(transfers[i + 1 :])

    def note_backup_submitted(self, finish_event) -> None:
        if self.write_buffer is not None:
            self.write_buffer.note_backup_submitted(self._pending_batch, finish_event)
            self._pending_batch = None

    # ---- session warming ----

    def set_tree_collector(self, collect: Callable[[int], Collected]) -> None:
        self._tree_collect = collect

    def _collect(self, leaf: int) -> Collected:
        c = self._tree_collect(leaf)
        if self.write_buffer is not None and c.pages.numel() > 0:
            # Pages still in the DDR buffer are read from DDR; nothing to warm.
            c = c._replace(pages=c.pages[~self.write_buffer.staged_mask(c.pages)])
        return c

    def _start_warm(self, pages: torch.Tensor, priority: int = touch_ahead.PRIORITY_WARM) -> int:
        pool = self.kv_host_pool
        r = merge_segments(
            kv_page_ranges(
                k_buffer=pool.k_buffer,
                v_buffer=pool.v_buffer,
                layout=pool.layout,
                page_size=pool.page_size,
                pages=pages,
            )
        )
        return touch_ahead.warm_ranges(
            r.ptrs,
            r.lens,
            r.seg_ends,
            self.config.touch_threads,
            cpu_node=self.config.touch_cpu_node,
            priority=priority,
        )

    # ---- stage before admit ----

    def set_stage_tree_hooks(
        self,
        *,
        match: Callable[[Any], Optional[int]],
        pin: Callable[[int], Any],
        unpin: Callable[[int, Any], None],
    ) -> None:
        self._tree_stage_match = match
        self._tree_pin = pin
        self._tree_unpin = unpin

    def _stage_collect(self, node: int) -> List[int]:
        return self._collect(node).pages.tolist()

    def _start_stage(self, pages: List[int]) -> int:
        return self._start_warm(torch.tensor(pages, dtype=torch.int64), priority=touch_ahead.PRIORITY_STAGE)

    def on_request_finished(self, session_id: str, leaf: Optional[int]) -> None:
        if self.warm is not None:
            self.warm.on_request_finished(session_id, leaf)

    def on_request_arrival(self, session_id: str) -> None:
        if self.warm is not None:
            self.warm.on_request_arrival(session_id)

    def on_device_evicted(self) -> None:
        if self.warm is not None:
            self.warm.on_device_evicted()

    def on_hint(self, **kwargs) -> None:
        if self.warm is None:
            logger.warning("session hint ignored: --cmmh-warm-predictor is not set")
            return
        self.warm.on_hint(**kwargs)

    # ---- periodic ----

    def add_stats_source(self, name: str, fn: Callable[[], dict]) -> None:
        self._stats_sources[name] = fn

    def tick(self) -> None:
        if self._toucher is not None:
            self._toucher.reap(self.counters)
        if self.warm is not None:
            self.warm.tick()
        now = time.monotonic()
        if now - self._last_stats_log >= _STATS_LOG_INTERVAL_S:
            self._last_stats_log = now
            stats = self.stats()
            if stats != self._last_logged:
                self._last_logged = stats
                logger.info("CMMH_STATS %s", json.dumps(stats))

    def stats(self) -> dict:
        out = msgspec.to_builtins(self.counters)
        if self.write_buffer is not None:
            out["write_buffer"] = msgspec.to_builtins(self.write_buffer.counters)
            out["write_buffer"]["occupancy"] = round(self.write_buffer.occupancy(), 4)
        if self.warm is not None:
            out["warm"] = msgspec.to_builtins(self.warm.counters)
            out["warm"]["outstanding_bytes"] = self.warm.outstanding_bytes
            out["warm"]["states"] = self.warm.session_states()
        if self.stager is not None:
            out["stage"] = self.stager.stats()
        for name, fn in self._stats_sources.items():
            out[name] = fn()
        return out


def _job_busy_s(handle: int) -> float:
    """First touch to last touch of a touch job (to now if it was cancelled mid-way)."""
    s = touch_ahead.job_stats(handle)
    if s.first_ns == 0:
        return 0.0
    end = s.done_ns if s.done_ns else time.monotonic_ns()
    return max(0, end - s.first_ns) / 1e9


def build_cmmh_runtime(*, host_pool_group, memory) -> Optional[CmmhRuntime]:
    """A runtime on the KV host pool when any --cmmh-* feature is on, else None."""
    from sglang.srt.mem_cache.hicache_storage import PoolName

    config = CmmhConfig(
        touch_threads=memory.cmmh_touch_threads,
        touch_cpu_node=memory.cmmh_touch_cpu_node,
        write_buffer_bytes=int(memory.cmmh_write_buffer_size * 2**30),
        flush_rate_bytes_per_s=memory.cmmh_flush_rate * 1e9,
        write_buffer_numa_node=memory.cmmh_write_buffer_numa_node,
        warm_predictor=memory.cmmh_warm_predictor,
        warm_quantile_table=memory.cmmh_warm_quantile_table,
        warm_budget_bytes=int(memory.cmmh_warm_budget * 2**30),
        warm_rate_bytes_per_s=memory.cmmh_warm_rate * 1e9,
        warm_lead_extra_s=memory.cmmh_warm_lead_extra,
        warm_expire_s=memory.cmmh_warm_expire,
        stage_before_admit=memory.cmmh_stage_before_admit,
        stage_min_bytes=int(memory.cmmh_stage_min_size * 2**30),
        stage_max_inflight=memory.cmmh_stage_max_inflight,
        stage_budget_bytes=int(memory.cmmh_stage_budget * 2**30),
        stage_max_hold_s=memory.cmmh_stage_max_hold,
        stage_lookahead=memory.cmmh_stage_lookahead,
    )
    if not config.any_enabled:
        return None
    if config.write_buffer_enabled and memory.hicache_io_backend != "direct":
        raise ValueError("--cmmh-write-buffer-size needs --hicache-io-backend direct.")
    entry = host_pool_group.entry_map.get(PoolName.KV)
    if entry is None:
        raise ValueError("--cmmh-* features need a KV host pool.")
    return CmmhRuntime(kv_host_pool=entry.host_pool, config=config)
