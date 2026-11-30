"""DDR staging for KV backups bound for a CMM-H host pool.

Backups land in a DDR buffer with the same page layout as the KV host pool; a
flusher thread later copies each page to its CMM-H home, rate-capped and only
while no load-back is reading. Until a page is flushed, loads read it from the
buffer. The host pool's page ids stay the only names the tree knows; the
buffer is an indirection in front of them.

Page lifecycle (all under ``_cv``):
  backup: page -> slot (staged); D2H fills the slot.
  flush:  slot -> page copy, then the page is home and the slot is retired.
  free:   the tree frees the page; its slot (if any) is retired, unflushed.
A retired slot is reused once every load that might read it has finished and
its backup copy (if still in flight) is done.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, List, NamedTuple, Optional

import msgspec
import torch

from sglang.srt.mem_cache.cmmh import touch_ahead

logger = logging.getLogger(__name__)

# Flush regardless of in-flight reads past this buffer occupancy (still at R).
_FORCE_FLUSH_OCCUPANCY = 0.9
# Arbitrary; how long the flusher sleeps when it has nothing it may do.
_IDLE_SLEEP_S = 0.002


class WriteBufferCounters(msgspec.Struct, kw_only=True):
    staged_bytes: int = 0
    bypass_bytes: int = 0
    flushed_bytes: int = 0
    forced_flush_bytes: int = 0
    dropped_bytes: int = 0
    load_from_buffer_bytes: int = 0
    load_from_cmmh_bytes: int = 0
    peak_slots_used: int = 0


class SplitIndices(NamedTuple):
    """Token indices of one transfer split by where each page lives."""

    home_host: torch.Tensor
    home_device: torch.Tensor
    staged_host: torch.Tensor  # token indices into the staging buffer
    staged_device: torch.Tensor


class _Batch:
    __slots__ = ("pages", "slots", "event", "node_ids")

    def __init__(self, pages: List[int], slots: List[int], node_ids: List[int]):
        self.pages = pages
        self.slots = slots
        self.event = None
        self.node_ids = node_ids


class _LoadTracker:
    """Load sequence numbers, to know when no load can still read a slot."""

    def __init__(self):
        self.next_seq = 0
        self.pending: Dict[int, Optional[torch.cuda.Event]] = {}

    def begin(self) -> int:
        self.next_seq += 1
        self.pending[self.next_seq] = None
        return self.next_seq

    def attach(self, seq: int, event) -> None:
        if seq in self.pending:
            self.pending[seq] = event

    def oldest_unfinished(self) -> int:
        """Smallest seq whose load may still read; next_seq + 1 when none."""
        for seq in sorted(self.pending):
            ev = self.pending[seq]
            if ev is not None and ev.query():
                del self.pending[seq]
            else:
                return seq
        return self.next_seq + 1


class KVWriteBuffer:
    def __init__(
        self,
        *,
        kv_host_pool,
        capacity_bytes: int,
        flush_rate_bytes_per_s: float,
        numa_node: Optional[int],
        is_reading: Callable[[], bool],
        flush_priority: Optional[Callable[[List[int]], float]] = None,
        start_flusher: bool = True,
        staging: Optional[torch.Tensor] = None,
    ):
        pool = kv_host_pool
        if pool.layout != "page_first_direct":
            raise ValueError(
                "--cmmh-write-buffer-size needs --hicache-mem-layout page_first_direct; "
                f"got {pool.layout!r}."
            )
        self.pool = pool
        self.page_size = pool.page_size
        self.page_bytes = pool.page_size * pool.size_per_token
        self.num_slots = max(1, int(capacity_bytes // self.page_bytes))
        self.flush_rate = float(flush_rate_bytes_per_s)
        self.is_reading = is_reading
        self.flush_priority = flush_priority
        self.counters = WriteBufferCounters()

        self.staging = staging if staging is not None else self._alloc_staging(numa_node)
        # A shallow copy of the pool whose buffer is the staging area, so the
        # pool's own transfer code moves data to and from staging slots.
        self.view = copy.copy(pool)
        self.view.kv_buffer = self.staging
        self.view.page_num = self.num_slots
        self.view.size = self.num_slots * self.page_size

        self._slot_of_page = torch.full((pool.page_num,), -1, dtype=torch.int64)
        self._free_slots: Deque[int] = deque(range(self.num_slots))
        # (slot, load seq at retirement, backup batch still writing it or None)
        self._retired: List[tuple] = []
        self._batch_of_slot: Dict[int, _Batch] = {}
        self._batches: Dict[int, _Batch] = {}
        self._next_batch_id = 0
        self._flushing_page = -1
        self._loads = _LoadTracker()
        self._cv = threading.Condition()
        self._stop = False
        self._next_flush_time = 0.0
        self._flusher = None
        if start_flusher:
            self._flusher = threading.Thread(
                target=self._flush_loop, name="cmmh-flusher", daemon=True
            )
            self._flusher.start()
        logger.info(
            "CMM-H write buffer: %d slots x %.1f MiB = %.2f GiB on NUMA node %s, "
            "flush cap %.3f GB/s",
            self.num_slots,
            self.page_bytes / 2**20,
            self.num_slots * self.page_bytes / 2**30,
            numa_node,
            self.flush_rate / 1e9,
        )

    def _alloc_staging(self, numa_node: Optional[int]) -> torch.Tensor:
        from sglang.srt.mem_cache.pool_host.common import (
            HostTensorAllocator,
            alloc_with_host_register,
        )

        pool = self.pool
        dims = (2, self.num_slots) + tuple(pool.kv_buffer.shape[2:])
        return alloc_with_host_register(
            dims,
            dtype=pool.dtype,
            device="cpu",
            pin_memory=pool.pin_memory,
            allocator=HostTensorAllocator(),
            registration_granularity_bytes=self.page_bytes // 2,
            numa_node=numa_node,
        )

    # ---- scheduler thread ----

    def _split(self, host_indices: torch.Tensor, device_indices: torch.Tensor) -> SplitIndices:
        slot = self._slot_of_page[host_indices // self.page_size]
        staged = slot >= 0
        home = ~staged
        return SplitIndices(
            home_host=host_indices[home],
            home_device=device_indices[home],
            staged_host=slot[staged] * self.page_size + host_indices[staged] % self.page_size,
            staged_device=device_indices[staged],
        )

    def stage_backup(self, host_indices: torch.Tensor, device_indices: torch.Tensor, node_ids):
        """Give the backup's pages staging slots; returns (split, batch id or None).

        Pages that find no free slot are written to CMM-H directly.
        """
        host_indices = host_indices.to(torch.int64)
        pages = torch.unique(host_indices // self.page_size).tolist()
        with self._cv:
            self._cv.wait_for(lambda: self._flushing_page not in pages)
            self._reclaim_locked()
            n = min(len(pages), len(self._free_slots))
            batch_id = None
            if n > 0:
                got_pages = pages[:n]
                slots = [self._free_slots.popleft() for _ in range(n)]
                assert bool((self._slot_of_page[got_pages] < 0).all()), "page staged twice"
                self._slot_of_page[got_pages] = torch.tensor(slots, dtype=torch.int64)
                batch = _Batch(got_pages, slots, list(node_ids))
                batch_id = self._next_batch_id
                self._next_batch_id += 1
                self._batches[batch_id] = batch
                for s in slots:
                    self._batch_of_slot[s] = batch
                used = self.num_slots - len(self._free_slots)
                self.counters.peak_slots_used = max(self.counters.peak_slots_used, used)
            self.counters.staged_bytes += n * self.page_bytes
            self.counters.bypass_bytes += (len(pages) - n) * self.page_bytes
            split = self._split(host_indices, device_indices)
        return split, batch_id

    def note_backup_submitted(self, batch_id: Optional[int], finish_event) -> None:
        if batch_id is None:
            return
        with self._cv:
            batch = self._batches.get(batch_id)
            if batch is not None:
                batch.event = finish_event
            self._cv.notify_all()

    def split_load(self, host_indices: torch.Tensor, device_indices: torch.Tensor):
        """Split a load by page location; returns (split, load seq)."""
        host_indices = host_indices.to(torch.int64)
        with self._cv:
            seq = self._loads.begin()
            split = self._split(host_indices, device_indices)
        per_token = self.pool.size_per_token
        self.counters.load_from_buffer_bytes += split.staged_host.numel() * per_token
        self.counters.load_from_cmmh_bytes += split.home_host.numel() * per_token
        return split, seq

    def note_load_submitted(self, seq: int, finish_event) -> None:
        with self._cv:
            self._loads.attach(seq, finish_event)

    def on_free(self, indices: Optional[torch.Tensor]) -> None:
        """The host pool freed these token slots (None: all); drop their staged copies."""
        if indices is None:
            pages = torch.nonzero(self._slot_of_page >= 0).flatten()
        else:
            pages = torch.unique(indices.to(torch.int64) // self.page_size)
        with self._cv:
            plist = pages.tolist()
            self._cv.wait_for(lambda: self._flushing_page not in plist)
            slots = self._slot_of_page[pages]
            staged = slots >= 0
            if not bool(staged.any()):
                return
            for slot in slots[staged].tolist():
                self._retire_locked(slot)
            self.counters.dropped_bytes += int(staged.sum()) * self.page_bytes
            self._slot_of_page[pages[staged]] = -1

    def staged_mask(self, pages: torch.Tensor) -> torch.Tensor:
        with self._cv:
            return self._slot_of_page[pages] >= 0

    def occupancy(self) -> float:
        with self._cv:
            return 1.0 - len(self._free_slots) / self.num_slots

    # ---- slots ----

    def _retire_locked(self, slot: int) -> None:
        batch = self._batch_of_slot.pop(slot, None)
        self._retired.append((slot, self._loads.next_seq, batch))

    def _reclaim_locked(self) -> None:
        if not self._retired:
            return
        oldest = self._loads.oldest_unfinished()
        keep = []
        for slot, seq, batch in self._retired:
            # A slot is reusable once no load begun before its retirement can
            # still read it and its backup copy (if any) has landed.
            backup_done = batch is None or (batch.event is not None and batch.event.query())
            if seq < oldest and backup_done:
                self._free_slots.append(slot)
            else:
                keep.append((slot, seq, batch))
        self._retired = keep

    # ---- flusher thread ----

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._flusher is not None:
            self._flusher.join(timeout=5)

    def _pick_batch_locked(self) -> Optional[int]:
        ready = []
        for bid, b in self._batches.items():
            if not b.pages:
                continue
            if b.event is None or not b.event.query():
                continue
            ready.append(bid)
        if not ready:
            return None
        if self.flush_priority is None:
            return min(ready)
        # Latest predicted resume first; ties by age.
        return max(ready, key=lambda bid: (self.flush_priority(self._batches[bid].node_ids), -bid))

    def _forced_locked(self) -> bool:
        return 1.0 - len(self._free_slots) / self.num_slots >= _FORCE_FLUSH_OCCUPANCY

    def _rate_wait(self) -> None:
        if self.flush_rate <= 0:
            return
        now = time.monotonic()
        start = max(now, self._next_flush_time)
        if start > now:
            time.sleep(start - now)
        self._next_flush_time = start + self.page_bytes / self.flush_rate

    def _flush_loop(self) -> None:
        while True:
            with self._cv:
                if self._stop:
                    return
                self._reclaim_locked()
                bid = self._pick_batch_locked()
                forced = self._forced_locked()
                # Drop batches whose pages are all gone.
                for empty in [k for k, b in self._batches.items() if not b.pages]:
                    del self._batches[empty]
            if bid is None or (not forced and self.is_reading()):
                time.sleep(_IDLE_SLEEP_S)
                continue
            self._flush_batch(bid)

    def _next_valid_locked(self, batch: _Batch) -> Optional[tuple]:
        """Pop entries until one whose page still holds this batch's slot."""
        while batch.pages:
            page, slot = batch.pages.pop(0), batch.slots.pop(0)
            if self._is_current_locked(batch, page, slot):
                return page, slot
        return None

    def _is_current_locked(self, batch: _Batch, page: int, slot: int) -> bool:
        # Freed pages lose their slot; a reused slot belongs to another batch.
        return int(self._slot_of_page[page]) == slot and self._batch_of_slot.get(slot) is batch

    def _flush_batch(self, bid: int) -> None:
        while True:
            with self._cv:
                batch = self._batches.get(bid)
                if batch is None or self._stop:
                    return
                entry = self._next_valid_locked(batch)
                if entry is None:
                    return
                forced = self._forced_locked()
            page, slot = entry
            if not forced and self.is_reading():
                with self._cv:
                    batch.pages.insert(0, page)
                    batch.slots.insert(0, slot)
                return
            self._rate_wait()
            with self._cv:
                if not self._is_current_locked(batch, page, slot):
                    continue
                self._flushing_page = page
            self._copy_page(page, slot)
            with self._cv:
                self._flushing_page = -1
                self._slot_of_page[page] = -1
                self._retire_locked(slot)
                self.counters.flushed_bytes += self.page_bytes
                if forced:
                    self.counters.forced_flush_bytes += self.page_bytes
                self._cv.notify_all()

    def _copy_page(self, page: int, slot: int) -> None:
        for half in range(2):
            dst = self.pool.kv_buffer[half, page]
            src = self.staging[half, slot]
            touch_ahead.copy_nt(dst.data_ptr(), src.data_ptr(), dst.numel() * dst.element_size())

    def flush_all_for_test(self) -> None:
        """Flush every ready page now, ignoring the cap and in-flight reads."""
        rate, self.flush_rate = self.flush_rate, 0.0
        reading, self.is_reading = self.is_reading, lambda: False
        try:
            while True:
                with self._cv:
                    bid = self._pick_batch_locked()
                if bid is None:
                    return
                self._flush_batch(bid)
        finally:
            self.flush_rate, self.is_reading = rate, reading
