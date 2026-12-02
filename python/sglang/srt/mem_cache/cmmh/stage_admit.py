"""Stage before admit: pull a queued request's CMM-H KV pages into the device DRAM cache, then admit it.

A request that resumes a session usually waits in the queue before it is admitted. The stager uses that wait: it
touches the request's KV host pages that are evicted from the GPU and not in the DDR write buffer, so the device
pulls them from NAND into its DRAM cache, and the H2D copy at admission reads them at in-cache speed instead of the
GPU waiting on NAND inside the prefill batch (docs/04-stage-before-admit.md).

Per scheduler round (``begin_round``, before the admission loop):
  * requests that left the queue without being admitted (abort, waiting timeout, ...) are released;
  * finished staging jobs are reaped;
  * each request that enters the look-ahead window (the first ``lookahead`` queued requests) is matched once; one
    with at least ``min_bytes`` to stage is pinned and queued for staging;
  * staging jobs start in queue (admission) order, at most ``max_inflight`` at a time, while the bytes staged but
    not yet admitted stay within ``budget_bytes`` (one job may exceed it alone). Order is strict: a request blocked
    by the limits blocks the ones behind it, so the head of the queue becomes ready first.

At the gate (inside the admission loop):
  * ``hold_before_match``: a request whose pages are still waiting for or in staging is skipped (held), and the
    scheduler moves on to the requests behind it: no head-of-line blocking. No match is done for a held request.
  * ``hold_after_match``: after the scheduler's own prefix match, the request's cold pages are collected again
    (cheap: one radix path walk). At least ``min_bytes`` not yet staged (a request the look-ahead never saw, or
    pages evicted from the GPU after staging started) are staged and the request is held; otherwise it is admitted.
  * a request is held for at most ``max_hold_s`` in total (from its first hold); then it is admitted on the
    existing load path, and pages staged so far stay hot.

Pins: a tracked request pins the host copy of its matched radix node (the same host lock an in-flight load takes),
so staged pages cannot leave the host pool before admission. Every exit releases it: admission (``on_admitted``),
leaving the queue (the sweep in ``begin_round``), a changed match (re-pinned), ``reset``.

Touch priority: resume-load touches > staging > predictive warming (``touch_ahead.PRIORITY_*``). Staging reads are
not loads in flight, so they do not hold the write-buffer flush gate.

The logic has no device dependency: the tree, the touch pool and the clock are injected (``StageHooks``). All
methods run on the scheduler thread.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set

# Arbitrary: the most requests pinned for staging at once (look-ahead window plus requests held at the gate).
MAX_TRACKED = 64


@dataclasses.dataclass(frozen=True)
class StageConfig:
    min_bytes: int = 128 << 20  # ~4K tokens at 32 KiB/token
    max_inflight: int = 2
    budget_bytes: int = 24 << 30
    max_hold_s: float = 3.0
    lookahead: int = 8
    max_tracked: int = MAX_TRACKED


@dataclasses.dataclass
class StageCounters:
    lookahead_matches: int = 0  # look-ahead matches (once per request entering the window)
    below_min: int = 0  # look-ahead matches with less than min_bytes to stage
    jobs: int = 0  # staging touch jobs started (first job of a request)
    topups: int = 0  # further jobs for a request whose pages changed after staging began
    stage_bytes: int = 0  # bytes submitted to staging jobs
    jobs_done: int = 0
    jobs_cancelled: int = 0  # still running at exit
    busy_s: float = 0.0  # sum over jobs of first touch -> last touch
    budget_blocked: int = 0  # rounds in which the head staging candidate did not fit the budget
    gate_stages: int = 0  # staging first decided at the gate (request not seen by the look-ahead)
    changed_matches: int = 0  # gate match landed on another node than the staged one
    tracked_full: int = 0  # gate holds skipped because max_tracked requests were already pinned
    held_reqs: int = 0  # requests held at least once
    hold_s: float = 0.0  # total time from first hold to exit, over held requests
    max_hold_s: float = 0.0
    timeouts: int = 0  # held for max_hold_s, then admitted on the existing path
    admitted_staged: int = 0  # admitted with every staging job done
    admitted_staging: int = 0  # admitted with a staging job still running (after a timeout)
    admitted_unstarted: int = 0  # admitted with pages never submitted (after a timeout)
    exits: int = 0  # tracked requests that left the queue without being admitted


class StageHooks(NamedTuple):
    """Effects the stager needs, injected so the logic runs without a device."""

    match: Callable[[Any], Optional[int]]  # queued req -> deepest matched node with host pages, or None
    collect: Callable[[int], Sequence[int]]  # node id -> host pages on its path, evicted from GPU and not in DDR
    pin: Callable[[int], Any]  # node id -> token for unpin (host lock on the node)
    unpin: Callable[[int, Any], None]
    start: Callable[[List[int]], int]  # pages -> touch handle
    is_done: Callable[[int], bool]
    cancel: Callable[[int], None]  # drop unclaimed ranges of a running job
    release: Callable[[int], None]
    busy_s: Callable[[int], float]  # seconds a job spent touching (read before release)


class _Entry:
    __slots__ = ("rid", "node", "pin", "pages", "pending", "handles", "staged_bytes", "t_hold", "timed_out",
                 "has_work", "from_lookahead")

    def __init__(self, rid: str):
        self.rid = rid
        self.node: Optional[int] = None  # pinned node (None: nothing pinned)
        self.pin: Any = None
        self.pages: Set[int] = set()  # every page submitted or pending
        self.pending: List[int] = []  # pages waiting for a staging slot
        self.handles: List[int] = []  # running jobs
        self.staged_bytes = 0  # bytes submitted (counted against the budget)
        self.t_hold: Optional[float] = None
        self.timed_out = False
        self.has_work = False  # had at least min_bytes to stage at some point
        self.from_lookahead = False

    @property
    def staged(self) -> bool:
        return self.has_work and not self.pending and not self.handles


class AdmissionStager:
    def __init__(
        self,
        *,
        config: StageConfig,
        page_bytes: int,
        hooks: StageHooks,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.page_bytes = page_bytes
        self.hooks = hooks
        self.clock = clock
        self.counters = StageCounters()
        self._entries: Dict[str, _Entry] = {}
        self._running: Set[str] = set()
        self._outstanding = 0  # bytes submitted for requests not yet admitted
        self._pos: Dict[str, int] = {}  # queue position of each waiting request, as of begin_round

    # ---- scheduler round ----

    def begin_round(self, waiting_queue: Sequence[Any]) -> None:
        pos: Dict[str, int] = {}
        for i, req in enumerate(waiting_queue):
            pos.setdefault(req.rid, i)
        self._pos = pos
        for rid in [r for r in self._entries if r not in pos]:
            e = self._entries.pop(rid)
            if e.has_work:
                self.counters.exits += 1
            self._drop(e)
        self._reap()
        for req in waiting_queue[: self.config.lookahead]:
            if req.rid not in self._entries:
                self._lookahead_match(req)
        self._pump(pos)

    def _lookahead_match(self, req) -> None:
        e = self._entries[req.rid] = _Entry(req.rid)
        e.from_lookahead = True
        self.counters.lookahead_matches += 1
        node = self.hooks.match(req)
        if node is None:
            return
        pages = list(self.hooks.collect(node))
        if len(pages) * self.page_bytes < self.config.min_bytes:
            self.counters.below_min += 1
            return
        if self._num_pinned() >= self.config.max_tracked:
            self.counters.tracked_full += 1
            del self._entries[req.rid]  # matched again when a slot frees up
            return
        self._add_pages(e, node, pages)

    def _pump(self, pos: Dict[str, int]) -> None:
        # A request held past max_hold_s is admitted on the existing path at its next gate visit: no slot for it.
        now = self.clock()
        waiting = [e for e in self._entries.values() if e.pending and not self._expired(e, now)]
        waiting.sort(key=lambda e: pos.get(e.rid, math.inf))
        for e in waiting:
            if not self._try_start(e):
                break

    def _try_start(self, e: _Entry) -> bool:
        if len(self._running) >= self.config.max_inflight:
            return False
        nbytes = len(e.pending) * self.page_bytes
        if self._outstanding > 0 and self._outstanding + nbytes > self.config.budget_bytes:
            self.counters.budget_blocked += 1
            return False
        first = e.staged_bytes == 0
        e.handles.append(self.hooks.start(e.pending))
        e.pending = []
        e.staged_bytes += nbytes
        self._outstanding += nbytes
        self._running.add(e.rid)
        self.counters.stage_bytes += nbytes
        if first:
            self.counters.jobs += 1
        else:
            self.counters.topups += 1
        return True

    def _reap(self) -> None:
        for rid in list(self._running):
            self._reap_entry(self._entries[rid])

    def _reap_entry(self, e: _Entry) -> None:
        if not e.handles or not all(self.hooks.is_done(h) for h in e.handles):
            return
        for h in e.handles:
            self.counters.busy_s += self.hooks.busy_s(h)
            self.counters.jobs_done += 1
            self.hooks.release(h)
        e.handles = []
        self._running.discard(e.rid)

    # ---- gate ----

    def hold_before_match(self, req) -> bool:
        """True: skip ``req`` this round (its pages are still staging); no match is needed."""
        e = self._entries.get(req.rid)
        if e is None or not e.has_work or e.timed_out:
            return False
        self._reap_entry(e)
        if e.staged:
            return False
        return self._hold(e)

    def hold_after_match(self, req, node: Optional[int]) -> bool:
        """After the scheduler's match (``node``: its deepest node with host pages, None if none).

        True: skip ``req`` this round; the caller undoes what the match allocated for it.
        """
        e = self._entries.get(req.rid)
        if (e is not None and e.timed_out) or node is None:
            return False
        pages = self.hooks.collect(node)
        known = e.pages if e is not None else ()
        new = [p for p in pages if p not in known]
        if len(new) * self.page_bytes < self.config.min_bytes:
            return False
        if e is None or not e.has_work:
            if self._num_pinned() >= self.config.max_tracked:
                self.counters.tracked_full += 1
                return False
            if e is None:
                e = self._entries[req.rid] = _Entry(req.rid)
            self.counters.gate_stages += 1
        self._add_pages(e, node, new)
        held = self._hold(e)
        self._pump(self._pos)
        return held

    def _add_pages(self, e: _Entry, node: int, pages: List[int]) -> None:
        if e.node != node:
            if e.node is not None:
                self.counters.changed_matches += 1
                self.hooks.unpin(e.node, e.pin)
            e.node, e.pin = node, self.hooks.pin(node)
        e.has_work = True
        e.pages.update(pages)
        e.pending.extend(pages)

    def _expired(self, e: _Entry, now: float) -> bool:
        return e.timed_out or (e.t_hold is not None and now - e.t_hold >= self.config.max_hold_s)

    def _hold(self, e: _Entry) -> bool:
        now = self.clock()
        if e.t_hold is None:
            e.t_hold = now
            self.counters.held_reqs += 1
        if now - e.t_hold >= self.config.max_hold_s:
            e.timed_out = True
            self.counters.timeouts += 1
            return False
        return True

    def on_admitted(self, reqs: Sequence[Any]) -> None:
        """Requests the scheduler admitted this round (after their loads were submitted)."""
        for req in reqs:
            e = self._entries.pop(req.rid, None)
            if e is None:
                continue
            if e.has_work:
                self._reap_entry(e)
                if e.handles:
                    self.counters.admitted_staging += 1
                elif e.pending:
                    self.counters.admitted_unstarted += 1
                else:
                    self.counters.admitted_staged += 1
            self._drop(e)
        self._pump(self._pos)

    # ---- exits ----

    def _drop(self, e: _Entry) -> None:
        if e.t_hold is not None:
            dt = self.clock() - e.t_hold
            self.counters.hold_s += dt
            self.counters.max_hold_s = max(self.counters.max_hold_s, dt)
        for h in e.handles:
            if not self.hooks.is_done(h):
                self.hooks.cancel(h)
                self.counters.jobs_cancelled += 1
            else:
                self.counters.jobs_done += 1
            self.counters.busy_s += self.hooks.busy_s(h)
            self.hooks.release(h)
        e.handles = []
        self._running.discard(e.rid)
        self._outstanding -= e.staged_bytes
        e.staged_bytes = 0
        if e.node is not None:
            self.hooks.unpin(e.node, e.pin)
            e.node, e.pin = None, None

    def reset(self, *, unpin: bool = True) -> None:
        """Release everything (e.g. before the tree is cleared; ``unpin=False`` if it already was)."""
        for e in list(self._entries.values()):
            if not unpin:
                e.node = None
            self._drop(e)
        self._entries.clear()

    # ---- introspection ----

    def _num_pinned(self) -> int:
        return sum(1 for e in self._entries.values() if e.node is not None)

    @property
    def outstanding_bytes(self) -> int:
        return self._outstanding

    @property
    def inflight(self) -> int:
        return len(self._running)

    def is_tracked(self, rid: str) -> bool:
        return rid in self._entries

    def stats(self) -> dict:
        out = dataclasses.asdict(self.counters)
        out["busy_s"] = round(out["busy_s"], 3)
        out["hold_s"] = round(out["hold_s"], 3)
        out["max_hold_s"] = round(out["max_hold_s"], 3)
        out["inflight"] = len(self._running)
        out["outstanding_bytes"] = self._outstanding
        out["tracked"] = len(self._entries)
        out["pinned"] = self._num_pinned()
        return out
