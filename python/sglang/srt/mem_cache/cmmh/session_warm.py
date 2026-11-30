"""Warm paused sessions' KV into the CMM-H device cache before they resume.

A client hint marks a session paused on a tool call; a predictor turns the
tool into an expected resume time. A paused session becomes eligible for
warming when its pages are evicted from the GPU (the tree cache reports
evictions; pages still on the GPU or in the DDR write buffer need no warm).
Eligible sessions are warmed earliest deadline first, each starting
``bytes / warm_rate + lead_extra`` before its predicted resume, while the
bytes warmed but not yet consumed stay within a budget (the share of the
device cache warming may occupy). A session still paused past its predicted
resume is re-predicted from the next quantile of its tool's gap distribution
(p50 -> p75 -> p90 -> p99); past the last one plus ``expire`` it is given up.
A session whose request arrives, or whose tool reports done, while still
unwarmed is warmed at once. All methods run on the scheduler thread except
``flush_priority`` and ``on_device_evicted``.
"""

from __future__ import annotations

import enum
import json
import logging
import math
import threading
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Set

import msgspec
import torch

logger = logging.getLogger(__name__)

# Arbitrary; the shortest gap between two scans of paused sessions after evictions (each scan walks every
# paused session's radix path on the scheduler thread, so it is rate-limited).
_RESCAN_INTERVAL_S = 0.5


class Predictor:
    """Seconds from pause to resume, as successive guesses; empty when unknown."""

    name = "reactive"

    def predict_levels(self, tool_type: Optional[str], expected_resume_s: Optional[float]) -> List[float]:
        return []


class OraclePredictor(Predictor):
    name = "oracle"

    def predict_levels(self, tool_type, expected_resume_s):
        return [] if expected_resume_s is None else [expected_resume_s]


class QuantilePredictor(Predictor):
    """Per-tool-type quantiles of the gap (e.g. p50, p75, p90, p99 from TraceLab), ``_default`` otherwise."""

    name = "quantile"

    def __init__(self, table: Dict[str, Sequence[float]]):
        self.table = {k: sorted(float(x) for x in v) for k, v in table.items()}

    @classmethod
    def from_file(cls, path: str) -> "QuantilePredictor":
        with open(path) as f:
            data = json.load(f)
        if "q_s" in data:
            return cls(data["q_s"])
        # A p50-only table: one level.
        return cls({k: [v] for k, v in data.get("p50_s", data).items()})

    def predict_levels(self, tool_type, expected_resume_s):
        if tool_type is not None and tool_type in self.table:
            return list(self.table[tool_type])
        return list(self.table.get("_default", []))


def make_predictor(name: str, quantile_table: Optional[str]) -> Predictor:
    if name == "oracle":
        return OraclePredictor()
    if name == "quantile":
        if not quantile_table:
            raise ValueError("--cmmh-warm-predictor quantile needs --cmmh-warm-quantile-table.")
        return QuantilePredictor.from_file(quantile_table)
    if name == "reactive":
        return Predictor()
    raise ValueError(f"unknown warm predictor {name!r}")


class State(enum.Enum):
    ACTIVE = "active"  # last turn running or finished without a pause hint
    PAUSED = "paused"
    WARMING = "warming"
    WARM = "warm"
    RESUMING = "resuming"


class Collected(NamedTuple):
    """What a session would need from CMM-H if it resumed now."""

    pages: torch.Tensor  # host pages evicted from the GPU and not in DDR
    node_ids: List[int]  # the session's radix path, leaf to root
    total_bytes: int  # KV bytes of the whole path, wherever it is


class WarmCounters(msgspec.Struct, kw_only=True):
    hints: int = 0
    pauses: int = 0
    warms_scheduled: int = 0  # first warm of a prediction level, started by the scheduler
    warm_topups: int = 0  # pages evicted after a warm started, warmed by the scheduler
    warms_urgent: int = 0
    warm_bytes: int = 0
    warm_done_before_resume: int = 0
    resumed_while_warming: int = 0
    resumed_unwarmed: int = 0
    expired_bytes: int = 0  # warmed bytes released because the resume was overdue
    budget_blocked: int = 0
    evict_scans: int = 0
    repredicts: int = 0
    gave_up: int = 0


class _Session:
    __slots__ = (
        "sid",
        "state",
        "leaf",
        "t_pause",
        "levels",
        "level",
        "t_resume",
        "tool_type",
        "handles",
        "warmed_pages",
        "warmed_bytes",
        "pending_pages",
        "node_ids",
        "given_up",
    )

    def __init__(self, sid: str):
        self.sid = sid
        self.state = State.ACTIVE
        self.leaf: Optional[int] = None
        self.t_pause = 0.0
        self.levels: List[float] = []
        self.level = 0
        self.t_resume: Optional[float] = None
        self.tool_type: Optional[str] = None
        self.handles: List[int] = []
        self.warmed_pages: Set[int] = set()
        self.warmed_bytes = 0
        self.pending_pages = 0  # evicted, not in DDR, not yet warmed (as of the last scan)
        self.node_ids: List[int] = []
        self.given_up = False


class WarmHooks(NamedTuple):
    """Effects the scheduler needs, injected so the logic runs without a device."""

    collect: Callable[[int], Collected]  # leaf node id -> what to warm
    start: Callable[[torch.Tensor], int]  # pages -> touch handle
    is_done: Callable[[int], bool]
    release: Callable[[int], None]


_PAUSED_STATES = (State.PAUSED, State.WARMING, State.WARM)


class SessionWarmScheduler:
    def __init__(
        self,
        *,
        predictor: Predictor,
        budget_bytes: int,
        page_bytes: int,
        warm_rate_bytes_per_s: float,
        lead_extra_s: float,
        expire_s: float,
        hooks: WarmHooks,
        clock: Callable[[], float] = time.monotonic,
        max_sessions: int = 100000,
        rescan_interval_s: float = _RESCAN_INTERVAL_S,
    ):
        self.predictor = predictor
        self.budget_bytes = budget_bytes
        self.page_bytes = page_bytes
        self.warm_rate = warm_rate_bytes_per_s
        self.lead_extra_s = lead_extra_s
        self.expire_s = expire_s
        self.hooks = hooks
        self.clock = clock
        self.max_sessions = max_sessions
        self.rescan_interval_s = rescan_interval_s
        self.counters = WarmCounters()
        self._sessions: Dict[str, _Session] = {}
        self._outstanding = 0  # bytes warmed (or warming) and not yet consumed
        self._flush_keys: Dict[int, float] = {}
        self._flush_lock = threading.Lock()
        self._evicted = False  # set from the tree cache's eviction path
        self._last_scan = -math.inf

    # ---- events ----

    def _get(self, sid: str) -> _Session:
        s = self._sessions.get(sid)
        if s is None:
            if len(self._sessions) >= self.max_sessions:
                oldest = min(self._sessions.values(), key=lambda x: x.t_pause)
                self._drop(oldest)
            s = self._sessions[sid] = _Session(sid)
        else:
            self._sessions[sid] = self._sessions.pop(sid)
        return s

    def _drop(self, s: _Session) -> None:
        self._release_budget(s)
        self._sessions.pop(s.sid, None)

    def on_request_finished(self, sid: str, leaf: Optional[int]) -> None:
        s = self._get(sid)
        if s.state is not State.ACTIVE and s.state is not State.RESUMING:
            # A finish with no arrival seen (e.g. a request that bypassed us).
            self._release_budget(s)
        s.state = State.ACTIVE
        s.leaf = leaf

    def on_request_arrival(self, sid: str) -> None:
        s = self._sessions.get(sid)
        if s is None or s.state is State.ACTIVE or s.state is State.RESUMING:
            return
        if s.state is State.PAUSED:
            self.counters.resumed_unwarmed += 1
            self._warm(s, urgent=True)
        elif s.state is State.WARMING:
            self.counters.resumed_while_warming += 1
        self._release_budget(s)
        s.state = State.RESUMING

    def on_device_evicted(self) -> None:
        """The tree cache evicted KV from the GPU; paused sessions may now have pages to warm."""
        self._evicted = True

    def on_hint(
        self,
        sid: str,
        event: str,
        tool_type: Optional[str] = None,
        expected_resume_s: Optional[float] = None,
    ) -> None:
        self.counters.hints += 1
        s = self._get(sid)
        now = self.clock()
        if event == "pause":
            self.counters.pauses += 1
            self._release_budget(s)
            s.state = State.PAUSED
            s.t_pause = now
            s.tool_type = tool_type
            s.given_up = False
            s.levels = [max(0.0, x) for x in self.predictor.predict_levels(tool_type, expected_resume_s)]
            s.level = 0
            s.t_resume = now + s.levels[0] if s.levels else None
            self._refresh(s)
            self._publish_flush_key(s)
        elif event == "tool_done":
            if s.state is State.PAUSED:
                self._warm(s, urgent=True)
        else:
            raise ValueError(f"unknown session hint event {event!r}")

    # ---- periodic ----

    def tick(self) -> None:
        now = self.clock()
        for s in list(self._sessions.values()):
            if s.state is State.WARMING and all(self.hooks.is_done(h) for h in s.handles):
                for h in s.handles:
                    self.hooks.release(h)
                s.handles = []
                s.state = State.WARM
                self.counters.warm_done_before_resume += 1
        if self._evicted and now - self._last_scan >= self.rescan_interval_s:
            self._evicted = False
            self._last_scan = now
            self.counters.evict_scans += 1
            for s in self._sessions.values():
                if self._schedulable(s):
                    self._refresh(s)
        for s in list(self._sessions.values()):
            if self._schedulable(s):
                self._check_overdue(s, now)
        self._schedule(now)

    def _schedulable(self, s: _Session) -> bool:
        return s.state in _PAUSED_STATES and s.t_resume is not None and not s.given_up

    def _check_overdue(self, s: _Session, now: float) -> None:
        last = s.level >= len(s.levels) - 1
        if now <= s.t_resume + (self.expire_s if last else self.lead_extra_s):
            return
        # Mispredicted: stop holding budget for data that may be evicted by now.
        self.counters.expired_bytes += s.warmed_bytes
        self._release_budget(s)
        s.state = State.PAUSED
        if last:
            s.given_up = True
            self.counters.gave_up += 1
            return
        s.level += 1
        s.t_resume = s.t_pause + s.levels[s.level]
        self.counters.repredicts += 1
        self._refresh(s)
        self._publish_flush_key(s)

    def _schedule(self, now: float) -> None:
        due = [s for s in self._sessions.values() if self._schedulable(s) and s.pending_pages > 0]
        due.sort(key=lambda s: s.t_resume)
        for s in due:
            nbytes = s.pending_pages * self.page_bytes
            lead = nbytes / self.warm_rate + self.lead_extra_s if self.warm_rate > 0 else self.lead_extra_s
            if now < s.t_resume - lead:
                break  # EDF: later deadlines start even later
            if not self._warm(s, urgent=False):
                self.counters.budget_blocked += 1
                break

    # ---- warming ----

    def _collect(self, s: _Session) -> Collected:
        if s.leaf is None:
            return Collected(torch.zeros(0, dtype=torch.int64), [], 0)
        return self.hooks.collect(s.leaf)

    def _refresh(self, s: _Session) -> None:
        """Re-reads which of the session's pages are evicted and still unwarmed."""
        c = self._collect(s)
        if c.node_ids:
            s.node_ids = c.node_ids
        s.pending_pages = sum(1 for p in c.pages.tolist() if p not in s.warmed_pages)

    def _warm(self, s: _Session, *, urgent: bool) -> bool:
        """Start warming what ``s`` lacks; False when the budget does not allow it."""
        c = self._collect(s)
        new_pages = [p for p in c.pages.tolist() if p not in s.warmed_pages]
        s.pending_pages = 0
        if not new_pages:
            return True
        nbytes = len(new_pages) * self.page_bytes
        # Urgent warms (the session is resuming) ignore the budget, and a
        # session larger than the whole budget may still warm alone.
        if not urgent and self._outstanding > 0 and self._outstanding + nbytes > self.budget_bytes:
            s.pending_pages = len(new_pages)
            return False
        handle = self.hooks.start(torch.tensor(new_pages, dtype=torch.int64))
        first = s.state is State.PAUSED
        s.warmed_pages.update(new_pages)
        s.warmed_bytes += nbytes
        self._outstanding += nbytes
        s.handles.append(handle)
        s.state = State.WARMING
        self.counters.warm_bytes += nbytes
        if urgent:
            self.counters.warms_urgent += 1
        elif first:
            self.counters.warms_scheduled += 1
        else:
            self.counters.warm_topups += 1
        return True

    def _release_budget(self, s: _Session) -> None:
        self._outstanding -= s.warmed_bytes
        s.warmed_bytes = 0
        s.warmed_pages = set()
        for h in s.handles:
            self.hooks.release(h)
        s.handles = []

    @property
    def outstanding_bytes(self) -> int:
        return self._outstanding

    # ---- flush ordering (any thread) ----

    def _publish_flush_key(self, s: _Session) -> None:
        key = math.inf if s.t_resume is None else s.t_resume
        with self._flush_lock:
            for nid in s.node_ids:
                self._flush_keys[nid] = key

    def flush_priority(self, node_ids: List[int]) -> float:
        """Larger flushes first: the latest predicted resume among the batch's nodes."""
        with self._flush_lock:
            keys = [self._flush_keys.get(n, math.inf) for n in node_ids]
        return max(keys) if keys else math.inf

    def session_states(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for s in self._sessions.values():
            out[s.state.value] = out.get(s.state.value, 0) + 1
        return out
