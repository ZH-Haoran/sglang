"""Warm paused sessions' KV into the CMM-H device cache before they resume.

A client hint marks a session paused on a tool call; a predictor turns the
tool into an expected resume time. Paused sessions are warmed earliest
deadline first, each starting ``bytes / warm_rate + lead_extra`` before its
predicted resume, while the bytes warmed but not yet consumed stay within a
budget (the share of the device cache warming may occupy). A session whose
request arrives, or whose tool reports done, while still unwarmed is warmed
at once. All methods run on the scheduler thread except ``flush_priority``.
"""

from __future__ import annotations

import enum
import json
import logging
import math
import threading
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Set

import msgspec
import torch

logger = logging.getLogger(__name__)

# Arbitrary; how often a warm session re-checks for newly evicted pages.
_TOPUP_INTERVAL_S = 0.5


class Predictor:
    """Seconds from pause to resume, or None when unknown."""

    name = "reactive"

    def predict(self, tool_type: Optional[str], expected_resume_s: Optional[float]) -> Optional[float]:
        return None


class OraclePredictor(Predictor):
    name = "oracle"

    def predict(self, tool_type, expected_resume_s):
        return expected_resume_s


class QuantilePredictor(Predictor):
    """A per-tool-type quantile (e.g. p50 from TraceLab), ``_default`` otherwise."""

    name = "quantile"

    def __init__(self, table: Dict[str, float]):
        self.table = dict(table)

    @classmethod
    def from_file(cls, path: str) -> "QuantilePredictor":
        with open(path) as f:
            data = json.load(f)
        return cls({k: float(v) for k, v in data.get("p50_s", data).items()})

    def predict(self, tool_type, expected_resume_s):
        if tool_type is not None and tool_type in self.table:
            return self.table[tool_type]
        return self.table.get("_default")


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
    warms_scheduled: int = 0
    warms_urgent: int = 0
    warm_bytes: int = 0
    warm_done_before_resume: int = 0
    resumed_while_warming: int = 0
    resumed_unwarmed: int = 0
    expired_bytes: int = 0
    budget_blocked: int = 0


class _Session:
    __slots__ = (
        "sid",
        "state",
        "leaf",
        "t_pause",
        "t_resume",
        "tool_type",
        "handles",
        "warmed_pages",
        "warmed_bytes",
        "node_ids",
        "est_bytes",
        "last_topup",
        "expired",
    )

    def __init__(self, sid: str):
        self.sid = sid
        self.state = State.ACTIVE
        self.leaf: Optional[int] = None
        self.t_pause = 0.0
        self.t_resume: Optional[float] = None
        self.tool_type: Optional[str] = None
        self.handles: List[int] = []
        self.warmed_pages: Set[int] = set()
        self.warmed_bytes = 0
        self.node_ids: List[int] = []
        self.est_bytes = 0
        self.last_topup = 0.0
        self.expired = False


class WarmHooks(NamedTuple):
    """Effects the scheduler needs, injected so the logic runs without a device."""

    collect: Callable[[int], Collected]  # leaf node id -> what to warm
    start: Callable[[torch.Tensor], int]  # pages -> touch handle
    is_done: Callable[[int], bool]
    release: Callable[[int], None]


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
        self.counters = WarmCounters()
        self._sessions: Dict[str, _Session] = {}
        self._outstanding = 0  # bytes warmed (or warming) and not yet consumed
        self._flush_keys: Dict[int, float] = {}
        self._flush_lock = threading.Lock()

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
            s.expired = False
            pred = self.predictor.predict(tool_type, expected_resume_s)
            s.t_resume = None if pred is None else now + max(0.0, pred)
            c = self._collect(s)
            s.node_ids, s.est_bytes = c.node_ids, c.total_bytes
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
            elif s.state is State.WARM:
                if s.t_resume is not None and now > s.t_resume + self.expire_s:
                    # Mispredicted: stop holding budget for data that may be evicted by now.
                    self.counters.expired_bytes += s.warmed_bytes
                    self._release_budget(s)
                    s.state = State.PAUSED
                    s.expired = True
                elif now - s.last_topup >= _TOPUP_INTERVAL_S:
                    self._warm(s, urgent=False, topup=True)
        self._schedule(now)

    def _schedule(self, now: float) -> None:
        due = [
            s
            for s in self._sessions.values()
            if s.state is State.PAUSED and s.t_resume is not None and not s.expired
        ]
        due.sort(key=lambda s: s.t_resume)
        for s in due:
            lead = s.est_bytes / self.warm_rate + self.lead_extra_s if self.warm_rate > 0 else self.lead_extra_s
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

    def _warm(self, s: _Session, *, urgent: bool, topup: bool = False) -> bool:
        """Start warming what ``s`` lacks; False when the budget does not allow it."""
        c = self._collect(s)
        s.last_topup = self.clock()
        new_pages = [p for p in c.pages.tolist() if p not in s.warmed_pages]
        if not new_pages:
            if not topup:
                s.state = State.WARM
            return True
        nbytes = len(new_pages) * self.page_bytes
        # Urgent warms (the session is resuming) ignore the budget, and a
        # session larger than the whole budget may still warm alone.
        if not urgent and self._outstanding > 0 and self._outstanding + nbytes > self.budget_bytes:
            return False
        handle = self.hooks.start(torch.tensor(new_pages, dtype=torch.int64))
        s.warmed_pages.update(new_pages)
        s.warmed_bytes += nbytes
        self._outstanding += nbytes
        s.handles.append(handle)
        s.state = State.WARMING
        self.counters.warm_bytes += nbytes
        if urgent:
            self.counters.warms_urgent += 1
        elif not topup:
            self.counters.warms_scheduled += 1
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
