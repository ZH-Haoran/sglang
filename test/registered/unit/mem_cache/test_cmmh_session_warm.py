import math
import unittest

import torch

from sglang.srt.mem_cache.cmmh.session_warm import (
    Collected,
    OraclePredictor,
    Predictor,
    QuantilePredictor,
    SessionWarmScheduler,
    State,
    WarmHooks,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_BYTES = 1 << 20


class _World:
    """Fake tree + touch pool: each leaf maps to its evicted pages."""

    def __init__(self, predictor=None, budget_pages=100, rate_pages_per_s=10.0, lead_extra=1.0):
        self.now = 0.0
        self.evicted = {}  # leaf -> list of pages not on GPU
        self.started = []  # pages tensors passed to start
        self.done = {}
        self.sched = SessionWarmScheduler(
            predictor=predictor or OraclePredictor(),
            budget_bytes=budget_pages * PAGE_BYTES,
            page_bytes=PAGE_BYTES,
            warm_rate_bytes_per_s=rate_pages_per_s * PAGE_BYTES,
            lead_extra_s=lead_extra,
            expire_s=5.0,
            hooks=WarmHooks(
                collect=self.collect,
                start=self.start,
                is_done=lambda h: self.done[h],
                release=lambda h: None,
            ),
            clock=lambda: self.now,
        )

    def collect(self, leaf):
        pages = self.evicted.get(leaf, [])
        return Collected(torch.tensor(pages, dtype=torch.int64), [leaf], 20 * PAGE_BYTES)

    def start(self, pages):
        self.started.append(pages.tolist())
        h = len(self.started)
        self.done[h] = False
        return h

    def finish_all(self):
        for h in self.done:
            self.done[h] = True

    def pause(self, sid, leaf, resume_in, pages):
        self.sched.on_request_finished(sid, leaf)
        self.evicted[leaf] = pages
        self.sched.on_hint(sid, "pause", tool_type="Bash", expected_resume_s=resume_in)

    def state(self, sid):
        return self.sched._sessions[sid].state


class TestSessionWarm(CustomTestCase):
    def test_warm_starts_one_lead_time_before_the_predicted_resume(self):
        # lead = est_bytes / rate + extra = 20 pages / 10 pages/s + 1 s = 3 s.
        w = _World()
        w.pause("a", leaf=1, resume_in=10.0, pages=[1, 2])
        w.now = 6.9
        w.sched.tick()
        self.assertEqual(w.started, [])
        w.now = 7.0
        w.sched.tick()
        self.assertEqual(w.started, [[1, 2]])
        self.assertEqual(w.state("a"), State.WARMING)
        w.finish_all()
        w.sched.tick()
        self.assertEqual(w.state("a"), State.WARM)

    def test_earliest_deadline_first_within_the_budget(self):
        # Both are due; the budget holds one, and it goes to the earlier resume.
        w = _World(budget_pages=3)
        w.pause("late", leaf=1, resume_in=6.0, pages=[1, 2])
        w.pause("early", leaf=2, resume_in=5.0, pages=[3, 4])
        w.now = 4.0
        w.sched.tick()
        self.assertEqual(w.started, [[3, 4]])
        self.assertEqual(w.sched.counters.budget_blocked, 1)
        # Consuming the early session frees the budget for the late one.
        w.sched.on_request_arrival("early")
        w.sched.tick()
        self.assertEqual(w.started, [[3, 4], [1, 2]])

    def test_arrival_of_an_unwarmed_session_warms_it_at_once_over_budget(self):
        w = _World(budget_pages=1)
        w.pause("big", leaf=1, resume_in=100.0, pages=[1])
        w.now = 99.0
        w.sched.tick()  # takes the whole budget
        w.pause("b", leaf=2, resume_in=None, pages=[5, 6])
        w.sched.on_request_arrival("b")
        self.assertEqual(w.started[-1], [5, 6])
        self.assertEqual(w.sched.counters.resumed_unwarmed, 1)
        self.assertEqual(w.state("b"), State.RESUMING)

    def test_reactive_never_warms_on_its_own(self):
        w = _World(predictor=Predictor())
        w.pause("a", leaf=1, resume_in=1.0, pages=[1])
        w.now = 1000.0
        w.sched.tick()
        self.assertEqual(w.started, [])
        w.sched.on_hint("a", "tool_done")
        self.assertEqual(w.started, [[1]])

    def test_budget_is_returned_on_resume_and_on_expiry(self):
        w = _World()
        w.pause("a", leaf=1, resume_in=3.0, pages=[1, 2, 3])
        w.pause("b", leaf=2, resume_in=3.0, pages=[4])
        w.sched.tick()
        w.finish_all()
        w.sched.tick()
        self.assertEqual(w.sched.outstanding_bytes, 4 * PAGE_BYTES)
        w.sched.on_request_arrival("a")
        self.assertEqual(w.sched.outstanding_bytes, PAGE_BYTES)
        # b never resumes; past t_resume + expire it stops holding budget.
        w.now = 3.0 + 5.0 + 0.1
        w.sched.tick()
        self.assertEqual(w.sched.outstanding_bytes, 0)
        self.assertEqual(w.state("b"), State.PAUSED)
        w.sched.tick()
        self.assertEqual(len(w.started), 2, "an expired session must not re-warm")

    def test_warm_session_tops_up_pages_evicted_after_its_warm(self):
        # At warm time the session may still be on the GPU; later evictions
        # must be warmed too or the resume reads them cold.
        w = _World()
        w.pause("a", leaf=1, resume_in=100.0, pages=[])
        w.now = 97.0
        w.sched.tick()
        self.assertEqual(w.state("a"), State.WARM)
        w.evicted[1] = [7, 8]
        w.now = 97.6
        w.sched.tick()
        self.assertEqual(w.started, [[7, 8]])
        w.finish_all()
        w.now = 98.2
        w.sched.tick()
        w.sched.tick()
        self.assertEqual(w.started, [[7, 8]], "already-warmed pages are not re-touched")

    def test_flush_priority_prefers_the_latest_resume_and_unknowns(self):
        w = _World()
        w.pause("soon", leaf=1, resume_in=2.0, pages=[])
        w.pause("later", leaf=2, resume_in=50.0, pages=[])
        self.assertGreater(w.sched.flush_priority([2]), w.sched.flush_priority([1]))
        self.assertEqual(w.sched.flush_priority([99]), math.inf)


class TestPredictors(CustomTestCase):
    def test_quantile_falls_back_to_default(self):
        p = QuantilePredictor({"Bash": 2.0, "_default": 7.0})
        self.assertEqual(p.predict("Bash", 99.0), 2.0)
        self.assertEqual(p.predict("Read", None), 7.0)
        self.assertEqual(p.predict(None, None), 7.0)


if __name__ == "__main__":
    unittest.main()
