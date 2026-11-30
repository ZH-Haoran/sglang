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

    def evict(self, leaf, pages):
        self.evicted[leaf] = pages
        self.sched.on_device_evicted()

    def state(self, sid):
        return self.sched._sessions[sid].state


class TestSessionWarm(CustomTestCase):
    def test_warm_starts_one_lead_time_before_the_predicted_resume(self):
        # lead = pending bytes / rate + extra = 2 pages / 10 pages/s + 1 s = 1.2 s.
        w = _World()
        w.pause("a", leaf=1, resume_in=10.0, pages=[1, 2])
        w.now = 8.7
        w.sched.tick()
        self.assertEqual(w.started, [])
        w.now = 8.8
        w.sched.tick()
        self.assertEqual(w.started, [[1, 2]])
        self.assertEqual(w.state("a"), State.WARMING)
        w.finish_all()
        w.sched.tick()
        self.assertEqual(w.state("a"), State.WARM)

    def test_pause_then_evict_later_warms_before_the_resume(self):
        # The KV is on the GPU at pause time; it is evicted mid-gap. The eviction must make the session
        # warm-eligible so the resume finds it warm.
        w = _World()
        w.pause("a", leaf=1, resume_in=10.0, pages=[])
        w.now = 9.5
        w.sched.tick()
        self.assertEqual(w.started, [], "nothing evicted yet, nothing to warm")
        self.assertEqual(w.state("a"), State.PAUSED)
        w.now = 9.6
        w.evict(1, [7, 8])
        w.sched.tick()  # due: 10 - 1.2 < 9.6
        self.assertEqual(w.started, [[7, 8]])
        w.finish_all()
        w.now = 9.7
        w.sched.tick()
        self.assertEqual(w.state("a"), State.WARM)
        w.now = 10.0
        w.sched.on_request_arrival("a")
        self.assertEqual(w.sched.counters.resumed_unwarmed, 0)
        self.assertEqual(w.sched.counters.warm_done_before_resume, 1)
        self.assertEqual(w.sched.counters.warms_scheduled, 1)

    def test_eviction_after_the_predicted_warm_time_warms_at_once(self):
        # A short tool gap: the warm was due before the eviction, so it starts as soon as the eviction is seen.
        w = _World()
        w.pause("a", leaf=1, resume_in=0.5, pages=[])
        w.now = 0.4
        w.sched.tick()
        self.assertEqual(w.started, [])
        w.now = 1.0
        w.evict(1, [3])
        w.sched.tick()
        self.assertEqual(w.started, [[3]])

    def test_evictions_are_only_scanned_when_reported_and_rate_limited(self):
        w = _World()
        w.pause("a", leaf=1, resume_in=0.0, pages=[])
        w.evicted[1] = [3]  # evicted, but not reported
        w.now = 1.0
        w.sched.tick()
        self.assertEqual(w.started, [])
        w.sched.on_device_evicted()
        w.sched.tick()
        self.assertEqual(w.started, [[3]])
        self.assertEqual(w.sched.counters.evict_scans, 1)
        w.evict(1, [3, 4])
        w.now = 1.4  # within the rescan interval (0.5 s)
        w.sched.tick()
        self.assertEqual(w.sched.counters.evict_scans, 1)
        w.now = 1.6
        w.sched.tick()
        self.assertEqual(w.sched.counters.evict_scans, 2)
        self.assertEqual(w.started, [[3], [4]], "only pages not yet warmed are touched")
        self.assertEqual(w.sched.counters.warm_topups, 1)

    def test_pages_in_the_ddr_buffer_or_on_gpu_are_not_warmed(self):
        # collect() already leaves out pages on the GPU and in the DDR buffer; an empty collect is no warm.
        w = _World()
        w.pause("a", leaf=1, resume_in=1.0, pages=[])
        w.now = 5.0
        w.sched.on_device_evicted()
        w.sched.tick()
        self.assertEqual(w.started, [])
        self.assertEqual(w.state("a"), State.PAUSED)

    def test_earliest_deadline_first_within_the_budget(self):
        # Both are due; the budget holds one, and it goes to the earlier resume.
        w = _World(budget_pages=3)
        w.pause("late", leaf=1, resume_in=6.0, pages=[1, 2])
        w.pause("early", leaf=2, resume_in=5.0, pages=[3, 4])
        w.now = 4.9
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
        w.evict(1, [1])
        w.sched.tick()
        self.assertEqual(w.started, [])
        w.sched.on_hint("a", "tool_done")
        self.assertEqual(w.started, [[1]])

    def test_oracle_gives_up_after_expire_and_returns_the_budget(self):
        w = _World()
        w.pause("a", leaf=1, resume_in=3.0, pages=[1, 2, 3])
        w.pause("b", leaf=2, resume_in=3.0, pages=[4])
        w.now = 2.0
        w.sched.tick()
        w.finish_all()
        w.sched.tick()
        self.assertEqual(w.sched.outstanding_bytes, 4 * PAGE_BYTES)
        w.sched.on_request_arrival("a")
        self.assertEqual(w.sched.outstanding_bytes, PAGE_BYTES)
        # b never resumes; past t_resume + expire it is given up.
        w.now = 3.0 + 5.0 + 0.1
        w.sched.tick()
        self.assertEqual(w.sched.outstanding_bytes, 0)
        self.assertEqual(w.state("b"), State.PAUSED)
        self.assertEqual(w.sched.counters.gave_up, 1)
        w.evict(2, [4, 9])
        w.sched.tick()
        self.assertEqual(len(w.started), 2, "a given-up session must not re-warm")

    def test_overdue_quantile_session_is_re_predicted_up_to_p99(self):
        # Levels 1, 2, 4, 8 s; overdue after t_resume + lead_extra (1 s), the last after t_resume + expire (5 s).
        w = _World(predictor=QuantilePredictor({"Bash": [1.0, 2.0, 4.0, 8.0], "_default": [1.0]}))
        w.pause("a", leaf=1, resume_in=None, pages=[5])
        w.sched.tick()  # due at once (1 - 1.1 < 0)
        self.assertEqual(w.started, [[5]])
        w.finish_all()
        w.now = 2.1  # p50 overdue -> p75 (t_resume 2): budget released, re-warmed for the new deadline
        w.sched.tick()
        self.assertEqual(w.sched.counters.repredicts, 1)
        self.assertEqual(w.started, [[5], [5]])
        w.finish_all()
        w.now = 3.1  # -> p90 (4); due at 4 - 1.1 = 2.9
        w.sched.tick()
        self.assertEqual(w.sched.counters.repredicts, 2)
        self.assertEqual(len(w.started), 3)
        w.finish_all()
        w.now = 5.1  # -> p99 (8); due at 6.9
        w.sched.tick()
        self.assertEqual(w.sched.counters.repredicts, 3)
        self.assertEqual(len(w.started), 3)
        w.now = 6.9
        w.sched.tick()
        self.assertEqual(len(w.started), 4)
        w.finish_all()
        w.now = 13.0
        w.sched.tick()
        self.assertEqual(w.sched.counters.gave_up, 0)
        w.now = 13.1
        w.sched.tick()
        self.assertEqual(w.sched.counters.gave_up, 1)
        self.assertEqual(w.sched.outstanding_bytes, 0)

    def test_flush_priority_prefers_the_latest_resume_and_unknowns(self):
        w = _World()
        w.pause("soon", leaf=1, resume_in=2.0, pages=[])
        w.pause("later", leaf=2, resume_in=50.0, pages=[])
        self.assertGreater(w.sched.flush_priority([2]), w.sched.flush_priority([1]))
        self.assertEqual(w.sched.flush_priority([99]), math.inf)


class TestPredictors(CustomTestCase):
    def test_quantile_falls_back_to_default(self):
        p = QuantilePredictor({"Bash": [2.0, 3.0], "_default": [7.0]})
        self.assertEqual(p.predict_levels("Bash", 99.0), [2.0, 3.0])
        self.assertEqual(p.predict_levels("Read", None), [7.0])
        self.assertEqual(p.predict_levels(None, None), [7.0])

    def test_quantile_table_formats(self):
        import json
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"q_s": {"Bash": [3.0, 1.0, 2.0]}, "p50_s": {"Bash": 1.0}}, f)
            f.flush()
            self.assertEqual(QuantilePredictor.from_file(f.name).predict_levels("Bash", None), [1.0, 2.0, 3.0])
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"p50_s": {"Bash": 1.5}}, f)
            f.flush()
            self.assertEqual(QuantilePredictor.from_file(f.name).predict_levels("Bash", None), [1.5])

    def test_oracle_and_reactive(self):
        self.assertEqual(OraclePredictor().predict_levels("Bash", 4.0), [4.0])
        self.assertEqual(OraclePredictor().predict_levels("Bash", None), [])
        self.assertEqual(Predictor().predict_levels("Bash", 4.0), [])


if __name__ == "__main__":
    unittest.main()
