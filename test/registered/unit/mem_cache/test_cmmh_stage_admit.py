"""CPU-only tests of stage before admit (mem_cache/cmmh/stage_admit.py): holding and release, staging order and
limits, pin release on every exit. The tree, the touch pool and the clock are fakes.

Runs without torch too (the module has no device dependency):
  python3 test/registered/unit/mem_cache/test_cmmh_stage_admit.py
"""

import collections
import importlib.util
import os
import sys
import unittest

try:
    from sglang.srt.mem_cache.cmmh.stage_admit import AdmissionStager, StageConfig, StageHooks
    from sglang.test.ci.ci_register import register_cpu_ci
    from sglang.test.test_utils import CustomTestCase

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except ImportError:  # no torch here: load the module by path
    _path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../../../python/sglang/srt/mem_cache/cmmh/stage_admit.py",
    )
    _spec = importlib.util.spec_from_file_location("stage_admit", _path)
    _mod = sys.modules["stage_admit"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    AdmissionStager, StageConfig, StageHooks = _mod.AdmissionStager, _mod.StageConfig, _mod.StageHooks
    CustomTestCase = unittest.TestCase

PAGE = 1 << 20


class Req:
    def __init__(self, rid):
        self.rid = rid

    def __repr__(self):
        return self.rid


class World:
    """Fake radix tree (node -> cold pages), host pins, touch jobs and clock."""

    def __init__(self, **cfg):
        cfg.setdefault("min_bytes", 2 * PAGE)
        cfg.setdefault("max_inflight", 2)
        cfg.setdefault("budget_bytes", 100 * PAGE)
        cfg.setdefault("max_hold_s", 3.0)
        cfg.setdefault("lookahead", 8)
        self.now = 0.0
        self.node_of = {}  # rid -> node the match lands on
        self.cold = {}  # node -> cold host pages on its path
        self.pins = collections.Counter()
        self.jobs = {}  # handle -> pages
        self.done = set()
        self.cancelled = set()
        self.released = set()
        self.match_calls = collections.Counter()
        self.stager = AdmissionStager(
            config=StageConfig(**cfg),
            page_bytes=PAGE,
            hooks=StageHooks(
                match=self.match,
                collect=lambda node: list(self.cold.get(node, [])),
                pin=self.pin,
                unpin=self.unpin,
                start=self.start,
                is_done=lambda h: h in self.done,
                cancel=self.cancelled.add,
                release=self.released.add,
                busy_s=lambda h: 0.5 if h in self.done else 0.1,
            ),
            clock=lambda: self.now,
        )

    def req(self, rid, node, pages):
        self.node_of[rid] = node
        self.cold[node] = list(pages)
        return Req(rid)

    def match(self, req):
        self.match_calls[req.rid] += 1
        node = self.node_of.get(req.rid)
        return node if self.cold.get(node) else None

    def pin(self, node):
        self.pins[node] += 1
        return ("tok", node)

    def unpin(self, node, tok):
        assert tok == ("tok", node)
        assert self.pins[node] > 0, f"unpin of unpinned node {node}"
        self.pins[node] -= 1

    def start(self, pages):
        h = len(self.jobs) + 1
        self.jobs[h] = list(pages)
        return h

    def finish(self, *handles):
        self.done.update(handles or self.jobs)

    def started_pages(self):
        return list(self.jobs.values())

    def admission_round(self, queue, *, batch_cap=None):
        """The scheduler's loop as far as the stager sees it; admitted requests leave ``queue``."""
        st = self.stager
        st.begin_round(queue)
        admitted = []
        for req in queue:
            if batch_cap is not None and len(admitted) >= batch_cap:
                break
            if st.hold_before_match(req):
                continue
            self.match_calls[req.rid] += 1  # the scheduler's own match
            node = self.node_of.get(req.rid)
            if st.hold_after_match(req, node if self.cold.get(node) else None):
                continue
            admitted.append(req)
        st.on_admitted(admitted)
        for r in admitted:
            queue.remove(r)
        return admitted

    def total_pins(self):
        return sum(self.pins.values())


class TestStageOrderAndLimits(CustomTestCase):
    def test_lookahead_stages_head_first_within_inflight_limit(self):
        w = World(max_inflight=2)
        q = [w.req(f"r{i}", 10 + i, [100 * i + k for k in range(4)]) for i in range(4)]
        w.stager.begin_round(q)
        self.assertEqual(w.started_pages(), [[0, 1, 2, 3], [100, 101, 102, 103]])
        self.assertEqual(w.stager.inflight, 2)
        # All four in the window are matched (once) and pinned; two wait for a slot.
        self.assertEqual(dict(w.pins), {10: 1, 11: 1, 12: 1, 13: 1})
        w.finish(1)
        w.stager.begin_round(q)
        self.assertEqual(w.started_pages()[2], [200, 201, 202, 203])
        w.stager.begin_round(q)
        self.assertEqual(sum(w.match_calls.values()), 4)  # look-ahead matches each request once

    def test_budget_bounds_staged_but_not_admitted_bytes(self):
        w = World(max_inflight=4, budget_bytes=6 * PAGE)
        q = [w.req(f"r{i}", 10 + i, [100 * i + k for k in range(4)]) for i in range(3)]
        w.stager.begin_round(q)
        self.assertEqual(len(w.jobs), 1)  # r1 would exceed the budget
        w.finish()
        w.stager.begin_round(q)
        self.assertEqual(len(w.jobs), 1)  # finished but not admitted: still counts
        self.assertEqual(w.stager.outstanding_bytes, 4 * PAGE)
        head = q[0]
        self.assertEqual(w.admission_round(q, batch_cap=1), [head])
        self.assertEqual(len(w.jobs), 2)  # admission freed the budget; r1 starts at once
        self.assertGreaterEqual(w.stager.counters.budget_blocked, 1)

    def test_one_request_larger_than_the_budget_still_stages_alone(self):
        w = World(budget_bytes=2 * PAGE)
        q = [w.req("big", 1, range(10)), w.req("next", 2, [50, 51])]
        w.stager.begin_round(q)
        self.assertEqual(w.started_pages(), [list(range(10))])

    def test_order_is_strict_a_blocked_head_blocks_smaller_followers(self):
        w = World(max_inflight=4, budget_bytes=8 * PAGE)
        q = [w.req("a", 1, range(6)), w.req("b", 2, range(10, 16)), w.req("c", 3, [20, 21])]
        w.stager.begin_round(q)
        self.assertEqual(len(w.jobs), 1)  # b does not fit; c, although it would, waits behind b

    def test_below_min_is_neither_pinned_nor_held(self):
        w = World(min_bytes=4 * PAGE)
        q = [w.req("small", 1, [1, 2, 3])]
        w.stager.begin_round(q)
        self.assertEqual(w.total_pins(), 0)
        small = q[0]
        self.assertEqual(w.admission_round(q), [small])
        self.assertEqual(w.jobs, {})
        self.assertEqual(w.stager.counters.below_min, 1)

    def test_resume_touch_beats_staging_beats_warming(self):
        try:
            from sglang.srt.mem_cache.cmmh import touch_ahead
        except ImportError:
            self.skipTest("touch_ahead needs torch")
        self.assertGreater(touch_ahead.PRIORITY_RESUME, touch_ahead.PRIORITY_STAGE)
        self.assertGreater(touch_ahead.PRIORITY_STAGE, touch_ahead.PRIORITY_WARM)


class TestHoldAndRelease(CustomTestCase):
    def test_staging_request_is_skipped_and_the_ones_behind_it_are_admitted(self):
        w = World()
        big = w.req("big", 1, range(8))
        gpu_hit = w.req("gpu_hit", 2, [])  # nothing on host to stage
        small = w.req("small", 3, [30])  # below min
        q = [big, gpu_hit, small]
        self.assertEqual(w.admission_round(q), [gpu_hit, small])
        self.assertEqual(q, [big])
        self.assertEqual(w.stager.counters.held_reqs, 1)

    def test_held_request_is_not_matched_again(self):
        w = World()
        q = [w.req("big", 1, range(8))]
        for _ in range(5):
            w.now += 0.1
            self.assertEqual(w.admission_round(q), [])
        self.assertEqual(w.match_calls["big"], 1)  # the look-ahead match only

    def test_admitted_once_staged(self):
        w = World()
        q = [w.req("big", 1, range(8))]
        self.assertEqual(w.admission_round(q), [])
        w.now = 1.0
        w.finish()
        self.assertEqual(len(w.admission_round(q)), 1)
        c = w.stager.counters
        self.assertEqual((c.admitted_staged, c.timeouts, c.jobs, c.jobs_done), (1, 0, 1, 1))
        self.assertEqual(c.hold_s, 1.0)
        self.assertEqual(w.total_pins(), 0)
        self.assertEqual(w.stager.outstanding_bytes, 0)
        self.assertIn(1, w.released)
        self.assertEqual(c.busy_s, 0.5)

    def test_timeout_admits_on_the_existing_path(self):
        w = World(max_hold_s=3.0)
        q = [w.req("big", 1, range(8))]
        self.assertEqual(w.admission_round(q), [])
        w.now = 2.9
        self.assertEqual(w.admission_round(q), [])
        w.now = 3.0
        self.assertEqual(len(w.admission_round(q)), 1)
        c = w.stager.counters
        self.assertEqual((c.timeouts, c.admitted_staging, c.jobs_cancelled), (1, 1, 1))
        self.assertIn(1, w.cancelled)
        self.assertIn(1, w.released)
        self.assertEqual(w.total_pins(), 0)
        self.assertEqual(c.max_hold_s, 3.0)

    def test_timeout_without_a_slot_admits_unstarted_and_frees_nothing_it_never_took(self):
        w = World(max_inflight=1, max_hold_s=1.0)
        a, b = w.req("a", 1, range(4)), w.req("b", 2, range(10, 14))
        q = [a, b]
        self.assertEqual(w.admission_round(q), [])  # a staging, b waiting for the slot: both held
        w.now = 1.0
        self.assertEqual(w.admission_round(q), [a, b])
        c = w.stager.counters
        self.assertEqual((c.timeouts, c.admitted_staging, c.admitted_unstarted), (2, 1, 1))
        self.assertEqual(len(w.jobs), 1)
        self.assertEqual(w.total_pins(), 0)
        self.assertEqual(w.stager.outstanding_bytes, 0)

    def test_timed_out_request_does_not_take_a_staging_slot(self):
        w = World(max_inflight=1, max_hold_s=1.0)
        a, b = w.req("a", 1, range(4)), w.req("b", 2, range(10, 14))
        q = [a, b]
        w.admission_round(q, batch_cap=0)  # look-ahead only: a starts
        w.now = 0.5
        w.admission_round(q)  # a and b held from t = 0.5
        w.now = 1.0
        q.append(w.req("c", 3, range(20, 24)))
        w.now = 1.5
        w.finish(1)
        # b's hold has expired: it will be admitted unstaged at its next gate visit, so the free slot goes to c.
        self.assertEqual(w.admission_round(q, batch_cap=1), [a])
        self.assertEqual(w.started_pages()[1:], [[20, 21, 22, 23]])

    def test_request_first_seen_at_the_gate_is_staged_there(self):
        w = World(lookahead=0)
        q = [w.req("big", 1, range(8))]
        self.assertEqual(w.admission_round(q), [])
        self.assertEqual(w.stager.counters.gate_stages, 1)
        self.assertEqual(w.started_pages(), [list(range(8))])  # started in the same round
        w.finish()
        self.assertEqual(len(w.admission_round(q)), 1)
        self.assertEqual(w.stager.counters.admitted_staged, 1)
        self.assertEqual(w.total_pins(), 0)

    def test_pages_evicted_after_staging_are_topped_up(self):
        w = World()
        q = [w.req("big", 1, range(4))]
        w.admission_round(q)
        w.finish()
        w.cold[1] = list(range(8))  # four more pages left the GPU meanwhile
        self.assertEqual(w.admission_round(q), [])
        self.assertEqual(w.started_pages(), [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(w.stager.counters.topups, 1)
        w.finish()
        self.assertEqual(len(w.admission_round(q)), 1)
        self.assertEqual(w.stager.counters.admitted_staged, 1)

    def test_few_new_pages_after_staging_do_not_hold(self):
        w = World(min_bytes=3 * PAGE)
        q = [w.req("big", 1, range(4))]
        w.admission_round(q)
        w.finish()
        w.cold[1] = list(range(6))
        self.assertEqual(len(w.admission_round(q)), 1)


class TestPinRelease(CustomTestCase):
    def test_abort_while_staging_cancels_and_unpins(self):
        w = World()
        q = [w.req("big", 1, range(8))]
        w.admission_round(q)
        self.assertEqual(w.pins[1], 1)
        q.clear()  # aborted / waiting timeout: gone from the queue
        w.stager.begin_round(q)
        self.assertEqual(w.total_pins(), 0)
        self.assertIn(1, w.cancelled)
        self.assertIn(1, w.released)
        self.assertEqual(w.stager.counters.exits, 1)
        self.assertEqual(w.stager.outstanding_bytes, 0)
        self.assertEqual(w.stager.inflight, 0)

    def test_abort_of_a_request_waiting_for_a_slot_unpins(self):
        w = World(max_inflight=1)
        q = [w.req("a", 1, range(4)), w.req("b", 2, range(10, 14))]
        w.stager.begin_round(q)
        self.assertEqual(w.pins[2], 1)
        q.pop()
        w.stager.begin_round(q)
        self.assertEqual(w.pins[2], 0)
        self.assertEqual(w.pins[1], 1)

    def test_changed_match_moves_the_pin(self):
        w = World()
        r = w.req("r", 1, range(4))
        q = [r]
        w.admission_round(q)
        w.finish()
        w.node_of["r"] = 2  # the gate's match lands elsewhere (e.g. the path changed)
        w.cold[2] = list(range(4)) + list(range(50, 54))
        self.assertEqual(w.admission_round(q), [])  # four new pages: held for a top-up
        self.assertEqual((w.pins[1], w.pins[2]), (0, 1))
        self.assertEqual(w.stager.counters.changed_matches, 1)
        w.finish()
        w.admission_round(q)
        self.assertEqual(w.total_pins(), 0)

    def test_request_rejected_after_the_gate_keeps_its_pin_until_admitted(self):
        w = World()
        q = [w.req("big", 1, range(4))]
        w.admission_round(q)
        w.finish()
        st = w.stager
        st.begin_round(q)
        self.assertFalse(st.hold_before_match(q[0]))
        self.assertFalse(st.hold_after_match(q[0], 1))
        st.on_admitted([])  # add_one_req rejected it (no tokens): it stays queued
        self.assertEqual(w.pins[1], 1)
        st.begin_round(q)
        self.assertEqual(w.pins[1], 1)
        st.on_admitted(q)
        self.assertEqual(w.pins[1], 0)

    def test_reset_releases_everything(self):
        w = World(max_inflight=1)
        q = [w.req(f"r{i}", i, range(10 * i, 10 * i + 4)) for i in range(1, 4)]
        w.admission_round(q)
        w.stager.reset()
        self.assertEqual(w.total_pins(), 0)
        self.assertEqual(w.stager.outstanding_bytes, 0)
        self.assertEqual(w.stager.stats()["tracked"], 0)

    def test_tracked_requests_are_capped(self):
        w = World(lookahead=0, max_tracked=2, max_inflight=1)
        q = [w.req(f"r{i}", i, range(10 * i, 10 * i + 4)) for i in range(1, 5)]
        tail = q[2:]
        self.assertEqual(w.admission_round(q), tail)
        self.assertEqual(w.total_pins(), 2)
        self.assertEqual(w.stager.counters.tracked_full, 2)

    def test_no_pin_leaks_over_a_mixed_run(self):
        w = World(max_inflight=2, budget_bytes=12 * PAGE, max_hold_s=2.0)
        q = []
        for step in range(60):
            w.now = step * 0.25
            if step % 3 == 0:
                i = step // 3
                q.append(w.req(f"r{i}", i, range(100 * i, 100 * i + (i % 5) * 2)))
            if step % 7 == 3 and q:
                q.pop()  # an abort
            if step % 2 == 0:
                w.finish(*[h for h in w.jobs if h % 3 != 0])
            w.admission_round(q, batch_cap=1 + step % 3)
            st = w.stager
            pinned = {n for n, k in w.pins.items() if k}
            self.assertEqual(len(pinned), st.stats()["pinned"])
            self.assertLessEqual(st.inflight, 2)
        q.clear()
        w.stager.begin_round(q)
        self.assertEqual(w.total_pins(), 0)
        self.assertEqual(w.stager.outstanding_bytes, 0)
        self.assertEqual(w.stager.inflight, 0)
        self.assertEqual(set(w.jobs), w.released)


if __name__ == "__main__":
    unittest.main()
