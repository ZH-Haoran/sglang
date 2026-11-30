import time
import unittest

import torch

from sglang.srt.mem_cache.cmmh.write_buffer import KVWriteBuffer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

PAGE, LAYERS, HEADS, DIM = 4, 2, 2, 8
NUM_PAGES = 16


class _Event:
    def __init__(self, done: bool = True):
        self.done = done

    def query(self) -> bool:
        return self.done


class _Pool:
    """The fields of an MHA page_first_direct host pool the buffer reads."""

    def __init__(self):
        self.layout = "page_first_direct"
        self.page_size = PAGE
        self.page_num = NUM_PAGES
        self.dtype = torch.float32
        self.pin_memory = False
        self.kv_buffer = torch.zeros(2, NUM_PAGES, LAYERS, PAGE, HEADS, DIM)
        self.size_per_token = 2 * LAYERS * HEADS * DIM * 4


def _tokens(pages):
    return torch.cat([torch.arange(p * PAGE, (p + 1) * PAGE) for p in pages])


class _Fixture:
    def __init__(self, slots: int, *, rate: float = 0.0, start_flusher: bool = False, reading=None):
        self.pool = _Pool()
        self.reading = reading if reading is not None else [False]
        page_bytes = PAGE * self.pool.size_per_token
        self.buf = KVWriteBuffer(
            kv_host_pool=self.pool,
            capacity_bytes=slots * page_bytes,
            flush_rate_bytes_per_s=rate,
            numa_node=None,
            is_reading=lambda: self.reading[0],
            start_flusher=start_flusher,
            staging=torch.zeros(2, slots, LAYERS, PAGE, HEADS, DIM),
        )

    def backup(self, pages, value: float, event=None):
        """Stage a backup and play the D2H copy by writing ``value``."""
        host = _tokens(pages)
        split, bid = self.buf.stage_backup(host, host.clone(), node_ids=[1])
        for slot in torch.unique(split.staged_host // PAGE).tolist():
            self.buf.staging[:, slot] = value
        for page in torch.unique(split.home_host // PAGE).tolist():
            self.pool.kv_buffer[:, page] = value
        self.buf.note_backup_submitted(bid, event or _Event())
        return split


class TestWriteBuffer(CustomTestCase):
    def test_flush_moves_staged_pages_home_and_loads_follow(self):
        f = _Fixture(slots=8)
        f.backup([3, 5], 7.0)
        split, _ = f.buf.split_load(_tokens([3, 5]), _tokens([3, 5]))
        self.assertEqual(split.staged_host.numel(), 2 * PAGE)
        self.assertEqual(split.home_host.numel(), 0)
        self.assertEqual(float(f.pool.kv_buffer[:, 3].max()), 0.0)

        f.buf.flush_all_for_test()
        self.assertTrue(bool((f.pool.kv_buffer[:, [3, 5]] == 7.0).all()))
        split, _ = f.buf.split_load(_tokens([3, 5]), _tokens([3, 5]))
        self.assertEqual(split.home_host.numel(), 2 * PAGE)
        self.assertEqual(f.buf.counters.flushed_bytes, 2 * f.buf.page_bytes)

    def test_staged_token_indices_address_the_slot_rows(self):
        f = _Fixture(slots=8)
        host = torch.tensor([9 * PAGE + 1, 9 * PAGE + 3])
        split, _ = f.buf.stage_backup(host, torch.tensor([100, 101]), node_ids=[])
        self.assertEqual((split.staged_host % PAGE).tolist(), [1, 3])
        self.assertEqual(split.staged_device.tolist(), [100, 101])

    def test_full_buffer_writes_through_to_the_pool(self):
        f = _Fixture(slots=2)
        split = f.backup([0, 1, 2], 1.0)
        self.assertEqual(split.staged_host.numel(), 2 * PAGE)
        self.assertEqual(split.home_host.numel(), PAGE)
        self.assertEqual(f.buf.counters.bypass_bytes, f.buf.page_bytes)

    def test_freed_pages_are_dropped_not_flushed(self):
        # A page the tree freed may be reallocated; flushing its old data
        # would overwrite whatever lands there next.
        f = _Fixture(slots=8)
        f.backup([4], 2.0)
        f.buf.on_free(_tokens([4]))
        f.buf.flush_all_for_test()
        self.assertEqual(float(f.pool.kv_buffer[:, 4].abs().max()), 0.0)
        self.assertEqual(f.buf.counters.dropped_bytes, f.buf.page_bytes)
        self.assertEqual(f.buf.counters.flushed_bytes, 0)

    def test_pool_clear_drops_every_staged_page(self):
        # flush_cache clears the host pool without per-slot frees; pages it
        # hands out again must not still map to old slots.
        f = _Fixture(slots=4)
        f.backup([1, 2], 1.0)
        f.buf.on_free(None)
        split = f.backup([1, 2], 2.0)
        self.assertEqual(split.staged_host.numel(), 2 * PAGE)
        self.assertEqual(f.buf.counters.dropped_bytes, 2 * f.buf.page_bytes)

    def test_restaged_slot_is_not_flushed_by_its_old_batch(self):
        f = _Fixture(slots=1)
        f.backup([4], 2.0)
        f.buf.on_free(_tokens([4]))
        # The slot comes back once nothing can read it; page 4 restages in it
        # with a copy that has not landed yet.
        f.backup([4], 3.0, event=_Event(done=False))
        f.buf.flush_all_for_test()
        self.assertEqual(float(f.pool.kv_buffer[:, 4].abs().max()), 0.0)

    def test_slot_is_reused_only_after_loads_reading_it_finish(self):
        f = _Fixture(slots=1)
        f.backup([1], 1.0)
        _, seq = f.buf.split_load(_tokens([1]), _tokens([1]))
        load_done = _Event(done=False)
        f.buf.note_load_submitted(seq, load_done)
        f.buf.flush_all_for_test()
        split = f.backup([2], 5.0)
        self.assertEqual(split.staged_host.numel(), 0, "slot reused under a live load")
        load_done.done = True
        split = f.backup([3], 6.0)
        self.assertEqual(split.staged_host.numel(), PAGE)

    def test_unfinished_backup_is_not_flushed(self):
        f = _Fixture(slots=4)
        ev = _Event(done=False)
        f.backup([6], 4.0, event=ev)
        f.buf.flush_all_for_test()
        self.assertEqual(f.buf.counters.flushed_bytes, 0)
        ev.done = True
        f.buf.flush_all_for_test()
        self.assertEqual(f.buf.counters.flushed_bytes, f.buf.page_bytes)

    def test_flush_priority_picks_the_latest_resume_first(self):
        f = _Fixture(slots=8)
        f.buf.flush_priority = lambda node_ids: {10: 5.0, 20: 50.0}[node_ids[0]]
        for page, node in [(0, 10), (1, 20)]:
            host = _tokens([page])
            _, bid = f.buf.stage_backup(host, host.clone(), node_ids=[node])
            f.buf.note_backup_submitted(bid, _Event())
        with f.buf._cv:
            bid = f.buf._pick_batch_locked()
        self.assertEqual(f.buf._batches[bid].node_ids, [20])


class TestFlusherThread(CustomTestCase):
    def _wait(self, pred, timeout=5.0):
        t0 = time.monotonic()
        while not pred():
            if time.monotonic() - t0 > timeout:
                return False
            time.sleep(0.005)
        return True

    def test_flusher_pauses_while_a_load_is_reading(self):
        reading = [True]
        f = _Fixture(slots=8, start_flusher=True, reading=reading)
        try:
            f.backup([2], 1.0)
            time.sleep(0.1)
            self.assertEqual(f.buf.counters.flushed_bytes, 0)
            reading[0] = False
            self.assertTrue(self._wait(lambda: f.buf.counters.flushed_bytes > 0))
        finally:
            f.buf.stop()

    def test_nearly_full_buffer_flushes_even_while_reading(self):
        reading = [True]
        f = _Fixture(slots=10, start_flusher=True, reading=reading)
        try:
            f.backup(list(range(9)), 1.0)
            self.assertTrue(self._wait(lambda: f.buf.counters.forced_flush_bytes > 0))
        finally:
            f.buf.stop()

    def test_flush_rate_is_capped(self):
        page_bytes = PAGE * _Pool().size_per_token
        rate = 20 * page_bytes  # 20 pages/s
        f = _Fixture(slots=8, rate=rate, start_flusher=True)
        try:
            t0 = time.monotonic()
            f.backup(list(range(6)), 1.0)
            self.assertTrue(self._wait(lambda: f.buf.counters.flushed_bytes == 6 * page_bytes))
            self.assertGreaterEqual(time.monotonic() - t0, 5 / 20 * 0.9)
        finally:
            f.buf.stop()


if __name__ == "__main__":
    unittest.main()
