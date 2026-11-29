import unittest

import torch

from sglang.srt.mem_cache.cmmh import touch_ahead
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

BLOCK = 4096
# Small units/chunks so a few hundred KiB exercise many claims and chunk edges.
UNIT = 8 * 1024
CHUNK = 24 * 1024


def _blocks_intersected(ptr: int, nbytes: int) -> int:
    return (ptr + nbytes - 1) // BLOCK - ptr // BLOCK + 1


class TestWarm(CustomTestCase):
    def test_every_device_block_is_touched_for_unaligned_ranges(self):
        # An unaligned start or a partial tail block that is skipped would stay
        # cold in the device cache; every touched byte is 1, so the checksum
        # counts touches and must cover each 4 KiB block the range intersects.
        buf = torch.ones(64 * BLOCK + 3 * UNIT, dtype=torch.uint8)
        ptr = buf.data_ptr() + 1
        nbytes = buf.numel() - 1 - 777
        handle = touch_ahead.warm(ptr, nbytes, threads=4, unit_bytes=UNIT)
        checksum = touch_ahead.wait(handle)
        self.assertGreaterEqual(checksum, _blocks_intersected(ptr, nbytes))

    def test_concurrent_warms_keep_their_own_results(self):
        # Handles waited out of submission order must not mix up jobs.
        bufs = [
            torch.full((40 * BLOCK,), i + 1, dtype=torch.uint8) for i in range(4)
        ]
        handles = [
            touch_ahead.warm(b.data_ptr(), b.numel(), threads=3, unit_bytes=UNIT)
            for b in bufs
        ]
        touches = set()
        for i in reversed(range(4)):
            checksum = touch_ahead.wait(handles[i])
            self.assertEqual(checksum % (i + 1), 0)
            touches.add(checksum // (i + 1))
        self.assertEqual(len(touches), 1)
        self.assertGreater(touches.pop(), 0)


class TestCopyWithLookahead(CustomTestCase):
    def _copy(self, nbytes: int, window: int, dst_extra: int = 0):
        src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8)
        dst = torch.full((nbytes + dst_extra,), 0xA5, dtype=torch.uint8)
        stats = touch_ahead.copy_with_lookahead(
            src.data_ptr(),
            dst,
            nbytes,
            window=window,
            threads=4,
            chunk_bytes=CHUNK,
            unit_bytes=UNIT,
        )
        return src, dst, stats

    def test_copy_is_exact_and_stops_at_nbytes(self):
        # nbytes is neither a chunk nor a unit multiple, so the last chunk and
        # unit are partial; bytes past nbytes in dst must stay untouched.
        nbytes = 37 * CHUNK + 1234
        src, dst, _ = self._copy(nbytes, window=4 * UNIT, dst_extra=BLOCK)
        self.assertTrue(torch.equal(dst[:nbytes], src))
        self.assertTrue(bool((dst[nbytes:] == 0xA5).all()))

    def test_touch_lead_is_bounded_by_the_window(self):
        # Unbounded lead floods the device with in-flight reads, which is
        # exactly where CMM-H bandwidth collapses.
        window = 3 * UNIT
        _, _, stats = self._copy(64 * CHUNK, window=window)
        self.assertLessEqual(stats.max_lead_bytes, max(window, CHUNK + UNIT))

    def test_nbytes_past_dst_is_rejected(self):
        src = torch.zeros(2 * BLOCK, dtype=torch.uint8)
        dst = torch.zeros(BLOCK, dtype=torch.uint8)
        with self.assertRaises(RuntimeError):
            touch_ahead.copy_with_lookahead(
                src.data_ptr(), dst, 2 * BLOCK, window=UNIT, threads=2
            )


class TestWarmRanges(CustomTestCase):
    @staticmethod
    def _ranges(buf: torch.Tensor, starts, length):
        base = buf.data_ptr()
        ptrs = torch.tensor([base + s for s in starts], dtype=torch.int64)
        lens = torch.full((len(starts),), length, dtype=torch.int64)
        return ptrs, lens

    def test_every_block_of_every_range_is_touched(self):
        buf = torch.ones(64 * BLOCK, dtype=torch.uint8)
        starts = [3 * BLOCK + 5, 0, 40 * BLOCK]
        ptrs, lens = self._ranges(buf, starts, 5 * BLOCK)
        handle = touch_ahead.warm_ranges(
            ptrs, lens, torch.tensor([1, 3], dtype=torch.int64), threads=2
        )
        checksum = touch_ahead.wait(handle)
        expected = sum(_blocks_intersected(int(p), 5 * BLOCK) for p in ptrs)
        self.assertGreaterEqual(checksum, expected)

    def test_segments_finish_and_can_be_awaited(self):
        buf = torch.ones(256 * BLOCK, dtype=torch.uint8)
        ptrs, lens = self._ranges(buf, [i * 8 * BLOCK for i in range(32)], 8 * BLOCK)
        seg_ends = torch.tensor([8, 16, 32], dtype=torch.int64)
        handle = touch_ahead.warm_ranges(ptrs, lens, seg_ends, threads=3)
        for seg in range(3):
            touch_ahead.wait_segment(handle, seg)
            self.assertTrue(touch_ahead.segment_done(handle, seg))
        touch_ahead.wait(handle)

    def test_cancel_finishes_the_job_without_touching_the_rest(self):
        # One thread is kept busy by a big job so the cancelled one never starts.
        big = torch.ones(1 << 26, dtype=torch.uint8)
        blocker = touch_ahead.warm(
            big.data_ptr(), big.numel(), threads=1, unit_bytes=BLOCK, priority=9
        )
        buf = torch.ones(64 * BLOCK, dtype=torch.uint8)
        ptrs, lens = self._ranges(buf, [i * BLOCK for i in range(64)], BLOCK)
        handle = touch_ahead.warm_ranges(
            ptrs, lens, torch.tensor([64], dtype=torch.int64), threads=1
        )
        touch_ahead.cancel(handle)
        self.assertTrue(touch_ahead.is_done(handle))
        stats = touch_ahead.job_stats(handle)
        self.assertTrue(stats.cancelled)
        self.assertLess(touch_ahead.wait(handle), 64)
        touch_ahead.wait(blocker)

    def test_higher_priority_job_overtakes_a_running_one(self):
        # Resume touches must not queue behind a long warm job.
        big = torch.ones(1 << 27, dtype=torch.uint8)
        low = touch_ahead.warm(
            big.data_ptr(), big.numel(), threads=1, unit_bytes=BLOCK,
            priority=touch_ahead.PRIORITY_WARM,
        )
        buf = torch.ones(16 * BLOCK, dtype=torch.uint8)
        ptrs, lens = self._ranges(buf, [i * BLOCK for i in range(16)], BLOCK)
        high = touch_ahead.warm_ranges(
            ptrs, lens, torch.tensor([16], dtype=torch.int64), threads=1,
            priority=touch_ahead.PRIORITY_RESUME,
        )
        touch_ahead.wait(high)
        self.assertFalse(touch_ahead.is_done(low))
        touch_ahead.cancel(low)
        touch_ahead.wait(low)

    def test_malformed_segments_are_rejected(self):
        buf = torch.ones(4 * BLOCK, dtype=torch.uint8)
        ptrs, lens = self._ranges(buf, [0, BLOCK], BLOCK)
        with self.assertRaises(Exception):
            touch_ahead.warm_ranges(ptrs, lens, torch.tensor([1], dtype=torch.int64), threads=1)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestStreamWait(CustomTestCase):
    def test_stream_waits_for_its_segment(self):
        # Never-written memory: every 4 KiB touch is a page fault, so the
        # blocker keeps the single worker busy for a while.
        big = torch.empty(1 << 32, dtype=torch.uint8)
        blocker = touch_ahead.warm(
            big.data_ptr(), big.numel(), threads=1, unit_bytes=BLOCK, priority=9
        )
        buf = torch.ones(16 * BLOCK, dtype=torch.uint8)
        ptrs = torch.tensor([buf.data_ptr() + i * BLOCK for i in range(16)])
        lens = torch.full((16,), BLOCK, dtype=torch.int64)
        handle = touch_ahead.warm_ranges(
            ptrs, lens, torch.tensor([16], dtype=torch.int64), threads=1
        )
        stream = torch.cuda.Stream()
        touch_ahead.enqueue_stream_wait(handle, 0, stream)
        done = torch.cuda.Event()
        done.record(stream)
        self.assertFalse(touch_ahead.is_done(handle))
        self.assertFalse(done.query())
        touch_ahead.cancel(blocker)
        done.synchronize()
        self.assertTrue(touch_ahead.is_done(handle))
        touch_ahead.wait(handle)
        touch_ahead.wait(blocker)


if __name__ == "__main__":
    unittest.main()
