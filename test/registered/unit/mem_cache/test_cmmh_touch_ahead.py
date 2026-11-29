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


if __name__ == "__main__":
    unittest.main()
