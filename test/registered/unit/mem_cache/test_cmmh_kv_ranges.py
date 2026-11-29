import unittest

import torch

from sglang.srt.mem_cache.cmmh.kv_ranges import kv_page_ranges, pages_of
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE, LAYERS, HEADS, DIM = 4, 3, 2, 8


class TestKVPageRanges(CustomTestCase):
    def test_page_first_direct_ranges_are_the_layer_slices(self):
        # [2, page, layer, page_size, head, dim]; each (page, layer) is contiguous.
        buf = torch.zeros(2, 10, LAYERS, PAGE, HEADS, DIM, dtype=torch.bfloat16)
        k, v = buf[0], buf[1]
        host_indices = torch.cat([torch.arange(7 * PAGE, 8 * PAGE), torch.arange(2 * PAGE, 3 * PAGE)])
        pages = pages_of(host_indices, PAGE)
        self.assertEqual(pages.tolist(), [2, 7])
        r = kv_page_ranges(
            k_buffer=k, v_buffer=v, layout="page_first_direct", page_size=PAGE,
            pages=pages, host_layer_ids=[2, 0],
        )
        seg = PAGE * HEADS * DIM * 2
        expected = []
        for layer in [2, 0]:
            for p in [2, 7]:
                expected += [k[p, layer].data_ptr(), v[p, layer].data_ptr()]
        self.assertEqual(r.ptrs.tolist(), expected)
        self.assertTrue(bool((r.lens == seg).all()))
        self.assertEqual(r.seg_ends.tolist(), [4, 8])
        self.assertEqual(r.total_bytes, 8 * seg)

    def test_layer_first_ranges_cover_each_page_per_layer(self):
        # [2, layer, token, head, dim].
        buf = torch.zeros(2, LAYERS, 10 * PAGE, HEADS, DIM, dtype=torch.bfloat16)
        k, v = buf[0], buf[1]
        r = kv_page_ranges(
            k_buffer=k, v_buffer=v, layout="layer_first", page_size=PAGE,
            pages=torch.tensor([5]),
        )
        self.assertEqual(
            r.ptrs.tolist(),
            [x for layer in range(LAYERS) for x in (k[layer, 5 * PAGE].data_ptr(), v[layer, 5 * PAGE].data_ptr())],
        )
        self.assertEqual(r.seg_ends.tolist(), [2, 4, 6])

    def test_no_pages_gives_empty_segments(self):
        buf = torch.zeros(2, 1, LAYERS, PAGE, HEADS, DIM)
        r = kv_page_ranges(
            k_buffer=buf[0], v_buffer=buf[1], layout="page_first_direct",
            page_size=PAGE, pages=pages_of(torch.zeros(0, dtype=torch.int64), PAGE),
        )
        self.assertEqual(r.ptrs.numel(), 0)
        self.assertEqual(r.seg_ends.tolist(), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
