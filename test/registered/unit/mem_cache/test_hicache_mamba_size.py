import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.hicache_hook import handle_hicache
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _hybrid_mamba_host_sizes,
    _split_hicache_size,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

GB = 10**9


def _server_args(**kwargs):
    kwargs.setdefault("hicache_ratio", 2.0)
    return ServerArgs(model_path="x", enable_hierarchical_cache=True, **kwargs)


def _pool(size_bytes):
    return SimpleNamespace(get_kv_size_bytes=lambda: size_bytes)


# Qwen3.5-9B shape under a small --max-total-tokens: the device Mamba pool
# dwarfs the device KV pool, so a proportional split starves the KV host pool.
KV, SWA, MAMBA = _pool(1.6 * GB), _pool(0.4 * GB), _pool(21.3 * GB)


class TestHicacheMambaSizeSplit(CustomTestCase):
    def tearDown(self):
        get_context().set_server_args(_server_args())

    def _sizes(self, kv_pools, **kwargs):
        get_context().set_server_args(_server_args(**kwargs))
        return _hybrid_mamba_host_sizes(kv_pools, MAMBA)

    def test_unset_keeps_the_proportional_split(self):
        # Default must be today's behavior: one budget split by device bytes.
        kv_sizes, mamba = self._sizes((KV,), hicache_size=64)
        self.assertEqual((*kv_sizes, mamba), _split_hicache_size(64, (KV, MAMBA)))

    def test_unset_without_hicache_size_leaves_both_pools_ratio_sized(self):
        self.assertEqual(self._sizes((KV,)), ((None,), 0))

    def test_set_gives_hicache_size_to_kv_alone(self):
        kv_sizes, mamba = self._sizes((KV,), hicache_size=64, hicache_mamba_size=8)
        self.assertEqual(kv_sizes, (64,))
        self.assertEqual(mamba, 8)

    def test_set_splits_hicache_size_among_kv_pools_only(self):
        # Hybrid SWA + Mamba: full and SWA KV still share --hicache-size by
        # device bytes, but the Mamba pool no longer takes a share of it.
        kv_sizes, mamba = self._sizes((KV, SWA), hicache_size=64, hicache_mamba_size=8)
        self.assertEqual(kv_sizes, _split_hicache_size(64, (KV, SWA)))
        self.assertAlmostEqual(sum(kv_sizes), 64)
        self.assertEqual(mamba, 8)

    def test_set_with_ratio_sized_kv(self):
        kv_sizes, mamba = self._sizes((KV,), hicache_mamba_size=8)
        self.assertEqual(kv_sizes, (None,))
        self.assertEqual(mamba, 8)


class TestHicacheMambaSizeValidation(CustomTestCase):
    def test_non_positive_size_is_rejected(self):
        # 0 would reach MambaPoolHost as "size from --hicache-ratio" and
        # silently undo the explicit split.
        for size in (0, -1.0):
            with self.subTest(size=size), self.assertRaises(ValueError) as ctx:
                handle_hicache(_server_args(hicache_size=64, hicache_mamba_size=size))
            self.assertIn("--hicache-mamba-size", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
