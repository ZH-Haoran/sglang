import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.arg_groups.hicache_hook import handle_hicache
from sglang.srt.mem_cache.pool_host import base, common
from sglang.srt.mem_cache.pool_host.common import (
    alloc_with_host_register,
    hicache_mamba_numa_node,
    hicache_numa_node,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

GiB = 1024**3


def _server_args(**kwargs):
    return ServerArgs(
        model_path="x",
        enable_hierarchical_cache=True,
        hicache_ratio=2.0,
        **kwargs,
    )


class _BindRecorder:
    """Stands in for numa_utils.bind_host_memory_to_node; records each node."""

    def __init__(self):
        self.nodes = []

    @contextlib.contextmanager
    def __call__(self, node):
        self.nodes.append(node)
        yield


def _fake_mamba_device_pool(num_layers=2, size=4):
    # Shapes mirror MambaPool.mamba_cache: (layers, slots, *state_shape).
    return SimpleNamespace(
        num_mamba_layers=num_layers,
        size=size,
        device="cpu",
        mamba_cache=SimpleNamespace(
            conv=[torch.zeros(num_layers, size, 3, 8, dtype=torch.bfloat16)],
            temporal=torch.zeros(num_layers, size, 2, 4, 4, dtype=torch.float32),
        ),
    )


class TestMambaNumaNodeResolution(CustomTestCase):
    def tearDown(self):
        get_context().set_server_args(_server_args())

    def test_unset_follows_the_kv_pin(self):
        # Default must be today's behavior: both pools on --hicache-numa-node.
        get_context().set_server_args(_server_args(hicache_numa_node=2))
        self.assertEqual(hicache_numa_node(), 2)
        self.assertEqual(hicache_mamba_numa_node(), 2)

    def test_mamba_pin_is_independent_of_the_kv_pin(self):
        get_context().set_server_args(
            _server_args(hicache_numa_node=2, hicache_mamba_numa_node=0)
        )
        self.assertEqual(hicache_numa_node(), 2)
        self.assertEqual(hicache_mamba_numa_node(), 0)

    def test_mamba_pin_does_not_pin_the_kv_pool(self):
        get_context().set_server_args(_server_args(hicache_mamba_numa_node=0))
        self.assertIsNone(hicache_numa_node())
        self.assertEqual(hicache_mamba_numa_node(), 0)


class TestMambaNumaNodeValidation(CustomTestCase):
    def test_out_of_range_mamba_pin_is_rejected_from_handle_hicache(self):
        with mock.patch(
            "sglang.srt.utils.numa_utils.numa_node_count", return_value=3
        ), self.assertRaises(ValueError) as ctx:
            handle_hicache(_server_args(hicache_mamba_numa_node=5))
        self.assertIn("--hicache-mamba-numa-node 5", str(ctx.exception))


class TestAllocatorNumaNode(CustomTestCase):
    def setUp(self):
        get_context().set_server_args(_server_args(hicache_numa_node=2))
        self.addCleanup(get_context().set_server_args, _server_args())
        self.bind = _BindRecorder()
        patcher = mock.patch.object(common, "bind_host_memory_to_node", self.bind)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.allocator = mock.Mock()
        self.allocator.allocate.side_effect = lambda dims, dtype, device: torch.zeros(
            dims, dtype=dtype
        )

    def _alloc(self, **kwargs):
        return alloc_with_host_register(
            (4,),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=False,
            allocator=self.allocator,
            **kwargs,
        )

    def test_default_binds_to_the_kv_pin(self):
        # KV pools (and every other existing caller) pass no numa_node.
        self._alloc()
        self.assertEqual(self.bind.nodes, [2])

    def test_explicit_node_overrides_the_kv_pin(self):
        self._alloc(numa_node=0)
        self.assertEqual(self.bind.nodes, [0])

    def test_explicit_none_is_unpinned(self):
        self._alloc(numa_node=None)
        self.assertEqual(self.bind.nodes, [None])


class TestMambaPoolHostPlacement(CustomTestCase):
    def setUp(self):
        self.addCleanup(get_context().set_server_args, _server_args())
        self.bind = _BindRecorder()
        for target, attr, value in (
            (common, "bind_host_memory_to_node", self.bind),
            (common, "alloc_mmap", lambda dims, dtype: torch.zeros(dims, dtype=dtype)),
            (base, "numa_node_free_bytes", mock.Mock(return_value=64 * GiB)),
            (base, "ranks_per_host", mock.Mock(return_value=1)),
        ):
            patcher = mock.patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _build(self):
        return MambaPoolHost(
            _fake_mamba_device_pool(),
            host_to_device_ratio=2.0,
            host_size=0,
            pin_memory=False,
            layout="page_first",
        )

    def test_mamba_pool_lands_on_its_own_node(self):
        get_context().set_server_args(
            _server_args(hicache_numa_node=2, hicache_mamba_numa_node=0)
        )
        pool = self._build()
        self.assertEqual(pool.numa_node, 0)
        # One temporal buffer + one conv buffer, both bound to the Mamba node.
        self.assertEqual(self.bind.nodes, [0, 0])
        base.numa_node_free_bytes.assert_called_with(0)

    def test_mamba_pool_budget_is_checked_against_its_node(self):
        get_context().set_server_args(
            _server_args(hicache_numa_node=2, hicache_mamba_numa_node=0)
        )
        base.numa_node_free_bytes.return_value = 0
        with self.assertRaises(ValueError) as ctx:
            self._build()
        self.assertIn("NUMA node 0", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
