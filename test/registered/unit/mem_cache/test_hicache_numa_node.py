import unittest
from unittest import mock

from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    validate_hicache_numa_node,
)
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host.common import hicache_numa_node
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _server_args(**kwargs):
    return ServerArgs(
        model_path="x",
        enable_hierarchical_cache=True,
        hicache_ratio=2.0,
        **kwargs,
    )


class TestHicacheNumaNodeValidation(CustomTestCase):
    def test_pin_is_validated_from_handle_hicache(self):
        # The validator is only useful if the resolution entry point calls it;
        # a pin that never reaches it fails much later, inside set_mempolicy.
        with mock.patch(
            "sglang.srt.utils.numa_utils.numa_node_count", return_value=2
        ), self.assertRaises(ValueError) as ctx:
            handle_hicache(_server_args(hicache_numa_node=7))
        self.assertIn("--hicache-numa-node 7", str(ctx.exception))

    def test_unpinned_config_is_not_rejected(self):
        # The default must stay a no-op on hosts with no NUMA support at all.
        with mock.patch("sglang.srt.utils.numa_utils.numa_node_count", return_value=0):
            validate_hicache_numa_node(_server_args())

    def test_a_pin_the_kernel_refuses_is_reported_at_startup(self):
        # Range-checking sysfs is not enough: seccomp or cpuset.mems can reject
        # the policy, and without the probe that surfaces only when the pool is
        # allocated, inside the scheduler subprocess.
        with mock.patch(
            "sglang.srt.utils.numa_utils.numa_node_count", return_value=2
        ), mock.patch(
            "sglang.srt.utils.numa_utils.bind_host_memory_to_node",
            side_effect=RuntimeError("set_mempolicy(MPOL_BIND, node 1) failed"),
        ), self.assertRaises(
            ValueError
        ) as ctx:
            validate_hicache_numa_node(_server_args(hicache_numa_node=1))
        self.assertIn("set_mempolicy", str(ctx.exception))

    def test_device_resident_pool_rejects_a_host_pin(self):
        # --hicache-buffer-device gpu has no host pages; silently ignoring the
        # pin would look like it worked.
        with mock.patch(
            "sglang.srt.utils.numa_utils.numa_node_count", return_value=2
        ), self.assertRaises(ValueError) as ctx:
            validate_hicache_numa_node(
                _server_args(hicache_numa_node=1, hicache_buffer_device="gpu")
            )
        self.assertIn("hicache-buffer-device", str(ctx.exception))


class TestHicacheNumaNodeSizing(CustomTestCase):
    def setUp(self):
        get_context().set_server_args(_server_args(hicache_numa_node=1))
        self.addCleanup(get_context().set_server_args, _server_args())

    def test_published_pin_reaches_the_allocators(self):
        self.assertEqual(hicache_numa_node(), 1)

    def test_budget_is_the_pinned_node_not_the_machine(self):
        # Under MPOL_BIND the pool cannot spill off the node, so sizing it
        # against machine-wide free memory turns a rejectable config into an
        # OOM kill at fault time.
        with mock.patch.object(
            base, "numa_node_free_bytes", return_value=40 * 1024**3
        ) as node_free, mock.patch.object(
            base.psutil, "virtual_memory", return_value=mock.Mock(available=10**15)
        ), mock.patch.object(
            base, "ranks_per_host", return_value=1
        ):
            budget = base.host_memory_budget_bytes()
        node_free.assert_called_once_with(1)
        self.assertEqual(budget, 40 * 1024**3 - base.HICACHE_HOST_MEMORY_RESERVE_BYTES)

    def test_budget_falls_back_when_the_node_is_unreadable(self):
        # sysfs per-node meminfo is absent in some containers; the pool must
        # still be sized rather than crash on a None budget.
        with mock.patch.object(
            base, "numa_node_free_bytes", return_value=None
        ), mock.patch.object(
            base.psutil,
            "virtual_memory",
            return_value=mock.Mock(available=64 * 1024**3),
        ), mock.patch.object(
            base, "ranks_per_host", return_value=2
        ):
            budget = base.host_memory_budget_bytes()
        self.assertEqual(
            budget, (64 * 1024**3 - base.HICACHE_HOST_MEMORY_RESERVE_BYTES) // 2
        )


if __name__ == "__main__":
    unittest.main()
