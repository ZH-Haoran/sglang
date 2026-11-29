"""Unit tests for --hicache-buffer-device gpu (device-resident HiCache staging).

Covers the CPU-checkable halves: the argument gate, and the NIXL descriptor
chunking that keeps a zero-copy batch under cuFile's 128-entry batch context.
The pool allocation and D2D transfer path need a GPU and are exercised by the
hicache storage e2e suites.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock

from sglang.srt.arg_groups.hicache_hook import validate_hicache_buffer_device
from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
from sglang.srt.mem_cache.storage.nixl.nixl_utils import NixlBackendConfig
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase


def _server_args(**overrides) -> ServerArgs:
    kwargs = dict(
        model_path="dummy",
        enable_hierarchical_cache=True,
        hicache_buffer_device="gpu",
        hicache_host_memory_mode="buffer_only",
        hicache_storage_backend="nixl",
        hicache_mem_layout="page_first",
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


class TestHiCacheBufferDeviceArgs(CustomTestCase):
    def test_accepts_buffer_only_with_storage_and_page_first(self):
        validate_hicache_buffer_device(_server_args())

    def test_cpu_default_is_unconstrained(self):
        validate_hicache_buffer_device(
            _server_args(
                hicache_buffer_device="cpu",
                hicache_host_memory_mode="cache",
                hicache_storage_backend=None,
                hicache_mem_layout="layer_first",
            )
        )

    def test_rejects_cache_mode_with_write_through(self):
        # A write-through node stays device-resident, so a VRAM L2 tier would
        # hold a second copy of what the device pool already has.
        with self.assertRaisesRegex(ValueError, "write_back"):
            validate_hicache_buffer_device(
                _server_args(
                    hicache_host_memory_mode="cache",
                    hicache_write_policy="write_through",
                )
            )

    def test_rejects_cache_mode_with_write_through_selective(self):
        with self.assertRaisesRegex(ValueError, "write_back"):
            validate_hicache_buffer_device(
                _server_args(
                    hicache_host_memory_mode="cache",
                    hicache_write_policy="write_through_selective",
                )
            )

    def test_accepts_cache_mode_with_write_back(self):
        # write_back moves a node into the pool (the demote after the backup
        # frees its device slots), so the VRAM spend is a relocation.
        validate_hicache_buffer_device(
            _server_args(
                hicache_host_memory_mode="cache",
                hicache_write_policy="write_back",
            )
        )

    def test_rejects_missing_storage_backend(self):
        with self.assertRaisesRegex(ValueError, "storage backend"):
            validate_hicache_buffer_device(_server_args(hicache_storage_backend=None))

    def test_rejects_layer_first_layout(self):
        # A layer_first page is one region per layer, so it cannot be written
        # to storage as a single descriptor.
        with self.assertRaisesRegex(ValueError, "page_first"):
            validate_hicache_buffer_device(
                _server_args(hicache_mem_layout="layer_first")
            )


class TestNixlXferDescChunking(CustomTestCase):
    """A zero-copy batch emits a `_k` and a `_v` descriptor per page, so a full
    STORAGE_BATCH_SIZE batch is 256 entries against cuFile's 128-entry cap."""

    def _backend(self, *, max_descs: int, mem_type: str = "VRAM"):
        backend = HiCacheNixl.__new__(HiCacheNixl)
        backend._pool_mem_type = mem_type
        backend._max_xfer_descs = max_descs
        backend._tracer = None
        backend.agent = MagicMock()
        backend.registry = MagicMock()
        backend._xfer_and_wait = lambda host, storage, direction: True
        self.chunk_sizes = []

        @contextmanager
        def storage(buffers, keys, direction):
            self.chunk_sizes.append(len(buffers))
            yield "storage-descs"

        backend.registry.storage = storage
        return backend

    @staticmethod
    def _batch(n: int):
        return [(i * 4096, 4096) for i in range(n)], [f"key{i}" for i in range(n)]

    def test_splits_batch_at_the_descriptor_limit(self):
        backend = self._backend(max_descs=128)
        buffers, keys = self._batch(256)
        self.assertTrue(backend._xfer_pre_registered(buffers, keys, "WRITE"))
        self.assertEqual(self.chunk_sizes, [128, 128])

    def test_partial_final_chunk(self):
        backend = self._backend(max_descs=128)
        buffers, keys = self._batch(200)
        self.assertTrue(backend._xfer_pre_registered(buffers, keys, "READ"))
        self.assertEqual(self.chunk_sizes, [128, 72])

    def test_device_pool_registers_as_vram(self):
        backend = self._backend(max_descs=128, mem_type="VRAM")
        buffers, keys = self._batch(4)
        backend._xfer_pre_registered(buffers, keys, "WRITE")
        mem_types = {c.args[1] for c in backend.agent.get_xfer_descs.call_args_list}
        self.assertEqual(mem_types, {"VRAM"})

    def test_host_pool_registers_as_dram(self):
        backend = self._backend(max_descs=128, mem_type="DRAM")
        buffers, keys = self._batch(4)
        backend._xfer_pre_registered(buffers, keys, "WRITE")
        mem_types = {c.args[1] for c in backend.agent.get_xfer_descs.call_args_list}
        self.assertEqual(mem_types, {"DRAM"})

    def test_a_failed_chunk_aborts_the_batch(self):
        backend = self._backend(max_descs=128)
        backend._xfer_and_wait = lambda host, storage, direction: False
        buffers, keys = self._batch(256)
        self.assertFalse(backend._xfer_pre_registered(buffers, keys, "WRITE"))
        # Stops after the first failure instead of pushing the rest.
        self.assertEqual(self.chunk_sizes, [128])


class TestNixlDevicePoolRegistration(CustomTestCase):
    """cuFile caps one cuFileBufRegister at max_direct_io_size_kb (16 MiB by
    default). Registering a whole device KV pool in one call fails and the GDS
    plugin drops to compat mode -- no GPU DMA -- so the pool is registered in
    page-stride-aligned chunks instead."""

    def _backend(self, *, max_reg_bytes: int = 16 << 20, layout: str = "page_first"):
        backend = HiCacheNixl.__new__(HiCacheNixl)
        backend._max_reg_bytes = max_reg_bytes
        backend.mem_pool_host = MagicMock(layout=layout)
        self.registered = []
        backend._pre_register_host = (
            lambda addr, size, kind, mem_type: self.registered.append(
                (addr, size, mem_type)
            )
        )
        return backend

    @staticmethod
    def _pool(nbytes: int):
        kv = MagicMock()
        kv.data_ptr.return_value = 0x1000000
        kv.numel.return_value = nbytes
        kv.element_size.return_value = 1
        return kv

    def test_chunks_are_page_aligned_and_cover_the_pool(self):
        backend = self._backend()
        page = 8 << 20
        backend._pre_register_device_pool(self._pool(544 << 20), page)
        self.assertEqual(len(self.registered), 34)
        self.assertEqual(sum(size for _, size, _ in self.registered), 544 << 20)
        self.assertTrue(all(mt == "VRAM" for _, _, mt in self.registered))
        # Every chunk starts on a page boundary, so no page straddles two
        # registrations -- a straddling transfer descriptor would be rejected.
        base = 0x1000000
        self.assertTrue(all((a - base) % page == 0 for a, _, _ in self.registered))

    def test_chunk_size_rounds_down_to_whole_pages(self):
        backend = self._backend(max_reg_bytes=20 << 20)
        backend._pre_register_device_pool(self._pool(48 << 20), 8 << 20)
        # 20 MiB holds two 8 MiB pages, not two-and-a-half.
        self.assertEqual([size for _, size, _ in self.registered], [16 << 20] * 3)

    def test_rejects_a_page_larger_than_the_registration_limit(self):
        backend = self._backend(max_reg_bytes=16 << 20)
        with self.assertRaisesRegex(RuntimeError, "larger than"):
            backend._pre_register_device_pool(self._pool(64 << 20), 32 << 20)

    def test_rejects_a_pool_with_no_page_stride(self):
        backend = self._backend(layout="layer_first")
        with self.assertRaisesRegex(RuntimeError, "page_stride_bytes"):
            backend._pre_register_device_pool(self._pool(64 << 20), None)


class TestNixlMaxXferDescsConfig(CustomTestCase):
    def test_default_matches_cufile_batch_capacity(self):
        self.assertEqual(NixlBackendConfig({}).get_max_xfer_descs(), 128)

    def test_extra_config_override(self):
        self.assertEqual(
            NixlBackendConfig({"max_xfer_descs": 64}).get_max_xfer_descs(), 64
        )

    def test_rejects_non_positive(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            NixlBackendConfig({"max_xfer_descs": 0}).get_max_xfer_descs()

    def test_max_reg_bytes_default_matches_cufile_direct_io_limit(self):
        self.assertEqual(NixlBackendConfig({}).get_max_reg_bytes(), 16 * 1024 * 1024)

    def test_max_reg_bytes_override(self):
        self.assertEqual(
            NixlBackendConfig({"max_reg_bytes": 1 << 20}).get_max_reg_bytes(), 1 << 20
        )


if __name__ == "__main__":
    unittest.main()
