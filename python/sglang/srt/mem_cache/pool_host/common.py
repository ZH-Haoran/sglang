from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mmap import alloc_mmap
from sglang.srt.runtime_context import get_context, get_memory
from sglang.srt.utils.numa_utils import bind_host_memory_to_node

logger = logging.getLogger(__name__)

_CUDA_HOST_REGISTERED_RANGES_ATTR = "_sglang_cuda_host_registered_ranges"


class HostTensorAllocator:
    def __init__(self):
        """Initialize the HostTensorAllocator."""
        self.dtype = None
        self.dims = None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert (
            device == "cpu"
        ), f"HostTensorAllocator only supports CPU allocations; got device={device!r}"
        self.dtype = dtype
        self.dims = dims
        return alloc_mmap(dims, dtype)


class ShmHostTensorAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        self.fds = []
        self.mms = []

    @property
    def fd(self):
        return self.fds[0] if self.fds else None

    @property
    def mm(self):
        return self.mms[0] if self.mms else None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert (
            device == "cpu"
        ), f"ShmHostTensorAllocator only supports CPU allocations; got device={device!r}"
        self.dtype = dtype
        self.dims = dims
        from sglang.srt.mem_cache.storage.mmap import alloc_shm

        tensor, fd, mm = alloc_shm(dims, dtype)
        self.fds.append(fd)
        self.mms.append(mm)
        return tensor

    def __del__(self):
        for fd in getattr(self, "fds", []):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.fds = []


def get_allocator_from_storage(allocator_type):
    if allocator_type == "mooncake":
        try:
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeHostTensorAllocator,
            )

            return MooncakeHostTensorAllocator()
        except ImportError:
            logger.warning(
                "Mooncake's tensor allocator requires mooncake >= 0.3.8.post1. "
                "Please upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'. "
                "Fallback to use default allocator."
            )
            return HostTensorAllocator()
    elif allocator_type == "mori":
        try:
            from sglang.srt.mem_cache.storage.umbp.umbp_host_allocator import (
                UMBPHostTensorAllocator,
            )

            return UMBPHostTensorAllocator()
        except (ImportError, RuntimeError) as exc:
            logger.warning(
                "UMBPHostTensorAllocator unavailable (%s). "
                "Falling back to torch.empty-based allocator.",
                exc,
            )
            return HostTensorAllocator()
    elif allocator_type == "shm":
        return ShmHostTensorAllocator()
    else:
        return HostTensorAllocator()


def hicache_numa_node() -> Optional[int]:
    """NUMA node the host KV pool is pinned to, or ``None`` when unpinned.

    Read from the published config instead of being threaded through every
    allocator: the DeepSeek-V4 paged pools and the mamba/DSA pools reach
    ALLOC_MEMORY_FUNCS directly, and unit fixtures build host pools with no
    config published at all.
    """
    if not get_context().is_config_namespace_published("memory"):
        return None
    return get_memory().hicache_numa_node


def hicache_mamba_numa_node() -> Optional[int]:
    """NUMA node the host Mamba state pool is pinned to, or ``None``.

    ``--hicache-mamba-numa-node`` overrides the KV pin for the Mamba pool only;
    when it is unset the Mamba pool follows ``--hicache-numa-node`` exactly as
    before the flag existed.
    """
    if not get_context().is_config_namespace_published("memory"):
        return None
    node = get_memory().hicache_mamba_numa_node
    return hicache_numa_node() if node is None else node


class _NumaNodeFromConfig:
    """Sentinel: take the pin from ``--hicache-numa-node``.

    Distinct from ``None``, which is a valid explicit value meaning "unpinned".
    """

    def __repr__(self) -> str:
        return "NUMA_NODE_FROM_CONFIG"


NUMA_NODE_FROM_CONFIG = _NumaNodeFromConfig()


def resolve_numa_node(numa_node) -> Optional[int]:
    """Map an allocator's ``numa_node`` argument to the node to bind, if any."""
    if numa_node is NUMA_NODE_FROM_CONFIG:
        return hicache_numa_node()
    return numa_node


def get_allocator_type() -> str:
    """The host-allocator kind the published HiCache configuration asks for."""

    backend = get_memory().hicache_storage_backend
    if backend == "shm":
        return "shm"
    if backend == "dynamic":
        extra_config_str = get_memory().hicache_storage_backend_extra_config
        if extra_config_str:
            try:
                config = json.loads(extra_config_str)
                if config.get("allocator") == "shm":
                    return "shm"
            except Exception:
                pass
    return backend or "default"


def _cuda_host_register(
    buffer: torch.Tensor, registration_granularity_bytes: int | None = None
) -> None:
    # Avoid oversized cudaHostRegister calls on large host pools.
    cudart = torch.cuda.cudart()
    base = buffer.data_ptr()
    total = buffer.numel() * buffer.element_size()
    chunk_limit_bytes = (
        max(envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB.get(), 1) * 1024**3
    )
    # Preserve the legacy single-call behavior unless the caller provides a
    # copy granularity. Splitting an unknown page-first layout at an arbitrary
    # byte offset can make one cudaMemcpyBatchAsync span two registrations.
    chunk_bytes = total
    if registration_granularity_bytes is not None:
        if registration_granularity_bytes <= 0:
            raise ValueError(
                "registration_granularity_bytes must be positive, got "
                f"{registration_granularity_bytes}"
            )
        if registration_granularity_bytes > chunk_limit_bytes:
            raise ValueError(
                "Host registration granularity exceeds the configured chunk limit: "
                f"granularity={registration_granularity_bytes}, "
                f"chunk_limit={chunk_limit_bytes}"
            )
        chunk_bytes = (
            chunk_limit_bytes // registration_granularity_bytes
        ) * registration_granularity_bytes
    registered_ranges: list[tuple[int, int]] = []
    try:
        offset = 0
        while offset < total:
            size = min(chunk_bytes, total - offset)
            ptr = base + offset
            # cudaGetErrorString takes the cudaError enum, not its int value.
            rc = cudart.cudaHostRegister(ptr, size, 0)
            if int(rc) != 0:
                raise RuntimeError(
                    f"cudaHostRegister failed (rc={int(rc)}, "
                    f"{cudart.cudaGetErrorString(rc)}) at offset={offset} size={size} "
                    f"(total={total}, chunk_limit={chunk_bytes}); host buffer is not "
                    f"pinned and device transfers may silently return stale data."
                )
            registered_ranges.append((ptr, size))
            offset += size

        # Keep the exact registration bases alive with the tensor. CUDA requires
        # cudaHostUnregister to receive each base pointer, not just the tensor's
        # original base once after several independent registrations.
        setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, registered_ranges)
    except Exception:
        remaining_ranges = _cuda_host_unregister_ranges(
            cudart, registered_ranges, operation="registration rollback"
        )
        if remaining_ranges:
            setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
        raise


def _cuda_host_unregister_ranges(
    cudart, registered_ranges: list[tuple[int, int]], *, operation: str
) -> list[tuple[int, int]]:
    failed_ranges = []
    for ptr, size in reversed(registered_ranges):
        rc = cudart.cudaHostUnregister(ptr)
        if int(rc) != 0:
            failed_ranges.append((ptr, size))
            logger.warning(
                "cudaHostUnregister failed during %s (rc=%d, %s) "
                "for ptr=%#x size=%d",
                operation,
                int(rc),
                cudart.cudaGetErrorString(rc),
                ptr,
                size,
            )
    failed_ranges.reverse()
    return failed_ranges


def _cuda_host_unregister(buffer: torch.Tensor) -> None:
    cudart = torch.cuda.cudart()
    registered_ranges = getattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
    if registered_ranges is None:
        # Compatibility for buffers registered before range metadata was added.
        registered_ranges = [
            (buffer.data_ptr(), buffer.numel() * buffer.element_size())
        ]
    if not registered_ranges:
        return

    remaining_ranges = _cuda_host_unregister_ranges(
        cudart, registered_ranges, operation="host-pool destroy"
    )
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)


def alloc_with_host_register(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: HostTensorAllocator,
    registration_granularity_bytes: int | None = None,
    numa_node=NUMA_NODE_FROM_CONFIG,
) -> torch.Tensor:
    """
    Allocate tensor and register host memory with cudaHostRegister.
    CudaHostRegister only applies when pin_memory=True.

    ``numa_node`` defaults to the ``--hicache-numa-node`` pin; pools with their
    own pin (the Mamba pool) pass it explicitly, ``None`` meaning unpinned.
    """
    # cudaHostRegister only pins pages the allocator already faulted in, so the
    # memory policy has to cover the allocate() call, not the registration.
    with bind_host_memory_to_node(resolve_numa_node(numa_node)):
        buffer = allocator.allocate(dims, dtype=dtype, device=device)
    if pin_memory:
        _cuda_host_register(buffer, registration_granularity_bytes)
    return buffer


def alloc_with_pin_memory(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
    numa_node=NUMA_NODE_FROM_CONFIG,
) -> torch.Tensor:
    """
    Allocate tensor using PyTorch's built-in pin_memory flag.
    """
    with bind_host_memory_to_node(resolve_numa_node(numa_node)):
        buffer = torch.empty(dims, dtype=dtype, device=device, pin_memory=pin_memory)
    return buffer


def make_device_allocator(buffer_device: str):
    """Build an ALLOC_MEMORY_FUNCS-shaped allocator that lands in VRAM.

    Used by the --hicache-buffer-device gpu pools: the staging tier lives in
    accelerator memory so a GPUDirect Storage backend can DMA between the pool
    and the file without a host bounce. The signature mirrors the host
    allocators so the pool classes call it unchanged, but the host-only
    arguments are ignored -- ``device`` (the pool keeps its bookkeeping
    tensors on CPU, so it passes "cpu" here), ``pin_memory`` and ``allocator``
    (no host pages to pin), ``registration_granularity_bytes`` (it only
    chunks cudaHostRegister calls) and ``numa_node`` (no host pages to bind).
    """

    def alloc_on_device(
        dims: tuple,
        dtype: torch.dtype,
        device: str,
        pin_memory: bool,
        allocator: HostTensorAllocator | None,
        registration_granularity_bytes: int | None = None,
        numa_node=NUMA_NODE_FROM_CONFIG,
    ) -> torch.Tensor:
        return torch.empty(dims, dtype=dtype, device=buffer_device)

    return alloc_on_device


ALLOC_MEMORY_FUNCS = defaultdict(
    lambda: alloc_with_host_register,
    {
        "npu": alloc_with_pin_memory,
        "musa": alloc_with_pin_memory,
    },
)
