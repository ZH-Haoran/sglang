"""Touch-ahead prefetch of host memory backed by a CXL memory-semantic SSD.

``warm`` only touches (one byte per 4 KiB device-cache block) so the device
pulls the range into its DRAM cache; ``copy_with_lookahead`` copies while touch
threads run at most ``window`` bytes ahead of the copy. The extension is
compiled on first use with ``torch.utils.cpp_extension.load``.
"""

from __future__ import annotations

import os
import threading
from typing import NamedTuple, Optional

import torch

# Arbitrary defaults; tune on gnr2 (see the touch_accept microbenchmark).
DEFAULT_UNIT_BYTES = 1 << 20
DEFAULT_CHUNK_BYTES = 16 << 20

# Job priorities: workers always serve the highest-priority job with work left. Resume loads are on the GPU's
# critical path; staging (stage_admit) is tied to admission; predictive warming is furthest ahead.
PRIORITY_WARM = 1
PRIORITY_STAGE = 2
PRIORITY_RESUME = 3

_ext = None
_ext_lock = threading.Lock()


def _build_with_cuda() -> bool:
    from torch.utils.cpp_extension import CUDA_HOME

    return torch.version.cuda is not None and CUDA_HOME is not None


def _load_ext():
    global _ext
    with _ext_lock:
        if _ext is None:
            from torch.utils.cpp_extension import load

            with_cuda = _build_with_cuda()
            _ext = load(
                name="sglang_cmmh_touch_ahead" + ("_cuda" if with_cuda else ""),
                sources=[os.path.join(os.path.dirname(__file__), "touch_ahead.cpp")],
                extra_cflags=["-O3", "-std=c++20"]
                + (["-DTA_WITH_CUDA"] if with_cuda else []),
                with_cuda=with_cuda,
            )
    return _ext


def _cpu_node_arg(cpu_node: Optional[int]) -> int:
    # -1 tells the extension not to pin worker threads.
    return -1 if cpu_node is None else cpu_node


def warm(
    ptr: int,
    nbytes: int,
    threads: int,
    *,
    cpu_node: Optional[int] = None,
    unit_bytes: int = DEFAULT_UNIT_BYTES,
    priority: int = PRIORITY_WARM,
) -> int:
    """Start touching ``[ptr, ptr + nbytes)`` asynchronously; returns a handle.

    Worker threads are pinned to the CPUs of ``cpu_node`` (Linux only). Pick
    the socket the device hangs off, not the CPU-less memory node itself.
    """
    return _load_ext().warm(
        ptr=ptr,
        nbytes=nbytes,
        threads=threads,
        cpu_node=_cpu_node_arg(cpu_node),
        unit_bytes=unit_bytes,
        priority=priority,
    )


def warm_ranges(
    ptrs: torch.Tensor,
    lens: torch.Tensor,
    seg_ends: torch.Tensor,
    threads: int,
    *,
    cpu_node: Optional[int] = None,
    priority: int = PRIORITY_WARM,
) -> int:
    """Start touching byte ranges ``[ptrs[i], ptrs[i] + lens[i])`` in order.

    ``ptrs`` and ``lens`` are 1-D int64 CPU tensors; ``seg_ends`` (1-D int64)
    groups consecutive ranges into segments, segment ``s`` ending before range
    ``seg_ends[s]``, so a caller can wait for or stream-wait on a prefix.
    Returns a handle; ``release`` (or ``wait``) frees it.
    """
    return _load_ext().warm_ranges(
        ptrs=ptrs,
        lens=lens,
        seg_end=seg_ends,
        threads=threads,
        cpu_node=_cpu_node_arg(cpu_node),
        priority=priority,
    )


def wait(handle: int) -> int:
    """Block until every touch load of ``handle`` returned; returns a checksum.

    The checksum is the sum of the touched bytes; it exists so the loads cannot
    be optimized away and has no other meaning. The handle is released.
    """
    return _load_ext().wait(handle=handle)


def is_done(handle: int) -> bool:
    return _load_ext().is_done(handle=handle)


def segment_done(handle: int, seg: int) -> bool:
    return _load_ext().segment_done(handle=handle, seg=seg)


def wait_segment(handle: int, seg: int) -> None:
    _load_ext().wait_segment(handle=handle, seg=seg)


def cancel(handle: int) -> None:
    """Drop the job's unclaimed ranges; claimed ones still finish."""
    _load_ext().cancel(handle=handle)


def release(handle: int) -> None:
    """Forget the handle; a job still running or awaited keeps itself alive."""
    _load_ext().release(handle=handle)


class JobStats(NamedTuple):
    total_bytes: int
    units: int
    finished_units: int
    cancelled: bool
    submit_ns: int
    first_ns: int
    done_ns: int


def job_stats(handle: int) -> JobStats:
    """Monotonic-clock timestamps (ns); first/done are 0 until they happen."""
    s = _load_ext().job_stats(handle=handle)
    return JobStats(s[0], s[1], s[2], bool(s[3]), s[4], s[5], s[6])


def enqueue_stream_wait(handle: int, seg: int, stream: torch.cuda.Stream) -> None:
    """Make ``stream`` wait until segment ``seg`` of ``handle`` is touched.

    Implemented with cudaLaunchHostFunc, so it blocks the CUDA callback thread
    while it waits; the job is kept alive until the callback ran.
    """
    _load_ext().enqueue_stream_wait(handle=handle, seg=seg, stream=stream.cuda_stream)


def copy_with_lookahead(
    src_ptr: int,
    dst_tensor: torch.Tensor,
    nbytes: int,
    window: int,
    threads: int,
    stream: Optional[torch.cuda.Stream] = None,
    *,
    cpu_node: Optional[int] = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    unit_bytes: int = DEFAULT_UNIT_BYTES,
):
    """Copy ``nbytes`` from host ``src_ptr`` into ``dst_tensor`` with touch-ahead.

    Touch threads stay at most ``max(window, chunk_bytes + unit_bytes)`` bytes
    ahead of the copy, which bounds the data in flight inside the device (CMM-H
    read bandwidth collapses past ~20 GB in flight). A CUDA ``dst_tensor``
    is copied chunk by chunk on ``stream`` (default: the current stream).
    Returns stats with ``checksum`` and ``max_lead_bytes``.
    """
    stream_handle = 0
    if dst_tensor.is_cuda:
        stream = stream if stream is not None else torch.cuda.current_stream()
        stream_handle = stream.cuda_stream
    return _load_ext().copy_with_lookahead(
        src_ptr=src_ptr,
        dst=dst_tensor,
        nbytes=nbytes,
        window=window,
        threads=threads,
        cpu_node=_cpu_node_arg(cpu_node),
        chunk_bytes=chunk_bytes,
        unit_bytes=unit_bytes,
        stream=stream_handle,
    )


def copy_nt(dst_ptr: int, src_ptr: int, nbytes: int) -> None:
    """Host memcpy with non-temporal stores (no read of the destination)."""
    _load_ext().copy_nt(dst_ptr=dst_ptr, src_ptr=src_ptr, n=nbytes)
