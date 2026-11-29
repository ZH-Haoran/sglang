"""Touch-ahead prefetch of host memory backed by a CXL memory-semantic SSD.

``warm`` only touches (one byte per 4 KiB device-cache block) so the device
pulls the range into its DRAM cache; ``copy_with_lookahead`` copies while touch
threads run at most ``window`` bytes ahead of the copy. The extension is
compiled on first use with ``torch.utils.cpp_extension.load``.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

import torch

# Arbitrary defaults; tune on gnr2 (see the touch_accept microbenchmark).
DEFAULT_UNIT_BYTES = 1 << 20
DEFAULT_CHUNK_BYTES = 16 << 20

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
    )


def wait(handle: int) -> int:
    """Block until every touch load of ``handle`` returned; returns a checksum.

    The checksum is the sum of the touched bytes; it exists so the loads cannot
    be optimized away and has no other meaning.
    """
    return _load_ext().wait(handle=handle)


def is_done(handle: int) -> bool:
    return _load_ext().is_done(handle=handle)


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
