"""Per-transfer trace for the NIXL storage backend.

Each NIXL transfer -- one cuFile/GDS batch when the pool side is VRAM -- appends
one JSON object to a file, carrying its direction, byte count and wall-clock
latency. The trace answers "how much moved between the GPU and the SSD, and
when", which the aggregate ``hicache_*`` counters cannot: they total bytes
without placing them on the inference timeline.

Off unless ``SGLANG_HICACHE_NIXL_XFER_TRACE`` names a path. Records are written
from the prefetch and backup storage threads, so appends are serialized under a
lock; the file is line-buffered so a trace stays readable while the server runs.

Read it with ``benchmark/hicache/plot_gds_xfer_trace.py``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

# Schema version for the records; bump when a field changes meaning so an old
# trace cannot be silently misread by a newer plotting script.
TRACE_VERSION = 1


def resolve_trace_path(template: Optional[str], tp_rank: int) -> Optional[str]:
    """Expand a trace-path template, or None when tracing is off.

    Every rank writes its own file: the storage threads of different ranks are
    separate processes, so one shared path would interleave partial lines.
    ``{rank}`` and ``{pid}`` are substituted when present, and a bare path gets
    the rank appended before its extension.
    """
    if not template:
        return None
    if "{rank}" in template or "{pid}" in template:
        return template.format(rank=tp_rank, pid=os.getpid())
    root, ext = os.path.splitext(template)
    return f"{root}.rank{tp_rank}{ext or '.jsonl'}"


class NixlXferTracer:
    """Append one JSON record per NIXL transfer."""

    def __init__(self, path: str, *, tp_rank: int, backend: str):
        self.path = path
        self.tp_rank = tp_rank
        self.backend = backend
        self._lock = threading.Lock()
        self._dropped = 0
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._fh = open(path, "a", buffering=1)
        self._write(
            {
                "event": "open",
                "version": TRACE_VERSION,
                "backend": backend,
                "tp_rank": tp_rank,
                "pid": os.getpid(),
            }
        )
        logger.info("HiCacheNixl: tracing %s transfers to %s", backend, path)

    def _write(self, record: dict) -> None:
        record["t"] = time.time()
        line = json.dumps(record, separators=(",", ":"))
        try:
            with self._lock:
                if self._fh is not None:
                    self._fh.write(line + "\n")
        except Exception:
            # A trace is diagnostics: never let a full disk or a closed handle
            # take down a serving transfer. Count and report once at close.
            self._dropped += 1

    def record_transfer(
        self,
        *,
        direction: str,
        num_descs: int,
        num_bytes: int,
        elapsed_s: float,
        ok: bool,
    ) -> None:
        """One NIXL transfer. ``direction`` is READ (storage->pool) or WRITE."""
        self._write(
            {
                "event": "xfer",
                "dir": direction,
                "descs": num_descs,
                "bytes": num_bytes,
                "ms": round(elapsed_s * 1e3, 4),
                "ok": ok,
            }
        )

    def mark(self, name: str, **fields) -> None:
        """Record a named timeline marker (e.g. the first request of a run)."""
        self._write({"event": "mark", "name": name, **fields})

    def close(self) -> None:
        with self._lock:
            fh, self._fh = self._fh, None
        if fh is None:
            return
        if self._dropped:
            logger.warning(
                "HiCacheNixl xfer trace dropped %d records (write errors).",
                self._dropped,
            )
        try:
            fh.write(
                json.dumps({"event": "close", "t": time.time()}, separators=(",", ":"))
                + "\n"
            )
            fh.close()
        except Exception:
            pass
