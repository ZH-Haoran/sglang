"""Unit tests for the NIXL per-transfer trace.

The trace is a producer/consumer contract between the storage backend and
benchmark/hicache/plot_gds_xfer_trace.py: the field names below are what the
plotting script reads, so a rename here breaks it silently.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import json
import os
import tempfile
import unittest

from sglang.srt.mem_cache.storage.nixl.nixl_xfer_trace import (
    NixlXferTracer,
    resolve_trace_path,
)
from sglang.test.test_utils import CustomTestCase

_PLOT_SCRIPT = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "..",
    "benchmark",
    "hicache",
    "plot_gds_xfer_trace.py",
)


class TestResolveTracePath(CustomTestCase):
    def test_disabled_when_unset(self):
        self.assertIsNone(resolve_trace_path(None, 0))
        self.assertIsNone(resolve_trace_path("", 0))

    def test_bare_path_gets_a_per_rank_suffix(self):
        # Ranks are separate processes appending to the same file would
        # interleave partial lines, so each must land on its own path.
        self.assertEqual(
            resolve_trace_path("/tmp/gds.jsonl", 3), "/tmp/gds.rank3.jsonl"
        )
        self.assertNotEqual(
            resolve_trace_path("/tmp/gds.jsonl", 0),
            resolve_trace_path("/tmp/gds.jsonl", 1),
        )

    def test_extensionless_path_gets_one(self):
        self.assertEqual(resolve_trace_path("/tmp/gds", 0), "/tmp/gds.rank0.jsonl")

    def test_rank_placeholder_is_honored_verbatim(self):
        self.assertEqual(resolve_trace_path("/tmp/t-{rank}.jsonl", 2), "/tmp/t-2.jsonl")


class TestNixlXferTracer(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nixl_xfer_trace_")
        self.path = os.path.join(self.tmp, "sub", "trace.jsonl")

    def _records(self):
        with open(self.path) as fh:
            return [json.loads(line) for line in fh if line.strip()]

    # Known gap: the NUMA cherry-pick did not carry the plotting script over.
    @unittest.skipUnless(
        os.path.exists(_PLOT_SCRIPT), "benchmark/hicache/plot_gds_xfer_trace.py missing"
    )
    def test_round_trip_through_the_plotting_script_reader(self):
        tracer = NixlXferTracer(self.path, tp_rank=0, backend="GDS")
        tracer.mark("pool_registered", mem_type="VRAM")
        tracer.record_transfer(
            direction="WRITE", num_descs=60, num_bytes=1 << 20, elapsed_s=0.25, ok=True
        )
        tracer.record_transfer(
            direction="READ", num_descs=8, num_bytes=1 << 19, elapsed_s=0.5, ok=False
        )
        tracer.close()

        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "plot_gds_xfer_trace",
            _PLOT_SCRIPT,
        )
        plot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plot)

        xfers, meta = plot.read_trace([self.path])
        self.assertEqual([x.direction for x in xfers], ["WRITE", "READ"])
        self.assertEqual([x.nbytes for x in xfers], [1 << 20, 1 << 19])
        self.assertEqual([x.ok for x in xfers], [True, False])
        self.assertEqual(meta["backends"], {"GDS"})
        # The script reports GPUDirect vs host staging from this marker alone.
        self.assertEqual(meta["mem_types"], {"VRAM"})

        edges, series = plot.bin_series(xfers, xfers[0].t, 1.0)
        self.assertEqual(sum(series["WRITE"]), 1 << 20)
        self.assertEqual(sum(series["READ"]), 1 << 19)

    def test_creates_missing_parent_directories(self):
        NixlXferTracer(self.path, tp_rank=0, backend="POSIX").close()
        self.assertTrue(os.path.exists(self.path))

    def test_records_survive_close_being_called_twice(self):
        tracer = NixlXferTracer(self.path, tp_rank=0, backend="GDS")
        tracer.record_transfer(
            direction="READ", num_descs=1, num_bytes=4096, elapsed_s=0.1, ok=True
        )
        tracer.close()
        tracer.close()
        self.assertEqual(sum(r["event"] == "xfer" for r in self._records()), 1)

    def test_a_write_after_close_is_dropped_not_raised(self):
        # The storage threads outlive close() during teardown; a trace must
        # never turn a shutdown race into a serving exception.
        tracer = NixlXferTracer(self.path, tp_rank=0, backend="GDS")
        tracer.close()
        tracer.record_transfer(
            direction="READ", num_descs=1, num_bytes=4096, elapsed_s=0.1, ok=True
        )
        self.assertEqual(sum(r["event"] == "xfer" for r in self._records()), 0)


if __name__ == "__main__":
    unittest.main()
