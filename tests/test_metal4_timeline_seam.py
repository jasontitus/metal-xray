"""Tests for PR #6: Metal 4 sushi.timeline.v1 gpu.dispatch + live FC seam in stream-xray and analyze-trace."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from metal_xray import air_analyzer, cli, reporting, stream_xray, trace_analyzer


_TIERED_M4_MSL = """
#include <metal_stdlib>
using namespace metal;

constant uint CAP [[function_constant(0)]];
constant bool USE_SCALE [[function_constant(2)]];

kernel void k_m4_tiered(
    const device float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float tg2[1024];
    threadgroup float tg4[2048];
    threadgroup float tg9[4608];
    float v = 0.0f;
    if (CAP == 2) {
        tg2[tid] = x[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tg2[(tid + 1) & 1023];
    } else if (CAP == 4) {
        tg4[tid] = x[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tg4[(tid + 1) & 2047];
    } else {
        tg9[tid] = x[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tg9[(tid + 1) & 4095];
    }
    if (USE_SCALE) v *= 2.0f;
    out[tid] = v;
}
"""


def _sample_m4_jsonl() -> str:
    rows = [
        {"v": 1, "ts_ns": 1_000_000, "dur_ns": 2_000_000, "lane": "gpu", "event": "gpu.pass", "tid": "gpu0", "layer": -1, "bytes": 0, "meta": {"phase": 1}},
        {"v": 1, "ts_ns": 1_050_000, "dur_ns": 1_200_000, "lane": "gpu", "event": "gpu.dispatch", "tid": "gpu0", "layer": -1, "bytes": 0,
         "meta": {"kernel": "k_m4_tiered", "phase": 1, "grid": [64, 1, 1], "tg": [128, 1, 1], "groups": True,
                  "pso_max_threads": 1024, "pso_tg_bytes": 4096, "fc_flags": {"2": True}, "fc_ints": {"0": 2}}},
        {"v": 1, "ts_ns": 2_300_000, "dur_ns": 600_000, "lane": "gpu", "event": "gpu.dispatch", "tid": "gpu0", "layer": -1, "bytes": 0,
         "meta": {"kernel": "k_m4_tiered", "phase": 2, "grid": [32, 1, 1], "tg": [128, 1, 1], "groups": True,
                  "pso_max_threads": 768, "pso_tg_bytes": 8192, "fc_flags": {"2": False}, "fc_ints": {"0": 4}}},
        {"v": 1, "ts_ns": 3_000_000, "dur_ns": 1_000_000, "lane": "cpu", "event": "cpu.verify_build", "tid": "main", "layer": -1, "bytes": 0},
    ]
    return "\n".join(json.dumps(r) for r in rows) + "\n"


class TestMetal4TimelineSeam(unittest.TestCase):
    def test_stream_analyze_and_perfetto_with_m4_dispatches(self) -> None:
        events = stream_xray.parse_timeline_jsonl(_sample_m4_jsonl())
        report = stream_xray.analyze_stream_timeline(events)
        self.assertTrue(report["ok"])
        # Window is [0, 3_000_000] ns; gpu.pass is 2_000_000 ns (66.7%), must not double-count gpu.dispatch!
        self.assertAlmostEqual(report["critical_path"]["gpu_busy_ms"], 2.0, places=2)
        self.assertEqual(report["metal4_dispatch_count"], 2)
        m4k = report["metal4_kernels"]
        self.assertEqual(len(m4k), 2)
        self.assertEqual(m4k[0]["name"], "k_m4_tiered")
        self.assertEqual(m4k[0]["fc_values"], {0: 2, 2: True})
        self.assertEqual(m4k[0]["pso_static_tg_bytes"], 4096)
        self.assertEqual(m4k[1]["fc_values"], {0: 4, 2: False})
        self.assertEqual(m4k[1]["pso_static_tg_bytes"], 8192)

        md = reporting.format_stream_report(report, fmt="markdown")
        self.assertIn("Top Metal 4 Kernels (MTL4CounterHeap + Live FCs)", md)
        self.assertIn("4,096 B", md)
        self.assertIn("0=2,2=True", md)

        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "m4.pftrace.json"
            stream_xray.export_perfetto_trace(events, pf)
            data = json.loads(pf.read_text(encoding="utf-8"))
            t_names = [e["args"]["name"] for e in data["traceEvents"] if e.get("ph") == "M" and e.get("name") == "thread_name"]
            self.assertIn("gpu0-dispatches", t_names)
            disp_evs = [e for e in data["traceEvents"] if e.get("ph") == "X" and e.get("name") == "k_m4_tiered"]
            self.assertEqual(len(disp_evs), 2)

    def test_analyze_trace_consumes_m4_jsonl_live_fcs_without_manual_fc_flags(self) -> None:
        ir_probe, _, err = air_analyzer.compile_msl_to_air(
            _TIERED_M4_MSL, metal_std="metal3.1", allow_remote=False,
        )
        if not ir_probe:
            self.skipTest(f"local xcrun metal unavailable: {err}")
        ir_m4, _, _ = air_analyzer.compile_msl_to_air(
            _TIERED_M4_MSL, metal_std="metal4.0", allow_remote=False,
        )
        # Xcode 26+ supports `-std=metal4.0` (`m5_max_40c`); Xcode 16 (`macos-15` CI) supports `-std=metal3.1` (`m3_max_40c`, Apple9).
        target_chip = "m5_max_40c" if ir_m4 else "m3_max_40c"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "m4_tiered.metal").write_text(_TIERED_M4_MSL, encoding="utf-8")
            tl = root / "trace.jsonl"
            tl.write_text(_sample_m4_jsonl(), encoding="utf-8")

            # Zero --fc flags needed: Metal 4 timeline seam supplies live FCs for BOTH tiers!
            rep = trace_analyzer.analyze_trace_hotspots(
                tl, [root], chip_id=target_chip, allow_remote=False, summary_only=True,
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["unspecialized_fc_count"], 0)
            self.assertEqual(len(rep["hotspots"]), 2)
            h0, h1 = rep["hotspots"]
            self.assertEqual(h0["fc_status"], "SPECIALIZED")
            self.assertEqual(h0["fc_source"], "timeline_m4")
            self.assertEqual(h0["air"]["static_tg_bytes"], 4096)
            self.assertEqual(h0["air"]["pso_static_tg_bytes"], 4096)
            self.assertEqual(h0["air"]["pso_max_threads_per_tg"], 1024)

            self.assertEqual(h1["fc_status"], "SPECIALIZED")
            self.assertEqual(h1["fc_source"], "timeline_m4")
            self.assertEqual(h1["air"]["static_tg_bytes"], 8192)
            self.assertEqual(h1["air"]["pso_static_tg_bytes"], 8192)
            self.assertEqual(h1["air"]["pso_max_threads_per_tg"], 768)

            # Verify --phase filter via CLI selects only phase=2 (CAP=4 -> 8192 B)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main([
                    "analyze-trace", str(tl),
                    "--source-dir", str(root),
                    "--chip", target_chip,
                    "--phase", "2",
                    "--offline",
                    "--format", "markdown",
                ])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("8,192 B", out)
            self.assertNotIn("UNSPECIALIZED_FC", out)


if __name__ == "__main__":
    unittest.main()
