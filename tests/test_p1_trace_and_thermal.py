"""Unit & integration tests for P1 features: trace-to-AIR hotspot joining, actionable AIR details, and thermal/clock guards."""
from __future__ import annotations

import functools
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from metal_xray import air_analyzer, cli, engine_profile, reporting, thermal_guard, trace_analyzer


@functools.lru_cache(maxsize=1)
def _has_local_xcrun_metal() -> bool:
    if sys.platform != "darwin" or shutil.which("xcrun") is None:
        return False
    ident = air_analyzer._toolchain_identity()
    return bool(ident.get("compiler_path") and ident.get("compiler_version"))


class AirDiagnosticsAndMatchingTests(unittest.TestCase):
    def test_mangled_prefix_and_glob_matching_and_clean_kernel_errors(self):
        if not _has_local_xcrun_metal():
            self.skipTest("xcrun metal compiler unavailable on this host/sandbox")
        with tempfile.TemporaryDirectory() as directory:
            src = (
                "#include <metal_stdlib>\n"
                "using namespace metal;\n"
                "static inline float helper_add(float a, float b) { return a + b; }\n"
                "kernel void sushi_k_demo_16_1_2__u8_f16(device const uchar* w [[buffer(0)]], "
                "device const bfloat* x [[buffer(1)]], device bfloat* y [[buffer(2)]], "
                "constant uint& n [[buffer(3)]], uint tid [[thread_position_in_grid]]) {\n"
                "  threadgroup float tgm[2048];\n"
                "  tgm[(tid * 32u) & 2047u] = float(x[tid]);\n"
                "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "  float acc = 0.0f;\n"
                "  for (uint i = 0; i < n; ++i) {\n"
                "    acc = helper_add(acc, float(w[tid + i]) * float(x[tid + i]));\n"
                "  }\n"
                "  y[tid] = bfloat(acc + tgm[(tid * 32u) & 2047u]);\n"
                "}\n"
            )
            ir, backend, err = air_analyzer.compile_msl_to_air(src, metal_std="metal3.1", allow_remote=False)
            self.assertIsNotNone(ir, err)

            # Prefix match on __-mangled kernel name
            prof = air_analyzer.parse_air_llvm_ir(
                ir, function_name="sushi_k_demo_16_1_2", backend_tag=backend, metal_std="metal3.1", original_msl=src,
            )
            self.assertEqual(prof.function_name, "sushi_k_demo_16_1_2__u8_f16")
            self.assertTrue(prof.bank_conflict_details)
            self.assertEqual(prof.bank_conflict_details[0]["inner_dim"], 2048)
            self.assertEqual(prof.bank_conflict_details[0]["bank_stride_bytes"], 8192)
            self.assertIn("pad inner dim", prof.bank_conflict_details[0]["suggestion"])
            self.assertTrue(prof.loop_load_details)
            bufs = {row["buffer"] for row in prof.loop_load_details}
            self.assertTrue(bufs & {"w", "x"})

            # Glob match
            prof_glob = air_analyzer.parse_air_llvm_ir(
                ir, function_name="sushi_k_demo_*__u8_*", backend_tag=backend, metal_std="metal3.1", original_msl=src,
            )
            self.assertEqual(prof_glob.function_name, "sushi_k_demo_16_1_2__u8_f16")

            # Missing function lists entry kernels cleanly without _GLOBAL__ / _Z noise
            with self.assertRaises(ValueError) as ctx:
                air_analyzer.parse_air_llvm_ir(
                    ir, function_name="does_not_exist", backend_tag=backend, metal_std="metal3.1", original_msl=src,
                )
            msg = str(ctx.exception)
            self.assertIn("sushi_k_demo_16_1_2__u8_f16", msg)
            self.assertNotIn("_GLOBAL__", msg)


class AnalyzeTraceAndSummaryTests(unittest.TestCase):
    def invoke(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_analyze_trace_joins_xml_and_json_with_metal_sources(self):
        if not _has_local_xcrun_metal():
            self.skipTest("xcrun metal compiler unavailable on this host/sandbox")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src_dir = root / "shaders"
            src_dir.mkdir()
            kernel_file = src_dir / "hot.metal"
            kernel_file.write_text(
                "#include <metal_stdlib>\n"
                "using namespace metal;\n"
                "kernel void hot_demo__bf16(device const bfloat* x [[buffer(0)]], "
                "device bfloat* y [[buffer(1)]], constant uint& n [[buffer(2)]], "
                "uint tid [[thread_position_in_grid]]) {\n"
                "  float acc = 0.0f;\n"
                "  for (uint i = 0; i < n; ++i) acc += float(x[tid + i]);\n"
                "  y[tid] = bfloat(acc);\n"
                "}\n",
                encoding="utf-8",
            )
            xml_path = root / "shader-intervals.xml"
            xml_path.write_text(
                '<trace-query-result><node><schema name="metal-shader-profiler-intervals">'
                '<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>'
                '<col><mnemonic>name</mnemonic></col><col><mnemonic>process</mnemonic></col></schema>'
                '<row><start>100000000</start><duration>9000000</duration><name fmt="load_only (1)"/>'
                '<process id="p1" fmt="sushi (42)"><pid id="pid42">42</pid></process></row>'
                '<row><start>3000000000</start><duration>500000</duration><name fmt="hot_demo__bf16 (2)"/><process ref="p1"/></row>'
                '<row><start>3100000000</start><duration>100000</duration><name fmt="missing_kernel (3)"/><process ref="p1"/></row>'
                '</node></trace-query-result>',
                encoding="utf-8",
            )
            code, out, err = self.invoke([
                "analyze-trace", str(xml_path),
                "--chip", "m2_max_38c",
                "--start-after", "2.0",
                "--source-dir", str(src_dir),
                "--top", "5",
                "--summary",
                "--offline",
            ])
            self.assertEqual(code, 0, err or out)
            report = json.loads(out)
            self.assertEqual(report["analyzed_count"], 1)
            self.assertEqual(report["unmatched_count"], 1)
            self.assertEqual(report["hotspots"][0]["name"], "hot_demo__bf16")
            self.assertEqual(report["hotspots"][0]["status"], "ok")
            self.assertEqual(report["hotspots"][0]["air"]["max_vec_load_bytes"], 2)
            self.assertEqual(report["hotspots"][1]["status"], "source_not_found")

            # Also verify analyze --summary returns exit 0 on clean compile
            code2, out2, err2 = self.invoke([
                "analyze", str(kernel_file), "--chip", "m2_max_38c", "--function", "hot_demo", "--summary", "--offline",
            ])
            self.assertEqual(code2, 0, err2 or out2)
            parsed2 = json.loads(out2)
            self.assertEqual(parsed2["summary"]["function_name"], "hot_demo__bf16")
            self.assertIn("loop_load_details", parsed2["summary"])


class ThermalGuardTests(unittest.TestCase):
    def test_parse_macmon_and_clock_drift_and_thermal_gate(self):
        sample_line = json.dumps({
            "gpu_usage": [1619, 0.95],
            "gpu_power": 54.2,
            "cpu_power": 11.4,
            "temp": {"gpu_temp_avg": 46.5, "cpu_temp_avg": 44.2},
            "memory": {"swap_usage": 1073741824},
        })
        parsed = thermal_guard.parse_macmon_json_line(sample_line)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed["gpu_mhz"], 1619.0)
        self.assertAlmostEqual(parsed["gpu_temp_c"], 46.5)
        self.assertAlmostEqual(parsed["swap_gb"], 1.0)

        summary = thermal_guard.summarize_telemetry_samples([
            {"gpu_mhz": 1619.0, "gpu_temp_c": 46.0, "cpu_temp_c": 44.0, "gpu_power_w": 50.0, "cpu_power_w": 10.0, "swap_gb": 0.5},
            {"gpu_mhz": 1615.0, "gpu_temp_c": 58.0, "cpu_temp_c": 55.0, "gpu_power_w": 60.0, "cpu_power_w": 12.0, "swap_gb": 0.75},
        ])
        self.assertTrue(summary["available"])
        self.assertEqual(summary["gpu_mhz_median"], 1617.0)
        self.assertEqual(summary["gpu_temp_peak_c"], 58.0)

        ok_drift = thermal_guard.evaluate_clock_drift([1619.0, 1618.0], [1615.0, 1619.0], max_drift_mhz=25.0)
        self.assertTrue(ok_drift["clock_valid"])
        self.assertNotIn("warning", ok_drift)

        bad_drift = thermal_guard.evaluate_clock_drift([1619.0], [1560.0], max_drift_mhz=25.0)
        self.assertFalse(bad_drift["clock_valid"])
        self.assertIn("warning", bad_drift)

        # wait_thermal_gate retries until cool
        samples = iter([
            {"gpu_temp_c": 55.0, "cpu_temp_c": 48.0},
            {"gpu_temp_c": 47.0, "cpu_temp_c": 45.0},
        ])
        with patch.object(thermal_guard, "read_macmon_sample", side_effect=lambda **kw: next(samples)), \
             patch.object(thermal_guard.time, "sleep", return_value=None):
            gate = thermal_guard.wait_thermal_gate(50.0, timeout_s=30.0, poll_s=0.1)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["gpu_temp_c"], 47.0)

        # Unavailable macmon degrades cleanly
        with patch.object(thermal_guard, "read_macmon_sample", return_value=None):
            unavail = thermal_guard.wait_thermal_gate(50.0)
        self.assertFalse(unavail["available"])
        self.assertFalse(unavail["passed"])

        # Sensorless macmon sample (no die temps) returns available=False immediately without looping 180s
        with patch.object(thermal_guard, "read_macmon_sample", return_value={"gpu_mhz": 1500.0}):
            no_temp = thermal_guard.wait_thermal_gate(50.0, timeout_s=30.0, poll_s=1.0)
        self.assertFalse(no_temp["available"])
        self.assertFalse(no_temp["passed"])
        self.assertIn("temperature", no_temp["reason"])

    def test_cli_llmprobe_forwards_thermal_gate_flags(self):
        seen = {}

        def fake_abba(*args, **kwargs):
            seen["args"] = args
            seen["kwargs"] = kwargs
            return {"ok": True, "mode": "abba"}

        with patch("metal_xray.llmprobe_runner.run_llmprobe_abba", side_effect=fake_abba):
            out = io.StringIO()
            with tempfile.TemporaryDirectory() as directory, redirect_stdout(out):
                code = cli.main([
                    "llmprobe",
                    "--baseline-cmd", "base --port {port}",
                    "--candidate-cmd", "cand --port {port}",
                    "--thermal-gate", "50",
                    "--max-clock-drift-mhz", "20",
                    "--output", str(Path(directory) / "run"),
                ])
        self.assertEqual(code, 0)
        self.assertEqual(seen["kwargs"]["thermal_gate_c"], 50.0)
        self.assertEqual(seen["kwargs"]["max_clock_drift_mhz"], 20.0)


class ReportingAndSushiLogTelemetryTests(unittest.TestCase):
    def test_phi_loop_pointer_attributes_buffer_names(self):
        if not _has_local_xcrun_metal():
            self.skipTest("xcrun metal compiler unavailable on this host/sandbox")
        src = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void phi_buf_demo(device const uint* w [[buffer(0)]], "
            "device const bfloat* x [[buffer(1)]], device bfloat* y [[buffer(2)]], "
            "constant int& K [[buffer(3)]], uint tid [[thread_position_in_grid]]) {\n"
            "  const device uchar* wp = (const device uchar*)w + tid * 8;\n"
            "  const device bfloat* xp = x + tid * 8;\n"
            "  float acc = 0.0f;\n"
            "  for (int k = 0; k < K; k += 256) {\n"
            "    acc += float(xp[0]) * float(wp[0]);\n"
            "    wp += 256;\n"
            "    xp += 256;\n"
            "  }\n"
            "  y[tid] = bfloat(acc);\n"
            "}\n"
        )
        ir, backend, err = air_analyzer.compile_msl_to_air(src, metal_std="metal3.1", allow_remote=False)
        self.assertIsNotNone(ir, err)
        prof = air_analyzer.parse_air_llvm_ir(
            ir, function_name="phi_buf_demo", backend_tag=backend, metal_std="metal3.1", original_msl=src,
        )
        bufs = {row["buffer"] for row in prof.loop_load_details}
        self.assertIn("w", bufs)
        self.assertIn("x", bufs)
        self.assertNotIn("<unknown>", bufs)

    def test_sushi_engine_log_parser_and_steady_state_advisor(self):
        sample_log = (
            "12.618   [mtp-trace] rounds=32 avg_ms draft=0.04 sync=0.00 ext=0.00 verify=5.88 corr=0.01 "
            "eval=15.42 hist=0.02 commit=0.06 predraft=0.63 gap=0.03 total=22.07 | m_avg=6.31 "
            "| sub_ms build=5.88 ple=0.00 ple_sync=0.00 dispatch=0.43 wait=14.99 chain=0.03\n"
            "13.848   [engine] GPU busy 1851 ms, idle between passes 176 ms (91% busy) since the last request's line req=3\n"
            "13.848   [spec-stats] mode=mtp attempts=70 accepts=357 avg_per_round=5.10 per_draft_pct=85.0% depth=6\n"
            "14.014 [bench] code 4096 repeat: restored 4065, new 31, prefill 381 tok/s, ttft 0.13 s, decode 267.6 tok/s, mode mtp\n"
        )
        tel = engine_profile.parse_sushi_engine_log(sample_log)
        self.assertEqual(tel["gpu_busy_pct"], 91)
        self.assertEqual(tel["gpu_busy_ms"], 1851)
        self.assertEqual(tel["gpu_idle_ms"], 176)
        self.assertEqual(tel["mtp_trace"]["build_ms"], 5.88)
        self.assertEqual(tel["mtp_trace"]["wait_ms"], 14.99)
        self.assertEqual(tel["spec_stats"]["mode"], "mtp")
        self.assertEqual(tel["decode_tok_s"], 267.6)

        buckets = [
            {"start_s": 0.0, "end_s": 2.0, "total_ms": 80.0, "samples": 100, "top_kernels": [{"name": "sushi_ops_red_u8", "share": 0.9}]},
            {"start_s": 2.0, "end_s": 4.0, "total_ms": 60.0, "samples": 120, "top_kernels": [{"name": "affine_quantize_fc_bfloat16_t", "share": 0.5}]},
            {"start_s": 4.0, "end_s": 6.0, "total_ms": 180.0, "samples": 9000, "top_kernels": [{"name": "sushi_exl3_rows_nax_16_1_2", "share": 0.25}]},
        ]
        self.assertEqual(engine_profile.suggest_steady_state_start(buckets), 4.0)

    def test_markdown_and_table_formatters_and_report_md_cli(self):
        self.assertIn("4 TG/c", reporting.tg_occupancy_tier(8192))
        self.assertIn("+1B over 8KiB!", reporting.tg_occupancy_tier(8193))
        self.assertIn("2 TG/c", reporting.tg_occupancy_tier(16384))
        self.assertIn("1 TG/c", reporting.tg_occupancy_tier(24064))
        self.assertIn(">32 KiB limit!", reporting.tg_occupancy_tier(40960))
        self.assertEqual(reporting.short_kernel_name("__mlx_sdpa"), "__mlx_sdpa")
        self.assertEqual(reporting.short_kernel_name("__mlx_sdpa__bf16"), "__mlx_sdpa")

        # Verify shader-profile Markdown formatter includes buckets & engine telemetry (runs on Linux CI too)
        sp_md = reporting.format_shader_profile_report({
            "ok": True,
            "total_seconds": 0.98,
            "matched_rows": 49807,
            "kernels": [{"name": "sushi_k_sushi_exl3_rows_nax_16_1_2__u8", "share": 0.2628, "seconds": 0.2578, "samples": 3513, "avg_us": 73.4}],
            "buckets": [{"start_s": 4.0, "end_s": 6.0, "total_ms": 180.0, "samples": 9000, "top_kernels": [{"name": "sushi_k_sushi_exl3_rows_nax_16_1_2__u8", "share": 0.26}]}],
            "suggested_steady_state_start_s": 4.0,
            "engine_telemetry": {"gpu_busy_pct": 91, "gpu_busy_ms": 1851, "gpu_idle_ms": 176, "decode_tok_s": 267.6},
            "telemetry": {"available": True, "gpu_mhz_median": 1619.0, "gpu_mhz_min": 1615.0, "gpu_temp_start_c": 41.0, "gpu_temp_peak_c": 56.0, "cpu_temp_peak_c": 54.0},
        }, fmt="markdown")
        self.assertIn("Shader Profile", sp_md)

        # Verify trace_analyzer does not cross-wire mismatched __dtype specializations and marks ok=False when analyzed_count==0
        with tempfile.TemporaryDirectory() as tmp_idx:
            troot = Path(tmp_idx)
            (troot / "mm.metal").write_text("[[kernel]] void my_matmul__fp32() {}\n// kernel void fake_comment() {}\n", encoding="utf-8")
            idx_map = trace_analyzer.index_metal_sources([troot])
            self.assertIn("my_matmul__fp32", idx_map)
            self.assertNotIn("fake_comment", idx_map)
            p_mismatch, _ = trace_analyzer._resolve_kernel_source("my_matmul__int4", idx_map)
            self.assertIsNone(p_mismatch)
            tjson = troot / "t.json"
            tjson.write_text(json.dumps({"kernels": [{"name": "my_matmul__int4", "share": 1.0, "seconds": 0.1, "samples": 1}]}), encoding="utf-8")
            unmatched_rep = trace_analyzer.analyze_trace_hotspots(tjson, [troot], chip_id="m2_max_38c")
            self.assertFalse(unmatched_rep["ok"])
            self.assertEqual(unmatched_rep["analyzed_count"], 0)

        if not _has_local_xcrun_metal():
            self.skipTest("xcrun metal compiler unavailable on this host/sandbox")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kernel_file = root / "demo.metal"
            kernel_file.write_text(
                "#include <metal_stdlib>\n"
                "using namespace metal;\n"
                "kernel void demo_hot__bf16(device const bfloat* x [[buffer(0)]], "
                "device bfloat* y [[buffer(1)]], constant uint& n [[buffer(2)]], "
                "uint tid [[thread_position_in_grid]]) {\n"
                "  float acc = 0.0f;\n"
                "  for (uint i = 0; i < n; ++i) acc += float(x[tid + i]);\n"
                "  y[tid] = bfloat(acc);\n"
                "}\n",
                encoding="utf-8",
            )
            trace_json = root / "shader-profile.json"
            trace_json.write_text(json.dumps({
                "ok": True,
                "total_seconds": 0.5,
                "matched_rows": 100,
                "kernels": [{"name": "demo_hot__bf16", "share": 0.42, "seconds": 0.21, "samples": 100, "avg_us": 2100.0}],
            }), encoding="utf-8")
            md_out = root / "report.md"

            # Verify --source-dir accepts an individual .metal file, --format markdown, and --report-md
            out = io.StringIO()
            with redirect_stdout(out):
                code = cli.main([
                    "analyze-trace", str(trace_json),
                    "--chip", "m2_max_38c",
                    "--source-dir", str(kernel_file),
                    "--format", "markdown",
                    "--report-md", str(md_out),
                    "--offline",
                ])
            self.assertEqual(code, 0)
            rendered = out.getvalue()
            self.assertIn("### Trace Hotspot Forensics", rendered)
            self.assertIn("`demo_hot`", rendered)
            self.assertTrue(md_out.is_file())
            self.assertIn("42.00%", md_out.read_text(encoding="utf-8"))

            # Verify analyze --format table exits 0 cleanly
            out2 = io.StringIO()
            with redirect_stdout(out2):
                code2 = cli.main(["analyze", str(kernel_file), "--chip", "m2_max_38c", "--function", "demo_hot", "--format", "table", "--offline"])
            self.assertEqual(code2, 0)
            self.assertIn("AIR Analysis: demo_hot__bf16", out2.getvalue())
        self.assertIn("### Shader Profile", sp_md)
        self.assertIn("--start-after 4.0", sp_md)
        self.assertIn("GPU busy 91%", sp_md)
        self.assertIn("1619.0 MHz", sp_md)


if __name__ == "__main__":
    unittest.main()
