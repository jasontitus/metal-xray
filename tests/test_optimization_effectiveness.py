"""Regression tests for the optimization-effectiveness review."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import chip_profiles, cost_model, dispatch_profile, engine_diagnostics, reporting
from metal_xray import stream_xray, trace_analyzer
from metal_xray.air_analyzer import AIRKernelProfile


class OptimizationEffectivenessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "trace.json"
        self.air = AIRKernelProfile("hot", "fixture", "metal3.1", available=True, eligible_for_ranking=True)

    def analyze(self, data, **options):
        self.trace.write_text(json.dumps(data))
        with patch.object(trace_analyzer, "compile_msl_to_air", return_value=("IR", "fixture", None)), \
             patch.object(trace_analyzer, "parse_air_llvm_ir", return_value=self.air):
            return trace_analyzer.analyze_trace_hotspots(self.trace, [self.root], **options)

    def test_sort_before_truncation_and_validate_before_filtering(self):
        cold = {"name": "cold", "share": 0.05, "seconds": 0.05}
        hot = {"name": "hot", "share": 0.9, "seconds": 0.9}
        report = self.analyze({"kernels": [cold, hot]}, top=1)
        self.assertEqual(report["hotspots"][0]["name"], "hot")
        self.assertEqual(report["hotspots"][0]["max_gpu_speedup"], 10)
        for invalid in ({"name": "k", "share": 0}, {"name": "k", "seconds": 0},
                        dict(cold, share=1.1), dict(cold, seconds=False), dict(cold, grid=[True])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.analyze({"kernels": [hot, invalid]}, top=1)

    def dispatch(self):
        return dispatch_profile.parse_dispatch_report({
            "device_name": "Apple M2 Max", "total_gpu_ms": 10,
            "kernels": [{"name": "hot", "gpu_ms": 9, "calls": 3, "max_threads_per_tg": 384,
                         "static_tg_bytes": 0, "sample_grid": [2, 1, 1], "sample_tg": [48, 1, 1]}]})

    def test_dispatch_profile_joins_time_geometry_and_pipeline_without_invented_workload(self):
        data = self.dispatch()
        self.assertIn("PSO_THREAD_CAP(384<1024)", dispatch_profile.render_dispatch_markdown(data))
        unmatched = self.analyze(data)["hotspots"][0]
        self.assertEqual(unmatched["dispatch_pso"]["pso_max_threads_per_tg"], 384)
        self.assertEqual(unmatched["grid"], [2, 1, 1])
        (self.root / "k.metal").write_text("kernel void hot() {}")
        report = self.analyze(data, summary_only=True)
        self.assertEqual(report["total_seconds"], 0.01)
        self.assertEqual(report["chip"], "m2_max_38c")
        row = report["hotspots"][0]
        self.assertEqual((row["seconds"], row["share"], row["samples"], row["avg_us"]), (0.009, 0.9, 3, 3000))
        self.assertEqual(row["air"]["pso_max_threads_per_tg"], 384)
        self.assertEqual(row["air"]["pso_static_tg_bytes"], 0)
        self.assertIn("PARTIAL_SIMD_GROUP(threads=48)", row["dispatch_flags"])
        self.assertIn("SEVERE_CORE_UNDERFILL(2_TGs_on_38_cores)", row["dispatch_flags"])
        rendered = reporting.format_trace_analysis_report(report)
        self.assertIn("10.00x", rendered)
        self.assertIn("unroll(disable)", rendered)
        self.assertIn("cb_weighted", rendered)
        self.assertEqual(rendered.count("PSO_THREAD_CAP"), 1)

    def test_requested_per_op_does_not_prove_exact_attribution(self):
        raw = {"device_name": "Apple M2 Max", "total_gpu_ms": 1,
               "kernels": [{"name": "hot", "gpu_ms": 1, "calls": 100, "exact_cb_calls": 99}]}
        report = dispatch_profile.parse_dispatch_report(raw, per_op=True)
        self.assertEqual(report["attribution_mode"], "mixed_cb_weighted")
        self.assertIn("divided evenly", dispatch_profile.render_dispatch_markdown(report))

    def test_indirect_grid_and_missing_sram_stay_unknown(self):
        (self.root / "k.metal").write_text("kernel void hot() {}")
        report = dispatch_profile.parse_dispatch_report({
            "device_name": "Apple M2 Max", "total_gpu_ms": 1,
            "kernels": [{"name": "hot", "gpu_ms": 1, "calls": 2, "total_tgs": None,
                         "sample_grid": [0, 0, 0], "sample_tg": [32, 1, 1]}]})
        kernel = report["kernels"][0]
        self.assertIsNone(kernel["avg_tgs_per_call"])
        self.assertFalse(kernel["low_grid_warning"])
        self.assertIsNone(kernel["sram_note"])
        self.assertNotIn("0x0x0", dispatch_profile.render_dispatch_markdown(report))
        row = self.analyze(report)["hotspots"][0]
        self.assertEqual(row["samples"], 2)
        self.assertNotIn("grid", row)
        self.assertNotIn("dispatch_flags", row)
        self.assertIsNone(row["air"]["pso_static_tg_bytes"])

    def test_reflected_zero_and_absent_limits_are_distinct(self):
        self.air.static_tg_bytes = 18000
        self.assertTrue(reporting._hotspot_findings(self.air.to_dict(), chip="m2_max_38c"))
        self.air.pso_static_tg_bytes = 0
        self.assertFalse(reporting._hotspot_findings(self.air.to_dict(), chip="m2_max_38c"))

    def test_mixed_dispatch_metadata_cannot_supply_pipeline_or_geometry_findings(self):
        (self.root / "k.metal").write_text("kernel void hot() {}")
        data = self.dispatch()
        data["kernels"][0].update(mixed_pso=True, mixed_geometry=True)
        data = dispatch_profile.parse_dispatch_report(data)
        self.assertNotIn("PSO_THREAD_CAP", dispatch_profile.render_dispatch_markdown(data))
        row = self.analyze(data)["hotspots"][0]
        self.assertIsNone(row["air"]["pso_max_threads_per_tg"])
        self.assertIsNone(row["air"]["pso_static_tg_bytes"])
        self.assertNotIn("dispatch_flags", row)
        self.assertTrue(row["mixed_geometry"])
        self.assertTrue(row["mixed_pso"])

    def test_cross_family_dispatch_limits_withheld(self):
        (self.root / "k.metal").write_text("kernel void hot() {}")
        row = self.analyze(self.dispatch(), chip_id="m4_pro_14c")["hotspots"][0]
        self.assertIn("MISMATCH", row["pso_skipped_reason"])
        self.assertIsNone(row["air"]["pso_max_threads_per_tg"])
        self.assertNotIn("PSO_THREAD_CAP", str(row["dispatch_flags"]))

    def test_thread_dispatch_normalized_and_mixed_shapes_keep_total_time(self):
        meta = {"kernel": "k", "grid": [65, 1, 1], "tg": [32, 1, 1], "groups": False, "pso_max_threads": 384}
        event = {"event": "gpu.dispatch", "dur_ns": 10000, "meta": meta}
        row = stream_xray.summarize_metal4_dispatches([event])["kernels"][0]
        self.assertEqual(row["grid"], [3, 1, 1])
        second = dict(event, meta=dict(meta, groups=True, pso_max_threads=640))
        row = stream_xray.summarize_metal4_dispatches([event, second])["kernels"][0]
        self.assertTrue(row["mixed_geometry"])
        self.assertTrue(row["mixed_pso"])
        self.assertNotIn("grid", row)
        self.assertNotIn("pso_max_threads_per_tg", row)
        self.assertEqual(row["samples"], 2)
        self.assertEqual(row["share"], 1)

    def test_thread_cap_is_family_and_specialization_specific(self):
        self.air.pso_max_threads_per_tg = 384
        self.air.barriers_total = 2
        for chip, flagged in (("m1_mini_8c", True), ("m2_max_38c", True), ("m4_pro_14c", False),
                              ("m5_max_40c", False)):
            with self.subTest(chip=chip):
                result = cost_model.evaluate_kernel_cost(self.air, {"threads": [128]}, [{"M": 1}], chip)
                self.assertEqual("PSO_THREAD_CAP(384<1024)" in result.bottleneck_flags, flagged)
                digest = engine_diagnostics.digest_lines({"ok": True, "air": self.air, "chip": chip})
                self.assertEqual("PSO_THREAD_CAP" in digest[-2], flagged)
                sheet = chip_profiles.render_chip_idiom_sheet(chip_profiles.resolve_chip_profile(chip), "matmul")
                self.assertIn("XOR", sheet)
                self.assertNotIn("+8", sheet)
        self.air.unspecialized_fc = True
        self.assertFalse(any("PSO_THREAD_CAP" in flag for flag in
                             reporting._hotspot_findings(self.air.to_dict(), chip="m2_max_38c")))

    def test_reflected_limit_avoids_second_register_penalty(self):
        for chip in ("m2_max_38c", "m4_pro_14c"):
            profile = chip_profiles.resolve_chip_profile(chip)
            self.air.pso_max_threads_per_tg = 1024
            self.air.est_live_regs_32b = 12
            low = cost_model._compute_occupancy(self.air, 128, profile)
            self.air.est_live_regs_32b = 100
            self.assertEqual(low, cost_model._compute_occupancy(self.air, 128, profile))
