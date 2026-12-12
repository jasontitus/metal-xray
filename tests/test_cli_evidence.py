"""User-visible CLI failures must not claim usable optimization evidence."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import functools
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import air_analyzer
from metal_xray.cli import main


@functools.lru_cache(maxsize=1)
def _has_local_xcrun_metal() -> bool:
    if sys.platform != "darwin" or shutil.which("xcrun") is None:
        return False
    ident = air_analyzer._toolchain_identity()
    return bool(ident.get("compiler_path") and ident.get("compiler_version"))


class EvidenceCommandTests(unittest.TestCase):
    def invoke(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_unknown_chip_does_not_analyze_another_device(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "copy.metal"
            source.write_text("kernel void copy() {}\n")
            code, _, error = self.invoke([
                "analyze", str(source), "--chip", "not-a-real-chip", "--offline",
            ])
        self.assertEqual(code, 2)
        self.assertFalse(json.loads(error)["ok"])
        self.assertIn("not-a-real-chip", error)

    def test_source_dossier_requires_a_source(self):
        code, _, error = self.invoke(["dossier", "--phase", "turn2"])
        self.assertEqual(code, 2)
        self.assertIn("--kernel", json.loads(error)["error"])

    def test_empty_chip_selection_is_a_structured_error(self):
        code, _, error = self.invoke([
            "dossier", "--phase", "turn1", "--chips", " , ",
        ])
        self.assertEqual(code, 2)
        self.assertIn("chip", json.loads(error)["error"])

    def test_nonobject_counter_request_cannot_reach_runner(self):
        code, _, error = self.invoke(["counters", "[]"])
        self.assertEqual(code, 2)
        self.assertIn("JSON object", json.loads(error)["error"])

    def test_nonobject_abba_request_is_a_structured_failure(self):
        code, output, error = self.invoke(["abba", "[]"])
        self.assertEqual(code, 2)
        result = json.loads(error or output)
        self.assertFalse(result["ok"])
        self.assertIn("object", result["error"])

    def test_experiment_rejects_unsupported_manifest_version(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"version": 999}))
            code, output, error = self.invoke([
                "experiment", str(manifest),
                "--output", str(Path(directory) / "bundle"),
            ])
        self.assertEqual(code, 2)
        result = json.loads(error or output)
        self.assertIsNone(result.get("accepted_candidate"))
        self.assertFalse(result.get("ok", False))

    def test_capture_search_rejects_unknown_manifest_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "search.json"
            manifest.write_text(json.dumps({
                "version": 99,
                "cases": [{"id": "case", "pipeline": "pipeline_0",
                           "capture": {"path": "capture.json", "sha256": "0" * 64}}],
                "candidates": [{"id": "candidate", "hypothesis": "Reduce redundant work",
                                "source": {"path": "candidate.metal", "sha256": "1" * 64}}],
            }))
            database = root / "history.sqlite"
            code, output, error = self.invoke([
                "capture-search", str(manifest), "--output", str(root / "run"),
                "--database", str(database),
            ])
            self.assertEqual(code, 2)
            result = json.loads(error or output)
            self.assertFalse(result["ok"])
            self.assertIn("version", result["error"])
            self.assertFalse(database.exists())

    def test_optimizer_rejects_invalid_manifest_without_publishing_a_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "optimizer.json"
            manifest.write_text(json.dumps({"version": 99}))
            output = root / "run"
            code, stdout, stderr = self.invoke([
                "optimize-engine", str(manifest), "--output", str(output),
            ])
            self.assertEqual(code, 2)
            result = json.loads(stderr or stdout)
            self.assertFalse(result["ok"])
            self.assertTrue(result["error"])
            self.assertFalse(output.exists())

    def test_zig_selection_failures_never_reach_analysis_or_execution(self):
        sources = [
            (
                'var shader: []const u8 = "kernel void wrong() {}";',
                None, "no matching",
            ),
            (
                'const A = struct { const shader align(16) = "kernel void a() {}"; };'
                'const B = struct { const shader = "kernel void b() {}"; };',
                "shader", "ambiguous",
            ),
            (
                'const shader = @embedFile("missing.metal",);'
                'const other = "kernel void b() {}";',
                None, "ambiguous",
            ),
            (
                r'const shader = "\u{000006b}ernel void a() {}";'
                'const other = "kernel void b() {}";',
                None, "ambiguous",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "app.zig"
            baseline = Path(directory) / "baseline.metal"
            baseline.write_text("kernel void baseline() {}")
            for source, symbol, message in sources:
                path.write_text(source)
                selection = ["--zig-symbol", symbol] if symbol else []
                candidate_selection = ["--candidate-zig-symbol", symbol] if symbol else []
                commands = [
                    ["analyze", str(path), "--offline"] + selection,
                    ["dossier", "--kernel", str(path), "--phase", "turn2"] + selection,
                    ["diff-test", "--baseline", str(baseline), "--candidate", str(path),
                     "--function", "baseline", "--output-elements", "1",
                     "--buffer-elements", "{}", "--hosts", "local"] + candidate_selection,
                ]
                for command in commands:
                    with self.subTest(source=source, command=command), \
                            patch("metal_xray.cli.compile_msl_to_air",
                                  side_effect=AssertionError("ambiguous source reached compiler")), \
                            patch("metal_xray.cli.render_compact_turn2_digest",
                                  side_effect=AssertionError("ambiguous source reached dossier")), \
                            patch("metal_xray.cli.run_differential_micro_fuzz",
                                  side_effect=AssertionError("ambiguous source reached runner")):
                        code, output, error = self.invoke(command)
                        self.assertEqual(code, 2)
                        self.assertEqual(output, "")
                        result = json.loads(error)
                        self.assertFalse(result["ok"])
                        self.assertIn(message, result["error"])

    def test_capture_replay_and_benchmark_forward_math_mode_and_tolerance(self):
        tolerance_spec = {"buffers": {"0": {"dtype": "bf16", "atol": 1e-2, "rtol": 1e-2, "max_ulp": 2}}}
        seen = {}

        def fake_replay(bundle, **kwargs):
            seen["replay"] = (bundle, kwargs)
            return {"ok": True, "correctness_eligible": True}

        def fake_compare(bundle, **kwargs):
            seen["compare"] = (bundle, kwargs)
            return {"ok": True, "correctness_eligible": True}

        with patch("metal_xray.capture.replay_capture", side_effect=fake_replay), \
                patch("metal_xray.capture_benchmark.controlled_compare_capture", side_effect=fake_compare):
            code_r, out_r, err_r = self.invoke([
                "capture-replay", "bundle.json", "--candidate-source", "cand.metal",
                "--math-mode", "relaxed", "--tolerance", json.dumps(tolerance_spec),
            ])
            code_b, out_b, err_b = self.invoke([
                "capture-benchmark", "bundle.json", "--candidate-source", "cand.metal",
                "--math-mode", "fast", "--tolerance", json.dumps(tolerance_spec),
            ])
        self.assertEqual(code_r, 0, err_r)
        self.assertEqual(code_b, 0, err_b)
        self.assertEqual(seen["replay"][1]["math_mode"], "relaxed")
        self.assertEqual(seen["replay"][1]["tolerance"], tolerance_spec)
        self.assertEqual(seen["compare"][1]["math_mode"], "fast")
        self.assertEqual(seen["compare"][1]["tolerance"], tolerance_spec)
        self.assertTrue(json.loads(out_r)["ok"])
        self.assertTrue(json.loads(out_b)["ok"])

    def test_optimize_report_export_pr_cli_forwards_target_relpath(self):
        seen = {}

        def fake_summarize(path):
            seen["summarize"] = path
            return {"ok": True, "kind": "engine_summary"}

        def fake_export(path, output_dir, *, target_relpath=None):
            seen["args"] = (path, output_dir, target_relpath)
            return {"ok": True, "accepted_optimization": True, "export_dir": output_dir}

        with patch("metal_xray.optimization_report.summarize", side_effect=fake_summarize), \
                patch("metal_xray.optimization_report.export_pr_dossier", side_effect=fake_export):
            code, out, err = self.invoke([
                "optimize-report", "run-dir", "--export-pr", "pr-out",
                "--target-relpath", "mlx/backend/metal/kernels/sdpa.h",
            ])
        self.assertEqual(code, 0, err)
        self.assertEqual(seen["summarize"], "run-dir")
        self.assertEqual(seen["args"], ("run-dir", "pr-out", "mlx/backend/metal/kernels/sdpa.h"))
        self.assertTrue(json.loads(out)["ok"])
        code_bad, _, err_bad = self.invoke([
            "optimize-report", "run-dir", "--target-relpath", "mlx/backend/metal/kernels/sdpa.h",
        ])
        self.assertEqual(code_bad, 2)
        self.assertIn("--export-pr", json.loads(err_bad)["error"])

    def test_empty_string_flags_fail_with_exit_code_2(self):
        with patch("metal_xray.capture.replay_capture", side_effect=AssertionError("should not run")), \
                patch("metal_xray.capture_benchmark.controlled_compare_capture", side_effect=AssertionError("should not run")), \
                patch("metal_xray.optimization_report.summarize", side_effect=AssertionError("should not run")), \
                patch("metal_xray.optimization_report.export_pr_dossier", side_effect=AssertionError("should not run")):
            for argv in (
                ["capture-replay", "bundle.json", "--tolerance", ""],
                ["capture-replay", "bundle.json", "--tolerance", "   "],
                ["capture-benchmark", "bundle.json", "--tolerance", ""],
                ["optimize-report", "run-dir", "--export-pr", ""],
                ["optimize-report", "run-dir", "--target-relpath", ""],
                ["optimize-report", "run-dir", "--export-pr", "pr-out", "--target-relpath", ""],
            ):
                with self.subTest(argv=argv):
                    code, out, err = self.invoke(argv)
                    self.assertEqual(code, 2)
                    self.assertEqual(out, "")
                    self.assertFalse(json.loads(err)["ok"])

    def test_analyze_include_define_and_function_constant_specialization(self):
        from metal_xray.air_analyzer import (
            normalize_defines,
            normalize_include_dirs,
            parse_function_constants,
            specialize_function_constants,
        )

        # Unit validation checks (run on every platform including Linux CI)
        self.assertEqual(normalize_defines(["FOO", "BAR=42"]), ("FOO", "BAR=42"))
        for bad_def in ("", "-I/tmp", "1BAD", "FOO\x00BAR"):
            with self.subTest(bad_def=bad_def), self.assertRaises(ValueError):
                normalize_defines([bad_def])
        with self.assertRaises(ValueError):
            normalize_include_dirs(["/definitely/does/not/exist/metal-xray"])

        fc = parse_function_constants(["0=64", "2=true", "3=0.5"], {"1": 8})
        self.assertEqual(fc, {0: 64, 1: 8, 2: True, 3: 0.5})
        with self.assertRaises(ValueError):
            parse_function_constants(["0=64", "0=32"])
        with self.assertRaises(ValueError):
            parse_function_constants(["notanint=1"])

        src = (
            "// constant int COMMENTED [[function_constant(0)]];\n"
            "constant int FC_GS [[function_constant(0)]] = 32;\n"
            "constant bool FC_FAST [[function_constant(1)]];\n"
            "constant uint FC_OPT [[function_constant(2)]];\n"
            "constant bool HAS_FAST = is_function_constant_defined(FC_FAST);\n"
            "constant bool HAS_OPT = is_function_constant_defined(FC_OPT);\n"
        )
        spec, meta = specialize_function_constants(src, {0: 64, 1: True, 9: 1})
        self.assertIn("constant constexpr int FC_GS = 64;", spec)
        self.assertIn("constant constexpr bool FC_FAST = true;", spec)
        self.assertIn("constant bool HAS_FAST = true;", spec)
        self.assertIn("constant bool HAS_OPT = false;", spec)
        self.assertNotIn("FC_OPT [[function_constant", spec)
        self.assertIn("// constant int COMMENTED [[function_constant(0)]];", spec)
        self.assertEqual(meta["unmatched_indices"], [9])
        with self.assertRaises(ValueError):
            specialize_function_constants("constant uint FC_U [[function_constant(0)]];", {0: -1})
        with self.assertRaises(ValueError):
            specialize_function_constants("constant uint FC_U [[function_constant(0)]];", {0: True})

        if not _has_local_xcrun_metal():
            self.skipTest("xcrun metal compiler unavailable on this host/sandbox")

        # End-to-end local compile with -I, -D, and --fc eliminating dead branch & resolving FCs
        with tempfile.TemporaryDirectory() as directory:
            inc = Path(directory) / "inc"
            inc.mkdir()
            (inc / "my_fc.h").write_text(
                "constant int FC_BITS [[function_constant(0)]];\n"
                "constant bool FC_FAST [[function_constant(1)]];\n",
                encoding="utf-8",
            )
            kernel = Path(directory) / "k.metal"
            kernel.write_text(
                '#include <metal_stdlib>\n'
                '#include "my_fc.h"\n'
                'using namespace metal;\n'
                'kernel void fc_test(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], uint tid [[thread_position_in_grid]]) {\n'
                '  float v = x[tid] * float(MY_SCALE);\n'
                '  if (FC_BITS == 8 && FC_FAST) {\n'
                '    y[tid] = v + 1.0f;\n'
                '  } else {\n'
                '    y[tid] = metal::precise::sin(v);\n'
                '  }\n'
                '}\n',
                encoding="utf-8",
            )
            code, out, err = self.invoke([
                "analyze", str(kernel), "--offline",
                "--chip", "m2_max_38c",
                "-I", str(inc),
                "-D", "MY_SCALE=2",
                "--fc", "0=8",
                "--fc", "1=true",
                "--function", "fc_test",
            ])
            self.assertEqual(code, 0, err or out)
            parsed = json.loads(out)
            self.assertIsNone(parsed["compile_error"])
            ap = parsed["air_profile"]
            self.assertTrue(ap["eligible_for_ranking"])
            self.assertEqual(
                ap["compile_provenance"]["specialization_evidence"]["status"],
                "materialized_or_absent",
            )
            self.assertEqual(parsed["preprocessing"]["defines"], ["MY_SCALE=2"])
            self.assertEqual(parsed["preprocessing"]["function_constants"]["applied"]["FC_BITS"]["value"], 8)
            self.assertEqual(parsed["preprocessing"]["function_constants"]["applied"]["FC_FAST"]["value"], True)

if __name__ == "__main__":
    unittest.main()
