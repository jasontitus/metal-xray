"""Control gates must reject incorrect or incomplete replay evidence."""
from __future__ import annotations

import copy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import capture as capture_api, capture_provenance

from metal_xray.capture_benchmark import _evaluate, controlled_compare_capture


class TestCaptureBenchmark(unittest.TestCase):
    def evidence(self, *, speedup=1.2, candidate=True, correctness_mode="byte_exact",
                 tolerance=None, observed_error=None, effective_compile_options=None):
        phases = {}
        for phase in ("before", "measurement", "after"):
            rows = []
            for round_index in range(5):
                order = (0, 1, 1, 0) if round_index % 2 == 0 else (1, 0, 0, 1)
                for position, index in enumerate(order):
                    rows.append({"round": round_index, "position": position, "candidate_index": index,
                                 "phase": "measurement", "ok": True, "correctness_eligible": True,
                                 "timing_ok": True, "gpu_us": 100 / speedup if phase == "measurement" and index else 100,
                                 "mismatch_count": 0, "bytes_checked": 2048,
                                 "step_results": [{"step": step, "ok": True, "bytes_checked": 1024,
                                                   "mismatch_count": 0} for step in range(2)],
                                 "thermal_state_before": "nominal", "thermal_state_after": "nominal"})
            phases[phase] = {"ordered_samples": rows, "device": {
                "name": "test-device", "registry_id": 123,
                "thermal_state_before": "nominal", "thermal_state_after": "nominal", "low_power_mode": False}}
        return {"ok": True, "correctness_eligible": True,
                "correctness_mode": correctness_mode,
                "tolerance": tolerance,
                "observed_error": observed_error or {"max_abs_err": 0.0, "max_rel_err": 0.0,
                                                     "max_ulp_err": 0, "elements_differing": 0},
                "effective_compile_options": effective_compile_options,
                "benchmark": {"rounds": 5, "candidate_supplied": candidate, "phases": phases}}

    def evaluate(self, raw, *, candidate=True, expected_tolerance=None, expected_math_mode=None,
                 math_mode_override_note=False):
        return _evaluate(raw, rounds=5, coverage={0: 1024, 1: 1024}, candidate_supplied=candidate,
                         provenance={"runner_sha256": "1" * 64, "runner_source_sha256": "2" * 64,
                                     "compiler": "test compiler", "sdk": "test SDK"},
                         expected_tolerance=expected_tolerance,
                         expected_math_mode=expected_math_mode,
                         math_mode_override_note=math_mode_override_note)

    def test_correct_candidate_uses_paired_interval_and_controls(self):
        report = self.evaluate(self.evidence())
        self.assertTrue(report["eligible"], report)
        self.assertEqual(report["verdict"], "GPU_TIMESTAMP_VERIFIED_FASTER")
        self.assertAlmostEqual(report["gpu_speedup"], 1.2)
        self.assertEqual(report["uncertainty"]["method"], "paired_round_log_bootstrap")
        self.assertNotIn("accepted_optimization", report)
        self.assertNotIn("served_acceptance", report)

    def test_any_incorrect_sample_rejects_even_if_aggregate_claims_success(self):
        for field, value in (("correctness_eligible", False), ("mismatch_count", 1),
                             ("bytes_checked", 1024), ("timing_ok", False)):
            with self.subTest(field=field):
                raw = self.evidence()
                raw["benchmark"]["phases"]["measurement"]["ordered_samples"][7][field] = value
                report = self.evaluate(raw)
                self.assertFalse(report["eligible"], report)
                self.assertEqual(report["verdict"], "EVIDENCE_FAILED")

    def test_missing_or_duplicated_step_oracle_cannot_mask_intermediate_error(self):
        for mutation in ("missing", "duplicate", "mismatch"):
            with self.subTest(mutation=mutation):
                raw = self.evidence()
                checks = raw["benchmark"]["phases"]["measurement"]["ordered_samples"][2]["step_results"]
                if mutation == "missing":
                    checks.pop(0)
                elif mutation == "duplicate":
                    checks[1] = copy.deepcopy(checks[0])
                else:
                    checks[0]["mismatch_count"] = 1
                self.assertFalse(self.evaluate(raw)["eligible"])

    def test_order_thermal_drift_and_failed_controls_reject_apparent_win(self):
        for mutation in ("order", "thermal", "drift", "control", "device", "nan"):
            with self.subTest(mutation=mutation):
                raw = self.evidence()
                phases = raw["benchmark"]["phases"]
                if mutation == "order":
                    phases["measurement"]["ordered_samples"][0]["candidate_index"] = 1
                elif mutation == "thermal":
                    phases["measurement"]["ordered_samples"][0]["thermal_state_after"] = "serious"
                elif mutation == "drift":
                    for row in phases["after"]["ordered_samples"]:
                        row["gpu_us"] *= 1.1
                elif mutation == "control":
                    for row in phases["before"]["ordered_samples"]:
                        if row["candidate_index"]:
                            row["gpu_us"] *= 0.95
                elif mutation == "device":
                    phases["after"]["device"]["registry_id"] = 456
                else:
                    phases["measurement"]["ordered_samples"][0]["gpu_us"] = float("nan")
                self.assertFalse(self.evaluate(raw)["eligible"])

    def test_control_only_never_becomes_candidate_win(self):
        report = self.evaluate(self.evidence(candidate=False), candidate=False)
        self.assertEqual(report["verdict"], "CONTROL_ONLY")

    def test_regression_and_parity_are_not_wins(self):
        for speedup, verdict in ((0.8, "REGRESSION"), (1.0, "INCONCLUSIVE")):
            self.assertEqual(self.evaluate(self.evidence(speedup=speedup))["verdict"], verdict)

    def test_too_few_rounds_reject_before_bundle_access(self):
        with self.assertRaisesRegex(ValueError, "rounds"):
            controlled_compare_capture("does-not-exist", rounds=4)

    def run_budget_case(self, durations, *, prepare=False):
        clock = [100.0]
        self.budget_clock = clock
        self.native_executions = []
        def spend(stage, timeout=None):
            duration = durations.get(stage, 0)
            if timeout is not None and duration > timeout:
                clock[0] += timeout
                raise TimeoutError(stage + " exceeded shared deadline")
            clock[0] += duration
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            bundle = root / "capture.json"
            bundle.write_text("{}")
            replay = root / "replay"
            replay.write_bytes(b"runner")
            (root / "receipt.json").write_text(json.dumps({"identity": {
                "sources": {"capture_replay.mm": "2" * 64}, "compiler_version": "test", "sdk": "test"}}))
            captured = {
                "libraries": [{"id": "library", "kind": "metallib", "artifact": {"sha256": "a" * 64}}],
                "pipelines": [{"id": "pipeline", "library": "library", "function": "kernel", "constants": []}],
                "steps": [{"pipeline": "pipeline"}, {"pipeline": "pipeline"}],
                "buffers": [{"size_bytes": 1024}],
                "checkpoints": [{"step": step, "buffers": [{"expected": {"size_bytes": 1024}}]} for step in range(2)]}
            candidate = {"library_kind": "metallib", "artifact": str(root / "candidate.metallib"),
                         "sha256": "b" * 64, "metadata": {"baseline_sha256": "a" * 64,
                         "entrypoint": "kernel", "constants": []}}
            def validate(*args, **kwargs):
                spend("validation")
                return captured
            def prepare_candidate(*args, timeout):
                spend("prepare", timeout)
                return candidate
            def verify_candidate(*args, timeout):
                spend("verify", timeout)
                return candidate
            def build(*args, timeout):
                spend("build", timeout)
                return {"replay": replay}
            def execute(command, *, timeout, **kwargs):
                self.native_executions.append(command)
                spend("native", timeout)
                return subprocess.CompletedProcess(command, 0, json.dumps(self.evidence()), "")
            def evaluate(*args, **kwargs):
                result = _evaluate(*args, **kwargs)
                spend("analysis")
                return result
            stack.enter_context(patch("time.monotonic", side_effect=lambda: clock[0]))
            stack.enter_context(patch.dict(os.environ, {"INKLING_GPU_LOCK_HELD": "1"}))
            stack.enter_context(patch.object(capture_api, "validate_capture", side_effect=validate))
            stack.enter_context(patch.object(capture_api, "build_capture_tools", side_effect=build))
            stack.enter_context(patch.object(capture_api, "_owned", side_effect=execute))
            stack.enter_context(patch.object(capture_provenance, "prepare_candidate", side_effect=prepare_candidate))
            stack.enter_context(patch.object(capture_provenance, "verify_candidate", side_effect=verify_candidate))
            stack.enter_context(patch("metal_xray.capture_benchmark._evaluate", side_effect=evaluate))
            options = ({"candidate_source": root / "candidate.metal", "provenance_manifest": root / "provenance.json",
                        "candidate_output": root / "prepared"} if prepare else {"candidate_manifest": root / "candidate.json"})
            return controlled_compare_capture(bundle, pipeline="pipeline", timeout=10, **options)

    def test_validation_and_compilation_share_one_deadline(self):
        cases = [
            ({"validation": 10}, False),
            ({"validation": 1, "prepare": 7, "verify": 4}, True),
            ({"validation": 1, "verify": 10}, False),
            ({"validation": 1, "verify": 2, "build": 8}, False),
        ]
        for durations, prepare in cases:
            with self.subTest(durations=durations):
                with self.assertRaises(TimeoutError):
                    self.run_budget_case(durations, prepare=prepare)
                self.assertEqual(self.native_executions, [])
                self.assertLessEqual(self.budget_clock[0], 110)

    def test_native_execution_receives_only_unused_compilation_budget(self):
        report = self.run_budget_case({"validation": 1, "prepare": 2, "verify": 2, "build": 2, "native": 4}, prepare=True)
        self.assertFalse(report["eligible"], report)
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        self.assertEqual(self.budget_clock[0], 110)
        self.assertEqual(len(self.native_executions), 1)

    def test_report_analysis_cannot_promote_expired_measurements(self):
        report = self.run_budget_case({"validation": 1, "verify": 2, "build": 2, "native": 4, "analysis": 2})
        self.assertFalse(report["eligible"], report)
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        self.assertIsNone(report["gpu_speedup"])

    def test_preparation_verification_and_execution_fit_shared_budget(self):
        report = self.run_budget_case({"validation": 1, "prepare": 1, "verify": 2, "build": 2, "native": 3}, prepare=True)
        self.assertTrue(report["eligible"], report)
        self.assertEqual(self.budget_clock[0], 109)

    def test_byte_exact_caller_fails_closed_on_tolerant_or_missing_mode(self):
        for mutation in ("tolerant", "missing_mode", "stray_tolerance"):
            with self.subTest(mutation=mutation):
                if mutation == "tolerant":
                    tol = {"buffers": {"out": {"dtype": "bf16", "atol": 0.0, "rtol": 0.0, "max_ulp": 1}}}
                    raw = self.evidence(correctness_mode="typed_tolerance", tolerance=tol)
                elif mutation == "missing_mode":
                    raw = self.evidence()
                    del raw["correctness_mode"]
                else:
                    raw = self.evidence(tolerance={"buffers": {"out": {"dtype": "f32", "atol": 1e-4, "rtol": 0.0}}})
                report = self.evaluate(raw)
                self.assertFalse(report["eligible"], report)
                self.assertEqual(report["verdict"], "EVIDENCE_FAILED")

    def test_typed_tolerance_propagates_metadata_and_updates_limitation(self):
        tol = {"buffers": {"out": {"dtype": "bf16", "atol": 1e-3, "rtol": 0.0, "max_ulp": 1}}}
        obs = {"max_abs_err": 5e-4, "max_rel_err": 1e-3, "max_ulp_err": 1, "elements_differing": 3}
        raw = self.evidence(correctness_mode="typed_tolerance", tolerance=tol, observed_error=obs)
        report = self.evaluate(raw, expected_tolerance=tol)
        self.assertTrue(report["eligible"], report)
        self.assertEqual(report["correctness_mode"], "typed_tolerance")
        self.assertEqual(report["tolerance"], tol)
        self.assertEqual(report["observed_error"], obs)
        self.assertIn("Typed numeric tolerance applied to declared output buffers; not byte-exact.", report["limitations"])
        self.assertNotIn("Exact allocation bytes include padding; no tensor semantics are inferred.", report["limitations"])
        # Mismatched tolerance bounds must fail closed
        wider = {"buffers": {"out": {"dtype": "bf16", "atol": 1e-2, "rtol": 0.0, "max_ulp": 1}}}
        raw_wider = self.evidence(correctness_mode="typed_tolerance", tolerance=wider, observed_error=obs)
        self.assertFalse(self.evaluate(raw_wider, expected_tolerance=tol)["eligible"])

    def test_math_mode_override_verified_and_fails_closed_on_metallib(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            bundle = root / "capture.json"
            bundle.write_text("{}")
            replay = root / "replay"
            replay.write_bytes(b"runner")
            (root / "receipt.json").write_text(json.dumps({"identity": {
                "sources": {"capture_replay.mm": "2" * 64}, "compiler_version": "test", "sdk": "test"}}))
            source_captured = {
                "libraries": [{"id": "lib", "kind": "source", "math_mode": "fast", "language_version": 262145,
                               "artifact": {"sha256": "a" * 64}}],
                "pipelines": [{"id": "pipeline", "library": "lib", "function": "kernel", "constants": []}],
                "steps": [{"pipeline": "pipeline"}, {"pipeline": "pipeline"}],
                "buffers": [{"id": "out", "size_bytes": 1024}],
                "checkpoints": [{"step": step, "buffers": [{"expected": {"size_bytes": 1024}}]} for step in range(2)],
            }
            requests = []
            def execute(command, *, input, timeout, **kwargs):
                req = json.loads(input)
                requests.append(req)
                eff = {"math_mode": req["compile_options"]["math_mode"], "language_version": 262145}
                return subprocess.CompletedProcess(
                    command, 0,
                    json.dumps(self.evidence(candidate=False, effective_compile_options=eff)),
                    "",
                )
            stack.enter_context(patch.dict(os.environ, {"INKLING_GPU_LOCK_HELD": "1"}))
            stack.enter_context(patch.object(capture_api, "validate_capture", return_value=source_captured))
            stack.enter_context(patch.object(capture_api, "build_capture_tools", return_value={"replay": replay}))
            stack.enter_context(patch.object(capture_api, "_owned", side_effect=execute))
            report = controlled_compare_capture(bundle, math_mode="safe")
            self.assertTrue(report["eligible"], report)
            self.assertEqual(requests[-1]["compile_options"], {"math_mode": "safe"})
            self.assertEqual(report["effective_compile_options"]["math_mode"], "safe")
            self.assertTrue(any("math_mode overridden to 'safe'" in note for note in report["limitations"]))

            # Fail closed if native echoes wrong math_mode
            bad_raw = self.evidence(candidate=False, effective_compile_options={"math_mode": "fast", "language_version": 262145})
            self.assertFalse(self.evaluate(bad_raw, candidate=False, expected_math_mode="safe")["eligible"])

            # Fail closed on metallib captures before native execution
            metallib_captured = copy.deepcopy(source_captured)
            metallib_captured["libraries"][0]["kind"] = "metallib"
            with patch.object(capture_api, "validate_capture", return_value=metallib_captured):
                with self.assertRaisesRegex(ValueError, "metallib"):
                    controlled_compare_capture(bundle, math_mode="safe")


if __name__ == "__main__":
    unittest.main()
