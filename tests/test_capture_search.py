"""Consumer decisions from deterministic native evidence; no GPU or compiler work."""
import copy
from contextlib import ExitStack, closing
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from metal_xray import capture_search as search
from metal_xray.capture_benchmark import _evaluate
from test_capture_corpus import _bundle, _ref, _write_json


class CaptureSearchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.clock = 1.0
        self.serial = 0
        self.runner = self.root / "runner"
        self.runner.write_bytes(b"deterministic test runner; never executed")
        _write_json(self.root / "receipt.json", {"identity": {
            "sources": {"capture_replay.mm": "a" * 64}, "compiler_version": "fixture", "sdk": "fixture"}})
        self.cases = [{"id": "case", "capture": _ref(_bundle(self.root / "capture", checkpoints=True)), "pipeline": "pso"}]
        self.candidates = [self.candidate("first"), self.candidate("second")]
        self.speeds = {"first": 1.4, "second": 1.2}
        self.confirmed = []

    def candidate(self, ident, text=None):
        path = self.root / (ident + ".metal")
        path.write_text(text or ("kernel void fixture() {} // " + ident))
        return {"id": ident, "hypothesis": "Equivalent arithmetic reduces replay cost", "source": _ref(path)}

    def sample(self, speed=1):
        start = self.clock
        duration = 100 / speed
        end = start + duration / 1e6
        self.clock = end + 0.001
        return {"ok": True, "correctness_eligible": True, "reset_before_execute": True,
                "mismatch_count": 0, "bytes_checked": 4, "timing_ok": True, "gpu_us": duration,
                "step_results": [{"step": 0, "ok": True, "mismatch_count": 0, "bytes_checked": 4}],
                "command_times": [{"step": 0, "gpu_start_time": start, "gpu_end_time": end}],
                "thermal_state_before": "nominal", "thermal_state_after": "nominal",
                "observed_error": {"max_abs_err": 0.0, "max_rel_err": 0.0,
                                   "max_ulp_err": 0, "elements_differing": 0}}

    def ordered(self, rounds, speed):
        rows = []
        for r in range(rounds):
            for position, index in enumerate((0, 1, 1, 0) if r % 2 == 0 else (1, 0, 0, 1)):
                rows.append({**self.sample(speed if index else 1), "round": r, "position": position,
                             "candidate_index": index, "phase": "measurement"})
        return rows

    @staticmethod
    def device():
        return {"name": "fixture", "registry_id": 1, "low_power_mode": False,
                "thermal_state_before": "nominal", "thermal_state_after": "nominal"}

    def native(self, tools, request, deadline):
        rounds = request["search"]["rounds"]
        rows = []
        for candidate in request["search"]["candidates"]:
            ident = candidate["id"]
            rows.append({"id": ident, "ok": True, "correctness": self.sample(),
                         "ordered_samples": self.ordered(rounds, self.speeds[ident])})
        tol = request.get("tolerance")
        comp = request.get("compile_options")
        eff = {"math_mode": comp["math_mode"], "language_version": 262145} if comp else {"math_mode": "safe", "language_version": 262145}
        return {"ok": True, "device": self.device(),
                "correctness_mode": "typed_tolerance" if tol is not None else "byte_exact",
                "tolerance": tol,
                "observed_error": {"max_abs_err": 0.0, "max_rel_err": 0.0, "max_ulp_err": 0, "elements_differing": 0},
                "effective_compile_options": eff,
                "search": {
                    "rounds": rounds, "baseline_correctness": self.sample(), "candidates": rows,
                    "resources": {"capture_loads": 1, "buffer_allocations": 1, "baseline_pipeline_compilations": 1,
                                  "candidate_pipeline_compilations": len(rows), "candidate_cache_hits": 0}}}

    def confirmation(self, bundle, **kwargs):
        self.confirmed.append(Path(kwargs["candidate_source"]).parent.name)
        rounds = kwargs["rounds"]
        tol = kwargs.get("tolerance")
        math_mode = kwargs.get("math_mode")
        eff = {"math_mode": math_mode or "safe", "language_version": 262145}
        raw = {"ok": True, "correctness_eligible": True,
               "correctness_mode": "typed_tolerance" if tol is not None else "byte_exact",
               "tolerance": tol,
               "observed_error": {"max_abs_err": 0.0, "max_rel_err": 0.0, "max_ulp_err": 0, "elements_differing": 0},
               "effective_compile_options": eff,
               "benchmark": {
                   "rounds": rounds, "candidate_supplied": True, "phases": {phase: {
                       "device": self.device(), "ordered_samples": self.ordered(rounds, 1.2 if phase == "measurement" else 1)}
                       for phase in ("before", "measurement", "after")}}}
        provenance = {"runner_sha256": "a" * 64, "runner_source_sha256": "b" * 64,
                      "compiler": "fixture", "sdk": "fixture"}
        result = _evaluate(raw, rounds=rounds, coverage={0: 4}, candidate_supplied=True, provenance=provenance,
                           expected_tolerance=tol, expected_math_mode=math_mode)
        return {**result, "provenance": provenance}

    def run_search(self, *, native=None, confirmation=None, database=None, changes=None):
        self.serial += 1
        manifest = {"version": 1, "cases": self.cases, "candidates": self.candidates,
                    "screen_rounds": 2, "confirm_rounds": 5}
        manifest.update(changes or {})
        path = _write_json(self.root / "manifest.json", manifest)
        output = self.root / ("result-%d" % self.serial)
        with ExitStack() as stack:
            stack.enter_context(patch.object(search.api, "build_capture_tools", return_value={"replay": self.runner}))
            stack.enter_context(patch.object(search, "_invoke", side_effect=native or self.native))
            stack.enter_context(patch.object(search, "controlled_compare_capture", side_effect=confirmation or self.confirmation))
            report = search.run_capture_search(path, output, database=database)
        self.assertEqual(json.loads((output / "search.json").read_text()), report)
        return report

    def test_screen_only_preserves_ranking_without_confirmation(self):
        report = self.run_search(changes={"screen_only": True})
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["ranking"][0]["id"], "first")
        self.assertEqual(self.confirmed, [])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertIsNone(report["selected_finalist"])
        with self.assertRaisesRegex(ValueError, "screen_only"):
            self.run_search(changes={"screen_only": "false"})

    def test_wrong_candidate_does_not_hide_later_correct_candidate(self):
        def native(*args):
            result = self.native(*args)
            result["search"]["candidates"][0]["correctness"]["mismatch_count"] = 1
            return result
        report = self.run_search(native=native)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["confirmed_kernel_candidate"], "second")
        self.assertFalse(report["candidates"][0]["ok"])
        self.assertFalse(report["accepted_optimization"])

    def test_compile_failure_continues_and_is_recorded_in_database(self):
        def native(*args):
            result = self.native(*args)
            result["search"]["candidates"][0] = {"id": "first", "ok": False,
                "error": "Metal compilation failed", "correctness": None, "ordered_samples": []}
            return result
        report = self.run_search(native=native)
        self.assertEqual(report["confirmed_kernel_candidate"], "second")
        with closing(sqlite3.connect(report["database"])) as connection:
            rows = dict(connection.execute("SELECT candidate_id,outcome_json FROM capture_search_outcomes"))
        self.assertIn("Metal compilation failed", rows["first"])
        self.assertTrue(json.loads(rows["second"])["ok"])

    def test_reset_coverage_order_and_timestamps_are_mandatory(self):
        for mutation in ("reset", "coverage", "order", "missing", "timestamp", "duration", "thermal"):
            with self.subTest(mutation=mutation):
                def native(*args):
                    result = self.native(*args)
                    row = result["search"]["candidates"][0]
                    sample = row["ordered_samples"][0]
                    if mutation == "reset":
                        sample["reset_before_execute"] = False
                    elif mutation == "coverage":
                        sample["step_results"] = []
                    elif mutation == "order":
                        sample["candidate_index"] = 1
                    elif mutation == "missing":
                        row["ordered_samples"].pop()
                    elif mutation == "timestamp":
                        sample["command_times"][0]["gpu_end_time"] = 0
                    elif mutation == "duration":
                        sample["gpu_us"] *= 2
                    else:
                        sample["thermal_state_after"] = "serious"
                    return result
                report = self.run_search(native=native)
                self.assertEqual(report["selected_finalist"], "second")
                self.assertFalse(report["candidates"][0]["ok"])

    def test_only_known_thermal_invalidity_is_retryable(self):
        for defect in ("thermal", "unavailable", "timestamp", "correctness", "later_correctness"):
            with self.subTest(defect=defect):
                def native(*args):
                    result = self.native(*args)
                    sample = result["search"]["candidates"][0]["ordered_samples"][0]
                    sample["thermal_state_after"] = "fair"
                    if defect == "unavailable":
                        sample["thermal_state_before"] = "unknown"
                    elif defect == "timestamp":
                        sample["command_times"][0]["gpu_end_time"] = 0
                    elif defect == "correctness":
                        sample["mismatch_count"] = 1
                    elif defect == "later_correctness":
                        result["search"]["candidates"][0]["ordered_samples"][1]["mismatch_count"] = 1
                    return result

                report = self.run_search(native=native)
                case = report["candidates"][0]["cases"][0]
                self.assertEqual(case.get("retryable_thermal", False), defect == "thermal")
                self.assertFalse(case["ok"])

    def test_confirmation_thermal_failure_is_retryable_not_accepted(self):
        for defect in ("thermal", "later_correctness", "missing_phase", "order", "timeout"):
            with self.subTest(defect=defect):
                def confirmation(*args, **kwargs):
                    result = self.confirmation(*args, **kwargs)
                    result.update(eligible=False, error="sample thermal state unavailable or non-nominal")
                    phases = result["raw"]["benchmark"]["phases"]
                    phases["before"]["ordered_samples"][0]["thermal_state_after"] = "fair"
                    if defect == "later_correctness":
                        phases["after"]["ordered_samples"][0]["mismatch_count"] = 1
                    elif defect == "missing_phase":
                        del phases["after"]
                    elif defect == "order":
                        phases["after"]["ordered_samples"][0]["position"] = 3
                    elif defect == "timeout":
                        result["error"] = "deadline exceeded"
                    return result

                report = self.run_search(confirmation=confirmation)
                self.assertIsNone(report["confirmed_kernel_candidate"])
                self.assertEqual(report["confirmation"][0].get("retryable_thermal", False), defect == "thermal")

    def test_missing_native_candidate_invalidates_case_not_just_candidate(self):
        def native(*args):
            result = self.native(*args)
            result["search"]["candidates"].pop()
            return result
        report = self.run_search(native=native)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertFalse(self.confirmed)

    def test_failed_baseline_prevents_any_promotion(self):
        def native(*args):
            result = self.native(*args)
            result["search"]["baseline_correctness"]["reset_before_execute"] = False
            return result
        report = self.run_search(native=native)
        self.assertFalse(report["ok"])
        self.assertFalse(self.confirmed)

    def test_failed_independent_confirmation_never_tries_second_rank(self):
        calls = []
        def confirmation(bundle, **kwargs):
            calls.append(kwargs["candidate_source"])
            return {"ok": False, "eligible": False, "error": "A/A drift"}
        report = self.run_search(confirmation=confirmation)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["selected_finalist"], "first")
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertEqual(len(calls), 1)
        self.assertIn("candidate-first", calls[0])

    def test_required_case_failure_removes_candidate_from_rank(self):
        self.cases.append({"id": "other", "capture": _ref(_bundle(self.root / "other", initial=2, checkpoints=True)), "pipeline": "pso"})
        def native(*args):
            result = self.native(*args)
            if "case-other" in args[1]["bundle"]:
                result["search"]["candidates"][0]["ok"] = False
                result["search"]["candidates"][0]["error"] = "intermediate mismatch"
            return result
        report = self.run_search(native=native)
        self.assertEqual([r["id"] for r in report["ranking"]], ["second"])
        self.assertEqual(report["confirmed_kernel_candidate"], "second")
        self.assertEqual(len(report["confirmation"]), 2)

    def test_control_source_cannot_become_finalist(self):
        self.candidates = [self.candidate("first", "kernel void fixture() {}")]
        report = self.run_search()
        self.assertTrue(report["ok"])
        self.assertEqual(report["controls"], ["first"])
        self.assertEqual(report["ranking"], [])
        self.assertFalse(self.confirmed)

    def test_repeated_corpus_cannot_pose_as_breadth(self):
        self.cases.append({**self.cases[0], "id": "duplicate"})
        report = self.run_search()
        self.assertFalse(report["ok"])
        self.assertIn("duplicate input/workload", report["cases"][1]["errors"][0])
        self.assertEqual(report["resources"]["native_batches"], 0)

    def test_mutated_frozen_source_cannot_be_confirmed(self):
        def native(*args):
            result = self.native(*args)
            Path(args[1]["search"]["candidates"][0]["candidate"]["source"]).write_text("tampered")
            return result
        report = self.run_search(native=native)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertFalse(self.confirmed)

    def test_invalid_manifest_and_budget_fail_before_gpu(self):
        for changes in ({"screen_rounds": True}, {"confirm_rounds": 4}, {"unknown": 1},
                        {"budgets": {"max_seconds": 3601}}, {"budgets": {"max_bytes": 1}},
                        {"candidates": [self.candidates[0], self.candidates[0]]}, {"cases": []}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_search(changes=changes)

    def test_missing_intermediate_oracle_invalidates_run(self):
        self.cases = [{"id": "no-oracle", "capture": _ref(_bundle(self.root / "no-oracle")), "pipeline": "pso"}]
        report = self.run_search()
        self.assertFalse(report["ok"])
        self.assertEqual(report["resources"]["native_batches"], 0)

    def test_shared_database_appends_and_private_evidence_survives(self):
        database = self.root / "shared.sqlite"
        first = self.run_search(database=database)
        second = self.run_search(database=database)
        self.assertNotEqual(first["run_id"], second["run_id"])
        with closing(sqlite3.connect(database)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM capture_search_runs").fetchone()[0], 2)
            self.assertEqual(connection.execute("SELECT count(*) FROM capture_search_outcomes").fetchone()[0], 4)
        for path in (self.root / "result-1").rglob("*"):
            self.assertEqual(path.stat().st_mode & 0o077, 0)

    def test_preparation_cache_reuses_identical_candidate_without_identity_pollution(self):
        self.candidates[1]["source"] = dict(self.candidates[0]["source"])
        report = self.run_search()
        self.assertEqual(report["resources"]["preparation_cache_hits"], 1)
        self.assertEqual(report["resources"]["preparation_cache_misses"], 1)
        self.assertEqual(report["candidates"][0]["artifact_sha256"], report["candidates"][1]["artifact_sha256"])

    def test_local_verification_cache_rejects_tamper_and_never_trusts_receipt_alone(self):
        artifact = self.root / "artifact"
        artifact.write_bytes(b"verified fixture bytes")
        retention = search._Retention(1024 * 1024)
        retention.originals[artifact] = search.api._sha(artifact)
        counters = {"verification_cache_hits": 0, "verification_cache_misses": 0}
        cache = search._VerifiedCandidates(retention, time.monotonic() + 30, counters)
        candidate = {"artifact": str(artifact), "sha256": search.api._sha(artifact)}
        with patch.object(search.provenance, "verify_candidate", return_value=candidate) as verifier:
            cache.verify(candidate)
            cache.verify(candidate)
            self.assertEqual(verifier.call_count, 1)
            artifact.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "changed"):
                cache.verify(candidate)
        fresh = search._VerifiedCandidates(search._Retention(1024), time.monotonic() + 30, counters)
        with self.assertRaisesRegex(ValueError, "prepared metallib"):
            fresh.verify(candidate)

    def test_same_bytes_at_distinct_paths_share_preparation_identity(self):
        first = Path(self.candidates[0]["source"]["path"])
        second = Path(self.candidates[1]["source"]["path"])
        second.write_bytes(first.read_bytes())
        self.candidates[1]["source"] = _ref(second)
        report = self.run_search()
        self.assertEqual(report["resources"]["preparation_cache_hits"], 1)
        self.assertEqual(report["confirmed_kernel_candidate"], "first")

    def test_preparation_failure_retains_case_outcome_and_continues(self):
        self.candidates[0]["source"]["sha256"] = "0" * 64
        report = self.run_search()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["confirmed_kernel_candidate"], "second")
        self.assertIn("stale artifact", report["candidates"][0]["errors"][0])
        self.assertFalse(report["candidates"][0]["cases"][0]["ok"])

    def test_retention_deduplicates_private_bytes_without_resealing_tamper(self):
        source = self.root / "retained-source"
        source.write_bytes(b"immutable content")
        retention = search._SearchRetention(1024, 0)
        first, second = self.root / "frozen-first", self.root / "frozen-second"
        retention.copy(source, first)
        retention.copy(source, second)
        self.assertEqual(retention.used, source.stat().st_size)
        source.unlink()
        self.assertEqual(first.read_bytes(), second.read_bytes())
        first.write_bytes(b"tampered")
        replacement = self.root / "replacement"
        replacement.write_bytes(b"immutable content")
        with self.assertRaisesRegex(ValueError, "cache changed"):
            retention.copy(replacement, self.root / "must-not-authorize")

    def test_sealed_verification_cache_cannot_compile_new_finalist_identity(self):
        counters = {"verification_cache_hits": 0, "verification_cache_misses": 0}
        cache = search._VerifiedCandidates(search._Retention(1024), time.monotonic() + 30, counters)
        cache.sealed = True
        with patch.object(search.provenance, "verify_candidate") as verifier:
            with self.assertRaisesRegex(ValueError, "before screening"):
                cache.verify({"artifact": "unseen"})
            verifier.assert_not_called()

    def test_confirmation_cannot_use_screening_timestamps_or_unreset_buffers(self):
        def confirmation(*args, **kwargs):
            result = self.confirmation(*args, **kwargs)
            result["raw"]["benchmark"]["phases"]["measurement"]["ordered_samples"][0]["reset_before_execute"] = False
            return result
        report = self.run_search(confirmation=confirmation)
        self.assertTrue(report["ok"])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertEqual(report["selected_finalist"], "first")

    def test_capture_swap_after_reference_validation_rejects_new_valid_bundle(self):
        retain = search._retain_capture
        def swap(path, destination, retention):
            capture = json.loads(path.read_text())
            capture["limitations"].append("changed after reference validation")
            _write_json(path, capture)
            return retain(path, destination, retention)
        with patch.object(search, "_retain_capture", side_effect=swap):
            report = self.run_search()
        self.assertFalse(report["ok"])
        self.assertIn("identity changed", report["cases"][0]["errors"][0])
        self.assertEqual(report["resources"]["native_batches"], 0)

    def test_failed_compiler_cleans_every_oversized_generated_file(self):
        proof = _write_json(self.root / "proof.json", {})
        self.candidates[0]["provenance"] = _ref(proof)
        def prepare(manifest, source, output, deadline, budget, compilation_cache=None):
            output.mkdir()
            for name in ("workspace", "binary", "log"):
                (output / name).write_bytes(b"x" * 150000)
            raise ValueError("compiler failed after generating artifacts")
        with patch.object(search.provenance, "_prepare_candidate", side_effect=prepare):
            report = self.run_search(changes={"budgets": {"max_bytes": 400000, "max_seconds": 30}})
        self.assertFalse(report["ok"])
        output = self.root / "result-1"
        self.assertEqual(list((output / "build-first").iterdir()), [])
        self.assertLessEqual(sum(path.stat().st_size for path in output.rglob("*") if path.is_file()), 400000)
        with closing(sqlite3.connect(report["database"])) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM capture_search_outcomes").fetchone()[0], 2)

    def test_compiler_monitor_stops_owned_generation_without_gpu(self):
        root = self.root / "compiler-output"
        root.mkdir()
        retention = search._SearchRetention(32768, 0, time.monotonic() + 5)
        budget = search._GenerationBudget(retention, root)
        command = [sys.executable, "-c",
                   "import pathlib,time; pathlib.Path('large').write_bytes(b'x'*65536); time.sleep(3)"]
        with self.assertRaisesRegex(ValueError, "byte budget"):
            search.provenance._run(command, root, {}, root / "compile.log", timeout=5, budget=budget)
        budget.cleanup()
        self.assertEqual(list(root.iterdir()), [])

    def test_retention_copy_deadline_removes_partial_output(self):
        source = self.root / "large-input"
        source.write_bytes(b"x" * (2 * 1024 * 1024))
        retention = search._SearchRetention(4 * 1024 * 1024, 0, time.monotonic() + 5)
        destination = self.root / "partial-copy"
        digest = search.api._sha(source)
        with patch.object(retention, "digest", return_value=digest), patch.object(
                search.api, "_remaining", side_effect=[1, TimeoutError("copy deadline")]):
            with self.assertRaisesRegex(TimeoutError, "copy deadline"):
                retention.copy(source, destination)
        self.assertFalse(destination.exists())
        self.assertEqual(retention.used, 0)

    def test_expired_cleanup_does_not_rehash_frozen_files(self):
        root = self.root / "expired-output"
        root.mkdir()
        retention = search._SearchRetention(1024, 0, time.monotonic() + 10)
        source = self.root / "small-source"
        source.write_bytes(b"frozen")
        retention.copy(source, root / "frozen")
        (root / "unaccounted-one").write_bytes(b"generated")
        (root / "unaccounted-two").write_bytes(b"generated")
        retention.deadline = time.monotonic() - 1
        with patch.object(retention, "digest", side_effect=AssertionError("expired evidence rehashed")):
            with self.assertRaises(TimeoutError):
                search._generated(root, retention)
        self.assertEqual([path.name for path in root.iterdir()], ["frozen"])

    def test_existing_public_database_is_private_before_append(self):
        database = self.root / "public.sqlite"
        database.touch(mode=0o644)
        database.chmod(0o644)
        report = self.run_search(database=database)
        self.assertTrue(report["ok"], report)
        self.assertEqual(database.stat().st_mode & 0o777, 0o600)

    def test_deadline_crossing_database_commit_publishes_same_failure_everywhere(self):
        clock = [100.0]
        append = search._append
        def delayed_append(*args, **kwargs):
            append(*args, **kwargs)
            clock[0] = 102.0
        with patch("time.monotonic", side_effect=lambda: clock[0]), patch.object(search, "_append", side_effect=delayed_append):
            report = self.run_search(changes={"budgets": {"max_seconds": 1}})
        self.assertFalse(report["ok"])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertEqual(report["resources"]["elapsed_seconds"], 2.0)
        with closing(sqlite3.connect(report["database"])) as connection:
            stored = json.loads(connection.execute("SELECT report_json FROM capture_search_runs").fetchone()[0])
        self.assertFalse(stored["ok"])
        self.assertIsNone(stored["confirmed_kernel_candidate"])
        self.assertEqual(stored["errors"], report["errors"])
        self.assertEqual(stored["receipt"]["sha256"], search.api._sha(Path(report["receipt_path"])))

    def test_capture_and_provenance_hashes_stop_between_chunks(self):
        source = self.root / "hash-input"
        source.write_bytes(b"x" * (2 * 1024 * 1024))
        for module, hasher in ((search.api, search.api._sha), (search.provenance, search.provenance._sha256)):
            with self.subTest(module=module.__name__), patch.object(
                    module, "_remaining", side_effect=[1, TimeoutError("chunk deadline")]):
                with self.assertRaisesRegex(TimeoutError, "chunk deadline"):
                    hasher(source, deadline=time.monotonic() + 5)

    def test_capture_validation_and_reference_honor_expired_deadline(self):
        capture = Path(self.cases[0]["capture"]["path"])
        with self.assertRaises(TimeoutError):
            search.api.validate_capture(capture, deadline=time.monotonic() - 1)
        with self.assertRaises(TimeoutError):
            search._reference(capture.parent, _ref(capture), deadline=time.monotonic() - 1)

    def test_late_final_commit_never_requires_a_success_correction(self):
        clock = [100.0]
        complete = search._complete_row
        calls = []
        def delayed_complete(*args):
            calls.append(args)
            if len(calls) > 1:
                raise sqlite3.OperationalError("another writer blocks any correction")
            complete(*args)
            clock[0] = 102.0
        with patch("time.monotonic", side_effect=lambda: clock[0]), patch.object(
                search, "_complete_row", side_effect=delayed_complete):
            report = self.run_search(changes={"budgets": {"max_seconds": 1}})
        self.assertFalse(report["ok"])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertEqual(len(calls), 1)
        with closing(sqlite3.connect(report["database"])) as connection:
            stored = json.loads(connection.execute("SELECT report_json FROM capture_search_runs").fetchone()[0])
        self.assertFalse(stored["ok"])
        self.assertFalse(stored["publication_complete"])
        self.assertIsNone(stored["confirmed_kernel_candidate"])
        self.assertNotEqual(stored["receipt"]["sha256"], search.api._sha(Path(report["receipt_path"])))

    def test_successful_database_evidence_requires_independent_json_receipt(self):
        report = self.run_search()
        self.assertTrue(report["ok"])
        self.assertEqual(report["confirmed_kernel_candidate"], "first")
        with closing(sqlite3.connect(report["database"])) as connection:
            stored = json.loads(connection.execute("SELECT report_json FROM capture_search_runs").fetchone()[0])
        self.assertEqual(stored["database_authority"], "evidence_only")
        self.assertFalse(stored["ok"])
        self.assertIsNone(stored["confirmed_kernel_candidate"])
        self.assertEqual(stored["receipt"]["sha256"], search.api._sha(Path(stored["receipt"]["path"])))
        self.assertEqual(json.loads(Path(stored["receipt"]["path"]).read_text()), report)

    def test_existing_live_wal_and_shared_memory_are_private_before_search_write(self):
        database = self.root / "live.sqlite"
        connection = sqlite3.connect(database)
        self.addCleanup(connection.close)
        self.assertEqual(connection.execute("PRAGMA journal_mode=WAL").fetchone()[0], "wal")
        connection.execute("CREATE TABLE existing (value TEXT)")
        connection.execute("INSERT INTO existing VALUES ('public preexisting row')")
        connection.commit()
        sidecars = [database, Path(str(database) + "-wal"), Path(str(database) + "-shm")]
        for path in sidecars:
            self.assertTrue(path.exists())
            path.chmod(0o644)
        report = self.run_search(database=database)
        self.assertTrue(report["ok"], report)
        for path in sidecars:
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(connection.execute("SELECT count(*) FROM capture_search_runs").fetchone()[0], 1)

    def test_oversized_first_workspace_copy_rejects_before_creating_destination(self):
        root = self.root / "empty-workspace"
        root.mkdir()
        source = self.root / "oversized-source"
        source.write_bytes(b"x" * 100)
        destination = root / "must-not-exist"
        budget = search._GenerationBudget(search._SearchRetention(99, 0, time.monotonic() + 5), root)
        with self.assertRaisesRegex(ValueError, "byte budget"):
            budget.copy(source, destination)
        self.assertFalse(destination.exists())
        self.assertEqual(list(root.iterdir()), [])

    def test_duplicate_artifact_never_gets_a_second_biased_screening_draw(self):
        self.candidates[1]["source"] = dict(self.candidates[0]["source"])
        self.speeds.update(first=0.9, second=20)
        requested = []
        def native(*args):
            requested.append([row["id"] for row in args[1]["search"]["candidates"]])
            return self.native(*args)
        report = self.run_search(native=native)
        self.assertTrue(report["ok"], report)
        self.assertEqual(requested, [["first"]])
        self.assertEqual([row["id"] for row in report["ranking"]], ["first"])
        self.assertIsNone(report["selected_finalist"])
        self.assertFalse(self.confirmed)
        alias = report["candidates"][1]
        self.assertEqual(alias["alias_of"], "first")
        self.assertEqual(alias["cases"][0]["evidence_candidate_id"], "first")
        self.assertEqual(alias["cases"][0]["screening_speedup"], report["candidates"][0]["cases"][0]["screening_speedup"])
        self.assertEqual(report["resources"]["unique_native_candidates"], 1)

    def test_failed_canonical_propagates_to_alias_without_second_attempt(self):
        self.candidates[1]["source"] = dict(self.candidates[0]["source"])
        def native(*args):
            result = self.native(*args)
            result["search"]["candidates"][0]["correctness"]["mismatch_count"] = 1
            return result
        report = self.run_search(native=native)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["ranking"], [])
        self.assertFalse(any(row["ok"] for row in report["candidates"]))
        self.assertEqual(report["candidates"][1]["cases"][0]["errors"], report["candidates"][0]["cases"][0]["errors"])
        self.assertEqual(report["candidates"][1]["cases"][0]["evidence_candidate_id"], "first")
        with closing(sqlite3.connect(report["database"])) as connection:
            outcomes = [json.loads(row[0]) for row in connection.execute(
                "SELECT outcome_json FROM capture_search_outcomes ORDER BY candidate_id")]
        self.assertEqual(outcomes[1]["alias_of"], "first")
        self.assertFalse(outcomes[1]["ok"])

    def test_distinct_verified_provenance_with_identical_metallib_has_one_draw(self):
        capture_path = Path(self.cases[0]["capture"]["path"])
        capture = json.loads(capture_path.read_text())
        library = capture["libraries"][0]
        library["kind"] = "metallib"
        del library["language_version"], library["math_mode"]
        _write_json(capture_path, capture)
        self.cases[0]["capture"] = _ref(capture_path)
        baseline = capture_path.parent / library["artifact"]["path"]
        artifact = self.root / "identical.metallib"
        artifact.write_bytes(b"same compiled fixture artifact")
        def record(path):
            return {**_ref(path), "bytes": path.stat().st_size}
        def sealed(path, value):
            _write_json(path, {**value, "seal_sha256": search._fingerprint(value)})
            return record(path)
        self.candidates = []
        for number, ident in enumerate(("first", "second")):
            source = self.root / (ident + "-translation-unit.metal")
            source.write_text("distinct fixture source spelling " + str(number))
            compilation = sealed(self.root / (ident + "-compilation.json"), {
                "version": 1, "kind": "metal-compilation", "compiler": record(baseline),
                "linker": record(baseline), "sdk": {"path": str(self.root), "settings": record(baseline)},
                "captured_library": record(baseline), "baseline": record(baseline),
                "files": {"fixture.metal": record(baseline)}, "library_inputs": [], "system_dependencies": [],
                "source": "fixture.metal", "compile_flags": ["-DFIXTURE=" + str(number)], "link_flags": [],
                "environment": {}, "compile_mode": "air", "unit_index": 0, "entrypoint": "fixture", "constants": []})
            proof = sealed(self.root / (ident + "-proof.json"), {
                "version": 1, "kind": "metal-candidate", "compilation_manifest": compilation,
                "baseline_sha256": record(baseline)["sha256"], "baseline_rebuild": record(baseline),
                "candidate_source": record(source), "artifact": record(artifact), "entrypoint": "fixture", "constants": []})
            receipt = _write_json(self.root / (ident + "-prepared.json"), {
                "library_kind": "metallib", "artifact": str(artifact), "sha256": record(artifact)["sha256"],
                "metadata": {"provenance_manifest": proof["path"], "provenance_sha256": proof["sha256"],
                             "baseline_sha256": record(baseline)["sha256"], "entrypoint": "fixture", "constants": []}})
            self.candidates.append({"id": ident, "hypothesis": "Equivalent independently compiled artifact", "prepared": _ref(receipt)})
        self.speeds.update(first=0.9, second=20)
        # All real receipt/graph/binding validation runs. Only the offline compiler
        # boundary is substituted; this fixture makes no Metal performance claim.
        with patch.object(search.provenance, "_prepare_candidate", return_value={"sha256": record(artifact)["sha256"]}) as rebuild:
            report = self.run_search()
        self.assertTrue(report["ok"], report)
        self.assertEqual(rebuild.call_count, 2)
        self.assertEqual(report["resources"]["verification_cache_misses"], 2)
        self.assertEqual(report["resources"]["unique_native_candidates"], 1)
        self.assertEqual(report["candidates"][1]["alias_of"], "first")
        self.assertEqual([row["id"] for row in report["ranking"]], ["first"])
        self.assertIsNone(report["confirmed_kernel_candidate"])

    def test_hardlink_hash_reuse_is_inode_bound_and_discarded_between_passes(self):
        source = self.root / "hash-source"
        source.write_bytes(b"fixed integrity bytes")
        digest = search.api._sha(source)
        retention = search._SearchRetention(1024, 0, time.monotonic() + 5)
        for number in range(8):
            alias = self.root / ("hash-alias-%d" % number)
            search.os.link(source, alias)
            retention.originals[alias] = digest
        with patch.object(search.api, "_sha_stream", wraps=search.api._sha_stream) as hasher:
            retention.unchanged()
            self.assertEqual(hasher.call_count, 1)
            retention.unchanged()
            self.assertEqual(hasher.call_count, 2)
        before = source.stat()
        source.write_bytes(b"wrong integrity bytes")
        search.os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "changed"):
            retention.unchanged()

    def test_equal_content_distinct_inodes_are_independently_hashed(self):
        retention = search._SearchRetention(1024, 0, time.monotonic() + 5)
        for name in ("copy-a", "copy-b"):
            path = self.root / name
            path.write_bytes(b"same bytes, different inode")
            retention.originals[path] = search.api._sha(path)
        with patch.object(search.api, "_sha_stream", wraps=search.api._sha_stream) as hasher:
            retention.unchanged()
        self.assertEqual(hasher.call_count, 2)

    def test_hardlink_alias_cannot_claim_a_conflicting_expected_hash(self):
        source = self.root / "conflict-source"
        alias = self.root / "conflict-alias"
        source.write_bytes(b"shared")
        search.os.link(source, alias)
        retention = search._SearchRetention(1024, 0, time.monotonic() + 5)
        retention.originals = {source: search.api._sha(source), alias: "0" * 64}
        with self.assertRaisesRegex(ValueError, "changed"):
            retention.unchanged()

    def test_inode_mutation_between_alias_visits_cannot_reuse_old_digest(self):
        source, other, alias = (self.root / name for name in ("first-inode", "other-inode", "late-alias"))
        source.write_bytes(b"first")
        other.write_bytes(b"other")
        search.os.link(source, alias)
        retention = search._SearchRetention(1024, 0, time.monotonic() + 5)
        retention.originals = {path: search.api._sha(path) for path in (source, other, alias)}
        before = source.stat()
        original = search.api._sha_stream
        calls = []
        def mutate(stream, **kwargs):
            digest = original(stream, **kwargs)
            calls.append(digest)
            if len(calls) == 2:
                source.write_bytes(b"wrong")
                search.os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
            return digest
        with patch.object(search.api, "_sha_stream", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "changed"):
                retention.unchanged()

    def test_path_replacement_cannot_authorize_a_hash_from_old_descriptor(self):
        source = self.root / "replace-source"
        source.write_bytes(b"same content")
        retention = search._SearchRetention(1024, 0, time.monotonic() + 5)
        retention.originals[source] = search.api._sha(source)
        original = search.api._sha_stream
        def replace(stream, **kwargs):
            digest = original(stream, **kwargs)
            replacement = self.root / "new-inode"
            replacement.write_bytes(b"same content")
            replacement.replace(source)
            return digest
        with patch.object(search.api, "_sha_stream", side_effect=replace):
            with self.assertRaisesRegex(ValueError, "changed"):
                retention.unchanged()

    def test_tool_alias_swap_with_equal_bytes_is_rejected_during_integrity_pass(self):
        first, second, alias = (self.root / name for name in ("tool-first", "tool-second", "tool"))
        first.write_bytes(b"identical tool bytes")
        second.write_bytes(first.read_bytes())
        alias.symlink_to(first)
        retention = search._SearchRetention(1024, 0, time.monotonic() + 5)
        retention.track_tool(alias)
        retention.originals[alias] = search.api._sha(alias)
        original = search.api._sha_stream
        def swap(stream, **kwargs):
            digest = original(stream, **kwargs)
            alias.unlink()
            alias.symlink_to(second)
            return digest
        with patch.object(search.api, "_sha_stream", side_effect=swap):
            with self.assertRaisesRegex(ValueError, "changed"):
                retention.unchanged()

    def test_large_retained_source_alias_fits_incremental_remaining_budget(self):
        source = "kernel void fixture() {} /*" + "x" * (600 * 1024 - 28) + "*/"
        self.candidates = [self.candidate("first", source), self.candidate("second", source)]
        self.speeds.update(first=0.9, second=20)
        reserve = 262144 + 32768 * 2 + 8192 * 2
        report = self.run_search(changes={"budgets": {"max_bytes": reserve + 1024 * 1024}})
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["candidates"][1]["alias_of"], "first")
        self.assertEqual(report["resources"]["preparation_cache_hits"], 1)
        self.assertEqual(report["resources"]["unique_native_candidates"], 1)

    def test_new_large_source_is_rejected_before_copy_or_native_admission(self):
        source = "kernel void fixture() {} /*" + "x" * (600 * 1024 - 28) + "*/"
        self.candidates = [self.candidate("first", source), self.candidate("second", source.replace("x", "y"))]
        self.speeds["first"] = 0.9
        requested = []
        def native(*args):
            requested.extend(row["id"] for row in args[1]["search"]["candidates"])
            return self.native(*args)
        reserve = 262144 + 32768 * 2 + 8192 * 2
        report = self.run_search(native=native, changes={"budgets": {"max_bytes": reserve + 1024 * 1024}})
        self.assertTrue(report["ok"], report)
        self.assertFalse(report["candidates"][1]["ok"])
        self.assertIn("byte budget", report["candidates"][1]["errors"][0])
        self.assertFalse((self.root / "result-1/candidate-second/candidate.metal").exists())
        self.assertEqual(requested, ["first"])

    def test_shared_large_provenance_is_charged_incrementally_but_revalidated(self):
        shared = self.root / "shared-provenance-input"
        shared.write_bytes(b"x" * (600 * 1024))
        def record(path):
            return {**_ref(path), "bytes": path.stat().st_size}
        def sealed(path, value):
            _write_json(path, {**value, "seal_sha256": search._fingerprint(value)})
            return record(path)
        compilation = sealed(self.root / "shared-compilation.json", {
            "version": 1, "kind": "metal-compilation", "compiler": record(shared), "linker": record(shared),
            "sdk": {"path": str(self.root), "settings": record(shared)}, "captured_library": record(shared),
            "baseline": record(shared), "files": {"fixture.metal": record(shared)}, "library_inputs": [],
            "system_dependencies": [], "source": "fixture.metal", "compile_flags": [], "link_flags": [],
            "environment": {}, "compile_mode": "air", "unit_index": 0, "entrypoint": "fixture", "constants": []})
        receipts = []
        for ident in ("first", "second"):
            artifact = self.root / (ident + "-artifact")
            artifact.write_bytes(ident.encode())
            proof = sealed(self.root / (ident + "-proof.json"), {
                "version": 1, "kind": "metal-candidate", "compilation_manifest": compilation,
                "baseline_sha256": record(shared)["sha256"], "baseline_rebuild": record(shared),
                "candidate_source": record(artifact), "artifact": record(artifact), "entrypoint": "fixture", "constants": []})
            receipts.append(_write_json(self.root / (ident + "-receipt.json"), {
                "library_kind": "metallib", "artifact": str(artifact), "sha256": record(artifact)["sha256"],
                "metadata": {"provenance_manifest": proof["path"], "provenance_sha256": proof["sha256"],
                             "baseline_sha256": record(shared)["sha256"], "entrypoint": "fixture", "constants": []}}))
        retention = search._SearchRetention(1024 * 1024, 0, time.monotonic() + 5)
        search._retain_candidate(receipts[0], self.root / "archive-first", retention)
        previous = retention.used
        self.assertGreater(shared.stat().st_size, retention.maximum - retention.used)
        archived = search._retain_candidate(receipts[1], self.root / "archive-second", retention)
        self.assertEqual(json.loads(archived.read_text()), json.loads(receipts[1].read_text()))
        self.assertLess(retention.used - previous, 50000)
        shared.write_bytes(b"y" * shared.stat().st_size)
        with self.assertRaisesRegex(ValueError, "stale artifact identity"):
            search._retain_candidate(receipts[1], self.root / "archive-tampered", retention)

    def test_expired_budget_retains_failure_and_database_outcomes(self):
        original = search.api._remaining
        def remaining(deadline, limit=None):
            if self.confirmed:
                raise TimeoutError("shared search deadline expired")
            return original(deadline, limit)
        with patch.object(search.api, "_remaining", side_effect=remaining):
            report = self.run_search()
        self.assertFalse(report["ok"])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        with closing(sqlite3.connect(report["database"])) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM capture_search_outcomes").fetchone()[0], 2)

    def test_math_mode_and_tolerance_forward_to_screening_and_confirmation(self):
        tol = {"buffers": {"buffer": {"dtype": "f32", "atol": 1e-4, "rtol": 0.0, "max_ulp": 2}}}
        screen_reqs, confirm_kwargs = [], []
        def native(tools, request, deadline):
            screen_reqs.append(copy.deepcopy(request))
            return self.native(tools, request, deadline)
        def confirmation(bundle, **kwargs):
            confirm_kwargs.append(copy.deepcopy(kwargs))
            return self.confirmation(bundle, **kwargs)
        report = self.run_search(native=native, confirmation=confirmation,
                                 changes={"math_mode": "fast", "tolerance": tol})
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["confirmed_kernel_candidate"], "first")
        self.assertEqual(report["correctness_mode"], "typed_tolerance")
        self.assertEqual(report["tolerance"], tol)
        self.assertEqual(report["math_mode"], "fast")
        self.assertEqual(screen_reqs[0]["compile_options"], {"math_mode": "fast"})
        self.assertEqual(screen_reqs[0]["tolerance"], tol)
        self.assertEqual(confirm_kwargs[0]["math_mode"], "fast")
        self.assertEqual(confirm_kwargs[0]["tolerance"], tol)
        self.assertIn("Typed numeric tolerance applied to declared output buffers; not byte-exact.", report["limitations"])
        self.assertTrue(any("math_mode overridden to 'fast'" in note for note in report["limitations"]))
        self.assertEqual(report["confirmation"][0]["correctness_mode"], "typed_tolerance")
        self.assertEqual(report["confirmation"][0]["tolerance"], tol)

    def test_byte_exact_search_fails_closed_if_native_returns_tolerant(self):
        tol = {"buffers": {"buffer": {"dtype": "f32", "atol": 1e-4, "rtol": 0.0}}}
        def native_tolerant(tools, request, deadline):
            res = self.native(tools, request, deadline)
            res["correctness_mode"] = "typed_tolerance"
            res["tolerance"] = tol
            return res
        report = self.run_search(native=native_tolerant)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["confirmed_kernel_candidate"])

        def confirm_tolerant(bundle, **kwargs):
            res = self.confirmation(bundle, **kwargs)
            res["raw"]["correctness_mode"] = "typed_tolerance"
            res["raw"]["tolerance"] = tol
            return res
        report2 = self.run_search(confirmation=confirm_tolerant)
        self.assertIsNone(report2["confirmed_kernel_candidate"])
        self.assertIn("correctness_mode mismatch", report2["confirmation"][0]["error"])

    def test_invalid_math_mode_and_tolerance_reject_before_gpu(self):
        for changes in (
            {"math_mode": "turbo"},
            {"math_mode": True},
            {"tolerance": {"buffers": {}}},
            {"tolerance": {"buffers": {"buf": {"dtype": "f64", "atol": 1e-3}}}},
            {"tolerance": {"buffers": {"buf": {"dtype": "f32", "atol": True}}}},
            {"tolerance": {"buffers": {"buf": {"dtype": "f32", "atol": 0.0, "rtol": 0.0}}}},
            {"tolerance": {"buffers": {"buf": {"dtype": "f32", "max_ulp": 17}}}},
            {"tolerance": {"buffers": {"buf": {"dtype": "f32", "atol": 1e-3}}, "extra": 1}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_search(changes=changes)

    def test_math_mode_override_fails_closed_on_metallib_case(self):
        capture_path = Path(self.cases[0]["capture"]["path"])
        capture = json.loads(capture_path.read_text())
        capture["libraries"][0]["kind"] = "metallib"
        del capture["libraries"][0]["language_version"], capture["libraries"][0]["math_mode"]
        _write_json(capture_path, capture)
        self.cases[0]["capture"] = _ref(capture_path)
        report = self.run_search(changes={"math_mode": "safe"})
        self.assertFalse(report["ok"])
        self.assertIn("metallib", report["cases"][0]["errors"][0])
        self.assertEqual(report["resources"]["native_batches"], 0)

    def test_native_confirmation_failure_surfaces_real_error_under_tolerance_and_math_mode(self):
        tol = {"buffers": {"buffer": {"dtype": "f32", "atol": 1e-4, "rtol": 0.0, "max_ulp": 2}}}

        def failing_confirmation(bundle, **kwargs):
            return {
                "ok": False,
                "eligible": False,
                "verdict": "EVIDENCE_FAILED",
                "error": "Metal source compilation failed: undeclared identifier 'bad'",
                "correctness_mode": "typed_tolerance",
                "tolerance": tol,
                "raw": {
                    "ok": False,
                    "error": "Metal source compilation failed: undeclared identifier 'bad'",
                },
            }

        report = self.run_search(
            confirmation=failing_confirmation,
            changes={"math_mode": "fast", "tolerance": tol},
        )
        self.assertTrue(report["ok"], report)
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertFalse(report["confirmation"][0]["ok"])
        err = report["confirmation"][0]["error"]
        self.assertIn("Metal source compilation failed: undeclared identifier 'bad'", err)
        self.assertNotIn("correctness_mode", err)
        self.assertNotIn("effective_compile_options", err)
        self.assertNotIn("observed_error", err)

    def test_gpu_lock_failure_publishes_failed_receipt_and_interrupt_propagates(self):
        from contextlib import contextmanager
        from metal_xray.autotuner import _ProbeFailure
        real_invoke = search._invoke

        def lock_failing(kind):
            @contextmanager
            def lock(*args, **kwargs):
                raise _ProbeFailure(kind, "Owned command " + kind, stage="lock_acquire")
                yield
            return lock

        with patch.object(search.api, "acquire_local_gpu_lock_if_needed", lock_failing("timeout")), \
                patch.object(search.api, "_owned", side_effect=AssertionError("runner must not start")):
            report = self.run_search(native=real_invoke)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertIn("Owned command timeout", report["cases"][0]["errors"][0])
        with closing(sqlite3.connect(report["database"])) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM capture_search_runs").fetchone()[0], 1)
        with patch.object(search.api, "acquire_local_gpu_lock_if_needed", lock_failing("interrupt")), \
                patch.object(search.api, "_owned", side_effect=AssertionError("runner must not start")):
            with self.assertRaises(KeyboardInterrupt):
                self.run_search(native=real_invoke)


if __name__ == "__main__":
    unittest.main()
