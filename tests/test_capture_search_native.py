"""Small real-Metal regressions for retained search sessions and candidate isolation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import unittest

import test_capture_native as native_fixture


@unittest.skipUnless(platform.system() == "Darwin", "Metal requires macOS")
class TestCaptureSearchNative(unittest.TestCase):
    # Reuse the tiny capture harness without inheriting its unrelated test cases.
    @classmethod
    def setUpClass(cls) -> None:
        native_fixture.TestCaptureNative.setUpClass.__func__(cls)
        cls.fault_library = cls.root / "search-fault.dylib"
        subprocess.run([
            "xcrun", "clang++", "-std=c++17", "-fobjc-arc", "-O2", "-dynamiclib",
            "-framework", "Foundation", "-framework", "Metal",
            str(Path(__file__).with_name("capture_search_fault.mm")), "-o", str(cls.fault_library),
        ], capture_output=True, text=True, check=True, timeout=60)

    setUp = native_fixture.TestCaptureNative.setUp
    capture = native_fixture.TestCaptureNative.capture
    replay = native_fixture.TestCaptureNative.replay

    def candidate(self, output: Path, capture: dict, identifier: str, *,
                  source: str | None = None, pipeline: str | None = None) -> dict:
        path = self.case / f"{identifier}.metal"
        if source is None:
            source = (output / capture["libraries"][0]["artifact"]["path"]).read_text()
        path.write_text(source)
        if pipeline is None:
            pipeline = next(row["id"] for row in capture["pipelines"] if row["function"] == "producer")
        return {"id": identifier, "candidate": {"pipeline": pipeline, "source": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}

    def assert_execution(self, execution: dict, capture: dict) -> None:
        self.assertTrue(execution["ok"], execution)
        self.assertTrue(execution["correctness_eligible"], execution)
        self.assertTrue(execution["timing_ok"], execution)
        self.assertTrue(execution["reset_before_execute"])
        expected = [{"step": row["step"], "ok": True, "mismatch_count": 0,
                     "bytes_checked": sum(image["expected"]["size_bytes"] for image in row["buffers"])}
                    for row in capture["checkpoints"]]
        self.assertEqual(execution["step_results"], expected)
        self.assertEqual(execution["bytes_checked"], sum(row["bytes_checked"] for row in expected))
        self.assertEqual(execution["mismatch_count"], 0)
        self.assertEqual([row["step"] for row in execution["command_times"]], list(range(len(expected))))
        previous_end = 0
        for command in execution["command_times"]:
            self.assertGreater(command["gpu_start_time"], 0)
            self.assertGreaterEqual(command["gpu_start_time"], previous_end)
            self.assertGreater(command["gpu_end_time"], command["gpu_start_time"])
            previous_end = command["gpu_end_time"]
        self.assertAlmostEqual(execution["gpu_us"], sum(
            (row["gpu_end_time"] - row["gpu_start_time"]) * 1e6
            for row in execution["command_times"]), places=6)
        for field in ("thermal_state_before", "thermal_state_after"):
            self.assertIn(execution[field], {"nominal", "fair", "serious", "critical", "unknown"})

    def assert_screened(self, row: dict, capture: dict, rounds: int = 2) -> None:
        self.assertTrue(row["ok"], row)
        self.assert_execution(row["correctness"], capture)
        self.assertEqual(len(row["ordered_samples"]), rounds * 4)
        for index, sample in enumerate(row["ordered_samples"]):
            round_number, position = divmod(index, 4)
            self.assertEqual((sample["round"], sample["position"], sample["candidate_index"], sample["phase"]),
                             (round_number, position, int(position in (1, 2)) ^ (round_number % 2), "measurement"))
            self.assert_execution(sample, capture)

    def test_wrong_then_right_resets_every_allocation_and_reuses_content(self) -> None:
        # The consumer repairs the producer's active region; the first checkpoint
        # must reject before that repair. Padding is also clobbered, so the next
        # correct candidate must restore the entire initial allocation image.
        output, capture = self.capture("masked", checkpoints=True)
        source = (output / capture["libraries"][0]["artifact"]["path"]).read_text()
        wrong = source.replace("a[i] += scratch[lid];",
                               "a[i] += scratch[lid] + 1u; if (i == 0) a[29] = 0u;")
        rows = [self.candidate(output, capture, "wrong", source=wrong),
                self.candidate(output, capture, "right"),
                self.candidate(output, capture, "same-content-new-path")]
        result = self.replay(output, search={"rounds": 2, "candidates": rows})
        self.assertTrue(result["ok"], result)
        self.assertIsInstance(result["device"]["low_power_mode"], bool)
        for field in ("thermal_state_before", "thermal_state_after"):
            self.assertIn(result["device"][field], {"nominal", "fair", "serious", "critical", "unknown"})
        search = result["search"]
        self.assert_execution(search["baseline_correctness"], capture)
        bad, good, duplicate = search["candidates"]
        self.assertEqual([row["id"] for row in search["candidates"]], [row["id"] for row in rows])
        self.assertFalse(bad["ok"])
        self.assertFalse(bad["correctness"]["ok"])
        self.assertEqual(bad["ordered_samples"], [])
        self.assertEqual([row["step"] for row in bad["correctness"]["step_results"]], [0])
        self.assertGreater(bad["correctness"]["mismatch_count"], 0)
        self.assert_screened(good, capture)
        self.assert_screened(duplicate, capture)
        self.assertEqual(search["resources"], {
            "capture_loads": 1, "buffer_allocations": len(capture["buffers"]),
            "baseline_pipeline_compilations": len(capture["pipelines"]),
            "candidate_pipeline_compilations": 2, "candidate_cache_hits": 1,
            "candidate_artifact_cache_hits": 1,
            "retained_candidate_artifact_bytes_peak": len(source.encode()) + len(wrong.encode())})

    def test_failed_compile_fingerprint_and_abi_do_not_reuse_previous_candidate(self) -> None:
        output, capture = self.capture(checkpoints=True)
        source = (output / capture["libraries"][0]["artifact"]["path"]).read_text()
        abi = source.replace("kernel void producer(device uint *a", "kernel void producer(device uint *extra [[buffer(9)]], device uint *a")
        abi = abi.replace("a[i] += scratch[lid];", "a[i] += scratch[lid] + extra[i];")
        rows = [self.candidate(output, capture, "first"),
                self.candidate(output, capture, "syntax-error", source="not valid Metal source"),
                self.candidate(output, capture, "abi-error", source=abi),
                self.candidate(output, capture, "fingerprint-error"),
                self.candidate(output, capture, "last")]
        rows[3]["candidate"]["sha256"] = "0" * 64
        result = self.replay(output, search={"rounds": 1, "candidates": rows})
        self.assertTrue(result["ok"], result)
        actual = result["search"]["candidates"]
        self.assertEqual([row["id"] for row in actual], [row["id"] for row in rows])
        for row, message in zip(actual[1:4], ("compilation", "binding", "SHA-256")):
            self.assertFalse(row["ok"], row)
            self.assertIn(message, row["error"])
            self.assertIsNone(row["correctness"])
            self.assertEqual(row["ordered_samples"], [])
        self.assert_screened(actual[0], capture, rounds=1)
        self.assert_screened(actual[-1], capture, rounds=1)
        resources = result["search"]["resources"]
        self.assertEqual(resources["candidate_pipeline_compilations"], 2)
        self.assertEqual(resources["candidate_cache_hits"], 1)

    def test_cache_key_keeps_function_specialization_distinct(self) -> None:
        output, capture = self.capture(checkpoints=True)
        rows = [self.candidate(output, capture, row["function"], pipeline=row["id"])
                for row in capture["pipelines"]]
        result = self.replay(output, search={"rounds": 1, "candidates": rows})
        self.assertTrue(result["ok"], result)
        for row in result["search"]["candidates"]:
            self.assert_screened(row, capture, rounds=1)
        self.assertEqual(result["search"]["resources"]["candidate_pipeline_compilations"], len(rows))
        self.assertEqual(result["search"]["resources"]["candidate_cache_hits"], 0)

    def test_baseline_mismatch_blocks_all_candidates(self) -> None:
        output, capture = self.capture(checkpoints=True)
        rows = [self.candidate(output, capture, "candidate")]
        # Keep the artifact fingerprint valid while changing the captured oracle.
        image = capture["checkpoints"][0]["buffers"][0]["expected"]
        path = output / image["path"]
        data = bytearray(path.read_bytes())
        data[0] ^= 1
        path.write_bytes(data)
        image["sha256"] = hashlib.sha256(data).hexdigest()
        (output / "capture.json").write_text(json.dumps(capture))
        result = self.replay(output, search={"rounds": 1, "candidates": rows})
        self.assertFalse(result["ok"], result)
        self.assertFalse(result["search"]["baseline_correctness"]["ok"])
        row = result["search"]["candidates"][0]
        self.assertFalse(row["ok"])
        self.assertIsNone(row["correctness"])
        self.assertEqual(row["ordered_samples"], [])
        self.assertIn("baseline", row["error"])

    def test_later_baseline_failure_invalidates_prior_screening_and_stops_session(self) -> None:
        output, capture = self.capture(checkpoints=True)
        rows = [self.candidate(output, capture, identifier) for identifier in ("prior", "current", "later")]
        request = {"bundle": str(output / "capture.json"), "search": {"rounds": 1, "candidates": rows}}
        # Two commands per execution: baseline (2), one-time GPU warmup (8),
        # first candidate's correctness and ABBA (10), then second candidate
        # correctness (2). Submission 23 is the first checkpoint of the next
        # baseline measurement, not a candidate.
        for kind in ("mismatch", "timing"):
            with self.subTest(kind=kind):
                environment = {**os.environ, "DYLD_INSERT_LIBRARIES": str(self.fault_library),
                               "METAL_XRAY_TEST_FAULT_SUBMISSION": "23",
                               "METAL_XRAY_TEST_FAULT_KIND": kind}
                process = subprocess.run([str(self.tools["replay"])], input=json.dumps(request),
                                         env=environment, capture_output=True, text=True, check=True, timeout=30)
                result = json.loads(process.stdout)
                self.assertFalse(result["ok"], result)
                self.assertIn("screening baseline", result["error"])
                self.assert_execution(result["search"]["baseline_correctness"], capture)
                prior, current, later = result["search"]["candidates"]
                self.assert_screened(prior, capture, rounds=1)
                self.assertFalse(current["ok"])
                self.assert_execution(current["correctness"], capture)
                self.assertEqual(len(current["ordered_samples"]), 1)
                failed = current["ordered_samples"][0]
                self.assertEqual(failed["candidate_index"], 0)
                self.assertFalse(failed["ok"] if kind == "mismatch" else failed["timing_ok"])
                self.assertEqual([row["step"] for row in failed["step_results"]], [0])
                self.assertFalse(later["ok"])
                self.assertIsNone(later["correctness"])
                self.assertEqual(later["ordered_samples"], [])
                self.assertIn("screening baseline", later["error"])
                self.assertEqual(result["steps_replayed"], 15)

    def test_oversized_candidate_rejected_without_loading_then_valid_runs(self) -> None:
        output, capture = self.capture(checkpoints=True)
        huge = self.case / "huge.metal"
        with huge.open("wb") as stream:
            stream.truncate(2 * 1024**3)
        rows = [{"id": "oversized", "candidate": {
                    "pipeline": capture["steps"][0]["pipeline"], "source": str(huge), "sha256": "0" * 64}},
                self.candidate(output, capture, "valid")]
        result = self.replay(output, search={"rounds": 1, "candidates": rows})
        self.assertTrue(result["ok"], result)
        bad, good = result["search"]["candidates"]
        self.assertIn("byte budget", bad["error"])
        self.assertIsNone(bad["correctness"])
        self.assert_screened(good, capture, rounds=1)

    def test_search_protocol_rejects_invalid_bounds_ids_and_mixed_modes(self) -> None:
        # Protocol rejection must happen before trying to open a capture or a GPU.
        row = {"id": "valid", "candidate": {}}
        invalid = [({"rounds": rounds, "candidates": [row]}, {}) for rounds in (0, 6, True, 1.0, 1.5)]
        invalid += [({"rounds": 1, "candidates": rows}, {}) for rows in (
            [], [row, row], [{"id": "../escape", "candidate": {}}],
            [{"id": f"candidate-{index}", "candidate": {}} for index in range(65)])]
        invalid += [({"rounds": 1, "candidates": [row]}, {field: value}) for field, value in (
            ("candidate", {}), ("benchmark", {"rounds": 5}), ("repeats", 1))]
        for search, mixed in invalid:
            with self.subTest(search=search, mixed=mixed):
                result = self.replay(self.case / "missing", search=search, **mixed)
                self.assertFalse(result["ok"])
                self.assertNotIn("capture file does not exist", result["error"])

    def test_search_requires_intermediate_checkpoints(self) -> None:
        output, capture = self.capture()
        result = self.replay(output, search={"rounds": 1, "candidates": [self.candidate(output, capture, "valid")]})
        self.assertFalse(result["ok"])
        self.assertIn("per-step checkpoints", result["error"])


if __name__ == "__main__":
    unittest.main()
