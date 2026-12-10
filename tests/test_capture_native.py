"""Bounded real-Metal capture/replay regressions; no installed engine is changed."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import struct
import subprocess
import tempfile
import unittest


@unittest.skipUnless(platform.system() == "Darwin", "Metal requires macOS")
class TestCaptureNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("xcrun") is None:
            raise unittest.SkipTest("Xcode command-line tools are absent")
        from metal_xray.capture import build_capture_tools

        cls.temp = tempfile.TemporaryDirectory(prefix="metal-xray-capture-native-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.tools = build_capture_tools(cls.root / "tools")
        cls.fixture = cls.root / "capture-fixture"
        repo = Path(__file__).resolve().parents[1]
        subprocess.run([
            "xcrun", "clang++", "-std=c++17", "-fobjc-arc", "-O2",
            "-framework", "Foundation", "-framework", "Metal",
            "-I", str(repo / "src" / "metal_xray" / "native"),
            str(Path(__file__).with_name("capture_native_fixture.mm")),
            "-o", str(cls.fixture),
        ], capture_output=True, text=True, check=True, timeout=60)
        probe = subprocess.run([str(cls.fixture), "device"], capture_output=True, text=True, check=True, timeout=15)
        result = json.loads(probe.stdout)
        if result.get("error") == "no Metal device available":
            raise unittest.SkipTest("Metal device is absent")
        if not result.get("ok"):
            raise AssertionError(result)

    def setUp(self) -> None:
        self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="case-"))

    def capture(self, mode: str = "valid", *, dispatches: int = 2,
                max_bytes: int = 1 << 20, match: str = "producer",
                arm: bool = False, extra: list[str] | None = None,
                checkpoints: bool = False, request_id: str | None = None,
                expect_capture: bool = True, phase: str | None = None) -> tuple[Path, dict]:
        output = self.case / "bundle"
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("METAL_XRAY_CAPTURE_")}
        environment.update(
            METAL_XRAY_CAPTURE_LIBRARY=str(self.tools["runtime"]),
            METAL_XRAY_CAPTURE_DIR=str(output),
            METAL_XRAY_CAPTURE_DISPATCHES=str(dispatches),
            METAL_XRAY_CAPTURE_MAX_BYTES=str(max_bytes),
            METAL_XRAY_CAPTURE_MATCH=match,
        )
        if arm:
            environment["METAL_XRAY_CAPTURE_ARM_FILE"] = str(self.case / "armed")
        if checkpoints:
            environment["METAL_XRAY_CAPTURE_CHECKPOINTS"] = "per-step"
        if request_id is not None:
            environment["METAL_XRAY_CAPTURE_REQUEST_ID"] = request_id
        if phase is not None:
            environment["METAL_XRAY_CAPTURE_PHASE"] = phase
        process = subprocess.run([str(self.fixture), mode, *(extra or [])],
                                 env=environment, capture_output=True, text=True,
                                 timeout=30, check=False)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertTrue(json.loads(process.stdout)["ok"], process.stdout + process.stderr)
        if (output / "failure.json").exists():
            return output, json.loads((output / "failure.json").read_text())
        if not expect_capture:
            self.assertFalse((output / "capture.json").exists())
            return output, {}
        self.assertTrue((output / "capture.json").is_file(), process.stderr)
        return output, json.loads((output / "capture.json").read_text())

    def replay(self, output: Path, **request: object) -> dict:
        process = subprocess.run([str(self.tools["replay"])],
                                 input=json.dumps({"bundle": str(output / "capture.json"), **request}),
                                 capture_output=True, text=True, check=True, timeout=30)
        return json.loads(process.stdout)

    def test_dependent_steps_alias_offsets_inline_constants_and_grid_tails(self) -> None:
        from metal_xray.capture import validate_capture

        output, capture = self.capture()
        validated = validate_capture(output / "capture.json")
        self.assertTrue(validated["complete"])
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o700)
        for path in output.iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(capture["scope"]["dispatches"], 2)
        self.assertEqual(len(capture["buffers"]), 1)
        first, second = capture["steps"]
        self.assertNotEqual(first["pipeline"], second["pipeline"])
        self.assertEqual(first["grid"], [29, 1, 1])
        self.assertEqual(first["threads"], [8, 1, 1])
        self.assertEqual(first["kind"], "threads")
        bindings = {binding["index"]: binding for binding in second["bindings"]}
        self.assertEqual(bindings[0]["buffer"], bindings[1]["buffer"])
        self.assertEqual((bindings[0]["offset"], bindings[1]["offset"]), (256, 512))
        self.assertEqual(bindings[2]["hex"], "07000000")
        self.assertEqual(first["threadgroup_memory"], [{"index": 3, "length": 32}])
        self.assertEqual(capture["pipelines"][0]["constants"], [{"index": 7, "type": 33, "hex": "03000000"}])
        allocation = capture["buffers"][0]
        initial = struct.unpack("<256I", (output / allocation["initial"]["path"]).read_bytes())
        expected = struct.unpack("<256I", (output / allocation["expected"]["path"]).read_bytes())
        self.assertEqual(initial[64:93], (1,) * 29)
        self.assertEqual(expected[64:93], tuple(8 + 3 * i for i in range(29)))
        self.assertEqual(expected[128:157], tuple((8 + 3 * i) * 3 + 7 for i in range(29)))
        self.assertEqual(expected[:64], initial[:64])
        self.assertEqual(expected[157:], initial[157:])
        result = self.replay(output, repeats=3)
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["correctness_eligible"], result)
        self.assertEqual(result["steps_replayed"], 6)
        self.assertEqual(result["bytes_checked"], 3 * 1024)
        self.assertEqual(result["mismatch_count"], 0)

    def test_candidate_is_specialized_and_compared_against_allocation_oracle(self) -> None:
        output, capture = self.capture()
        library = capture["libraries"][0]
        original = (output / library["artifact"]["path"]).read_text()
        producer = next(pipeline for pipeline in capture["pipelines"] if pipeline["function"] == "producer")
        candidate = self.case / "candidate.metal"
        for correct in (True, False):
            with self.subTest(correct=correct):
                body = original if correct else original.replace("a[i] += scratch[lid];", "a[i] += scratch[lid] + 1u;")
                candidate.write_text(body)
                result = self.replay(output, candidate={
                    "pipeline": producer["id"], "source": str(candidate),
                    "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
                })
                self.assertEqual(result["ok"], correct, result)
                self.assertEqual(result["correctness_eligible"], correct, result)
                if not correct:
                    self.assertGreater(result["mismatch_count"], 0)
                    self.assertEqual(result["bytes_checked"], 1024)

    def test_untouched_padding_is_part_of_bad_candidate_oracle(self) -> None:
        output, capture = self.capture()
        source = (output / capture["libraries"][0]["artifact"]["path"]).read_text()
        candidate = self.case / "padding.metal"
        candidate.write_text(source.replace("a[i] += scratch[lid];", "a[i] += scratch[lid]; if (i == 0) a[29] = 0;"))
        producer = next(row for row in capture["pipelines"] if row["function"] == "producer")
        result = self.replay(output, candidate={"pipeline": producer["id"], "source": str(candidate),
                                               "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()})
        self.assertFalse(result["ok"], result)
        self.assertGreater(result["mismatch_count"], 0)
        self.assertEqual(result["mismatches"], [
            {"repeat": 0, "buffer": capture["buffers"][0]["id"], "offset": 372 + index,
             "expected": expected, "actual": 0}
            for index, expected in enumerate((0x40, 0x30, 0x20, 0x10))
        ])

    def test_engine_owned_quiescence_precedes_host_write_to_shared_arena(self) -> None:
        output, capture = self.capture("host_quiesce")
        expected = (output / capture["buffers"][0]["expected"]["path"]).read_bytes()
        self.assertEqual(struct.unpack_from("<I", expected)[0], 0x10203040)
        replay = self.replay(output)
        self.assertTrue(replay["ok"], replay)

    def test_host_quiescence_cannot_publish_an_incomplete_window(self) -> None:
        output, failure = self.capture("host_quiesce_incomplete", dispatches=3)
        self.assertIn("capture dispatch window incomplete at encoder end", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_provenance_and_snapshot_tampering_fail_before_replay(self) -> None:
        output, capture = self.capture()
        artifacts = [capture["libraries"][0]["artifact"], capture["buffers"][0]["initial"], capture["buffers"][0]["expected"]]
        for index, artifact in enumerate(artifacts):
            with self.subTest(artifact=artifact["path"]):
                changed = self.case / f"tamper-{index}"
                shutil.copytree(output, changed)
                path = changed / artifact["path"]
                data = bytearray(path.read_bytes())
                data[0] ^= 1
                path.write_bytes(data)
                result = self.replay(changed)
                self.assertFalse(result["ok"], result)
                self.assertIn("SHA-256", result["error"])
                self.assertEqual(result["steps_replayed"], 0)

    def test_incomplete_and_escaped_manifests_are_ineligible(self) -> None:
        output, capture = self.capture()
        for mutation in ("incomplete", "dispatch_count", "path_escape"):
            with self.subTest(mutation=mutation):
                changed = self.case / mutation
                shutil.copytree(output, changed)
                bundle = copy.deepcopy(capture)
                if mutation == "incomplete":
                    bundle["complete"] = False
                elif mutation == "dispatch_count":
                    bundle["scope"]["dispatches"] = 1
                else:
                    artifact = bundle["libraries"][0]["artifact"]
                    artifact["path"] = "../bundle/" + artifact["path"]
                (changed / "capture.json").write_text(json.dumps(bundle))
                result = self.replay(changed)
                self.assertFalse(result["correctness_eligible"], result)
                self.assertEqual(result["steps_replayed"], 0)

    def test_incomplete_window_never_emits_capture(self) -> None:
        output, failure = self.capture(dispatches=3)
        self.assertIn("incomplete", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_unselected_library_provenance_is_bounded_during_registration(self) -> None:
        source = subprocess.run([str(self.fixture), "source"], capture_output=True, check=True, timeout=10).stdout
        output, failure = self.capture("provenance_budget", max_bytes=2 * len(source) + 64)
        self.assertIn("retained source provenance", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_snapshot_budget_never_emits_capture(self) -> None:
        output, failure = self.capture(max_bytes=2048)
        self.assertIn("budget", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_zero_buffer_oracle_never_publishes_complete_capture(self) -> None:
        output, failure = self.capture("zero_oracle")
        self.assertIn("no buffer allocation oracle", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_native_replay_rejects_empty_allocation_oracle(self) -> None:
        output, capture = self.capture()
        capture["buffers"] = []
        for step in capture["steps"]:
            step["bindings"] = [binding for binding in step["bindings"] if "buffer" not in binding]
        (output / "capture.json").write_text(json.dumps(capture))
        replay = self.replay(output)
        self.assertFalse(replay["correctness_eligible"], replay)
        self.assertIn("no buffer allocation oracle", replay["error"])
        self.assertEqual(replay["steps_replayed"], 0)

    def test_unused_activity_flags_cannot_erase_reflected_resource_abi(self) -> None:
        output, capture = self.capture("unused_flags")
        self.assertTrue(capture["buffers"])
        replay = self.replay(output)
        self.assertTrue(replay["ok"], replay)

    def test_declared_unused_unhooked_binding_fails_before_capture(self) -> None:
        output, failure = self.capture("unused_flags_missing", dispatches=1)
        self.assertIn("missing active buffer binding hook", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_large_inactive_binding_is_not_snapshotted(self) -> None:
        output, capture = self.capture("inactive_large", max_bytes=8192)
        self.assertEqual([buffer["size_bytes"] for buffer in capture["buffers"]], [1024])
        self.assertTrue(all(binding["index"] != 9 for step in capture["steps"] for binding in step["bindings"]))
        self.assertTrue(all(binding["index"] != 10 for step in capture["steps"] for binding in step["bindings"]))
        self.assertTrue(all(memory["index"] != 4 for step in capture["steps"] for memory in step["threadgroup_memory"]))
        replay = self.replay(output)
        self.assertTrue(replay["ok"], replay)

    def test_later_pipeline_activates_persistent_large_binding(self) -> None:
        output, failure = self.capture("activate_large", max_bytes=8192)
        for detail in ("snapshot byte budget", "function=consumer", "slot=9", "buffer_length=4194304",
                       "snapshot_required=8388608", "spent=", "budget=8192"):
            self.assertIn(detail, failure["error"])
        self.assertFalse((output / "capture.json").exists())
        self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="active-large-"))
        output, capture = self.capture("activate_large", max_bytes=9 << 20)
        first, second = capture["steps"]
        self.assertFalse(any(binding["index"] == 9 for binding in first["bindings"]))
        binding = next(binding for binding in second["bindings"] if binding["index"] == 9)
        large = next(buffer for buffer in capture["buffers"] if buffer["id"] == binding["buffer"])
        self.assertEqual(large["size_bytes"], 4 << 20)
        initial = (output / large["initial"]["path"]).read_bytes()
        expected = (output / large["expected"]["path"]).read_bytes()
        self.assertEqual(struct.unpack_from("<I", expected)[0], 0x5A5A5A5B)
        self.assertEqual(expected[29 * 4:], initial[29 * 4:])
        replay = self.replay(output)
        self.assertTrue(replay["ok"], replay)

    def test_candidate_cannot_activate_unrecorded_binding(self) -> None:
        output, capture = self.capture("inactive_large", max_bytes=8192)
        source = (output / capture["libraries"][0]["artifact"]["path"]).read_text()
        source = source.replace("kernel void producer(device uint *a", "kernel void producer(device uint *large [[buffer(9)]], device uint *a")
        source = source.replace("a[i] += scratch[lid];", "a[i] += scratch[lid] + large[i];")
        candidate = self.case / "new-resource.metal"
        candidate.write_text(source)
        result = self.replay(output, candidate={"pipeline": capture["steps"][0]["pipeline"], "source": str(candidate),
                                               "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()})
        self.assertFalse(result["ok"], result)
        self.assertIn("missing active replay buffer binding", result["error"])
        self.assertEqual(result["steps_replayed"], 0)

    def test_late_unsupported_invalidates_pending_capture(self) -> None:
        output, failure = self.capture("unsupported")
        self.assertIn("unsupported indirect resource", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_commandbuffer_wait_before_encoder_fails_closed(self) -> None:
        output, failure = self.capture("command_wait")
        self.assertIn("command-buffer wait", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_commandbuffer_signal_after_encoder_fails_closed(self) -> None:
        output, failure = self.capture("command_signal")
        self.assertIn("command-buffer signal", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_overlapping_distinct_nocopy_buffers_fail_closed(self) -> None:
        output, failure = self.capture("overlap")
        self.assertIn("overlapping", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_private_allocation_preimage_uses_gpu_copy(self) -> None:
        output, _ = self.capture("private")
        result = self.replay(output)
        self.assertTrue(result["correctness_eligible"], result)
        self.assertEqual(result["bytes_checked"], 1024)

    def test_dispatchthreadgroups_preserves_grid_kind(self) -> None:
        output, capture = self.capture("threadgroups")
        self.assertEqual(capture["steps"][0]["kind"], "threadgroups")
        result = self.replay(output)
        self.assertTrue(result["ok"], result)

    def test_arming_freezes_gpu_state_after_uncaptured_warmup(self) -> None:
        output, capture = self.capture("arm", arm=True)
        initial = (output / capture["buffers"][0]["initial"]["path"]).read_bytes()
        self.assertEqual(struct.unpack_from("<I", initial, 256)[0], 8)
        result = self.replay(output)
        self.assertTrue(result["ok"], result)

    def test_start_match_does_not_filter_later_dispatches(self) -> None:
        output, capture = self.capture(match="consumer", dispatches=1)
        self.assertEqual(capture["scope"]["dispatches"], 1)
        self.assertEqual(capture["pipelines"][0]["function"], "consumer")
        result = self.replay(output)
        self.assertTrue(result["ok"], result)

    def test_same_queue_fence_wait_covers_preimages_even_encoded_last(self) -> None:
        output, capture = self.capture("fence")
        initial = (output / capture["buffers"][0]["initial"]["path"]).read_bytes()
        self.assertEqual(struct.unpack_from("<I", initial, 256)[0], 1)
        result = self.replay(output)
        self.assertTrue(result["ok"], result)

    def test_later_same_queue_encoders_preserve_captured_postimage(self) -> None:
        for mode in ("continuation_same", "continuation_committed"):
            with self.subTest(mode=mode):
                self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="continuation-"))
                output, capture = self.capture(mode)
                self.assertTrue(capture["complete"], capture)
                expected = (output / capture["buffers"][0]["expected"]["path"]).read_bytes()
                self.assertEqual(struct.unpack_from("<I", expected, 512)[0], 31)
                replay = self.replay(output)
                self.assertTrue(replay["ok"], replay)

    def test_unordered_later_encoders_fail_without_deadlock(self) -> None:
        for mode, message in (("continuation_uncommitted", "uncommitted capture command"),
                              ("continuation_crossqueue", "cross-queue"),
                              ("continuation_preenqueued", "already-enqueued successor")):
            with self.subTest(mode=mode):
                self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="unordered-"))
                output, failure = self.capture(mode)
                self.assertIn(message, failure["error"])
                self.assertFalse((output / "capture.json").exists())

    def test_modern_reflection_without_legacy_arguments_replays(self) -> None:
        output, capture = self.capture("modern_reflection")
        self.assertTrue(capture["complete"], capture)
        replay = self.replay(output)
        self.assertTrue(replay["ok"], replay)

    def test_missing_reflection_reports_exact_pipeline_context(self) -> None:
        output, failure = self.capture("missing_reflection")
        for context in ("function=producer", "pipeline=pipeline_0", "library=library_0",
                        "constants=", "03000000", "NSError=", "arguments=nil", "bindings=nil"):
            self.assertIn(context, failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_missing_active_binding_fails_without_changing_original_execution(self) -> None:
        output, failure = self.capture("missing_binding")
        self.assertIn("missing active buffer binding", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_nonaliasable_automatic_shared_heap_replays(self) -> None:
        output, _ = self.capture("heap")
        result = self.replay(output)
        self.assertTrue(result["ok"], result)

    def test_heap_allocator_reuse_invalidates_capture(self) -> None:
        output, failure = self.capture("reuse")
        self.assertIn("allocation reused", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_host_fill_started_before_selection_fails_closed(self) -> None:
        output, failure = self.capture("host_fill_before")
        self.assertIn("host fill", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_host_fill_started_during_capture_fails_closed(self) -> None:
        output, failure = self.capture("host_fill_during")
        self.assertIn("host fill", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_completed_host_fill_does_not_poison_later_capture(self) -> None:
        output, _ = self.capture("host_fill_completed")
        result = self.replay(output)
        self.assertTrue(result["ok"], result)

    def test_replay_accounts_repeated_artifact_allocation_sizes(self) -> None:
        output, capture = self.capture()
        allocation = capture["buffers"][0]
        repeated = []
        for index in range(256):
            row = copy.deepcopy(allocation)
            row.update(id=f"large_{index}", size_bytes=1 << 24)
            row["initial"]["size_bytes"] = 1 << 24
            row["expected"]["size_bytes"] = 1 << 24
            repeated.append(row)
        capture["buffers"] = repeated
        (output / "capture.json").write_text(json.dumps(capture))
        result = self.replay(output)
        self.assertFalse(result["ok"], result)
        self.assertIn("byte budget", result["error"])
        self.assertEqual(result["steps_replayed"], 0)

    def test_candidate_must_be_executed_not_merely_registered(self) -> None:
        output, capture = self.capture()
        unused = copy.deepcopy(capture["pipelines"][0])
        unused["id"] = "unused_pipeline"
        capture["pipelines"].append(unused)
        (output / "capture.json").write_text(json.dumps(capture))
        artifact = capture["libraries"][0]["artifact"]
        result = self.replay(output, candidate={"pipeline": unused["id"],
                                               "source": str(output / artifact["path"]),
                                               "sha256": artifact["sha256"]})
        self.assertFalse(result["ok"], result)
        self.assertIn("not used", result["error"])
        self.assertEqual(result["steps_replayed"], 0)

    def test_closed_encoder_on_other_queue_is_still_outstanding(self) -> None:
        output, failure = self.capture("crossqueue")
        self.assertIn("cross-queue outstanding", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_samequeue_pending_predecessor_requires_explicit_fence(self) -> None:
        output, failure = self.capture("unordered_samequeue")
        self.assertIn("predecessor lacks", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_missing_later_binding_preserves_untracked_inactive_slot(self) -> None:
        output, failure = self.capture("missing_later_binding")
        self.assertIn("missing active buffer binding", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_preimage_allocation_failure_restores_original_encoder(self) -> None:
        output, failure = self.capture("fault_preimage")
        self.assertIn("snapshot arguments", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_postimage_allocation_failure_restores_original_encoder(self) -> None:
        output, failure = self.capture("fault_postimage")
        self.assertIn("snapshot arguments", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_process_dependency_after_encoder_creation_is_sticky(self) -> None:
        output, failure = self.capture("unsafe_process")
        self.assertIn("process dependency", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_capture_scoped_cpu_access_before_selection_is_allowed(self) -> None:
        output, _ = self.capture("access_before")
        self.assertTrue(self.replay(output)["ok"])

    def test_capture_scoped_cpu_access_during_window_fails(self) -> None:
        output, failure = self.capture("access_during")
        self.assertIn("synchronous host access", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_completed_external_gpu_command_allows_selection(self) -> None:
        output, _ = self.capture("external_completed")
        self.assertTrue(self.replay(output)["ok"])

    def test_pending_external_gpu_command_blocks_selection(self) -> None:
        output, failure = self.capture("external_pending")
        self.assertIn("external GPU command", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_external_gpu_command_during_window_invalidates_capture(self) -> None:
        output, failure = self.capture("external_during")
        self.assertIn("external GPU command", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_external_gpu_work_on_selected_command_invalidates_capture(self) -> None:
        output, failure = self.capture("external_same_command")
        self.assertIn("external GPU command", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_discarded_external_gpu_command_retires_selection_hazard(self) -> None:
        output, _ = self.capture("external_discard")
        self.assertTrue(self.replay(output)["ok"])

    def test_completed_cpu_event_dependencies_allow_later_capture(self) -> None:
        output, _ = self.capture("cpu_dependency_completed")
        self.assertTrue(self.replay(output)["ok"])

    def test_pending_cpu_event_wait_blocks_capture_selection(self) -> None:
        output, failure = self.capture("cpu_dependency_before")
        self.assertIn("CPU dependency", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_cpu_event_signal_during_capture_invalidates_window(self) -> None:
        output, failure = self.capture("cpu_dependency_during")
        self.assertIn("CPU dependency", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_cpu_event_wait_during_window_still_requires_provenance(self) -> None:
        output, failure = self.capture("cpu_dependency_wait_during")
        self.assertIn("CPU dependency", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_unknown_cpu_wait_after_window_is_not_assumed_observation(self) -> None:
        output, failure = self.capture("cpu_dependency_unknown_after")
        self.assertIn("matching terminal GPU signal", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_completed_gpu_shared_event_signal_allows_later_capture(self) -> None:
        output, _ = self.capture("gpu_signal_completed")
        self.assertTrue(self.replay(output)["ok"])

    def test_pending_gpu_shared_event_signal_blocks_selection(self) -> None:
        output, failure = self.capture("gpu_signal_pending")
        self.assertIn("external GPU command", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_terminal_gpu_signal_permits_matching_cpu_observation(self) -> None:
        output, _ = self.capture("gpu_terminal")
        self.assertTrue(self.replay(output)["ok"])

    def test_terminal_gpu_signal_does_not_prove_larger_wait_value(self) -> None:
        output, failure = self.capture("gpu_terminal_wrong_value")
        self.assertIn("matching terminal GPU signal", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_foreign_gpu_signal_failure_reports_bounded_causal_context(self) -> None:
        output, failure = self.capture("gpu_foreign_signal", request_id="target", phase="decode")
        self.assertIn("GPU event signal is not terminal", failure["error"])
        self.assertEqual(failure["context"], {
            "operation": "gpu_event_signal", "selected_command_matches": False,
            "same_queue": True, "selected_command_completed": False,
            "captured_dispatches": 1, "requested_dispatches": 2,
            "encoder_closed": False, "window_finished": False,
            "pending_dispatch": False, "selected_phase": "decode",
            "quiescence_blocker": "capture window is not complete and closed"})
        self.assertFalse((output / "capture.json").exists())

    def test_foreign_signal_quiesces_closed_submitted_capture_before_encoding(self) -> None:
        for mode in ("gpu_quiesce_success", "gpu_quiesce_crossqueue", "gpu_quiesce_later"):
            with self.subTest(mode=mode):
                self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="quiesce-"))
                output, captured = self.capture(mode)
                self.assertTrue(captured["complete"], captured)
                result = self.replay(output)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["bytes_checked"], 1024)
                if mode == "gpu_quiesce_later":
                    expected = (output / captured["buffers"][0]["expected"]["path"]).read_bytes()
                    self.assertEqual(struct.unpack_from("<I", expected, 512)[0], 31)

    def test_foreign_signal_never_waits_on_unsubmitted_or_queue_cycle(self) -> None:
        for mode, blocker in (
            ("gpu_quiesce_unsubmitted", "selected command has not been submitted"),
            ("gpu_quiesce_cycle", "same-queue command is enqueued but unsubmitted"),
            ("gpu_quiesce_incoming_enqueued", "incoming same-queue signal command is enqueued but unsubmitted"),
            ("gpu_quiesce_error", "selected command failed"),
            ("gpu_quiesce_ancestor", "fence dependency is not safely submitted"),
        ):
            with self.subTest(mode=mode):
                self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="quiesce-rejected-"))
                output, failure = self.capture(mode)
                self.assertIn("GPU event signal is not terminal", failure["error"])
                self.assertEqual(failure["context"]["quiescence_blocker"], blocker)
                self.assertFalse((output / "capture.json").exists())

    def test_foreign_signal_quiescence_timeout_cannot_publish_late_success(self) -> None:
        output, failure = self.capture("gpu_quiesce_timeout")
        self.assertIn("quiescence exceeded 2 seconds", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_completion_callback_cannot_publish_after_quiescence_deadline(self) -> None:
        output, failure = self.capture("gpu_quiesce_deadline_race")
        self.assertIn("quiescence exceeded 2 seconds", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_bfloat_scalar_and_vector_buffers_capture_and_replay(self) -> None:
        root = self.case
        for lanes in (1, 2, 3, 4):
            mode = "bfloat" if lanes == 1 else f"bfloat{lanes}"
            with self.subTest(type=mode):
                self.case = root / mode
                self.case.mkdir()
                output, capture = self.capture(mode)
                self.assertTrue(capture["complete"])
                allocation = capture["buffers"][0]
                initial = (output / allocation["initial"]["path"]).read_bytes()
                self.assertEqual(struct.unpack_from("<29H", initial, 256), (0x3F80,) * 29)
                expected = (output / allocation["expected"]["path"]).read_bytes()
                stride = 4 if lanes == 3 else lanes
                for index in range(29):
                    bits = struct.unpack("<I", struct.pack("<f", float((8 + 3 * index) * 3 + 7)))[0]
                    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
                    self.assertEqual(struct.unpack_from(f"<{lanes}H", expected, 512 + 2 * stride * index), (rounded,) * lanes)
                result = self.replay(output)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["bytes_checked"], 1024)
        self.case = root

    def test_indirect_pointer_rejection_identifies_function_slot_and_type(self) -> None:
        output, failure = self.capture("indirect")
        self.assertIn("function 'producer' buffer[0]", failure["error"])
        self.assertIn("MTLDataType=60", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_success_releases_captured_original_allocation(self) -> None:
        output, capture = self.capture("release")
        self.assertTrue(capture["complete"])
        self.assertTrue(self.replay(output)["ok"])

    def test_repeated_prearm_command_buffers_release_original_allocations(self) -> None:
        output, capture = self.capture("prearm_release", arm=True)
        self.assertTrue(capture["complete"])
        self.assertTrue(self.replay(output)["ok"])

    def test_failure_releases_allocation_after_gpu_completion(self) -> None:
        output, failure = self.capture("release_failure", dispatches=3)
        self.assertIn("incomplete", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_discard_releases_uncommitted_capture_after_failure(self) -> None:
        output, failure = self.capture("release_discard")
        self.assertIn("discarding", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def compile_metallib(self) -> tuple[Path, Path]:
        source = self.case / "library.metal"
        process = subprocess.run([str(self.fixture), "source"], capture_output=True, check=True, timeout=10)
        source.write_bytes(process.stdout)
        air = self.case / "library.air"
        compiled = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-fno-fast-math", "-c", str(source), "-o", str(air)],
                                  capture_output=True, text=True, timeout=30)
        if compiled.returncode:
            unavailable = ("cannot find", "unable to find", "not installed", "missing Metal Toolchain")
            if any(message in compiled.stderr for message in unavailable):
                self.skipTest("Metal offline compiler is unavailable")
            self.fail(compiled.stderr)
        metallib = self.case / "library.metallib"
        subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(metallib)], capture_output=True, text=True, check=True, timeout=30)
        return source, metallib

    def test_binary_archive_hit_preserves_frozen_library_reflection(self) -> None:
        _, metallib = self.compile_metallib()
        archive = self.case / "pipeline-archive.bin"
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("METAL_XRAY_CAPTURE_")}
        seed = subprocess.run([str(self.fixture), "archive_seed", str(metallib), str(archive)],
                              env=environment, capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(seed.returncode, 0, seed.stdout + seed.stderr)
        self.assertTrue(json.loads(seed.stdout)["ok"], seed.stdout)
        output, capture = self.capture("metallib_archive", extra=[str(metallib), str(archive)])
        self.assertTrue(capture["complete"], capture)
        self.assertTrue(capture["buffers"])
        metallib.unlink()
        archive.unlink()
        replay = self.replay(output)
        self.assertTrue(replay["ok"], replay)
        self.assertEqual(replay["bytes_checked"], 1024)

    def test_metallib_provenance_replays_without_source_guessing(self) -> None:
        source, metallib = self.compile_metallib()
        output, capture = self.capture("metallib", extra=[str(metallib)])
        self.assertEqual(capture["libraries"][0]["kind"], "metallib")
        metallib.unlink()
        result = self.replay(output)
        self.assertTrue(result["ok"], result)
        candidate = {"pipeline": capture["pipelines"][0]["id"], "source": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        result = self.replay(output, candidate=candidate)
        self.assertFalse(result["ok"], result)
        self.assertIn("compile options", result["error"])

    def test_capture_residency_admission_counts_replay_allocation(self) -> None:
        output, failure = self.capture("residency_budget", max_bytes=2 << 30)
        self.assertIn("replay aggregate allocation byte budget", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_checkpoints_expose_intermediate_errors_masked_by_later_step(self) -> None:
        for checkpoints in (False, True):
            with self.subTest(checkpoints=checkpoints):
                self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="masked-"))
                output, captured = self.capture("masked", checkpoints=checkpoints)
                source = (output / captured["libraries"][0]["artifact"]["path"]).read_text()
                candidate = self.case / "candidate.metal"
                candidate.write_text(source.replace("a[i] += scratch[lid];", "a[i] += scratch[lid] + 1u;"))
                replay = self.replay(output, candidate={"pipeline": captured["steps"][0]["pipeline"],
                    "source": str(candidate), "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()})
                self.assertEqual(replay["ok"], not checkpoints, replay)
                if checkpoints:
                    checks = replay["executions"][0]["step_results"]
                    self.assertFalse(checks[0]["ok"])
                    self.assertTrue(checks[1]["ok"])
                    self.assertEqual(replay["bytes_checked"], 2048)
                    self.assertEqual(captured["checkpoints"][-1]["buffers"][0]["expected"],
                                     captured["buffers"][0]["expected"])

    def test_checkpoint_budget_reserves_every_remaining_image(self) -> None:
        source = subprocess.run([str(self.fixture), "source"], capture_output=True, check=True, timeout=10).stdout
        output, failure = self.capture(checkpoints=True, max_bytes=len(source) + 2 * 1024 + 32)
        self.assertIn("snapshot byte budget", failure["error"])
        self.assertFalse((output / "capture.json").exists())

    def test_checkpoint_hash_and_coverage_are_validated_before_execution(self) -> None:
        output, captured = self.capture(checkpoints=True)
        self.assertTrue(self.replay(output)["ok"])
        for mutation in ("hash", "missing", "final"):
            changed = self.case / mutation
            shutil.copytree(output, changed)
            manifest = copy.deepcopy(captured)
            if mutation == "hash":
                path = changed / manifest["checkpoints"][0]["buffers"][0]["expected"]["path"]
                path.write_bytes(b"x" * 1024)
            elif mutation == "missing":
                manifest["checkpoints"][0]["buffers"] = []
            else:
                manifest["checkpoints"][-1]["buffers"][0]["expected"] = manifest["buffers"][0]["initial"]
            (changed / "capture.json").write_text(json.dumps(manifest))
            replay = self.replay(changed)
            self.assertFalse(replay["ok"], replay)
            self.assertEqual(replay["steps_replayed"], 0)

    def test_final_checkpoint_cannot_omit_declared_unbound_allocation(self) -> None:
        output, captured = self.capture(checkpoints=True)
        unused = copy.deepcopy(captured["buffers"][0])
        unused["id"] = "unbound_allocation"
        captured["buffers"].append(unused)
        (output / "capture.json").write_text(json.dumps(captured))
        replay = self.replay(output)
        self.assertFalse(replay["ok"], replay)
        self.assertFalse(replay["correctness_eligible"], replay)
        self.assertIn("final checkpoint must cover every declared allocation", replay["error"])
        self.assertEqual(replay["steps_replayed"], 0)

    def test_request_selector_skips_background_and_preserves_actual_phase(self) -> None:
        output, captured = self.capture("request_select", request_id="target")
        self.assertEqual(captured["scope"]["request"], {
            "id": "target", "attribution": "verified", "phase": "decode", "token_position": 3, "batch_size": 1})
        self.assertTrue(self.replay(output)["ok"])

    def test_request_context_is_immutable_and_unknown_phase_stays_absent(self) -> None:
        for mode in ("request_unknown", "request_tls", "request_repeat", "request_change"):
            self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="request-"))
            output, captured = self.capture(mode, request_id="target")
            if mode == "request_change":
                self.assertIn("request context changed", captured["error"])
            else:
                self.assertEqual(captured["scope"]["request"]["id"], "target")
                if mode == "request_unknown":
                    self.assertNotIn("phase", captured["scope"]["request"])
                self.assertTrue(self.replay(output)["ok"])

    def test_request_selector_rejects_unmatched_and_unattributed_work(self) -> None:
        for mode in ("request", "request_unattributed", "valid"):
            self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="unmatched-"))
            self.capture(mode, request_id="different", expect_capture=False)

    def test_phase_selector_matches_actual_decode_after_same_request_prefill(self) -> None:
        for phase in ("prefill", "decode"):
            self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="phase-"))
            output, captured = self.capture("request_phase_select", request_id="target", phase=phase)
            self.assertEqual(captured["scope"]["request"]["phase"], phase)
            self.assertEqual(captured["scope"]["request"]["attribution"], "verified")
            self.assertTrue(self.replay(output)["ok"])

    def test_phase_selector_never_guesses_missing_or_unattributed_phase(self) -> None:
        for mode in ("request_unknown", "request_unattributed", "valid"):
            self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="unknown-phase-"))
            output, captured = self.capture(mode, phase="decode", expect_capture=False)
            self.assertEqual(captured, {})
            self.assertFalse((output / "capture.json").exists())

    def test_mixed_or_changed_phase_invalidates_selected_request_window(self) -> None:
        for mode in ("request_phase_mixed", "request_phase_change"):
            self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="mixed-phase-"))
            output, failure = self.capture(mode, request_id="target", phase="decode")
            self.assertIn("request context changed", failure["error"])
            self.assertFalse((output / "capture.json").exists())

    def test_invalid_phase_selector_fails_closed(self) -> None:
        for phase in ("", "unknown", "Decode"):
            self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="invalid-phase-"))
            output, failure = self.capture("request", phase=phase)
            self.assertIn("invalid capture phase selector", failure["error"])
            self.assertFalse((output / "capture.json").exists())

    def test_finite_capture_explicitly_reports_unattributed_scope(self) -> None:
        _, captured = self.capture()
        self.assertEqual(captured["scope"]["request"], {"attribution": "unattributed"})

    def test_transitive_and_reused_fences_cover_three_encoders(self) -> None:
        for mode in ("fence_transitive", "fence_reused"):
            self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="fence-"))
            output, captured = self.capture(mode)
            initial = (output / captured["buffers"][0]["initial"]["path"]).read_bytes()
            self.assertEqual(struct.unpack_from("<I", initial, 256)[0], 1)
            self.assertTrue(self.replay(output)["ok"])

    def test_benchmark_resets_every_sample_and_retains_abba_order(self) -> None:
        output, _ = self.capture(checkpoints=True)
        replay = self.replay(output, benchmark={"rounds": 5})
        self.assertTrue(replay["ok"], replay)
        self.assertEqual(replay["steps_replayed"], 120)
        for phase in ("before", "measurement", "after"):
            rows = replay["benchmark"]["phases"][phase]["ordered_samples"]
            self.assertEqual([row["candidate_index"] for row in rows],
                             [index for r in range(5) for index in ((0, 1, 1, 0) if r % 2 == 0 else (1, 0, 0, 1))])
            for row in rows:
                self.assertTrue(row["correctness_eligible"], row)
                self.assertTrue(row["timing_ok"], row)
                self.assertEqual(row["bytes_checked"], 2048)

    def test_benchmark_rejects_incorrect_candidate_in_every_sample(self) -> None:
        from metal_xray.capture_benchmark import controlled_compare_capture

        output, captured = self.capture(checkpoints=True)
        source = (output / captured["libraries"][0]["artifact"]["path"]).read_text()
        candidate = self.case / "incorrect.metal"
        candidate.write_text(source.replace("a[i] += scratch[lid];", "a[i] += scratch[lid] + 1u;"))
        report = controlled_compare_capture(output, candidate_source=candidate,
                                            pipeline=captured["steps"][0]["pipeline"], rounds=5)
        self.assertFalse(report["eligible"], report)
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        phases = report["raw"]["benchmark"]["phases"]
        self.assertTrue(all(row["ok"] for phase in ("before", "after") for row in phases[phase]["ordered_samples"]))
        for row in phases["measurement"]["ordered_samples"]:
            self.assertEqual(row["correctness_eligible"], row["candidate_index"] == 0, row)

    def test_completion_during_handler_registration_does_not_deadlock(self) -> None:
        output, captured = self.capture("completion_registration")
        self.assertTrue(captured["complete"])
        self.assertTrue(self.replay(output)["ok"])

    def test_verified_metallib_candidate_binds_artifact_and_specialization(self) -> None:
        from metal_xray.capture_provenance import prepare_candidate, seal_compilation, verify_candidate

        source_root = self.case / "inputs"
        source_root.mkdir()
        source = source_root / "library.metal"
        original = subprocess.run([str(self.fixture), "source"], capture_output=True, check=True, timeout=10).stdout
        source.write_bytes(original.replace(b"constant uint factor [[function_constant(7)]];",
                                            b"constant uint factor [[function_constant(7)]]; constant uint fixture_bias [[function_constant(8)]];")
                           .replace(b"i * factor + add", b"i * factor + add + fixture_bias"))
        compiler = subprocess.run(["xcrun", "-sdk", "macosx", "--find", "metal"],
                                  capture_output=True, text=True, timeout=10)
        if compiler.returncode:
            self.skipTest("Metal offline compiler unavailable: " + compiler.stderr)
        linker = subprocess.check_output(["xcrun", "-sdk", "macosx", "--find", "metallib"], text=True, timeout=10).strip()
        sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True, timeout=10).strip()
        flags = ["-std=metal3.1", "-fno-fast-math"]
        air, library = self.case / "unit.air", self.case / "library.metallib"
        compiled = subprocess.run([compiler.stdout.strip(), *flags, "-isysroot", sdk,
                                   "-c", source.name, "-o", str(air)], cwd=source_root,
                                  capture_output=True, text=True, timeout=30)
        if compiled.returncode and any(message in compiled.stderr for message in
                                      ("cannot find", "unable to find", "not installed", "missing Metal Toolchain")):
            self.skipTest(compiled.stderr)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        subprocess.run([linker, str(air), "-o", str(library)], capture_output=True, check=True, timeout=30)
        output, captured = self.capture("metallib_constants", extra=[str(library)])
        selected = next(row for row in captured["pipelines"] if row["function"] == "producer")
        provenance = self.case / "provenance"
        seal_compilation(source_root=source_root, source=source.name, dependencies=[],
                         compiler=compiler.stdout.strip(), linker=linker, sdk=sdk,
                         compile_flags=flags, link_flags=[], environment=dict(os.environ),
                         captured_library=library, entrypoint="producer", constants=selected["constants"],
                         output=provenance)
        candidate = verify_candidate(prepare_candidate(provenance / "provenance.json", source, self.case / "candidate"))
        candidate["pipeline"] = selected["id"]
        replay = self.replay(output, candidate=candidate)
        self.assertTrue(replay["ok"], replay)
        # Array order is not specialization identity. Exercise capture/proof and
        # request/proof order independently without rewriting either sealed file.
        selected["constants"].reverse()
        (output / "capture.json").write_text(json.dumps(captured))
        self.assertTrue(self.replay(output, candidate=candidate)["ok"])
        from metal_xray.capture_benchmark import controlled_compare_capture
        benchmark = controlled_compare_capture(output, pipeline=selected["id"],
            candidate_manifest=self.case / "candidate" / "candidate.json", rounds=5)
        self.assertTrue(benchmark["raw"]["ok"], benchmark)
        candidate["metadata"]["constants"].reverse()
        self.assertTrue(self.replay(output, candidate=candidate)["ok"])
        substituted = copy.deepcopy(candidate)
        other = self.case / "substituted.metallib"
        data = bytearray(Path(candidate["artifact"]).read_bytes())
        data[-1] ^= 1
        other.write_bytes(data)
        substituted.update(artifact=str(other), sha256=hashlib.sha256(data).hexdigest())
        replay = self.replay(output, candidate=substituted)
        self.assertFalse(replay["ok"], replay)
        self.assertIn("artifact contradicts provenance", replay["error"])
        self.assertEqual(replay["steps_replayed"], 0)
        changed = next(row for row in candidate["metadata"]["constants"] if row["index"] == 7)
        changed["hex"] = "04000000"
        replay = self.replay(output, candidate=candidate)
        self.assertFalse(replay["ok"], replay)
        self.assertIn("specialization provenance", replay["error"])
        self.assertEqual(replay["steps_replayed"], 0)

    def test_header_only_disables_capture_when_unconfigured(self) -> None:
        environment = {key: value for key, value in os.environ.items() if not key.startswith("METAL_XRAY_CAPTURE_")}
        process = subprocess.run([str(self.fixture), "valid"], env=environment, capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue(json.loads(process.stdout)["ok"])
        environment["METAL_XRAY_CAPTURE_LIBRARY"] = str(self.case / "missing.dylib")
        process = subprocess.run([str(self.fixture), "valid"], env=environment, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("configured capture library failed", process.stderr)

    def test_gpu_verifier_detects_single_byte_and_tail_mismatch_in_large_buffer(self) -> None:
        output, capture = self.capture()
        alloc = capture["buffers"][0]
        init_p = output / alloc["initial"]["path"]
        exp_p = output / alloc["expected"]["path"]
        pad = b"\x00" * (65541 - alloc["size_bytes"])  # >= 65536 and % 16 == 5
        init_bytes = init_p.read_bytes() + pad
        exp_bytes = exp_p.read_bytes() + pad
        init_p.write_bytes(init_bytes)
        exp_p.write_bytes(exp_bytes)
        alloc["size_bytes"] = len(init_bytes)
        alloc["initial"].update(size_bytes=len(init_bytes), sha256=hashlib.sha256(init_bytes).hexdigest())
        alloc["expected"].update(size_bytes=len(exp_bytes), sha256=hashlib.sha256(exp_bytes).hexdigest())
        (output / "capture.json").write_text(json.dumps(capture))
        clean = self.replay(output, repeats=2)
        self.assertTrue(clean["ok"], clean)
        self.assertEqual(clean["bytes_checked"], 2 * 65541)
        for bad_offset in (12345, 65540):
            with self.subTest(bad_offset=bad_offset):
                mutated = bytearray(exp_bytes)
                mutated[bad_offset] ^= 0x5A
                exp_p.write_bytes(mutated)
                alloc["expected"]["sha256"] = hashlib.sha256(mutated).hexdigest()
                (output / "capture.json").write_text(json.dumps(capture))
                bad = self.replay(output)
                self.assertFalse(bad["ok"], bad)
                self.assertEqual(bad["mismatch_count"], 1)
                self.assertEqual(bad["mismatches"][0]["offset"], bad_offset)

    def test_gpu_verifier_grid_stride_readonly_skip_and_multibuffer_recovery(self) -> None:
        output, capture = self.capture(checkpoints=True)
        alloc0 = capture["buffers"][0]
        # Pad writable buffer_0 to 65541 bytes (>= 65536, % 16 == 5)
        init0 = (output / alloc0["initial"]["path"]).read_bytes() + b"\x00" * (65541 - alloc0["size_bytes"])
        exp0 = (output / alloc0["expected"]["path"]).read_bytes() + b"\x00" * (65541 - alloc0["size_bytes"])
        (output / alloc0["initial"]["path"]).write_bytes(init0)
        (output / alloc0["expected"]["path"]).write_bytes(exp0)
        alloc0["size_bytes"] = len(init0)
        alloc0["initial"].update(size_bytes=len(init0), sha256=hashlib.sha256(init0).hexdigest())
        alloc0["expected"].update(size_bytes=len(exp0), sha256=hashlib.sha256(exp0).hexdigest())
        # Add read-only buffer_ro of size 1048581 (1 MiB + 5) to exercise GCD equal_bytes,
        # grid-stride mxray_check_bytes (>65536 uint4 chunks), verify_flags idx>0, ro_gpu warmup,
        # matches_initial skip, and restoration after a candidate corrupts a read-only buffer.
        ro_size = 1048581
        ro_bytes = bytes((i * 31) & 0xFF for i in range(ro_size))
        ro_sha = hashlib.sha256(ro_bytes).hexdigest()
        (output / "buffer_ro.initial.bin").write_bytes(ro_bytes)
        (output / "buffer_ro.expected.bin").write_bytes(ro_bytes)
        capture["buffers"].append({
            "id": "buffer_ro", "size_bytes": ro_size,
            "initial": {"path": "buffer_ro.initial.bin", "size_bytes": ro_size, "sha256": ro_sha},
            "expected": {"path": "buffer_ro.expected.bin", "size_bytes": ro_size, "sha256": ro_sha},
        })
        # Bind buffer_ro at step 0's existing unused buffer(1) slot (producer only writes buffer(0))
        for binding in capture["steps"][0]["bindings"]:
            if binding["index"] == 1:
                binding["buffer"] = "buffer_ro"
                binding["offset"] = 0
        for idx, cp in enumerate(capture["checkpoints"]):
            for entry in cp["buffers"]:
                if entry["buffer"] == alloc0["id"]:
                    if idx == len(capture["checkpoints"]) - 1:
                        entry["expected"] = dict(alloc0["expected"])
                    else:
                        mid_p = output / entry["expected"]["path"]
                        mid_bytes = mid_p.read_bytes() + b"\x00" * (65541 - entry["expected"]["size_bytes"])
                        mid_p.write_bytes(mid_bytes)
                        entry["expected"].update(size_bytes=len(mid_bytes), sha256=hashlib.sha256(mid_bytes).hexdigest())
            cp["buffers"].append({
                "buffer": "buffer_ro",
                "expected": {"path": "buffer_ro.expected.bin", "size_bytes": ro_size, "sha256": ro_sha},
            })
        (output / "capture.json").write_text(json.dumps(capture))
        # Build one candidate that corrupts buffer_ro at offset 1048500 (>1 MiB, grid-stride iter 2)
        # and a clean candidate after it to prove read-only restoration works across candidates.
        lib_src = (output / capture["libraries"][0]["artifact"]["path"]).read_text()
        self.assertIn("a[i] += scratch[lid];", lib_src)
        bad_src = lib_src.replace(
            "a[i] += scratch[lid];",
            "if (i == 0) { ((device uchar *)b)[1048500] ^= 0x3C; } a[i] += scratch[lid];",
            1,
        )
        bad_path = self.case / "corrupt_ro.metal"
        bad_path.write_text(bad_src)
        good_path = self.case / "clean.metal"
        good_path.write_text(lib_src)
        p0 = capture["steps"][0]["pipeline"]
        rows = [
            {"id": "corrupt_ro", "candidate": {"pipeline": p0, "source": str(bad_path),
                                                "sha256": hashlib.sha256(bad_path.read_bytes()).hexdigest()}},
            {"id": "clean_after", "candidate": {"pipeline": p0, "source": str(good_path),
                                                 "sha256": hashlib.sha256(good_path.read_bytes()).hexdigest()}},
        ]
        search_res = self.replay(output, search={"rounds": 1, "candidates": rows})
        self.assertTrue(search_res["ok"], search_res)
        bad_row, good_row = search_res["search"]["candidates"]
        self.assertFalse(bad_row["ok"])
        self.assertEqual(bad_row["correctness"]["mismatch_count"], 1)
        self.assertTrue(good_row["ok"], good_row)
        # Also verify tail mismatch at offset 1048580 (>1 MiB + tail) in buffer_ro
        mutated_ro = bytearray(ro_bytes)
        mutated_ro[1048580] ^= 0x77
        (output / "buffer_ro.expected.bin").write_bytes(mutated_ro)
        mut_sha = hashlib.sha256(mutated_ro).hexdigest()
        capture["buffers"][-1]["expected"]["sha256"] = mut_sha
        for cp in capture["checkpoints"]:
            for entry in cp["buffers"]:
                if entry["buffer"] == "buffer_ro":
                    entry["expected"]["sha256"] = mut_sha
        (output / "capture.json").write_text(json.dumps(capture))
        tail_res = self.replay(output)
        self.assertFalse(tail_res["ok"])
        self.assertEqual(tail_res["mismatches"][0]["offset"], 1048580)


if __name__ == "__main__":
    unittest.main()
