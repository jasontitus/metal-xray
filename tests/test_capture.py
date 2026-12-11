"""Capture manifest and owned-workload contracts, independent of Metal hardware."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch
from contextlib import nullcontext

from metal_xray import capture
from metal_xray.cli import main


def make_bundle(root, backend="mlx"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)

    def blob(name, data):
        (root / name).write_bytes(data)
        return {"path": name, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    source = b"#include <metal_stdlib>\nusing namespace metal;\nkernel void add(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += 1; }\n"
    bundle = {"version": 1, "kind": "metal_dispatch_capture", "complete": True,
              "backend": backend, "device": {"name": "fixture", "registry_id": 1},
              "scope": {"dispatches": 1, "scheduling": "serialized_single_encoder", "instrumented": True},
              "libraries": [{"id": "lib", "kind": "source", "artifact": blob("kernel.metal", source),
                             "language_version": 262145, "math_mode": "safe"}],
              "pipelines": [{"id": "pso", "library": "lib", "function": "add", "constants": []}],
              "buffers": [{"id": "allocation", "size_bytes": 4,
                           "initial": blob("before.bin", b"\1\0\0\0"),
                           "expected": blob("after.bin", b"\2\0\0\0")}],
              "steps": [{"pipeline": "pso", "kind": "threads", "grid": [1, 1, 1], "threads": [1, 1, 1],
                         "bindings": [{"index": 0, "buffer": "allocation", "offset": 0}],
                         "threadgroup_memory": []}], "limitations": ["test fixture, not a live capture"]}
    (root / "capture.json").write_text(json.dumps(bundle))
    return bundle


class CaptureContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle_dir = self.root / "bundle"
        self.bundle = make_bundle(self.bundle_dir)

    def store(self, bundle):
        (self.bundle_dir / "capture.json").write_text(json.dumps(bundle))

    def test_shared_schema_preserves_alias_offsets_and_dispatch_kind(self):
        for backend in ("mlx", "sushi-cooler"):
            bundle = copy.deepcopy(self.bundle)
            bundle["backend"] = backend
            bundle["steps"][0]["bindings"].append({"index": 1, "buffer": "allocation", "offset": 2})
            bundle["steps"][0]["bindings"].append({"index": 2, "hex": "01000000"})
            self.store(bundle)
            loaded = capture.validate_capture(self.bundle_dir)
            self.assertEqual(loaded["steps"][0]["bindings"][1]["offset"], 2)
            self.assertEqual(loaded["steps"][0]["kind"], "threads")
            self.assertEqual(len(loaded["buffers"]), 1)

    def test_tampered_entry_and_oracle_bytes_are_rejected(self):
        for name in ("before.bin", "after.bin", "kernel.metal"):
            path = self.bundle_dir / name
            original = path.read_bytes()
            with self.subTest(artifact=name):
                path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    capture.validate_capture(self.bundle_dir)
                path.write_bytes(original)

    def test_partial_unknown_or_unrepresentable_capture_is_rejected(self):
        mutations = {
            "incomplete": lambda b: b.update(complete=False),
            "version boolean": lambda b: b.update(version=True),
            "unknown backend": lambda b: b.update(backend="cooler-assumed-mlx"),
            "missing step": lambda b: b["steps"].clear(),
            "truncated sequence": lambda b: b["scope"].update(dispatches=2),
            "invented scheduling": lambda b: b["scope"].update(scheduling="concurrent"),
            "unknown pipeline": lambda b: b["steps"][0].update(pipeline="absent"),
            "malformed pipeline": lambda b: b["steps"][0].update(pipeline={}),
            "malformed library": lambda b: b["pipelines"][0].update(library={}),
            "indirect dispatch": lambda b: b["steps"][0].update(kind="indirect"),
            "unmodeled synchronization": lambda b: b["steps"][0].update(wait_event="external"),
            "out of bounds binding": lambda b: b["steps"][0]["bindings"][0].update(offset=4),
            "duplicate binding": lambda b: b["steps"][0]["bindings"].append(dict(b["steps"][0]["bindings"][0])),
            "missing allocation": lambda b: b["steps"][0]["bindings"][0].update(buffer="absent"),
            "malformed allocation": lambda b: b["steps"][0]["bindings"][0].update(buffer={}),
            "boolean grid": lambda b: b["steps"][0].update(grid=[True, 1, 1]),
            "unknown math mode": lambda b: b["libraries"][0].update(math_mode="assumed"),
            "linked function": lambda b: b["pipelines"][0].update(unsupported="linked functions"),
        }
        for name, mutate in mutations.items():
            with self.subTest(case=name):
                bundle = copy.deepcopy(self.bundle)
                mutate(bundle)
                self.store(bundle)
                with self.assertRaises(ValueError):
                    capture.validate_capture(self.bundle_dir)

    def test_external_and_symlink_artifacts_are_rejected(self):
        for name in ("../outside.bin", str(self.root / "outside.bin")):
            with self.subTest(path=name):
                bundle = copy.deepcopy(self.bundle)
                bundle["buffers"][0]["initial"]["path"] = name
                self.store(bundle)
                with self.assertRaisesRegex(ValueError, "inside its bundle"):
                    capture.validate_capture(self.bundle_dir)
        self.store(self.bundle)
        path = self.bundle_dir / "before.bin"
        data = path.read_bytes()
        path.unlink()
        outside = self.root / "outside.bin"
        outside.write_bytes(data)
        path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            capture.validate_capture(self.bundle_dir)

    def test_duplicate_json_keys_and_budget_fail_closed(self):
        path = self.bundle_dir / "capture.json"
        path.write_text('{"version":1,"version":1}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            capture.validate_capture(self.bundle_dir)
        self.store(self.bundle)
        with self.assertRaises(ValueError):
            capture.validate_capture(self.bundle_dir, max_bytes=4)

    def test_cli_validation_has_structured_failure_and_no_execution(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["capture-validate", str(self.bundle_dir)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["dispatches"], 1)
        self.bundle["complete"] = False
        self.store(self.bundle)
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = main(["capture-validate", str(self.bundle_dir)])
        self.assertEqual(code, 2)
        self.assertIn("incomplete", stderr.getvalue())

    def test_source_overlay_does_not_edit_original_tree(self):
        source = self.root / "source"
        source.mkdir()
        (source / "device.cpp").write_text("original")
        producer = types.SimpleNamespace(instrumentation=lambda root, header: {"device.cpp": "instrumented"})
        with patch.object(capture.importlib, "import_module", return_value=producer):
            report = capture.prepare_capture("mlx", source, self.root / "overlay")
        self.assertEqual((source / "device.cpp").read_text(), "original")
        self.assertEqual((self.root / "overlay" / "device.cpp").read_text(), "instrumented")
        self.assertNotEqual(report["originals"]["device.cpp"], report["transformed"]["device.cpp"])
        with self.assertRaisesRegex(ValueError, "outside"):
            capture.prepare_capture("mlx", source, source / "overlay")

    def test_candidate_requires_explicit_known_pipeline_and_source_provenance(self):
        with self.assertRaisesRegex(ValueError, "together"):
            capture.replay_capture(self.bundle_dir, candidate_source="missing")
        with self.assertRaisesRegex(ValueError, "unknown candidate"):
            capture.replay_capture(self.bundle_dir, candidate_source="missing", pipeline="absent")
        self.bundle["libraries"][0]["kind"] = "metallib"
        self.store(self.bundle)
        with self.assertRaisesRegex(ValueError, "compilation provenance"):
            capture.replay_capture(self.bundle_dir, candidate_source="missing", pipeline="pso")

    def test_failed_finite_workload_retains_logs_and_rejects_zero_capture(self):
        runtime = self.root / "runtime"
        runtime.write_bytes(b"test-only build replacement")
        with patch.object(capture, "build_capture_tools", return_value={"runtime": runtime}):
            report = capture.capture_command([sys.executable, "-c", "print('diagnostic'); raise SystemExit(7)"],
                                             self.root / "failed", backend="mlx")
            self.assertFalse(report["ok"])
            self.assertEqual(report["returncode"], 7)
            self.assertIn("diagnostic", (self.root / "failed" / "stdout.log").read_text())
            report = capture.capture_command([sys.executable, "-c", "pass"],
                                             self.root / "empty", backend="mlx")
            self.assertFalse(report["ok"])
            self.assertNotIn("bundle", report)

    def test_reused_snapshot_paths_still_charge_each_allocation(self):
        for index in range(40):
            self.bundle["buffers"].append(dict(self.bundle["buffers"][0], id="copy" + str(index)))
        self.store(self.bundle)
        with self.assertRaisesRegex(ValueError, "byte budget"):
            capture.validate_capture(self.bundle_dir, max_bytes=256)

    def test_constant_type_and_exact_width_are_validated(self):
        for kind, value, valid in ((3, "00000000", True), (3, "00", False),
                                   (65535, "00", False), (81, "00" * 8, True)):
            with self.subTest(kind=kind, value=value):
                self.bundle["pipelines"][0]["constants"] = [{"index": 0, "type": kind, "hex": value}]
                self.store(self.bundle)
                if valid:
                    capture.validate_capture(self.bundle_dir)
                else:
                    with self.assertRaisesRegex(ValueError, "constant"):
                        capture.validate_capture(self.bundle_dir)

    def test_unused_candidate_cannot_inherit_baseline_correctness(self):
        self.bundle["pipelines"].append(dict(self.bundle["pipelines"][0], id="unused"))
        self.store(self.bundle)
        with self.assertRaisesRegex(ValueError, "not dispatched"):
            capture.replay_capture(self.bundle_dir, candidate_source="missing", pipeline="unused")

    def test_runner_failures_are_structured_and_interrupts_propagate(self):
        from metal_xray.autotuner import _ProbeFailure
        tools = {"runtime": self.root / "runtime", "replay": self.root / "replay"}
        for kind in ("spawn", "exit", "timeout", "interrupt"):
            with self.subTest(kind=kind), \
                    patch.object(capture, "build_capture_tools", return_value=tools), \
                    patch.object(capture, "acquire_local_gpu_lock_if_needed", return_value=nullcontext()), \
                    patch.object(capture, "_run_owned", side_effect=_ProbeFailure(kind, kind)):
                if kind == "interrupt":
                    with self.assertRaises(KeyboardInterrupt):
                        capture.replay_capture(self.bundle_dir)
                else:
                    result = capture.replay_capture(self.bundle_dir)
                    self.assertFalse(result["ok"])
                    self.assertFalse(result["correctness_eligible"])
                    self.assertIn(kind, result["error"])

    def test_lock_and_toolchain_errors_do_not_escape_as_runner_exceptions(self):
        from metal_xray.autotuner import _ProbeFailure
        for kind in ("exit", "interrupt"):
            with self.subTest(kind=kind), \
                    patch.object(capture, "build_capture_tools", return_value={"replay": "unused"}), \
                    patch.object(capture, "acquire_local_gpu_lock_if_needed", side_effect=_ProbeFailure(kind, kind)):
                if kind == "interrupt":
                    with self.assertRaises(KeyboardInterrupt):
                        capture.replay_capture(self.bundle_dir)
                else:
                    self.assertFalse(capture.replay_capture(self.bundle_dir)["ok"])
        with patch.object(capture.sys, "platform", "darwin"), \
                patch.object(capture, "_run_owned", side_effect=_ProbeFailure("exit", "SDK unavailable")):
            with self.assertRaisesRegex(ValueError, "SDK unavailable"):
                capture.build_capture_tools(self.root / "tools")

    def test_replay_total_deadline_prevents_work_after_setup_exhausts_budget(self):
        clock = [100.0]
        def build(**kwargs):
            self.assertLessEqual(kwargs["timeout"], 0.1)
            clock[0] += 0.2
            return {"replay": "unused"}
        with patch.object(capture.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(capture, "build_capture_tools", side_effect=build), \
                patch.object(capture, "acquire_local_gpu_lock_if_needed", return_value=nullcontext()), \
                patch.object(capture, "_owned") as execute:
            result = capture.replay_capture(self.bundle_dir, timeout=0.1)
        self.assertFalse(result["ok"])
        self.assertIn("total deadline", result["error"])
        execute.assert_not_called()

    def test_replay_budget_includes_candidate_compiler_verification(self):
        self.bundle["libraries"][0]["kind"] = "metallib"
        self.store(self.bundle)
        clock = [100.0]
        candidate = {"metadata": {"baseline_sha256": self.bundle["libraries"][0]["artifact"]["sha256"],
                                  "entrypoint": self.bundle["pipelines"][0]["function"],
                                  "constants": self.bundle["pipelines"][0]["constants"]}}
        def verify(path, *, timeout):
            self.assertLessEqual(timeout, 0.1)
            clock[0] += 0.2
            return candidate
        with patch.object(capture.time, "monotonic", side_effect=lambda: clock[0]), \
                patch("metal_xray.capture_provenance.verify_candidate", side_effect=verify), \
                patch.object(capture, "build_capture_tools") as build:
            with self.assertRaisesRegex(TimeoutError, "total deadline"):
                capture.replay_capture(self.bundle_dir, candidate_manifest="candidate", pipeline="pso", timeout=0.1)
        build.assert_not_called()

    def test_required_limitations_are_validated(self):
        for value in (None, "text", [""], [7]):
            self.bundle["limitations"] = value
            self.store(self.bundle)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "limitation"):
                capture.validate_capture(self.bundle_dir)

    def test_engine_overlay_rejects_incompatible_backend_before_writing(self):
        for backend, engine in (("sushi-cooler", "mlx-serve"), ("mlx", "unknown")):
            output = self.root / (backend + "-overlay")
            with self.subTest(backend=backend, engine=engine), self.assertRaisesRegex(ValueError, "engine overlay"):
                capture.prepare_capture(backend, self.root, output, engine=engine)
            self.assertFalse(output.exists())

    def test_replay_residency_is_checked_before_execution(self):
        size = self.bundle["libraries"][0]["artifact"]["size_bytes"]
        with patch.object(capture, "MAX_REPLAY_BYTES", size + 8):
            with self.assertRaisesRegex(ValueError, "replay residency"):
                capture.validate_capture(self.bundle_dir)

    def test_checkpoint_coverage_and_final_oracle_are_enforced(self):
        self.bundle["scope"]["oracle"] = "per-step-known-allocations"
        self.bundle["checkpoints"] = [{"step": 0, "buffers": [
            {"buffer": "allocation", "expected": self.bundle["buffers"][0]["expected"]}]}]
        self.store(self.bundle)
        self.assertEqual(capture.validate_capture(self.bundle_dir)["scope"]["oracle"],
                         "per-step-known-allocations")
        self.bundle["checkpoints"][0]["buffers"] = []
        self.store(self.bundle)
        with self.assertRaisesRegex(ValueError, "coverage"):
            capture.validate_capture(self.bundle_dir)

    def test_final_checkpoint_cannot_omit_unbound_declared_allocation(self):
        self.bundle["scope"]["oracle"] = "per-step-known-allocations"
        self.bundle["checkpoints"] = [{"step": 0, "buffers": [
            {"buffer": "allocation", "expected": self.bundle["buffers"][0]["expected"]}]}]
        self.bundle["buffers"].append(dict(self.bundle["buffers"][0], id="unbound"))
        self.store(self.bundle)
        with self.assertRaisesRegex(ValueError, "every declared allocation"):
            capture.validate_capture(self.bundle_dir)

    def test_environment_does_not_inherit_stale_capture_arm(self):
        runtime = self.root / "runtime"
        runtime.write_bytes(b"test-only runtime")
        with patch.dict(os.environ, {"METAL_XRAY_CAPTURE_ARM_FILE": "/stale", "METAL_XRAY_CAPTURE_MATCH": "old"}):
            environment = capture.capture_environment(runtime, self.root / "output", backend="mlx", match="new")
        self.assertNotIn("METAL_XRAY_CAPTURE_ARM_FILE", environment)
        self.assertEqual(environment["METAL_XRAY_CAPTURE_MATCH"], "new")

    def test_phase_selector_is_explicit_and_validated(self):
        runtime = self.root / "runtime"
        runtime.write_bytes(b"test-only runtime")
        with patch.dict(os.environ, {"METAL_XRAY_CAPTURE_PHASE": "stale"}):
            default = capture.capture_environment(runtime, self.root / "output", backend="mlx")
            selected = capture.capture_environment(runtime, self.root / "output", backend="mlx", phase="decode")
        self.assertNotIn("METAL_XRAY_CAPTURE_PHASE", default)
        self.assertEqual(selected["METAL_XRAY_CAPTURE_PHASE"], "decode")
        for value in ("unknown", "", [], True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "phase"):
                capture.capture_environment(runtime, self.root / "output", backend="mlx", phase=value)

    def test_finite_phase_capture_rejects_wrong_or_unattributed_phase(self):
        runtime = self.root / "runtime"
        runtime.write_bytes(b"test-only runtime")
        command = [sys.executable, "-c",
                   "import os,shutil,sys; shutil.copytree(sys.argv[1],os.environ['METAL_XRAY_CAPTURE_DIR'])",
                   str(self.bundle_dir)]
        for index, (attribution, phase, expected) in enumerate([
                ("verified", "decode", True), ("verified", "prefill", False),
                ("unattributed", "decode", False)]):
            self.bundle["scope"]["request"] = {"attribution": attribution, "phase": phase, "id": "fixture"}
            self.store(self.bundle)
            with patch.object(capture, "build_capture_tools", return_value={"runtime": runtime}):
                result = capture.capture_command(command, self.root / f"phase-{index}", backend="mlx", phase="decode")
            with self.subTest(attribution=attribution, phase=phase):
                self.assertEqual(result["ok"], expected, result)

    def test_overflowing_json_floats_are_rejected_as_nonfinite(self):
        path = self.root / "overflow.json"
        for text in ('{"a": 1e999}', '{"a": -1e999}', '[1.5e400]'):
            with self.subTest(text=text):
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    capture._json(path)
        path.write_text('{"a": 1.5, "b": 2}')
        self.assertEqual(capture._json(path), {"a": 1.5, "b": 2})

    def test_final_window_checkpoints_must_be_an_empty_array(self):
        for value in (False, 0, "", {}, None, [{}]):
            bundle = copy.deepcopy(self.bundle)
            bundle["checkpoints"] = value
            self.store(bundle)
            with self.subTest(checkpoints=value):
                with self.assertRaisesRegex(ValueError, "checkpoints"):
                    capture.validate_capture(self.bundle_dir)
        bundle = copy.deepcopy(self.bundle)
        bundle["checkpoints"] = []
        self.store(bundle)
        self.assertEqual(capture.validate_capture(self.bundle_dir)["checkpoints"], [])

    def test_replay_binds_validated_manifest_hash_and_structures_malformed_output(self):
        requests = []

        def runner(command, *, input, timeout):
            requests.append(json.loads(input))
            return types.SimpleNamespace(stdout="not json {")

        with patch.object(capture, "build_capture_tools", return_value={"replay": "unused"}), \
                patch.object(capture, "acquire_local_gpu_lock_if_needed", return_value=nullcontext()), \
                patch.object(capture, "_owned", side_effect=runner):
            result = capture.replay_capture(self.bundle_dir)
        manifest = self.bundle_dir / "capture.json"
        self.assertEqual(requests[0]["bundle_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
        self.assertFalse(result["ok"])
        self.assertFalse(result["correctness_eligible"])
        self.assertIn("native replay failed", result["error"])
        for stdout in ("[]", "null"):
            with self.subTest(stdout=stdout), \
                    patch.object(capture, "build_capture_tools", return_value={"replay": "unused"}), \
                    patch.object(capture, "acquire_local_gpu_lock_if_needed", return_value=nullcontext()), \
                    patch.object(capture, "_owned", return_value=types.SimpleNamespace(stdout=stdout)):
                result = capture.replay_capture(self.bundle_dir)
                self.assertFalse(result["ok"])
                self.assertFalse(result["correctness_eligible"])

    def test_replay_rejects_manifest_swapped_after_validation(self):
        requests = []
        validated = hashlib.sha256((self.bundle_dir / "capture.json").read_bytes()).hexdigest()
        original = capture._contained

        def swap_after_manifest_parse(*args, **kwargs):
            # Runs after the manifest bytes were parsed, before artifacts are checked.
            if not requests and "swapped" not in (self.bundle_dir / "capture.json").read_text():
                swapped = copy.deepcopy(self.bundle)
                swapped["limitations"] = ["swapped after validation"]
                self.store(swapped)
            return original(*args, **kwargs)

        def runner(command, *, input, timeout):
            requests.append(json.loads(input))
            return types.SimpleNamespace(stdout='{"ok": false}')

        with patch.object(capture, "_contained", side_effect=swap_after_manifest_parse), \
                patch.object(capture, "build_capture_tools", return_value={"replay": "unused"}), \
                patch.object(capture, "acquire_local_gpu_lock_if_needed", return_value=nullcontext()), \
                patch.object(capture, "_owned", side_effect=runner):
            capture.replay_capture(self.bundle_dir)
        current = hashlib.sha256((self.bundle_dir / "capture.json").read_bytes()).hexdigest()
        # The bound hash names the bytes Python validated; the native runner
        # enforces bundle_sha256, so the swapped manifest is refused there.
        self.assertNotEqual(validated, current)
        self.assertEqual(requests[0]["bundle_sha256"], validated)


class CaptureToolchainCacheTests(unittest.TestCase):
    """The in-process toolchain memo must follow xcode-select and SDK changes without spawning."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.select = self.root / "xcode_select_link"
        for name in ("XcodeA", "XcodeB"):
            developer = self.root / name
            (developer / "SDKs" / "MacOSX.sdk").mkdir(parents=True)
            compiler = developer / "clang++"
            compiler.write_text("#!/bin/sh\necho 'Apple clang %s'\n" % name)
            compiler.chmod(0o755)
        tools = self.root / "bin"
        tools.mkdir()
        xcrun = tools / "xcrun"
        xcrun.write_text("#!/bin/sh\nD=$(readlink '%s')\n"
                         "if [ \"$1\" = --find ]; then echo \"$D/clang++\"; else echo \"$D/SDKs/MacOSX.sdk\"; fi\n"
                         % self.select)
        xcrun.chmod(0o755)
        self.select.symlink_to(self.root / "XcodeA")
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {"PATH": str(tools) + os.pathsep + os.environ.get("PATH", "")}))
        for key in ("DEVELOPER_DIR", "SDKROOT", "TOOLCHAINS"):
            os.environ.pop(key, None)
        stack.enter_context(patch.object(capture, "XCODE_SELECT_LINK", self.select))
        capture.clear_capture_caches()
        self.addCleanup(capture.clear_capture_caches)

    def resolve(self):
        return capture._resolve_capture_toolchain(time.monotonic() + 30)

    def test_warm_hit_spawns_nothing(self):
        self.assertIn("XcodeA", self.resolve()[2])
        with patch.object(capture, "_owned", side_effect=AssertionError("spawned on warm hit")), \
                patch.object(capture, "_DEFAULT_CAPTURE_OWNED", capture._owned):
            self.assertIn("XcodeA", self.resolve()[2])

    def test_xcode_select_switch_invalidates_cached_toolchain(self):
        self.assertIn("XcodeA", self.resolve()[0])
        self.select.unlink()
        self.select.symlink_to(self.root / "XcodeB")
        compiler, sdk, version = self.resolve()
        self.assertEqual(compiler, str(self.root / "XcodeB" / "clang++"))
        self.assertEqual(sdk, str(self.root / "XcodeB" / "SDKs" / "MacOSX.sdk"))
        self.assertIn("XcodeB", version)

    def test_replaced_sdk_invalidates_cached_toolchain(self):
        first = self.resolve()
        sdk = Path(first[1])
        shutil.rmtree(sdk)
        sdk.mkdir()
        calls = []
        real = capture._owned
        with patch.object(capture, "_owned", side_effect=lambda *a, **k: calls.append(a) or real(*a, **k)), \
                patch.object(capture, "_DEFAULT_CAPTURE_OWNED", capture._owned):
            self.assertEqual(self.resolve(), first)
        self.assertTrue(calls, "a replaced SDK directory must force toolchain re-resolution")

    def test_missing_select_link_is_tolerated(self):
        missing = self.root / "absent-link"
        with patch.object(capture, "XCODE_SELECT_LINK", missing):
            capture.clear_capture_caches()
            first = self.resolve()
            with patch.object(capture, "_owned", side_effect=AssertionError("spawned on warm hit")), \
                    patch.object(capture, "_DEFAULT_CAPTURE_OWNED", capture._owned):
                self.assertEqual(self.resolve(), first)


if __name__ == "__main__":
    unittest.main()
