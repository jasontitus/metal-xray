"""Capture manifest and owned-workload contracts, independent of Metal hardware."""
from contextlib import redirect_stderr, redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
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

    def test_environment_does_not_inherit_stale_capture_arm(self):
        runtime = self.root / "runtime"
        runtime.write_bytes(b"test-only runtime")
        with patch.dict(os.environ, {"METAL_XRAY_CAPTURE_ARM_FILE": "/stale", "METAL_XRAY_CAPTURE_MATCH": "old"}):
            environment = capture.capture_environment(runtime, self.root / "output", backend="mlx", match="new")
        self.assertNotIn("METAL_XRAY_CAPTURE_ARM_FILE", environment)
        self.assertEqual(environment["METAL_XRAY_CAPTURE_MATCH"], "new")


if __name__ == "__main__":
    unittest.main()
