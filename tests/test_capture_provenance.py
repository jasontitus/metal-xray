"""Tiny real Metal compilations; no engine build, model or GPU execution."""
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from metal_xray import capture_provenance as provenance


class MetalProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("xcrun"):
            raise unittest.SkipTest("offline Apple Metal toolchain unavailable")
        def xcrun(*arguments):
            result = subprocess.run(["xcrun", "--sdk", "macosx", *arguments],
                                    capture_output=True, text=True, timeout=10)
            if result.returncode:
                raise unittest.SkipTest("offline Apple Metal toolchain unavailable")
            return result.stdout.strip()
        cls.compiler = xcrun("--find", "metal")
        cls.linker = xcrun("--find", "metallib")
        cls.sdk = xcrun("--show-sdk-path")

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="metal-xray-provenance-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.source = self.root / "original"
        self.source.mkdir()
        (self.source / "value.h").write_text("#define VALUE 1.0f\n")
        (self.source / "unit.metal").write_text(
            '#include <metal_stdlib>\n#include "value.h"\nusing namespace metal;\n'
            'kernel void add(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += VALUE; }\n')
        self.flags = ["-std=metal3.0", "-fno-fast-math"]
        self.environment = {"PATH": "/usr/bin:/bin", "SDKROOT": self.sdk}
        self.captured = self.root / "captured.metallib"
        subprocess.run([self.compiler, *self.flags, "-isysroot", self.sdk, "-c",
                        "unit.metal", "-o", str(self.root / "original.air")],
                       cwd=self.source, env=self.environment, check=True, capture_output=True, timeout=20)
        subprocess.run([self.linker, str(self.root / "original.air"), "-o", str(self.captured)],
                       env=self.environment, check=True, capture_output=True, timeout=20)
        self.options = dict(source_root=self.source, source="unit.metal", dependencies=["value.h"],
                            compiler=self.compiler, linker=self.linker, sdk=self.sdk,
                            compile_flags=self.flags, link_flags=[], environment=self.environment,
                            captured_library=self.captured, entrypoint="add", constants=[],
                            output=self.root / "sealed")

    def seal(self):
        provenance.seal_compilation(**self.options)
        return self.root / "sealed/provenance.json"

    def test_real_baseline_candidate_and_artifact_tamper(self):
        manifest = self.seal()
        candidate_source = self.root / "replacement.metal"
        candidate_source.write_text((self.source / "unit.metal").read_text().replace("+= VALUE", "+= VALUE * 2.0f"))
        result = provenance.prepare_candidate(manifest, candidate_source, self.root / "candidate-build")
        verified = provenance.verify_candidate(self.root / "candidate-build/candidate.json")
        self.assertEqual(verified, result)
        self.assertEqual(verified["metadata"]["baseline_sha256"], provenance._sha256(self.captured))
        self.assertNotEqual(result["sha256"], verified["metadata"]["baseline_sha256"])
        wrong = copy.deepcopy(result)
        wrong["metadata"]["entrypoint"] = "different"
        with self.assertRaisesRegex(ValueError, "metadata contradicts"):
            provenance.verify_candidate(wrong)
        Path(result["artifact"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            provenance.verify_candidate(result)

    def test_mismatched_captured_library_is_not_authorized(self):
        self.captured.write_bytes(b"unrelated release metallib")
        with self.assertRaisesRegex(ValueError, "does not match captured"):
            self.seal()
        self.assertFalse((self.root / "sealed/provenance.json").exists())

    def test_missing_include_and_tampered_dependency_are_rejected(self):
        self.options["dependencies"] = []
        with self.assertRaisesRegex(ValueError, "compilation failed"):
            self.seal()
        self.options["output"] = self.root / "complete"
        self.options["dependencies"] = ["value.h"]
        provenance.seal_compilation(**self.options)
        (self.root / "complete/source/value.h").write_text("#define VALUE 9.0f\n")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            provenance.prepare_candidate(self.root / "complete/provenance.json", self.source / "unit.metal", self.root / "rejected")
        self.assertFalse((self.root / "rejected").exists())

    def test_candidate_cannot_introduce_unsealed_include(self):
        manifest = self.seal()
        (self.root / "unsealed.h").write_text("#define SECRET 7\n")
        replacement = self.root / "replacement.metal"
        replacement.write_text('#include "' + str(self.root / "unsealed.h") + '"\n' + (self.source / "unit.metal").read_text())
        with self.assertRaisesRegex(ValueError, "unsealed dependencies"):
            provenance.prepare_candidate(manifest, replacement, self.root / "candidate")
        self.assertFalse((self.root / "candidate/candidate-provenance.json").exists())

    def test_manifest_flags_tamper_rejected_before_build(self):
        manifest = self.seal()
        data = json.loads(manifest.read_text())
        data["compile_flags"].append("-ffast-math")
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            provenance.prepare_candidate(manifest, self.source / "unit.metal", self.root / "rejected")
        self.assertFalse((self.root / "rejected").exists())

    def test_json_recipe_paths_resolve_against_recipe(self):
        options = dict(self.options)
        options.pop("output")
        options["source_root"] = "original"
        options["captured_library"] = "captured.metallib"
        recipe = self.root / "recipe.json"
        recipe.write_text(json.dumps(options))
        result = provenance.seal_from_manifest(recipe, self.root / "from-json")
        self.assertEqual(result["captured_library"]["sha256"], provenance._sha256(self.captured))

    def test_cooler_direct_metallib_stitch_preserves_other_units(self):
        other = self.source / "other.metal"
        other.write_text('#include <metal_stdlib>\nusing namespace metal;\n'
                         'kernel void other(device float *x [[buffer(0)]]) { x[0] = 42; }\n')
        parts = []
        for name in ("unit", "other"):
            part = self.root / (name + ".metallib")
            subprocess.run([self.compiler, *self.flags, "-isysroot", self.sdk,
                            name + ".metal", "-o", str(part)], cwd=self.source,
                           env=self.environment, check=True, capture_output=True, timeout=20)
            parts.append(part)
        subprocess.run([self.linker, "--split-module-without-linking", *map(str, parts),
                        "-o", str(self.captured)], env=self.environment, check=True,
                       capture_output=True, timeout=20)
        self.options.update(compile_mode="metallib", library_inputs=[parts[1]],
                            unit_index=0, link_flags=["--split-module-without-linking"])
        manifest = self.seal()
        result = provenance.prepare_candidate(manifest, self.source / "unit.metal", self.root / "candidate")
        self.assertEqual(result["sha256"], provenance._sha256(self.captured))
        provenance.verify_candidate(result)

    def test_resealed_unrelated_metallib_cannot_claim_candidate_source(self):
        manifest = self.seal()
        replacement = self.root / "replacement.metal"
        replacement.write_text((self.source / "unit.metal").read_text().replace("+= VALUE", "+= VALUE * 2.0f"))
        candidate = provenance.prepare_candidate(manifest, replacement, self.root / "candidate")
        # Supply genuine, valid Metal bytes for the wrong source and update every
        # public digest. Integrity-only verification would accept this forgery.
        shutil.copyfile(self.captured, candidate["artifact"])
        proof_path = Path(candidate["metadata"]["provenance_manifest"])
        proof = json.loads(proof_path.read_text())
        proof.pop("seal_sha256")
        proof["artifact"] = provenance._fingerprint(candidate["artifact"])
        provenance._write_sealed(proof_path, proof)
        candidate["sha256"] = proof["artifact"]["sha256"]
        candidate["metadata"]["provenance_sha256"] = provenance._sha256(proof_path)
        with self.assertRaisesRegex(ValueError, "candidate rebuild does not match"):
            provenance.verify_candidate(candidate)

    def test_resealed_baseline_source_must_still_rebuild_captured_library(self):
        manifest = self.seal()
        candidate = provenance.prepare_candidate(manifest, self.source / "unit.metal", self.root / "candidate")
        header = self.root / "sealed/source/value.h"
        header.write_text("#define VALUE 17.0f\n")
        compilation = json.loads(manifest.read_text())
        compilation.pop("seal_sha256")
        compilation["files"]["value.h"] = provenance._fingerprint(header)
        provenance._write_sealed(manifest, compilation)
        proof_path = Path(candidate["metadata"]["provenance_manifest"])
        proof = json.loads(proof_path.read_text())
        proof.pop("seal_sha256")
        proof["compilation_manifest"] = provenance._fingerprint(manifest)
        provenance._write_sealed(proof_path, proof)
        candidate["metadata"]["provenance_sha256"] = provenance._sha256(proof_path)
        with self.assertRaisesRegex(ValueError, "baseline rebuild does not match"):
            provenance.verify_candidate(candidate)

    def test_constant_order_is_semantic_without_rewriting_original_seals(self):
        source = self.source / "unit.metal"
        source.write_text(source.read_text().replace(
            "kernel void add", "constant uint a [[function_constant(7)]];\n"
            "constant uint b [[function_constant(8)]];\nkernel void add").replace(
                "+= VALUE", "+= VALUE + a + b"))
        subprocess.run([self.compiler, *self.flags, "-isysroot", self.sdk, "-c",
                        "unit.metal", "-o", str(self.root / "constants.air")], cwd=self.source,
                       env=self.environment, check=True, capture_output=True, timeout=20)
        subprocess.run([self.linker, str(self.root / "constants.air"), "-o", str(self.captured)],
                       env=self.environment, check=True, capture_output=True, timeout=20)
        self.options["constants"] = [{"index": 7, "type": 33, "hex": "01000000"},
                                     {"index": 8, "type": 33, "hex": "02000000"}]
        manifest = self.seal()
        candidate = provenance.prepare_candidate(manifest, source, self.root / "candidate")
        proof_path = Path(candidate["metadata"]["provenance_manifest"])
        originals = (manifest.read_bytes(), proof_path.read_bytes())
        candidate["metadata"]["constants"].reverse()
        provenance.verify_candidate(candidate)
        self.assertEqual((manifest.read_bytes(), proof_path.read_bytes()), originals)
        proof = json.loads(proof_path.read_text())
        proof.pop("seal_sha256")
        proof["constants"].reverse()
        provenance._write_sealed(proof_path, proof)
        candidate["metadata"]["provenance_sha256"] = provenance._sha256(proof_path)
        reordered = proof_path.read_bytes()
        provenance.verify_candidate(candidate)
        self.assertEqual(proof_path.read_bytes(), reordered)
        candidate["metadata"]["constants"][0]["hex"] = "04000000"
        with self.assertRaisesRegex(ValueError, "metadata contradicts proof: constants"):
            provenance.verify_candidate(candidate)
        candidate["metadata"]["constants"] = [proof["constants"][0]] * 2
        with self.assertRaisesRegex(ValueError, "unique uint16 indices"):
            provenance.verify_candidate(candidate)

    def test_prepare_and_verify_share_one_total_compilation_deadline(self):
        manifest = self.seal()
        candidate = provenance.prepare_candidate(manifest, self.source / "unit.metal", self.root / "candidate")
        run = provenance._run
        for operation in ("prepare", "verify"):
            clock = [100.0]
            def elapsed_compile(*args, **kwargs):
                result = run(*args, **kwargs)
                clock[0] += 1.0
                return result
            with self.subTest(operation=operation), patch.object(provenance.time, "monotonic", lambda: clock[0]):
                with patch.object(provenance, "_run", elapsed_compile):
                    with self.assertRaisesRegex(ValueError, "total deadline expired"):
                        if operation == "prepare":
                            provenance.prepare_candidate(manifest, self.source / "unit.metal",
                                                         self.root / "expired", timeout=3.5)
                        else:
                            provenance.verify_candidate(candidate, timeout=3.5)
        self.assertFalse((self.root / "expired/candidate.json").exists())


class ProvenanceInputTests(unittest.TestCase):
    def test_escaping_source_and_output_flags_rejected(self):
        for name in ("../private.h", "/private.h", "a/../private.h"):
            with self.assertRaises(ValueError):
                provenance._relative(name)
        for flags in (["-o", "original"], ["@hidden-options"], ["-MMD"]):
            with self.assertRaises(ValueError):
                provenance._flags(flags, "compile_flags")

    def test_seal_detects_changed_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            provenance._write_sealed(path, {"compiler": "first"})
            record = json.loads(path.read_text())
            record["compiler"] = "second"
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "seal mismatch"):
                provenance._load_sealed(path)

    def test_malformed_candidate_and_ambiguous_json_are_value_errors(self):
        for value in (None, [], {}, {"library_kind": "metallib"},
                      {"library_kind": "metallib", "artifact": "x", "sha256": "x", "metadata": []}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                provenance.verify_candidate(value)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            for text in ('{"library_kind":"metallib","library_kind":"source"}',
                         '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    provenance.verify_candidate(path)

    def test_malformed_sealed_compilation_is_a_value_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provenance.json"
            provenance._write_sealed(path, {"version": 1, "kind": "metal-compilation"})
            with self.assertRaises(ValueError):
                provenance.verify_compilation(path)


class CompilerProcessTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="metal-xray-compiler-process-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ready = self.root / "ready.json"
        self.lock = self.root / "child.lock"
        self.script = self.root / "compiler.py"
        self.script.write_text(
            "import fcntl, json, os, pathlib, sys, time\n"
            "lock = open(sys.argv[1], 'w')\n"
            "fcntl.flock(lock, fcntl.LOCK_EX)\n"
            "child = os.fork()\n"
            "if child:\n"
            "    pathlib.Path(sys.argv[2]).write_text(json.dumps([os.getpid(), child]))\n"
            "time.sleep(30)\n")
        self.argv = [sys.executable, str(self.script), str(self.lock), str(self.ready)]
        self.addCleanup(self.cleanup_processes)

    def cleanup_processes(self):
        if self.ready.exists():
            for pid in json.loads(self.ready.read_text()):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def wait_ready(self):
        deadline = time.monotonic() + 2
        while not self.ready.exists() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(self.ready.exists(), "compiler descendant did not start")

    def assert_descendant_stopped(self):
        # Both parent and child inherited this open-file-description lock.
        # Acquiring it proves neither remains alive with the resource open,
        # without relying on platform-dependent orphan/zombie reaping timing.
        with self.lock.open("a") as lock:
            deadline = time.monotonic() + 1
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        self.fail("compiler descendant survived cancellation")
                    time.sleep(0.005)

    def test_timeout_terminates_compiler_descendants(self):
        wait = subprocess.Popen.wait
        first = True
        def bounded_wait(process, timeout=None):
            nonlocal first
            if first:
                first = False
                self.wait_ready()
                return wait(process, timeout=0.03)
            return wait(process, timeout=timeout)
        with patch.object(subprocess.Popen, "wait", bounded_wait):
            with self.assertRaisesRegex(ValueError, "compilation timed out"):
                provenance._run(self.argv, self.root, {}, self.root / "compile.log")
        self.assert_descendant_stopped()

    def test_interrupt_terminates_compiler_descendants(self):
        wait = subprocess.Popen.wait
        first = True
        def interrupted_wait(process, timeout=None):
            nonlocal first
            if first:
                first = False
                self.wait_ready()
                raise KeyboardInterrupt()
            return wait(process, timeout=timeout)
        with patch.object(subprocess.Popen, "wait", interrupted_wait):
            with self.assertRaises(KeyboardInterrupt):
                provenance._run(self.argv, self.root, {}, self.root / "compile.log")
        self.assert_descendant_stopped()
