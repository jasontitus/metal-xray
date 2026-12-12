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
from metal_xray.air_analyzer import local_xcrun_env


class MetalProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("xcrun"):
            raise unittest.SkipTest("offline Apple Metal toolchain unavailable")
        cls._xc_env = local_xcrun_env()
        def xcrun(*arguments):
            result = subprocess.run(["xcrun", "--sdk", "macosx", *arguments],
                                    env=cls._xc_env,
                                    capture_output=True, text=True, timeout=10)
            if result.returncode:
                raise unittest.SkipTest("offline Apple Metal toolchain unavailable")
            return result.stdout.strip()
        cls.compiler = xcrun("--find", "metal")
        cls.linker = xcrun("--find", "metallib")
        cls.sdk = xcrun("--show-sdk-path")
        probe_env = {"PATH": "/usr/bin:/bin", "SDKROOT": cls.sdk}
        if cls._xc_env and cls._xc_env.get("TOOLCHAINS"):
            probe_env["TOOLCHAINS"] = cls._xc_env["TOOLCHAINS"]
        ver = subprocess.run([cls.compiler, "-v"], env=probe_env, capture_output=True, text=True, timeout=10)
        if ver.returncode:
            raise unittest.SkipTest("offline Apple Metal toolchain unavailable")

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
        if self._xc_env and self._xc_env.get("TOOLCHAINS"):
            self.environment["TOOLCHAINS"] = self._xc_env["TOOLCHAINS"]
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

    def test_target_file_substitutes_header_dependency_and_verifies(self):
        self.options["target_file"] = "value.h"
        manifest = self.seal()
        replacement_header = self.root / "replacement.h"
        replacement_header.write_text("#define VALUE 3.0f\n")
        result = provenance.prepare_candidate(manifest, replacement_header, self.root / "header-candidate")
        verified = provenance.verify_candidate(self.root / "header-candidate/candidate.json")
        self.assertEqual(verified, result)
        self.assertNotEqual(result["sha256"], provenance._sha256(self.captured))
        # Tampering with proof["target_file"] must be rejected even if resealed.
        proof_path = Path(result["metadata"]["provenance_manifest"])
        tampered = json.loads(proof_path.read_text())
        tampered.pop("seal_sha256")
        tampered["target_file"] = "unit.metal"
        provenance._write_sealed(proof_path, tampered)
        bad_candidate = copy.deepcopy(result)
        bad_candidate["metadata"]["provenance_sha256"] = provenance._sha256(proof_path)
        with self.assertRaisesRegex(ValueError, "target_file"):
            provenance.verify_candidate(bad_candidate)
        # Sealing an unused dependency header as target_file must fail.
        (self.source / "unused.h").write_text("#define UNUSED 1\n")
        with self.assertRaisesRegex(ValueError, "omits target_file"):
            provenance.seal_compilation(**{**self.options, "dependencies": ["value.h", "unused.h"],
                                           "target_file": "unused.h", "output": self.root / "unused-target"})
        with self.assertRaisesRegex(ValueError, "target_file"):
            provenance.seal_compilation(**{**self.options, "target_file": "missing.h",
                                           "output": self.root / "bad-target"})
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

    def test_run_cache_builds_baseline_once_and_locally_prepared_candidates_once(self):
        manifest = self.seal()
        cache = provenance._RunCompilationCache(self.root / "run-cache", time.monotonic() + 60)
        original = (self.source / "unit.metal").read_text()
        candidates = []
        with patch.object(provenance, "_compile", wraps=provenance._compile) as compiler:
            for number in (2, 3):
                source = self.root / ("replacement-%d.metal" % number)
                source.write_text(original.replace("+= VALUE", "+= VALUE * %d.0f" % number))
                candidate = cache.prepare(manifest, source, self.root / ("candidate-%d" % number))
                self.assertEqual(cache.verify(candidate), candidate)
                candidates.append(candidate)
        self.assertEqual(compiler.call_count, 3)
        self.assertEqual(cache.counters["baseline_build_attempts"], 1)
        self.assertEqual(cache.counters["baseline_cache_hits"], 1)
        self.assertEqual(cache.counters["candidate_build_attempts"], 2)
        self.assertEqual(cache.counters["local_candidate_verification_hits"], 2)
        self.assertNotEqual(candidates[0]["sha256"], candidates[1]["sha256"])
        proofs = [provenance._load_sealed(candidate["metadata"]["provenance_manifest"]) for candidate in candidates]
        self.assertEqual(proofs[0]["baseline_rebuild"], proofs[1]["baseline_rebuild"])

    def test_run_cache_rebuilds_external_resealed_forgery_and_rejects_it(self):
        manifest = self.seal()
        source = self.root / "replacement.metal"
        source.write_text((self.source / "unit.metal").read_text().replace("+= VALUE", "+= VALUE * 2.0f"))
        candidate = provenance.prepare_candidate(manifest, source, self.root / "external")
        proof_path = Path(candidate["metadata"]["provenance_manifest"])
        proof = provenance._load_sealed(proof_path)
        proof.pop("seal_sha256")
        proof["artifact"] = provenance._fingerprint(self.captured)
        provenance._write_sealed(proof_path, proof)
        candidate["artifact"] = str(self.captured)
        candidate["sha256"] = provenance._sha256(self.captured)
        candidate["metadata"]["provenance_sha256"] = provenance._sha256(proof_path)
        cache = provenance._RunCompilationCache(self.root / "run-cache", time.monotonic() + 60)
        with self.assertRaisesRegex(ValueError, "candidate rebuild does not match"):
            cache.verify(candidate)
        self.assertEqual(cache.counters["external_candidate_rebuilds"], 1)
        self.assertEqual(cache.counters["candidate_build_attempts"], 1)
        self.assertEqual(cache.local_candidates, set())

    def test_run_cache_rejects_locally_compiled_artifact_tamper(self):
        manifest = self.seal()
        cache = provenance._RunCompilationCache(self.root / "run-cache", time.monotonic() + 60)
        candidate = cache.prepare(manifest, self.source / "unit.metal", self.root / "candidate")
        Path(candidate["artifact"]).write_bytes(b"tampered locally compiled artifact")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            cache.verify(candidate)
        self.assertEqual(cache.counters["local_candidate_verification_hits"], 0)

    def test_run_cache_rejects_cached_baseline_artifact_tamper(self):
        manifest = self.seal()
        cache = provenance._RunCompilationCache(self.root / "run-cache", time.monotonic() + 60)
        cache.prepare(manifest, self.source / "unit.metal", self.root / "first")
        baseline = next(iter(cache.baselines.values()))["artifact"]
        Path(baseline["path"]).write_bytes(b"tampered cached baseline")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            cache.prepare(manifest, self.source / "unit.metal", self.root / "second")
        self.assertEqual(cache.counters["candidate_build_attempts"], 1)

    def test_run_cache_dependency_change_invalidates_reuse(self):
        manifest = self.seal()
        cache = provenance._RunCompilationCache(self.root / "run-cache", time.monotonic() + 60)
        cache.prepare(manifest, self.source / "unit.metal", self.root / "first")
        dependency = provenance._read_json(manifest)["files"]["value.h"]["path"]
        Path(dependency).write_text("#define VALUE 99.0f\n")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            cache.prepare(manifest, self.source / "unit.metal", self.root / "second")
        self.assertEqual(cache.counters["baseline_build_attempts"], 1)
        self.assertEqual(cache.counters["candidate_build_attempts"], 1)

    def test_failed_candidate_does_not_poison_verified_baseline_or_authorize_bad_build(self):
        manifest = self.seal()
        cache = provenance._RunCompilationCache(self.root / "run-cache", time.monotonic() + 60)
        bad = self.root / "invalid.metal"
        bad.write_text("this is not valid Metal source")
        with self.assertRaisesRegex(ValueError, "compilation failed"):
            cache.prepare(manifest, bad, self.root / "bad")
        self.assertEqual(cache.local_candidates, set())
        valid = cache.prepare(manifest, self.source / "unit.metal", self.root / "good")
        self.assertEqual(cache.verify(valid)["sha256"], provenance._sha256(self.captured))
        self.assertEqual(cache.counters["baseline_build_attempts"], 1)
        self.assertEqual(cache.counters["baseline_cache_hits"], 1)

    def test_failed_baseline_never_enters_authorized_artifact_cache(self):
        manifest = self.seal()
        cache = provenance._RunCompilationCache(self.root / "run-cache", time.monotonic() + 60)
        wrong = self.root / "wrong-baseline.metallib"
        wrong.write_bytes(b"unrelated baseline")
        with patch.object(provenance, "_compile", return_value=(wrong, set(), [])) as compiler:
            for name in ("first", "second"):
                with self.assertRaisesRegex(ValueError, "baseline rebuild does not match"):
                    cache.prepare(manifest, self.source / "unit.metal", self.root / name)
        self.assertEqual(compiler.call_count, 1)
        self.assertTrue(all("artifact" not in entry for entry in cache.baselines.values()))
        self.assertEqual(cache.local_candidates, set())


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

    def test_run_cache_tool_alias_change_rejects_identical_target_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second, alias = (root / name for name in ("compiler-first", "compiler-second", "compiler"))
            first.write_bytes(b"same tool bytes")
            second.write_bytes(first.read_bytes())
            alias.symlink_to(first)
            manifest = {"compiler": {"path": str(alias)}, "linker": {"path": str(alias)}}
            cache = provenance._RunCompilationCache(root / "cache", time.monotonic() + 5)
            cache.check_tools(manifest)
            alias.unlink()
            alias.symlink_to(second)
            with self.assertRaisesRegex(ValueError, "tool invocation alias changed"):
                cache.check_tools(manifest)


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
            "    target = pathlib.Path(sys.argv[2])\n"
            "    tmp = pathlib.Path(sys.argv[2] + '.tmp')\n"
            "    tmp.write_text(json.dumps([os.getpid(), child]))\n"
            "    os.replace(tmp, target)\n"
            "time.sleep(30)\n")
        self.argv = [sys.executable, str(self.script), str(self.lock), str(self.ready)]
        self.addCleanup(self.cleanup_processes)

    def cleanup_processes(self):
        if self.ready.exists():
            raw = self.ready.read_text().strip()
            if not raw:
                return
            for pid in json.loads(raw):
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

    def test_compiler_failure_reports_bounded_error_text(self):
        log = self.root / "compile.log"
        argv = [sys.executable, "-c",
                "import sys; sys.stderr.write('x.metal:1:9: error: boom\\n'); sys.exit(1)"]
        with self.assertRaisesRegex(ValueError, "error: boom"):
            provenance._run(argv, self.root, os.environ.copy(), log, timeout=10)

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
