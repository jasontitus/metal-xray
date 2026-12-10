"""Deterministic runner fixtures; these do not pretend to build an ML engine."""
import copy
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import engine_build as build
from metal_xray.capture_provenance import _fingerprint, _sha256, _write_sealed


BUILDER = '''from pathlib import Path
text = Path("value.txt").read_text().strip()
Path("out").mkdir(exist_ok=True)
engine = Path("out/engine.py")
engine.write_text("import json\\nprint(json.dumps(" + repr({"value": text}) + "))\\n")
engine.chmod(0o755)
Path("out/library.bin").write_bytes(text.encode())
'''


class EngineBuildTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="metal-xray-recipe-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.original = self.root / "original"
        self.original.mkdir()
        (self.original / "build.py").write_text(BUILDER)
        (self.original / "value.txt").write_text("baseline\n")
        self.recipe = {"version": 1, "engine": "mlx-serve", "source_root": "original",
                       "tools": {"python": str(Path(sys.executable).resolve())}, "environment": {},
                       "commands": [{"argv": ["{tool:python}", "{source}/build.py"], "timeout": 5}],
                       "artifacts": {"executable": "out/engine.py", "library": "out/library.bin"},
                       "capabilities": {"fixture-value": {"argv": ["{tool:python}", "{source}/out/engine.py"],
                                                              "expected": {"value": "baseline"}}}}
        self.path = self.root / "recipe.json"
        self.output = self.root / "build"

    def run_recipe(self):
        self.path.write_text(json.dumps(self.recipe))
        return build.run_recipe(self.path, self.output)

    def test_isolated_overlay_receipt_and_dependency_tamper(self):
        replacement = self.root / "replacement.txt"
        replacement.write_text("candidate\n")
        self.recipe["overlay"] = {"value.txt": {"source": "replacement.txt", "before_sha256": _sha256(self.original / "value.txt")}}
        self.recipe["capabilities"]["fixture-value"]["expected"] = {"value": "candidate"}
        original_hashes = build._tree(self.original)
        receipt = self.run_recipe()
        self.assertEqual(build._tree(self.original), original_hashes)
        self.assertEqual(receipt["verified_capabilities"]["fixture-value"]["observed"], {"value": "candidate"})
        verified = build.verify_build_receipt(self.output / "build-receipt.json")
        self.assertEqual(Path(verified["artifacts"]["library"]["path"]).read_bytes(), b"candidate")
        self.assertEqual(verified["instrumentation"], "none")
        Path(receipt["artifacts"]["library"]["path"]).write_bytes(b"substituted")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            build.verify_build_receipt(self.output / "build-receipt.json")

    def test_frozen_source_tamper_invalidates_receipt(self):
        self.run_recipe()
        (self.output / "inputs/value.txt").write_text("after-build")
        with self.assertRaisesRegex(ValueError, "frozen engine sources changed"):
            build.verify_build_receipt(self.output / "build-receipt.json")

    def test_capture_markers_cannot_be_declared_uninstrumented(self):
        (self.original / "producer.h").write_text("void metal_xray_capture_event();\n")
        self.recipe.pop("capabilities")
        receipt = self.run_recipe()
        self.assertEqual(receipt["instrumentation"], "capture")
        self.assertEqual(receipt["verification_scope"], "build-integrity-only")
        self.assertEqual(receipt["verified_capabilities"], {})

    def test_capability_mismatch_and_failed_build_issue_no_receipt(self):
        self.recipe["capabilities"]["fixture-value"]["expected"] = {"value": "not observed"}
        with self.assertRaisesRegex(ValueError, "capability probe mismatch"):
            self.run_recipe()
        self.assertFalse((self.output / "build-receipt.json").exists())
        self.output = self.root / "failed"
        self.recipe["commands"][0]["argv"] = ["{tool:python}", "-c", "raise SystemExit(7)"]
        with self.assertRaisesRegex(ValueError, "step failed"):
            self.run_recipe()
        self.assertFalse((self.output / "build-receipt.json").exists())

    def test_output_and_overlay_cannot_modify_original(self):
        self.output = self.original / "build"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.run_recipe()
        self.assertFalse(self.output.exists())
        self.output = self.root / "build"
        replacement = self.root / "replacement"
        replacement.write_text("replacement")
        self.recipe["overlay"] = {"../outside": {"source": str(replacement), "before_sha256": None}}
        with self.assertRaisesRegex(ValueError, "inside its source tree"):
            self.run_recipe()
        self.assertEqual((self.original / "value.txt").read_text(), "baseline\n")

    def test_overlay_preimage_mismatch_rejected(self):
        replacement = self.root / "replacement"
        replacement.write_text("replacement")
        self.recipe["overlay"] = {"value.txt": {"source": str(replacement), "before_sha256": "0" * 64}}
        with self.assertRaisesRegex(ValueError, "preimage mismatch"):
            self.run_recipe()
        self.assertFalse((self.output / "build-receipt.json").exists())

    def test_symlink_dependencies_are_copied_not_shared(self):
        external = self.root / "external.txt"
        external.write_text("dependency")
        (self.original / "dependency.txt").symlink_to(external)
        self.run_recipe()
        frozen = self.output / "inputs/dependency.txt"
        self.assertFalse(frozen.is_symlink())
        external.write_text("changed later")
        self.assertEqual(frozen.read_text(), "dependency")
        build.verify_build_receipt(self.output / "build-receipt.json")

    def test_existing_output_and_unowned_cache_are_rejected(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_recipe()
        self.output = self.root / "new-output"
        self.recipe["environment"]["HOME"] = str(self.original)
        with self.assertRaisesRegex(ValueError, "HOME must use"):
            self.run_recipe()

    def test_model_identity_checked_after_build(self):
        model = self.root / "model"
        model.mkdir()
        (model / "weights.bin").write_bytes(b"fixture model identity")
        self.recipe["model"] = {"id": "fixture", "path": str(model)}
        receipt = self.run_recipe()
        self.assertEqual(receipt["model"]["id"], "fixture")
        (model / "weights.bin").write_bytes(b"different weights")
        with self.assertRaisesRegex(ValueError, "model identity changed"):
            build.verify_build_receipt(self.output / "build-receipt.json")

    def test_recipe_templates_have_no_machine_specific_paths(self):
        tools = {name: "/explicit/" + name for name in ("zig", "cmake", "ninja", "cc", "cxx")}
        recipes = [build.cooler_recipe(source_root="source", tools=tools, environment={}, version="1.9.2", archs="qwen4"),
                   build.mlx_serve_recipe(source_root="source", tools=tools, environment={}, fmt_directory="vendor/fmt/lib/cmake/fmt")]
        for recipe in recipes:
            encoded = json.dumps(recipe)
            self.assertNotIn("/Users/", encoded)
            self.assertNotIn("/tmp/", encoded)
            self.assertNotIn("git checkout", encoded)
        self.assertIn("-Dunits=true", recipes[1]["commands"][-1]["argv"])

    def test_virtualenv_tool_alias_keeps_interpreter_environment(self):
        import venv
        environment = self.root / "venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
        (self.original / "build.py").write_text(
            "import sys\n" + BUILDER.replace('text = Path("value.txt").read_text().strip()', "text = sys.prefix"))
        self.recipe["tools"]["python"] = str(environment / "bin/python")
        self.recipe["capabilities"]["fixture-value"]["expected"] = {"value": str(environment)}
        receipt = self.run_recipe()
        self.assertEqual(receipt["verified_capabilities"]["fixture-value"]["observed"], {"value": str(environment)})

    def test_successful_noop_cannot_adopt_original_executable(self):
        (self.original / "out").mkdir()
        (self.original / "out/engine.py").write_text("original executable")
        (self.original / "out/library.bin").write_bytes(b"original library")
        self.recipe["commands"] = [{"argv": ["{tool:python}", "-c", "pass"]}]
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.run_recipe()
        self.assertFalse((self.output / "build-receipt.json").exists())
        self.assertEqual((self.original / "out/engine.py").read_text(), "original executable")

    def test_malformed_recipe_and_receipt_are_value_errors(self):
        from metal_xray.capture_provenance import _write_sealed
        for field, value in (("inputs", []), ("tools", []), ("model", True), ("source_root", None)):
            saved = copy.deepcopy(self.recipe)
            self.recipe[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_recipe()
            self.recipe = saved
        receipt = self.root / "invalid-receipt.json"
        _write_sealed(receipt, {"version": 1, "kind": "engine-build"})
        with self.assertRaises(ValueError):
            build.verify_build_receipt(receipt)
        self.path.write_text('{"version":1,"version":1}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            build.run_recipe(self.path, self.output)

    def test_unlisted_staged_and_external_runtime_libraries_are_verified(self):
        staged = self.original / "unlisted.dylib"
        staged.write_bytes(b"staged runtime library")
        external = self.root / "external.dylib"
        external.write_bytes(b"external runtime library")
        self.recipe["runtime_dependencies"] = {"external": str(external)}
        self.run_recipe()
        copied = self.output / "source/unlisted.dylib"
        copied.write_bytes(b"substituted staged library")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            build.verify_build_receipt(self.output / "build-receipt.json")
        copied.write_bytes(staged.read_bytes())
        external.write_bytes(b"substituted external library")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            build.verify_build_receipt(self.output / "build-receipt.json")

    def test_mlx_serve_recipe_metal_jit_and_verify_nax(self):
        base_kwargs = dict(
            source_root="source",
            tools={name: "/explicit/" + name for name in ("zig", "cmake", "ninja", "cc", "cxx")},
            environment={},
            fmt_directory="vendor/fmt/lib/cmake/fmt",
        )
        default_recipe = build.mlx_serve_recipe(**base_kwargs)
        self.assertIn("-DMLX_METAL_JIT=ON", default_recipe["commands"][0]["argv"])
        self.assertNotIn("verify_nax", default_recipe)

        aot_recipe = build.mlx_serve_recipe(**base_kwargs, metal_jit=False)
        self.assertIn("-DMLX_METAL_JIT=OFF", aot_recipe["commands"][0]["argv"])
        self.assertNotIn("-DMLX_METAL_JIT=ON", aot_recipe["commands"][0]["argv"])
        self.assertNotIn("verify_nax", aot_recipe)

        verified_aot = build.mlx_serve_recipe(**base_kwargs, metal_jit=False, verify_nax=True)
        self.assertIn("-DMLX_METAL_JIT=OFF", verified_aot["commands"][0]["argv"])
        self.assertIs(verified_aot["verify_nax"], True)

        with self.assertRaisesRegex(ValueError, "verify_nax requires metal_jit=False"):
            build.mlx_serve_recipe(**base_kwargs, verify_nax=True)
        with self.assertRaisesRegex(ValueError, "verify_nax requires metal_jit=False"):
            build.mlx_serve_recipe(**base_kwargs, metal_jit=True, verify_nax=True)
        for bad in (1, "false"):
            with self.assertRaises(ValueError):
                build.mlx_serve_recipe(**base_kwargs, metal_jit=bad)
            with self.assertRaises(ValueError):
                build.mlx_serve_recipe(**base_kwargs, metal_jit=False, verify_nax=bad)

    def test_verify_mlx_nax_artifacts_minos_tuple_and_symbols(self):
        metallib = self.root / "mlx.metallib"
        libmlx = self.root / "libmlx.dylib"
        metallib.write_bytes(b"MTLB\x00steel_gemm_bf16_nax\x00qmv_nax_4bit\x00")
        libmlx.write_bytes(b"\xcf\xfa\xed\xfe")

        def otool_result(minos_text, returncode=0, stderr=""):
            stdout = (
                f"{libmlx}:\n"
                "Load command 8\n"
                "      cmd LC_BUILD_VERSION\n"
                "  cmdsize 32\n"
                " platform 1\n"
                f"    minos {minos_text}\n"
                "      sdk 26.2\n"
            ) if minos_text is not None else f"{libmlx}:\nLoad command 1\n      cmd LC_SEGMENT_64\n"
            return subprocess.CompletedProcess(
                args=["/usr/bin/otool", "-l", str(libmlx)],
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
            )

        # Integer tuple comparison: 26.10 must be >= (26, 2) (float 26.1 would fail!).
        with patch.object(build.subprocess, "run", return_value=otool_result("26.10")):
            info = build.verify_mlx_nax_artifacts(metallib, libmlx)
        self.assertEqual(info, {"verified": True, "nax_symbol_hits": 2, "libmlx_minos": "26.10"})

        with patch.object(build.subprocess, "run", return_value=otool_result("26.2")):
            info = build.verify_mlx_nax_artifacts(metallib, libmlx)
        self.assertEqual(info["libmlx_minos"], "26.2")

        with patch.object(build.subprocess, "run", return_value=otool_result("26.0")):
            with self.assertRaisesRegex(ValueError, "below required 26.2"):
                build.verify_mlx_nax_artifacts(metallib, libmlx)

        with patch.object(build.subprocess, "run", return_value=otool_result(None)):
            with self.assertRaisesRegex(ValueError, "LC_BUILD_VERSION minos not found"):
                build.verify_mlx_nax_artifacts(metallib, libmlx)

        with patch.object(build.subprocess, "run", return_value=otool_result("26.2", returncode=1, stderr="bad Mach-O")):
            with self.assertRaisesRegex(ValueError, "otool -l failed"):
                build.verify_mlx_nax_artifacts(metallib, libmlx)

        metallib.write_bytes(b"MTLB\x00steel_gemm_bf16_plain\x00")
        with patch.object(build.subprocess, "run", return_value=otool_result("26.2")):
            with self.assertRaisesRegex(ValueError, "no _nax symbols"):
                build.verify_mlx_nax_artifacts(metallib, libmlx)

    def test_verify_mlx_nax_artifacts_rejects_non_mtlb_and_passes_otool_arch_env(self):
        metallib = self.root / "mlx.metallib"
        libmlx = self.root / "libmlx.dylib"
        libmlx.write_bytes(b"\xcf\xfa\xed\xfe")

        # Non-MTLB file containing _nax bytes must be rejected before invoking otool.
        for bad_bytes in (b"NOT_MTLB_steel_gemm_bf16_nax\x00", b"MTL", b""):
            metallib.write_bytes(bad_bytes)
            with patch.object(build.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "MTLB magic"):
                    build.verify_mlx_nax_artifacts(metallib, libmlx)
                run.assert_not_called()

        # Valid MTLB file must invoke /usr/bin/otool with -arch <machine> and clean env.
        metallib.write_bytes(b"MTLB\x00steel_gemm_bf16_nax\x00")
        ok = subprocess.CompletedProcess(
            args=["/usr/bin/otool", "-arch", platform.machine(), "-l", str(libmlx)],
            returncode=0,
            stdout="      cmd LC_BUILD_VERSION\n    minos 26.2\n",
            stderr="",
        )
        with patch.object(build.subprocess, "run", return_value=ok) as run:
            info = build.verify_mlx_nax_artifacts(metallib, libmlx)
        self.assertEqual(info, {"verified": True, "nax_symbol_hits": 1, "libmlx_minos": "26.2"})
        run.assert_called_once()
        self.assertEqual(
            run.call_args.args[0],
            ["/usr/bin/otool", "-arch", platform.machine(), "-l", str(libmlx)],
        )
        self.assertEqual(run.call_args.kwargs.get("env"), {"PATH": "/usr/bin:/bin", "LC_ALL": "C"})

    def test_run_recipe_and_verify_build_receipt_with_verify_nax(self):
        (self.original / "build.py").write_text(
            BUILDER
            + 'Path("out/mlx.metallib").write_bytes(b"MTLB\\x00" + text.encode() + b"\\x00")\n'
            + 'Path("out/libmlx.dylib").write_bytes(b"fake-libmlx")\n'
        )
        (self.original / "value.txt").write_text("gemm_nax_v1\n")
        self.recipe["engine"] = "mlx-serve"
        self.recipe["artifacts"]["metallib"] = "out/mlx.metallib"
        self.recipe["artifacts"]["mlx"] = "out/libmlx.dylib"
        self.recipe["capabilities"]["fixture-value"]["expected"] = {"value": "gemm_nax_v1"}
        self.recipe["verify_nax"] = True

        ok_otool = subprocess.CompletedProcess(
            args=["/usr/bin/otool", "-l", "out/libmlx.dylib"],
            returncode=0,
            stdout="      cmd LC_BUILD_VERSION\n    minos 26.2\n",
            stderr="",
        )
        low_otool = subprocess.CompletedProcess(
            args=["/usr/bin/otool", "-l", "out/libmlx.dylib"],
            returncode=0,
            stdout="      cmd LC_BUILD_VERSION\n    minos 26.0\n",
            stderr="",
        )
        with patch.object(build.subprocess, "run", return_value=ok_otool):
            receipt = self.run_recipe()
            self.assertEqual(
                receipt["nax_verification"],
                {"verified": True, "nax_symbol_hits": 1, "libmlx_minos": "26.2"},
            )
            verified = build.verify_build_receipt(self.output / "build-receipt.json")
            self.assertEqual(verified["nax_verification"], receipt["nax_verification"])

        with patch.object(build.subprocess, "run", return_value=low_otool):
            with self.assertRaisesRegex(ValueError, "below required 26.2"):
                build.verify_build_receipt(self.output / "build-receipt.json")

        # Missing _nax symbols in a verify_nax=True build must fail and emit no receipt.
        (self.original / "value.txt").write_text("plain_kernel\n")
        self.recipe["capabilities"]["fixture-value"]["expected"] = {"value": "plain_kernel"}
        self.output = self.root / "build-fail-nax"
        with patch.object(build.subprocess, "run", return_value=ok_otool):
            with self.assertRaisesRegex(ValueError, "no _nax symbols"):
                self.run_recipe()
        self.assertFalse((self.output / "build-receipt.json").exists())

        # Non-boolean verify_nax in recipe is rejected.
        self.recipe["verify_nax"] = "true"
        self.output = self.root / "build-bad-schema"
        with self.assertRaisesRegex(ValueError, "verify_nax must be a boolean"):
            self.run_recipe()


@unittest.skipUnless(platform.system() == "Darwin", "Mach-O loader verification requires Darwin")
class RuntimeClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = subprocess.check_output(["xcrun", "--find", "clang"], text=True, timeout=10).strip()
        cls.sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True, timeout=10).strip()

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="metal-xray-dyld-test-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.original = self.root / "original"
        self.original.mkdir()
        (self.original / "leaf.c").write_text("int leaf(void) { return 7; }\n")
        (self.original / "middle.c").write_text("int leaf(void); int middle(void) { return leaf(); }\n")
        (self.original / "main.c").write_text("int middle(void); int main(void) { return middle() != 7; }\n")
        self.recipe = {
            "version": 1, "engine": "cooler", "source_root": str(self.original),
            "tools": {"cc": self.compiler}, "environment": {"PATH": "/usr/bin:/bin", "SDKROOT": self.sdk},
            "commands": [
                {"argv": ["{tool:cc}", "-dynamiclib", "leaf.c", "-Wl,-install_name,@loader_path/libleaf.dylib",
                          "-o", "{source}/libleaf.dylib"]},
                {"argv": ["{tool:cc}", "-dynamiclib", "middle.c", "-L{source}", "-lleaf",
                          "-Wl,-install_name,@rpath/libmiddle.dylib", "-o", "{source}/libmiddle.dylib"]},
                {"argv": ["{tool:cc}", "main.c", "-L{source}", "-lmiddle", "-Wl,-rpath,@executable_path",
                          "-o", "{source}/engine"]}],
            "artifacts": {"executable": "engine"},
            "invocation": {"argv": ["{source}/engine"], "environment": {}}}
        self.recipe_path = self.root / "recipe.json"
        self.output = self.root / "build"
        self.receipt_path = self.output / "build-receipt.json"

    def run_recipe(self):
        self.recipe_path.write_text(json.dumps(self.recipe))
        return build.run_recipe(self.recipe_path, self.output)

    def reseal(self, receipt):
        receipt.pop("seal_sha256")
        _write_sealed(self.receipt_path, receipt)

    def test_actual_transitive_rpath_closure_and_omitted_inventory(self):
        receipt = self.run_recipe()
        closure = receipt["runtime_closure"]
        self.assertTrue(closure["verified"])
        self.assertEqual(set(closure["images"]), {str(self.output / "source/libleaf.dylib"),
                                                 str(self.output / "source/libmiddle.dylib")})
        build.verify_build_receipt(self.receipt_path)
        receipt["runtime_libraries"].pop(str(self.output / "source/libleaf.dylib"))
        self.reseal(receipt)
        with self.assertRaisesRegex(ValueError, "absent from runtime inventory"):
            build.verify_build_receipt(self.receipt_path)

    def test_external_dependency_without_declared_identity_rejects_build(self):
        external = self.root / "external.dylib"
        subprocess.run([self.compiler, "-isysroot", self.sdk, "-dynamiclib", str(self.original / "leaf.c"),
                        "-Wl,-install_name," + str(external), "-o", str(external)], check=True, capture_output=True, timeout=10)
        self.recipe["commands"].pop(0)
        middle = self.recipe["commands"][0]["argv"]
        middle.remove("-lleaf")
        middle.insert(3, str(external))
        with self.assertRaisesRegex(ValueError, "absent from runtime inventory"):
            self.run_recipe()
        self.assertFalse(self.receipt_path.exists())

    def test_loader_override_and_forged_closure_rejected_on_reverification(self):
        receipt = self.run_recipe()
        clean = copy.deepcopy(receipt)
        receipt["invocation"]["environment"]["DYLD_LIBRARY_PATH"] = str(self.root / "untracked")
        self.reseal(receipt)
        with self.assertRaisesRegex(ValueError, "loader environment override"):
            build.verify_build_receipt(self.receipt_path)
        clean["runtime_closure"]["edges"][0]["resolved"] = "/untracked/replacement.dylib"
        self.reseal(clean)
        with self.assertRaisesRegex(ValueError, "closure changed"):
            build.verify_build_receipt(self.receipt_path)

    def test_inflight_receipt_attestation_measures_closure_without_rebuild(self):
        receipt = self.run_recipe()
        artifacts = copy.deepcopy(receipt["artifacts"])
        receipt.pop("runtime_closure")
        leaf = str(self.output / "source/libleaf.dylib")
        receipt["runtime_libraries"].pop(leaf)
        receipt["invocation"]["environment"]["DYLD_LIBRARY_PATH"] = str(self.output / "source")
        self.reseal(receipt)
        upgraded = build.attest_runtime_closure(
            self.receipt_path, remove_library_path=True, runtime_dependencies={"leaf": leaf})
        self.assertEqual(upgraded["artifacts"], artifacts)
        self.assertNotIn("DYLD_LIBRARY_PATH", upgraded["invocation"]["environment"])
        self.assertIn("DYLD_LIBRARY_PATH", upgraded["runtime_closure_attestation"]["superseded_invocation"]["environment"])
        self.assertTrue(build.verify_build_receipt(self.receipt_path)["runtime_closure"]["verified"])

    def test_nonexistent_system_rpath_cannot_hide_later_real_library(self):
        argv = self.recipe["commands"][-1]["argv"]
        argv.insert(argv.index("-Wl,-rpath,@executable_path"), "-Wl,-rpath,/usr/lib")
        receipt = self.run_recipe()
        middle = str(self.output / "source/libmiddle.dylib")
        edge = next(item for item in receipt["runtime_closure"]["edges"]
                    if item["install_name"] == "@rpath/libmiddle.dylib")
        self.assertEqual(edge["resolved"], middle)
        receipt["runtime_libraries"].pop(middle)
        self.reseal(receipt)
        with self.assertRaisesRegex(ValueError, "absent from runtime inventory"):
            build.verify_build_receipt(self.receipt_path)

    def test_nonexistent_absolute_system_image_is_rejected(self):
        argv = self.recipe["commands"][0]["argv"]
        argv[argv.index("-Wl,-install_name,@loader_path/libleaf.dylib")] = (
            "-Wl,-install_name,/usr/lib/libmetal_xray_nonexistent_regression.dylib")
        with self.assertRaisesRegex(ValueError, "missing dynamic library"):
            self.run_recipe()
        self.assertFalse(self.receipt_path.exists())

    def test_expanded_inventory_refreshes_audit_and_rejects_stale_claim(self):
        receipt = self.run_recipe()
        original = copy.deepcopy(receipt)
        source = self.root / "capture-library.c"
        source.write_text('const char *capture_environment = "METAL_XRAY_CAPTURE_DIR";\n')
        external = self.root / "capture-library.dylib"
        subprocess.run([self.compiler, "-isysroot", self.sdk, "-dynamiclib", str(source),
                        "-o", str(external)], check=True, capture_output=True, timeout=10)
        receipt["runtime_libraries"][str(external)] = _fingerprint(external)
        self.reseal(receipt)
        with self.assertRaisesRegex(ValueError, "instrumentation audit changed"):
            build.verify_build_receipt(self.receipt_path)
        self.reseal(original)
        upgraded = build.attest_runtime_closure(
            self.receipt_path, runtime_dependencies={"capture": str(external)})
        self.assertEqual(upgraded["instrumentation"], "capture")
        self.assertIn(str(external), upgraded["instrumentation_audit"]["matches"])
        self.assertEqual(build.verify_build_receipt(self.receipt_path)["instrumentation"], "capture")

    def test_source_snapshot_excludes_finder_ds_store_metadata(self):
        (self.original / ".DS_Store").write_bytes(b"finder-metadata-v1")
        sub = self.original / "nested"
        sub.mkdir(exist_ok=True)
        (sub / ".DS_Store").write_bytes(b"finder-metadata-v2")
        receipt = self.run_recipe()
        self.assertNotIn(".DS_Store", receipt["original_files"])
        self.assertNotIn("nested/.DS_Store", receipt["original_files"])
        self.assertNotIn(".DS_Store", receipt["frozen_sources"])
        self.assertNotIn("nested/.DS_Store", receipt["frozen_sources"])
        self.assertFalse((self.output / "source" / ".DS_Store").exists())
        self.assertFalse((self.output / "source" / "nested" / ".DS_Store").exists())

    def test_recipe_jobs_defaults_and_validation(self):
        self.assertGreaterEqual(build._build_jobs(), 2)
        self.assertEqual(build._build_jobs(6), 6)
        for bad in (0, -1, 65, True, "4"):
            with self.assertRaises(ValueError):
                build._build_jobs(bad)
        r = build.mlx_serve_recipe(
            source_root="/tmp/src", tools={}, environment={}, fmt_directory="vendor/fmt", jobs=8)
        j_flags = [arg for cmd in r["commands"] for arg in cmd["argv"] if arg.startswith("-j")]
        self.assertEqual(j_flags, ["-j8", "-j8", "-j8"])
