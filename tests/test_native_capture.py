"""Live Metal GPU regressions for symmetric compile_options and typed_tolerance."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import unittest

from metal_xray import capture as capture_api


def _metal_device_identity() -> tuple[str, int] | None:
    """Query default Metal device name and registryID via Objective-C runtime."""
    if platform.system() != "Darwin":
        return None
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    device = metal.MTLCreateSystemDefaultDevice()
    if not device:
        return None
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    msg_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    reg_id = int(msg_u64(device, objc.sel_registerName(b"registryID")))
    ns_name = msg_id(device, objc.sel_registerName(b"name"))
    name = msg_cstr(ns_name, objc.sel_registerName(b"UTF8String")).decode("utf-8")
    return name, reg_id


def _f32_to_bf16_u16(value: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return (bits >> 16) & 0xFFFF


def _f32_to_f16_u16(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", value))[0]


def _f32_to_u32(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


@unittest.skipUnless(platform.system() == "Darwin", "Metal requires macOS")
class TestNativeCaptureV03(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("xcrun") is None:
            raise unittest.SkipTest("Xcode command-line tools are absent")
        identity = _metal_device_identity()
        if identity is None:
            raise unittest.SkipTest("Metal device is absent")
        cls.device_name, cls.device_registry_id = identity
        cls.temp = tempfile.TemporaryDirectory(prefix="metal-xray-native-v03-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.tools = capture_api.build_capture_tools(cls.root / "tools")

    def setUp(self) -> None:
        self.case = Path(tempfile.mkdtemp(dir=self.root, prefix="case-"))

    def make_bundle(
        self,
        *,
        source: str,
        function: str = "run_kernel",
        buffers: list[tuple[str, bytes, bytes]],
        grid: list[int],
        threads: list[int],
        math_mode: str = "fast",
        language_version: int = 196609,  # MTLLanguageVersion3_1 (3 << 16 | 1)
        library_kind: str = "source",
        checkpoints: bool = False,
        name: str = "bundle",
    ) -> Path:
        root = self.case / name
        root.mkdir(mode=0o700)

        def blob(filename: str, data: bytes) -> dict:
            path = root / filename
            path.write_bytes(data)
            path.chmod(0o600)
            return {
                "path": filename,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }

        lib_entry: dict = {
            "id": "lib0",
            "kind": library_kind,
            "artifact": blob("lib0.metal" if library_kind == "source" else "lib0.metallib", source.encode("utf-8")),
        }
        if library_kind == "source":
            lib_entry["language_version"] = language_version
            lib_entry["math_mode"] = math_mode

        buf_entries = []
        bindings = []
        ckpt_buffers = []
        for idx, (buf_id, initial, expected) in enumerate(buffers):
            init_ref = blob(f"{buf_id}_init.bin", initial)
            exp_ref = blob(f"{buf_id}_exp.bin", expected)
            buf_entries.append({
                "id": buf_id,
                "size_bytes": len(initial),
                "initial": init_ref,
                "expected": exp_ref,
            })
            bindings.append({"index": idx, "buffer": buf_id, "offset": 0})
            ckpt_buffers.append({"buffer": buf_id, "expected": exp_ref})

        manifest: dict = {
            "version": 1,
            "kind": "metal_dispatch_capture",
            "complete": True,
            "backend": "mlx",
            "device": {"name": self.device_name, "registry_id": self.device_registry_id},
            "scope": {
                "dispatches": 1,
                "scheduling": "serialized_single_encoder",
                "instrumented": True,
                "oracle": "per-step-known-allocations" if checkpoints else "final-window",
            },
            "libraries": [lib_entry],
            "pipelines": [{"id": "p0", "library": "lib0", "function": function, "constants": []}],
            "buffers": buf_entries,
            "steps": [{
                "pipeline": "p0",
                "kind": "threads",
                "grid": grid,
                "threads": threads,
                "bindings": bindings,
                "threadgroup_memory": [],
            }],
            "limitations": ["synthetic live-GPU unit test bundle"],
        }
        if checkpoints:
            manifest["checkpoints"] = [{"step": 0, "buffers": ckpt_buffers}]
        capture_json = root / "capture.json"
        capture_json.write_text(json.dumps(manifest), encoding="utf-8")
        capture_json.chmod(0o600)
        return capture_json

    def replay_raw(self, bundle_json: Path, **request: object) -> dict:
        process = subprocess.run(
            [str(self.tools["replay"])],
            input=json.dumps({"bundle": str(bundle_json), **request}),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return json.loads(process.stdout)

    def test_math_mode_safe_compiles_symmetrically_and_fails_on_metallib(self) -> None:
        # In MSL, __FAST_MATH__ is defined when fast math is active and undefined in safe math.
        source = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "#if defined(__FAST_MATH__)\n"
            "    out[i] = 0xFA57u;\n"
            "#else\n"
            "    out[i] = 0x5AFEu;\n"
            "#endif\n"
            "}\n"
        )
        initial = struct.pack("<4I", 0, 0, 0, 0)
        expected_safe = struct.pack("<4I", 0x5AFE, 0x5AFE, 0x5AFE, 0x5AFE)
        # Capture claims fast math, but expected oracle matches safe math output.
        bundle = self.make_bundle(
            source=source,
            buffers=[("out", initial, expected_safe)],
            grid=[4, 1, 1],
            threads=[4, 1, 1],
            math_mode="fast",
            checkpoints=True,
        )
        # Default (captured fast math) fails against safe oracle:
        res_fast = self.replay_raw(bundle)
        self.assertFalse(res_fast["ok"], res_fast)
        self.assertEqual(res_fast["effective_compile_options"]["math_mode"], "fast")

        # Overriding compile_options math_mode="safe" compiles BOTH baseline and candidate in safe mode:
        cand_path = self.case / "cand.metal"
        cand_path.write_text(source, encoding="utf-8")
        cand_sha = hashlib.sha256(cand_path.read_bytes()).hexdigest()
        res_safe = self.replay_raw(
            bundle,
            compile_options={"math_mode": "safe"},
            candidate={"pipeline": "p0", "source": str(cand_path), "sha256": cand_sha},
        )
        self.assertTrue(res_safe["ok"], res_safe)
        self.assertEqual(res_safe["correctness_mode"], "byte_exact")
        self.assertIsNone(res_safe["tolerance"])
        self.assertEqual(res_safe["effective_compile_options"]["math_mode"], "safe")

        # Search mode symmetric compile + candidate_cache hit under math_mode="safe":
        search_res = self.replay_raw(
            bundle,
            compile_options={"math_mode": "safe"},
            search={
                "rounds": 1,
                "candidates": [
                    {"id": "c1", "candidate": {"pipeline": "p0", "source": str(cand_path), "sha256": cand_sha}},
                    {"id": "c2", "candidate": {"pipeline": "p0", "source": str(cand_path), "sha256": cand_sha}},
                ],
            },
        )
        self.assertTrue(search_res["ok"], search_res)
        self.assertEqual(search_res["effective_compile_options"]["math_mode"], "safe")
        self.assertEqual(search_res["search"]["resources"]["candidate_cache_hits"], 1)

        # Unknown compile_options key fails closed:
        bad_key = self.replay_raw(bundle, compile_options={"math_mode": "safe", "unknown": 1})
        self.assertFalse(bad_key["ok"])
        self.assertIn("unknown compile_options key", bad_key["error"])

        # Metallib capture fails closed when compile_options supplied:
        metallib_bundle = self.make_bundle(
            source="not-a-real-metallib",
            buffers=[("out", initial, expected_safe)],
            grid=[4, 1, 1],
            threads=[4, 1, 1],
            library_kind="metallib",
            name="metallib-bundle",
        )
        res_metallib = self.replay_raw(metallib_bundle, compile_options={"math_mode": "safe"})
        self.assertFalse(res_metallib["ok"])
        self.assertIn("metallib", res_metallib["error"])
        with self.assertRaisesRegex(ValueError, "metallib"):
            capture_api.replay_capture(metallib_bundle, math_mode="safe")

    def test_typed_tolerance_bf16_f16_f32_cpu_and_gpu_paths_1ulp_and_zero_atol(self) -> None:
        # Test all three dtypes across both < 64 KiB (cpu_checked) and >= 64 KiB (gpu_checked) paths!
        source_u16 = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device const ushort *src [[buffer(0)]], device ushort *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = src[i];\n"
            "}\n"
        )
        source_u32 = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device const uint *src [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = src[i];\n"
            "}\n"
        )
        cases = [
            # (dtype, source, pack_fmt, elem_size, count, actual_vals, expected_vals)
            # Small (< 64 KiB, cpu_checked)
            ("bf16", source_u16, "<H", 2, 16, _f32_to_bf16_u16(1.0) + 1, _f32_to_bf16_u16(1.0)),
            ("f16", source_u16, "<H", 2, 16, _f32_to_f16_u16(1.0) + 1, _f32_to_f16_u16(1.0)),
            ("f32", source_u32, "<I", 4, 16, _f32_to_u32(1.0) + 1, _f32_to_u32(1.0)),
            # Large (>= 64 KiB, gpu_checked)
            ("bf16", source_u16, "<H", 2, 40960, _f32_to_bf16_u16(2.0) + 1, _f32_to_bf16_u16(2.0)),
            ("f16", source_u16, "<H", 2, 40960, _f32_to_f16_u16(2.0) + 1, _f32_to_f16_u16(2.0)),
            ("f32", source_u32, "<I", 4, 20480, _f32_to_u32(2.0) + 1, _f32_to_u32(2.0)),
        ]
        for idx, (dtype, src, fmt, elem_size, count, act_u, exp_u) in enumerate(cases):
            with self.subTest(dtype=dtype, count=count):
                src_bytes = struct.pack(fmt, exp_u) * (count - 1) + struct.pack(fmt, act_u)
                out_init = b"\x00" * (count * elem_size)
                out_exp = struct.pack(fmt, exp_u) * count
                bundle = self.make_bundle(
                    source=src,
                    buffers=[("src", src_bytes, src_bytes), ("out", out_init, out_exp)],
                    grid=[count, 1, 1],
                    threads=[min(count, 256), 1, 1],
                    name=f"tol-{dtype}-{idx}",
                )
                # Default byte_exact rejects 1-ULP difference:
                res_exact = self.replay_raw(bundle)
                self.assertFalse(res_exact["ok"], res_exact)
                self.assertEqual(res_exact["correctness_mode"], "byte_exact")
                self.assertGreater(res_exact["mismatch_count"], 0)

                # max_ulp=1 accepts 1-ULP difference and keeps bytes_checked in bytes:
                tol = {"buffers": {"out": {"dtype": dtype, "max_ulp": 1}}}
                res_tol = self.replay_raw(bundle, tolerance=tol)
                self.assertTrue(res_tol["ok"], res_tol)
                self.assertEqual(res_tol["correctness_mode"], "typed_tolerance")
                self.assertEqual(res_tol["mismatch_count"], 0)
                self.assertEqual(res_tol["bytes_checked"], 2 * count * elem_size)
                self.assertEqual(res_tol["observed_error"]["max_ulp_err"], 1)
                self.assertEqual(res_tol["observed_error"]["elements_differing"], 1)
                self.assertGreater(res_tol["observed_error"]["max_abs_err"], 0.0)
                self.assertGreater(res_tol["observed_error"]["max_rel_err"], 0.0)

                # max_ulp=0 rejects 1-ULP difference:
                res_zero_ulp = self.replay_raw(bundle, tolerance={"buffers": {"out": {"dtype": dtype, "max_ulp": 0}}})
                self.assertFalse(res_zero_ulp["ok"], res_zero_ulp)
                self.assertEqual(res_zero_ulp["mismatch_count"], 1)

        # Near-zero atol cancellation (e == 0.0, a == 1e-5 in bf16 -> ~14,120 ULPs from 0.0!)
        # Plus -0.0 vs +0.0 (0 ULP). Pure e == 0.0 must yield max_rel_err == 0.0 and never crash NSJSONSerialization!
        near_zero_a = _f32_to_bf16_u16(1e-5)
        pos_zero = 0x0000
        neg_zero = 0x8000
        src_vals = [near_zero_a, neg_zero, _f32_to_bf16_u16(1.0)]
        exp_vals = [pos_zero, pos_zero, _f32_to_bf16_u16(1.0)]
        src_b = b"".join(struct.pack("<H", v) for v in src_vals)
        exp_b = b"".join(struct.pack("<H", v) for v in exp_vals)
        bundle_nz = self.make_bundle(
            source=source_u16,
            buffers=[("src", src_b, src_b), ("out", b"\x00" * len(src_b), exp_b)],
            grid=[len(src_vals), 1, 1],
            threads=[len(src_vals), 1, 1],
            name="near-zero-bf16",
        )
        res_nz = self.replay_raw(
            bundle_nz,
            tolerance={"buffers": {"out": {"dtype": "bf16", "atol": 1e-3, "rtol": 1e-2, "max_ulp": 2}}},
        )
        self.assertTrue(res_nz["ok"], res_nz)
        self.assertEqual(res_nz["observed_error"]["max_rel_err"], 0.0)
        self.assertGreater(res_nz["observed_error"]["max_ulp_err"], 1000)
        self.assertTrue(math.isfinite(res_nz["observed_error"]["max_abs_err"]))
        self.assertTrue(math.isfinite(res_nz["observed_error"]["max_rel_err"]))

        # Subnormal crossing zero (-sub vs +sub = exact 2 ULPs, -0.0 vs +0.0 = exact 0 ULPs):
        pos_sub, neg_sub = 0x0001, 0x8001
        sub_src = struct.pack("<2H", pos_sub, neg_zero)
        sub_exp = struct.pack("<2H", neg_sub, pos_zero)
        bundle_sub = self.make_bundle(
            source=source_u16,
            buffers=[("src", sub_src, sub_src), ("out", b"\x00\x00\x00\x00", sub_exp)],
            grid=[2, 1, 1],
            threads=[2, 1, 1],
            name="subnormal-bf16",
        )
        res_sub_pass = self.replay_raw(bundle_sub, tolerance={"buffers": {"out": {"dtype": "bf16", "max_ulp": 2}}})
        self.assertTrue(res_sub_pass["ok"], res_sub_pass)
        self.assertEqual(res_sub_pass["observed_error"]["max_ulp_err"], 2)
        self.assertAlmostEqual(res_sub_pass["observed_error"]["max_rel_err"], 2.0)
        res_sub_fail = self.replay_raw(bundle_sub, tolerance={"buffers": {"out": {"dtype": "bf16", "max_ulp": 1}}})
        self.assertFalse(res_sub_fail["ok"], res_sub_fail)

        # Away from zero: combined atol + rtol + max_ulp must STILL enforce max_ulp when abs_err > atol!
        # 100.0 in f32 vs 100.0 + 5 ULPs (~100.00004): abs_err ~4e-5 > atol(1e-6), within rtol(1e-2), but ulp=5 > max_ulp(2).
        a_far = _f32_to_u32(100.0) + 5
        e_far = _f32_to_u32(100.0)
        bundle_far = self.make_bundle(
            source=source_u32,
            buffers=[("src", struct.pack("<I", a_far), struct.pack("<I", a_far)),
                     ("out", b"\x00\x00\x00\x00", struct.pack("<I", e_far))],
            grid=[1, 1, 1],
            threads=[1, 1, 1],
            name="far-combined-f32",
        )
        res_far = self.replay_raw(
            bundle_far,
            tolerance={"buffers": {"out": {"dtype": "f32", "atol": 1e-6, "rtol": 1e-2, "max_ulp": 2}}},
        )
        self.assertFalse(res_far["ok"], res_far)
        self.assertEqual(res_far["observed_error"]["max_ulp_err"], 5)

    def test_typed_tolerance_nonfinite_parity_and_sign_flips(self) -> None:
        source_u32 = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device const uint *src [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = src[i];\n"
            "}\n"
        )
        nan1, nan2 = 0x7FC00001, 0x7FC00002
        pinf, ninf = 0x7F800000, 0xFF800000
        one = _f32_to_u32(1.0)
        # Matching non-finite classes MUST pass (NaN vs NaN, +Inf vs +Inf, -Inf vs -Inf):
        bundle_ok = self.make_bundle(
            source=source_u32,
            buffers=[
                ("src", struct.pack("<3I", nan1, pinf, ninf), struct.pack("<3I", nan1, pinf, ninf)),
                ("out", b"\x00" * 12, struct.pack("<3I", nan2, pinf, ninf)),
            ],
            grid=[3, 1, 1],
            threads=[3, 1, 1],
            name="nonfinite-match",
        )
        res_ok = self.replay_raw(bundle_ok, tolerance={"buffers": {"out": {"dtype": "f32", "atol": 1e-3}}})
        self.assertTrue(res_ok["ok"], res_ok)

        # Mismatched non-finite classes MUST fail (NaN vs finite, NaN vs Inf, +Inf vs -Inf, +Inf vs finite):
        for label, actual_u, expected_u in (
            ("nan_vs_finite", nan1, one),
            ("finite_vs_nan", one, nan1),
            ("nan_vs_inf", nan1, pinf),
            ("pinf_vs_ninf", pinf, ninf),
            ("pinf_vs_finite", pinf, one),
        ):
            with self.subTest(case=label):
                bundle_bad = self.make_bundle(
                    source=source_u32,
                    buffers=[
                        ("src", struct.pack("<I", actual_u), struct.pack("<I", actual_u)),
                        ("out", b"\x00\x00\x00\x00", struct.pack("<I", expected_u)),
                    ],
                    grid=[1, 1, 1],
                    threads=[1, 1, 1],
                    name=f"nonfinite-{label}",
                )
                res_bad = self.replay_raw(
                    bundle_bad,
                    tolerance={"buffers": {"out": {"dtype": "f32", "atol": 1.0, "rtol": 1.0, "max_ulp": 16}}},
                )
                self.assertFalse(res_bad["ok"], res_bad)
                self.assertEqual(res_bad["mismatch_count"], 1)

    def test_typed_tolerance_rejects_untolerated_readonly_corruption(self) -> None:
        source_good = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device float *inp [[buffer(0)]], device float *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = inp[i];\n"
            "}\n"
        )
        source_corrupt = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device float *inp [[buffer(0)]], device float *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = inp[i];\n"
            "    if (i == 0) inp[0] = inp[0] + 1e-6f;\n"
            "}\n"
        )
        vals = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        bundle = self.make_bundle(
            source=source_good,
            buffers=[("inp", vals, vals), ("out", b"\x00" * 16, vals)],
            grid=[4, 1, 1],
            threads=[4, 1, 1],
            name="ro-corrupt",
        )
        cand = self.case / "corrupt.metal"
        cand.write_text(source_corrupt, encoding="utf-8")
        res = self.replay_raw(
            bundle,
            candidate={"pipeline": "p0", "source": str(cand), "sha256": hashlib.sha256(cand.read_bytes()).hexdigest()},
            tolerance={"buffers": {"out": {"dtype": "f32", "atol": 1e-2, "max_ulp": 16}}},
        )
        self.assertFalse(res["ok"], res)
        self.assertGreater(res["mismatch_count"], 0)
        self.assertEqual(res["mismatches"][0]["buffer"], "inp")

    def test_typed_tolerance_never_sets_matches_initial_on_tolerant_pass(self) -> None:
        # Buffer 'acc' has initial == expected (1.0f). Candidate adds +1 ULP in-place on every execution.
        # With repeats=3 and max_ulp=1: if matches_initial were wrongly set to true after repeat 0,
        # repeat 1 would skip reset_buffers() and accumulate +2 ULP, failing max_ulp=1!
        source_noop = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device uint *acc [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    acc[i] = acc[i];\n"
            "}\n"
        )
        source_inc_ulp = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device uint *acc [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    acc[i] = acc[i] + 1u;\n"
            "}\n"
        )
        for label, count in (("cpu_small", 4), ("gpu_large", 20480)):
            with self.subTest(path=label):
                data = struct.pack("<I", _f32_to_u32(1.0)) * count
                bundle = self.make_bundle(
                    source=source_noop,
                    buffers=[("acc", data, data)],
                    grid=[count, 1, 1],
                    threads=[min(count, 256), 1, 1],
                    name=f"reset-{label}",
                )
                cand = self.case / f"inc-{label}.metal"
                cand.write_text(source_inc_ulp, encoding="utf-8")
                res = self.replay_raw(
                    bundle,
                    repeats=3,
                    candidate={"pipeline": "p0", "source": str(cand), "sha256": hashlib.sha256(cand.read_bytes()).hexdigest()},
                    tolerance={"buffers": {"acc": {"dtype": "f32", "max_ulp": 1}}},
                )
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["observed_error"]["max_ulp_err"], 1)
                self.assertEqual(res["observed_error"]["elements_differing"], 3 * count)

    def test_native_tolerance_validation_and_python_replay_capture_end_to_end(self) -> None:
        source = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "#if defined(__FAST_MATH__)\n"
            "    out[i] = 0x3F800001u;\n"
            "#else\n"
            "    out[i] = 0x3F800001u;\n"
            "#endif\n"
            "}\n"
        )
        expected = struct.pack("<2I", 0x3F800000, 0x3F800000)
        bundle = self.make_bundle(
            source=source,
            buffers=[("out", b"\x00" * 8, expected)],
            grid=[2, 1, 1],
            threads=[2, 1, 1],
            math_mode="fast",
            name="e2e-py",
        )
        # Native rejects bad tolerance payloads:
        for bad_tol in (
            {"buffers": {"missing": {"dtype": "f32", "max_ulp": 1}}},
            {"buffers": {"out": {"dtype": "f32", "atol": True}}},
            {"buffers": {"out": {"dtype": "f32", "max_ulp": 17}}},
            {"buffers": {"out": {"dtype": "f32", "atol": 1.5}}},
            {"buffers": {"out": {"dtype": "f32", "atol": 0.0, "rtol": 0.0}}},
            {"buffers": {"out": {"dtype": "f32", "max_ulp": 1, "extra": 1}}},
            {"buffers": {"out": {"dtype": "f32", "max_ulp": 1}}, "extra": 1},
        ):
            with self.subTest(bad_tol=bad_tol):
                res = self.replay_raw(bundle, tolerance=bad_tol)
                self.assertFalse(res["ok"], res)

        # Python replay_capture end-to-end with math_mode="safe" and tolerance:
        report = capture_api.replay_capture(
            bundle,
            math_mode="safe",
            tolerance={"buffers": {"out": {"dtype": "f32", "max_ulp": 1}}},
        )
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["correctness_mode"], "typed_tolerance")
        self.assertEqual(report["effective_compile_options"]["math_mode"], "safe")
        self.assertEqual(report["observed_error"]["max_ulp_err"], 1)
        self.assertIn("Typed numeric tolerance applied to declared output buffers; not byte-exact.", report["limitations"])
        self.assertTrue(any("math_mode overridden to 'safe'" in note for note in report["limitations"]))

    def test_atol_and_max_ulp_enforces_ulp_for_nonzero_and_allows_near_zero(self) -> None:
        source_1_0009 = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = 1.0009f;\n"
            "}\n"
        )
        source_nextafter = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = 0x3F800001u;\n"
            "}\n"
        )
        source_near_zero = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = 1e-5f;\n"
            "}\n"
        )
        expected_one = struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)
        expected_zero = struct.pack("<4f", 0.0, 0.0, 0.0, 0.0)
        zeros = b"\x00" * 16

        bundle_bad = self.make_bundle(
            source=source_1_0009,
            buffers=[("out", zeros, expected_one)],
            grid=[4, 1, 1],
            threads=[4, 1, 1],
            name="ulp-bypass-bad",
        )
        for rtol in (0.0, 1e-2):
            with self.subTest(rtol=rtol):
                res = self.replay_raw(
                    bundle_bad,
                    tolerance={"buffers": {"out": {"dtype": "f32", "atol": 1e-3, "rtol": rtol, "max_ulp": 2}}},
                )
                self.assertFalse(res["ok"], res)
                self.assertGreater(res["observed_error"]["max_ulp_err"], 2)
                self.assertLessEqual(res["observed_error"]["max_abs_err"], 1e-3)

        bundle_good = self.make_bundle(
            source=source_nextafter,
            buffers=[("out", zeros, expected_one)],
            grid=[4, 1, 1],
            threads=[4, 1, 1],
            name="ulp-bypass-good",
        )
        res_good = self.replay_raw(
            bundle_good,
            tolerance={"buffers": {"out": {"dtype": "f32", "atol": 1e-3, "rtol": 0.0, "max_ulp": 2}}},
        )
        self.assertTrue(res_good["ok"], res_good)
        self.assertEqual(res_good["observed_error"]["max_ulp_err"], 1)

        bundle_zero = self.make_bundle(
            source=source_near_zero,
            buffers=[("out", zeros, expected_zero)],
            grid=[4, 1, 1],
            threads=[4, 1, 1],
            name="ulp-near-zero",
        )
        res_zero = self.replay_raw(
            bundle_zero,
            tolerance={"buffers": {"out": {"dtype": "f32", "atol": 1e-3, "rtol": 0.0, "max_ulp": 2}}},
        )
        self.assertTrue(res_zero["ok"], res_zero)
        self.assertAlmostEqual(res_zero["observed_error"]["max_abs_err"], 1e-5, places=6)

    def test_search_mode_broken_candidate_does_not_poison_batch_observed_error(self) -> None:
        source_base = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = 1.0f;\n"
            "}\n"
        )
        source_good = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = 0x3F800001u;\n"
            "}\n"
        )
        source_broken = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void run_kernel(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    out[i] = 3.4e38f;\n"
            "}\n"
        )
        expected = struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)
        bundle = self.make_bundle(
            source=source_base,
            buffers=[("out", b"\x00" * 16, expected)],
            grid=[4, 1, 1],
            threads=[4, 1, 1],
            checkpoints=True,
            name="search-obs-poison",
        )
        good_path = self.case / "good.metal"
        good_path.write_text(source_good, encoding="utf-8")
        broken_path = self.case / "broken.metal"
        broken_path.write_text(source_broken, encoding="utf-8")
        res = self.replay_raw(
            bundle,
            tolerance={"buffers": {"out": {"dtype": "f32", "max_ulp": 2}}},
            search={
                "rounds": 1,
                "candidates": [
                    {
                        "id": "good",
                        "candidate": {
                            "pipeline": "p0",
                            "source": str(good_path),
                            "sha256": hashlib.sha256(good_path.read_bytes()).hexdigest(),
                        },
                    },
                    {
                        "id": "broken",
                        "candidate": {
                            "pipeline": "p0",
                            "source": str(broken_path),
                            "sha256": hashlib.sha256(broken_path.read_bytes()).hexdigest(),
                        },
                    },
                ],
            },
        )
        self.assertTrue(res["ok"], res)
        by_id = {row["id"]: row for row in res["search"]["candidates"]}
        self.assertTrue(by_id["good"]["ok"], by_id["good"])
        self.assertFalse(by_id["broken"]["ok"], by_id["broken"])
        self.assertGreater(by_id["broken"]["correctness"]["observed_error"]["max_abs_err"], 1e38)
        self.assertEqual(res["observed_error"]["max_ulp_err"], 1)
        self.assertLess(res["observed_error"]["max_abs_err"], 1e-6)


if __name__ == "__main__":
    unittest.main()
