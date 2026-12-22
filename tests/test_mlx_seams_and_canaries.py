"""Regression suite for MLX `fast::metal_kernel` seam auditing, AIR slice-alignment &
NaN-swallowing forensics, and differential non-finite / sub-16B slice-offset canaries.

Uses `unittest` only (no pytest dependency) and avoids GPU contention by verifying
compiler/AIR paths via CPU `xcrun metal` and differential paths via mocked probes +
compile-only runner build check.
"""
from __future__ import annotations

import functools
import json
import platform
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from metal_xray import (
    analyze_msl_source_fallback,
    audit_mlx_fast_kernel_seams,
    compile_msl_to_air,
    evaluate_kernel_cost,
    parse_air_llvm_ir,
    run_differential_micro_fuzz,
    wrap_mlx_fast_kernel,
)
from metal_xray.chip_profiles import resolve_chip_profile
from metal_xray.cli import main as metal_cli_main
from metal_xray.diff_tester import parse_kernel_buffer_signature
from metal_xray.pick import _payload as pick_payload, cache_key as pick_cache_key


@functools.lru_cache(maxsize=1)
def _has_local_xcrun_metal() -> bool:
    if platform.system() != "Darwin" or shutil.which("xcrun") is None:
        return False
    ir, _, _ = compile_msl_to_air(
        "#include <metal_stdlib>\nusing namespace metal;\nkernel void p(device int* o [[buffer(0)]]) { o[0] = 1; }\n",
        metal_std="metal3.1",
        allow_remote=False,
    )
    return bool(ir)


OVERALIGNED_SYNTHETIC_IR = r"""
target triple = "air64_v29-apple-macosx27.2.0"

define void @vec_cast_kern(float addrspace(1)* nocapture readonly %0, float addrspace(1)* nocapture writeonly %1, i32 %2) {
  %4 = shl i32 %2, 2
  %5 = zext i32 %4 to i64
  %6 = getelementptr inbounds float, float addrspace(1)* %0, i64 %5
  %7 = bitcast float addrspace(1)* %6 to <4 x float> addrspace(1)*
  %8 = load <4 x float>, <4 x float> addrspace(1)* %7, align 16
  %9 = extractelement <4 x float> %8, i32 0
  %10 = tail call fast float @air.fast_fmax.f32(float %9, float 0.000000e+00)
  %11 = zext i32 %2 to i64
  %12 = getelementptr inbounds float, float addrspace(1)* %1, i64 %11
  store float %10, float addrspace(1)* %12, align 4
  ret void
}

declare float @air.fast_fmax.f32(float, float)

!air.kernel = !{!0}
!0 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @vec_cast_kern, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
"""

GUARDED_SYNTHETIC_IR = r"""
target triple = "air64_v29-apple-macosx27.2.0"

define void @guarded_kern(float addrspace(1)* readonly %0, float addrspace(1)* nocapture writeonly %1, i32 %2) {
  %4 = shl i32 %2, 2
  %5 = zext i32 %4 to i64
  %6 = getelementptr inbounds float, float addrspace(1)* %0, i64 %5
  %7 = ptrtoint float addrspace(1)* %6 to i64
  %8 = and i64 %7, 15
  %9 = icmp eq i64 %8, 0
  br i1 %9, label %10, label %14

10:
  %11 = bitcast float addrspace(1)* %6 to <4 x float> addrspace(1)*
  %12 = load <4 x float>, <4 x float> addrspace(1)* %11, align 16
  %13 = extractelement <4 x float> %12, i32 0
  br label %16

14:
  %15 = load float, float addrspace(1)* %6, align 4
  br label %16

16:
  %17 = phi float [ %13, %10 ], [ %15, %14 ]
  %18 = bitcast float %17 to i32
  %19 = and i32 %18, 2147483647
  %20 = icmp ugt i32 %19, 2139095040
  %21 = tail call fast float @air.fast_fmax.f32(float %17, float 0.000000e+00)
  %22 = select i1 %20, float %17, float %21
  %23 = zext i32 %2 to i64
  %24 = getelementptr inbounds float, float addrspace(1)* %1, i64 %23
  store float %22, float addrspace(1)* %24, align 4
  ret void
}

declare float @air.fast_fmax.f32(float, float)

!air.kernel = !{!0}
!0 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @guarded_kern, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
"""

ADVERSARIAL_BYPASS_IR = r"""
target triple = "air64_v29-apple-macosx27.2.0"

define void @bypass_kern(float addrspace(1)* readonly %0, float addrspace(1)* readonly %1, float addrspace(1)* nocapture writeonly %2, i32 %3) {
  ; 1. Unguarded ptrtoint -> add -> inttoptr on %0 (`x`) AND insufficient 4B mask (`and 3 == 0`) on `y` (%1)
  %5 = ptrtoint float addrspace(1)* %0 to i64
  %6 = add i64 %5, 16
  %7 = inttoptr i64 %6 to <4 x float> addrspace(1)*
  %8 = load <4 x float>, <4 x float> addrspace(1)* %7, align 16
  %9 = ptrtoint float addrspace(1)* %1 to i64
  %10 = and i64 %9, 3
  %11 = icmp eq i64 %10, 0
  br i1 %11, label %12, label %18

12:
  ; Guarded to only 4B (`and 3 == 0`), NOT 16B! Plus omitted `, align N` defaults to 16B ABI align for `<4 x float>`.
  %13 = bitcast float addrspace(1)* %1 to <4 x float> addrspace(1)*
  %14 = load <4 x float>, <4 x float> addrspace(1)* %13
  %15 = extractelement <4 x float> %8, i32 0
  %16 = extractelement <4 x float> %14, i32 0
  br label %18

18:
  %19 = phi float [ %15, %12 ], [ 0.000000e+00, %4 ]
  %20 = phi float [ %16, %12 ], [ 1.000000e+00, %4 ]
  ; 2. Integer bounds check against `32640` (NOT an FP bitcast!) + `isnan` on `%19`, while `fast_fmax` runs on unchecked `%20`!
  %21 = icmp ult i32 %3, 32640
  %22 = bitcast float %19 to i32
  %23 = shl i32 %22, 1
  %24 = icmp ugt i32 %23, -16777216
  %25 = tail call fast float @air.fast_fmax.f32(float %20, float 0.000000e+00)
  %26 = zext i32 %3 to i64
  %27 = getelementptr inbounds float, float addrspace(1)* %2, i64 %26
  store float %25, float addrspace(1)* %27, align 4
  ret void
}

declare float @air.fast_fmax.f32(float, float)

!air.kernel = !{!0}
!0 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32)* @bypass_kern, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
"""


class TestMLXSeamsAndCanaries(unittest.TestCase):
    def test_wrap_mlx_fast_kernel_constant_and_scalar_promotions(self) -> None:
        # `0-D` scalar promotion (`scale`) omits `scale_shape`/`scale_strides`/`scale_ndim` even when referenced or `contiguous=False`.
        body = (
            "uint i = thread_index_in_threadgroup + threadgroup_position_in_grid.x * threads_per_threadgroup.x;\n"
            "out[i] = float16_t(float(u[i % u_shape[0]]) * float(scale));"
        )
        wrapped = wrap_mlx_fast_kernel(
            body,
            kernel_name="scaled_k",
            input_names=["u", "scale"],
            output_names=["out"],
            template_args={"T": "float16", "IDX_T": "int64", "FLAG": True, "MIN_I": -2147483648},
            output_dtypes={"out": "float16"},
            contiguous=False,
            constant_inputs=["u"],
            scalar_inputs=["scale"],
        )
        self.assertIn("using float16_t = half;", wrapped)
        self.assertIn("using IDX_T = int64_t;", wrapped)
        self.assertIn("constant constexpr int MIN_I = (-2147483647 - 1);", wrapped)
        self.assertIn("const constant half* u [[buffer(0)]]", wrapped)
        self.assertIn("constant const int* u_shape [[buffer(1)]]", wrapped)
        self.assertIn("constant const int64_t* u_strides [[buffer(2)]]", wrapped)
        self.assertIn("const constant float& scale [[buffer(3)]]", wrapped)
        self.assertNotIn("scale_shape", wrapped)
        self.assertNotIn("scale_strides", wrapped)
        self.assertNotIn("scale_ndim", wrapped)
        self.assertIn("device half* out [[buffer(4)]]", wrapped)
        self.assertIn("uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]", wrapped)

        with self.assertRaises(ValueError):
            wrap_mlx_fast_kernel(body, input_names=["u"], output_names=["out"], constant_inputs=["missing"])
        with self.assertRaises(ValueError):
            wrap_mlx_fast_kernel(
                body, input_names=["u"], output_names=["out"], constant_inputs=["u"], scalar_inputs=["u"]
            )
        with self.assertRaises(ValueError):
            wrap_mlx_fast_kernel(
                "[[kernel]] void already_standalone(device float* x [[buffer(0)]]) {}",
                input_names=["x"],
                output_names=["out"],
                constant_inputs=["x"],
            )
        with self.assertRaises(ValueError):
            wrap_mlx_fast_kernel(body, kernel_name="bad name", input_names=["u"], output_names=["out"])
        with self.assertRaises(ValueError):
            wrap_mlx_fast_kernel(body, input_names=["u"], output_names=["u"])
        with self.assertRaises(ValueError):
            wrap_mlx_fast_kernel(body, input_names=["u"], output_names=["out"], template_args={"X": float("nan")})

    def test_wrap_mlx_fast_kernel_independent_shape_strides_ndim_and_comment_hygiene(self) -> None:
        # `u_shape` inside a comment must NOT inject `u_shape` buffer bindings.
        comment_only = "// u_shape[0] is not used\nout[thread_position_in_grid.x] = u[thread_position_in_grid.x];"
        w1 = wrap_mlx_fast_kernel(comment_only, input_names=["u"], output_names=["out"])
        self.assertNotIn("u_shape [[buffer", w1)
        self.assertNotIn("u_strides [[buffer", w1)
        self.assertNotIn("u_ndim [[buffer", w1)

        # Independent binding: referencing `u_strides` + `u_ndim` binds ONLY `u_strides` and `u_ndim` (omitting `u_shape`)!
        with_ndim = "int nd = u_ndim;\nout[0] = (nd > 0) ? u[u_strides[0] * 0] : T(0);"
        w2 = wrap_mlx_fast_kernel(with_ndim, input_names=["u"], output_names=["out"])
        self.assertNotIn("u_shape [[buffer", w2)
        self.assertIn("constant const int64_t* u_strides [[buffer(1)]]", w2)
        self.assertIn("constant const int& u_ndim [[buffer(2)]]", w2)
        self.assertIn("device bfloat* out [[buffer(3)]]", w2)

    def test_synthetic_air_detects_overaligned_vec_cast_nan_swallow_and_resists_bypasses(self) -> None:
        bad_prof = parse_air_llvm_ir(OVERALIGNED_SYNTHETIC_IR)
        self.assertEqual(len(bad_prof.unaligned_vec_accesses), 1)
        self.assertEqual(bad_prof.unaligned_vec_accesses[0]["buffer"], "x")
        self.assertEqual(bad_prof.unaligned_vec_accesses[0]["required_align"], 16)
        self.assertEqual(bad_prof.unaligned_vec_accesses[0]["declared_elem_bytes"], 4)
        self.assertEqual(bad_prof.nan_swallow_ops, ["fmax"])

        bad_prof.eligible_for_ranking = True
        est = evaluate_kernel_cost(
            bad_prof,
            {"threads": [64, 1, 1], "grid": [16, 1, 1]},
            [{"N": 4096}],
            "m2_max_38c",
        )
        self.assertTrue(est.eligible_for_ranking)
        self.assertIn("OVERALIGNED_SLICE_VEC_CAST(x:align=16>elem=4B)", est.bottleneck_flags)
        self.assertIn("NAN_SWALLOW_INTRINSIC(fmax)", est.bottleneck_flags)

        good_prof = parse_air_llvm_ir(GUARDED_SYNTHETIC_IR)
        self.assertEqual(good_prof.unaligned_vec_accesses, [])
        self.assertEqual(good_prof.nan_swallow_ops, [])

        # Adversarial bypass IR:
        #  - `x` uses unguarded `ptrtoint -> add -> inttoptr`
        #  - `y` uses insufficient `(ptr & 3) == 0` guard + omitted `, align N`
        #  - `icmp ult %tid, 32640` integer compare + `shl 1; icmp ugt -16777216` on `%19`, while `fast_fmax` runs on unchecked `%20`!
        adv_prof = parse_air_llvm_ir(ADVERSARIAL_BYPASS_IR)
        flagged_bufs = sorted({u["buffer"] for u in adv_prof.unaligned_vec_accesses})
        self.assertEqual(flagged_bufs, ["x", "y"])
        self.assertEqual(adv_prof.nan_swallow_ops, ["fmax"])
        adv_est = evaluate_kernel_cost(
            adv_prof,
            {"threads": [64, 1, 1], "grid": [16, 1, 1]},
            [{"N": 4096}],
            "m2_max_38c",
        )
        self.assertIn("OVERALIGNED_SLICE_VEC_CAST(x:align=16>elem=4B)", adv_est.bottleneck_flags)
        self.assertIn("OVERALIGNED_SLICE_VEC_CAST(y:align=16>elem=4B)", adv_est.bottleneck_flags)

    def test_source_fallback_detects_overaligned_cast_and_nan_swallow(self) -> None:
        msl = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void k(device const bfloat16_t* x [[buffer(0)]], device float* y [[buffer(1)]], "
            "uint tid [[thread_position_in_grid]]) {\n"
            "  uint4 v = *reinterpret_cast<device const uint4*>(&x[tid * 8]);\n"
            "  y[tid] = metal::max(float(v.x), 0.0f);\n"
            "}\n"
        )
        fb = analyze_msl_source_fallback(msl, "k")
        self.assertEqual(len(fb.unaligned_vec_accesses), 1)
        self.assertEqual(fb.unaligned_vec_accesses[0]["buffer"], "x")
        self.assertEqual(fb.unaligned_vec_accesses[0]["declared_elem_bytes"], 2)
        self.assertEqual(fb.nan_swallow_ops, ["fmax"])

        # Per-buffer uintptr_t check: guarding `a` must NOT suppress an unguarded cast on `b`!
        partial_guard_msl = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void k(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], "
            "device float* y [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
            "  float va = ((uintptr_t(a) & 15u) == 0) ? (*(device const float4*)(a + tid * 4)).x : a[tid * 4];\n"
            "  float vb = (*(device const float4*)(b + tid * 4)).x;\n"
            "  y[tid] = va + vb;\n"
            "}\n"
        )
        fb_partial = analyze_msl_source_fallback(partial_guard_msl, "k")
        self.assertEqual([u["buffer"] for u in fb_partial.unaligned_vec_accesses], ["b"])

        safe_msl = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void k(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], "
            "uint tid [[thread_position_in_grid]]) {\n"
            "  float4 v = *reinterpret_cast<device const packed_float4*>(x + tid * 4);\n"
            "  y[tid] = metal::isnan(v.x) ? v.x : metal::max(v.x, 0.0f);\n"
            "}\n"
        )
        fb_safe = analyze_msl_source_fallback(safe_msl, "k")
        self.assertEqual(fb_safe.unaligned_vec_accesses, [])
        self.assertEqual(fb_safe.nan_swallow_ops, [])

    def test_parse_kernel_buffer_signature_const_variants_and_comments(self) -> None:
        msl = (
            "// kernel void fake(device float* bad [[buffer(0)]]) {}\n"
            "[[kernel]] [[max_total_threads_per_threadgroup(256)]] void real_k(\n"
            "    const\ndevice float* a [[buffer(0)]],\n"
            "    device packed_float4 const* b [[buffer(1)]],\n"
            "    device float* const out [[buffer(2)]],\n"
            "    constant uint& n [[buffer(3)]]\n"
            ") {}\n"
        )
        sig = parse_kernel_buffer_signature(msl, "real_k")
        self.assertEqual(len(sig), 4)
        self.assertFalse(sig[0]["writable"])
        self.assertFalse(sig[1]["writable"])
        self.assertEqual(sig[1]["type"], "packed_float4")
        # `device float* const out` has a const pointer to a WRITABLE `device float` pointee:
        self.assertTrue(sig[2]["writable"])
        self.assertFalse(sig[3]["writable"])
        self.assertEqual(sig[3]["kind"], "ref")

    def test_pick_allow_nonfinite_validation_and_cache_key_scoping(self) -> None:
        spec_base = {
            "id": "nf_test",
            "source": "kernel void k(device float* o [[buffer(0)]]) { o[0] = 1.0f; }",
            "variants": [{"label": "a", "function_name": "k"}, {"label": "b", "function_name": "k"}],
            "grid": [1, 1, 1],
            "threads": [32, 1, 1],
            "buffers": [{"binding_index": 0, "size_bytes": 128, "init": "zeros", "writable": True}],
            "check_buffer_index": 0,
            "check_elements": 32,
            "check_dtype": "f32",
        }
        ident = {"name": "M2 Max", "registry_id": "1"}
        k_default = pick_cache_key(spec_base, spec_base["source"], ident, spec_base["variants"])
        k_false = pick_cache_key({**spec_base, "allow_nonfinite": False}, spec_base["source"], ident, spec_base["variants"])
        k_true = pick_cache_key({**spec_base, "allow_nonfinite": True}, spec_base["source"], ident, spec_base["variants"])
        self.assertEqual(k_default, k_false)
        self.assertNotEqual(k_default, k_true)

        p_default = pick_payload(spec_base, spec_base["source"], spec_base["variants"], 3, 5, 2)
        p_true = pick_payload({**spec_base, "allow_nonfinite": True}, spec_base["source"], spec_base["variants"], 3, 5, 2)
        self.assertNotIn("allow_nonfinite", p_default)
        self.assertIs(p_true.get("allow_nonfinite"), True)
        with self.assertRaises(ValueError):
            pick_payload({**spec_base, "allow_nonfinite": "yes"}, spec_base["source"], spec_base["variants"], 3, 5, 2)

    def test_diff_tester_canary_generation_and_forensics_classification(self) -> None:
        msl = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Params { uint N; };\n"
            "kernel void relu_k(\n"
            "    device const bfloat16_t* u [[buffer(0)]],\n"
            "    device bfloat16_t* out [[buffer(1)]],\n"
            "    constant Params& p [[buffer(2)]],\n"
            "    uint tid [[thread_position_in_grid]]\n"
            ") { if (tid < p.N) out[tid] = u[tid]; }\n"
        )
        captured_payloads: list[dict] = []

        def fake_probe(payload, hosts):
            captured_payloads.append(payload)
            is_nf = bool(payload.get("allow_nonfinite"))
            is_unaligned = any(b.get("byte_offset", 0) > 0 for b in payload["buffers"])
            if is_unaligned and payload["check_elements"] == 33:
                return {
                    "ok": True,
                    "results": [
                        {"label": "baseline", "ok": True, "parity_ok": True},
                        {
                            "label": "cand",
                            "ok": True,
                            "parity_ok": False,
                            "mismatch_count": 4,
                            "oob_write_count": 0,
                            "total_checked_elems": payload["check_elements"],
                            "first_mismatches": [
                                {"flat_idx": 32, "cand_val": -12.0, "ref_val": 0.125, "kind": "value_mismatch"}
                            ],
                        },
                    ],
                }, "local"
            if is_nf:
                return {
                    "ok": True,
                    "results": [
                        {"label": "baseline", "ok": True, "parity_ok": True},
                        {
                            "label": "cand",
                            "ok": True,
                            "parity_ok": False,
                            "mismatch_count": 1,
                            "nan_count": 0,
                            "total_checked_elems": payload["check_elements"],
                            "first_mismatches": [
                                {
                                    "flat_idx": 0,
                                    "cand_val": 0.0,
                                    "ref_val": None,
                                    "ref_nonfinite": "NaN",
                                    "kind": "value_mismatch",
                                }
                            ],
                        },
                    ],
                }, "local"
            return {
                "ok": True,
                "results": [
                    {"label": "baseline", "ok": True, "parity_ok": True},
                    {"label": "cand", "ok": True, "parity_ok": True},
                ],
            }, "local"

        # 1. Default flags off -> no extra non-finite or unaligned payloads emitted
        with patch("metal_xray.diff_tester._execute_probe_any_worker", side_effect=fake_probe):
            v_default = run_differential_micro_fuzz(
                msl,
                {"threads": [32, 1, 1], "grid": ["ceil_div(N, 32)", 1, 1]},
                [{"label": "cand", "code": msl, "dispatch": {"threads": [32, 1, 1], "grid": ["ceil_div(N, 32)", 1, 1]}}],
                function_name="relu_k",
                params_abi=[{"name": "N", "metal_type": "uint"}],
                dims=[],
                sample_workload={"N": 64},
                output_elements="N",
                buffer_elements={0: "N"},
            )
        self.assertTrue(v_default.ok and v_default.parity_passed)
        self.assertEqual(len(captured_payloads), 1)
        self.assertNotIn("allow_nonfinite", captured_payloads[0])
        self.assertTrue(all("byte_offset" not in b for b in captured_payloads[0]["buffers"]))

        # 2. `check_unaligned_slices=True` -> tests BOTH aligned non-empty shape AND odd-tail shape (`N=33`) at `+2 B`!
        captured_payloads.clear()
        with patch("metal_xray.diff_tester._execute_probe_any_worker", side_effect=fake_probe):
            v_unaligned = run_differential_micro_fuzz(
                msl,
                {"threads": [32, 1, 1], "grid": ["ceil_div(N, 32)", 1, 1]},
                [{"label": "cand", "code": msl, "dispatch": {"threads": [32, 1, 1], "grid": ["ceil_div(N, 32)", 1, 1]}}],
                function_name="relu_k",
                params_abi=[{"name": "N", "metal_type": "uint"}],
                dims=["N"],
                sample_workload={"N": 64},
                output_elements="N",
                buffer_elements={0: "N"},
                check_unaligned_slices=True,
            )
        self.assertTrue(v_unaligned.ok)
        self.assertFalse(v_unaligned.parity_passed)
        self.assertEqual(v_unaligned.bug_category, "UNALIGNED_SLICE_OFFSET_BUG")
        unaligned_runs = [p for p in captured_payloads if any(b.get("byte_offset", 0) > 0 for b in p["buffers"])]
        self.assertEqual([p["check_elements"] for p in unaligned_runs], [64, 33])
        unaligned_bufs = {b["binding_index"]: b for b in unaligned_runs[0]["buffers"]}
        self.assertEqual(unaligned_bufs[0].get("byte_offset"), 2)
        self.assertEqual(unaligned_bufs[1].get("byte_offset"), 2)
        self.assertNotIn("byte_offset", unaligned_bufs[2])

        # 3. `check_nonfinite=True` with `sample_workload={"N": 0}` + `representative_cases=[{"N": 16}]`
        #    automatically selects the non-empty `N=16` shape for non-finite injection!
        captured_payloads.clear()
        with patch("metal_xray.diff_tester._execute_probe_any_worker", side_effect=fake_probe):
            v_nf = run_differential_micro_fuzz(
                msl,
                {"threads": [32, 1, 1], "grid": ["max(1, ceil_div(N, 32))", 1, 1]},
                [{"label": "cand", "code": msl, "dispatch": {"threads": [32, 1, 1], "grid": ["max(1, ceil_div(N, 32))", 1, 1]}}],
                function_name="relu_k",
                params_abi=[{"name": "N", "metal_type": "uint"}],
                dims=[],
                sample_workload={"N": 0},
                representative_cases=[{"N": 16}],
                output_elements="N",
                buffer_elements={0: "N"},
                check_nonfinite=True,
            )
        self.assertTrue(v_nf.ok)
        self.assertFalse(v_nf.parity_passed)
        self.assertEqual(v_nf.bug_category, "NONFINITE_PROPAGATION_BUG")
        self.assertIn("got 0.0 vs ref NaN", v_nf.diagnostic_summary)
        nf_runs = [p for p in captured_payloads if p.get("allow_nonfinite")]
        self.assertEqual(len(nf_runs), 2)
        self.assertEqual(nf_runs[0]["check_elements"], 16)
        self.assertEqual(nf_runs[0]["buffers"][0]["init"], "bf16_nonfinite")
        self.assertEqual(nf_runs[1]["buffers"][0]["init"], "bf16_neg_inf")

    def test_live_xcrun_mlx_seam_audit_catches_all_three_failures_and_passes_fixed_kernel(self) -> None:
        if not _has_local_xcrun_metal():
            self.skipTest("Apple xcrun metal toolchain required")

        fragile_body = (
            "uint idx = thread_position_in_grid.x;\n"
            "uint4 raw = *reinterpret_cast<device const uint4*>(u + idx * 8);\n"
            "bfloat2 pair = as_type<bfloat2>(raw.x);\n"
            "float v = float(pair.x);\n"
            "float safe = (v != v) ? v : metal::max(v, 0.0f);\n"
            "out[idx] = bfloat(safe);\n"
        )
        audit_bad = audit_mlx_fast_kernel_seams(
            fragile_body,
            input_names=["u"],
            output_names=["out"],
            template_args={"T": "bfloat16"},
            allow_remote=False,
        )
        self.assertTrue(audit_bad["ok"] and audit_bad["available"])
        self.assertTrue(audit_bad["baseline_ok"])
        self.assertFalse(audit_bad["all_seams_safe"])
        self.assertFalse(audit_bad["inputs"]["u"]["constant_ptr_ok"])
        self.assertFalse(audit_bad["inputs"]["u"]["scalar_ref_ok"])
        self.assertEqual(len(audit_bad["unaligned_vec_accesses"]), 1)
        self.assertEqual(audit_bad["nan_swallow_ops"], ["fmax"])

        # Hardened MLX kernel using `-D` macro + overloaded `packed_float2` / `0-D` scalar helpers + `metal::isnan(v)`:
        hardened_header = (
            "inline float2 load_pair(device const float* p, uint i) { return float2(*(device const packed_float2*)(p + i * 2)); }\n"
            "inline float2 load_pair(const constant float* p, uint i) { return float2(*(const constant packed_float2*)(p + i * 2)); }\n"
            "inline float2 load_pair(const constant float& v, uint) { return float2(v, v); }\n"
        )
        hardened_body = (
            "uint idx = thread_position_in_grid.x;\n"
            "float2 pr = load_pair(u, idx);\n"
            "float v = (pr.x + pr.y) * float(SCALE_FACTOR);\n"
            "out[idx] = metal::isnan(v) ? v : metal::max(v, 0.0f);\n"
        )
        audit_good = audit_mlx_fast_kernel_seams(
            hardened_body,
            input_names=["u"],
            output_names=["out"],
            template_args={"T": "float32"},
            header_source=hardened_header,
            defines=["SCALE_FACTOR=2"],
            allow_remote=False,
        )
        self.assertTrue(audit_good["ok"] and audit_good["available"], audit_good)
        self.assertTrue(audit_good["baseline_ok"])
        self.assertTrue(audit_good["all_seams_safe"], audit_good)
        self.assertTrue(audit_good["inputs"]["u"]["constant_ptr_ok"])
        self.assertTrue(audit_good["inputs"]["u"]["scalar_ref_ok"])
        self.assertEqual(audit_good["unaligned_vec_accesses"], [])
        self.assertEqual(audit_good["nan_swallow_ops"], [])

        # CLI `analyze --mlx-audit` exits 2 on fragile snippet (including `--format markdown`),
        # rejects standalone MSL with `--mlx-audit`, and exits 0 on hardened snippet with `-D SCALE_FACTOR=2`!
        # The default chip needs `-std=metal4.0`, which Xcode 16 lacks; this one uses the version probed above.
        chip = ["--chip", "m2_max_38c"]
        self.assertEqual(resolve_chip_profile(chip[1]).metal_std, "metal3.1")
        with tempfile.TemporaryDirectory() as td:
            bad_p = Path(td) / "bad_mlx.metal"
            bad_p.write_text(fragile_body, encoding="utf-8")
            good_p = Path(td) / "good_mlx.metal"
            good_p.write_text(hardened_body, encoding="utf-8")
            hdr_p = Path(td) / "hdr.h"
            hdr_p.write_text(hardened_header, encoding="utf-8")
            standalone_p = Path(td) / "standalone.metal"
            standalone_p.write_text("kernel void s(device float* o [[buffer(0)]]) { o[0] = 1.0f; }\n", encoding="utf-8")

            out_b, err_b = StringIO(), StringIO()
            with redirect_stdout(out_b), redirect_stderr(err_b):
                rc_bad = metal_cli_main([
                    "analyze", *chip, str(bad_p), "--mlx-inputs", "u", "--mlx-outputs", "out",
                    "--mlx-template-args", '{"T":"bfloat16"}', "--mlx-audit", "--offline", "--summary",
                ])
            self.assertEqual(rc_bad, 2)
            rep_bad = json.loads(out_b.getvalue())
            self.assertTrue(rep_bad["mlx_seam_audit"]["baseline_ok"], rep_bad)  # unsafe, not merely uncompiled
            self.assertFalse(rep_bad["mlx_seam_audit"]["all_seams_safe"])

            out_md, err_md = StringIO(), StringIO()
            with redirect_stdout(out_md), redirect_stderr(err_md):
                rc_md = metal_cli_main([
                    "analyze", *chip, str(bad_p), "--mlx-inputs", "u", "--mlx-outputs", "out",
                    "--mlx-template-args", '{"T":"bfloat16"}', "--mlx-audit", "--offline", "--format", "markdown",
                ])
            self.assertEqual(rc_md, 2)
            self.assertIn("#### MLX Seam Audit", out_md.getvalue())
            self.assertIn("Status: `UNSAFE`", out_md.getvalue())

            out_st, err_st = StringIO(), StringIO()
            with redirect_stdout(out_st), redirect_stderr(err_st):
                rc_st = metal_cli_main([
                    "analyze", *chip, str(standalone_p), "--mlx-outputs", "o", "--mlx-audit", "--offline",
                ])
            self.assertEqual(rc_st, 2)
            self.assertIn("headerless MLX body", err_st.getvalue())

            out_g, err_g = StringIO(), StringIO()
            with redirect_stdout(out_g), redirect_stderr(err_g):
                rc_good = metal_cli_main([
                    "analyze", *chip, str(good_p), "--mlx-inputs", "u", "--mlx-outputs", "out",
                    "--mlx-template-args", '{"T":"float32"}', "--mlx-header", str(hdr_p),
                    "-D", "SCALE_FACTOR=2", "--mlx-audit", "--offline", "--summary",
                ])
            self.assertEqual(rc_good, 0, err_g.getvalue() or out_g.getvalue())
            rep_good = json.loads(out_g.getvalue())
            self.assertTrue(rep_good["mlx_seam_audit"]["all_seams_safe"])

    def test_native_runner_uses_unaligned_safe_memcpy_and_compiles_cleanly(self) -> None:
        runner_mm = Path(__file__).resolve().parents[1] / "src" / "metal_xray" / "native" / "metal_runner.mm"
        mm_text = runner_mm.read_text(encoding="utf-8")
        # Ensure host C++ UB typed pointer casts `(float*)ptr`, `(uint16_t*)ptr`, `(uint32_t*)ptr` are absent:
        self.assertNotIn("(float*)ptr", mm_text)
        self.assertNotIn("(uint16_t*)ptr", mm_text)
        self.assertNotIn("(uint32_t*)ptr", mm_text)
        self.assertIn("store_f32_unaligned", mm_text)
        self.assertIn("store_u16_unaligned", mm_text)

        if platform.system() != "Darwin" or shutil.which("xcrun") is None:
            self.skipTest("macOS clang++ required")
        # Compile-only check (`0` GPU dispatches so running training jobs are never contended).
        from metal_xray.autotuner import build_local_runner_binary

        with tempfile.TemporaryDirectory(prefix="metal-xray-compile-check-") as td:
            bin_path = build_local_runner_binary(Path(td) / "metal_runner_bin")
            self.assertTrue(bin_path.is_file())


if __name__ == "__main__":
    unittest.main()
