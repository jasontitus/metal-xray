#!/usr/bin/env python3
"""Live end-to-end hardware verification of `metal-xray` v0.2 `diff_tester` & multi-silicon dispatch emission.

Tests on real Apple Silicon workers (`m1-mini.local` Apple M1 + `m4-mini.local` Apple M4 Pro):
  1. Deliberate odd-tail boundary bug -> verifies `TAIL_BOUNDS_MASK_BUG` + `unwritten_poison_tail` index detection in <100 ms.
  2. Deliberate `(tid < NSG)` cross-SIMD bug -> verifies `CROSS_SIMD_REDUCTION_BUG` detection.
  3. Multi-variant `#define` specialization sweep -> verifies parity across aligned + odd shapes, live ABBA speedup on M1 & M4 Pro,
     and emits Zig (`mlx-serve`) + Python (`mlx`) per-chip dispatch switch tables.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metal_xray import emit_multi_silicon_dispatch_table, run_differential_micro_fuzz  # noqa: E402

BASELINE_RMS = r"""
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint M;
    uint N;
    float eps;
};

kernel void rms_row(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.M) return;
    float ss = 0.0f;
    for (uint j = 0; j < p.N; ++j) {
        float v = x[gid * p.N + j];
        ss += v * v;
    }
    float inv = rsqrt(ss / float(p.N) + p.eps);
    for (uint j = 0; j < p.N; ++j) {
        y[gid * p.N + j] = x[gid * p.N + j] * inv * w[j];
    }
}
"""

# Bug 1: Vectorized `float4` loop `j + 3 < p.N` that forgets to handle `N % 4 != 0` tail elements!
BUGGY_ODD_TAIL_RMS = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct Params {
    uint M;
    uint N;
    float eps;
};

kernel void rms_row(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (tgid >= p.M) return;
    float ss = 0.0f;
    for (uint j = tid; j < p.N; j += 32) {
        float v = x[tgid * p.N + j];
        ss += v * v;
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(p.N) + p.eps);
    // Deliberate odd-tail bug: only writes multiples of 4 (`vec_n = p.N / 4`)!
    uint vec_n = p.N / 4;
    for (uint v = tid; v < vec_n; v += 32) {
        uint j = v * 4;
        for (uint c = 0; c < 4; ++c) {
            y[tgid * p.N + j + c] = x[tgid * p.N + j + c] * inv * w[j + c];
        }
    }
}
"""

# Bug 2: Classic `(tid < 4)` instead of `(lane < 4)` cross-SIMD bug (`sg >= 1` gets `inv = rsqrt(eps)` or `0.0f`)!
BUGGY_CROSS_SIMD_RMS = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct Params {
    uint M;
    uint N;
    float eps;
};

kernel void rms_row(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (tgid >= p.M) return;
    threadgroup float red[4];
    float ss = 0.0f;
    for (uint j = tid; j < p.N; j += 128) {
        float v = x[tgid * p.N + j];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Deliberate bug: `tid < 4` is only true in sg == 0, so sg 1..3 get total_ss = 0.0f!
    float total_ss = simd_sum(tid < 4 ? red[lane] : 0.0f);
    float inv = (sg == 0) ? rsqrt(total_ss / float(p.N) + p.eps) : 0.0f;
    for (uint j = tid; j < p.N; j += 128) {
        y[tgid * p.N + j] = x[tgid * p.N + j] * inv * w[j];
    }
}
"""

# Clean parameterized SIMD RMSNorm with `#ifndef XRAY_TG`
PARAM_CLEAN_RMS = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#ifndef XRAY_TG
#define XRAY_TG 128
#endif

struct Params {
    uint M;
    uint N;
    float eps;
};

kernel void rms_row(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (tgid >= p.M) return;
    constexpr uint NSG = XRAY_TG / 32;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint j = tid; j < p.N; j += XRAY_TG) {
        float v = x[tgid * p.N + j];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (NSG > 1) {
        if (lane == 0) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = simd_sum(lane < NSG ? red[lane] : 0.0f);
    }
    float inv = rsqrt(ss / float(p.N) + p.eps);
    for (uint j = tid; j < p.N; j += XRAY_TG) {
        y[tgid * p.N + j] = x[tgid * p.N + j] * inv * w[j];
    }
}
"""


def main() -> int:
    abi = [
        {"name": "M", "metal_type": "uint"},
        {"name": "N", "metal_type": "uint"},
        {"name": "eps", "metal_type": "float"},
    ]
    base_disp = {"threads": [32, 1, 1], "grid": ["ceil_div(M, 32)", 1, 1]}

    t0 = time.perf_counter()
    v_tail = run_differential_micro_fuzz(
        BASELINE_RMS,
        base_disp,
        [{"label": "buggy_tail", "code": BUGGY_ODD_TAIL_RMS, "dispatch": {"threads": [32, 1, 1], "grid": ["M", 1, 1]}}],
        function_name="rms_row",
        params_abi=abi,
        dims=["M", "N"],
        output_elements="M*N",
        buffer_elements={0: "M*N", 1: "N"},
        sample_workload={"M": 16, "N": 64, "eps": 1e-5},
    )
    dt_tail_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[Case 1: Odd-Tail Bug ({dt_tail_ms:.1f} ms)] category={v_tail.bug_category} | aligned_ok={v_tail.aligned_ok} | odd_ok={v_tail.odd_ok}")
    print(f"  diag: {v_tail.diagnostic_summary}")
    assert not v_tail.parity_passed and v_tail.bug_category == "TAIL_BOUNDS_MASK_BUG", v_tail

    t1 = time.perf_counter()
    v_simd = run_differential_micro_fuzz(
        BASELINE_RMS,
        base_disp,
        [{"label": "buggy_simd", "code": BUGGY_CROSS_SIMD_RMS, "dispatch": {"threads": [128, 1, 1], "grid": ["M", 1, 1]}}],
        function_name="rms_row",
        params_abi=abi,
        dims=["M", "N"],
        sample_workload={"M": 1, "N": 128, "eps": 1e-5},
        output_elements="M*N",
        buffer_elements={0: "M*N", 1: "N"},
    )
    dt_simd_ms = (time.perf_counter() - t1) * 1000.0
    print(f"[Case 2: Cross-SIMD Bug ({dt_simd_ms:.1f} ms)] category={v_simd.bug_category}")
    print(f"  diag: {v_simd.diagnostic_summary}")
    assert not v_simd.parity_passed and v_simd.bug_category == "CROSS_SIMD_REDUCTION_BUG", v_simd

    variants = [
        {"label": f"tg_{tg}", "code": f"#define XRAY_TG {tg}\n" + PARAM_CLEAN_RMS, "dispatch": {"threads": [tg, 1, 1], "grid": ["M", 1, 1]}}
        for tg in (32, 64, 128, 256)
    ]
    v_clean = run_differential_micro_fuzz(
        BASELINE_RMS,
        base_disp,
        variants,
        function_name="rms_row",
        params_abi=abi,
        dims=["M", "N"],
        output_elements="M*N",
        buffer_elements={0: "M*N", 1: "N"},
        sample_workload={"M": 16, "N": 64, "eps": 1e-5},
        representative_cases=[
            {"M": 1, "N": 128, "eps": 1e-5},
            {"M": 5, "N": 37, "eps": 1e-5},
            {"M": 8, "N": 64, "eps": 1e-5},
        ],
        work_contract={
            "work": {"fixed": True, "operations": "M*N", "bytes": "4*M*N"},
            "execution": {"idempotent": True, "reset": "before_sample"},
        },
    )
    print(f"[Case 3: Multi-Specialization Sweep] parity_passed={v_clean.parity_passed} | winner={v_clean.winning_variant_label}")
    print("  per_host_winners:", json.dumps(v_clean.per_host_winners, indent=2))
    assert v_clean.parity_passed, v_clean

    chip_map = {}
    if "m1-mini.local" in v_clean.per_host_winners:
        w = v_clean.per_host_winners["m1-mini.local"]["best_variant"]
        tg_n = int(w.split("_")[1])
        chip_map["m1_mini_8c"] = {"label": w, "threads": [tg_n, 1, 1], "grid": ["M", 1, 1]}
    if "m4-mini.local" in v_clean.per_host_winners:
        w = v_clean.per_host_winners["m4-mini.local"]["best_variant"]
        tg_n = int(w.split("_")[1])
        chip_map["m4_pro_14c"] = {"label": w, "threads": [tg_n, 1, 1], "grid": ["M", 1, 1]}

    tables = emit_multi_silicon_dispatch_table("rms_row", chip_map)
    print("\n--- Emitted Zig Dispatch Table ---\n" + tables["zig"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
