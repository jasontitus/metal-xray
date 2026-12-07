#!/usr/bin/env python3
"""End-to-End Verification Suite (`Gates 1, 2, and 3`) for `tools.metal_xray`.

Strict anti-confound / post-adversarial design:
  - Gate 1 (Blind Cost-Model Ranking): Splits same-host `correct-fast` vs `correct-slow` LLM kernel pairs
    deterministically by `sha256(task_id)` into `calibration (20%)` and `blind_test (80%)`. Compares
    `Metal X-Ray` (compiled AIR LLVM-IR + 3-regime AGX cost model) head-to-head against:
      (a) `Dispatch-Only` heuristic, and
      (b) `Source-Regex` heuristic (`metal_profile_digest.py` signals without AIR or tile-reuse math).
    Also verifies MLX `fast::metal_kernel` ingestion on real `mlx-serve` Inkling-2 `.metal` files.
  - Gate 2 (Per-Silicon Specialization + Lock-Safe Hardware Reflection & ABBA Timing):
    Verifies CPU-only `MTLComputePipelineState` hardware register-cliff reflection on local `Apple M5 Max`,
    demonstrates per-chip (`Apple7` M1/Ultra vs `Apple9` M4 Pro vs `Apple10` M5 Max) specialization shifts,
    and executes live symmetric ABBA Function-Constant sweeps on all currently unlocked Apple Silicon GPUs.
  - Gate 3 (Blind Subgraph Fusion Rediscovery + Negative Traps + Live Multi-Dispatch Subgraph Timing):
    Evaluates 8 subgraphs (4 Inkling-2 subgraphs modeled strictly with generic operator types + 4 external
    LLM / negative-trap subgraphs) across `S=1` decode and `S=512` prefill, plus runs live hardware
    3-dispatch unfused vs 1-dispatch fused ABBA timing with snapshot-verified numerical parity.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import os
REPO_ROOT = Path(os.environ.get("INKLING_REPO", Path(__file__).resolve().parents[3] / "inkling-adaptive-loop"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from metal_xray import (  # noqa: E402
    OpNode,
    SubgraphDAG,
    TensorEdge,
    analyze_msl_source_fallback,
    check_remote_worker_status,
    compile_msl_batch_to_air,
    eval_grid_dim,
    evaluate_kernel_cost,
    local_gpu_lock_is_free,
    parse_air_llvm_ir,
    plan_subgraph_fusion,
    rank_specializations_analytical,
    reflect_pso_local,
    render_fusion_blueprint,
    render_synthesis_dossier,
    resolve_chip_profile,
    run_probe_local,
    run_probe_on_remote_mac,
    wrap_mlx_fast_kernel,
)


def _is_blind_test_task(task_id: str) -> bool:
    """Deterministic 80% blind-test / 20% calibration split keyed strictly on `task_id`."""
    bucket = int(hashlib.sha256(f"xray_gate1:{task_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    return bucket >= 20


# ---------------------------------------------------------------------------
# Baseline Comparators for Gate 1 (`P2.1` Non-Strawman Baselines)
# ---------------------------------------------------------------------------

_REGEX_VEC = re.compile(r"\b(?:float|half|bfloat|uint|int)[48]\b|\b(?:uchar16|ushort8|ulong2|ulong4)\b")
_REGEX_SIMD = re.compile(r"\bsimd_(?:sum|max|min|shuffle|shuffle_down|shuffle_xor|broadcast|prefix)\w*\b")
_REGEX_MMA = re.compile(r"\bsimdgroup_(?:matrix|float8x8|half8x8|bfloat8x8|multiply_accumulate)\w*\b|\bcooperative_tensor\b")
_REGEX_TG = re.compile(r"\bthreadgroup\s+\w+\s+\w+\s*\[(\d+)\]")


def _score_dispatch_only(disp: dict[str, Any], workloads: list[dict[str, int]], gpu_cores: int) -> float:
    """Higher score = predicted faster using ONLY dispatch grid & threadgroup dimensions."""
    t = [max(1, int(x)) for x in (disp.get("threads") or [32, 1, 1])] + [1, 1, 1]
    t_prod = t[0] * t[1] * t[2]
    wls = workloads or [{"M": 64, "N": 1024, "K": 1024}]
    score = 0.0
    for wl in wls:
        g = [eval_grid_dim(e, wl) for e in (disp.get("grid") or [1, 1, 1])] + [1, 1, 1]
        tgs = g[0] * g[1] * g[2]
        fill = min(4.0, tgs / float(max(1, gpu_cores)))
        simd_ok = 1.0 if (t_prod % 32 == 0 and 64 <= t_prod <= 512) else 0.65
        score += fill * simd_ok
    return score / len(wls)


def _score_regex_heuristic(code: str, disp: dict[str, Any], workloads: list[dict[str, int]], gpu_cores: int) -> float:
    """Higher score = predicted faster using regex signals (`metal_profile_digest.py` feature set)."""
    base = _score_dispatch_only(disp, workloads, gpu_cores)
    has_vec = 1.0 if _REGEX_VEC.search(code) else 0.0
    n_simd = min(4, len(_REGEX_SIMD.findall(code))) * 0.35
    has_mma = 2.0 if _REGEX_MMA.search(code) else 0.0
    bank_pen = 0.0
    for m in _REGEX_TG.finditer(code):
        cnt = int(m.group(1))
        if cnt >= 256 and (cnt & (cnt - 1)) == 0:
            bank_pen = 0.6
    return base + has_vec + n_simd + has_mma - bank_pen


# ---------------------------------------------------------------------------
# Gate 1: Blind Same-Host Speed-Contrast Ranking + `mlx-serve` Kernel X-Ray
# ---------------------------------------------------------------------------

def run_gate1_verification(*, allow_remote_air: bool = True) -> dict[str, Any]:
    tasks_by_id: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob(str(REPO_ROOT / "runs/metal-kernel-data-export/data/tasks/train-*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    tasks_by_id[t["task_id"]] = t

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(glob.glob(str(REPO_ROOT / "runs/metal-kernel-data-export/data/candidates/train-*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("outcome_status") != "correct" or r.get("measured_speedup") is None:
                    continue
                host = r.get("scored_on_host")
                if not host:
                    continue
                pt = r.get("parsed_target") or {}
                code, disp = pt.get("code"), pt.get("dispatch")
                if code and disp and r["task_id"] in tasks_by_id:
                    grouped[(r["task_id"], host)].append(
                        {
                            "record_id": r["record_id"],
                            "speedup": float(r["measured_speedup"]),
                            "code": code,
                            "dispatch": disp,
                        }
                    )

    # Build strict same-host `(fast_cand, slow_cand)` pairs (`speedup_fast / speedup_slow >= 1.25`)
    pairs: list[dict[str, Any]] = []
    unique_kernels: dict[str, tuple[str, str]] = {}

    for (tid, host), cands in sorted(grouped.items()):
        cands_sorted = sorted(cands, key=lambda x: x["speedup"])
        slow = cands_sorted[0]
        fast = cands_sorted[-1]
        ratio = fast["speedup"] / max(1e-4, slow["speedup"])
        if ratio < 1.25 or fast["code"].strip() == slow["code"].strip():
            continue
        chip = resolve_chip_profile(host)
        k_fast = hashlib.sha256((chip.metal_std + "\0" + fast["code"]).encode("utf-8")).hexdigest()
        k_slow = hashlib.sha256((chip.metal_std + "\0" + slow["code"]).encode("utf-8")).hexdigest()
        unique_kernels[k_fast] = (fast["code"], chip.metal_std)
        unique_kernels[k_slow] = (slow["code"], chip.metal_std)
        pairs.append(
            {
                "task_id": tid,
                "host": host,
                "chip_id": chip.chip_id,
                "is_blind_test": _is_blind_test_task(tid),
                "fast_speedup": fast["speedup"],
                "slow_speedup": slow["speedup"],
                "ratio": ratio,
                "fast": fast,
                "slow": slow,
                "k_fast": k_fast,
                "k_slow": k_slow,
            }
        )

    # Batch-compile all unique candidate kernels to AIR once
    uk_keys = list(unique_kernels.keys())
    uk_inputs = [unique_kernels[k] for k in uk_keys]
    compiled_list = compile_msl_batch_to_air(uk_inputs, allow_remote=allow_remote_air)
    ir_map = dict(zip(uk_keys, compiled_list))
    air_compile_hits = sum(1 for ir, _, _ in compiled_list if ir is not None)

    metrics = {
        "calib": {"n": 0, "dispatch": 0, "regex": 0, "xray": 0},
        "blind_all_1_25x": {"n": 0, "dispatch": 0, "regex": 0, "xray": 0},
        "blind_1_5x": {"n": 0, "dispatch": 0, "regex": 0, "xray": 0},
        "blind_2_0x": {"n": 0, "dispatch": 0, "regex": 0, "xray": 0},
    }
    by_chip_blind: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "xray": 0, "regex": 0})
    misranked_examples: list[dict[str, Any]] = []

    for pr in pairs:
        task = tasks_by_id[pr["task_id"]]
        wls = task.get("workloads") or [{"M": 64, "N": 1024, "K": 1024}]
        fam = task.get("family") or ""
        fn_name = task.get("function_name")
        chip = resolve_chip_profile(pr["host"])

        # 1. Dispatch-only baseline
        d_fast = _score_dispatch_only(pr["fast"]["dispatch"], wls, chip.gpu_cores)
        d_slow = _score_dispatch_only(pr["slow"]["dispatch"], wls, chip.gpu_cores)
        disp_win = d_fast > d_slow

        # 2. Source-regex baseline
        r_fast = _score_regex_heuristic(pr["fast"]["code"], pr["fast"]["dispatch"], wls, chip.gpu_cores)
        r_slow = _score_regex_heuristic(pr["slow"]["code"], pr["slow"]["dispatch"], wls, chip.gpu_cores)
        regex_win = r_fast > r_slow

        # 3. Metal X-Ray (AIR + 3-Regime AGX Cost Model)
        ir_f, back_f, _ = ir_map[pr["k_fast"]]
        ir_s, back_s, _ = ir_map[pr["k_slow"]]
        air_f = (
            parse_air_llvm_ir(ir_f, function_name=fn_name, backend_tag=back_f, metal_std=chip.metal_std, original_msl=pr["fast"]["code"])
            if ir_f else analyze_msl_source_fallback(pr["fast"]["code"], fn_name or "fast")
        )
        air_s = (
            parse_air_llvm_ir(ir_s, function_name=fn_name, backend_tag=back_s, metal_std=chip.metal_std, original_msl=pr["slow"]["code"])
            if ir_s else analyze_msl_source_fallback(pr["slow"]["code"], fn_name or "slow")
        )
        est_f = evaluate_kernel_cost(air_f, pr["fast"]["dispatch"], wls, chip, family=fam)
        est_s = evaluate_kernel_cost(air_s, pr["slow"]["dispatch"], wls, chip, family=fam)
        xray_win = est_f.geomean_est_us < est_s.geomean_est_us

        buckets = ["calib"] if not pr["is_blind_test"] else ["blind_all_1_25x"]
        if pr["is_blind_test"] and pr["ratio"] >= 1.5:
            buckets.append("blind_1_5x")
        if pr["is_blind_test"] and pr["ratio"] >= 2.0:
            buckets.append("blind_2_0x")

        for b in buckets:
            metrics[b]["n"] += 1
            metrics[b]["dispatch"] += int(disp_win)
            metrics[b]["regex"] += int(regex_win)
            metrics[b]["xray"] += int(xray_win)

        if pr["is_blind_test"]:
            by_chip_blind[chip.chip_id]["n"] += 1
            by_chip_blind[chip.chip_id]["xray"] += int(xray_win)
            by_chip_blind[chip.chip_id]["regex"] += int(regex_win)
            if not xray_win and len(misranked_examples) < 5:
                misranked_examples.append(
                    {
                        "task_id": pr["task_id"],
                        "family": fam,
                        "chip_id": chip.chip_id,
                        "measured_fast_vs_slow": f"{pr['fast_speedup']:.2f}x vs {pr['slow_speedup']:.2f}x ({pr['ratio']:.2f}x)",
                        "est_fast_vs_slow_us": f"{est_f.geomean_est_us:.1f}us vs {est_s.geomean_est_us:.1f}us",
                        "fast_flags": est_f.bottleneck_flags,
                        "slow_flags": est_s.bottleneck_flags,
                    }
                )

    # Verify MLX `fast::metal_kernel` wrapper on real `mlx-serve` Inkling-2 kernels
    mlx_kernels_checked: list[dict[str, Any]] = []
    norm_src = (REPO_ROOT / "mlx-serve/src/plugins/inkling2/kernels/norm.metal").read_text(encoding="utf-8")
    wrapped_norm = wrap_mlx_fast_kernel(
        norm_src,
        kernel_name="msv_inkling2_norm",
        input_names=["Y", "NW0", "NW1", "NW2", "RT", "PR"],
        output_names=["X", "SCORES"],
        template_args={"T": "bfloat16", "TG": 256, "D": 2048, "J": 1, "E": 32},
    )
    norm_ir, norm_back, norm_err = compile_msl_batch_to_air([(wrapped_norm, "metal3.1")], allow_remote=allow_remote_air)[0]
    norm_air = (
        parse_air_llvm_ir(norm_ir, function_name="msv_inkling2_norm", backend_tag=norm_back, original_msl=wrapped_norm)
        if norm_ir else analyze_msl_source_fallback(wrapped_norm, "msv_inkling2_norm")
    )
    mlx_kernels_checked.append(
        {
            "kernel": "mlx-serve/inkling2/norm.metal",
            "compiled_to_air": norm_ir is not None,
            "backend": norm_back,
            "error": norm_err,
            "num_loops": norm_air.num_loops,
            "simd_collectives": norm_air.simd_collectives,
            "barriers_total": norm_air.barriers_total,
            "static_tg_bytes": norm_air.static_tg_bytes,
            "est_live_regs_32b": norm_air.est_live_regs_32b,
        }
    )

    def _fmt_bucket(d: dict[str, int]) -> dict[str, Any]:
        n = max(1, d["n"])
        return {
            "n_pairs": d["n"],
            "dispatch_only_acc": round(100.0 * d["dispatch"] / n, 1),
            "regex_heuristic_acc": round(100.0 * d["regex"] / n, 1),
            "metal_xray_acc": round(100.0 * d["xray"] / n, 1),
        }

    return {
        "unique_kernels_compiled": len(uk_keys),
        "air_ir_compile_hits": air_compile_hits,
        "summary_by_split": {k: _fmt_bucket(v) for k, v in metrics.items()},
        "blind_by_chip": {
            cid: {
                "n": st["n"],
                "regex_acc": round(100.0 * st["regex"] / max(1, st["n"]), 1),
                "xray_acc": round(100.0 * st["xray"] / max(1, st["n"]), 1),
            }
            for cid, st in sorted(by_chip_blind.items())
        },
        "sample_misranked_diagnostics": misranked_examples,
        "mlx_serve_kernels_ingested": mlx_kernels_checked,
    }


# ---------------------------------------------------------------------------
# Gate 2: Function-Constant Specialization & Multi-Host Hardware Probe
# ---------------------------------------------------------------------------

PARAMETRIC_Q8_GEMV_MSL = r"""
#include <metal_stdlib>
using namespace metal;

constant uint ROWS_PER_SG [[function_constant(0)]];
constant uint N_SG [[function_constant(1)]];
constant bool USE_VEC4 [[function_constant(2)]];

kernel void param_q8_gemv(
    device const uchar* w_q [[buffer(0)]],
    device const float* w_scale [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint base_row = (tgid * N_SG + sg) * ROWS_PER_SG;
    if (base_row >= N) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (USE_VEC4) {
        const uint k4_end = K / 4;
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint k4 = lane; k4 < k4_end; k4 += 32) {
            float4 xv = x4[k4];
            float sc_blk = w_scale[k4 >> 3];
            for (uint r = 0; r < ROWS_PER_SG; r++) {
                uint row = base_row + r;
                if (row < N) {
                    device const char4* w4 = reinterpret_cast<device const char4*>(w_q + row * K);
                    float4 wv = float4(w4[k4]) * sc_blk;
                    acc[r] += dot(xv, wv);
                }
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32) {
            float xv = x[k];
            float sc_blk = w_scale[k >> 5];
            for (uint r = 0; r < ROWS_PER_SG; r++) {
                uint row = base_row + r;
                if (row < N) {
                    char qv = as_type<char>(w_q[row * K + k]);
                    acc[r] += xv * (float(qv) * sc_blk);
                }
            }
        }
    }

    for (uint r = 0; r < ROWS_PER_SG; r++) {
        float sum = simd_sum(acc[r]);
        if (lane == 0 && (base_row + r) < N) {
            y[base_row + r] = sum;
        }
    }
}
"""

REGISTER_CLIFF_PROBE_MSL = r"""
#include <metal_stdlib>
using namespace metal;

constant uint ACC_ARRAYS [[function_constant(0)]];

kernel void reg_pressure_probe(
    device const float4* inp [[buffer(0)]],
    device float4* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    float4 acc[32];
    for (uint a = 0; a < ACC_ARRAYS; a++) acc[a] = float4(float(a) * 0.01f);
    for (uint i = gid; i < n; i += 4096) {
        float4 v = inp[i];
        for (uint a = 0; a < ACC_ARRAYS; a++) {
            acc[a] = fma(v, acc[(a + 1) % ACC_ARRAYS], acc[a]);
        }
    }
    float4 s = float4(0.0f);
    for (uint a = 0; a < ACC_ARRAYS; a++) s += acc[a];
    if (gid < n) out[gid] = s;
}
"""


def run_gate2_verification(*, run_live_gpu: bool = True, m1_mini_host: str = "m1-mini.local") -> dict[str, Any]:
    # 1. Analytical Cross-Silicon Specialization Ranking (`N=64, K=4096` decode QMV)
    N_val, K_val = 64, 4096
    spec_candidates: list[dict[str, Any]] = []
    for vec4 in (False, True):
        for rows_per_sg in (1, 2, 4, 8):
            for n_sg in (1, 2, 4):
                rows_per_tg = rows_per_sg * n_sg
                grid_x = (N_val + rows_per_tg - 1) // rows_per_tg
                spec_candidates.append(
                    {
                        "label": f"{'vec4' if vec4 else 'scalar'}_rows{rows_per_sg}_nsg{n_sg}",
                        "function_name": "param_q8_gemv",
                        "constants": [
                            {"name": "ROWS_PER_SG", "index": 0, "type": "uint", "value": rows_per_sg},
                            {"name": "N_SG", "index": 1, "type": "uint", "value": n_sg},
                            {"name": "USE_VEC4", "index": 2, "type": "bool", "value": vec4},
                        ],
                        "threads": [n_sg * 32, 1, 1],
                        "grid": [grid_x, 1, 1],
                    }
                )

    per_chip_analytical = rank_specializations_analytical(
        PARAMETRIC_Q8_GEMV_MSL,
        spec_candidates,
        [{"M": 1, "N": N_val, "K": K_val}],
        ["m1_mini_8c", "m4_pro_14c", "m5_max_40c", "m1_ultra_64c"],
        family="quant_matvec",
        function_name="param_q8_gemv",
    )

    # 2. CPU-only local PSO hardware register-cliff reflection on M5 Max
    reg_cands = [
        {"label": f"acc_{k}x_float4", "constants": [{"index": 0, "type": "uint", "value": k}]}
        for k in (2, 8, 16, 32)
    ]
    pso_reflection = reflect_pso_local(REGISTER_CLIFF_PROBE_MSL, reg_cands, function_name="reg_pressure_probe")

    # 3. Live Lock-Safe Hardware ABBA Sweep across all unlocked Apple Silicon GPUs
    live_abba_runs: dict[str, Any] = {}
    if run_live_gpu:
        live_N, live_K = 256, 4096
        live_cands = []
        # Reference index 0: scalar_rows1_nsg2
        for vec4 in (False, True):
            for rows_per_sg in (1, 2, 4):
                for n_sg in (2, 4):
                    rows_per_tg = rows_per_sg * n_sg
                    gx = (live_N + rows_per_tg - 1) // rows_per_tg
                    live_cands.append(
                        {
                            "label": f"{'vec4' if vec4 else 'scalar'}_r{rows_per_sg}_sg{n_sg}",
                            "function_name": "param_q8_gemv",
                            "constants": [
                                {"index": 0, "type": "uint", "value": rows_per_sg},
                                {"index": 1, "type": "uint", "value": n_sg},
                                {"index": 2, "type": "bool", "value": vec4},
                            ],
                            "threads": [n_sg * 32, 1, 1],
                            "grid": [gx, 1, 1],
                        }
                    )

        abba_payload = {
            "mode": "sweep",
            "source": PARAMETRIC_Q8_GEMV_MSL,
            "function_name": "param_q8_gemv",
            "reference_index": 0,
            "check_buffer_index": 3,
            "check_dtype": "f32",
            "check_elements": live_N,
            "idempotent": True,
            "atol": 1e-2,
            "rtol": 1e-2,
            "warmup": 4,
            "iters": 12,
            "repeats_per_cb": 6,
            "buffers": [
                {"size_bytes": live_N * live_K, "init": "u8_quant"},
                {"size_bytes": (live_K // 32) * 4, "init": "f32_rand"},
                {"size_bytes": live_K * 4, "init": "f32_rand"},
                {"size_bytes": live_N * 4, "init": "zeros", "writable": True},
                {"size_bytes": 4, "init": "scalar_u32", "value": live_N},
                {"size_bytes": 4, "init": "scalar_u32", "value": live_K},
            ],
            "candidates": live_cands,
        }

        # Check local M5 Max
        local_free, local_st = local_gpu_lock_is_free()
        if local_free:
            res_loc = run_probe_local(abba_payload, require_free_lock=True)
            live_abba_runs["local_m5_max"] = _summarize_live_sweep(res_loc)
        else:
            live_abba_runs["local_m5_max"] = {"skipped_busy_lock": True, "lock_status": local_st}

        # Check remote Macs (`m4-mini.local`, `mac-studio.local`, and `m1_mini_host`)
        for rhost in ("m4-mini.local", "mac-studio.local", m1_mini_host):
            st = check_remote_worker_status(rhost)
            if not st.get("reachable"):
                live_abba_runs[rhost] = {"reachable": False, "error": st.get("error")}
            elif not st.get("lock_free"):
                live_abba_runs[rhost] = {"reachable": True, "skipped_busy_lock": True, "lock_status": st.get("lock_status")}
            else:
                res_rem = run_probe_on_remote_mac(rhost, abba_payload, require_free_lock=True)
                live_abba_runs[rhost] = _summarize_live_sweep(res_rem)

    return {
        "analytical_per_chip_winners_N64_decode": {
            cid: {
                "best": info["best"]["label"],
                "best_est_us": info["best"]["geomean_est_us"],
                "worst": info["worst"]["label"],
                "worst_est_us": info["worst"]["geomean_est_us"],
                "predicted_gain": info["predicted_gain_over_worst"],
            }
            for cid, info in per_chip_analytical.items()
        },
        "pso_hardware_register_cliff_reflection": pso_reflection,
        "live_hardware_abba_sweeps": live_abba_runs,
    }


def _summarize_live_sweep(raw: dict[str, Any]) -> dict[str, Any]:
    if not raw.get("ok"):
        return raw
    valid = [r for r in raw.get("results", []) if r.get("ok") and r.get("parity_ok")]
    all_parity = all(r.get("parity_ok", False) for r in raw.get("results", []) if r.get("ok"))
    valid_sorted = sorted(valid, key=lambda r: float(r["median_gpu_us"]))
    if not valid_sorted:
        return {"ok": False, "error": "no parity-valid specializations", "raw": raw}
    best = valid_sorted[0]
    worst = valid_sorted[-1]
    return {
        "ok": True,
        "device": (raw.get("device") or {}).get("name"),
        "all_specializations_parity_ok": all_parity,
        "num_valid": len(valid_sorted),
        "best": {"label": best["label"], "median_gpu_us": round(float(best["median_gpu_us"]), 2)},
        "worst": {"label": worst["label"], "median_gpu_us": round(float(worst["median_gpu_us"]), 2)},
        "measured_specialization_speedup": round(float(worst["median_gpu_us"]) / max(1e-3, float(best["median_gpu_us"])), 3),
        "top3": [
            {"label": x["label"], "median_gpu_us": round(float(x["median_gpu_us"]), 2), "max_abs_diff": round(float(x["max_abs_diff"]), 6)}
            for x in valid_sorted[:3]
        ],
    }


# ---------------------------------------------------------------------------
# Gate 3: 8-Subgraph Blind Fusion Benchmark + Live Fused-vs-Unfused Timing
# ---------------------------------------------------------------------------

def _build_benchmark_subgraphs(s: int) -> list[SubgraphDAG]:
    d = 2048
    hd = 128
    heads = 16
    e = 32
    inter = 5632
    return [
        # 1. Inkling-2 Prelude (`layers.zig` -> `pre.metal`)
        SubgraphDAG(
            name="1_inkling2_prelude_streams",
            seq_len=s,
            tensors={
                "h_in": TensorEdge("h_in", [s, d], 2.0, is_graph_input=True),
                "blocks": TensorEdge("blocks", [s, 4, d], 2.0, is_graph_input=True),
                "depth_scores": TensorEdge("depth_scores", [s, 5], 4.0),
                "mixed_stream": TensorEdge("mixed_stream", [s, d], 4.0),
                "norm_qkv": TensorEdge("norm_qkv", [3, s, d], 2.0, is_graph_output=True),
                "plain_norm": TensorEdge("plain_norm", [s, d], 4.0, is_graph_output=True),
            },
            ops=[
                OpNode("depth_scores_dot", "row_reduce", ["h_in", "blocks"], ["depth_scores"], flops=10.0 * s * d, rows=s, cols=d, reduction_dim=d),
                OpNode("depth_softmax_mix", "elementwise", ["depth_scores", "h_in", "blocks"], ["mixed_stream"], flops=12.0 * s * d, rows=s, cols=d),
                OpNode("weighted_rmsnorm_3", "row_reduce", ["mixed_stream"], ["norm_qkv"], flops=12.0 * s * d, weight_bytes=3 * d * 2.0, rows=s, cols=d, reduction_dim=d),
                OpNode("unweighted_rmsnorm", "row_reduce", ["h_in"], ["plain_norm"], flops=4.0 * s * d, rows=s, cols=d, reduction_dim=d),
            ],
        ),
        # 2. Inkling-2 QKV + ShortConv + Gate + RelBias (`layers.zig` -> `prep.metal`)
        SubgraphDAG(
            name="2_inkling2_qkv_conv_prep",
            seq_len=s,
            tensors={
                "qp": TensorEdge("qp", [s, d], 2.0, is_graph_input=True),
                "kp": TensorEdge("kp", [s, 512], 2.0, is_graph_input=True),
                "vp": TensorEdge("vp", [s, 512], 2.0, is_graph_input=True),
                "gp": TensorEdge("gp", [s, d], 2.0, is_graph_input=True),
                "k_conv": TensorEdge("k_conv", [s, 512], 2.0),
                "v_conv": TensorEdge("v_conv", [s, 512], 2.0, is_graph_output=True),
                "q_clip": TensorEdge("q_clip", [s, d], 2.0, is_graph_output=True),
                "k_clip": TensorEdge("k_clip", [s, 512], 2.0, is_graph_output=True),
                "gate_sig": TensorEdge("gate_sig", [s, d], 4.0, is_graph_output=True),
            },
            ops=[
                OpNode("k_short_conv", "state_conv", ["kp"], ["k_conv"], flops=8.0 * s * 512, weight_bytes=512 * 8, rows=s, cols=512),
                OpNode("v_short_conv", "state_conv", ["vp"], ["v_conv"], flops=8.0 * s * 512, weight_bytes=512 * 8, rows=s, cols=512),
                OpNode("q_l2_clip", "row_reduce", ["qp"], ["q_clip"], flops=5.0 * s * d, rows=s, cols=hd, reduction_dim=hd),
                OpNode("k_l2_clip", "row_reduce", ["k_conv"], ["k_clip"], flops=5.0 * s * 512, rows=s, cols=hd, reduction_dim=hd),
                OpNode("out_gate_sigmoid", "elementwise", ["gp"], ["gate_sig"], flops=4.0 * s * d, rows=s, cols=d),
            ],
        ),
        # 3. Inkling-2 Norm + Router + TopK (`norm.metal` + `topk.metal` — regime flip S=1 vs S=512!)
        SubgraphDAG(
            name="3_inkling2_norm_router_topk",
            seq_len=s,
            tensors={
                "y_in": TensorEdge("y_in", [s, d], 4.0, is_graph_input=True),
                "x_norm": TensorEdge("x_norm", [s, d], 2.0, is_graph_output=True),
                "logits": TensorEdge("logits", [s, e], 4.0),
                "topk_out": TensorEdge("topk_out", [s, 8], 4.0, is_graph_output=True),
            },
            ops=[
                OpNode("post_rmsnorm", "row_reduce", ["y_in"], ["x_norm"], flops=4.0 * s * d, weight_bytes=d * 2.0, rows=s, cols=d, reduction_dim=d),
                OpNode("router_proj", "tiny_proj", ["x_norm"], ["logits"], flops=2.0 * s * d * e, weight_bytes=d * e * 4.0, rows=s, cols=e, reduction_dim=d),
                OpNode("router_topk", "topk_small", ["logits"], ["topk_out"], flops=12.0 * s * e, rows=s, cols=e, reduction_dim=e),
            ],
        ),
        # 4. Inkling-2 MoE GateUp + Softcap SwiGLU + Down + Residual (`ups` | HARD CUT | `downs + sum`)
        SubgraphDAG(
            name="4_inkling2_moe_expert_block",
            seq_len=s,
            tensors={
                "x": TensorEdge("x", [s, d], 2.0, is_graph_input=True),
                "res": TensorEdge("res", [s, d], 4.0, is_graph_input=True),
                "gu_raw": TensorEdge("gu_raw", [s, 4, 2 * inter], 2.0),
                "act": TensorEdge("act", [s, 4, inter], 2.0),
                "dn_raw": TensorEdge("dn_raw", [s, 4, d], 2.0),
                "h_out": TensorEdge("h_out", [s, d], 4.0, is_graph_output=True),
            },
            ops=[
                OpNode("expert_gate_up", "expert_qmm", ["x"], ["gu_raw"], flops=2.0 * s * 4 * d * (2 * inter), weight_bytes=4 * d * inter * 1.0, rows=s, cols=2 * inter, reduction_dim=d),
                OpNode("softcap_swiglu", "elementwise", ["gu_raw"], ["act"], flops=10.0 * s * 4 * inter, rows=s, cols=inter),
                OpNode("expert_down", "expert_qmm", ["act"], ["dn_raw"], flops=2.0 * s * 4 * inter * d, weight_bytes=4 * inter * d * 0.5, rows=s, cols=d, reduction_dim=inter),
                OpNode("weighted_sum_res", "elementwise", ["dn_raw", "res"], ["h_out"], flops=8.0 * s * d, rows=s, cols=d),
            ],
        ),
        # 5. Canonical Llama/Qwen QK-RMSNorm + RoPE + KV Cache Write
        SubgraphDAG(
            name="5_llama_qknorm_rope_kvwrite",
            seq_len=s,
            tensors={
                "q_in": TensorEdge("q_in", [s, heads * hd], 2.0, is_graph_input=True),
                "k_in": TensorEdge("k_in", [s, 4 * hd], 2.0, is_graph_input=True),
                "q_norm": TensorEdge("q_norm", [s, heads * hd], 2.0),
                "k_norm": TensorEdge("k_norm", [s, 4 * hd], 2.0),
                "q_rope": TensorEdge("q_rope", [s, heads * hd], 2.0, is_graph_output=True),
                "kv_cache": TensorEdge("kv_cache", [s, 4 * hd], 2.0, is_graph_output=True),
            },
            ops=[
                OpNode("q_rmsnorm", "row_reduce", ["q_in"], ["q_norm"], flops=4.0 * s * heads * hd, rows=s, cols=hd, reduction_dim=hd),
                OpNode("k_rmsnorm", "row_reduce", ["k_in"], ["k_norm"], flops=4.0 * s * 4 * hd, rows=s, cols=hd, reduction_dim=hd),
                OpNode("q_rope_apply", "elementwise", ["q_norm"], ["q_rope"], flops=6.0 * s * heads * hd, rows=s, cols=heads * hd),
                OpNode("k_rope_kv_append", "elementwise", ["k_norm"], ["kv_cache"], flops=6.0 * s * 4 * hd, rows=s, cols=4 * hd),
            ],
        ),
        # 6. DeepSeek MLA Latent Compress -> Norm + RoPE Concat -> Up-Project (Hard Cut between GEMMs!)
        SubgraphDAG(
            name="6_deepseek_mla_latent_block",
            seq_len=s,
            tensors={
                "h": TensorEdge("h", [s, 4096], 2.0, is_graph_input=True),
                "c_kv": TensorEdge("c_kv", [s, 512], 2.0),
                "c_norm": TensorEdge("c_norm", [s, 512], 2.0),
                "c_pe": TensorEdge("c_pe", [s, 576], 2.0),
                "kv_full": TensorEdge("kv_full", [s, 4096], 2.0, is_graph_output=True),
            },
            ops=[
                OpNode("kv_down_proj", "heavy_matmul", ["h"], ["c_kv"], flops=2.0 * s * 4096 * 512, weight_bytes=4096 * 512 * 2.0, rows=s, cols=512, reduction_dim=4096),
                OpNode("latent_rmsnorm", "row_reduce", ["c_kv"], ["c_norm"], flops=4.0 * s * 512, rows=s, cols=512, reduction_dim=512),
                OpNode("rope_concat", "elementwise", ["c_norm"], ["c_pe"], flops=6.0 * s * 576, rows=s, cols=576),
                OpNode("kv_up_proj", "heavy_matmul", ["c_pe"], ["kv_full"], flops=2.0 * s * 576 * 4096, weight_bytes=576 * 4096 * 2.0, rows=s, cols=4096, reduction_dim=576),
            ],
        ),
        # 7. Mamba-2 / GDN Causal Conv1d + SiLU + Recurrent State Step
        SubgraphDAG(
            name="7_mamba2_conv_silu_state",
            seq_len=s,
            tensors={
                "xbc": TensorEdge("xbc", [s, 2560], 2.0, is_graph_input=True),
                "conv_out": TensorEdge("conv_out", [s, 2560], 2.0),
                "act_out": TensorEdge("act_out", [s, 2560], 2.0),
                "y_out": TensorEdge("y_out", [s, 2048], 2.0, is_graph_output=True),
            },
            ops=[
                OpNode("causal_conv1d", "state_conv", ["xbc"], ["conv_out"], flops=8.0 * s * 2560, weight_bytes=2560 * 8, rows=s, cols=2560),
                OpNode("silu_gate", "elementwise", ["conv_out"], ["act_out"], flops=4.0 * s * 2560, rows=s, cols=2560),
                OpNode("ssm_step", "elementwise", ["act_out"], ["y_out"], flops=16.0 * s * 2048, rows=s, cols=2048),
            ],
        ),
        # 8. Negative Trap: RMSNorm + Heavy Prefill GEMM + Cross-Token Sort + Post-Scale
        SubgraphDAG(
            name="8_negative_trap_gemm_and_sort",
            seq_len=s,
            tensors={
                "x0": TensorEdge("x0", [s, 4096], 2.0, is_graph_input=True),
                "xn": TensorEdge("xn", [s, 4096], 2.0),
                "mm": TensorEdge("mm", [s, 14336], 2.0),
                "sorted": TensorEdge("sorted", [s, 14336], 2.0),
                "out": TensorEdge("out", [s, 14336], 2.0, is_graph_output=True),
            },
            ops=[
                OpNode("pre_rmsnorm", "row_reduce", ["x0"], ["xn"], flops=4.0 * s * 4096, rows=s, cols=4096, reduction_dim=4096),
                OpNode("ffn_gemm", "heavy_matmul", ["xn"], ["mm"], flops=2.0 * s * 4096 * 14336, weight_bytes=4096 * 14336 * 2.0, rows=s, cols=14336, reduction_dim=4096),
                OpNode("token_sort", "cross_token_barrier", ["mm"], ["sorted"], flops=12.0 * s * 14336, rows=s, cols=14336),
                OpNode("post_scale", "elementwise", ["sorted"], ["out"], flops=2.0 * s * 14336, rows=s, cols=14336),
            ],
        ),
    ]


FUSION_BENCH_MSL = r"""
#include <metal_stdlib>
using namespace metal;

// Unfused Step 1: Weighted RMSNorm `[S, D=2048]`
kernel void k1_rmsnorm(
    device const float* y [[buffer(0)]],
    device const float* nw [[buffer(1)]],
    device float* x_norm [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 2048;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float v = y[row * D + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8) ? red[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / float(D) + 1e-6f);
    for (uint i = tid; i < D; i += 256) {
        x_norm[row * D + i] = y[row * D + i] * inv * nw[i];
    }
}

// Unfused Step 2: Router Projection `[S, 2048] @ [E=32, 2048]^T`
kernel void k2_router_qmv(
    device const float* x_norm [[buffer(0)]],
    device const float* rt [[buffer(1)]],
    device float* logits [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 2048;
    constexpr uint E = 32;
    uint ex = tgid.x * 4 + sg;
    uint row = tgid.y;
    if (ex >= E) return;
    float acc = 0.0f;
    for (uint i = lane * 4; i < D; i += 128) {
        float4 xv = *reinterpret_cast<device const float4*>(x_norm + row * D + i);
        float4 wv = *reinterpret_cast<device const float4*>(rt + ex * D + i);
        acc += dot(xv, wv);
    }
    acc = simd_sum(acc);
    if (lane == 0) logits[row * E + ex] = acc;
}

// Unfused Step 3: Sigmoid + Bias Router Scores `[S, E=32]`
kernel void k3_sigmoid_bias(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* probs [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    constexpr uint E = 32;
    if (gid.x >= E) return;
    float z = logits[gid.y * E + gid.x] + bias[gid.x];
    probs[gid.y * E + gid.x] = 1.0f / (1.0f + exp(-z));
}

// Naive 1-TG Fused Kernel (Anti-Pattern at S=1: launches only `1` TG on 1 of 14–40 cores!)
kernel void k_fused_naive_1tg(
    device const float* y [[buffer(0)]],
    device const float* nw [[buffer(1)]],
    device const float* rt [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* x_norm [[buffer(4)]],
    device float* probs [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 2048;
    constexpr uint E = 32;
    threadgroup float red[8];
    threadgroup float x_sh[D];

    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float v = y[row * D + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8) ? red[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / float(D) + 1e-6f);

    for (uint i = tid; i < D; i += 256) {
        float xn = y[row * D + i] * inv * nw[i];
        x_norm[row * D + i] = xn;
        x_sh[i] = xn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ex = sg; ex < E; ex += 8) {
        float acc = 0.0f;
        for (uint i = lane * 4; i < D; i += 128) {
            float4 xv = *reinterpret_cast<threadgroup const float4*>(x_sh + i);
            float4 wv = *reinterpret_cast<device const float4*>(rt + ex * D + i);
            acc += dot(xv, wv);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float z = acc + bias[ex];
            probs[row * E + ex] = 1.0f / (1.0f + exp(-z));
        }
    }
}

// Multi-TG Parallel Fused Kernel (`mlx-serve` `norm.metal` idiom: `1 + E/4 = 9` parallel TGs per row across GPU cores!)
// TG 0 writes `x_norm`; TGs `1..8` (4 SIMD groups = 4 experts each) compute `inv` in registers & dot against `rt` concurrently!
kernel void k_fused_parallel_tgs(
    device const float* y [[buffer(0)]],
    device const float* nw [[buffer(1)]],
    device const float* rt [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* x_norm [[buffer(4)]],
    device float* probs [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 2048;
    constexpr uint E = 32;
    const uint blk = tgid.x;
    const uint row = tgid.y;
    threadgroup float red[8];

    // Fast vectorized 128-thread (`4` SG) sum-of-squares (`y` is 8 KB -> 100% L1/SLC hit!)
    float ss = 0.0f;
    for (uint i = tid * 4; i < D; i += 512) {
        float4 yv = *reinterpret_cast<device const float4*>(y + row * D + i);
        ss += dot(yv, yv);
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 4) ? red[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / float(D) + 1e-6f);

    if (blk == 0) {
        for (uint i = tid * 4; i < D; i += 512) {
            float4 yv = *reinterpret_cast<device const float4*>(y + row * D + i);
            float4 wv = *reinterpret_cast<device const float4*>(nw + i);
            *reinterpret_cast<device float4*>(x_norm + row * D + i) = yv * inv * wv;
        }
        return;
    }

    const uint ex = (blk - 1) * 4 + sg;
    if (ex >= E) return;
    float acc = 0.0f;
    for (uint i = lane * 4; i < D; i += 128) {
        float4 yv = *reinterpret_cast<device const float4*>(y + row * D + i);
        float4 nwv = *reinterpret_cast<device const float4*>(nw + i);
        float4 wv = *reinterpret_cast<device const float4*>(rt + ex * D + i);
        acc += dot(yv * inv * nwv, wv);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float z = acc + bias[ex];
        probs[row * E + ex] = 1.0f / (1.0f + exp(-z));
    }
}
"""


def run_gate3_verification(*, run_live_gpu: bool = True) -> dict[str, Any]:
    dags_s1 = _build_benchmark_subgraphs(1)
    dags_s512 = _build_benchmark_subgraphs(512)

    plans_out: list[dict[str, Any]] = []
    invariant_checks: dict[str, bool] = {}

    for dag1, dag512 in zip(dags_s1, dags_s512):
        p1 = plan_subgraph_fusion(dag1, "m5_max_40c")
        p512 = plan_subgraph_fusion(dag512, "m5_max_40c")
        plans_out.append(
            {
                "subgraph": dag1.name,
                "decode_S1": {
                    "launches": f"{p1.launches_before} -> {p1.launches_after}",
                    "est_us": f"{p1.unfused_total_us:.1f} -> {p1.fused_total_us:.1f} ({p1.predicted_speedup:.2f}x)",
                    "groups": [g.op_ids for g in p1.groups],
                },
                "prefill_S512": {
                    "launches": f"{p512.launches_before} -> {p512.launches_after}",
                    "est_us": f"{p512.unfused_total_us:.1f} -> {p512.fused_total_us:.1f} ({p512.predicted_speedup:.2f}x)",
                    "groups": [g.op_ids for g in p512.groups],
                },
            }
        )

        # Record strict legality & regime-adaptation assertions
        if dag1.name.startswith("1_"):
            invariant_checks["inkling2_prelude_fuses_streams"] = p1.launches_after == 1
        elif dag1.name.startswith("2_"):
            invariant_checks["inkling2_prep_fuses_qkv_conv_gate"] = p1.launches_after == 1
        elif dag1.name.startswith("3_"):
            g1_router = [g for g in p1.groups if "router_proj" in g.op_ids][0]
            g512_router = [g for g in p512.groups if "router_proj" in g.op_ids][0]
            invariant_checks["router_fuses_at_S1_decode"] = "post_rmsnorm" in g1_router.op_ids
            invariant_checks["router_splits_to_gemm_at_S512_prefill"] = "post_rmsnorm" not in g512_router.op_ids
        elif dag1.name.startswith("4_"):
            invariant_checks["moe_never_fuses_ups_and_downs_across_reduction"] = all(
                not ("expert_gate_up" in g.op_ids and "expert_down" in g.op_ids)
                for g in p1.groups + p512.groups
            )
        elif dag1.name.startswith("6_"):
            invariant_checks["mla_never_fuses_down_and_up_gemms"] = all(
                not ("kv_down_proj" in g.op_ids and "kv_up_proj" in g.op_ids)
                for g in p1.groups + p512.groups
            )
        elif dag1.name.startswith("8_"):
            g_sort = [g for g in p512.groups if "token_sort" in g.op_ids][0]
            g_gemm = [g for g in p512.groups if "ffn_gemm" in g.op_ids][0]
            invariant_checks["negative_trap_sort_isolated"] = len(g_sort.op_ids) == 1
            invariant_checks["negative_trap_prefill_gemm_rejects_norm_prologue"] = "pre_rmsnorm" not in g_gemm.op_ids

    # Live Hardware Subgraph Timing: 3-Dispatch Unfused vs 1-Dispatch Fused (`S=1` decode & `S=32` batch)
    live_fusion_bench: dict[str, Any] = {}
    if run_live_gpu:
        for s_test in (1, 16):
            D, E = 2048, 32
            fusion_payload = {
                "mode": "sweep",
                "source": FUSION_BENCH_MSL,
                "reference_index": 0,
                "check_buffer_index": 5,
                "check_dtype": "f32",
                "check_elements": s_test * E,
                "idempotent": True,
                "atol": 1e-3,
                "rtol": 1e-3,
                "warmup": 5,
                "iters": 16,
                "repeats_per_cb": 8,
                "buffers": [
                    {"size_bytes": s_test * D * 4, "init": "f32_rand"},               # 0: y
                    {"size_bytes": D * 4, "init": "f32_rand"},                        # 1: nw
                    {"size_bytes": E * D * 4, "init": "f32_rand"},                    # 2: rt
                    {"size_bytes": E * 4, "init": "f32_rand"},                        # 3: bias
                    {"size_bytes": s_test * D * 4, "init": "zeros", "writable": True}, # 4: x_norm
                    {"size_bytes": s_test * E * 4, "init": "zeros", "writable": True}, # 5: probs (checked!)
                    {"size_bytes": s_test * E * 4, "init": "zeros", "writable": True}, # 6: logits (unfused scratch)
                ],
                "candidates": [
                    {
                        "label": "unfused_3_dispatches",
                        "steps": [
                            {"function_name": "k1_rmsnorm", "buffer_indices": [0, 1, 4], "grid": [s_test, 1, 1], "threads": [256, 1, 1]},
                            {"function_name": "k2_router_qmv", "buffer_indices": [4, 2, 6], "grid": [E // 4, s_test, 1], "threads": [128, 1, 1]},
                            {"function_name": "k3_sigmoid_bias", "buffer_indices": [6, 3, 5], "grid": [1, s_test, 1], "threads": [32, 1, 1]},
                        ],
                    },
                    {
                        "label": "naive_1tg_fused",
                        "steps": [
                            {"function_name": "k_fused_naive_1tg", "buffer_indices": [0, 1, 2, 3, 4, 5], "grid": [s_test, 1, 1], "threads": [256, 1, 1]},
                        ],
                    },
                    {
                        "label": "parallel_tg_fused",
                        "steps": [
                            {"function_name": "k_fused_parallel_tgs", "buffer_indices": [0, 1, 2, 3, 4, 5], "grid": [1 + (E // 4), s_test, 1], "threads": [128, 1, 1]},
                        ],
                    },
                ],
            }

            # Run on unlocked local M5 Max or unlocked remote M4 Pro (`m4-mini.local`)
            local_free, _ = local_gpu_lock_is_free()
            if local_free:
                res = run_probe_local(fusion_payload, require_free_lock=True)
                if res.get("ok"):
                    live_fusion_bench[f"local_m5_max_S{s_test}"] = _summarize_live_fusion(res)
            st_m4 = check_remote_worker_status("m4-mini.local")
            if st_m4.get("reachable") and st_m4.get("lock_free"):
                res_m4 = run_probe_on_remote_mac("m4-mini.local", fusion_payload, require_free_lock=True)
                if res_m4.get("ok"):
                    live_fusion_bench[f"m4_pro_mini_S{s_test}"] = _summarize_live_fusion(res_m4)

    return {
        "all_invariants_passed": all(invariant_checks.values()) and len(invariant_checks) >= 8,
        "invariants": invariant_checks,
        "subgraph_plans": plans_out,
        "live_hardware_fusion_abba": live_fusion_bench,
    }


def _summarize_live_fusion(raw: dict[str, Any]) -> dict[str, Any]:
    rs = {r["label"]: r for r in raw.get("results", []) if r.get("ok")}
    u = rs.get("unfused_3_dispatches", {})
    n1 = rs.get("naive_1tg_fused", {})
    pf = rs.get("parallel_tg_fused", {})
    u_us = float(u.get("median_gpu_us", 0.0))
    n1_us = float(n1.get("median_gpu_us", 0.0))
    pf_us = float(pf.get("median_gpu_us", 0.0))
    return {
        "device": (raw.get("device") or {}).get("name"),
        "parity_ok_all": bool(n1.get("parity_ok")) and bool(pf.get("parity_ok")),
        "max_abs_diff": round(max(float(n1.get("max_abs_diff", 0.0)), float(pf.get("max_abs_diff", 0.0))), 6),
        "unfused_3_dispatches_us": round(u_us, 2),
        "naive_1tg_fused_us": round(n1_us, 2),
        "parallel_tg_fused_us": round(pf_us, 2),
        "naive_1tg_speedup": round(u_us / max(1e-3, n1_us), 3) if n1_us > 0 else 0.0,
        "parallel_tg_fused_speedup": round(u_us / max(1e-3, pf_us), 3) if pf_us > 0 else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Gates 1, 2, and 3 verification for Metal X-Ray.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "configs/metal_xray_verification_receipt.json")
    ap.add_argument("--no-live-gpu", action="store_true")
    ap.add_argument("--m1-mini-host", default="m1-mini.local")
    ap.add_argument("--show-sample-dossier", action="store_true")
    args = ap.parse_args()

    print("=== Running Gate 1: Blind Same-Host Speed-Contrast Ranking & MLX Fast-Kernel Ingestion ===", flush=True)
    g1 = run_gate1_verification(allow_remote_air=True)
    print(json.dumps(g1["summary_by_split"], indent=2), flush=True)

    print("\n=== Running Gate 2: Cross-Silicon Specialization & Lock-Safe Live ABBA Sweeps ===", flush=True)
    g2 = run_gate2_verification(run_live_gpu=not args.no_live_gpu, m1_mini_host=args.m1_mini_host)
    print(json.dumps(g2["analytical_per_chip_winners_N64_decode"], indent=2), flush=True)

    print("\n=== Running Gate 3: 8-Subgraph Fusion Benchmark & Live Multi-Dispatch Timing ===", flush=True)
    g3 = run_gate3_verification(run_live_gpu=not args.no_live_gpu)
    print(json.dumps({"all_invariants_passed": g3["all_invariants_passed"], "invariants": g3["invariants"]}, indent=2), flush=True)

    if args.show_sample_dossier:
        print("\n=== Sample Multi-Chip Synthesis Dossier ===", flush=True)
        print(
            render_synthesis_dossier(
                PARAMETRIC_Q8_GEMV_MSL.replace("constant uint ROWS_PER_SG [[function_constant(0)]];", "constant constexpr uint ROWS_PER_SG = 4;")
                .replace("constant uint N_SG [[function_constant(1)]];", "constant constexpr uint N_SG = 4;")
                .replace("constant bool USE_VEC4 [[function_constant(2)]];", "constant constexpr bool USE_VEC4 = false;"),
                {"threads": [128, 1, 1], "grid": [4, 1, 1]},
                [{"M": 1, "N": 64, "K": 4096}],
                ["m5_max_40c", "m4_pro_14c", "m1_mini_8c"],
                family="quant_matvec",
                function_name="param_q8_gemv",
            )
        )
        print("\n=== Sample Subgraph Fusion Blueprint ===", flush=True)
        dag3 = _build_benchmark_subgraphs(1)[2]
        print(render_fusion_blueprint(plan_subgraph_fusion(dag3, "m5_max_40c"), dag3))

    receipt = {
        "gate1_cost_model_ranking": g1,
        "gate2_specialization_and_pso": g2,
        "gate3_subgraph_fusion": g3,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved full verification receipt to {args.out}", flush=True)


if __name__ == "__main__":
    main()
