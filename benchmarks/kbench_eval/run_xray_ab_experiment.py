#!/usr/bin/env python3
"""Gate 4 Live A/B/C Experiment: 3-Arm Iterative Metal Kernel Optimization on DeepInfra + M4 Pro.

Compares 3 strictly matched arms (identical `T=0.0`, `max_tokens=8192`, max `2` turns, and `1` kbench
score per turn — ZERO multi-sample test-oracle cheating) across two independent untuned LLM families
(`deepseek-ai/DeepSeek-V4.1-Flash-1017` and `zai-org/GLM-5.3-Flash`):

  - `arm0_raw`:
      Turn 1 = standard unmodified `kbench` prompt.
      Turn 2 = raw compiler error / pass-fail status / raw per-workload latency & speedup table.
  - `arm1_xray_dossier`:
      Turn 1 = standard prompt + `Metal X-Ray` Baseline AIR Dossier + `Apple9` Dynamic Caching Idiom Sheet
               + deterministic MSL attribute/tail checklist.
      Turn 2 = MSL compiler diagnostic translator + `Metal X-Ray` AIR Static Forensics on Turn-1 candidate
               (coalescing efficiency, live 32b regs, SMEM bank conflicts, wave fill, worst-shape blocker).
  - `arm2_xray_autotune`:
      Same as `arm1_xray_dossier` + instructs model to expose `#ifndef` tile/threadgroup constants and a
      `tuning` JSON block of 2–4 candidate specializations. Before `kbench` runs, `metal_xray` compiles all
      specializations to `air64` LLVM IR on CPU (zero runtime/test oracle!), drops uncompilable or illegal
      variants, selects the #1 analytical `Apple9` specialization, and sends ONLY that single candidate to
      `kbench` (while also emitting per-chip winners for `Apple7` M1 and `Apple10` M5 Max).

Polite Cluster Coordination:
  - Scores on `m4-mini.local` (`Apple M4 Pro`, calibrated fast margin `1.1093x`) in micro-chunks
    of `<= 4` candidates per `gpu-lock.sh` acquisition (~15s/window), yielding immediately whenever
    `week_supervisor.py` holds or requests the lock, and deduplicating identical `(task_id, answer_sha256)`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
import time
from typing import Any

import os
REPO_ROOT = Path(os.environ.get("INKLING_REPO", Path(__file__).resolve().parents[3] / "inkling-adaptive-loop"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_assisted_baselines import build_msl_hints, clean_compiler_err  # noqa: E402
from eval_kbench import sha256_json, sha256_text  # noqa: E402
from eval_openai_kbench import load_api_key, post_chat, split_think_tags  # noqa: E402
from prepare_metal_data import parse_kbench_response  # noqa: E402
from metal_xray import (  # noqa: E402
    compile_msl_batch_to_air,
    evaluate_kernel_cost,
    parse_air_llvm_ir,
    render_synthesis_dossier,
    resolve_chip_profile,
)

# Placeholder; point it at your own scoring Mac.
MINI_HOST = os.environ.get("METAL_XRAY_SCORING_HOST", "m4-mini.local")
MINI_EXT_ROOT = os.environ.get("METAL_XRAY_KBENCH_REMOTE_ROOT", "/path/to/remote-kbench-root")
M4_CALIBRATED_FAST_MARGIN = 1.1093

# Stratified 16-task `dev40` panel (4 slow/modest correct + 4 compile_error + 4 incorrect + 4 fast anchors)
STRATIFIED_DEV16: list[tuple[str, str]] = [
    # Stratum 1: Correct-but-Slow / Suboptimal on prior DeepSeek M4 Pro baseline
    ("softmax_mid_finalize_f32", "slow_correct"),
    ("qmm_i4_mnn_c4_prefill", "slow_correct"),
    ("exl3_tile_mm_f16", "slow_correct"),
    ("gemv_q8_0", "slow_correct"),
    # Stratum 2: Compile-Error on prior DeepSeek M4 Pro baseline
    ("depal_q6p_f16", "compile_error"),
    ("mamba2_step_fused_f16", "compile_error"),
    ("qk_norm_mrope_hmaj_f16", "compile_error"),
    ("qmatmul_q8_0_blk_prefill", "compile_error"),
    # Stratum 3: Compiled-Incorrect on prior DeepSeek M4 Pro baseline
    ("topk32_shards_bf16", "incorrect"),
    ("transpose2d_f16", "incorrect"),
    ("logsumexp_rows_f32", "incorrect"),
    ("mxfp8_pack_act_bf16", "incorrect"),
    # Stratum 4: Already-Fast Anchors (regression & ceiling test)
    ("gemv_q2_0_blocks", "fast_anchor"),
    ("paged_prefill_mm256_f16", "fast_anchor"),
    ("rmsnorm_bwd_cyclic_f16", "fast_anchor"),
    ("layernorm_f16", "fast_anchor"),
]

MSL_CHECKLIST_FOOTER = (
    "\n### Critical Metal Shading Language (MSL) Checklist\n"
    "1. **Attribute Vector Rank Match**: Never mix scalar `uint` and vector `uint2`/`uint3` across grid/threadgroup "
    "position attributes (`[[thread_position_in_grid]]`, `[[threadgroup_position_in_grid]]`, `[[thread_position_in_threadgroup]]`, "
    "`[[threads_per_threadgroup]]`). Either make ALL of them `uint3` (recommended for 2D/3D grids) or ALL scalar `uint`. "
    "`[[thread_index_in_threadgroup]]`, `[[thread_index_in_simdgroup]]`, and `[[simdgroup_index_in_threadgroup]]` MUST be scalar `uint`.\n"
    "2. **Program-Scope Constants**: File-scope constants in MSL MUST include `constant` address space (`constant constexpr uint TILE = 64;`).\n"
    "3. **SIMD Cross-Group Reduction**: `simd_sum(x)` only sums within one 32-lane SIMD group! When reducing `red[0..NSG-1]` in "
    "`threadgroup` memory after `threadgroup_barrier(mem_flags::mem_threadgroup)`, index with `lane` (`float tot = (lane < NSG) ? red[lane] : 0.0f; tot = simd_sum(tot);`) "
    "so EVERY SIMD group receives the reduced total (never `(tid < NSG)` unless only SG 0 uses `tot`).\n"
    "4. **Odd / Prime Dimension Tails & FP32 Accumulation**: Guard all out-of-bounds indices on non-multiples of tile/vector width, "
    "and accumulate `half`/`bfloat` reductions/dots in `float`.\n"
)

AUTOTUNE_PROMPT_ADDENDUM = (
    "\n### Parametric Specialization Hook (`Metal X-Ray` Autotuner)\n"
    "Expose 1–2 key tile/threadgroup sizing constants at the top of your `metal` block with `#ifndef` guards, e.g.:\n"
    "```metal\n"
    "#ifndef TG_SIZE\n"
    "#define TG_SIZE 128\n"
    "#endif\n"
    "#ifndef ITEMS_PER_SG\n"
    "#define ITEMS_PER_SG 1\n"
    "#endif\n"
    "```\n"
    "Output ONE complete ```metal ... ``` block and ONE default ```json {\"threads\": [...], \"grid\": [...]} ``` dispatch block as required, "
    "AND after them include ONE ```tuning ... ``` JSON array proposing 3 candidate specializations of your kernel spanning small-shape "
    "GPU core-fill vs. large-shape reuse, for example:\n"
    "```tuning\n"
    "[\n"
    "  {\"defines\": {\"TG_SIZE\": 64, \"ITEMS_PER_SG\": 1}, \"threads\": [64, 1, 1], \"grid\": [\"ceil_div(N, 2)\", 1, 1]},\n"
    "  {\"defines\": {\"TG_SIZE\": 128, \"ITEMS_PER_SG\": 1}, \"threads\": [128, 1, 1], \"grid\": [\"ceil_div(N, 4)\", 1, 1]},\n"
    "  {\"defines\": {\"TG_SIZE\": 256, \"ITEMS_PER_SG\": 2}, \"threads\": [256, 1, 1], \"grid\": [\"ceil_div(N, 16)\", 1, 1]}\n"
    "]\n"
    "```\n"
    "Every entry in `tuning` MUST preserve identical numerical behavior across all input shapes.\n"
)

TUNING_BLOCK_RE = re.compile(r"```tuning\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def strip_tuning_block(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract optional ```tuning [...] ``` JSON list and return `(clean_kbench_visible_answer, tuning_specs)`."""
    specs: list[dict[str, Any]] = []
    m = TUNING_BLOCK_RE.search(text or "")
    if m:
        raw_json = m.group(1).strip()
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                specs = [x for x in parsed if isinstance(x, dict) and "threads" in x and "grid" in x]
        except Exception:
            pass
    cleaned = TUNING_BLOCK_RE.sub("", text or "").strip()
    return cleaned, specs


def apply_defines_to_msl(code: str, defines: dict[str, Any]) -> str:
    if not defines:
        return code
    prefix_lines = []
    for k, v in defines.items():
        if re.match(r"^[A-Za-z_]\w*$", str(k)) and isinstance(v, (int, float, bool)):
            val_str = ("1" if v else "0") if isinstance(v, bool) else str(v)
            prefix_lines.append(f"#define {k} {val_str}")
    if not prefix_lines:
        return code
    # Insert `#define`s right after `#include` lines so `<metal_stdlib>` isn't affected by macro names
    lines = code.splitlines()
    insert_at = 0
    for i, ln in enumerate(lines):
        if ln.strip().startswith("#include") or ln.strip().startswith("using namespace"):
            insert_at = i + 1
    new_lines = lines[:insert_at] + prefix_lines + lines[insert_at:]
    return "\n".join(new_lines) + "\n"


def select_best_autotune_variant(
    clean_visible: str,
    tuning_specs: list[dict[str, Any]],
    task: dict[str, Any],
    target_chip: str = "m4_pro_14c",
) -> tuple[str, dict[str, Any]]:
    """Zero-test-oracle static AIR compile-gate & multi-chip cost-model selector for `arm2_xray_autotune`."""
    try:
        base_code, base_disp, rationale = parse_kbench_response(clean_visible)
    except Exception as exc:
        return clean_visible, {"autotune_applied": False, "reason": f"parse_failed:{exc}"}

    candidates: list[dict[str, Any]] = [
        {"label": "default", "defines": {}, "code": base_code, "dispatch": base_disp}
    ]
    for idx, sp in enumerate(tuning_specs[:6]):
        defs = sp.get("defines") if isinstance(sp.get("defines"), dict) else {}
        t = sp.get("threads")
        g = sp.get("grid")
        if isinstance(t, list) and isinstance(g, list) and len(t) >= 1 and len(g) >= 1:
            spec_code = apply_defines_to_msl(base_code, defs)
            candidates.append(
                {
                    "label": f"tune_{idx}_{defs}",
                    "defines": defs,
                    "code": spec_code,
                    "dispatch": {"threads": t[:3], "grid": g[:3]},
                }
            )

    if len(candidates) == 1:
        return clean_visible, {"autotune_applied": False, "num_candidates": 1, "selected": "default"}

    chip = resolve_chip_profile(target_chip)
    batch_ir = compile_msl_batch_to_air([(c["code"], chip.metal_std) for c in candidates], allow_remote=True)
    wls = task.get("workloads") or [{"M": 64, "N": 1024, "K": 1024}]
    fam = task.get("family") or ""
    fn_name = task.get("function_name")

    valid_ranked: list[dict[str, Any]] = []
    per_silicon_map: dict[str, str] = {}

    # Evaluate across target M4 Pro (`apple9`) AND cross-predict M1 (`apple7`) & M5 Max (`apple10`)
    compiled_airs: list[tuple[dict[str, Any], Any]] = []
    for cand, (ir_txt, backend, err) in zip(candidates, batch_ir):
        if not ir_txt:
            continue
        t_arr = [int(x) for x in (cand["dispatch"].get("threads") or [32, 1, 1])] + [1, 1, 1]
        t_prod = t_arr[0] * t_arr[1] * t_arr[2]
        if t_prod <= 0 or t_prod > chip.max_threads_per_tg:
            continue
        try:
            air = parse_air_llvm_ir(ir_txt, function_name=fn_name, backend_tag=backend, metal_std=chip.metal_std, original_msl=cand["code"])
        except ValueError:
            continue
        if air.static_tg_bytes > int(chip.max_tg_mem_kb * 1024):
            continue
        est = evaluate_kernel_cost(air, cand["dispatch"], wls, chip, family=fam)
        if not est.eligible_for_ranking:
            continue
        compiled_airs.append((cand, air))
        valid_ranked.append(
            {
                "cand": cand,
                "est_us": est.geomean_est_us,
                "regime": est.primary_bottleneck,
            }
        )

    if not valid_ranked:
        return clean_visible, {"autotune_applied": False, "reason": "no_compiling_variants", "num_candidates": len(candidates)}

    valid_ranked.sort(key=lambda x: x["est_us"])
    winner = valid_ranked[0]["cand"]

    for cid in ("m1_mini_8c", "m4_pro_14c", "m5_max_40c"):
        c_prof = resolve_chip_profile(cid)
        chip_airs = compiled_airs
        if c_prof.metal_std != chip.metal_std:
            chip_airs = []
            cross_ir = compile_msl_batch_to_air(
                [(cand["code"], c_prof.metal_std) for cand, _ in compiled_airs],
                allow_remote=True,
            )
            for (cand, _), (ir_txt, backend, _) in zip(compiled_airs, cross_ir):
                if not ir_txt:
                    continue
                try:
                    air = parse_air_llvm_ir(
                        ir_txt, function_name=fn_name, backend_tag=backend,
                        metal_std=c_prof.metal_std, original_msl=cand["code"],
                    )
                except ValueError:
                    continue
                chip_airs.append((cand, air))
        eligible = [
            (cand, estimate)
            for cand, air in chip_airs
            for estimate in [evaluate_kernel_cost(air, cand["dispatch"], wls, c_prof, family=fam)]
            if estimate.eligible_for_ranking
        ]
        if eligible:
            per_silicon_map[cid] = min(eligible, key=lambda pair: pair[1].geomean_est_us)[0]["label"]

    rendered_answer = (
        f"{(rationale or 'Optimized parameterized Metal kernel.').strip()}\n\n"
        f"```metal\n{winner['code'].strip()}\n```\n\n"
        f"```json\n{json.dumps(winner['dispatch'])}\n```\n"
    )
    return rendered_answer, {
        "autotune_applied": True,
        "num_candidates": len(candidates),
        "num_compiling_valid": len(valid_ranked),
        "selected": winner["label"],
        "selected_est_us": valid_ranked[0]["est_us"],
        "per_silicon_best": per_silicon_map,
    }


def build_turn1_messages(task: dict[str, Any], arm: str) -> list[dict[str, str]]:
    msgs = copy.deepcopy(task["prompt_messages"])
    if arm == "arm0_raw":
        return msgs

    dossier = render_synthesis_dossier(
        task["baseline_source"],
        task["baseline_dispatch"],
        task.get("workloads") or [],
        ["m4_pro_14c"],
        family=task.get("family") or "",
        function_name=task.get("function_name"),
    )
    extra = (
        "\n\n---\n"
        "### Baseline Kernel Hardware & Roofline Analysis (`Metal X-Ray`)\n"
        "Use the static AIR compiler forensics and target chip rules below to design your kernel:\n\n"
        f"```text\n{dossier}\n```\n"
        + MSL_CHECKLIST_FOOTER
    )
    if arm == "arm2_xray_autotune":
        extra += AUTOTUNE_PROMPT_ADDENDUM

    msgs[-1]["content"] = msgs[-1]["content"].rstrip() + extra
    return msgs


def needs_turn2(score_row: dict[str, Any]) -> bool:
    """Trigger Turn 2 unless Turn 1 is already `correct` AND comfortably fast (`>=1.50x`, `min>=1.05x`)."""
    if score_row.get("status") != "correct":
        return True
    sp = float(score_row.get("speedup") or 0.0)
    mn = float(score_row.get("min_speedup") or 0.0)
    return sp < 1.50 or mn < 1.05


def is_verified_fast_m4(score_row: dict[str, Any]) -> bool:
    return (
        score_row.get("status") == "correct"
        and float(score_row.get("speedup") or 0.0) >= M4_CALIBRATED_FAST_MARGIN
        and float(score_row.get("min_speedup") or 0.0) >= 1.00
    )


def _not_scored_feedback(status: str, error: str) -> str:
    return (
        f"Your Metal kernel could not be scored (`{status}`: `{error[:300]}`), so its correctness and speed are unknown. "
        "Check dispatch sizes, buffer indices, and that every loop ends. "
        "Output one complete ```metal``` block and one ```json``` dispatch block."
    )


def build_turn2_messages(
    turn1_msgs: list[dict[str, str]],
    turn1_visible: str,
    score_row: dict[str, Any],
    task: dict[str, Any],
    arm: str,
) -> list[dict[str, str]]:
    msgs = copy.deepcopy(turn1_msgs)
    msgs.append({"role": "assistant", "content": turn1_visible})

    st = score_row.get("status") or "error"
    err_txt = clean_compiler_err(str(score_row.get("error") or ""))

    if arm == "arm0_raw":
        if st == "compile_error":
            fb = (
                "Your Metal kernel failed to compile:\n\n"
                f"```\n{err_txt}\n```\n\n"
                "Fix the compilation error while preserving the exact kernel name, buffer ABI, and numerical contract. "
                "Output one complete ```metal``` block and one ```json``` dispatch block."
            )
        elif st == "parse_error":
            fb = (
                f"Your response could not be parsed (`{err_txt}`). "
                "Output brief text, exactly ONE complete ```metal``` code block, and ONE ```json``` dispatch block (`threads` and `grid`)."
            )
        elif st == "incorrect":
            fb = (
                f"Your Metal kernel compiled and ran, but failed numerical correctness against the reference (`{err_txt[:300]}`). "
                "Carefully check boundary/tail guards on odd shapes, memory strides/layouts, shared-memory barriers, and FP32 accumulation. "
                "Output one complete ```metal``` block and one ```json``` dispatch block."
            )
        elif st != "correct":
            fb = _not_scored_feedback(st, err_txt)
        else:
            wls = score_row.get("workloads") or []
            wl_lines = [
                f"  - {w.get('workload')}: cand={w.get('cand_us',0):.1f}us vs base={w.get('base_us',0):.1f}us ({w.get('speedup',0):.2f}x)"
                for w in wls
            ]
            fb = (
                f"Your kernel is numerically correct, with geomean speedup={float(score_row.get('speedup') or 0):.2f}x "
                f"(min_speedup={float(score_row.get('min_speedup') or 0):.2f}x) on Apple M4 Pro:\n"
                + "\n".join(wl_lines)
                + "\n\nOptimize memory coalescing, SIMD/threadgroup reductions, or tiling to achieve higher speedup across all shapes "
                "without breaking correctness. Output one complete ```metal``` block and one ```json``` dispatch block."
            )
        msgs.append({"role": "user", "content": fb})
        return msgs

    # Arm 1 & Arm 2: Rich `Metal X-Ray` compiler / AIR / Roofline diagnostics!
    try:
        cand_code, cand_disp, _ = parse_kbench_response(turn1_visible)
    except Exception:
        cand_code, cand_disp = "", {"threads": [64, 1, 1], "grid": [1, 1, 1]}

    if st == "compile_error":
        hints = build_msl_hints(err_txt)
        fb = (
            "Your Turn-1 Metal kernel failed to compile:\n\n"
            f"```\n{err_txt}\n```\n\n"
            f"### MSL Compiler Fix Rules\n{hints}\n"
            + MSL_CHECKLIST_FOOTER
        )
    elif st == "parse_error":
        fb = (
            f"Your Turn-1 response failed block parsing (`{err_txt}`). "
            "Keep reasoning concise and emit ONE complete ```metal``` block and ONE ```json``` dispatch block."
        )
    elif st == "incorrect":
        cand_dossier = (
            render_synthesis_dossier(
                cand_code,
                cand_disp,
                task.get("workloads") or [],
                ["m4_pro_14c"],
                family=task.get("family") or "",
                function_name=task.get("function_name"),
            )
            if cand_code else ""
        )
        fb = (
            f"Your Turn-1 Metal kernel compiled, but failed numerical verification (`{err_txt[:320]}`).\n\n"
            "### Common Numerical Bug Patterns to Audit Immediately\n"
            "- **Cross-SIMD Reduction Bug**: If reducing `threadgroup float red[NSG]`, did you write `(tid < NSG)` instead of "
            "`(lane < NSG)` before `simd_sum`? `(tid < NSG)` leaves `sg >= 1` with `0.0f`!\n"
            "- **Non-Multiple / Prime Tail Shapes**: Check `cases` for odd dimensions (`cols=31, 129`, prime `M`/`N`/`K`); "
            "never do unguarded `float4`/`half4` loads/stores past array bounds.\n"
            "- **Layout / Stride Convention**: Re-verify exact input strides (`nb*`), quantization block scale/nibble order, "
            "and missing `threadgroup_barrier(mem_flags::mem_threadgroup)` before reading shared arrays.\n\n"
            f"### Turn-1 AIR Static Inspection\n```text\n{cand_dossier}\n```\n"
        )
    elif st != "correct":
        fb = _not_scored_feedback(st, err_txt)
    else:
        cand_dossier = render_synthesis_dossier(
            cand_code,
            cand_disp,
            task.get("workloads") or [],
            ["m4_pro_14c"],
            family=task.get("family") or "",
            function_name=task.get("function_name"),
            measured_score_row=score_row,
        )
        fb = (
            f"Your Turn-1 kernel passed correctness (`geomean={float(score_row.get('speedup') or 0):.2f}x`, "
            f"`min={float(score_row.get('min_speedup') or 0):.2f}x`), and `Metal X-Ray` identified remaining hardware headroom:\n\n"
            f"```text\n{cand_dossier}\n```\n\n"
            "Address the flagged bottleneck(s) (especially the worst-speedup workload and any core underfill, scalar loads, "
            "or missing `simdgroup_matrix` / register tiling) while strictly preserving correctness."
        )

    if arm == "arm2_xray_autotune":
        fb += AUTOTUNE_PROMPT_ADDENDUM

    msgs.append({"role": "user", "content": fb})
    return msgs


# ---------------------------------------------------------------------------
# Generation & Polite Micro-Chunked Remote M4 Pro Scoring
# ---------------------------------------------------------------------------

def generate_chat_batch(
    requests_list: list[dict[str, Any]],
    *,
    model: str,
    base_url: str,
    api_key: str,
    max_tokens: int = 8192,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Run parallel OpenAI-compatible chat completions on DeepInfra."""
    results: list[dict[str, Any] | None] = [None] * len(requests_list)

    def _call_one(idx_item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        idx, req_item = idx_item
        body = {
            "model": model,
            "messages": req_item["messages"],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "seed": 1017,
        }
        try:
            resp, dt = post_chat(base_url, api_key, body, timeout_s=300.0, max_retries=3)
            if not resp.get("choices"):
                raise ValueError(f"response without choices: {str(resp.get('error') or resp)[:300]}")
            choice = resp["choices"][0]
            msg = choice.get("message") or {}
            raw_content = msg.get("content") or ""
            raw_reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
            vis, reas = split_think_tags(raw_content, raw_reason)
            return idx, {
                **req_item,
                "ok": True,
                "wall_s": round(dt, 2),
                "finish_reason": choice.get("finish_reason"),
                "raw_visible": vis.strip(),
                "reasoning_len_chars": len(reas),
            }
        except Exception as exc:
            return idx, {
                **req_item,
                "ok": False,
                "error": str(exc),
                "raw_visible": "",
            }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_call_one, (i, r)) for i, r in enumerate(requests_list)]
        for fut in as_completed(futs):
            idx, out = fut.result()
            results[idx] = out
            print(
                f"  [GEN {model.split('/')[-1]}] {out['arm']} T{out['turn']} {out['task_id']}: "
                f"ok={out.get('ok')} finish={out.get('finish_reason')} wall={out.get('wall_s')}s",
                flush=True,
            )

    return [r for r in results if r is not None]


def generate_complete_batch(requests_list: list[dict[str, Any]], **options: Any) -> list[dict[str, Any]]:
    """Generate every answer, or raise: a failed API call is not an answer and must never be scored as one."""
    gens = generate_chat_batch(requests_list, **options)
    failed = [i for i, g in enumerate(gens) if not g["ok"]]
    if failed:
        print(f"  [GEN] {len(failed)} API calls failed; trying these once more", flush=True)
        for i, again in zip(failed, generate_chat_batch([requests_list[i] for i in failed], **options)):
            gens[i] = again
    errors = [f"{g['arm']} T{g['turn']} {g['task_id']}: {g['error']}" for g in gens if not g["ok"]]
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(gens)} API calls failed, so this batch was not scored: "
                           + "; ".join(errors[:5]))
    return gens


def _wait_until_mini_idle(max_wait_s: int = 180) -> None:
    """Polite yield: if `week_supervisor.py` currently holds `gpu-lock.sh` on `m4-mini`, wait cleanly."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        p = subprocess.run(
            [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", MINI_HOST,
                "$HOME/experiments/sushi/scripts/gpu-lock.sh status 2>/dev/null | head -n 1",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        st = (p.stdout or "").strip().lower()
        if p.returncode == 0 and (st == "free" or not st):
            return
        print(f"  [polite-yield] m4-mini lock busy ({st}); sleeping 6s...", flush=True)
        time.sleep(6.0)


MISSING_SCORE_ROW = {"status": "harness_error", "error": "missing score row"}


def score_candidates_polite_m4(
    items_to_score: list[dict[str, Any]],
    cache_path: Path,
    work_dir: Path,
    *,
    chunk_size: int = 4,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Score `(task_id, visible_answer)` items on `m4-mini.local` in micro-locked chunks of `<= 4`."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    score_cache: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        try:
            score_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            score_cache = {}
        # Earlier versions kept a lost score row as the result of that answer.
        score_cache = {k: v for k, v in score_cache.items() if v != MISSING_SCORE_ROW}

    # Deduplicate by `task_id + sha256(visible_answer)`
    pending_by_key: dict[str, dict[str, Any]] = {}
    for it in items_to_score:
        tid = it["task_id"]
        vis = it["visible_answer"]
        ans_sha = sha256_text(vis)
        ck = f"{tid}:{ans_sha}"
        if ck not in score_cache and ck not in pending_by_key:
            pending_by_key[ck] = {"cache_key": ck, "task_id": tid, "visible_answer": vis, "prompt_sha256": it["prompt_sha256"]}

    pending_list = list(pending_by_key.values())
    print(f"  [M4 Scorer] {len(items_to_score)} total items -> {len(pending_list)} unique uncached kernels to score", flush=True)

    for start in range(0, len(pending_list), chunk_size):
        chunk = pending_list[start : start + chunk_size]
        chunk_id = f"xray_c{int(time.time())}_{start}"
        local_chunk_dir = work_dir / "score_chunks" / chunk_id
        local_chunk_dir.mkdir(parents=True, exist_ok=True)
        gen_file = local_chunk_dir / "generations.jsonl"

        with gen_file.open("w", encoding="utf-8") as f:
            for idx, item in enumerate(chunk):
                row = {
                    "label": chunk_id,
                    "task_id": item["task_id"],
                    "sample_idx": idx,
                    "seed": 1017,
                    "passes": 1,
                    "pack": "xray-eval",
                    "temperature": 0.0,
                    "max_tokens": 8192,
                    "prompt_sha256": item["prompt_sha256"],
                    "request_sha256": sha256_text(item["cache_key"]),
                    "finish_reason": "stop",
                    "generation_infra_error": None,
                    "raw_message": {},
                    "reasoning_text": "",
                    "visible_answer": item["visible_answer"],
                }
                f.write(json.dumps(row, sort_keys=True) + "\n")

        _wait_until_mini_idle()
        remote_dir = f"{MINI_EXT_ROOT}/runs/xray-mini-score/{chunk_id}"
        remote_tmp = f"{MINI_EXT_ROOT}/tmp_{chunk_id}"
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", MINI_HOST, f"mkdir -p {shlex.quote(remote_dir)} {shlex.quote(remote_tmp)}"],
            check=True,
            timeout=20,
        )
        subprocess.run(
            ["rsync", "-az", str(gen_file), f"{MINI_HOST}:{remote_dir}/generations.jsonl"],
            check=True,
            timeout=30,
        )
        remote_cmd = (
            f"cd {shlex.quote(MINI_EXT_ROOT)} && "
            f"TMPDIR={shlex.quote(remote_tmp)} GPU_LOCK_SH=$HOME/experiments/sushi/scripts/gpu-lock.sh "
            f"python3 eval_kbench.py score runs/xray-mini-score/{shlex.quote(chunk_id)} "
            f"--label {shlex.quote(chunk_id)} --host-name m4-mini && "
            f"rm -rf runs/xray-mini-score/{shlex.quote(chunk_id)}/score_spool {shlex.quote(remote_tmp)}"
        )
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", MINI_HOST, remote_cmd],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        local_scores_file = local_chunk_dir / "scores.jsonl"
        subprocess.run(
            ["rsync", "-az", f"{MINI_HOST}:{remote_dir}/scores.jsonl", str(local_scores_file)],
            check=True,
            timeout=30,
        )
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", MINI_HOST, f"rm -rf {shlex.quote(remote_dir)}"],
            check=False,
            timeout=20,
        )

        scored_rows = {
            int(r["sample_idx"]): r
            for r in (json.loads(ln) for ln in local_scores_file.read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        for idx, item in enumerate(chunk):
            if idx not in scored_rows:
                continue
            sc = scored_rows[idx]
            score_cache[item["cache_key"]] = sc
            print(
                f"    [scored M4 Pro] {item['task_id']}: status={sc.get('status')} "
                f"sp={float(sc.get('speedup') or 0.0):.2f}x min={float(sc.get('min_speedup') or 0.0):.2f}x",
                flush=True,
            )

        cache_path.write_text(json.dumps(score_cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        missing = [item["task_id"] for idx, item in enumerate(chunk) if idx not in scored_rows]
        if missing:
            raise RuntimeError("the scorer returned no row for " + ", ".join(missing)
                               + "; the other scores are cached, so run the experiment again")

    out_map: dict[tuple[str, str], dict[str, Any]] = {}
    for it in items_to_score:
        tid = it["task_id"]
        ans_sha = sha256_text(it["visible_answer"])
        out_map[(tid, ans_sha)] = score_cache[f"{tid}:{ans_sha}"]
    return out_map


def choose_committed_outcome(t1_score: dict[str, Any], t2_score: dict[str, Any] | None) -> tuple[dict[str, Any], int]:
    """Commit-if-better rule used by real iterative kernel optimizers (identical across all 3 arms)."""
    if t2_score is None:
        return t1_score, 1
    s1_ok = t1_score.get("status") == "correct"
    s2_ok = t2_score.get("status") == "correct"
    if s2_ok and not s1_ok:
        return t2_score, 2
    if s1_ok and not s2_ok:
        return t1_score, 1
    if s1_ok and s2_ok:
        if float(t2_score.get("speedup") or 0.0) >= float(t1_score.get("speedup") or 0.0):
            return t2_score, 2
        return t1_score, 1
    # Neither correct: prefer compiling over non-compiling
    prio = {"incorrect": 3, "compile_error": 2, "parse_error": 1}
    if prio.get(t2_score.get("status", ""), 0) >= prio.get(t1_score.get("status", ""), 0):
        return t2_score, 2
    return t1_score, 1


def summarize_arm(records: list[dict[str, Any]], key_field: str) -> dict[str, Any]:
    n = len(records)
    comp = sum(1 for r in records if r[key_field].get("status") not in ("parse_error", "compile_error", "harness_error"))
    corr_sps = [float(r[key_field].get("speedup") or 0.0) for r in records if r[key_field].get("status") == "correct"]
    vfast = sum(1 for r in records if is_verified_fast_m4(r[key_field]))
    # Bounded log-speedup utility matching `METAL_KERNEL_LOOP_PLAN.md` §8.5
    utils = []
    for r in records:
        sc = r[key_field]
        if sc.get("status") != "correct":
            utils.append(-1.0)
        else:
            sp = max(1e-3, float(sc.get("speedup") or 0.0))
            clipped = max(-1.0 / 3.0, min(1.0, math.log(sp) / math.log(4.0)))
            utils.append(0.25 + 0.75 * clipped)
    geomean_corr = math.exp(sum(math.log(max(1e-3, x)) for x in corr_sps) / len(corr_sps)) if corr_sps else 0.0
    return {
        "n_tasks": n,
        "compile_ok": f"{comp}/{n} ({100.0*comp/max(1,n):.1f}%)",
        "correct": f"{len(corr_sps)}/{n} ({100.0*len(corr_sps)/max(1,n):.1f}%)",
        "verified_fast_m4": f"{vfast}/{n} ({100.0*vfast/max(1,n):.1f}%)",
        "verified_fast_count": vfast,
        "correct_count": len(corr_sps),
        "compile_count": comp,
        "median_correct_speedup": round(median(corr_sps), 3) if corr_sps else 0.0,
        "geomean_correct_speedup": round(geomean_corr, 3),
        "bounded_utility": round(sum(utils) / max(1, n), 4),
    }


def run_model_experiment(
    model_id: str,
    tasks: list[tuple[dict[str, Any], str]],
    out_dir: Path,
    *,
    base_url: str,
    api_key: str,
    workers: int = 8,
) -> dict[str, Any]:
    arms = ["arm0_raw", "arm1_xray_dossier", "arm2_xray_autotune"]
    slug = model_id.split("/")[-1].lower().replace(".", "_")
    model_dir = out_dir / slug
    model_dir.mkdir(parents=True, exist_ok=True)
    state_file = model_dir / "trajectories.json"
    cache_path = out_dir / "m4_score_cache.json"

    if state_file.is_file():
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        if saved.get("completed"):
            print(f"Loaded completed trajectory state for {model_id} from {state_file}", flush=True)
            return saved

    # --- Turn 1 Generation ---
    t1_reqs = []
    for arm in arms:
        for task, stratum in tasks:
            t1_reqs.append(
                {
                    "arm": arm,
                    "turn": 1,
                    "task_id": task["task_id"],
                    "stratum": stratum,
                    "prompt_sha256": task["prompt_sha256"],
                    "messages": build_turn1_messages(task, arm),
                }
            )

    print(f"\n=== [{model_id}] Turn 1 Generation ({len(t1_reqs)} calls across 3 arms) ===", flush=True)
    t1_gens = generate_complete_batch(t1_reqs, model=model_id, base_url=base_url, api_key=api_key, workers=workers)
    tasks_map = {t["task_id"]: t for t, _ in tasks}

    # Apply zero-oracle static specialization selector on `arm2_xray_autotune`
    for g in t1_gens:
        clean_vis, t_specs = strip_tuning_block(g["raw_visible"])
        if g["arm"] == "arm2_xray_autotune" and t_specs:
            sel_vis, meta = select_best_autotune_variant(clean_vis, t_specs, tasks_map[g["task_id"]])
            g["visible_answer"] = sel_vis
            g["autotune_meta"] = meta
        else:
            g["visible_answer"] = clean_vis
            g["autotune_meta"] = {"autotune_applied": False}

    # --- Turn 1 Polite M4 Pro Scoring ---
    print(f"\n=== [{model_id}] Turn 1 Scoring on m4-mini (M4 Pro) ===", flush=True)
    t1_score_map = score_candidates_polite_m4(t1_gens, cache_path, out_dir)
    for g in t1_gens:
        g["t1_score"] = t1_score_map[(g["task_id"], sha256_text(g["visible_answer"]))]

    # --- Turn 2 Repair / Speed Optimization Generation ---
    t2_reqs = []
    for g in t1_gens:
        if needs_turn2(g["t1_score"]):
            task = tasks_map[g["task_id"]]
            t2_msgs = build_turn2_messages(g["messages"], g["visible_answer"], g["t1_score"], task, g["arm"])
            t2_reqs.append(
                {
                    "arm": g["arm"],
                    "turn": 2,
                    "task_id": g["task_id"],
                    "stratum": g["stratum"],
                    "prompt_sha256": g["prompt_sha256"],
                    "messages": t2_msgs,
                }
            )

    print(f"\n=== [{model_id}] Turn 2 Iterative Optimization ({len(t2_reqs)} unsolved/suboptimal items) ===", flush=True)
    t2_gens = generate_complete_batch(t2_reqs, model=model_id, base_url=base_url, api_key=api_key, workers=workers) if t2_reqs else []
    for g in t2_gens:
        clean_vis, t_specs = strip_tuning_block(g["raw_visible"])
        if g["arm"] == "arm2_xray_autotune" and t_specs:
            sel_vis, meta = select_best_autotune_variant(clean_vis, t_specs, tasks_map[g["task_id"]])
            g["visible_answer"] = sel_vis
            g["autotune_meta"] = meta
        else:
            g["visible_answer"] = clean_vis
            g["autotune_meta"] = {"autotune_applied": False}

    if t2_gens:
        print(f"\n=== [{model_id}] Turn 2 Scoring on m4-mini (M4 Pro) ===", flush=True)
        t2_score_map = score_candidates_polite_m4(t2_gens, cache_path, out_dir)
        for g in t2_gens:
            g["t2_score"] = t2_score_map[(g["task_id"], sha256_text(g["visible_answer"]))]

    t2_by_key = {(g["arm"], g["task_id"]): g for g in t2_gens}

    # Assemble paired per-arm records
    arm_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    for g1 in t1_gens:
        key = (g1["arm"], g1["task_id"])
        g2 = t2_by_key.get(key)
        t2_sc = g2["t2_score"] if g2 else None
        final_sc, chosen_turn = choose_committed_outcome(g1["t1_score"], t2_sc)
        arm_records[g1["arm"]].append(
            {
                "task_id": g1["task_id"],
                "stratum": g1["stratum"],
                "t1_score": g1["t1_score"],
                "t2_score": t2_sc,
                "final_score": final_sc,
                "chosen_turn": chosen_turn,
                "t1_autotune": g1.get("autotune_meta"),
                "t2_autotune": g2.get("autotune_meta") if g2 else None,
            }
        )

    summary = {
        "model": model_id,
        "completed": True,
        "turn1_summary": {a: summarize_arm(arm_records[a], "t1_score") for a in arms},
        "final_2turn_summary": {a: summarize_arm(arm_records[a], "final_score") for a in arms},
        "records": arm_records,
    }
    state_file.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/xray_ab_eval")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.3-Flash"],
    )
    ap.add_argument("--base-url", default="https://api.deepinfra.com/v1/openai")
    ap.add_argument("--env-file", type=Path, default=Path("../pi-review-bot/.env"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    api_key = load_api_key(args.env_file)
    dev40_path = REPO_ROOT / "runs/metal-kernel-data-export/data/tasks/dev-000.jsonl"
    dev40_by_id = {
        r["task_id"]: r
        for r in (json.loads(ln) for ln in dev40_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    panel_tasks = [(dev40_by_id[tid], stratum) for tid, stratum in STRATIFIED_DEV16]

    all_results: dict[str, Any] = {}
    for m in args.models:
        res = run_model_experiment(
            m,
            panel_tasks,
            args.out_dir,
            base_url=args.base_url,
            api_key=api_key,
            workers=args.workers,
        )
        all_results[m] = {
            "turn1_summary": res["turn1_summary"],
            "final_2turn_summary": res["final_2turn_summary"],
        }

    report_path = REPO_ROOT / "configs/xray_gate4_single_kernel_results.json"
    report_path.write_text(json.dumps(all_results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n=== GATE 4 SINGLE-KERNEL 3-ARM SUMMARY ===")
    print(json.dumps(all_results, indent=2))
    print(f"Saved summary to {report_path}")


if __name__ == "__main__":
    main()
