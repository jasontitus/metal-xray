"""Adversarial & regression unit tests for metal-xray smoothness upgrades:
1. Split-quarantined IR vault (`ir_vault.py`) with benchmark-leakage hard override
2. Metal 4 / MPP seam auditor (`--metal4-audit`) & `Apple9/10` capability routing
3. Structured Turn-2 LLM counterexample & PSO/AIR mechanism-delta feedback (`--llm-feedback`)
4. Active-window VM/SSD demand-paging clamp detection (`IO_PAGING_CLAMPED`)
5. Backend-agnostic Two-Stage Lazy Best-of-k + Counterexample Repair (`llm_optimizer.py` / `metal-xray optimize`)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import (
    IR_VAULT_SCHEMA,
    append_ir_vault_record,
    audit_metal4_kernel_seams,
    cli,
    filter_metal4_capable_hosts,
    format_diff_test_llm_feedback,
    format_pick_llm_feedback,
    is_quarantined_identifier,
    requires_metal4_mpp,
    run_lazy_best_of_k_metal_optimization,
)
from metal_xray.diff_tester import DiffTestVerdict
from metal_xray.llm_optimizer import default_temperature_ladder, extract_msl_candidate
from metal_xray.stream_xray import analyze_stream_timeline, parse_timeline_jsonl
from metal_xray.thermal_guard import parse_vm_stat_output, summarize_vm_paging_delta


BASE_KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void scale_rows(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    y[tid] = x[tid] * 2.0f;
}
"""

SLOW_TG_KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void scale_rows(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    threadgroup float scratch[32][32];
    for (uint s = 0; s < 2; ++s) {
        scratch[lid % 32][0] = x[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    y[tid] = scratch[lid % 32][0] * 2.0f;
}
"""

FAST_VEC_KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void scale_rows(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    // Optimized coalesced path
    float v = x[tid];
    y[tid] = fma(v, 2.0f, 0.0f);
}
"""


class TestMetalXRaySmoothnessUpgrades(unittest.TestCase):
    def test_ir_vault_default_quarantine_holdout_override_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "ir_vault.jsonl"

            # 1. Refuses non-bit-exact, contended, or < min_speedup records
            r_contended = append_ir_vault_record(
                vault, domain="metal", task_id="custom_op", baseline_code=BASE_KERNEL,
                winner_code=FAST_VEC_KERNEL, speedup_x=2.0, parity_passed=True, bit_exact=True, contended=True,
            )
            self.assertFalse(r_contended["emitted"])
            self.assertEqual(r_contended["reason"], "contended_measurement_refused")

            r_slow = append_ir_vault_record(
                vault, domain="metal", task_id="custom_op", baseline_code=BASE_KERNEL,
                winner_code=FAST_VEC_KERNEL, speedup_x=1.01, parity_passed=True, bit_exact=True, min_speedup=1.15,
            )
            self.assertFalse(r_slow["emitted"])

            # 2. Default split is unspecified_quarantine (training_eligible=False) and scrubs /Users/<user>
            r_def = append_ir_vault_record(
                vault, domain="metal", task_id="custom_scale", baseline_code=BASE_KERNEL,
                winner_code=FAST_VEC_KERNEL, speedup_x=1.85, parity_passed=True, bit_exact=True,
                source_path="/Users/alice/projects/kernels/scale.metal", hardware_id="m2_max_38c",
            )
            self.assertTrue(r_def["emitted"])
            self.assertFalse(r_def["training_eligible"])
            self.assertEqual(r_def["split"], "unspecified_quarantine")

            # 3. Duplicate emission is skipped cleanly
            r_dup = append_ir_vault_record(
                vault, domain="metal", task_id="custom_scale", baseline_code=BASE_KERNEL,
                winner_code=FAST_VEC_KERNEL, speedup_x=1.90, parity_passed=True, bit_exact=True,
                source_path="/Users/alice/projects/kernels/scale.metal", hardware_id="m2_max_38c",
            )
            self.assertFalse(r_dup["emitted"])
            self.assertTrue(r_dup["duplicate"])

            # 4. Adversarial holdout leak attempt: split="train" on dev40 / val_m3 / holdout MUST force training_eligible=False!
            self.assertTrue(is_quarantined_identifier("kbench_eval/dev40/layernorm_f16"))
            self.assertTrue(is_quarantined_identifier("/tmp/val_m3_36/kern.metal"))
            self.assertTrue(is_quarantined_identifier("val_m4_20::gemm"))
            r_leak = append_ir_vault_record(
                vault, domain="metal", task_id="dev40/layernorm_f16", baseline_code=BASE_KERNEL,
                winner_code=FAST_VEC_KERNEL, speedup_x=3.10, parity_passed=True, bit_exact=True,
                split="train", hardware_id="m5_max_40c",
            )
            self.assertTrue(r_leak["emitted"])
            self.assertEqual(r_leak["split"], "eval_quarantine")
            self.assertFalse(r_leak["training_eligible"])
            self.assertEqual(r_leak["quarantine_reason"], "detected_eval_or_holdout_identifier")

            # 5. Clean train task with explicit split="train" IS training_eligible=True
            r_train = append_ir_vault_record(
                vault, domain="metal", task_id="prod_repo/rms_fused", baseline_code=BASE_KERNEL,
                winner_code=FAST_VEC_KERNEL, speedup_x=2.25, parity_passed=True, bit_exact=True,
                split="train", hardware_id="m5_max_40c",
            )
            self.assertTrue(r_train["emitted"])
            self.assertTrue(r_train["training_eligible"])

            rows = [json.loads(line) for line in vault.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["schema"], IR_VAULT_SCHEMA)
            self.assertEqual(rows[0]["source_path"], "$HOME/projects/kernels/scale.metal")

    def test_metal4_seam_auditor_and_capability_host_routing(self) -> None:
        # Comment-only mention must NOT trigger Metal 4 requirement
        comment_msl = "// Maybe try cooperative_tensor or matmul2d later\n" + BASE_KERNEL
        self.assertFalse(requires_metal4_mpp(comment_msl))

        # Broken Metal 4 kernel: missing headers, metal3.1, threadgroup cooperative_tensor, underlaunched 64 < 4*32, mixed simdgroup_matrix
        bad_m4 = """#include <metal_stdlib>
using namespace metal;
kernel void bad_m4_gemm(device half* out [[buffer(0)]]) {
    threadgroup cooperative_tensor<half, 16, 16> bad_tg;
    simdgroup_matrix<half, 8, 8> legacy_frag;
    matmul2d_descriptor desc(32, 32, 32);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor_inline<device half, 2> t_out(out, 32, 32);
}
"""
        self.assertTrue(requires_metal4_mpp(bad_m4))
        rep_bad = audit_metal4_kernel_seams(bad_m4, metal_std="metal3.1", dispatch={"threads": [64, 1, 1], "grid": [1, 1, 1]})
        self.assertFalse(rep_bad["ok"])
        codes = {iss["code"] for iss in rep_bad["issues"]}
        self.assertIn("MISSING_METAL_TENSOR_INCLUDE", codes)
        self.assertIn("MISSING_MPP_MATMUL2D_INCLUDE", codes)
        self.assertIn("METAL4_STD_TOO_LOW", codes)
        self.assertIn("COOPERATIVE_TENSOR_THREADGROUP_STORAGE", codes)
        self.assertIn("EXECUTION_SIMDGROUPS_UNDERLAUNCH", codes)
        self.assertIn("MIXED_LEGACY_SIMDGROUP_MATRIX_AND_COOP_TENSOR", codes)

        good_m4 = """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void good_m4_gemm(device half* out [[buffer(0)]]) {
    matmul2d_descriptor desc(32, 32, 32);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<half>();
    tensor_inline<device half, 2> t_out(out, 32, 32);
}
"""
        rep_good = audit_metal4_kernel_seams(good_m4, metal_std="metal4.0", dispatch={"threads": [128, 1, 1], "grid": [1, 1, 1]})
        self.assertTrue(rep_good["ok"])
        self.assertTrue(rep_good["all_seams_safe"])

        # Capability-aware host routing
        cmap = {"m1-box": "m1_ultra_64c", "m2-box": "m2_max_38c", "m4-box": "m4_pro_14c", "m5-box": "m5_max_40c"}
        routed, skipped = filter_metal4_capable_hosts(
            ("m1-box", "m2-box", "m4-box", "m5-box"), requires_m4=True, chip_map=cmap
        )
        self.assertEqual(routed, ("m4-box", "m5-box"))
        self.assertEqual(len(skipped), 2)

        # Explicit single incapable host MUST fail loudly rather than silently switching hosts
        with self.assertRaisesRegex(ValueError, "does not support Metal 4"):
            filter_metal4_capable_hosts(("m2-box",), requires_m4=True, explicit_single_host=True, chip_map=cmap)

    def test_structured_turn2_counterexample_and_pso_delta_feedback(self) -> None:
        # 1. Odd-tail counterexample with exact 2D coordinate decomposition (5 * 37 == 185)
        verdict_tail = DiffTestVerdict(
            ok=True,
            parity_passed=False,
            bug_category="TAIL_BOUNDS_MASK_BUG",
            diagnostic_summary="PASSED aligned shape {'M': 16, 'N': 64}, FAILED odd-tail {'M': 5, 'N': 37}",
            aligned_shape={"M": 16, "N": 64},
            odd_shape={"M": 5, "N": 37},
            case_results=[
                {"case": "sample", "shape": {"M": 16, "N": 64}, "response": {"results": [{"ok": True, "parity_ok": True}, {"ok": True, "parity_ok": True}]}},
                {
                    "case": "odd_tail",
                    "shape": {"M": 5, "N": 37},
                    "response": {
                        "results": [
                            {"ok": True, "parity_ok": True},
                            {
                                "ok": True,
                                "parity_ok": False,
                                "total_checked_elems": 185,
                                "mismatch_count": 1,
                                "max_abs_diff": 0.75,
                                "unwritten_poison_count": 1,
                                "oob_write_count": 0,
                                "nan_count": 0,
                                "first_mismatches": [{"flat_idx": 184, "cand_val": 0.0, "ref_val": 0.75, "kind": "poison_unwritten"}],
                            },
                        ]
                    },
                },
            ],
        )
        fb_tail = format_diff_test_llm_feedback(
            verdict_tail, baseline_source=BASE_KERNEL, candidate_source=FAST_VEC_KERNEL,
            function_name="scale_rows", chip="m2_max_38c", reflect_pso=False,
        )
        self.assertIn("TAIL_BOUNDS_MASK_BUG", fb_tail)
        self.assertIn("Cases Passed Before Failure (1)", fb_tail)
        self.assertIn("row_major_2d(M=4, N=36)", fb_tail)
        self.assertIn("linear_sg=5, lane=24", fb_tail)
        self.assertIn("candidate produced `0.0` vs reference `0.75`", fb_tail)

        # 2. 3D shape where M*N != total_checked_elems must NOT emit bogus 2D coordinates
        verdict_tail.case_results[1]["shape"] = {"B": 2, "M": 5, "N": 37}
        verdict_tail.case_results[1]["response"]["results"][1]["total_checked_elems"] = 370
        fb_3d = format_diff_test_llm_feedback(verdict_tail, reflect_pso=False)
        self.assertNotIn("row_major_2d", fb_3d)

        # 3. Correct-but-slow kernel with 4 KiB+ threadgroup bloat, inner-loop barriers, and stride-64B bank conflict
        verdict_slow = DiffTestVerdict(
            ok=True, parity_passed=True, bug_category="NONE",
            diagnostic_summary="Passed all cases.", measured_speedup_vs_baseline=0.52,
        )
        fb_slow = format_diff_test_llm_feedback(
            verdict_slow, baseline_source=BASE_KERNEL, candidate_source=SLOW_TG_KERNEL,
            function_name="scale_rows", min_speedup=1.15, chip="m2_max_38c", reflect_pso=False,
        )
        self.assertIn("CORRECT_BUT_SLOW (0.520x vs baseline", fb_slow)
        self.assertIn("Inner-loop `threadgroup_barrier` count increased", fb_slow)
        self.assertIn("scratch[32, 32]", fb_slow)

        # 4. pick --llm-feedback formatting
        pk_fb = format_pick_llm_feedback(
            {
                "ok": True,
                "winner": "base",
                "baseline_label": "base",
                "speedup_vs_baseline": 1.0,
                "variants": [
                    {"label": "base", "median_us": 40.0, "max_threads_per_tg": 1024, "static_tg_bytes": 4096},
                    {"label": "spilled", "median_us": 85.0, "max_threads_per_tg": 384, "static_tg_bytes": 24576},
                ],
            }
        )
        self.assertIn("Occupancy Cliff", pk_fb)
        self.assertIn("1024 -> 384", pk_fb)
        self.assertIn("Threadgroup SRAM Growth", pk_fb)

    def test_vm_stat_and_stream_io_paging_clamp_detection(self) -> None:
        vm_before_txt = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               12000.
Pages wired down:                        450000.
File-backed pages:                       210000.
Pageins:                                 100000.
Pageouts:                                   500.
Swapins:                                     10.
Swapouts:                                    10.
"""
        vm_quiet_after_txt = vm_before_txt.replace("100000.", "100020.")
        vm_clamped_after_txt = vm_before_txt.replace("100000.", "130000.").replace("Swapins:                                     10.", "Swapins:                                    120.")
        b = parse_vm_stat_output(vm_before_txt)
        q = parse_vm_stat_output(vm_quiet_after_txt)
        c = parse_vm_stat_output(vm_clamped_after_txt)
        self.assertIsNotNone(b)
        d_quiet = summarize_vm_paging_delta(b, q, elapsed_s=5.0)
        self.assertFalse(d_quiet["io_paging_clamped"])
        d_clamp = summarize_vm_paging_delta(b, c, elapsed_s=2.0)
        self.assertTrue(d_clamp["io_paging_clamped"])
        self.assertIn("IO_PAGING_CLAMPED", d_clamp["warning"])

        # stream-analyze timeline SSD clamp detection
        tl_clamped = "\n".join([
            json.dumps({"v": 1, "ts_ns": 0, "dur_ns": 20_000_000, "lane": "gpu", "event": "gpu.pass"}),
            json.dumps({"v": 1, "ts_ns": 20_000_000, "dur_ns": 80_000_000, "lane": "gpu", "event": "gpu.wait_slab", "layer": 24}),
            json.dumps({"v": 1, "ts_ns": 20_000_000, "dur_ns": 80_000_000, "lane": "ssd", "event": "ssd.pread", "bytes": 128 * 1024 * 1024, "layer": 24}),
        ])
        rep_tl = analyze_stream_timeline(parse_timeline_jsonl(tl_clamped))
        self.assertTrue(rep_tl["io_paging_clamped"])
        self.assertIn("IO_PAGING_CLAMPED", rep_tl["io_clamp_diagnosis"])

    def test_lazy_best_of_k_think_stripping_dedup_and_turn2_repair(self) -> None:
        # Must ignore ```metal inside <think> and extract only visible answer
        raw_with_think = (
            "<think>\nLet me draft a broken snippet:\n```metal\nkernel void wrong_fn() {}\n```\n</think>\n"
            "Here is the kernel:\n```metal\n" + FAST_VEC_KERNEL + "```"
        )
        code_ok, meta_ok = extract_msl_candidate(raw_with_think, expected_function="scale_rows")
        self.assertFalse(meta_ok["think_stalled"])
        self.assertIn("fma(v, 2.0f, 0.0f)", code_ok or "")

        # Unclosed <think> stall must NOT extract draft code from inside <think>
        stalled_reply = "<think>Still thinking...\n```metal\n" + FAST_VEC_KERNEL + "```"
        code_stalled, meta_stalled = extract_msl_candidate(stalled_reply, expected_function="scale_rows")
        self.assertIsNone(code_stalled)
        self.assertTrue(meta_stalled["think_stalled"])

        self.assertEqual(default_temperature_ladder(5), [0.0, 0.35, 0.35, 0.35, 0.55])

        # End-to-end 2-turn mock optimization: Turn 1 fails odd-tail -> Turn 2 repairs & logs to IR vault
        buggy_cand = BASE_KERNEL.replace("x[tid] * 2.0f", "(tid < 16 ? x[tid] * 2.0f : 0.0f)")
        replies = iter([
            "<think>unclosed stall...",
            f"```metal\n{BASE_KERNEL}\n```",  # identical to baseline -> deduplicated
            f"```metal\n{buggy_cand}\n```",   # fails odd-tail parity
            f"```metal\n{FAST_VEC_KERNEL}\n```",  # Turn 2 repair winner!
        ])

        def fake_chat(messages, **kwargs):
            # On Turn 2, verify the counterexample feedback was injected into messages!
            if len(messages) >= 4:
                self.assertIn("TAIL_BOUNDS_MASK_BUG", messages[-1]["content"])
            return next(replies)

        def fake_diff(base_src, base_disp, cands, **kwargs):
            c_src = cands[0]["code"]
            if "tid < 16" in c_src:
                return DiffTestVerdict(
                    ok=True, parity_passed=False, bug_category="TAIL_BOUNDS_MASK_BUG",
                    diagnostic_summary="Failed odd-tail N=33",
                    case_results=[{
                        "case": "N=33", "shape": {"N": 33},
                        "response": {"results": [{"ok": True, "parity_ok": True}, {
                            "ok": True, "parity_ok": False, "total_checked_elems": 33, "mismatch_count": 17,
                            "max_abs_diff": 2.0, "first_mismatches": [{"flat_idx": 16, "cand_val": 0.0, "ref_val": 2.0}],
                        }]},
                    }],
                )
            return DiffTestVerdict(
                ok=True, parity_passed=True, bug_category="NONE",
                diagnostic_summary="Confirmed winner", winning_variant_label=cands[0]["label"],
                measured_speedup_vs_baseline=2.35,
            )

        with tempfile.TemporaryDirectory() as tmp:
            kfile = Path(tmp) / "scale_rows.metal"
            kfile.write_text(BASE_KERNEL, encoding="utf-8")
            vault_p = Path(tmp) / "vault.jsonl"
            res = run_lazy_best_of_k_metal_optimization(
                kfile,
                function_name="scale_rows",
                model="mock-xray-model",
                api_base="http://127.0.0.1:11434/v1",
                output_elements="N",
                buffer_elements={0: "N"},
                base_dispatch={"threads": [64, 1, 1], "grid": ["ceil_div(N, 64)", 1, 1]},
                workload={"N": 256},
                k=3,
                turns=2,
                concurrency=1,
                chip="m2_max_38c",
                emit_xray_trace=vault_p,
                trace_split="train",
                chat_fn=fake_chat,
                diff_fn=fake_diff,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["turns_executed"], 2)
            self.assertAlmostEqual(res["best_winner"]["speedup_x"], 2.35)
            self.assertTrue(res["ir_vault"]["emitted"])
            self.assertTrue(res["ir_vault"]["training_eligible"])

    def test_cli_analyze_metal4_audit_and_optimize_parser(self) -> None:
        parser = cli.build_parser()
        ns = parser.parse_args([
            "optimize", "k.metal", "--function", "f", "--model", "m",
            "--api-base", "http://127.0.0.1:8080/v1", "--k", "8",
            "--output-elements", "N", "--buffer-elements", "{\"0\":\"N\"}",
            "--workload", "{\"N\":128}", "--reasoning-budget-tokens", "2048",
        ])
        self.assertEqual(ns.cmd, "optimize")
        self.assertEqual(ns.k, 8)
        self.assertEqual(ns.reasoning_budget_tokens, 2048)

        with tempfile.TemporaryDirectory() as tmp:
            bad_p = Path(tmp) / "bad_m4.metal"
            bad_p.write_text(
                "#include <metal_stdlib>\nusing namespace metal;\n"
                "kernel void f(device half* o [[buffer(0)]]) { matmul2d_descriptor d(16,16,16); }\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["analyze", str(bad_p), "--metal4-audit", "--offline", "--summary"])
            self.assertEqual(rc, 2)
            out = json.loads(buf.getvalue())
            self.assertFalse(out["metal4_seam_audit"]["ok"])


if __name__ == "__main__":
    unittest.main()
