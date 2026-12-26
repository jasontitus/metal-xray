"""Self-contained unit test suite for `metal-xray` v0.2."""
from __future__ import annotations

import re
import struct
import unittest

from metal_xray import (
    OpNode,
    SubgraphDAG,
    TensorEdge,
    classify_mismatch_forensics,
    emit_multi_silicon_dispatch_table,
    eval_grid_dim_checked,
    evaluate_kernel_cost,
    pack_params_struct_hex,
    parse_air_llvm_ir,
    parse_kernel_buffer_signature,
    plan_subgraph_fusion,
    render_compact_turn2_digest,
    render_turn1_guardrails,
    specialize_msl_function_constants,
    synthesize_two_tiny_shapes,
    wrap_mlx_fast_kernel,
)
from metal_xray.cli import build_parser

REORDERED_EXIT_AND_2D_COALESCED_IR = r"""
target triple = "air64_v29-apple-macosx27.2.0"

@_ZZ8row_kernE4smem = internal unnamed_addr addrspace(3) global [32 x float] undef, align 4

define void @row_kern(<4 x half> addrspace(1)* nocapture readonly %0, float addrspace(1)* nocapture writeonly %1, i32 addrspace(2)* nocapture readonly %2, i32 %3) {
  %5 = load i32, i32 addrspace(2)* %2, align 4
  %6 = udiv i32 %3, 32
  %7 = urem i32 %3, 32
  %8 = mul i32 %6, %5
  br label %12

9:
  %10 = zext i32 %6 to i64
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 %10
  store float %18, float addrspace(1)* %11, align 4
  ret void

12:
  %13 = phi float [ 0.000000e+00, %4 ], [ %18, %12 ]
  %14 = phi i32 [ %7, %4 ], [ %19, %12 ]
  %15 = add i32 %8, %14
  %16 = zext i32 %15 to i64
  %17 = getelementptr inbounds <4 x half>, <4 x half> addrspace(1)* %0, i64 %16
  %loadv = load <4 x half>, <4 x half> addrspace(1)* %17, align 8
  %18 = fadd fast float %13, 1.000000e+00
  %19 = add i32 %14, 32
  %20 = icmp ult i32 %19, %5
  br i1 %20, label %12, label %9
}

!air.kernel = !{!0}
!0 = !{void (<4 x half> addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32)* @row_kern, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"x"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"cols"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
"""

STRIDED_GATHER_IR = r"""
target triple = "air64_v29-apple-macosx27.2.0"

define void @gather_kern(float addrspace(1)* nocapture readonly %0, float addrspace(1)* nocapture writeonly %1, i32 %2) {
  br label %4

4:
  %5 = phi i32 [ 0, %3 ], [ %10, %4 ]
  %6 = mul i32 %2, 64
  %7 = add i32 %6, %5
  %8 = zext i32 %7 to i64
  %9 = getelementptr inbounds float, float addrspace(1)* %0, i64 %8
  %v = load float, float addrspace(1)* %9, align 4
  %10 = add i32 %5, 1
  %11 = icmp ult i32 %10, 64
  br i1 %11, label %4, label %12

12:
  ret void
}

!air.kernel = !{!0}
!0 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @gather_kern, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y"}
!5 = !{i32 2, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
"""

SAMPLE_MLX_SERVE_NORM_BODY = r"""
uint tid = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.x;
int cols = Y_shape[1];
float ss = 0.0f;
for (int i = tid; i < D; i += TG) {
    float v = float(Y[row * cols + i]);
    ss += v * v;
}
ss = simd_sum(ss);
float inv = metal::rsqrt(ss / float(D) + 1e-5f);
for (int i = tid; i < D; i += TG) {
    X[row * cols + i] = T(float(Y[row * cols + i]) * inv * float(NW0[i]));
}
"""

# `opt -S` prints a switch over several lines: inside a loop, ahead of a loop, and inside a helper.
SWITCH_IN_LOOP_IR = r"""
target triple = "air64_v29-apple-macosx27.2.0"

declare void @air.wg.barrier(i32, i32)

define void @switch_kern(float addrspace(1)* nocapture readonly %x, float addrspace(1)* nocapture writeonly %y, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %acc = phi float [ 0.0, %entry ], [ %sum, %latch ]
  %kind = and i32 %i, 3
  switch i32 %kind, label %other [
    i32 0, label %first
    i32 1, label %second
  ], !prof !9
first:
  %p1 = getelementptr inbounds float, float addrspace(1)* %x, i32 %i
  %v1 = load float, float addrspace(1)* %p1, align 4
  br label %latch
second:
  %p2 = getelementptr inbounds float, float addrspace(1)* %x, i32 %i
  %v2 = load float, float addrspace(1)* %p2, align 4
  call void @air.wg.barrier(i32 2, i32 1)
  br label %latch
other:
  br label %latch
latch:
  %v = phi float [ %v1, %first ], [ %v2, %second ], [ 0.0, %other ]
  %sum = fadd fast float %acc, %v
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %n
  br i1 %more, label %loop, label %done
done:
  store float %sum, float addrspace(1)* %y, align 4
  ret void
}

define void @switch_first(float addrspace(1)* nocapture readonly %x, float addrspace(1)* nocapture writeonly %y, i32 %n) {
entry:
  switch i32 %n, label %loop [
    i32 0, label %done
    i32 1, label %done
  ]
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %p = getelementptr inbounds float, float addrspace(1)* %x, i32 %i
  %v = load float, float addrspace(1)* %p, align 4
  br label %latch
latch:
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

define void @calls_helper(float addrspace(1)* nocapture readonly %x, float addrspace(1)* nocapture writeonly %y, i32 %n) {
entry:
  call void @helper(float addrspace(1)* %x, float addrspace(1)* %y, i32 %n)
  ret void
}

HELPER
!air.kernel = !{!0, !3, !4}
!0 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @switch_kern, !1, !2}
!1 = !{}
!2 = !{!5, !6, !7}
!3 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @switch_first, !1, !2}
!4 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @calls_helper, !1, !2}
!5 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
!6 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y"}
!7 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"n"}
!9 = !{!"branch_weights", i32 1, i32 1, i32 1}
"""
SWITCH_IN_LOOP_IR = SWITCH_IN_LOOP_IR.replace("HELPER\n", re.search(
    r"define void @switch_kern.*?\n}\n", SWITCH_IN_LOOP_IR, re.DOTALL).group(0).replace("@switch_kern", "@helper"))


class TestMetalXRayV02(unittest.TestCase):
    def test_dominator_loops_and_row_major_coalescing(self) -> None:
        prof = parse_air_llvm_ir(REORDERED_EXIT_AND_2D_COALESCED_IR)
        self.assertEqual(prof.num_loops, 1)
        self.assertEqual(prof.max_loop_depth, 1)
        self.assertEqual(prof.loop_vec_coalesced_loads, 1)
        self.assertEqual(prof.loop_strided_or_gather_loads, 0)
        self.assertEqual(prof.loop_global_stores, 0)
        self.assertEqual(prof.outer_global_stores, 1)
        self.assertEqual(prof.static_tg_bytes, 128)

    def test_true_strided_lane_gather_flagged(self) -> None:
        prof = parse_air_llvm_ir(STRIDED_GATHER_IR)
        self.assertEqual(prof.num_loops, 1)
        self.assertEqual(prof.loop_strided_or_gather_loads, 1)
        self.assertEqual(prof.loop_vec_coalesced_loads, 0)

    def test_switch_printed_over_several_lines_keeps_its_edges(self) -> None:
        split = SWITCH_IN_LOOP_IR
        joined = re.sub(r"\[\n(.*?)\n\s*\]", lambda m: "[ " + " ".join(m.group(1).split()) + " ]", split, flags=re.DOTALL)
        self.assertNotEqual(split, joined)
        for name, loads in (("switch_kern", 2), ("switch_first", 1), ("calls_helper", 2)):
            with self.subTest(kernel=name):
                prof = parse_air_llvm_ir(split, function_name=name)
                self.assertEqual((prof.num_loops, prof.max_loop_depth), (1, 1))
                self.assertEqual(prof.barriers_in_loop, 1 if loads == 2 else 0)
                self.assertEqual(prof.loop_uniform_loads, loads)
                other = parse_air_llvm_ir(joined, function_name=name)
                same, expected = prof.to_dict(), other.to_dict()
                for profile in (same, expected):  # only the hash of the text may differ
                    del profile["specialization_identity"]["air_sha256"]
                self.assertEqual(same, expected)

    def test_tiled_vs_untiled_matmul_traffic_separation(self) -> None:
        untiled_prof = parse_air_llvm_ir(STRIDED_GATHER_IR)
        tiled_prof = parse_air_llvm_ir(REORDERED_EXIT_AND_2D_COALESCED_IR)
        tiled_prof.mma_ops = 4
        tiled_prof.static_tg_bytes = 4096

        wls = [{"M": 256, "N": 1024, "K": 1024}]
        est_untiled = evaluate_kernel_cost(
            untiled_prof,
            {"threads": [32, 1, 1], "grid": ["(M * N) / 32", 1, 1]},
            wls,
            "m5_max_40c",
            family="matmul",
        )
        est_tiled = evaluate_kernel_cost(
            tiled_prof,
            {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]},
            wls,
            "m5_max_40c",
            family="matmul",
        )
        self.assertGreater(est_untiled.workload_costs[0].modeled_traffic_mb, est_tiled.workload_costs[0].modeled_traffic_mb * 4.0)
        self.assertLess(est_tiled.geomean_est_us, est_untiled.geomean_est_us * 0.25)

    def test_wrap_mlx_serve_fast_kernel(self) -> None:
        wrapped = wrap_mlx_fast_kernel(
            SAMPLE_MLX_SERVE_NORM_BODY,
            kernel_name="msv_inkling2_norm",
            input_names=["Y", "NW0"],
            output_names=["X"],
            template_args={"T": "bfloat16", "TG": 256, "D": 2048},
        )
        self.assertIn("kernel void msv_inkling2_norm(", wrapped)
        self.assertIn("constant const int* Y_shape", wrapped)
        self.assertIn("using T = bfloat;", wrapped)
        self.assertIn("constant constexpr int TG = 256;", wrapped)

    def test_c_dispatch_expr_parser(self) -> None:
        val, unres = eval_grid_dim_checked("(N > 0) ? ((uint)(N + 63u) / 64u) : 1u", {"N": 1000})
        self.assertEqual(val, 16)
        self.assertEqual(unres, [])

        _, unres_bad = eval_grid_dim_checked("ceil_div(MYSTERY_DIM, 32)", {"N": 512})
        self.assertEqual(unres_bad, ["MYSTERY_DIM"])

    def test_function_constant_folding(self) -> None:
        tmpl = (
            "constant uint ROWS [[function_constant(0)]];\n"
            "constant uint UNSET_CONST [[function_constant(1)]];\n"
            "constant bool HAS_ROWS = is_function_constant_defined(ROWS);\n"
            "constant bool OTHER = is_function_constant_defined(UNSET_CONST);\n"
        )
        folded = specialize_msl_function_constants(tmpl, [{"name": "ROWS", "index": 0, "type": "uint", "value": 4}])
        self.assertIn("constant constexpr uint ROWS = 4u;", folded)
        self.assertIn("true", folded)
        self.assertIn("false", folded)

    def test_fusion_planner_regime_split_and_negative_traps(self) -> None:
        def make_router_dag(s: int) -> SubgraphDAG:
            d, e = 2048, 64
            return SubgraphDAG(
                name="norm_router_topk",
                seq_len=s,
                tensors={
                    "y": TensorEdge("y", [s, d], 4.0, is_graph_input=True),
                    "x_norm": TensorEdge("x_norm", [s, d], 2.0, is_graph_output=True),
                    "scores": TensorEdge("scores", [s, e], 4.0),
                    "idx": TensorEdge("idx", [s, 8], 4.0, is_graph_output=True),
                },
                ops=[
                    OpNode("rms_norm", "row_reduce", ["y"], ["x_norm"], flops=4.0 * s * d, weight_bytes=d * 2.0, rows=s, cols=d, reduction_dim=d),
                    OpNode("router_proj", "tiny_proj", ["x_norm"], ["scores"], flops=2.0 * s * d * e, weight_bytes=d * e * 4.0, rows=s, cols=e, reduction_dim=d),
                    OpNode("topk_sel", "topk_small", ["scores"], ["idx"], flops=8.0 * s * e, rows=s, cols=e, reduction_dim=e),
                ],
            )

        plan_s1 = plan_subgraph_fusion(make_router_dag(1), "m5_max_40c")
        plan_s512 = plan_subgraph_fusion(make_router_dag(512), "m5_max_40c")
        self.assertLess(plan_s1.launches_after, 3)
        router_group_512 = [g for g in plan_s512.groups if "router_proj" in g.op_ids][0]
        self.assertNotIn("rms_norm", router_group_512.op_ids)

    def test_v02_diff_tester_signature_packing_and_forensics(self) -> None:
        msl = """
        struct Params { uint M; uint N; float eps; };
        kernel void rms_fn(
            device const float* x [[buffer(0)]],
            device const float* w [[buffer(1)]],
            device float* y [[buffer(2)]],
            constant Params& p [[buffer(3)]],
            uint tid [[thread_index_in_threadgroup]]
        ) {}
        """
        sig = parse_kernel_buffer_signature(msl, "rms_fn")
        self.assertEqual(len(sig), 4)
        self.assertFalse(sig[0]["writable"])
        self.assertTrue(sig[2]["writable"])
        self.assertEqual(sig[3]["kind"], "ref")

        abi = [
            {"name": "M", "metal_type": "uint"},
            {"name": "N", "metal_type": "uint"},
            {"name": "eps", "metal_type": "float"},
        ]
        packed_hex = pack_params_struct_hex(abi, {"M": 5, "N": 37, "eps": 1e-5})
        m_val, n_val, eps_val = struct.unpack("<IIf", bytes.fromhex(packed_hex))
        self.assertEqual((m_val, n_val), (5, 37))
        self.assertAlmostEqual(eps_val, 1e-5, places=8)

        aligned_sh, odd_sh = synthesize_two_tiny_shapes(["M", "N", "K", "group_size"], {"group_size": 32})
        self.assertEqual(aligned_sh["group_size"], 32)
        self.assertEqual(odd_sh["K"] % 32, 0)
        self.assertEqual(odd_sh["N"], 37)

        # Tail bounds mask bug classification
        cat_tail, _ = classify_mismatch_forensics(
            {"parity_ok": True},
            {
                "parity_ok": False,
                "mismatch_count": 5,
                "unwritten_poison_count": 5,
                "total_checked_elems": 185,
                "first_mismatches": [{"flat_idx": 32, "cand_val": -123.5, "ref_val": 0.42, "kind": "unwritten_poison_tail"}],
            },
            aligned_sh,
            odd_sh,
        )
        self.assertEqual(cat_tail, "TAIL_BOUNDS_MASK_BUG")

        # Cross-SIMD `(tid < NSG)` bug classification
        cat_simd, _ = classify_mismatch_forensics(
            {
                "parity_ok": False,
                "mismatch_count": 32,
                "sg0_mismatches": 0,
                "sg_later_mismatches": 32,
                "total_checked_elems": 64,
                "first_mismatches": [{"flat_idx": 32, "cand_val": 0.0, "ref_val": 1.25, "kind": "zero_where_nonzero"}],
            },
            {"parity_ok": False},
            aligned_sh,
            odd_sh,
        )
        self.assertEqual(cat_simd, "CROSS_SIMD_REDUCTION_BUG")

        # OOB write past end classification
        cat_oob, _ = classify_mismatch_forensics(
            {"parity_ok": True},
            {
                "parity_ok": False,
                "mismatch_count": 3,
                "unwritten_poison_count": 0,
                "oob_write_count": 3,
                "total_checked_elems": 64,
                "first_mismatches": [{"flat_idx": 37, "cand_val": 0.0, "ref_val": -123.5, "kind": "oob_write_past_end"}],
            },
            aligned_sh,
            odd_sh,
        )
        self.assertEqual(cat_oob, "OOB_WRITE_PAST_END")

    def test_v02_two_phase_prompts_and_dispatch_emission(self) -> None:
        g1 = render_turn1_guardrails("m4_pro_14c", family="quant")
        self.assertIn("TURN-1 GUARDRAILS", g1)
        self.assertIn("#ifndef XRAY_TG", g1)

        d2 = render_compact_turn2_digest(
            "kernel void k(device float* x [[buffer(0)]]) {}",
            {"threads": [64, 1, 1], "grid": [4, 1, 1]},
            [{"M": 1, "N": 256, "K": 256}],
            "m4_pro_14c",
            diff_verdict={
                "parity_passed": False,
                "bug_category": "TAIL_BOUNDS_MASK_BUG",
                "diagnostic_summary": "Failed odd tail N=37.",
            },
        )
        self.assertIn("CRITICAL PARITY BUG [TAIL_BOUNDS_MASK_BUG]", d2)

        tables = emit_multi_silicon_dispatch_table(
            "q8_gemv",
            {
                "m1_mini_8c": {"label": "rpsg2_tg128", "threads": [128, 1, 1], "grid": [256, 1, 1]},
                "m4_pro_14c": {"label": "rpsg4_tg128", "threads": [128, 1, 1], "grid": [128, 1, 1]},
            },
        )
        namespace = {}
        exec(compile(tables["python"], "<dispatch-table>", "exec"), namespace)
        table = namespace["DISPATCH_TABLE_Q8_GEMV"]
        self.assertEqual(table["m1_mini_8c"]["grid"], [256, 1, 1])
        self.assertEqual(table["m4_pro_14c"]["grid"], [128, 1, 1])

    def test_cli_parser_subcommands(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["dossier", "--phase", "turn1", "--chips", "m1_mini_8c"])
        self.assertEqual(args.phase, "turn1")


if __name__ == "__main__":
    unittest.main()
