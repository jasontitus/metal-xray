"""Generic, Regime-Aware (`S=1` Decode vs `S>>1` Prefill) Subgraph Fusion Planner.

Operates strictly on generic operator physics (`op_kind`, tensor byte volumes, FLOPs, reduction axes,
live-register pressure, and Quotient-DAG acyclicity) with ZERO model-specific or Inkling-specific rules:
  - Prices unfused intermediate tensors against SLC bandwidth when resident (`S=1`) vs DRAM bandwidth when
    spilling (`S>>1`), avoiding the classic "fake DRAM savings at S=1" fallacy.
  - Naturally switches fusion boundaries by sequence length (`S`): e.g. fusing `tiny_proj` (router / gate)
    into `row_reduce` threads at `S=1` to save `launch_gap_us`, while splitting `tiny_proj` out to hardware
    `simdgroup_matrix` / `Metal-4` GEMM at `S=512` when scalar divergence/compute dominates!
  - Enforces strict Quotient-DAG topological acyclicity (merging `{u, w}` is forbidden if a path `u -> v -> w`
    exists through an unfused node `v`), `cross_token_barrier` isolation, `heavy_matmul` protection, and
    per-chip register/SMEM occupancy ceilings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

from .chip_profiles import ChipProfile, resolve_chip_profile

VALID_OP_KINDS = frozenset(
    {
        "elementwise",
        "row_reduce",
        "state_conv",
        "tiny_proj",
        "heavy_matmul",
        "expert_qmm",
        "sdpa",
        "topk_small",
        "cross_token_barrier",
    }
)


@dataclass
class TensorEdge:
    name: str
    shape: list[int]
    dtype_bytes: float = 2.0
    is_graph_input: bool = False
    is_graph_output: bool = False

    @property
    def nbytes(self) -> float:
        prod = 1.0
        for d in self.shape:
            prod *= float(max(1, d))
        return prod * self.dtype_bytes


@dataclass
class OpNode:
    op_id: str
    op_kind: str
    inputs: list[str]
    outputs: list[str]
    flops: float
    weight_bytes: float = 0.0
    rows: int = 1                # Sequence / batch rows (`S`)
    cols: int = 2048             # Primary feature / output width (`D` or `N`)
    reduction_dim: int = 0       # Innermost reduction width (`K` or `D`) if applicable
    description: str = ""

    def __post_init__(self) -> None:
        if self.op_kind not in VALID_OP_KINDS:
            raise ValueError(f"Unsupported generic op_kind: {self.op_kind!r}")


@dataclass
class SubgraphDAG:
    name: str
    seq_len: int
    tensors: dict[str, TensorEdge]
    ops: list[OpNode]


@dataclass
class FusionGroup:
    group_id: str
    op_ids: list[str]
    op_kinds: list[str]
    external_inputs: list[str]
    external_outputs: list[str]
    eliminated_tensors: list[str]
    fusion_pattern: str          # "singleton", "vertical_chain", "horizontal_pack", "hybrid_subgraph"
    est_gpu_us: float
    est_live_regs_32b: int
    est_smem_bytes: int
    recommended_strategy: str


@dataclass
class FusionPlan:
    subgraph_name: str
    chip_id: str
    seq_len: int
    unfused_total_us: float
    fused_total_us: float
    predicted_speedup: float
    launches_before: int
    launches_after: int
    bytes_eliminated_mb: float
    groups: list[FusionGroup] = field(default_factory=list)
    rejected_merges: list[dict[str, str]] = field(default_factory=list)
    evidence_kind: str = "static_hypothesis"
    measured: bool = False
    eligible_for_acceptance: bool = False
    limitations: list[str] = field(default_factory=lambda: [
        "Fusion groups are hypotheses from a generic DAG model, not compiled or verified kernels.",
        "Latency, resource usage, traffic savings and speedup are static estimates, not GPU measurements.",
        "Structural legality does not establish numerical parity, synchronization correctness or runtime occupancy.",
        "Compile each proposed fusion and run correctness and controlled timing before selecting a production winner.",
    ])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Group Legality & Cost Physics
# ---------------------------------------------------------------------------

_HEAVY_KINDS = frozenset({"heavy_matmul", "expert_qmm", "sdpa"})


def _check_pair_legality(
    ops_a: list[OpNode],
    ops_b: list[OpNode],
    dag: SubgraphDAG,
    chip: ChipProfile,
) -> tuple[bool, str]:
    """Verify structural, barrier, matrix-engine, and resource legality of merging `ops_a` + `ops_b`."""
    combined = ops_a + ops_b
    kinds = [o.op_kind for o in combined]

    # 1. Cross-token barriers (global sort / scatter across `S`) never fuse
    if "cross_token_barrier" in kinds:
        return False, "cross_token_barrier requires grid-wide sync across rows"

    # 2. SDPA is a specialized tiled Flash/Paged kernel; only allow trivial elementwise output gate/scale at S=1
    if "sdpa" in kinds:
        non_sdpa = [o for o in combined if o.op_kind != "sdpa"]
        if any(o.op_kind != "elementwise" for o in non_sdpa) or dag.seq_len > 4 or len(non_sdpa) > 1:
            return False, "sdpa cannot fuse with reductions/projections or prefill ops"

    # 3. Heavy Matmul / Expert QMM constraints
    heavy_ops = [o for o in combined if o.op_kind in ("heavy_matmul", "expert_qmm")]
    if len(heavy_ops) >= 2:
        # Check if there is ANY producer-consumer dependency between two heavy ops (`ups -> downs`!)
        out_set = {t for o in heavy_ops for t in o.outputs}
        in_set = {t for o in heavy_ops for t in o.inputs}
        if out_set & in_set:
            return False, "sequential matmul/expert_qmm across reduction axis requires global tile sync"
        # Horizontal sibling fusion is ONLY legal for identical-kind `heavy_matmul`s sharing a common input!
        if any(o.op_kind != "heavy_matmul" for o in heavy_ops):
            return False, "cannot horizontally pack expert_qmm with dense heavy_matmul"
        shared_ins = set(heavy_ops[0].inputs)
        for ho in heavy_ops[1:]:
            shared_ins &= set(ho.inputs)
        if not shared_ins:
            return False, "horizontal heavy_matmul pack requires a shared input activation tensor"
        if any(o.op_kind not in ("heavy_matmul", "elementwise") for o in combined):
            return False, "horizontal heavy_matmul pack cannot also absorb reductions"

    if len(heavy_ops) == 1:
        ho = heavy_ops[0]
        others = [o for o in combined if o.op_id != ho.op_id]
        # Never fuse a `row_reduce`, `state_conv`, `tiny_proj`, or `topk_small` INTO a heavy_matmul / expert_qmm!
        # (Prologues read `X` across all output tiles redundantly; keep reductions in a separate prologue kernel!)
        ho_inputs = set(ho.inputs)
        for oth in others:
            if oth.op_kind not in ("elementwise",):
                return False, f"cannot fuse {oth.op_kind} into {ho.op_kind} (redundant per-tile recompute / register bloat)"
            # Even for `elementwise`: fusing a multi-input prologue INTO a prefill GEMM bloats inner-loop registers;
            # epilogues (`ho.outputs` -> `oth.inputs`) are clean!
            produces_into_ho = bool(set(oth.outputs) & ho_inputs)
            if produces_into_ho and dag.seq_len >= 16:
                return False, "do not fuse prologue into prefill GEMM; preserve clean hardware MMA inner loop"

    # 4. Estimate fused Threadgroup SRAM & Live Registers
    est_smem, est_regs = _estimate_group_resources(combined)
    if est_smem > int(chip.max_tg_mem_kb * 1024):
        return False, f"fused SMEM {est_smem}B exceeds {int(chip.max_tg_mem_kb * 1024)}B limit"
    reg_cap = 58 if not chip.has_dynamic_caching else 72
    if est_regs > reg_cap:
        return False, f"fused live registers (~{est_regs}) exceed occupancy cliff ({reg_cap})"

    return True, "ok"


def _estimate_group_resources(ops: list[OpNode]) -> tuple[int, int]:
    """Estimate `(static_smem_bytes, live_regs_32b)` for a candidate fused kernel."""
    n_red = sum(1 for o in ops if o.op_kind == "row_reduce")
    n_topk = sum(1 for o in ops if o.op_kind == "topk_small")
    n_tiny = sum(1 for o in ops if o.op_kind == "tiny_proj")
    n_heavy = sum(1 for o in ops if o.op_kind in ("heavy_matmul", "expert_qmm", "sdpa"))
    n_elem = sum(1 for o in ops if o.op_kind in ("elementwise", "state_conv"))

    smem = 0
    if n_red > 0:
        smem += 32 * 4 * min(4, n_red)  # SIMD partial sums `[8..32 floats]` per reduced stream
    if n_topk > 0:
        smem += 256 * 4
    if n_heavy > 0:
        smem += 8192  # Tile staging buffer

    regs = 14 + 6 * n_red + 4 * min(4, n_elem) + 10 * n_tiny + 24 * n_heavy + 8 * n_topk
    return smem, regs


def _evaluate_group_latency_us(
    ops: list[OpNode],
    dag: SubgraphDAG,
    chip: ChipProfile,
) -> tuple[float, list[str], list[str], list[str], str]:
    """Compute `(est_us, ext_inputs, ext_outputs, eliminated_tensors, strategy_tag)` for a `FusionGroup`."""
    op_id_set = {o.op_id for o in ops}
    produced_inside = {t for o in ops for t in o.outputs}
    consumed_inside = {t for o in ops for t in o.inputs}

    # Check which `produced_inside` tensors are still needed by ANY op outside this group or as a graph output!
    consumed_outside: set[str] = set()
    for other in dag.ops:
        if other.op_id not in op_id_set:
            consumed_outside.update(other.inputs)

    ext_inputs = sorted(t for t in consumed_inside if t not in produced_inside)
    ext_outputs = sorted(
        t for t in produced_inside
        if (t in consumed_outside) or (t in dag.tensors and dag.tensors[t].is_graph_output)
    )
    eliminated = sorted(t for t in (produced_inside & consumed_inside) if t not in ext_outputs)

    # Activation read + write bytes across external boundaries
    act_bytes = sum(dag.tensors[t].nbytes for t in ext_inputs if t in dag.tensors) + sum(
        dag.tensors[t].nbytes for t in ext_outputs if t in dag.tensors
    )
    weight_bytes = sum(o.weight_bytes for o in ops)
    total_bytes = act_bytes + weight_bytes
    ws_mb = total_bytes / (1024.0 * 1024.0)

    # SLC vs DRAM residency (`Flaw #10.3` fix: `4 KB` decode intermediates hit SLC at 1400 GB/s, not DRAM!)
    slc_hit = 1.0 if ws_mb <= 0.50 * chip.slc_mb else (0.30 if ws_mb <= 1.20 * chip.slc_mb else 0.0)
    bw_gbs = slc_hit * chip.slc_bw_gbs + (1.0 - slc_hit) * chip.dram_bw_gbs

    kinds = {o.op_kind for o in ops}
    total_flops = sum(o.flops for o in ops)
    s = dag.seq_len

    # Estimate threadgroups launched & compute rate
    if "heavy_matmul" in kinds or "expert_qmm" in kinds or "sdpa" in kinds:
        # Hardware MMA / Cooperative Tensor path when `S >= 16`
        uses_mma = s >= 8
        peak_tflops = (
            chip.mma_tflops if (uses_mma and chip.has_metal4_tensor)
            else (chip.mma_tflops * 0.85 if uses_mma else chip.fp32_tflops * 0.65)
        )
        max_cols = sum(o.cols for o in ops if o.op_kind in ("heavy_matmul", "expert_qmm", "sdpa"))
        num_tgs = max(1, math.ceil(s / (32 if uses_mma else 1)) * math.ceil(max_cols / 64))
        strategy = (
            "packed_qkv_mma" if sum(1 for o in ops if o.op_kind == "heavy_matmul") > 1
            else ("mma_with_epilogue" if len(ops) > 1 else "hardware_mma_or_qmv")
        )
        divergence_penalty = 1.0
    elif "tiny_proj" in kinds and len(ops) > 1:
        # Fusing a `tiny_proj` (`[S, D] @ [D, R]`) into a custom `row_reduce` / `topk_small` kernel!
        # At `S=1..4`, appending `R` SIMD groups saves `launch_gap_us` and runs great on vector ALU;
        # At `S >= 32`, custom non-MMA row threads lose `4x` compute efficiency + suffer thread-group padding waste!
        peak_tflops = chip.fp32_tflops * (0.55 if s <= 8 else 0.16)
        num_tgs = max(1, s * 2)
        divergence_penalty = 1.08 if s <= 8 else 2.25
        strategy = "fused_norm_router_simd"
    elif "tiny_proj" in kinds:
        # Standalone `tiny_proj`: uses hardware `simdgroup_matrix` GEMM when `S >= 16`!
        uses_mma = s >= 16
        peak_tflops = chip.mma_tflops * 0.70 if uses_mma else chip.fp32_tflops * 0.55
        num_tgs = max(1, math.ceil(s / (16 if uses_mma else 1)) * math.ceil(ops[0].cols / 32))
        divergence_penalty = 1.0
        strategy = "standalone_tiny_gemm" if uses_mma else "standalone_qmv"
    else:
        # Elementwise / Row-reduce / State-conv / Top-K fused kernel
        peak_tflops = chip.fp32_tflops * 0.65
        max_cols = max((o.cols for o in ops), default=2048)
        num_tgs = max(1, s * max(1, math.ceil(max_cols / 1024)))
        divergence_penalty = 1.0
        strategy = "fused_stream_reduction" if "row_reduce" in kinds else "fused_pointwise"

    _, est_regs = _estimate_group_resources(ops)
    occ_scale = 1.0 if est_regs <= 44 else max(0.45, 44.0 / float(est_regs))
    waves = num_tgs / float(chip.gpu_cores)
    core_fill = min(1.0, max(0.15, waves))
    bw_fill = min(1.0, 0.28 + 0.72 * min(1.0, waves / 1.5))

    mem_us = (total_bytes / max(1e3, bw_gbs * 1e3 * bw_fill * 0.88)) * divergence_penalty
    comp_us = (total_flops / max(1e3, peak_tflops * 1e6 * core_fill * occ_scale)) * divergence_penalty

    # Internal barriers inside fused `row_reduce -> tiny_proj / topk` add ~0.12 us synchronization cost
    internal_sync_us = 0.12 * max(0, sum(1 for o in ops if o.op_kind in ("row_reduce", "topk_small")) - (0 if len(ops) == 1 else 0))
    launch_us = chip.launch_gap_us + internal_sync_us

    est_us = launch_us + max(mem_us, comp_us) + 0.20 * min(mem_us, comp_us)
    return est_us, ext_inputs, ext_outputs, eliminated, strategy


def _quotient_graph_is_acyclic(groups: list[list[OpNode]], dag: SubgraphDAG) -> bool:
    """Verify contracting `groups` creates ZERO directed cycles in the Quotient DAG!"""
    tensor_producer: dict[str, int] = {}
    for gi, g_ops in enumerate(groups):
        for o in g_ops:
            for t in o.outputs:
                tensor_producer[t] = gi

    adj: dict[int, set[int]] = {gi: set() for gi in range(len(groups))}
    indeg: dict[int, int] = {gi: 0 for gi in range(len(groups))}
    for gi, g_ops in enumerate(groups):
        for o in g_ops:
            for t in o.inputs:
                pj = tensor_producer.get(t)
                if pj is not None and pj != gi and gi not in adj[pj]:
                    adj[pj].add(gi)
                    indeg[gi] += 1

    queue = [gi for gi, d in indeg.items() if d == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return visited == len(groups)


_LIGHTWEIGHT_HORIZONTAL_KINDS = frozenset({"elementwise", "row_reduce", "state_conv"})


def _are_connected_or_shared_input_siblings(ops_a: list[OpNode], ops_b: list[OpNode], seq_len: int = 1) -> tuple[bool, str]:
    outs_a = {t for o in ops_a for t in o.outputs}
    ins_a = {t for o in ops_a for t in o.inputs}
    outs_b = {t for o in ops_b for t in o.outputs}
    ins_b = {t for o in ops_b for t in o.inputs}

    if (outs_a & ins_b) or (outs_b & ins_a):
        return True, "vertical_chain"
    if ins_a & ins_b:
        return True, "horizontal_pack"
    # Multi-stream horizontal launch coalescing (disjoint threadgroup ranges in one launch, like `prep.metal`):
    # profitable in launch-latency-bound small-S regimes when all ops are lightweight non-matmul kernels.
    if seq_len <= 16 and all(o.op_kind in _LIGHTWEIGHT_HORIZONTAL_KINDS for o in ops_a + ops_b):
        return True, "horizontal_pack"
    return False, "disjoint"


def plan_subgraph_fusion(
    dag: SubgraphDAG,
    chip: ChipProfile | str,
    *,
    min_gain_us: float = 0.15,
) -> FusionPlan:
    """Suggest structurally legal fusion hypotheses using a static latency model."""
    chip_prof = resolve_chip_profile(chip) if isinstance(chip, str) else chip
    op_order = {o.op_id: idx for idx, o in enumerate(dag.ops)}

    # Start from singleton groups
    groups: list[list[OpNode]] = [[o] for o in dag.ops]
    unfused_latencies = [_evaluate_group_latency_us([o], dag, chip_prof)[0] for o in dag.ops]
    unfused_total_us = sum(unfused_latencies)
    rejected_log: list[dict[str, str]] = []
    seen_rejections: set[tuple[str, str]] = set()

    while True:
        best_gain = min_gain_us
        best_pair: tuple[int, int] | None = None

        cur_costs = [_evaluate_group_latency_us(g, dag, chip_prof)[0] for g in groups]

        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                related, _ = _are_connected_or_shared_input_siblings(groups[i], groups[j], dag.seq_len)
                if not related:
                    continue

                legal, reason = _check_pair_legality(groups[i], groups[j], dag, chip_prof)
                if not legal:
                    key = (groups[i][0].op_id, groups[j][0].op_id)
                    if key not in seen_rejections:
                        seen_rejections.add(key)
                        rejected_log.append({"pair": f"{groups[i][0].op_id}+{groups[j][0].op_id}", "reason": reason})
                    continue

                merged_ops = sorted(groups[i] + groups[j], key=lambda o: op_order[o.op_id])
                trial_groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [merged_ops]
                if not _quotient_graph_is_acyclic(trial_groups, dag):
                    key = (groups[i][0].op_id, groups[j][0].op_id)
                    if key not in seen_rejections:
                        seen_rejections.add(key)
                        rejected_log.append(
                            {"pair": f"{groups[i][0].op_id}+{groups[j][0].op_id}", "reason": "would create dependency cycle across external node"}
                        )
                    continue

                merged_us, _, _, _, _ = _evaluate_group_latency_us(merged_ops, dag, chip_prof)
                gain = (cur_costs[i] + cur_costs[j]) - merged_us
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (i, j)
                elif gain <= 0.0:
                    key = (groups[i][0].op_id, groups[j][0].op_id)
                    if key not in seen_rejections:
                        seen_rejections.add(key)
                        rejected_log.append(
                            {"pair": f"{groups[i][0].op_id}+{groups[j][0].op_id}", "reason": f"unprofitable ({gain:+.2f} us; compute/divergence > launch/mem saved)"}
                        )

        if best_pair is None:
            break

        i, j = best_pair
        merged_ops = sorted(groups[i] + groups[j], key=lambda o: op_order[o.op_id])
        groups = [g for k, g in enumerate(groups) if k not in (i, j)]
        groups.append(merged_ops)
        groups.sort(key=lambda g: op_order[g[0].op_id])

    # Topologically sort final quotient DAG
    tensor_prod: dict[str, int] = {}
    for gi, g_ops in enumerate(groups):
        for o in g_ops:
            for t in o.outputs:
                tensor_prod[t] = gi
    adj: dict[int, set[int]] = {gi: set() for gi in range(len(groups))}
    indeg: dict[int, int] = {gi: 0 for gi in range(len(groups))}
    for gi, g_ops in enumerate(groups):
        for o in g_ops:
            for t in o.inputs:
                pj = tensor_prod.get(t)
                if pj is not None and pj != gi and gi not in adj[pj]:
                    adj[pj].add(gi)
                    indeg[gi] += 1

    topo_order: list[int] = []
    ready = sorted([gi for gi, d in indeg.items() if d == 0], key=lambda x: op_order[groups[x][0].op_id])
    while ready:
        u = ready.pop(0)
        topo_order.append(u)
        for v in sorted(adj[u], key=lambda x: op_order[groups[x][0].op_id]):
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)

    final_groups: list[FusionGroup] = []
    bytes_elim_total = 0.0
    for rank_idx, gi in enumerate(topo_order):
        g_ops = groups[gi]
        est_us, ext_in, ext_out, elim, strat = _evaluate_group_latency_us(g_ops, dag, chip_prof)
        est_smem, est_regs = _estimate_group_resources(g_ops)
        bytes_elim_total += sum(2.0 * dag.tensors[t].nbytes for t in elim if t in dag.tensors)

        if len(g_ops) == 1:
            pat = "singleton"
        elif len(elim) == 0:
            pat = "horizontal_pack"
        elif len(elim) >= len(g_ops) - 1:
            pat = "vertical_chain"
        else:
            pat = "hybrid_subgraph"

        final_groups.append(
            FusionGroup(
                group_id=f"G{rank_idx}_{'_'.join(o.op_id for o in g_ops[:3])}",
                op_ids=[o.op_id for o in g_ops],
                op_kinds=[o.op_kind for o in g_ops],
                external_inputs=ext_in,
                external_outputs=ext_out,
                eliminated_tensors=elim,
                fusion_pattern=pat,
                est_gpu_us=round(est_us, 3),
                est_live_regs_32b=est_regs,
                est_smem_bytes=est_smem,
                recommended_strategy=strat,
            )
        )

    fused_total_us = sum(fg.est_gpu_us for fg in final_groups)
    return FusionPlan(
        subgraph_name=dag.name,
        chip_id=chip_prof.chip_id,
        seq_len=dag.seq_len,
        unfused_total_us=round(unfused_total_us, 3),
        fused_total_us=round(fused_total_us, 3),
        predicted_speedup=round(unfused_total_us / max(1e-3, fused_total_us), 3),
        launches_before=len(dag.ops),
        launches_after=len(final_groups),
        bytes_eliminated_mb=round(bytes_elim_total / (1024.0 * 1024.0), 4),
        groups=final_groups,
        rejected_merges=rejected_log,
    )


def render_fusion_blueprint(plan: FusionPlan, dag: SubgraphDAG) -> str:
    """Render an actionable LLM Fused-Kernel Synthesis Blueprint from a `FusionPlan`."""
    lines: list[str] = [
        f"=== SUBGRAPH FUSION PLAN: `{plan.subgraph_name}` (chip={plan.chip_id}, S={plan.seq_len}) ===",
        "STATIC HYPOTHESIS ONLY: no compiled fusion, measured speedup, register usage or occupancy evidence.",
        (
            f"Summary: {plan.launches_before} ops -> {plan.launches_after} launches | "
            f"unfused={plan.unfused_total_us:.1f}us -> fused={plan.fused_total_us:.1f}us "
            f"({plan.predicted_speedup:.2f}x) | intermediate traffic eliminated={plan.bytes_eliminated_mb:.3f} MiB"
        ),
    ]
    for fg in plan.groups:
        tag = "FUSED" if len(fg.op_ids) > 1 else "KEEP_UNFUSED"
        lines.append(
            f"- [{tag} | {fg.fusion_pattern} | {fg.est_gpu_us:.1f}us] ops={fg.op_ids} ({fg.recommended_strategy})"
        )
        if len(fg.op_ids) > 1:
            lines.append(
                f"    ABI: inputs={fg.external_inputs} -> outputs={fg.external_outputs} | "
                f"register-promoted={fg.eliminated_tensors} | est_smem={fg.est_smem_bytes}B, est_regs={fg.est_live_regs_32b}"
            )
    return "\n".join(lines)


def render_fusion_plan_dossier(dag: SubgraphDAG, chips: list[str | ChipProfile]) -> str:
    """Render `render_fusion_blueprint` across one or more target Apple Silicon chips."""
    blocks = []
    for c in chips:
        plan = plan_subgraph_fusion(dag, c)
        blocks.append(render_fusion_blueprint(plan, dag))
    return "\n\n".join(blocks)
