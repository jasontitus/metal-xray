"""3-Regime Apple Silicon (AGX) Kernel Cost Model & Two-Phase LLM Synthesis Dossier Generator.

Hardened post-adversarial review + v0.2 Two-Phase Prompting:
  - Full C-expression dispatch parser (`ternary ? :`, C casts, bitshifts, `ceil_div`, case-insensitive
    dim matching, and explicit `UNRESOLVED_GRID_EXPR` flagging).
  - Algorithmic Data-Reuse & Tile-Volume Traffic Model (`P0.3` fix): distinguishes `O(MNK)` untiled memory
    re-reads from `BM x BN` shared-memory / `simdgroup_matrix` / multi-row register tiling.
  - True backward-liveness (`est_live_regs_32b`) + hardware `pso_max_threads_per_tg` occupancy integration.
  - Two-Phase Prompting (`v0.2`):
      * Phase 1 (`render_turn1_guardrails`): ~85-token guardrail + `#ifndef` parameterization scaffold so Turn 1
        preserves maximum numerical correctness without premature complexity overload.
      * Phase 2 (`render_compact_turn2_digest`): ~220-token post-attempt surgical forensics combining AIR loop/memory
        profile, hardware PSO limits, and optional `DiffTestVerdict` mismatch coordinates.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any

from .air_analyzer import AIRKernelProfile, analyze_msl_source_fallback, compile_msl_to_air, parse_air_llvm_ir
from .chip_profiles import ChipProfile, render_chip_idiom_sheet, resolve_chip_profile

_C_FLOAT_CAST_RE = re.compile(r"\(\s*(?:const\s+)?(?:float|double|half|bfloat)\s*\)")
_C_INT_CAST_TYPES = {
    "int", "uint", "unsigned", "signed", "long", "ulong", "short", "ushort",
    "char", "uchar", "size_t", "ssize_t", "ptrdiff_t",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
}
_DISPATCH_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<hex>0[xX][0-9a-fA-F]+[uUlL]*)
      | (?P<float>\d+\.\d*|\.\d+)
      | (?P<int>\d+[uUlL]*)
      | (?P<op><<|>>|<=|>=|==|!=|&&|\|\||[+\-*/%&|^~!<>?:(),])
      | (?P<ident>(?:std|metal)::[A-Za-z_]\w*|[A-Za-z_]\w*)
      | (?P<bad>.)
    )
    """,
    re.VERBOSE,
)


class _UnresolvedDispatch(ValueError):
    def __init__(self, names: list[str]) -> None:
        self.names = names
        super().__init__("Unresolved dispatch variables: " + ", ".join(names))


def eval_grid_dim_strict(expr: Any, env: dict[str, int], *, allow_zero: bool = False) -> int:
    """Evaluate C/MSL integer dispatch syntax with exact C precedence and truncated `/` and `%`."""
    def integer(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Dispatch values must be integers")
        if value.bit_length() > 64:
            raise ValueError("Dispatch intermediate exceeds the 64-bit integer range")
        return value

    def c_trunc_div(a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("integer division by zero")
        q = abs(a) // abs(b)
        return integer(-q if (a < 0) != (b < 0) else q)

    def c_trunc_mod(a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("integer modulo by zero")
        r = abs(a) % abs(b)
        return integer(-r if a < 0 else r)

    def ceil_div(a: int, b: int) -> int:
        if b <= 0:
            raise ValueError("ceil_div requires a positive divisor")
        return integer(a // b + int(a % b != 0))

    functions = {
        "ceil_div": ceil_div, "div_up": ceil_div, "cdiv": ceil_div,
        "min": lambda *args: min(args), "max": lambda *args: max(args),
        "abs": lambda x: integer(abs(x)), "int": integer, "uint": integer, "ceil": integer,
    }
    if isinstance(expr, int) and not isinstance(expr, bool):
        value = integer(expr)
    else:
        if not isinstance(expr, str) or not expr.strip() or len(expr) > 4096:
            raise ValueError("Dispatch expression must be a nonempty integer expression")
        if _C_FLOAT_CAST_RE.search(expr):
            raise ValueError("Floating-point casts are unsupported in integer dispatch expressions")

        tokens: list[tuple[str, Any]] = []
        pos = 0
        src = expr.strip()
        while pos < len(src):
            m = _DISPATCH_TOKEN_RE.match(src, pos)
            if m is None or m.group("bad") is not None or m.group("float") is not None:
                raise ValueError(f"Invalid dispatch expression: {expr!r}")
            pos = m.end()
            if m.group("hex") is not None:
                raw_n = m.group("hex").rstrip("uUlL")
                tokens.append(("int", int(raw_n, 16)))
            elif m.group("int") is not None:
                raw_n = m.group("int").rstrip("uUlL")
                tokens.append(("int", int(raw_n, 10)))
            elif m.group("op") is not None:
                tokens.append(("op", m.group("op")))
            elif m.group("ident") is not None:
                ident = m.group("ident")
                if ident in ("std::max", "metal::max"):
                    ident = "max"
                elif ident in ("std::min", "metal::min"):
                    ident = "min"
                if ident == "and":
                    tokens.append(("op", "&&"))
                elif ident == "or":
                    tokens.append(("op", "||"))
                elif ident == "not":
                    tokens.append(("op", "!"))
                else:
                    tokens.append(("ident", ident))
        if not tokens:
            raise ValueError(f"Invalid dispatch expression: {expr!r}")

        idx = 0
        node_count = 0
        unresolved: set[str] = set()

        def bump() -> None:
            nonlocal node_count
            node_count += 1
            if node_count > 256:
                raise ValueError("Dispatch expression is too complex")

        def peek() -> tuple[str, Any] | None:
            return tokens[idx] if idx < len(tokens) else None

        def consume(expected_op: str | None = None) -> tuple[str, Any]:
            nonlocal idx
            tok = peek()
            if tok is None or (expected_op is not None and tok != ("op", expected_op)):
                raise ValueError(f"Invalid dispatch expression: {expr!r}")
            idx += 1
            return tok

        def try_consume_cast() -> bool:
            nonlocal idx
            if peek() != ("op", "("):
                return False
            j = idx + 1
            words: list[str] = []
            while j < len(tokens) and tokens[j][0] == "ident":
                w = tokens[j][1]
                if w == "const":
                    j += 1
                    continue
                words.append(w)
                j += 1
            if words and j < len(tokens) and tokens[j] == ("op", ")"):
                if all(w in _C_INT_CAST_TYPES for w in words):
                    idx = j + 1
                    return True
            return False

        def parse_ternary() -> tuple:
            node = parse_logical_or()
            if peek() == ("op", "?"):
                bump()
                consume("?")
                tr = parse_ternary()
                consume(":")
                fa = parse_ternary()
                return ("ternary", node, tr, fa)
            return node

        def parse_logical_or() -> tuple:
            node = parse_logical_and()
            while peek() == ("op", "||"):
                bump()
                consume("||")
                node = ("||", node, parse_logical_and())
            return node

        def parse_logical_and() -> tuple:
            node = parse_bitor()
            while peek() == ("op", "&&"):
                bump()
                consume("&&")
                node = ("&&", node, parse_bitor())
            return node

        def parse_bitor() -> tuple:
            node = parse_bitxor()
            while peek() == ("op", "|"):
                bump()
                consume("|")
                node = ("bin", "|", node, parse_bitxor())
            return node

        def parse_bitxor() -> tuple:
            node = parse_bitand()
            while peek() == ("op", "^"):
                bump()
                consume("^")
                node = ("bin", "^", node, parse_bitand())
            return node

        def parse_bitand() -> tuple:
            node = parse_equality()
            while peek() == ("op", "&"):
                bump()
                consume("&")
                node = ("bin", "&", node, parse_equality())
            return node

        def parse_equality() -> tuple:
            node = parse_relational()
            while peek() in (("op", "=="), ("op", "!=")):
                bump()
                op = consume()[1]
                node = ("bin", op, node, parse_relational())
            return node

        def parse_relational() -> tuple:
            node = parse_shift()
            while peek() in (("op", "<"), ("op", "<="), ("op", ">"), ("op", ">=")):
                bump()
                op = consume()[1]
                node = ("bin", op, node, parse_shift())
            return node

        def parse_shift() -> tuple:
            node = parse_additive()
            while peek() in (("op", "<<"), ("op", ">>")):
                bump()
                op = consume()[1]
                node = ("bin", op, node, parse_additive())
            return node

        def parse_additive() -> tuple:
            node = parse_multiplicative()
            while peek() in (("op", "+"), ("op", "-")):
                bump()
                op = consume()[1]
                node = ("bin", op, node, parse_multiplicative())
            return node

        def parse_multiplicative() -> tuple:
            node = parse_unary()
            while peek() in (("op", "*"), ("op", "/"), ("op", "%")):
                bump()
                op = consume()[1]
                node = ("bin", op, node, parse_unary())
            return node

        def parse_unary() -> tuple:
            if try_consume_cast():
                bump()
                return ("unary", "+", parse_unary())
            if peek() in (("op", "+"), ("op", "-"), ("op", "!"), ("op", "~")):
                bump()
                op = consume()[1]
                return ("unary", op, parse_unary())
            return parse_primary()

        def parse_primary() -> tuple:
            bump()
            tok = peek()
            if tok is None:
                raise ValueError(f"Invalid dispatch expression: {expr!r}")
            if tok[0] == "int":
                consume()
                return ("const", tok[1])
            if tok == ("op", "("):
                consume("(")
                inner = parse_ternary()
                consume(")")
                return inner
            if tok[0] == "ident":
                name = consume()[1]
                if peek() == ("op", "("):
                    if name not in functions:
                        raise ValueError(f"Unsupported dispatch function: {name}")
                    consume("(")
                    args: list[tuple] = []
                    if peek() != ("op", ")"):
                        args.append(parse_ternary())
                        while peek() == ("op", ","):
                            consume(",")
                            args.append(parse_ternary())
                    consume(")")
                    if not args:
                        raise ValueError(f"Dispatch function {name} requires arguments")
                    return ("call", name, args)
                if name not in env:
                    unresolved.add(name)
                return ("var", name)
            raise ValueError(f"Invalid dispatch expression: {expr!r}")

        try:
            root = parse_ternary()
        except RecursionError as exc:
            raise ValueError(f"Invalid dispatch expression: {expr!r}") from exc
        if idx != len(tokens):
            raise ValueError(f"Invalid dispatch expression: {expr!r}")
        if unresolved:
            raise _UnresolvedDispatch(sorted(unresolved))

        def eval_node(node: tuple) -> int:
            kind = node[0]
            if kind == "const":
                return integer(node[1])
            if kind == "var":
                return integer(env[node[1]])
            if kind == "unary":
                op, val = node[1], eval_node(node[2])
                if op == "+":
                    return val
                if op == "-":
                    return integer(-val)
                if op == "!":
                    return int(not val)
                if op == "~":
                    return integer(~val)
            if kind == "&&":
                return 1 if (eval_node(node[1]) != 0 and eval_node(node[2]) != 0) else 0
            if kind == "||":
                return 1 if (eval_node(node[1]) != 0 or eval_node(node[2]) != 0) else 0
            if kind == "ternary":
                return eval_node(node[2]) if eval_node(node[1]) != 0 else eval_node(node[3])
            if kind == "call":
                fn_args = [eval_node(a) for a in node[2]]
                return integer(functions[node[1]](*fn_args))
            if kind == "bin":
                op = node[1]
                left, right = eval_node(node[2]), eval_node(node[3])
                if op == "+":
                    return integer(left + right)
                if op == "-":
                    return integer(left - right)
                if op == "*":
                    return integer(left * right)
                if op == "/":
                    return c_trunc_div(left, right)
                if op == "%":
                    return c_trunc_mod(left, right)
                if op in ("<<", ">>"):
                    if not 0 <= right < 64:
                        raise ValueError("Dispatch shift count must be between 0 and 63")
                    return integer(left << right if op == "<<" else left >> right)
                if op == "&":
                    return integer(left & right)
                if op == "^":
                    return integer(left ^ right)
                if op == "|":
                    return integer(left | right)
                if op == "==":
                    return int(left == right)
                if op == "!=":
                    return int(left != right)
                if op == "<":
                    return int(left < right)
                if op == "<=":
                    return int(left <= right)
                if op == ">":
                    return int(left > right)
                if op == ">=":
                    return int(left >= right)
            raise ValueError("Unsupported dispatch expression syntax")

        try:
            value = eval_node(root)
        except (ArithmeticError, TypeError, RecursionError) as exc:
            raise ValueError(f"Invalid dispatch expression: {expr!r}: {exc}") from exc
    if value < (0 if allow_zero else 1) or value > (1 << 63) - 1:
        raise ValueError("Dispatch dimension is outside the permitted integer range")
    return value


def eval_grid_dim_checked(expr: Any, env: dict[str, int]) -> tuple[int, list[str]]:
    """Diagnostic-only evaluator; invalid dimensions carry explicit blockers."""
    try:
        return eval_grid_dim_strict(expr, env), []
    except _UnresolvedDispatch as exc:
        return 1, exc.names
    except ValueError as exc:
        return 1, [f"invalid_dispatch:{exc}"]


def eval_grid_dim(expr: Any, env: dict[str, int]) -> int:
    """Fail-closed convenience API for live callers."""
    return eval_grid_dim_strict(expr, env)


@dataclass
class WorkloadCost:
    workload: dict[str, int]
    threads_per_tg: int
    num_tgs: int
    waves_per_core: float
    occupancy_factor: float
    coalescing_efficiency: float
    tile_reuse_factor: float
    compulsory_mb: float
    modeled_traffic_mb: float
    est_launch_us: float
    est_mem_us: float
    est_compute_us: float
    est_total_us: float
    dominant_regime: str


@dataclass
class KernelCostEstimate:
    chip_id: str
    function_name: str
    family: str
    geomean_est_us: float
    worst_workload_est_us: float
    primary_bottleneck: str
    bottleneck_flags: list[str] = field(default_factory=list)
    workload_costs: list[WorkloadCost] = field(default_factory=list)
    air_profile: AIRKernelProfile | None = None
    evidence_kind: str = "static_hypothesis"
    measured: bool = False
    eligible_for_ranking: bool = False
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_problem_geometry(wl: dict[str, int], family: str) -> dict[str, float]:
    vals = {k.lower(): int(v) for k, v in wl.items() if isinstance(v, (int, float))}
    fam = family.lower()

    m = vals.get("m", vals.get("rows", vals.get("batch", vals.get("b", vals.get("s", vals.get("seq_len", 0))))))
    n = vals.get("n", vals.get("out_features", vals.get("cols", vals.get("d", vals.get("hidden", 0)))))
    k = vals.get("k", vals.get("in_features", vals.get("head_dim", 0)))

    is_mat = (m > 0 and n > 0 and k > 0) or any(x in fam for x in ("matmul", "matvec", "gemv", "qmm", "qmv", "moe"))
    if m > 0 and n > 0 and k > 0:
        experts = max(1, min(vals.get("n_expert", vals.get("num_experts", 1)), 8))
        flops = 2.0 * float(m) * float(n) * float(k) * (1.0 if m > 16 else float(experts) * 0.25 + 0.75)
        bpe_w = 0.65 if any(q in fam for q in ("quant", "q2", "q3", "q4", "q5", "q6", "q8", "iq", "mxfp", "nvfp", "exl", "affine")) else 2.0
        active_exp = min(float(m), float(experts)) if m <= 8 and experts > 1 else 1.0
        comp_w = float(n) * float(k) * bpe_w * active_exp
        comp_act = 2.0 * (float(m) * float(k) + float(m) * float(n))
        return {
            "comp_bytes": max(1024.0, comp_w + comp_act),
            "comp_flops": max(256.0, flops),
            "out_elems": max(1.0, float(m) * float(n)),
            "red_len": max(1.0, float(k)),
            "is_matrix_like": 1.0,
            "m_dim": float(m),
            "n_dim": float(n),
            "bpe_w": bpe_w,
        }

    extents = [
        v for k_name, v in vals.items()
        if v > 0 and not k_name.startswith(("nb", "stride", "eps", "seed", "top"))
    ]
    total_elems = 1.0
    for v in extents[:4]:
        total_elems *= float(v)
    total_elems = max(1024.0, min(total_elems, 2.0e9))
    red_len = float(max(extents)) if extents else 256.0
    out_elems = max(1.0, total_elems / red_len) if any(x in fam for x in ("reduction", "norm", "softmax", "topk")) else total_elems
    bytes_est = total_elems * 4.0
    flops_est = total_elems * (16.0 if any(x in fam for x in ("attn", "attention", "fft", "linalg")) else 5.0)
    return {
        "comp_bytes": bytes_est,
        "comp_flops": flops_est,
        "out_elems": out_elems,
        "red_len": red_len,
        "is_matrix_like": 1.0 if is_mat else 0.0,
        "m_dim": float(m or 1),
        "n_dim": float(n or out_elems),
        "bpe_w": 2.0,
    }


def _model_algorithmic_traffic(
    air: AIRKernelProfile,
    geom: dict[str, float],
    num_tgs: int,
    threads_per_tg: int,
) -> tuple[float, float]:
    comp_bytes = geom["comp_bytes"]
    sgs_per_tg = max(1, math.ceil(threads_per_tg / 32))
    total_sgs = max(1, num_tgs * sgs_per_tg)

    if geom["is_matrix_like"] > 0.5 and geom["m_dim"] >= 2.0:
        m_dim = geom["m_dim"]
        n_dim = geom["n_dim"]
        k_dim = geom["red_len"]
        bpe_w = geom["bpe_w"]
        out_elems = geom["out_elems"]

        outputs_per_tg = max(1.0, out_elems / float(max(1, num_tgs)))
        outputs_per_sg = max(1.0, out_elems / float(total_sgs))
        uses_smem_or_mma = (air.static_tg_bytes >= 256 or air.loop_tg_loads > 0 or air.mma_ops > 0)

        if uses_smem_or_mma:
            tile_side = max(1.0, min(64.0, math.sqrt(outputs_per_tg)))
            tile_m = min(m_dim, tile_side)
            tile_n = min(n_dim, max(8.0, outputs_per_tg / max(1.0, tile_m)))
        else:
            if air.simd_collectives > 0:
                tile_m = min(m_dim, max(1.0, math.sqrt(outputs_per_sg)))
                tile_n = min(n_dim, max(1.0, outputs_per_sg / tile_m))
            else:
                outputs_per_thread = max(1.0, out_elems / float(max(1, num_tgs * threads_per_tg)))
                tile_m = min(m_dim, max(1.0, outputs_per_thread))
                tile_n = min(n_dim, 32.0 if air.loop_uniform_loads > 0 else max(1.0, outputs_per_thread))

        b_reads = (n_dim * k_dim * bpe_w) * max(1.0, m_dim / max(1.0, tile_m))
        a_reads = (m_dim * k_dim * 2.0) * max(1.0, n_dim / max(1.0, tile_n))
        c_writes = m_dim * n_dim * 2.0
        modeled = max(comp_bytes, a_reads + b_reads + c_writes)
        reuse_factor = (m_dim * n_dim * k_dim * (bpe_w + 2.0)) / max(1.0, modeled)
        return modeled, round(reuse_factor, 2)

    modeled = comp_bytes
    reuse_factor = 1.0
    if geom["is_matrix_like"] > 0.5 and geom["m_dim"] == 1.0:
        outputs_per_sg = max(1.0, geom["out_elems"] / float(total_sgs))
        rows_per_sg = min(8.0, outputs_per_sg)
        x_bytes = geom["red_len"] * 2.0
        extra_x_reads = x_bytes * max(0.0, (geom["n_dim"] / max(1.0, rows_per_sg)) - 1.0) * 0.15
        modeled = comp_bytes + extra_x_reads
        reuse_factor = rows_per_sg

    if air.multi_pass_buffers:
        modeled *= 1.0 + 0.30 * len(air.multi_pass_buffers)

    return modeled, round(reuse_factor, 2)


def _compute_occupancy(air: AIRKernelProfile, threads_per_tg: int, chip: ChipProfile) -> float:
    sgs_per_tg = max(1, math.ceil(threads_per_tg / 32))
    lane_eff = threads_per_tg / (sgs_per_tg * 32.0)

    smem_bytes = air.pso_static_tg_bytes if air.pso_static_tg_bytes is not None else air.static_tg_bytes
    smem_kb = smem_bytes / 1024.0
    if smem_kb > chip.max_tg_mem_kb:
        return 0.05

    hw_max_threads = air.pso_max_threads_per_tg
    if hw_max_threads is not None and threads_per_tg > hw_max_threads:
        return 0.05

    live_regs = max(12, air.est_live_regs_32b)
    if hw_max_threads is not None and hw_max_threads < 1024:
        inferred_regs = int(round(1024.0 * 32.0 / max(64, hw_max_threads)))
        live_regs = max(live_regs, inferred_regs)

    max_tgs_by_smem = (
        max(1, int((chip.max_tg_mem_kb * 1024) // smem_bytes))
        if smem_bytes > 0
        else chip.max_simdgroups_per_core
    )
    max_tgs_by_sg = max(1, chip.max_simdgroups_per_core // sgs_per_tg)
    max_tgs_by_hw = max(1, hw_max_threads // max(1, threads_per_tg)) if hw_max_threads is not None else max_tgs_by_sg
    hard_tg_cap = min(max_tgs_by_smem, max_tgs_by_sg, max_tgs_by_hw)

    if not chip.has_dynamic_caching:
        resident_sgs = min(chip.max_simdgroups_per_core, hard_tg_cap * sgs_per_tg)
        occ = resident_sgs / float(chip.max_simdgroups_per_core)
        if live_regs > 56:
            occ *= max(0.30, 56.0 / float(live_regs))
    else:
        reg_kb_per_sg = max(1.5, (live_regs * 32 * 4) / 1024.0)
        kb_per_tg = smem_kb + sgs_per_tg * reg_kb_per_sg
        max_tgs = min(float(hard_tg_cap), max(1.0, math.floor(chip.sram_pool_per_core_kb / max(2.0, kb_per_tg))))
        resident_sgs = min(float(chip.max_simdgroups_per_core), max_tgs * sgs_per_tg)
        occ = resident_sgs / float(chip.max_simdgroups_per_core)

    spill_penalty = 1.0 if live_regs <= 112 else max(0.25, 112.0 / float(live_regs))
    return max(0.05, min(1.0, occ * lane_eff * spill_penalty))


def evaluate_kernel_cost(
    air: AIRKernelProfile,
    dispatch: dict[str, Any],
    workloads: list[dict[str, int]],
    chip: ChipProfile | str,
    *,
    family: str = "",
) -> KernelCostEstimate:
    """Evaluate 3-regime AGX execution cost across all workloads for `chip`."""
    chip_prof = resolve_chip_profile(chip) if isinstance(chip, str) else chip
    raw_t = dispatch.get("threads", [32, 1, 1])
    raw_g = dispatch.get("grid", [1, 1, 1])
    if any(not isinstance(dims, (list, tuple)) or not 1 <= len(dims) <= 3 for dims in (raw_t, raw_g)):
        raise ValueError("Dispatch threads/grid must be lists or tuples with one to three dimensions")

    c_bytes = air.loop_coalesced_bytes_per_iter
    g_bytes = air.loop_gather_bytes_per_iter
    u_bytes = air.loop_uniform_bytes_per_iter
    tot_iter_bytes = c_bytes + g_bytes + u_bytes

    if tot_iter_bytes > 0:
        vec_bonus = 0.96 if air.max_vec_load_bytes >= 8 else 0.72
        coalescing_eff = (vec_bonus * c_bytes + 0.98 * u_bytes + 0.22 * g_bytes) / float(tot_iter_bytes)
    elif air.outer_global_loads > 0:
        coalescing_eff = 0.80 if air.max_vec_load_bytes >= 8 else 0.58
    else:
        coalescing_eff = 0.72

    coalescing_eff = max(0.12, min(0.97, coalescing_eff))
    verified_smem_conflict = any(
        isinstance(d, dict) and d.get("stride_verified")
        for d in getattr(air, "bank_conflict_details", ())
    )
    smem_penalty = 1.28 if verified_smem_conflict else 1.0

    wls = workloads if workloads else [{"M": 64, "N": 1024, "K": 1024}]
    wl_costs: list[WorkloadCost] = []
    flags: set[str] = set()

    if not air.eligible_for_ranking:
        flags.add("UNAVAILABLE_COMPILER_OR_SPECIALIZATION_EVIDENCE")
    eff_static_tg_bytes = air.pso_static_tg_bytes if air.pso_static_tg_bytes is not None else air.static_tg_bytes
    if not air.unspecialized_fc and eff_static_tg_bytes > chip_prof.max_tg_mem_kb * 1024:
        flags.add("EXCEEDS_THREADGROUP_MEMORY")
    if not air.unspecialized_fc and air.disjoint_tg_reclaimable_bytes > 0 and air.disjoint_tg_peak_bytes > 0:
        eff_reclaim = max(0, eff_static_tg_bytes - air.disjoint_tg_peak_bytes)
        max_tg_b = int(chip_prof.max_tg_mem_kb * 1024)
        tgs_before = (max_tg_b // eff_static_tg_bytes) if 0 < eff_static_tg_bytes <= max_tg_b else 0
        tgs_after = (max_tg_b // air.disjoint_tg_peak_bytes) if air.disjoint_tg_peak_bytes <= max_tg_b else 0
        if eff_reclaim > 0 and (eff_reclaim >= 512 or tgs_after > tgs_before):
            flags.add(
                f"DISJOINT_BRANCH_TG_ALIASING(static={eff_static_tg_bytes}B->peak={air.disjoint_tg_peak_bytes}B,"
                f"reclaim={eff_reclaim}B,tgs_per_core={tgs_before}->{tgs_after})"
            )
    if air.metal4_tensor_ops and not chip_prof.has_metal4_tensor:
        flags.add("UNSUPPORTED_METAL4_TENSOR")
    if air.mma_ops and not chip_prof.has_simdgroup_mma:
        flags.add("UNSUPPORTED_SIMDGROUP_MMA")
    if air.metal_std != chip_prof.metal_std:
        flags.add("METAL_LANGUAGE_REQUIRES_RUNTIME_VALIDATION")
    if air.loop_strided_or_gather_loads > 0 and air.loop_vec_coalesced_loads == 0:
        flags.add("UNCOALESCED_OR_SCALAR_GATHER")
    elif air.loop_vec_coalesced_loads == 0 and (air.loop_scalar_coalesced_loads > 0):
        flags.add("SCALAR_UNVECTORIZED_LOADS")
    if air.multi_pass_buffers:
        flags.add(f"MULTI_PASS_GLOBAL_REREAD({','.join(air.multi_pass_buffers[:2])})")
    if air.bank_conflict_arrays:
        if verified_smem_conflict:
            flags.add(f"SMEM_POW2_BANK_CONFLICT({air.bank_conflict_arrays[0]})")
        else:
            flags.add(f"SMEM_POW2_LAYOUT_HINT({air.bank_conflict_arrays[0]})")
    if air.uses_bf16 and not chip_prof.native_bf16:
        flags.add("EMULATED_BF16_ON_APPLE7")
    if air.global_atomics > 0:
        flags.add("GLOBAL_ATOMIC_CONTENTION")
    if air.barriers_in_loop > 0:
        flags.add(f"INNER_LOOP_BARRIERS({air.barriers_in_loop})")
    if air.unspecialized_fc:
        flags.add("UNSPECIALIZED_FC")
    elif air.est_live_regs_32b > 64:
        flags.add(f"HIGH_LIVE_REGISTERS(~{air.est_live_regs_32b}x32b)")

    fam_low = family.lower()
    needs_mma = any(k in fam_low for k in ("matmul", "attention", "mla")) or (
        "moe" in fam_low and any(int(w.get("M", w.get("m", 1))) >= 16 for w in wls)
    )
    if needs_mma and air.mma_ops == 0:
        flags.add("MISSING_SIMDGROUP_OR_MTL4_MMA")

    for wl in wls:
        t_dims = []
        for expr in raw_t:
            tv, unresolved = eval_grid_dim_checked(expr, wl)
            t_dims.append(tv)
            flags.update(f"UNRESOLVED_THREADS_EXPR({name})" for name in unresolved)
        t_dims += [1] * (3 - len(t_dims))
        threads_per_tg = math.prod(t_dims)
        occ = _compute_occupancy(air, threads_per_tg, chip_prof)
        eff_smem_bytes = air.pso_static_tg_bytes if air.pso_static_tg_bytes is not None else air.static_tg_bytes
        if 0 < eff_smem_bytes <= chip_prof.max_tg_mem_kb * 1024 and threads_per_tg > 0:
            core_max_threads = chip_prof.max_simdgroups_per_core * 32
            live_regs = max(12, air.est_live_regs_32b)
            sgs_per_tg = max(1, math.ceil(threads_per_tg / 32))
            sram_tgs = max(1, int((chip_prof.max_tg_mem_kb * 1024) // eff_smem_bytes))
            if not chip_prof.has_dynamic_caching:
                est_reg_threads = core_max_threads if live_regs <= 56 else int(core_max_threads * (56.0 / float(live_regs)))
            else:
                reg_kb_per_sg = max(1.5, (live_regs * 32 * 4) / 1024.0)
                no_smem_kb_per_tg = sgs_per_tg * reg_kb_per_sg
                est_reg_threads = max(
                    threads_per_tg,
                    int(math.floor(chip_prof.sram_pool_per_core_kb / max(2.0, no_smem_kb_per_tg))) * threads_per_tg,
                )
            eff_reg_ceiling = min(
                core_max_threads,
                air.pso_max_threads_per_tg if air.pso_max_threads_per_tg is not None else est_reg_threads,
            )
            reg_tgs = max(1, eff_reg_ceiling // max(1, threads_per_tg))
            sram_active_threads = min(core_max_threads, sram_tgs * threads_per_tg)
            reg_active_threads = min(core_max_threads, reg_tgs * threads_per_tg)
            if not air.unspecialized_fc and sram_tgs < reg_tgs and (
                sram_active_threads <= 256
                or (sram_tgs == 1 and sram_active_threads * 2 <= reg_active_threads)
            ):
                alias_hint = (
                    f",tg_arrays={len(air.tg_arrays)}_check_branch_aliasing"
                    if len(air.tg_arrays) >= 2
                    else ""
                )
                flags.add(
                    f"TG_SRAM_OCCUPANCY_CLIFF({eff_smem_bytes}B_caps_core_to_{sram_tgs}x{threads_per_tg}={sram_active_threads}t{alias_hint})"
                )
        if threads_per_tg % 32 != 0:
            flags.add(f"PARTIAL_SIMD_GROUP(threads={threads_per_tg})")
        if threads_per_tg > chip_prof.max_threads_per_tg or (
            air.pso_max_threads_per_tg is not None and threads_per_tg > air.pso_max_threads_per_tg
        ):
            flags.add(f"EXCEEDS_MAX_THREADS_PER_TG({threads_per_tg})")
        g_dims: list[int] = []
        for expr in raw_g:
            gv, unres = eval_grid_dim_checked(expr, wl)
            g_dims.append(gv)
            for sym in unres:
                flags.add(f"UNRESOLVED_GRID_EXPR({sym})")
        while len(g_dims) < 3:
            g_dims.append(1)

        num_tgs = max(1, g_dims[0] * g_dims[1] * g_dims[2])
        total_threads = num_tgs * threads_per_tg
        waves = num_tgs / float(chip_prof.gpu_cores)
        core_fill = min(1.0, waves)
        if waves < 1.0:
            flags.add(f"SEVERE_CORE_UNDERFILL({num_tgs}_TGs_on_{chip_prof.gpu_cores}_cores)")
        elif waves < 2.0:
            flags.add(f"LOW_WAVE_FILL({num_tgs}_TGs)")

        geom = _estimate_problem_geometry(wl, family)
        comp_bytes = geom["comp_bytes"]
        comp_flops = geom["comp_flops"]
        modeled_bytes, reuse_factor = _model_algorithmic_traffic(air, geom, num_tgs, threads_per_tg)

        comp_mb = comp_bytes / (1024.0 * 1024.0)
        traffic_mb = modeled_bytes / (1024.0 * 1024.0)
        if modeled_bytes > 2.2 * comp_bytes:
            flags.add(f"LOW_DATA_REUSE({modeled_bytes/comp_bytes:.1f}x_compulsory_bytes)")

        slc_hit = 1.0 if comp_mb <= 0.60 * chip_prof.slc_mb else (
            0.35 if comp_mb <= 1.25 * chip_prof.slc_mb else 0.0
        )
        raw_bw_gbs = slc_hit * chip_prof.slc_bw_gbs + (1.0 - slc_hit) * chip_prof.dram_bw_gbs
        bw_core_scale = min(1.0, 0.22 + 0.78 * min(1.0, waves / 1.5))
        eff_bw_bytes_per_us = (raw_bw_gbs * 1e3) * bw_core_scale * coalescing_eff
        est_mem_us = (modeled_bytes / max(1e3, eff_bw_bytes_per_us)) * smem_penalty

        work_per_thread = comp_flops / max(1.0, float(total_threads))
        simd_parallel_boost = 1.0
        if air.simd_collectives == 0 and air.mma_ops == 0 and threads_per_tg <= 32 and work_per_thread > 512:
            simd_parallel_boost = 0.35
            flags.add("SERIAL_THREAD_REDUCTION_NO_SIMD")

        if air.metal4_tensor_ops > 0 and chip_prof.has_metal4_tensor:
            peak_tflops = chip_prof.mma_tflops
        elif air.mma_ops > 0 and chip_prof.has_simdgroup_mma:
            peak_tflops = chip_prof.mma_tflops * (0.45 if chip_prof.has_metal4_tensor else 0.85)
        else:
            peak_tflops = chip_prof.fp32_tflops

        bf16_factor = 0.45 if (air.uses_bf16 and not chip_prof.native_bf16) else 1.0
        bitop_overhead = 1.0 + 0.03 * min(16, air.loop_int_bitops) + 0.10 * min(8, air.loop_fdiv_transcendentals)
        eff_flops_per_us = (
            peak_tflops * 1e6 * core_fill * occ * bf16_factor * simd_parallel_boost
        ) / bitop_overhead
        est_compute_us = (comp_flops / max(1e3, eff_flops_per_us)) * smem_penalty

        est_trip = max(1.0, min(256.0, geom["red_len"] / max(32.0, float(air.loop_step_hint or threads_per_tg))))
        barrier_us = (air.barriers_in_loop * est_trip * 0.045 + max(0, air.barriers_total - air.barriers_in_loop) * 0.08) / max(0.25, core_fill)
        atomic_us = (0.35 * air.global_atomics * math.log2(max(2, num_tgs))) if air.global_atomics > 0 else 0.0
        est_launch_us = chip_prof.launch_gap_us + barrier_us + atomic_us

        active_body_us = max(est_mem_us, est_compute_us) + 0.25 * min(est_mem_us, est_compute_us)
        est_total_us = est_launch_us + active_body_us

        if est_launch_us >= 0.45 * est_total_us or waves < 0.75:
            dom = "LAUNCH_OR_UNDERFILL_BOUND"
        elif est_compute_us > 1.15 * est_mem_us:
            dom = "COMPUTE_OR_OCCUPANCY_BOUND"
        else:
            dom = "SLC_OR_DRAM_MEMORY_BOUND"

        wl_costs.append(
            WorkloadCost(
                workload=wl,
                threads_per_tg=threads_per_tg,
                num_tgs=num_tgs,
                waves_per_core=round(waves, 2),
                occupancy_factor=round(occ, 3),
                coalescing_efficiency=round(coalescing_eff, 3),
                tile_reuse_factor=reuse_factor,
                compulsory_mb=round(comp_mb, 3),
                modeled_traffic_mb=round(traffic_mb, 3),
                est_launch_us=round(est_launch_us, 3),
                est_mem_us=round(est_mem_us, 3),
                est_compute_us=round(est_compute_us, 3),
                est_total_us=round(est_total_us, 3),
                dominant_regime=dom,
            )
        )

    log_sum = sum(math.log(max(1e-3, wc.est_total_us)) for wc in wl_costs)
    geomean_us = math.exp(log_sum / len(wl_costs))
    worst_wc = max(wl_costs, key=lambda w: w.est_total_us)

    return KernelCostEstimate(
        chip_id=chip_prof.chip_id,
        function_name=air.function_name,
        family=family,
        geomean_est_us=round(geomean_us, 3),
        worst_workload_est_us=worst_wc.est_total_us,
        primary_bottleneck=worst_wc.dominant_regime,
        bottleneck_flags=sorted(flags),
        workload_costs=wl_costs,
        air_profile=air,
        eligible_for_ranking=air.eligible_for_ranking and not any(
            flag.startswith(("UNAVAILABLE", "UNRESOLVED", "UNSUPPORTED", "EXCEEDS", "UNSPECIALIZED_FC")) for flag in flags
        ),
        limitations=[
            "All latency, occupancy, traffic, cache, coalescing and bottleneck outputs are static hypotheses, not measurements.",
            "PSO reflection reports limits; it does not measure allocated registers, resident waves or runtime occupancy.",
            "Chip throughput and bandwidth parameters are assumptions, not calibration of this device.",
            "A chip's default Metal language version is not a hardware capability ceiling; target SDK/runtime support must be verified separately.",
            *(
                ["Suppressed TG_SRAM_OCCUPANCY_CLIFF and HIGH_LIVE_REGISTERS alarms because kernel has UNSPECIALIZED_FC; re-run with --fc."]
                if air.unspecialized_fc
                else []
            ),
            *air.limitations,
        ],
    )


def compare_kernels_static(
    code_a: str,
    dispatch_a: dict[str, Any],
    code_b: str,
    dispatch_b: dict[str, Any],
    workloads: list[dict[str, int]],
    chip: ChipProfile | str,
    *,
    family: str = "",
    function_name: str | None = None,
) -> dict[str, Any]:
    """Statically rank two `.metal` kernels `(A, B)` on `chip` without GPU execution."""
    chip_prof = resolve_chip_profile(chip) if isinstance(chip, str) else chip
    ir_a, back_a, err_a = compile_msl_to_air(code_a, metal_std=chip_prof.metal_std)
    ir_b, back_b, err_b = compile_msl_to_air(code_b, metal_std=chip_prof.metal_std)

    air_a = (
        parse_air_llvm_ir(ir_a, function_name=function_name, backend_tag=back_a, metal_std=chip_prof.metal_std, original_msl=code_a)
        if ir_a else analyze_msl_source_fallback(code_a, function_name, backend_tag=back_a, metal_std=chip_prof.metal_std, compile_error=err_a)
    )
    air_b = (
        parse_air_llvm_ir(ir_b, function_name=function_name, backend_tag=back_b, metal_std=chip_prof.metal_std, original_msl=code_b)
        if ir_b else analyze_msl_source_fallback(code_b, function_name, backend_tag=back_b, metal_std=chip_prof.metal_std, compile_error=err_b)
    )

    est_a = evaluate_kernel_cost(air_a, dispatch_a, workloads, chip_prof, family=family)
    est_b = evaluate_kernel_cost(air_b, dispatch_b, workloads, chip_prof, family=family)

    eligible = est_a.eligible_for_ranking and est_b.eligible_for_ranking
    winner = ("A" if est_a.geomean_est_us < est_b.geomean_est_us else "B") if eligible else None
    pred_ratio = est_b.geomean_est_us / max(1e-3, est_a.geomean_est_us) if eligible else None
    return {
        "chip_id": chip_prof.chip_id,
        "predicted_winner": winner,
        "predicted_speedup_a_over_b": round(pred_ratio, 3) if pred_ratio is not None else None,
        "eligible_for_ranking": eligible,
        "evidence_kind": "static_hypothesis",
        "measured": False,
        "limitations": est_a.limitations + est_b.limitations,
        "est_a": est_a,
        "est_b": est_b,
    }


def render_turn1_guardrails(
    chip: ChipProfile | str,
    *,
    family: str = "",
    enable_specializations: bool = True,
) -> str:
    """Phase 1 (Turn-1) lean guardrail block (~85 tokens): protects numerical parity while exposing `#ifndef` knobs."""
    ch = resolve_chip_profile(chip) if isinstance(chip, str) else chip
    fam = family.lower()
    algo_hint = (
        "Use `simd_sum` / `simd_max` across the 32-lane SIMD group + vectorized 16B loads where aligned; guard non-multiple tail elements cleanly."
        if not any(x in fam for x in ("matmul", "attention"))
        else "Use `simdgroup_matrix` 8x8 tiles (or cooperative SIMD reduction on small M) with bounds-checked shared-memory staging."
    )
    lines = [
        f"=== METAL X-RAY TURN-1 GUARDRAILS ({ch.display_name} | {ch.gpu_cores} GPU cores, SIMD=32) ===",
        f"1. Correctness First: Preserve exact `kernel void` signature, `Params` struct ABI, and non-multiple tail bounds (`idx < N`). `grid` is NUMBER OF THREADGROUPS (not total threads); launch >= {ch.gpu_cores * 2} TGs when output size permits.",
        f"2. Core Idiom: {algo_hint} In cross-SIMD reductions (`threadgroup float red[NSG]`), ALWAYS guard with `(lane < NSG ? red[lane] : 0.0f)`, NEVER `(tid < NSG)`.",
    ]
    if enable_specializations:
        lines.append(
            "3. Parameterizable Tuning: Expose 1-2 `#ifndef` compile-time constants (`#ifndef XRAY_TG\\n#define XRAY_TG 128\\n#endif`, `#ifndef XRAY_RPSG\\n#define XRAY_RPSG 2\\n#endif`) and optional `\"specializations\"` list so Metal X-Ray can sweep and verify the fastest parity-passing config."
        )
    return "\n".join(lines)


def render_compact_turn2_digest(
    code: str,
    dispatch: dict[str, Any],
    workloads: list[dict[str, int]],
    chip: ChipProfile | str,
    *,
    family: str = "",
    function_name: str | None = None,
    measured_score_row: dict[str, Any] | None = None,
    diff_verdict: Any | None = None,
    require_available: bool = False,
    allow_remote: bool = True,
) -> str:
    """Phase 2 (Turn-2+) surgical forensics block (~220 tokens): AIR loop/memory metrics + PSO cap + diff-fuzz root cause."""
    ch = resolve_chip_profile(chip) if isinstance(chip, str) else chip
    ir_txt, backend, err = compile_msl_to_air(code, metal_std=ch.metal_std, allow_remote=allow_remote)
    air = (
        parse_air_llvm_ir(ir_txt, function_name=function_name, backend_tag=backend, metal_std=ch.metal_std, original_msl=code)
        if ir_txt else analyze_msl_source_fallback(code, function_name, backend_tag=backend, metal_std=ch.metal_std, compile_error=err)
    )
    est = evaluate_kernel_cost(air, dispatch, workloads, ch, family=family)
    if require_available and not est.eligible_for_ranking:
        raise ValueError("Static ranking unavailable: " + "; ".join(est.bottleneck_flags + air.limitations))
    min_wc = min(est.workload_costs, key=lambda w: w.waves_per_core)

    lines: list[str] = [
        f"=== METAL X-RAY TURN-2 FORENSICS (`{air.function_name}` on {ch.display_name}) ===",
        f"Evidence: {air.evidence_kind}; {'AVAILABLE' if est.eligible_for_ranking else 'UNAVAILABLE for ranking'}; static hypotheses only, not measured occupancy/registers or speedup.",
    ]
    if diff_verdict is not None:
        d_dict = diff_verdict.to_dict() if hasattr(diff_verdict, "to_dict") else dict(diff_verdict)
        if not d_dict.get("parity_passed"):
            lines.append(f"CRITICAL PARITY BUG [{d_dict.get('bug_category')}]: {d_dict.get('diagnostic_summary')}")
        else:
            sp_s = f" ({d_dict['measured_speedup_vs_baseline']}x on tiny probe)" if d_dict.get("measured_speedup_vs_baseline") else ""
            lines.append(f"Parity Probe: PASSED aligned + odd-tail poison-canary checks{sp_s}; focus strictly on bottleneck below.")

    if measured_score_row and measured_score_row.get("workloads"):
        wls_sorted = sorted(measured_score_row["workloads"], key=lambda w: float(w.get("speedup") or 0.0))
        parts = [
            f"{w.get('workload')}:{float(w.get('cand_us') or 0):.1f}us/{float(w.get('base_us') or 0):.1f}us ({float(w.get('speedup') or 0):.2f}x)"
            for w in wls_sorted[:3]
        ]
        lines.append("Measured Slowest Shapes: " + " | ".join(parts))

    pso_note = f", pso_max_threads={air.pso_max_threads_per_tg}" if air.pso_max_threads_per_tg is not None else ""
    if air.pso_static_tg_bytes is not None:
        pso_note += f", pso_static_tg={air.pso_static_tg_bytes}B"
    eff_smem_for_note = air.pso_static_tg_bytes if air.pso_static_tg_bytes is not None else air.static_tg_bytes
    eff_reclaim_note = (
        max(0, eff_smem_for_note - air.disjoint_tg_peak_bytes)
        if air.disjoint_tg_reclaimable_bytes > 0 and air.disjoint_tg_peak_bytes > 0
        else 0
    )
    smem_note = f"smem={air.static_tg_bytes}B"
    if eff_reclaim_note > 0:
        smem_note += f"(peak_branch={air.disjoint_tg_peak_bytes}B,reclaim={eff_reclaim_note}B)"
    lines.append(
        f"AIR & AGX Regime: {est.primary_bottleneck} | loops={air.num_loops}, vec_loads={air.loop_vec_coalesced_loads}, "
        f"scalar_loads={air.loop_scalar_coalesced_loads}, strided_gather={air.loop_strided_or_gather_loads}, "
        f"simd_ops={air.simd_collectives}, mma_ops={air.mma_ops}, barriers_in_loop={air.barriers_in_loop}, "
        f"{smem_note}, live_regs=~{air.est_live_regs_32b}x32b{pso_note}"
    )
    lines.append(
        f"Wave & Reuse Model: min_grid={min_wc.num_tgs} TGs ({min_wc.waves_per_core:.2f} waves/core), "
        f"occ={min_wc.occupancy_factor:.2f}, coalesce={min_wc.coalescing_efficiency:.2f}, tile_reuse={min_wc.tile_reuse_factor:.1f}x"
    )
    if est.bottleneck_flags:
        lines.append("Actionable Bottleneck Flags: " + ", ".join(est.bottleneck_flags[:5]))
    if not est.eligible_for_ranking:
        lines.extend("Limitation: " + limitation for limitation in air.limitations)
    return "\n".join(lines)


def render_synthesis_dossier(
    code: str,
    dispatch: dict[str, Any],
    workloads: list[dict[str, int]],
    target_chips: list[str | ChipProfile],
    *,
    family: str = "",
    function_name: str | None = None,
    measured_score_row: dict[str, Any] | None = None,
    require_available: bool = False,
    allow_remote: bool = True,
) -> str:
    """Produce a full multi-chip Synthesis Dossier for deep offline kernel analysis + autotuning."""
    chips = [resolve_chip_profile(c) if isinstance(c, str) else c for c in (target_chips or ["m5_max_40c"])]
    profiles: dict[str, AIRKernelProfile] = {}
    estimates: list[tuple[ChipProfile, AIRKernelProfile, KernelCostEstimate]] = []
    for chip in chips:
        if chip.metal_std not in profiles:
            ir_txt, backend, err = compile_msl_to_air(code, metal_std=chip.metal_std, allow_remote=allow_remote)
            profiles[chip.metal_std] = (
                parse_air_llvm_ir(ir_txt, function_name=function_name, backend_tag=backend, metal_std=chip.metal_std, original_msl=code)
                if ir_txt else analyze_msl_source_fallback(code, function_name, backend_tag=backend, metal_std=chip.metal_std, compile_error=err)
            )
        air = profiles[chip.metal_std]
        estimate = evaluate_kernel_cost(air, dispatch, workloads, chip, family=family)
        if require_available and not estimate.eligible_for_ranking:
            raise ValueError(f"Static ranking unavailable on {chip.chip_id}: " + "; ".join(estimate.bottleneck_flags + air.limitations))
        estimates.append((chip, air, estimate))

    lines: list[str] = [
        f"=== METAL X-RAY SYNTHESIS DOSSIER: `{estimates[0][1].function_name}` ===",
        "All estimates are static hypotheses, not measured occupancy/registers or speedup.",
    ]

    if measured_score_row and measured_score_row.get("workloads"):
        wls_sorted = sorted(measured_score_row["workloads"], key=lambda w: float(w.get("speedup") or 0.0))
        parts = [
            f"{w.get('workload')}:{float(w.get('cand_us') or 0):.1f}us/{float(w.get('base_us') or 0):.1f}us ({float(w.get('speedup') or 0):.2f}x)"
            for w in wls_sorted[:4]
        ]
        lines.append("Measured Timing (worst-first): " + " | ".join(parts))

    for ch, air, ch_est in estimates:
        lines.append(
            f"Evidence [{ch.chip_id}]: {air.evidence_kind}; "
            f"{'AVAILABLE' if ch_est.eligible_for_ranking else 'UNAVAILABLE for ranking'}; "
            f"standard={air.metal_std}, backend={air.compile_backend}"
        )
        eff_smem_d = air.pso_static_tg_bytes if air.pso_static_tg_bytes is not None else air.static_tg_bytes
        eff_reclaim_d = (
            max(0, eff_smem_d - air.disjoint_tg_peak_bytes)
            if air.disjoint_tg_reclaimable_bytes > 0 and air.disjoint_tg_peak_bytes > 0
            else 0
        )
        smem_s = f"static_smem={air.static_tg_bytes}B"
        if eff_reclaim_d > 0:
            smem_s += f" (peak_branch={air.disjoint_tg_peak_bytes}B, reclaim={eff_reclaim_d}B)"
        lines.append(
            f"AIR Static Forensics: loops={air.num_loops} (depth={air.max_loop_depth}), "
            f"loop_loads=[vec_coal={air.loop_vec_coalesced_loads}, scalar_coal={air.loop_scalar_coalesced_loads}, "
            f"strided_gather={air.loop_strided_or_gather_loads}, uniform={air.loop_uniform_loads}], "
            f"max_vec={air.max_vec_load_bytes}B, simd_ops={air.simd_collectives}, mma_ops={air.mma_ops}, "
            f"barriers={air.barriers_total} (in_loop={air.barriers_in_loop}), "
            f"{smem_s}, est_live_regs={air.est_live_regs_32b}x32b"
        )
        min_wave_wc = min(ch_est.workload_costs, key=lambda w: w.waves_per_core)
        lines.append(
            f"[{ch.chip_id} | {ch.gpu_family.upper()} {ch.gpu_cores}c] est_geomean={ch_est.geomean_est_us:.1f}us | "
            f"regime={ch_est.primary_bottleneck} | occ={min_wave_wc.occupancy_factor:.2f} | "
            f"coalesce={min_wave_wc.coalescing_efficiency:.2f} | tile_reuse={min_wave_wc.tile_reuse_factor:.1f}x | "
            f"min_grid={min_wave_wc.num_tgs} TGs ({min_wave_wc.waves_per_core:.2f} waves/core)"
        )
        if ch_est.bottleneck_flags:
            lines.append("  Flags: " + ", ".join(ch_est.bottleneck_flags))
        if not ch_est.eligible_for_ranking:
            lines.append("  UNAVAILABLE for ranking: " + "; ".join(air.limitations))

    for ch, _, ch_est in estimates:
        decode_dom = any(wc.waves_per_core < 1.5 or wc.compulsory_mb < 0.5 for wc in ch_est.workload_costs)
        lines.append("")
        lines.append(render_chip_idiom_sheet(ch, family=family, decode_dominant=decode_dom))

    return "\n".join(lines)
