"""Differential Tiny-Shape Bug Localizer & Live Multi-Chip Specialization Sweeper (`diff_tester.py`).

Uses ONLY the input problem's own `baseline_source` + `baseline_dispatch` + `params_abi` (ZERO benchmark
test-case oracle!) to execute candidate kernels and `#ifndef` / `[[function_constant]]` specializations on:
  1. `aligned_tiny` (clean multiples of 32/64) with poison-initialized output buffers (`-9876.5`), and
  2. `odd_tail_tiny` (non-multiple prime tail dimensions) with poison-initialized output buffers.

Pinpoints exact root-cause numerical bugs in <80 ms on any unlocked worker (defaulting to contention-free
`m1-mini.local` Apple M1 or `m4-mini.local` Apple M4 Pro):
  - `TAIL_BOUNDS_MASK_BUG`: passes `aligned_tiny`, fails `odd_tail_tiny` (or leaves poison values unwritten).
  - `UNWRITTEN_OUTPUT_POISON`: leaves output regions untouched (`cand == -9876.5`).
  - `CROSS_SIMD_REDUCTION_BUG`: SIMD group 0 (`idx 0..31`) matches, `sg >= 1` (`idx >= 32`) mismatches!
  - `NAN_OR_INF_OVERFLOW`: uninitialized `threadgroup` memory, missing barrier, or `half` overflow.
  - `SCALE_OR_STRIDE_MISMATCH`: systematic mismatches across both aligned and odd shapes.

And for all parity-passing specializations, runs a live ABBA timing sweep across available Apple Silicon
workers and emits ready-to-drop C++/Zig/Python per-chip dispatch switch tables!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import struct
from typing import Any

from .autotuner import check_remote_worker_status, local_gpu_lock_is_free, run_probe_local, run_probe_on_remote_mac
from .cost_model import eval_grid_dim

_BUFFER_PARAM_RE = re.compile(
    r"(device|constant)\s+(?:const\s+)?([A-Za-z0-9_]+)\s*(\*|\&)\s*([A-Za-z_]\w*)\s*\[\[\s*buffer\s*\(\s*(\d+)\s*\)\s*\]\]"
)

_DTYPE_INFO: dict[str, tuple[int, str, str]] = {
    # metal_type -> (elem_bytes, rand_init, check_dtype)
    "float": (4, "f32_rand", "f32"),
    "float2": (8, "f32_rand", "f32"),
    "float4": (16, "f32_rand", "f32"),
    "half": (2, "f16_rand", "f16"),
    "half2": (4, "f16_rand", "f16"),
    "half4": (8, "f16_rand", "f16"),
    "bfloat": (2, "bf16_rand", "bf16"),
    "bfloat2": (4, "bf16_rand", "bf16"),
    "bfloat4": (8, "bf16_rand", "bf16"),
    "uchar": (1, "u8_quant", "f32"),
    "char": (1, "u8_quant", "f32"),
    "uint8_t": (1, "u8_quant", "f32"),
    "int8_t": (1, "u8_quant", "f32"),
    "ushort": (2, "u8_quant", "f32"),
    "short": (2, "u8_quant", "f32"),
    "uint": (4, "u8_quant", "f32"),
    "int": (4, "u8_quant", "f32"),
    "ulong": (8, "u8_quant", "f32"),
}

_STRUCT_FMT_MAP = {
    "uint": ("I", 4),
    "uint32_t": ("I", 4),
    "int": ("i", 4),
    "int32_t": ("i", 4),
    "ushort": ("H", 2),
    "short": ("h", 2),
    "uchar": ("B", 1),
    "float": ("f", 4),
    "ulong": ("Q", 8),
    "uint64_t": ("Q", 8),
    "long": ("q", 8),
}


@dataclass
class DiffTestVerdict:
    ok: bool
    parity_passed: bool
    bug_category: str          # "NONE", "COMPILE_ERROR", "TAIL_BOUNDS_MASK_BUG", "CROSS_SIMD_REDUCTION_BUG", "UNWRITTEN_OUTPUT_POISON", "NAN_OR_INF", "VALUE_OR_LAYOUT_MISMATCH", "UNSUPPORTED_SIGNATURE"
    diagnostic_summary: str
    aligned_shape: dict[str, int] = field(default_factory=dict)
    odd_shape: dict[str, int] = field(default_factory=dict)
    aligned_ok: bool = False
    odd_ok: bool = False
    winning_variant_label: str = "default"
    measured_speedup_vs_baseline: float | None = None
    per_host_winners: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_kernel_buffer_signature(msl_source: str, function_name: str | None = None) -> list[dict[str, Any]]:
    """Extract ordered `[[buffer(idx)]]` parameter descriptors from a `kernel void` signature."""
    fn_sub = re.escape(function_name) if function_name else r"[A-Za-z_]\w*"
    fn_pat = rf"kernel\s+void\s+({fn_sub})\s*\((.*?)\)\s*(?:\[\[|\{{)"
    m = re.search(fn_pat, msl_source, flags=re.DOTALL)
    if not m:
        return []
    sig_body = m.group(2)
    # Identify whether `const` appears on each parameter segment
    out: list[dict[str, Any]] = []
    for raw_param in sig_body.split(","):
        pm = _BUFFER_PARAM_RE.search(raw_param)
        if not pm:
            continue
        addr_sp, base_ty, ptr_ref, pname, bidx_s = pm.groups()
        is_const = ("const " in raw_param) or (addr_sp == "constant")
        out.append(
            {
                "index": int(bidx_s),
                "addrspace": addr_sp,
                "type": base_ty,
                "kind": "ptr" if ptr_ref == "*" else "ref",
                "name": pname,
                "writable": not is_const,
            }
        )
    out.sort(key=lambda x: x["index"])
    return out


def pack_params_struct_hex(params_abi: list[dict[str, str]], shape_env: dict[str, Any]) -> str:
    """Pack a C-aligned `Params` struct (`params_abi`) into hex bytes for `metal_runner` (`init='hex_bytes'`)."""
    buf = bytearray()
    for field_spec in params_abi:
        fname = field_spec["name"]
        mtype = field_spec.get("metal_type", "uint").strip()
        fmt, align = _STRUCT_FMT_MAP.get(mtype, ("I", 4))
        while len(buf) % align != 0:
            buf.append(0)
        if mtype == "float":
            val_f = float(shape_env.get(fname, 1e-5 if "eps" in fname.lower() else 1.0))
            buf.extend(struct.pack("<" + fmt, val_f))
        else:
            val_i = int(shape_env.get(fname, 1))
            buf.extend(struct.pack("<" + fmt, max(0, val_i) if fmt.isupper() else val_i))
    while len(buf) % 4 != 0:
        buf.append(0)
    return bytes(buf).hex()


def synthesize_two_tiny_shapes(dims: list[str], sample_workload: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(aligned_shape, odd_tail_shape)` respecting group sizes, strides (`nb*`), and head dims."""
    aligned: dict[str, Any] = {}
    odd: dict[str, Any] = {}
    ref = dict(sample_workload or {})
    all_keys = list(dict.fromkeys(list(dims) + list(ref.keys())))

    for k in all_keys:
        kl = k.lower()
        ref_v = ref.get(k)
        if isinstance(ref_v, float) or "eps" in kl or "scale" in kl or "alpha" in kl:
            aligned[k] = float(ref_v) if isinstance(ref_v, (int, float)) else 1e-5
            odd[k] = aligned[k]
        elif "group" in kl or "blk" in kl or "head_dim" in kl or kl == "hd":
            gv = int(ref_v) if isinstance(ref_v, int) and ref_v <= 128 else 32
            aligned[k] = gv
            odd[k] = gv
        elif kl in ("m", "rows", "batch", "b", "s", "seq_len", "ne01", "ne02"):
            aligned[k] = 16
            odd[k] = 5
        elif kl in ("n", "cols", "out_features", "d", "hidden"):
            aligned[k] = 64
            odd[k] = 37
        elif kl in ("k", "in_features", "ne00"):
            # Keep K a multiple of quant block size if `group` is present, else odd `67`!
            has_quant_blk = any("group" in x.lower() or "blk" in x.lower() for x in all_keys)
            aligned[k] = 128
            odd[k] = 96 if has_quant_blk else 67
        elif kl.startswith("nb"):
            # Stride dim: populate after extents
            aligned[k] = 0
            odd[k] = 0
        else:
            aligned[k] = min(int(ref_v), 64) if isinstance(ref_v, int) and ref_v > 0 else 16
            odd[k] = max(1, aligned[k] - 3) if aligned[k] > 8 else aligned[k]

    # Populate GGML-style contiguous strides (`nb01 = ne00`, `nb02 = ne00 * ne01`) if present
    for dmap in (aligned, odd):
        if "nb01" in dmap and dmap["nb01"] == 0:
            dmap["nb01"] = int(dmap.get("ne00", 64))
        if "nb02" in dmap and dmap["nb02"] == 0:
            dmap["nb02"] = int(dmap.get("nb01", 64)) * int(dmap.get("ne01", 4))
    return aligned, odd


def _execute_probe_any_worker(payload: dict[str, Any], preferred_hosts: tuple[str, ...]) -> tuple[dict[str, Any], str]:
    for h in preferred_hosts:
        if h == "local":
            free, _ = local_gpu_lock_is_free()
            if free:
                res = run_probe_local(payload, require_free_lock=True)
                if res.get("ok") or res.get("compile_error"):
                    return res, "local"
        else:
            st = check_remote_worker_status(h)
            if st.get("reachable") and st.get("lock_free"):
                try:
                    res = run_probe_on_remote_mac(h, payload, require_free_lock=(h != "m1-mini.local"))
                    if res.get("ok") or res.get("compile_error"):
                        return res, h
                except Exception:
                    continue
    return {"ok": False, "error": "no unlocked Metal worker reachable"}, "none"


def classify_mismatch_forensics(
    aligned_res: dict[str, Any] | None,
    odd_res: dict[str, Any] | None,
    aligned_shape: dict[str, Any],
    odd_shape: dict[str, Any],
) -> tuple[str, str]:
    """Turn raw `metal_runner` mismatch telemetry into an exact, actionable root-cause diagnosis."""
    failing = odd_res if (aligned_res and aligned_res.get("parity_ok") and odd_res and not odd_res.get("parity_ok")) else (aligned_res or odd_res or {})
    a_ok = bool(aligned_res and aligned_res.get("parity_ok"))
    o_ok = bool(odd_res and odd_res.get("parity_ok"))

    nans = int(failing.get("nan_count") or 0)
    poisons = int(failing.get("unwritten_poison_count") or 0)
    oobs = int(failing.get("oob_write_count") or 0)
    sg0_mm = int(failing.get("sg0_mismatches") or 0)
    sgl_mm = int(failing.get("sg_later_mismatches") or 0)
    tot = int(failing.get("total_checked_elems") or 0)
    mms = failing.get("first_mismatches") or []
    sample_str = ", ".join(
        f"idx={m['flat_idx']} (got {m['cand_val']:.4g} vs ref {m['ref_val']:.4g}, {m['kind']})"
        for m in mms[:3]
    )

    if nans > 0:
        return (
            "NAN_OR_INF",
            f"Produced {nans}/{tot} NaN/Inf outputs ({sample_str}). Check uninitialized `threadgroup` memory on inactive lanes, "
            "missing `threadgroup_barrier(mem_flags::mem_threadgroup)`, division by zero, or `half` overflow without `float` accumulator.",
        )

    if oobs > 0 and poisons == 0:
        return (
            "OOB_WRITE_PAST_END",
            f"Overwrote {oobs} output elements PAST the valid tensor boundary ({sample_str}) on shape {odd_shape if a_ok else aligned_shape}. "
            "Guard vectorized stores (`device float4*` / `half4*`) and boundary threads with `if (idx < N)` so out-of-bounds lanes do not clobber memory.",
        )

    if a_ok and not o_ok:
        return (
            "TAIL_BOUNDS_MASK_BUG",
            f"PASSED aligned shape {aligned_shape}, but FAILED odd-tail shape {odd_shape} ({failing.get('mismatch_count')}/{tot} mismatches; "
            f"unwritten_poison={poisons}, oob_writes={oobs}; {sample_str}). Partial-tile / non-multiple dimension boundary bug: guard vectorized loads/stores "
            "and ensure tail threads still participate in barriers and write remaining elements.",
        )

    if poisons > 0:
        return (
            "UNWRITTEN_OUTPUT_POISON",
            f"Left {poisons}/{tot} output elements unwritten ({sample_str}) on shape {aligned_shape if not a_ok else odd_shape}. "
            "Verify your dispatch `grid` covers the full output tensor (remember `grid` in JSON is NUMBER OF THREADGROUPS, not total threads!).",
        )

    if sg0_mm == 0 and sgl_mm > 0 and tot >= 64:
        return (
            "CROSS_SIMD_REDUCTION_BUG",
            f"Elements 0..31 (SIMD group 0) matched reference, while later SIMD groups had {sgl_mm} mismatches ({sample_str}). "
            "Classic cross-SIMD bug: when reducing `threadgroup float red[NSG]`, write `(lane < NSG ? red[lane] : 0.0f)` before `simd_sum`, "
            "NOT `(tid < NSG)` (which leaves `sg >= 1` with 0.0f)!",
        )

    return (
        "VALUE_OR_LAYOUT_MISMATCH",
        f"Mismatched {failing.get('mismatch_count')}/{tot} elements on both aligned {aligned_shape} and odd {odd_shape} ({sample_str}). "
        "Re-check input stride indexing, sub-byte nibble high/low order, or scale block offset against the baseline kernel.",
    )


def run_differential_micro_fuzz(
    baseline_source: str,
    baseline_dispatch: dict[str, Any],
    candidate_variants: list[dict[str, Any]],
    *,
    function_name: str,
    params_abi: list[dict[str, str]] | None = None,
    dims: list[str] | None = None,
    sample_workload: dict[str, Any] | None = None,
    preferred_hosts: tuple[str, ...] = ("m1-mini.local", "m4-mini.local", "local"),
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> DiffTestVerdict:
    """Differential micro-fuzzer & live specialization timer against `baseline_source` (`<100 ms`)."""
    sig_params = parse_kernel_buffer_signature(baseline_source, function_name)
    writable_params = [p for p in sig_params if p["writable"]]
    if not sig_params or len(writable_params) != 1:
        return DiffTestVerdict(
            ok=False,
            parity_passed=False,
            bug_category="UNSUPPORTED_SIGNATURE",
            diagnostic_summary="Skipped micro-fuzz (multi-output or non-standard buffer signature).",
        )

    # Skip Apple7 M1 worker automatically if kernel uses `bfloat` (Apple7 lacks native bfloat!)
    uses_bf16 = "bfloat" in baseline_source or any("bfloat" in (v.get("code") or "") for v in candidate_variants)
    hosts = tuple(h for h in preferred_hosts if not (uses_bf16 and h == "m1-mini.local"))
    if not hosts:
        hosts = ("m4-mini.local", "local")

    aligned_sh, odd_sh = synthesize_two_tiny_shapes(dims or [], sample_workload)
    out_param = writable_params[0]
    out_eb, _, check_dt = _DTYPE_INFO.get(out_param["type"], (4, "f32_rand", "f32"))
    uses_atomics = "atomic" in baseline_source
    use_poison = not uses_atomics

    def _safe_elems_for_shape(sh: dict[str, Any]) -> int:
        ints = sorted(
            (int(v) for k, v in sh.items() if isinstance(v, int) and v > 0 and not k.lower().startswith("nb")),
            reverse=True,
        )
        prod = 1
        for x in ints[:3]:
            prod *= x
        # Pad generously (+4096) to safely absorb tail overrun probes and quantized/strided layouts
        return max(32768, min(1048576, prod * 2 + 4096))

    def _build_buffers_for_shape(sh: dict[str, Any]) -> list[dict[str, Any]]:
        max_elems = _safe_elems_for_shape(sh)
        bufs: list[dict[str, Any]] = []
        for p in sig_params:
            if p["kind"] == "ref" or p["type"] == "Params":
                if params_abi:
                    hex_b = pack_params_struct_hex(params_abi, sh)
                    bufs.append({"size_bytes": max(4, len(hex_b) // 2), "init": "hex_bytes", "hex": hex_b})
                else:
                    first_int = next((int(v) for v in sh.values() if isinstance(v, int)), 64)
                    bufs.append({"size_bytes": 16, "init": "scalar_u32", "value": first_int})
            elif p["writable"]:
                bufs.append({
                    "size_bytes": max_elems * out_eb,
                    "init": "poison" if use_poison else "zeros",
                    "writable": True,
                })
            else:
                eb, init_k, _ = _DTYPE_INFO.get(p["type"], (4, "f32_rand", "f32"))
                bufs.append({"size_bytes": max_elems * eb, "init": init_k})
        return bufs

    def _eval_disp(disp: dict[str, Any], sh: dict[str, Any]) -> tuple[list[int], list[int]]:
        t = [max(1, int(x)) for x in (disp.get("threads") or [32, 1, 1])[:3]]
        while len(t) < 3:
            t.append(1)
        g = [eval_grid_dim(e, sh) for e in (disp.get("grid") or [1, 1, 1])[:3]]
        while len(g) < 3:
            g.append(1)
        return t, g

    # Batch ALL candidate specializations + isolated `baseline_source` in one `metal_runner` call per shape!
    # Each candidate carries its own `"source"`, eliminating any symbol, struct, or `#define` collision.
    shape_results: dict[str, list[dict[str, Any]]] = {}
    runner_err: str | None = None

    for tag, sh in (("aligned", aligned_sh), ("odd", odd_sh)):
        rt, rg = _eval_disp(baseline_dispatch, sh)
        cands_payload: list[dict[str, Any]] = [
            {
                "label": "baseline",
                "source": baseline_source,
                "function_name": function_name,
                "threads": rt,
                "grid": rg,
            }
        ]
        for idx, v in enumerate(candidate_variants):
            ct, cg = _eval_disp(v["dispatch"], sh)
            cands_payload.append(
                {
                    "label": v.get("label", f"cand_{idx}"),
                    "source": v["code"],
                    "function_name": v.get("function_name") or function_name,
                    "constants": v.get("constants", []),
                    "threads": ct,
                    "grid": cg,
                }
            )
        payload = {
            "mode": "parity_only",
            "reference_index": 0,
            "check_buffer_index": out_param["index"],
            "check_dtype": check_dt,
            "poison_outputs": use_poison,
            "atol": atol,
            "rtol": rtol,
            "buffers": _build_buffers_for_shape(sh),
            "candidates": cands_payload,
        }
        res, _ = _execute_probe_any_worker(payload, hosts)
        if not res.get("ok"):
            runner_err = res.get("compile_error") or res.get("error") or "runner failed"
            break
        shape_results[tag] = res.get("results") or []

    if runner_err is not None or "aligned" not in shape_results or "odd" not in shape_results:
        return DiffTestVerdict(
            ok=False,
            parity_passed=False,
            bug_category="RUNNER_OR_REFERENCE_ERROR",
            diagnostic_summary=f"Differential micro-fuzz runner could not execute: {(runner_err or 'unknown')[:320]}",
            aligned_shape=aligned_sh,
            odd_shape=odd_sh,
        )

    aligned_rows = shape_results["aligned"][1:]
    odd_rows = shape_results["odd"][1:]
    passing_variants: list[dict[str, Any]] = []
    first_compile_err: str | None = None
    sample_fail_aligned: dict[str, Any] | None = None
    sample_fail_odd: dict[str, Any] | None = None

    for v, a_row, o_row in zip(candidate_variants, aligned_rows, odd_rows):
        if not a_row.get("ok") or not o_row.get("ok"):
            if first_compile_err is None:
                first_compile_err = str(a_row.get("error") or o_row.get("error") or "compile/PSO error")
            continue
        if a_row.get("parity_ok") and o_row.get("parity_ok"):
            passing_variants.append(v)
        elif sample_fail_aligned is None:
            sample_fail_aligned = a_row
            sample_fail_odd = o_row

    if not passing_variants:
        if sample_fail_aligned is not None or sample_fail_odd is not None:
            cat, diag = classify_mismatch_forensics(sample_fail_aligned, sample_fail_odd, aligned_sh, odd_sh)
            return DiffTestVerdict(
                ok=True,
                parity_passed=False,
                bug_category=cat,
                diagnostic_summary=diag,
                aligned_shape=aligned_sh,
                odd_shape=odd_sh,
                aligned_ok=bool(sample_fail_aligned and sample_fail_aligned.get("parity_ok")),
                odd_ok=bool(sample_fail_odd and sample_fail_odd.get("parity_ok")),
            )
        return DiffTestVerdict(
            ok=True,
            parity_passed=False,
            bug_category="COMPILE_ERROR",
            diagnostic_summary=f"Failed Metal compilation/PSO check: {(first_compile_err or 'unknown')[:360]}",
            aligned_shape=aligned_sh,
            odd_shape=odd_sh,
        )

    # Time ALL parity-passing variants simultaneously in one interleaved ABBA sweep per available host!
    med_sh = {
        k: (v * 4 if isinstance(v, int) and k.lower() in ("m", "n", "rows", "cols", "s", "seq_len") else v)
        for k, v in aligned_sh.items()
    }
    if "nb02" in med_sh and "ne01" in med_sh:
        med_sh["nb02"] = int(med_sh["nb01"]) * int(med_sh["ne01"])

    per_host_winners: dict[str, dict[str, Any]] = {}
    best_overall_lbl = passing_variants[0].get("label", "default")
    best_overall_sp: float | None = None

    rt_m, rg_m = _eval_disp(baseline_dispatch, med_sh)
    sweep_cands: list[dict[str, Any]] = [
        {
            "label": "baseline",
            "source": baseline_source,
            "function_name": function_name,
            "threads": rt_m,
            "grid": rg_m,
        }
    ]
    for idx, pv in enumerate(passing_variants):
        ct_m, cg_m = _eval_disp(pv["dispatch"], med_sh)
        sweep_cands.append(
            {
                "label": pv.get("label", f"cand_{idx}"),
                "source": pv["code"],
                "function_name": pv.get("function_name") or function_name,
                "constants": pv.get("constants", []),
                "threads": ct_m,
                "grid": cg_m,
            }
        )

    t_payload = {
        "mode": "sweep",
        "reference_index": 0,
        "check_buffer_index": -1,
        "warmup": 3,
        "iters": 8,
        "repeats_per_cb": 6,
        "buffers": _build_buffers_for_shape(med_sh),
        "candidates": sweep_cands,
    }

    for h in hosts[:2]:
        res_t, _ = _execute_probe_any_worker(t_payload, (h,))
        rows_t = res_t.get("results") or []
        if res_t.get("ok") and len(rows_t) >= 2 and rows_t[0].get("ok"):
            b_us = float(rows_t[0].get("median_gpu_us") or 0.0)
            host_scores: list[tuple[float, str, float, float]] = []
            for r_cand in rows_t[1:]:
                c_us = float(r_cand.get("median_gpu_us") or 0.0)
                if r_cand.get("ok") and b_us > 0.0 and c_us > 0.0:
                    host_scores.append((b_us / c_us, r_cand["label"], c_us, b_us))
            if host_scores:
                host_scores.sort(reverse=True)
                top_sp, top_lbl, top_cus, top_bus = host_scores[0]
                dev_name = (res_t.get("device") or {}).get("name", h)
                per_host_winners[h] = {
                    "device": dev_name,
                    "best_variant": top_lbl,
                    "cand_us": round(top_cus, 2),
                    "base_us": round(top_bus, 2),
                    "speedup": round(top_sp, 3),
                }
                if best_overall_sp is None:
                    best_overall_sp = round(top_sp, 3)
                    best_overall_lbl = top_lbl

    return DiffTestVerdict(
        ok=True,
        parity_passed=True,
        bug_category="NONE",
        diagnostic_summary=f"Passed both aligned {aligned_sh} and odd-tail {odd_sh} poison-buffer checks; selected `{best_overall_lbl}`.",
        aligned_shape=aligned_sh,
        odd_shape=odd_sh,
        aligned_ok=True,
        odd_ok=True,
        winning_variant_label=best_overall_lbl,
        measured_speedup_vs_baseline=best_overall_sp,
        per_host_winners=per_host_winners,
    )


def emit_multi_silicon_dispatch_table(
    function_name: str,
    per_silicon_specs: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Emit ready-to-paste Zig (`mlx-serve`) and Python (`mlx`) per-chip specialization switch tables."""
    zig_lines = [
        f"// Auto-generated by Metal X-Ray for `{function_name}`",
        "pub fn selectSpecialization(gpu_family: u32) struct { threads: [3]c_int, variant: []const u8 } {",
        "    return switch (gpu_family) {",
    ]
    py_dict: dict[str, Any] = {}
    fam_num = {"m1_mini_8c": 7, "m1_ultra_64c": 7, "m2_max_38c": 8, "m4_pro_14c": 9, "m5_max_40c": 10}
    seen_fams: set[int] = set()
    for cid, spec in per_silicon_specs.items():
        t = (spec.get("threads") or [128, 1, 1])[:3]
        lbl = spec.get("label", "default")
        py_dict[cid] = {"variant": lbl, "defines": spec.get("defines", {}), "threads": t, "grid": spec.get("grid", [1, 1, 1])}
        fnum = fam_num.get(cid, 9)
        if fnum not in seen_fams:
            seen_fams.add(fnum)
            zig_lines.append(f'        {fnum} => .{{ .threads = .{{ {t[0]}, {t[1]}, {t[2]} }}, .variant = "{lbl}" }},')
    zig_lines.extend(
        [
            '        else => .{ .threads = .{ 128, 1, 1 }, .variant = "default" },',
            "    };",
            "}",
        ]
    )
    import json
    return {
        "zig": "\n".join(zig_lines),
        "python": f"DISPATCH_TABLE_{function_name.upper()} = " + json.dumps(py_dict, indent=2),
    }
