"""Guarded differential checks and controlled comparisons on declared workloads."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import math
import struct
from typing import Any

from .air_analyzer import _split_top_level_commas
from .autotuner import (_strict_dispatch, check_remote_worker_status, local_worker_hygiene, run_probe_local,
                        run_probe_on_remote_mac, settled_worker_status)
from .cost_model import eval_grid_dim_strict
from .hosts import worker_hosts
from .msl_source import mask_noncode

_BUFFER_PARAM_FULL_RE = re.compile(
    r"^\s*(?P<pre>[^*&]+?)\s*(?P<kind>[*&])\s*"
    r"(?P<post>(?:(?:const|restrict|__restrict|__restrict__|volatile)\s+)*)"
    r"(?P<name>[A-Za-z_]\w*)\s*"
    r"\[\[\s*buffer\s*\(\s*(?P<idx>\d+)\s*\)(?:[^\]]*)\]\]\s*$",
    re.DOTALL,
)

_DTYPE_INFO: dict[str, tuple[int, str, str]] = {
    # metal_type -> (elem_bytes, rand_init, check_dtype)
    "float": (4, "f32_rand", "f32"),
    "float2": (8, "f32_rand", "f32"),
    "float4": (16, "f32_rand", "f32"),
    "packed_float2": (8, "f32_rand", "f32"),
    "packed_float4": (16, "f32_rand", "f32"),
    "half": (2, "f16_rand", "f16"),
    "float16_t": (2, "f16_rand", "f16"),
    "half2": (4, "f16_rand", "f16"),
    "half4": (8, "f16_rand", "f16"),
    "packed_half2": (4, "f16_rand", "f16"),
    "packed_half4": (8, "f16_rand", "f16"),
    "bfloat": (2, "bf16_rand", "bf16"),
    "bfloat16_t": (2, "bf16_rand", "bf16"),
    "bfloat2": (4, "bf16_rand", "bf16"),
    "bfloat4": (8, "bf16_rand", "bf16"),
    "packed_bfloat2": (4, "bf16_rand", "bf16"),
    "packed_bfloat4": (8, "bf16_rand", "bf16"),
    "uchar": (1, "u8_quant", "u8"),
    "uchar2": (2, "u8_quant", "u8"),
    "uchar4": (4, "u8_quant", "u8"),
    "char": (1, "u8_quant", "i8"),
    "char2": (2, "u8_quant", "i8"),
    "char4": (4, "u8_quant", "i8"),
    "uint8_t": (1, "u8_quant", "u8"),
    "int8_t": (1, "u8_quant", "i8"),
    "ushort": (2, "u8_quant", "u16"),
    "ushort2": (4, "u8_quant", "u16"),
    "ushort4": (8, "u8_quant", "u16"),
    "short": (2, "u8_quant", "i16"),
    "short2": (4, "u8_quant", "i16"),
    "short4": (8, "u8_quant", "i16"),
    "uint": (4, "u8_quant", "u32"),
    "uint2": (8, "u8_quant", "u32"),
    "uint4": (16, "u8_quant", "u32"),
    "packed_uint2": (8, "u8_quant", "u32"),
    "packed_uint4": (16, "u8_quant", "u32"),
    "int": (4, "u8_quant", "i32"),
    "int2": (8, "u8_quant", "i32"),
    "int4": (16, "u8_quant", "i32"),
    "packed_int2": (8, "u8_quant", "i32"),
    "packed_int4": (16, "u8_quant", "i32"),
    "ulong": (8, "u8_quant", "u64"),
    "long": (8, "u8_quant", "i64"),
    "uint16_t": (2, "u8_quant", "u16"),
    "int16_t": (2, "u8_quant", "i16"),
    "uint32_t": (4, "u8_quant", "u32"),
    "int32_t": (4, "u8_quant", "i32"),
    "uint64_t": (8, "u8_quant", "u64"),
    "int64_t": (8, "u8_quant", "i64"),
}

# Slice byte-offset canary per Metal pointee type:
# - `packed_*` vectors align to their scalar lane (`4` or `2`), so even `packed_float4*` (`16 B` width, `4 B` align) is tested at `+4 B`.
# - `1`-byte types (`uchar`/`char`/`uint8_t`/`int8_t`) use `+4 B` so 2B/4B quantized block headers in baseline kernels stay aligned while
#   unguarded `float4*`/`uint4*` (`16 B`) casts on byte buffers are caught.
_DTYPE_SLICE_OFFSET_BYTES: dict[str, int] = {
    "packed_float2": 4,
    "packed_float4": 4,
    "packed_uint2": 4,
    "packed_uint4": 4,
    "packed_int2": 4,
    "packed_int4": 4,
    "packed_half2": 2,
    "packed_half4": 2,
    "packed_bfloat2": 2,
    "packed_bfloat4": 2,
    "uchar": 4,
    "char": 4,
    "uint8_t": 4,
    "int8_t": 4,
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
    winning_variant_label: str | None = None
    measured_speedup_vs_baseline: float | None = None
    per_host_winners: dict[str, dict[str, Any]] = field(default_factory=dict)
    case_results: list[dict[str, Any]] = field(default_factory=list)
    comparisons: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_kernel_buffer_signature(msl_source: str, function_name: str | None = None) -> list[dict[str, Any]]:
    """Extract ordered `[[buffer(idx)]]` parameter descriptors from a `kernel void` signature."""
    clean_source = mask_noncode(msl_source)
    fn_sub = re.escape(function_name) if function_name else r"[A-Za-z_]\w*"
    fn_pat = (
        rf"(?:\b(?:kernel|__kernel)|\[\[\s*kernel\s*\]\])\s+"
        rf"(?:\[\[[^\]]*\]\]\s*)*void\s+({fn_sub})\s*\((.*?)\)\s*(?:\[\[|\{{)"
    )
    m = re.search(fn_pat, clean_source, flags=re.DOTALL)
    if not m:
        return []
    sig_body = m.group(2)
    out: list[dict[str, Any]] = []
    for raw_param in _split_top_level_commas(sig_body):
        if not re.search(r"\[\[\s*buffer\s*\(", raw_param):
            continue
        pm = _BUFFER_PARAM_FULL_RE.match(raw_param)
        if not pm:
            return []
        pre_s = pm.group("pre").replace("metal::", "")
        pre_words = pre_s.split()
        addr_tokens = [w for w in pre_words if w in ("device", "constant")]
        if len(addr_tokens) != 1:
            return []
        addr_sp = addr_tokens[0]
        # Only `const` BEFORE `*`/`&` qualifies the pointee (`device T* const` is still a writable pointee).
        pointee_const = ("const" in pre_words) or (addr_sp == "constant")
        type_words = [
            w for w in pre_words
            if w not in ("device", "constant", "const", "volatile", "restrict", "__restrict", "__restrict__")
        ]
        if len(type_words) != 1:
            return []
        base_ty = type_words[0]
        out.append(
            {
                "index": int(pm.group("idx")),
                "addrspace": addr_sp,
                "type": base_ty,
                "kind": "ptr" if pm.group("kind") == "*" else "ref",
                "name": pm.group("name"),
                "writable": not pointee_const,
            }
        )
    if len(out) != len(re.findall(r"\[\[\s*buffer\s*\(", sig_body)):
        return []
    out.sort(key=lambda x: x["index"])
    return out


def pack_params_struct_hex(params_abi: list[dict[str, str]], shape_env: dict[str, Any]) -> str:
    """Pack explicit scalar ABI fields with C alignment; never invent parameters."""
    buf = bytearray()
    max_alignment = 1
    seen = set()
    for field_spec in params_abi:
        name = field_spec["name"]
        dtype = field_spec.get("metal_type")
        if name in seen or name not in shape_env or dtype not in _STRUCT_FMT_MAP:
            raise ValueError(f"Missing/duplicate ABI field or unsupported type: {name}")
        seen.add(name)
        fmt, alignment = _STRUCT_FMT_MAP[dtype]
        max_alignment = max(max_alignment, alignment)
        buf.extend(b"\0" * (-len(buf) % alignment))
        value = shape_env[name]
        if fmt != "f" and type(value) is not int:
            raise ValueError(f"ABI field {name} requires an integer")
        if fmt == "f" and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"ABI field {name} requires a finite float")
        try:
            buf.extend(struct.pack("<" + fmt, value))
        except (struct.error, OverflowError) as exc:
            raise ValueError(f"ABI value out of range: {name}") from exc
    buf.extend(b"\0" * (-len(buf) % max_alignment))
    return buf.hex()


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
    unavailable = []
    for host in preferred_hosts:
        if host == "local":
            # Same contention rule as a remote worker: a free lock alone is not an idle GPU.
            try:
                hygiene = settled_worker_status(local_worker_hygiene)
            except KeyboardInterrupt:
                return {"ok": False, "error_kind": "interrupt", "error": "Worker selection interrupted"}, host
            if not hygiene.get("lock_free") or hygiene.get("contended"):
                unavailable.append({"host": host, **hygiene})
                continue
            return run_probe_local(payload, require_free_lock=True), host
        status = settled_worker_status(lambda: check_remote_worker_status(host), host)
        if status.get("error_kind") == "interrupt":
            return {"ok": False, **status}, host
        if not status.get("reachable") or not status.get("lock_free") or status.get("contended"):
            unavailable.append(status)
            continue
        # Once a worker is selected, its failure is evidence, not "no worker".
        return run_probe_on_remote_mac(host, payload, require_free_lock=True), host
    return {"ok": False, "error_kind": "unavailable", "error": "no unlocked Metal worker reachable",
            "workers": unavailable}, "none"


def classify_mismatch_forensics(
    aligned_res: dict[str, Any] | None,
    odd_res: dict[str, Any] | None,
    aligned_shape: dict[str, Any],
    odd_shape: dict[str, Any],
    *,
    case_tag: str = "",
) -> tuple[str, str]:
    """Classify observed failure patterns; suggested causes remain hypotheses."""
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

    def _fmt_val(m: dict[str, Any], val_key: str, nf_key: str) -> Any:
        return m[nf_key] if m.get(nf_key) is not None else m.get(val_key)

    sample_str = ", ".join(
        f"idx={m['flat_idx']} (got {_fmt_val(m, 'cand_val', 'cand_nonfinite')} vs ref {_fmt_val(m, 'ref_val', 'ref_nonfinite')}, {m.get('kind', 'mismatch')})"
        for m in mms[:3]
    )

    if case_tag.startswith(("canary_nonfinite", "canary_neg_inf")):
        if oobs > 0:
            return (
                "OOB_WRITE_PAST_END",
                f"Detected {oobs} corrupted guard bytes during {case_tag} ({sample_str}).",
            )
        if poisons > 0:
            return (
                "UNWRITTEN_OUTPUT_POISON",
                f"Found {poisons}/{tot} initialization-sensitive output elements during {case_tag} ({sample_str}).",
            )
        return (
            "NONFINITE_PROPAGATION_BUG",
            f"Failed {case_tag} non-finite canary ({failing.get('mismatch_count')}/{tot} mismatches; {sample_str}). "
            "Check IEEE NaN/±Inf propagation (`metal::max(NaN, 0.0f) == 0.0f`, `(NaN > 0.0f) == false`, "
            "`-ffast-math` deleting `v != v`, or `exp(-inf - (-inf))` without an all-`-Inf` guard).",
        )

    if case_tag.startswith("canary_unaligned_slice"):
        if oobs > 0:
            return (
                "UNALIGNED_SLICE_OFFSET_BUG",
                f"Detected {oobs} corrupted guard bytes on sub-16B slice offset ({case_tag}; {sample_str}). "
                "Inspect non-packed vector pointer casts (`float4*`/`uint4*` on sub-16B `MTLBuffer` offsets); "
                "use `packed_float4`/`packed_float2` or a `uintptr_t` alignment guard.",
            )
        return (
            "UNALIGNED_SLICE_OFFSET_BUG",
            f"Failed {case_tag} sub-16B buffer slice-offset canary ({failing.get('mismatch_count')}/{tot} mismatches; {sample_str}). "
            "Inspect non-packed vector pointer casts (`float4*`/`uint4*` on sub-16B `MTLBuffer` offsets); "
            "use `packed_float4`/`packed_float2` or a `uintptr_t` alignment guard.",
        )

    if nans > 0:
        return (
            "NAN_OR_INF",
            f"Produced {nans}/{tot} NaN/Inf outputs ({sample_str}). Check uninitialized `threadgroup` memory on inactive lanes, "
            "missing `threadgroup_barrier(mem_flags::mem_threadgroup)`, division by zero, or `half` overflow without `float` accumulator.",
        )

    if oobs > 0:
        return (
            "OOB_WRITE_PAST_END",
            f"Detected {oobs} corrupted guard bytes on shape {odd_shape if a_ok else aligned_shape} ({sample_str}). "
            "This proves writes outside a declared buffer extent, not which instruction caused them; inspect bounds and vectorized stores.",
        )

    if a_ok and not o_ok:
        return (
            "TAIL_BOUNDS_MASK_BUG",
            f"PASSED aligned shape {aligned_shape}, but FAILED odd-tail shape {odd_shape} ({failing.get('mismatch_count')}/{tot} mismatches; "
            f"initialization_sensitive={poisons}, corrupted_guard_bytes={oobs}; {sample_str}). "
            "A tail/bounds error is a hypothesis; inspect dispatch coverage, vectorized stores, and barrier participation.",
        )

    if poisons > 0:
        return (
            "UNWRITTEN_OUTPUT_POISON",
            f"Found {poisons}/{tot} initialization-sensitive output elements ({sample_str}) on shape {aligned_shape if not a_ok else odd_shape}. "
            "Unwritten output, dependence on initial values, or nondeterminism can produce this pattern; verify writes and synchronization.",
        )

    if sg0_mm == 0 and sgl_mm > 0 and tot >= 64:
        return (
            "CROSS_SIMD_REDUCTION_BUG",
            f"Flat output indices 0..31 matched, while later indices had {sgl_mm} mismatches ({sample_str}). "
            "This may indicate cross-SIMD reduction or indexing errors; flat indices do not identify executing SIMD groups.",
        )

    return (
        "VALUE_OR_LAYOUT_MISMATCH",
        f"Observed {failing.get('mismatch_count')}/{tot} mismatches for the supplied failing case ({sample_str}). "
        "Possible causes include value computation, strides, or layout; telemetry alone does not establish a root cause.",
    )


def default_dims(workload: dict[str, Any] | None) -> list[str]:
    """Dimensions to vary when the caller names none: those of M, N, K that the workload has as integers."""
    return [name for name in ("M", "N", "K")
            if isinstance(workload, dict) and type(workload.get(name)) is int and workload[name] >= 0]


def _changed_extents(seed: dict[str, Any], shape: dict[str, Any], names: set[str]) -> list[int]:
    """Values of the named integer dimensions in which `shape` differs from the sample."""
    return [shape[name] for name in sorted(names)
            if type(shape.get(name)) is int and shape[name] != seed.get(name)]


def run_differential_micro_fuzz(
    baseline_source: str,
    baseline_dispatch: dict[str, Any],
    candidate_variants: list[dict[str, Any]],
    *,
    function_name: str,
    params_abi: list[dict[str, str]] | None = None,
    dims: list[str] | None = None,
    sample_workload: dict[str, Any] | None = None,
    preferred_hosts: tuple[str, ...] | None = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    output_elements: int | str | None = None,
    buffer_elements: dict[int, int | str] | None = None,
    representative_cases: list[dict[str, Any]] | None = None,
    work_contract: dict[str, Any] | None = None,
    check_nonfinite: bool = False,
    check_unaligned_slices: bool = False,
    plan_only: bool = False,
) -> DiffTestVerdict:
    """Check explicit extents; report winners only after a confirmed actual-case matrix.

    ``output_elements`` counts scalar values (including vector lanes).
    ``buffer_elements`` counts declared pointer elements at each input binding.
    Synthetic boundary cases are diagnostics, never representative timing inputs.
    ``plan_only`` runs nothing: it only checks that every case can be built and timed, and
    returns as ``odd_shape`` a case whose extents differ from the sample, if there is one.
    """
    explicit_hosts = preferred_hosts is not None
    if preferred_hosts is None:
        preferred_hosts = worker_hosts()
    from .metal4_audit import filter_metal4_capable_hosts, requires_metal41_nax, requires_metal4_mpp
    needs_m41 = requires_metal41_nax(baseline_source) or any(
        requires_metal41_nax(str(v.get("code", ""))) for v in (candidate_variants or [])
    )
    needs_m4 = needs_m41 or requires_metal4_mpp(baseline_source) or any(
        requires_metal4_mpp(str(v.get("code", ""))) for v in (candidate_variants or [])
    )
    if needs_m4 and explicit_hosts and len(preferred_hosts) == 1:
        filter_metal4_capable_hosts(
            preferred_hosts, requires_m4=True, requires_m41_nax=needs_m41, explicit_single_host=True
        )
    elif needs_m4 and len(preferred_hosts) >= 1:
        routed_hosts, skipped_m4 = filter_metal4_capable_hosts(
            preferred_hosts, requires_m4=True, requires_m41_nax=needs_m41, explicit_single_host=False
        )
        if not routed_hosts:
            req_lbl = "Metal 4.1 NAX (Apple10)" if needs_m41 else "Metal 4.0 MPP (Apple9/10)"
            return DiffTestVerdict(
                False,
                False,
                "UNAVAILABLE",
                f"No configured worker host supports {req_lbl}: skipped={skipped_m4}",
            )
        preferred_hosts = routed_hosts

    def unavailable(message: str) -> DiffTestVerdict:
        return DiffTestVerdict(False, False, "UNAVAILABLE", message)

    if output_elements is None:
        return unavailable("Correctness unavailable: explicit output_elements is required.")
    if not candidate_variants:
        return unavailable("No candidates supplied.")
    signatures = parse_kernel_buffer_signature(baseline_source, function_name)
    writable = [p for p in signatures if p["writable"]]
    if not signatures or len(writable) != 1 or len({p["index"] for p in signatures}) != len(signatures):
        return unavailable("Unsupported or duplicate buffer signature; exactly one writable output is required.")
    output = writable[0]
    if output["kind"] != "ptr" or output["type"] not in _DTYPE_INFO:
        return unavailable("Unsupported output dtype or reference output.")
    if any(p["index"] >= 31 for p in signatures):
        return unavailable("Buffer binding must be in [0, 30].")
    signature_contract = [(p["index"], p["type"], p["kind"], p["writable"]) for p in signatures]
    for variant in candidate_variants:
        candidate_signature = parse_kernel_buffer_signature(variant.get("code", ""), variant.get("function_name") or function_name)
        if [(p["index"], p["type"], p["kind"], p["writable"]) for p in candidate_signature] != signature_contract:
            return unavailable("Candidate buffer signature does not match baseline.")
    labels = [variant.get("label", f"cand_{index}") for index, variant in enumerate(candidate_variants)]
    if len(set(labels)) != len(labels) or "baseline" in labels:
        return unavailable("Candidate labels must be unique and not baseline.")
    actual_cases = [dict(case) for case in representative_cases or []]
    seed = dict(sample_workload) if sample_workload is not None else (dict(actual_cases[0]) if actual_cases else None)
    if seed is None:
        return unavailable("Supply sample_workload or actual representative_cases; shapes are not inferred.")
    cases = [("sample", seed)]
    # Caller-declared dimensions are the only dimensions varied. Coupled stride
    # and quantization metadata must be provided as explicit cases instead.
    coupled = any("stride" in key.lower() or key.lower().startswith("nb") or
                  "group" in key.lower() or "blk" in key.lower() for key in seed)
    if not coupled:
        for dimension in dims or []:
            if type(seed.get(dimension)) is not int or seed[dimension] < 0:
                return unavailable(f"Dimension {dimension} must be an explicit nonnegative integer.")
            for extent in (0, 1, 3, 5, 31, 32, 33):
                shape = {**seed, dimension: extent}
                if shape not in [item[1] for item in cases]:
                    cases.append((f"{dimension}={extent}", shape))
    for index, case in enumerate(actual_cases):
        if case not in [item[1] for item in cases]:
            cases.append((f"representative_{index}", case))
    # Only dimensions that size a buffer or the dispatch can produce a tail; a changed flag cannot.
    extent_names = {"M", "N", "K", *(dims or [])}
    for expression in (output_elements, buffer_elements, baseline_dispatch):
        extent_names.update(re.findall(r"[A-Za-z_]\w*", str(expression)))
    tail_shapes = [shape for _, shape in cases[1:]
                   if any(value % 32 for value in _changed_extents(seed, shape, extent_names))]
    _, _, check_dtype = _DTYPE_INFO[output["type"]]
    scalar_width = {"f32": 4, "f16": 2, "bf16": 2}.get(check_dtype)
    if scalar_width is None:
        scalar_width = int(check_dtype[1:]) // 8
    input_extents = buffer_elements or {}
    expected_inputs = {p["index"] for p in signatures if p["kind"] == "ptr" and not p["writable"]}
    if set(input_extents) != expected_inputs:
        return unavailable("buffer_elements must declare exactly the input pointer binding slots.")
    if any(p["kind"] == "ref" for p in signatures) and not params_abi:
        return unavailable("Reference parameters require an explicit params_abi.")
    if sum(p["kind"] == "ref" for p in signatures) > 1:
        return unavailable("Multiple reference parameter ABIs are unsupported.")

    def payload_for(
        shape: dict[str, Any],
        indices: list[int],
        *,
        init_overrides: dict[int, str] | None = None,
        byte_offsets: dict[int, int] | None = None,
        allow_nonfinite: bool = False,
    ) -> dict[str, Any]:
        extent = eval_grid_dim_strict(output_elements, shape, allow_zero=True)
        buffers = []
        for param in signatures:
            spec: dict[str, Any] = {"binding_index": param["index"], "writable": param["writable"]}
            if byte_offsets and param["index"] in byte_offsets:
                spec["byte_offset"] = int(byte_offsets[param["index"]])
            if param["kind"] == "ref":
                packed = pack_params_struct_hex(params_abi or [], shape)
                spec.update(size_bytes=len(packed) // 2, init="hex_bytes", hex=packed)
            elif param["writable"]:
                spec.update(size_bytes=extent * scalar_width, init="zeros")
            else:
                if param["type"] not in _DTYPE_INFO:
                    raise ValueError(f"Unsupported input dtype: {param['type']}")
                width, initializer, _ = _DTYPE_INFO[param["type"]]
                if init_overrides and param["index"] in init_overrides:
                    initializer = init_overrides[param["index"]]
                count = eval_grid_dim_strict(input_extents[param["index"]], shape, allow_zero=True)
                spec.update(size_bytes=count * width, init=initializer)
            buffers.append(spec)
        threads, grid = _strict_dispatch(baseline_dispatch, shape)
        candidates = [{"label": "baseline", "source": baseline_source, "function_name": function_name,
                       "threads": threads, "grid": grid}]
        for index in indices:
            variant = candidate_variants[index]
            threads, grid = _strict_dispatch(variant["dispatch"], shape)
            candidates.append({"label": labels[index], "source": variant["code"],
                               "function_name": variant.get("function_name") or function_name,
                               "constants": variant.get("constants", []), "threads": threads, "grid": grid})
        out_payload: dict[str, Any] = {
            "mode": "parity_only", "reference_index": 0, "check_buffer_index": output["index"],
            "check_dtype": check_dtype, "check_elements": extent, "atol": atol, "rtol": rtol,
            "buffers": buffers, "candidates": candidates,
        }
        if needs_m41:
            out_payload["metal_std"] = "metal4.1"
        elif needs_m4:
            out_payload["metal_std"] = "metal4.0"
        if allow_nonfinite:
            out_payload["allow_nonfinite"] = True
        return out_payload

    canary_specs: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (tag, shape, {}) for tag, shape in cases
    ]

    def _nonempty_shapes(required_slot: int | None = None) -> list[dict[str, Any]]:
        found_shapes: list[dict[str, Any]] = []
        for _, cand_shape in cases:
            try:
                out_ext = eval_grid_dim_strict(output_elements, cand_shape, allow_zero=True)
                if out_ext <= 0:
                    continue
                if required_slot is not None:
                    in_ext = eval_grid_dim_strict(input_extents[required_slot], cand_shape, allow_zero=True)
                    if in_ext <= 0:
                        continue
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                continue
            if cand_shape not in found_shapes:
                found_shapes.append(cand_shape)
        return found_shapes

    if check_unaligned_slices:
        slice_offsets: dict[int, int] = {}
        for param in signatures:
            if param["addrspace"] == "device" and param["kind"] == "ptr" and param["type"] in _DTYPE_INFO:
                off_w = _DTYPE_SLICE_OFFSET_BYTES.get(param["type"], _DTYPE_INFO[param["type"]][0])
                if 0 < off_w < 16:
                    slice_offsets[param["index"]] = off_w
        if slice_offsets:
            unaligned_shapes = _nonempty_shapes()
            primary_u_shape = unaligned_shapes[0] if unaligned_shapes else seed
            canary_specs.append(("canary_unaligned_slice", primary_u_shape, {"byte_offsets": slice_offsets}))
            if len(unaligned_shapes) >= 2:
                tail_u_shape = next(
                    (
                        sh for sh in reversed(unaligned_shapes[1:])
                        if any(isinstance(v, int) and (v % 4 != 0) for v in sh.values())
                    ),
                    unaligned_shapes[-1],
                )
                if tail_u_shape != primary_u_shape:
                    canary_specs.append(("canary_unaligned_slice_tail", tail_u_shape, {"byte_offsets": slice_offsets}))
    if check_nonfinite:
        for param in signatures:
            if not param["writable"] and param["kind"] == "ptr" and param["type"] in _DTYPE_INFO:
                _, base_init, _ = _DTYPE_INFO[param["type"]]
                if base_init in ("f32_rand", "f16_rand", "bf16_rand"):
                    pfx = base_init.split("_", 1)[0]
                    slot = param["index"]
                    nf_shapes = _nonempty_shapes(required_slot=slot)
                    nf_shape = nf_shapes[0] if nf_shapes else seed
                    canary_specs.append((
                        f"canary_nonfinite_buf{slot}",
                        nf_shape,
                        {"allow_nonfinite": True, "init_overrides": {slot: f"{pfx}_nonfinite"}},
                    ))
                    canary_specs.append((
                        f"canary_neg_inf_buf{slot}",
                        nf_shape,
                        {"allow_nonfinite": True, "init_overrides": {slot: f"{pfx}_neg_inf"}},
                    ))

    try:
        payloads = [
            (tag, shape, payload_for(shape, list(range(len(candidate_variants))), **extra_kw))
            for tag, shape, extra_kw in canary_specs
        ]
    except (ValueError, KeyError, TypeError) as exc:
        return unavailable(f"Invalid declared workload metadata: {exc}")

    def timing_payload(index: int, shape: dict[str, Any]) -> dict[str, Any]:
        payload = payload_for(shape, [index])
        payload["mode"] = "sweep"
        contract = work_contract or {}
        work = dict(contract.get("work", {}))
        for key in ("operations", "bytes", "tokens"):
            if key in work:
                work[key] = eval_grid_dim_strict(work[key], shape)
        payload["work"] = work
        payload["execution"] = dict(contract.get("execution", {}))
        return payload

    if plan_only:
        from .measurement import validate_request

        for shape in actual_cases:
            try:
                validate_request(timing_payload(0, shape), 5)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                return unavailable(f"Case {shape} cannot be timed: {exc}")
        return DiffTestVerdict(True, False, "NOT_RUN", f"{len(payloads)} cases planned; nothing was run.",
                               aligned_shape=seed,
                               odd_shape=next((shape for _, shape in cases[1:]
                                               if _changed_extents(seed, shape, extent_names)), {}))
    records = []
    passing = set(range(len(candidate_variants)))
    first_failure: tuple[str, str, dict[str, Any]] | None = None
    seed_rows = []
    for tag, shape, payload in payloads:
        response, host = _execute_probe_any_worker(payload, preferred_hosts)
        records.append({"case": tag, "shape": shape, "host": host, "response": response})
        envelope = response if isinstance(response, dict) else {}
        rows = envelope.get("results")
        if envelope.get("error_kind") == "interrupt":
            return DiffTestVerdict(False, False, "INTERRUPTED", str(envelope.get("error", "Probe interrupted")), case_results=records)
        valid_rows = (
            isinstance(rows, list) and len(rows) == len(candidate_variants) + 1
            and all(isinstance(row, dict) and type(row.get("ok")) is bool
                    and type(row.get("parity_ok")) is bool
                    and ("label" not in row or row["label"] == candidate["label"])
                    for row, candidate in zip(rows, payload["candidates"]))
        )
        # Native `ok` aggregates candidate-local build/execution failures. Only
        # a complete response with a healthy reference can isolate those errors.
        candidate_failure = valid_rows and any(not row["ok"] for row in rows[1:])
        if (type(envelope.get("ok")) is not bool
                or any(envelope.get(key) for key in ("error", "compile_error", "error_kind"))
                or not valid_rows or not rows[0]["ok"] or not rows[0]["parity_ok"]
                or (not envelope["ok"] and not candidate_failure)):
            reference_error = rows[0].get("error") if valid_rows else None
            return DiffTestVerdict(False, False, "RUNNER_OR_REFERENCE_ERROR",
                                   str(envelope.get("error") or envelope.get("compile_error") or reference_error or "Missing or invalid reference result"),
                                   case_results=records)
        if not seed_rows:
            seed_rows = rows[1:]
        for index, row in enumerate(rows[1:]):
            if not row.get("ok"):
                passing.discard(index)
                if first_failure is None:
                    first_failure = ("EXECUTION_ERROR", str(row.get("error") or "Candidate failed execution"), shape)
            elif not row.get("parity_ok"):
                passing.discard(index)
                if first_failure is None:
                    changed = [key for key in dims or [] if seed.get(key) != shape.get(key)]
                    aligned_to_odd = bool(changed) and all(
                        type(seed.get(key)) is int and seed[key] > 0 and seed[key] % 32 == 0 and
                        type(shape.get(key)) is int and shape[key] % 2 == 1 for key in changed)
                    previous = seed_rows[index] if aligned_to_odd and seed_rows[index].get("parity_ok") else row
                    category, message = classify_mismatch_forensics(
                        previous, row, seed if previous is not row else shape, shape, case_tag=tag
                    )
                    first_failure = (category, message, shape)
    if not passing:
        category, message, failing_shape = first_failure or ("VALUE_OR_LAYOUT_MISMATCH", "No candidate passed all cases.", seed)
        return DiffTestVerdict(True, False, category, message,
                               aligned_shape=seed, odd_shape=failing_shape, case_results=records)

    comparisons = {}
    winners = {}
    if actual_cases and work_contract:
        from .measurement import controlled_compare

        def compare_case(index: int, shape: dict[str, Any], host: str) -> dict[str, Any]:
            return controlled_compare(timing_payload(index, shape), host=host, rounds=5)

        def compare_matrix(index: int, host: str) -> list[dict[str, Any]]:
            matrix = []
            for case in actual_cases:
                row = compare_case(index, case, host)
                matrix.append(row)
                if row.get("verdict") == "INTERRUPTED":
                    break
            return matrix

        def interrupted(matrix: list[dict[str, Any]]) -> bool:
            return any(row.get("verdict") == "INTERRUPTED" for row in matrix)

        def interrupted_verdict() -> DiffTestVerdict:
            return DiffTestVerdict(False, True, "INTERRUPTED", "Controlled comparison interrupted; no winner accepted.",
                                   case_results=records, comparisons=comparisons)

        def accepted(matrix: list[dict[str, Any]]) -> bool:
            return (bool(matrix) and all(row.get("eligible") and row.get("gpu_speedup") and
                    (row.get("uncertainty") or {}).get("lower", 0) >= 0.98 for row in matrix)
                    and math.prod(row["gpu_speedup"] for row in matrix) ** (1 / len(matrix)) > 1
                    and any(row.get("verdict") == "GPU_TIMESTAMP_VERIFIED_FASTER" for row in matrix))

        for host in preferred_hosts:
            host_results = {}
            comparisons[host] = host_results
            eligible = []
            for index in sorted(passing):
                try:
                    matrix = compare_matrix(index, host)
                except (ValueError, KeyError, TypeError) as exc:
                    host_results[labels[index]] = {"error": str(exc), "eligible": False}
                    continue
                host_results[labels[index]] = {"initial": matrix}
                if interrupted(matrix):
                    return interrupted_verdict()
                if accepted(matrix):
                    score = math.prod(row["gpu_speedup"] for row in matrix) ** (1 / len(matrix))
                    eligible.append((score, index))
            if not eligible:
                continue
            _, index = max(eligible)
            confirmation = compare_matrix(index, host)
            host_results[labels[index]]["confirmation"] = confirmation
            if interrupted(confirmation):
                return interrupted_verdict()
            initial = host_results[labels[index]]["initial"]
            # controlled_compare guards each comparison; cross-run identity must
            # also match before a fresh confirmation can support this winner.
            identity = (initial[0].get("measurement") or {})
            device = identity.get("device") or {}
            provenance = identity.get("provenance")
            identity_matches = bool(provenance and device.get("registry_id")) and all(
                (row.get("measurement") or {}).get("provenance") == provenance and
                ((row.get("measurement") or {}).get("device") or {}).get("registry_id") == device["registry_id"]
                for row in initial + confirmation)
            if accepted(confirmation) and identity_matches:
                speedup = math.prod(row["gpu_speedup"] for row in confirmation) ** (1 / len(confirmation))
                winners[host] = {"best_variant": labels[index], "speedup": speedup,
                                 "measurement_kind": "gpu_timestamp", "cases": actual_cases}
    selected = next(iter(winners.values()), None)
    summary = f"Passed {len(payloads)} declared/diagnostic cases with independent native guards."
    summary += " Confirmed GPU-timestamp winner on supplied cases." if selected else " No confirmed performance winner; representative cases and eligible controlled comparisons are required."
    if not selected:
        refusals = sorted({str(row["error"]) for results in comparisons.values() for entry in results.values()
                           for row in (entry, *entry.get("initial", []), *entry.get("confirmation", []))
                           if row.get("error")})
        if refusals:
            summary += " Timing was refused: " + "; ".join(refusals[:3]) + "."
    if not tail_shapes:
        summary += (" Ragged tails were NOT tested: " + (
            "the workload has stride, group or block metadata, so no boundary shapes are generated from the dimensions"
            if coupled else "no dimension was varied")
            + ". Supply a case with an odd extent in representative_cases (--cases).")
    return DiffTestVerdict(True, True, "NONE", summary, aligned_shape=seed,
                           odd_shape=tail_shapes[-1] if tail_shapes else {},
                           aligned_ok=True, odd_ok=bool(tail_shapes),
                           winning_variant_label=selected["best_variant"] if selected else None,
                           measured_speedup_vs_baseline=selected["speedup"] if selected else None,
                           per_host_winners=winners, case_results=records, comparisons=comparisons)


def emit_multi_silicon_dispatch_table(
    function_name: str,
    per_silicon_specs: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Export complete specializations keyed by exact chip, never GPU family.

    Zig returns serialized specialization JSON, or null for an unlisted chip.
    Grid expressions remain expressions for the consuming dispatch evaluator.
    """
    import json
    import pprint
    from .chip_profiles import CHIP_PROFILES

    identifier = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")
    if not isinstance(function_name, str) or not identifier.fullmatch(function_name):
        raise ValueError("function_name must be an identifier")
    table = {}
    for chip_id, raw in per_silicon_specs.items():
        if chip_id not in CHIP_PROFILES:
            raise ValueError(f"Unknown exact chip_id: {chip_id}")
        spec = dict(raw)
        selected_function = spec.get("function_name", function_name)
        if not isinstance(selected_function, str) or not identifier.fullmatch(selected_function):
            raise ValueError("Specialization function_name must be an identifier")
        if not isinstance(spec.get("label"), str) or not spec["label"]:
            raise ValueError("Specialization label is required")
        for field in ("threads", "grid"):
            dimensions = spec.get(field)
            if not isinstance(dimensions, list) or not 1 <= len(dimensions) <= 3:
                raise ValueError(f"Specialization {field} must contain one to three dimensions")
            for value in dimensions:
                if type(value) is int:
                    if value < (1 if field == "threads" else 0):
                        raise ValueError(f"Invalid {field} dimension")
                elif not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Invalid {field} expression")
        constants = spec.get("constants", [])
        if not isinstance(constants, list):
            raise ValueError("constants must be a list of explicitly defined constants")
        indices = set()
        for constant in constants:
            if (not isinstance(constant, dict) or type(constant.get("index")) is not int or
                    constant["index"] < 0 or constant["index"] in indices or
                    not isinstance(constant.get("type"), str) or "value" not in constant):
                raise ValueError("Invalid or duplicate defined function constant")
            if "name" in constant and (not isinstance(constant["name"], str) or not identifier.fullmatch(constant["name"])):
                raise ValueError("Invalid function constant name")
            indices.add(constant["index"])
        defines = spec.get("defines", {})
        if not isinstance(defines, dict) or any(not isinstance(key, str) or not identifier.fullmatch(key) for key in defines):
            raise ValueError("defines must map identifiers to explicit values")
        spec.update(function_name=selected_function, constants=constants, defines=defines)
        # Reject non-JSON values and non-finite numbers rather than emitting
        # syntax that silently changes the specialization.
        json.dumps(spec, allow_nan=False)
        table[chip_id] = spec

    def zig_string(value: str) -> str:
        escaped = []
        for byte in value.encode("utf-8"):
            if byte in (34, 92):
                escaped.append("\\" + chr(byte))
            elif 32 <= byte < 127:
                escaped.append(chr(byte))
            else:
                escaped.append(f"\\x{byte:02x}")
        return '"' + "".join(escaped) + '"'

    zig_lines = ['const std = @import("std");',
                 "pub fn selectSpecialization(chip_id: []const u8) ?[]const u8 {"]
    for chip_id, spec in table.items():
        serialized = json.dumps(spec, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        zig_lines.append(f"    if (std.mem.eql(u8, chip_id, {zig_string(chip_id)})) return {zig_string(serialized)};")
    zig_lines.extend(["    return null;", "}"])
    return {"zig": "\n".join(zig_lines),
            "python": f"DISPATCH_TABLE_{function_name.upper()} = " + pprint.pformat(table, sort_dicts=True)}


_BUG_CATEGORY_FIX_PLAYBOOK: dict[str, list[str]] = {
    "TAIL_BOUNDS_MASK_BUG": [
        "Guard every global load and store against exact runtime extents (`if (row < M && col < N)`), especially around `float4`/`half4` vectorized tails.",
        "Keep `threadgroup_barrier(...)` outside conditional early-returns so all threads in the threadgroup reach every barrier uniformly.",
    ],
    "CROSS_SIMD_REDUCTION_BUG": [
        "Indices 0..31 (simdgroup 0) matched while simdgroup >= 1 diverged: check `simd_group_id` (`[[simdgroup_index_in_threadgroup]]`) staging into `threadgroup` scratch before the cross-simdgroup reduction.",
        "Add `threadgroup_barrier(mem_flags::mem_threadgroup)` between per-simdgroup writes to shared scratch and simdgroup-0 final reduction, and zero-fill unused simdgroup slots.",
    ],
    "UNWRITTEN_OUTPUT_POISON": [
        "Output elements retained pre-filled `0xA5`/`0x5A` poison bytes: verify dispatch grid covers `ceil_div(total_elems, tile_elems)` across all dimensions and every output lane writes unconditionally.",
    ],
    "OOB_WRITE_PAST_END": [
        "Corrupted guard bytes past buffer end: clamp vectorized `float4*`/`uint4*` stores on ragged tails (`col + 4 <= N` fast path + scalar tail loop for remaining `N - col` lanes).",
    ],
    "NONFINITE_PROPAGATION_BUG": [
        "Failed IEEE NaN / ±Inf / all-`-Inf` canary: remember `metal::max(NaN, x) == x` swallows NaNs and `-ffast-math` deletes `v != v`; propagate NaNs explicitly via `metal::isnan(v)` and guard softmax `max_val == -INFINITY` before `v - max_val`.",
    ],
    "UNALIGNED_SLICE_OFFSET_BUG": [
        "Failed sub-16B `MTLBuffer` slice-offset canary: replace `reinterpret_cast<device const float4*>` / `(device uint4*)` on scalar buffers with `packed_float4` / `packed_float2` or guard the 16B fast path with `((uintptr_t(ptr) & 15u) == 0)`.",
    ],
    "NAN_OR_INF": [
        "Candidate produced unexpected NaN/Inf on finite inputs: zero-initialize `threadgroup` reduction tiles on inactive threads, accumulate FP16/BF16 products in `float`, and guard denominators (`rsqrt(var + eps)`).",
    ],
    "VALUE_OR_LAYOUT_MISMATCH": [
        "Verify stride arithmetic (`row * stride_row + col`), quantization block header unpacking (scale/zero-point bit offsets and signed vs unsigned nibble shifts), and accumulator rounding order.",
    ],
}


def compare_kernel_forensics_delta(
    baseline_source: str,
    candidate_source: str,
    *,
    function_name: str,
    candidate_function_name: str | None = None,
    chip: str = "local",
    reflect_pso: bool = True,
) -> dict[str, Any]:
    """Compare static AIR + local PSO reflection between baseline and candidate (0 GPU execution)."""
    from .air_analyzer import analyze_msl_source_fallback, compile_msl_to_air, parse_air_llvm_ir
    from .autotuner import apply_verified_pso_reflection, reflect_pso_local
    from .chip_profiles import resolve_chip_profile

    try:
        chip_prof = resolve_chip_profile(chip)
    except Exception:
        chip_prof = resolve_chip_profile("m2_max_38c")

    def _profile_one(src: str, fn: str):
        ir_txt, backend, err = compile_msl_to_air(src, metal_std=chip_prof.metal_std, allow_remote=False)
        prof = (
            parse_air_llvm_ir(ir_txt, function_name=fn, backend_tag=backend, metal_std=chip_prof.metal_std, original_msl=src)
            if ir_txt
            else analyze_msl_source_fallback(src, fn, backend_tag="compile_failed", metal_std=chip_prof.metal_std, compile_error=err)
        )
        if reflect_pso and prof.available and not prof.unspecialized_fc:
            try:
                pso = reflect_pso_local(
                    src,
                    [{"label": "default", "threads": [1, 1, 1]}],
                    function_name=prof.function_name,
                    metal_std=prof.metal_std,
                    fast_math=bool(prof.compile_provenance.get("fast_math", True)),
                )
                apply_verified_pso_reflection(
                    prof,
                    pso,
                    expected_metal_std=prof.metal_std,
                    expected_fast_math=bool(prof.compile_provenance.get("fast_math", True)),
                    expected_defines={},
                    target_chip_family=chip_prof.gpu_family,
                )
            except Exception:
                pass
        return prof, err

    base_p, base_err = _profile_one(baseline_source, function_name)
    cand_p, cand_err = _profile_one(candidate_source, candidate_function_name or function_name)

    def _apple78_tgs_per_core(tg_bytes: int | None) -> int | None:
        if tg_bytes is None:
            return None
        if tg_bytes <= 8192:
            return 4
        if tg_bytes <= 10922:
            return 3
        if tg_bytes <= 16384:
            return 2
        if tg_bytes <= 32768:
            return 1
        return 0

    b_tg = base_p.pso_static_tg_bytes if base_p.pso_static_tg_bytes is not None else base_p.static_tg_bytes
    c_tg = cand_p.pso_static_tg_bytes if cand_p.pso_static_tg_bytes is not None else cand_p.static_tg_bytes
    regressions: list[str] = []
    if base_p.pso_max_threads_per_tg and cand_p.pso_max_threads_per_tg and cand_p.pso_max_threads_per_tg < base_p.pso_max_threads_per_tg:
        regressions.append(
            f"PSO maxTotalThreadsPerThreadgroup dropped {base_p.pso_max_threads_per_tg} -> {cand_p.pso_max_threads_per_tg} "
            "(register-spill occupancy cliff; trim live accumulators or control loop unrolling)."
        )
    b_slots = _apple78_tgs_per_core(b_tg)
    c_slots = _apple78_tgs_per_core(c_tg)
    if c_tg > b_tg and b_slots is not None and c_slots is not None and c_slots < b_slots:
        regressions.append(
            f"Threadgroup SRAM grew {b_tg:,} B -> {c_tg:,} B (drops Apple7/8 fixed 32 KiB residency from {b_slots} -> {c_slots} TGs/core "
            "and consumes unified Dynamic Caching SRAM on Apple9/10; alias disjoint buffers or shrink tile staging)."
        )
    if cand_p.barriers_in_loop > base_p.barriers_in_loop:
        regressions.append(
            f"Inner-loop `threadgroup_barrier` count increased {base_p.barriers_in_loop} -> {cand_p.barriers_in_loop}."
        )
    new_bc = sorted(set(cand_p.bank_conflict_arrays) - set(base_p.bank_conflict_arrays))
    if new_bc:
        regressions.append(f"Introduced stride-64B threadgroup bank-conflict array(s): {', '.join(new_bc)} (use XOR lane swizzle or +pad).")
    if cand_p.unaligned_vec_accesses:
        bufs = sorted({u["buffer"] for u in cand_p.unaligned_vec_accesses})
        regressions.append(f"Over-aligned vector pointer cast(s) on buffer(s): {', '.join(bufs)} (unsafe on sub-16B slice offsets).")
    if cand_p.nan_swallow_ops and not base_p.nan_swallow_ops:
        regressions.append(f"Unchecked NaN-swallowing intrinsic(s): {', '.join(cand_p.nan_swallow_ops)}.")
    if cand_p.loop_vec_coalesced_loads == 0 and cand_p.loop_scalar_coalesced_loads > 0 and base_p.loop_vec_coalesced_loads > 0:
        regressions.append("Lost vectorized loop loads (`loop_vec_coalesced_loads` dropped to 0; scalarized inner memory loop).")

    return {
        "chip": chip_prof.chip_id,
        "gpu_family": chip_prof.gpu_family,
        "candidate_compile_error": cand_err if not cand_p.available else None,
        "baseline": {
            "pso_max_threads_per_tg": base_p.pso_max_threads_per_tg,
            "static_tg_bytes": b_tg,
            "est_live_regs_32b": base_p.est_live_regs_32b,
            "barriers_total": base_p.barriers_total,
            "barriers_in_loop": base_p.barriers_in_loop,
            "loop_vec_coalesced_loads": base_p.loop_vec_coalesced_loads,
            "loop_strided_or_gather_loads": base_p.loop_strided_or_gather_loads,
            "mma_ops": base_p.mma_ops,
            "bank_conflict_arrays": base_p.bank_conflict_arrays,
        },
        "candidate": {
            "pso_max_threads_per_tg": cand_p.pso_max_threads_per_tg,
            "static_tg_bytes": c_tg,
            "est_live_regs_32b": cand_p.est_live_regs_32b,
            "barriers_total": cand_p.barriers_total,
            "barriers_in_loop": cand_p.barriers_in_loop,
            "loop_vec_coalesced_loads": cand_p.loop_vec_coalesced_loads,
            "loop_strided_or_gather_loads": cand_p.loop_strided_or_gather_loads,
            "mma_ops": cand_p.mma_ops,
            "bank_conflict_arrays": cand_p.bank_conflict_arrays,
        },
        "mechanism_regressions": regressions,
    }


def _infer_exact_2d_coords(flat_idx: int, total_elems: int, shape: dict[str, Any]) -> str | None:
    """Return `row_major_2d=(r, c)` ONLY when exactly two positive integer extents multiply to `total_elems`."""
    if total_elems <= 0 or flat_idx < 0 or flat_idx >= total_elems:
        return None
    int_dims = [(k, v) for k, v in shape.items() if type(v) is int and v > 1 and not k.lower().startswith(("nb", "stride", "group", "blk"))]
    if len(int_dims) == 2 and int_dims[0][1] * int_dims[1][1] == total_elems:
        (k0, d0), (k1, d1) = int_dims
        return f"row_major_2d({k0}={flat_idx // d1}, {k1}={flat_idx % d1})"
    return None


def format_diff_test_llm_feedback(
    verdict: DiffTestVerdict,
    *,
    baseline_source: str | None = None,
    candidate_source: str | None = None,
    function_name: str | None = None,
    candidate_function_name: str | None = None,
    measured_speedup: float | None = None,
    min_speedup: float = 1.15,
    chip: str = "local",
    reflect_pso: bool = True,
) -> str:
    """Render surgical Turn-2 LLM repair instructions for compile, numerical counterexample, or slow-PSO outcomes."""
    lines: list[str] = ["### Metal-XRay Turn-2 Hardware Verification Feedback"]
    spd = measured_speedup if measured_speedup is not None else verdict.measured_speedup_vs_baseline

    if not verdict.parity_passed:
        lines.append(f"- **Verdict**: `REJECTED ({verdict.bug_category})`")
        lines.append(f"- **Summary**: {verdict.diagnostic_summary}")

        passed_cases: list[str] = []
        first_fail_rec: dict[str, Any] | None = None
        first_fail_row: dict[str, Any] | None = None
        for rec in verdict.case_results or []:
            resp = rec.get("response") if isinstance(rec, dict) else None
            rows = resp.get("results") if isinstance(resp, dict) else None
            if isinstance(rows, list) and len(rows) >= 2 and isinstance(rows[1], dict):
                cand_row = rows[1]
                if cand_row.get("ok") and cand_row.get("parity_ok"):
                    passed_cases.append(f"`{rec.get('case')}` {rec.get('shape')}")
                elif first_fail_rec is None:
                    first_fail_rec = rec
                    first_fail_row = cand_row

        if passed_cases:
            lines.append(f"- **Cases Passed Before Failure ({len(passed_cases)})**: {', '.join(passed_cases[:4])}")
        if first_fail_rec is not None and first_fail_row is not None:
            f_shape = first_fail_rec.get("shape") or {}
            tot = int(first_fail_row.get("total_checked_elems") or 0)
            lines.append(f"- **First Failing Canary**: `{first_fail_rec.get('case')}` with shape `{f_shape}` (`checked_elements={tot}`)")
            if not first_fail_row.get("ok"):
                lines.append(f"- **Compiler / Runtime Diagnostic**:\n```\n{first_fail_row.get('error') or 'execution failed'}\n```")
            else:
                lines.append(
                    f"  - `mismatch_count={first_fail_row.get('mismatch_count', 0)}/{tot}`, "
                    f"`max_abs_diff={first_fail_row.get('max_abs_diff')}`, "
                    f"`unwritten_poison={first_fail_row.get('unwritten_poison_count', 0)}`, "
                    f"`oob_guard_corrupted={first_fail_row.get('oob_write_count', 0)}`, "
                    f"`nan_count={first_fail_row.get('nan_count', 0)}`"
                )
                mms = first_fail_row.get("first_mismatches") or []
                if mms:
                    lines.append("- **First Divergence Counterexamples**:")
                    for m in mms[:4]:
                        fidx = int(m.get("flat_idx", 0))
                        got_v = m.get("cand_nonfinite") if m.get("cand_nonfinite") is not None else m.get("cand_val")
                        ref_v = m.get("ref_nonfinite") if m.get("ref_nonfinite") is not None else m.get("ref_val")
                        coord_2d = _infer_exact_2d_coords(fidx, tot, f_shape) if isinstance(f_shape, dict) else None
                        coord_part = f", {coord_2d}" if coord_2d else ""
                        lines.append(
                            f"  - `flat_idx={fidx}` (`linear_sg={fidx // 32}, lane={fidx % 32}`{coord_part}): "
                            f"candidate produced `{got_v}` vs reference `{ref_v}` (`kind={m.get('kind', 'mismatch')}`)"
                        )
        fixes = _BUG_CATEGORY_FIX_PLAYBOOK.get(verdict.bug_category, _BUG_CATEGORY_FIX_PLAYBOOK["VALUE_OR_LAYOUT_MISMATCH"])
        lines.append("- **Required Turn-2 Repair Actions**:")
        for fx in fixes:
            lines.append(f"  1. {fx}")
    else:
        checked = (
            "all aligned, odd-tail, and guard canaries" if verdict.odd_ok
            else "the supplied shapes only (no ragged-tail shape ran, so tail handling is untested)"
        )
        if not isinstance(spd, (int, float)):
            verdict_txt = "CORRECT_BUT_NOT_PROVEN_FASTER"
            outcome = "but no speed-up over the baseline was confirmed. This does not show that the kernel is slow."
            spd_txt = "no confirmed speed-up"
        else:
            verdict_txt, outcome = "CORRECT_BUT_SLOW", "but GPU throughput missed the target."
            spd_txt = f"{spd:.3f}x"
        if isinstance(spd, (int, float)) and spd >= min_speedup:
            lines.append(f"- **Verdict**: `VERIFIED_FAST ({spd_txt} >= {min_speedup:.2f}x)` — parity passed on {checked}.")
            return "\n".join(lines)
        lines.append(
            f"- **Verdict**: `{verdict_txt} ({spd_txt} vs baseline; target >= {min_speedup:.2f}x)` — "
            f"functional parity passed on {checked}, {outcome}"
        )

    if baseline_source and candidate_source and function_name:
        delta = compare_kernel_forensics_delta(
            baseline_source,
            candidate_source,
            function_name=function_name,
            candidate_function_name=candidate_function_name,
            chip=chip,
            reflect_pso=reflect_pso,
        )
        b_info, c_info = delta["baseline"], delta["candidate"]
        lines.append(
            f"- **Compiled PSO & AIR Mechanism Delta (`{delta['chip']}` / `{delta['gpu_family']}`)**:\n"
            f"  - `pso_max_threads_per_tg`: `{b_info['pso_max_threads_per_tg']}` -> `{c_info['pso_max_threads_per_tg']}`\n"
            f"  - `static_tg_bytes`: `{b_info['static_tg_bytes']}` B -> `{c_info['static_tg_bytes']}` B\n"
            f"  - `barriers_in_loop` / `total`: `{b_info['barriers_in_loop']}/{b_info['barriers_total']}` -> `{c_info['barriers_in_loop']}/{c_info['barriers_total']}`\n"
            f"  - `loop_vec_coalesced_loads`: `{b_info['loop_vec_coalesced_loads']}` -> `{c_info['loop_vec_coalesced_loads']}` | `mma_ops`: `{b_info['mma_ops']}` -> `{c_info['mma_ops']}`"
        )
        if delta["mechanism_regressions"]:
            lines.append("- **Detected Performance / Safety Regressions to Fix**:")
            for reg in delta["mechanism_regressions"]:
                lines.append(f"  - {reg}")
        elif verdict.parity_passed:
            lines.append(
                "- **Throughput Prescription**: Increase per-thread ILP / vectorized `float4`/`half4`/`packed_float4` coalesced loads, "
                "use `simd_sum` / `simd_shuffle_xor` before touching `threadgroup` memory, or tile reusable weights into `simdgroup_matrix` / cooperative registers."
            )
    return "\n".join(lines)
