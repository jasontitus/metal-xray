"""Guarded differential checks and controlled comparisons on declared workloads."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import math
import struct
from typing import Any

from .air_analyzer import _split_top_level_commas
from .autotuner import _strict_dispatch, check_remote_worker_status, local_worker_hygiene, run_probe_local, run_probe_on_remote_mac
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
                hygiene = local_worker_hygiene()
            except KeyboardInterrupt:
                return {"ok": False, "error_kind": "interrupt", "error": "Worker selection interrupted"}, host
            if not hygiene.get("lock_free") or hygiene.get("contended"):
                unavailable.append({"host": host, **hygiene})
                continue
            return run_probe_local(payload, require_free_lock=True), host
        status = check_remote_worker_status(host)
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
) -> DiffTestVerdict:
    """Check explicit extents; report winners only after a confirmed actual-case matrix.

    ``output_elements`` counts scalar values (including vector lanes).
    ``buffer_elements`` counts declared pointer elements at each input binding.
    Synthetic boundary cases are diagnostics, never representative timing inputs.
    """
    if preferred_hosts is None:
        preferred_hosts = worker_hosts()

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
            payload = payload_for(shape, [index])
            payload["mode"] = "sweep"
            work = dict(work_contract.get("work", {}))
            for key in ("operations", "bytes", "tokens"):
                if key in work:
                    work[key] = eval_grid_dim_strict(work[key], shape)
            payload["work"] = work
            payload["execution"] = dict(work_contract.get("execution", {}))
            return controlled_compare(payload, host=host, rounds=5)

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
    return DiffTestVerdict(True, True, "NONE", summary, aligned_shape=seed, odd_shape=cases[-1][1],
                           aligned_ok=True, odd_ok=True,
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
