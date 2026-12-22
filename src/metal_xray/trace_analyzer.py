"""Join `shader-profile.json` / `shader-intervals.xml` hotspots with AIR compiler forensics."""
from __future__ import annotations

from collections.abc import Sequence
import fnmatch
import json
import math
from pathlib import Path
import re
import struct
from typing import Any

from .air_analyzer import (
    AIRKernelProfile,
    compile_msl_to_air,
    normalize_defines,
    normalize_include_dirs,
    parse_air_llvm_ir,
    parse_function_constants,
    prepare_msl_for_analysis,
)
from .autotuner import apply_verified_pso_reflection, reflect_pso_local
from .chip_profiles import resolve_chip_profile
from .cost_model import dispatch_flags
from .dispatch_profile import SCHEMA_VERSION as DISPATCH_SCHEMA, _infer_chip_from_device_name
from .engine_profile import parse_shader_intervals
from .stream_xray import parse_timeline_jsonl, summarize_metal4_dispatches
from .msl_source import mask_noncode

_KERNEL_DEF_RE = re.compile(
    r"(?:\b(?:kernel|__kernel)|\[\[\s*kernel\s*\]\])\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_COMMENT_RE = re.compile(r'//[^\r\n]*|/\*.*?\*/', re.S)
_HOST_NAME_RE = re.compile(r'\[\[host_name\("([^"]+)"\)\]\]')
_INSTANTIATE_RE = re.compile(r'instantiate_kernel\s*\(\s*"([^"]+)"')


def compact_air_summary(profile: AIRKernelProfile | dict[str, Any]) -> dict[str, Any]:
    """Return the compact high-signal AIR metrics engineers actually inspect first."""
    d = profile.to_dict() if isinstance(profile, AIRKernelProfile) else dict(profile)
    keys = (
        "function_name",
        "metal_std",
        "eligible_for_ranking",
        "static_tg_bytes",
        "pso_static_tg_bytes",
        "pso_max_threads_per_tg",
        "pso_reflection_device",
        "disjoint_tg_reclaimable_bytes",
        "est_live_regs_32b",
        "private_alloca_bytes",
        "bank_conflict_arrays",
        "bank_conflict_details",
        "barriers_total",
        "barriers_in_loop",
        "max_vec_load_bytes",
        "loop_vec_coalesced_loads",
        "loop_scalar_coalesced_loads",
        "loop_strided_or_gather_loads",
        "loop_load_details",
        "mma_ops",
        "metal4_tensor_ops",
        "loop_int_bitops",
        "loop_dtype_conversions",
        "unspecialized_fc",
        "unresolved_function_constants",
        "unaligned_vec_accesses",
        "nan_swallow_ops",
    )
    return {k: d.get(k) for k in keys if d.get(k) not in (None, [], {}, 0, False)
            or (k == "pso_static_tg_bytes" and d.get(k) == 0) or k in (
        "function_name", "eligible_for_ranking", "static_tg_bytes", "est_live_regs_32b", "max_vec_load_bytes",
    )}


# Apple <Metal/MTLArgument.h> scalar MTLDataType codes -> little-endian struct format.
_MTL_SCALAR_STRUCT_FMT: dict[int, str] = {
    3: "<f",   # MTLDataTypeFloat
    16: "<e",  # MTLDataTypeHalf
    29: "<i",  # MTLDataTypeInt
    33: "<I",  # MTLDataTypeUInt
    37: "<h",  # MTLDataTypeShort
    41: "<H",  # MTLDataTypeUShort
    45: "<b",  # MTLDataTypeChar
    49: "<B",  # MTLDataTypeUChar
    53: "<?",  # MTLDataTypeBool
    81: "<q",  # MTLDataTypeLong
    85: "<Q",  # MTLDataTypeULong
}

# Valid non-scalar Metal MTLDataType codes (vectors & matrices in <Metal/MTLArgument.h>) that can appear
# in capture manifests on pipelines whose constants are not scalar-specializable via `--fc INDEX=SCALAR`.
_MTL_KNOWN_NONSCALAR_TYPES: frozenset[int] = frozenset({
    *range(4, 16),    # float2..float4, float2x2..float4x4
    *range(17, 29),   # half2..half4, half2x2..half4x4
    *range(30, 33),   # int2..int4
    *range(34, 37),   # uint2..uint4
    *range(38, 41),   # short2..short4
    *range(42, 45),   # ushort2..ushort4
    *range(46, 49),   # char2..char4
    *range(50, 53),   # uchar2..uchar4
    *range(54, 57),   # bool2..bool4
    *range(82, 85),   # long2..long4
    *range(86, 89),   # ulong2..ulong4
    *range(122, 129), # bfloat2..bfloat4 & matrix variants
})


def _canonicalize_capture_fc_item(
    item: Any,
    *,
    fn: str,
    pid: str | None,
) -> tuple[int, tuple[Any, ...], bool | int | float | None, str | None]:
    """Validate and canonicalize one capture constant entry before ranking pipelines.

    Returns `(idx, raw_sig_token, scalar_value_if_supported, unsupported_reason_if_nonscalar)`.
    Raises `ValueError` on malformed entries, non-finite scalar floats, or unknown `MTLDataType` codes.
    """
    if not isinstance(item, dict):
        raise ValueError(f"capture pipeline {pid or fn!r} constant entry must be an object")
    idx = item.get("index")
    if type(idx) is not int or idx < 0:
        raise ValueError(f"capture pipeline {pid or fn!r} has invalid constant index: {idx!r}")
    if "value" in item:
        val = item["value"]
        if not isinstance(val, (bool, int, float)):
            raise ValueError(f"unsupported function constant value type on {fn}[{idx}]")
        if isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(f"non-finite function constant value on {fn}[{idx}]")
            # Preserve IEEE-754 -0.0 vs +0.0 distinction in pipeline bucket keys.
            raw_tok: tuple[Any, ...] = ("val_f64", struct.pack("<d", val))
            return idx, raw_tok, val, None
        if isinstance(val, bool):
            return idx, ("val_bool", bool(val)), bool(val), None
        return idx, ("val_int", int(val)), int(val), None

    mtl_type = item.get("type")
    raw_hex = item.get("hex")
    if not isinstance(raw_hex, str):
        raise ValueError(f"capture pipeline {pid or fn!r} constant {idx} missing hex payload")
    raw_bytes = bytes.fromhex(raw_hex)
    if mtl_type == 121:
        if len(raw_bytes) != 2:
            raise ValueError(f"bfloat16 function constant on {fn}[{idx}] requires 2 bytes, got {len(raw_bytes)}")
        bf_val = struct.unpack("<f", b"\x00\x00" + raw_bytes)[0]
        if not math.isfinite(bf_val):
            raise ValueError(f"non-finite bfloat16 function constant on {fn}[{idx}]")
        return idx, ("mtl", 121, raw_bytes), bf_val, None
    fmt = _MTL_SCALAR_STRUCT_FMT.get(mtl_type) if type(mtl_type) is int else None
    if fmt is not None:
        if len(raw_bytes) != struct.calcsize(fmt):
            raise ValueError(
                f"function constant byte length mismatch on {fn}[{idx}] (type={mtl_type}): "
                f"expected {struct.calcsize(fmt)}, got {len(raw_bytes)}"
            )
        val = struct.unpack(fmt, raw_bytes)[0]
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"non-finite float function constant on {fn}[{idx}]")
        scalar_val: bool | int | float = bool(val) if fmt == "<?" else val
        return idx, ("mtl", mtl_type, raw_bytes), scalar_val, None
    if type(mtl_type) is int and mtl_type in _MTL_KNOWN_NONSCALAR_TYPES:
        if not raw_bytes:
            raise ValueError(f"non-scalar function constant on {fn}[{idx}] (type={mtl_type}) has empty hex payload")
        return idx, ("mtl_nonscalar", mtl_type, raw_bytes), None, f"non-scalar MTLDataType {mtl_type} on {fn}[{idx}]"
    raise ValueError(f"unsupported MTLDataType {mtl_type!r} on {fn}[{idx}]")


def capture_unsupported_is_resolved(
    cap_detail: dict[str, Any] | None,
    explicit_override: dict[int, Any] | None,
) -> bool:
    """Return True iff `cap_detail` has no `unsupported_encoding` or `explicit_override` covers every unsupported FC index."""
    if not isinstance(cap_detail, dict) or not cap_detail.get("unsupported_encoding"):
        return True
    if not explicit_override:
        return False
    unsup_indices = cap_detail.get("unsupported_indices")
    if isinstance(unsup_indices, list) and unsup_indices:
        return all(int(idx) in explicit_override for idx in unsup_indices)
    return False


def capture_tie_is_resolved(
    cap_detail: dict[str, Any] | None,
    explicit_override: dict[int, Any] | None,
) -> bool:
    """Return True iff `cap_detail` has no `ambiguous_tie` or `explicit_override` covers all tied differing indices."""
    if not isinstance(cap_detail, dict) or not cap_detail.get("ambiguous_tie"):
        return True
    if not explicit_override:
        return False
    diff_indices = cap_detail.get("tied_differing_indices")
    if isinstance(diff_indices, list) and diff_indices:
        return all(int(idx) in explicit_override for idx in diff_indices)
    return bool(explicit_override)


def resolve_tied_capture_constants(
    cap_detail: dict[str, Any] | None,
    explicit_override: dict[int, bool | int | float] | None,
) -> dict[int, bool | int | float] | None:
    """When `explicit_override` disambiguates a tied capture kernel, merge shared tied constants under the override."""
    if not isinstance(cap_detail, dict) or not cap_detail.get("ambiguous_tie") or not explicit_override:
        return None
    if not capture_tie_is_resolved(cap_detail, explicit_override):
        return None
    if not capture_unsupported_is_resolved(cap_detail, explicit_override):
        return None
    shared = cap_detail.get("tied_shared_constants")
    merged: dict[int, bool | int | float] = dict(shared) if isinstance(shared, dict) else {}
    merged.update(explicit_override)
    return merged


def inspect_capture_function_constants(
    capture_source: str | Path | dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Rank all capture pipelines per kernel (including default `constants: []`), preserving counts, IDs, and ambiguity."""
    if isinstance(capture_source, dict):
        data = capture_source
    else:
        if not isinstance(capture_source, (str, Path)) or not str(capture_source).strip():
            raise ValueError("--capture-fc path must not be empty")
        p = Path(capture_source).expanduser().resolve(strict=True)
        if p.is_dir():
            for cand in ("capture.json", "manifest.json"):
                if (p / cand).is_file():
                    p = p / cand
                    break
            else:
                raise ValueError(
                    f"capture directory does not contain capture.json or manifest.json: {capture_source}"
                )
        data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("capture manifest must be a JSON object")

    raw_pipelines = data.get("pipelines")
    pipelines_iter: list[tuple[str | None, dict[str, Any]]] = []
    if isinstance(raw_pipelines, dict):
        pipelines_iter = [(str(pid), v) for pid, v in raw_pipelines.items() if isinstance(v, dict)]
    elif isinstance(raw_pipelines, list):
        pipelines_iter = [
            (str(v["id"]) if isinstance(v.get("id"), str) else None, v)
            for v in raw_pipelines if isinstance(v, dict)
        ]
    else:
        raise ValueError("capture manifest does not contain a 'pipelines' object or list")

    step_counts: dict[str, int] = {}
    raw_steps = data.get("steps")
    has_recorded_steps = isinstance(raw_steps, list) and len(raw_steps) > 0
    if isinstance(raw_steps, list):
        for step in raw_steps:
            if isinstance(step, dict) and isinstance(step.get("pipeline"), str):
                pid = step["pipeline"]
                step_counts[pid] = step_counts.get(pid, 0) + 1

    grouped: dict[str, dict[tuple[tuple[int, tuple[Any, ...]], ...], dict[str, Any]]] = {}
    for pid, pipe in pipelines_iter:
        fn = pipe.get("function")
        if not isinstance(fn, str) or not fn.strip():
            continue
        consts = pipe.get("constants", [])
        if consts is None:
            consts = []
        if not isinstance(consts, list):
            raise ValueError(f"capture pipeline {pid or fn!r} 'constants' must be a list")
        raw_map: dict[int, tuple[Any, ...]] = {}
        decoded: dict[int, bool | int | float] = {}
        unsupported_reasons: list[str] = []
        unsupported_idxs: list[int] = []
        for item in consts:
            idx, raw_tok, scalar_val, unsup = _canonicalize_capture_fc_item(item, fn=fn, pid=pid)
            if idx in raw_map:
                raise ValueError(f"capture pipeline {pid or fn!r} has duplicate constant index: {idx}")
            raw_map[idx] = raw_tok
            if unsup is not None:
                unsupported_reasons.append(unsup)
                unsupported_idxs.append(idx)
            elif scalar_val is not None:
                decoded[idx] = scalar_val

        sig = tuple(sorted(raw_map.items()))
        weight = step_counts.get(pid, 0) if pid is not None else 0
        fn_groups = grouped.setdefault(fn, {})
        bucket = fn_groups.get(sig)
        if bucket is None:
            bucket = {
                "raw_map": raw_map,
                "constants": None if unsupported_reasons else decoded,
                "unsupported_encoding": "; ".join(unsupported_reasons) if unsupported_reasons else None,
                "unsupported_indices": sorted(unsupported_idxs),
                "step_count": 0,
                "pipeline_ids": [],
                "order": len(fn_groups),
            }
            fn_groups[sig] = bucket
        bucket["step_count"] += weight
        if pid is not None and pid not in bucket["pipeline_ids"]:
            bucket["pipeline_ids"].append(pid)

    details: dict[str, dict[str, Any]] = {}
    for fn, fn_groups in grouped.items():
        ranked = sorted(fn_groups.values(), key=lambda b: (-b["step_count"], b["order"]))
        top_count = ranked[0]["step_count"]
        tied_top = [b for b in ranked if b["step_count"] == top_count]
        zero_dispatches = bool(has_recorded_steps and top_count == 0)
        ambiguous = len(tied_top) > 1 and not zero_dispatches
        differing_indices: list[int] = []
        tied_shared: dict[int, bool | int | float] = {}
        tied_unsup_reasons: list[str] = []
        tied_unsup_indices: list[int] = []
        if ambiguous:
            all_tied_idxs = sorted({idx for b in tied_top for idx in b["raw_map"]})
            differing_indices = [
                idx for idx in all_tied_idxs
                if len({b["raw_map"].get(idx) for b in tied_top}) > 1
            ]
            for b in tied_top:
                if b["unsupported_encoding"] and b["unsupported_encoding"] not in tied_unsup_reasons:
                    tied_unsup_reasons.append(b["unsupported_encoding"])
                for u_idx in b.get("unsupported_indices") or []:
                    if u_idx not in tied_unsup_indices:
                        tied_unsup_indices.append(u_idx)
            tied_unsup_indices.sort()
            for idx in all_tied_idxs:
                if idx in differing_indices or idx in tied_unsup_indices:
                    continue
                if all(isinstance(b.get("constants"), dict) and idx in b["constants"] for b in tied_top):
                    tied_shared[idx] = tied_top[0]["constants"][idx]
        total_steps = sum(b["step_count"] for b in ranked)
        top_unsup = (
            None
            if zero_dispatches
            else ("; ".join(tied_unsup_reasons) or None if ambiguous else ranked[0]["unsupported_encoding"])
        )
        top_unsup_indices = (
            []
            if zero_dispatches
            else (tied_unsup_indices if ambiguous else list(ranked[0].get("unsupported_indices") or []))
        )
        selected_consts = (
            None
            if (ambiguous or zero_dispatches or top_unsup is not None or ranked[0]["constants"] is None)
            else dict(ranked[0]["constants"])
        )
        entry_info: dict[str, Any] = {
            "selected_constants": selected_consts,
            "selected_pipeline_ids": [] if (ambiguous or zero_dispatches) else list(ranked[0]["pipeline_ids"]),
            "selected_step_count": top_count,
            "total_step_count": total_steps,
            "ambiguous_tie": ambiguous,
            "zero_dispatches": zero_dispatches,
            "alternatives": [
                {
                    "pipeline_ids": list(b["pipeline_ids"]),
                    "step_count": b["step_count"],
                    "constants": dict(b["constants"]) if isinstance(b["constants"], dict) else None,
                    **({"unsupported_encoding": b["unsupported_encoding"]} if b["unsupported_encoding"] else {}),
                }
                for b in ranked
            ],
            "note": "Dispatch count does not establish GPU time share.",
        }
        if differing_indices:
            entry_info["tied_differing_indices"] = differing_indices
        if tied_shared:
            entry_info["tied_shared_constants"] = tied_shared
        if top_unsup is not None:
            entry_info["unsupported_encoding"] = top_unsup
        if top_unsup_indices:
            entry_info["unsupported_indices"] = top_unsup_indices
        details[fn] = entry_info
    return details


def decode_capture_function_constants(
    capture_source: str | Path | dict[str, Any],
) -> dict[str, dict[int, bool | int | float]]:
    """Extract unambiguous top-ranked `MTLFunctionConstantValues` per kernel from a capture manifest."""
    inspected = inspect_capture_function_constants(capture_source)
    out: dict[str, dict[int, bool | int | float]] = {}
    for fn, info in inspected.items():
        if info["ambiguous_tie"] or info["selected_constants"] is None:
            continue
        out[fn] = dict(info["selected_constants"])
    return out


def parse_trace_function_constants(
    fc_items: Sequence[str] | None = None,
    fc_json: dict[str, Any] | None = None,
    capture_fc: str | Path | dict[str, Any] | None = None,
) -> tuple[dict[int, bool | int | float], dict[str, dict[int, bool | int | float]]]:
    """Parse global `--fc`, flat or per-kernel `--fc-json`, and optional `--capture-fc` manifest.

    Returns `(global_fc, per_kernel_fc)` where `per_kernel_fc` maps kernel name/glob -> `{index: value}`.
    """
    per_kernel: dict[str, dict[int, bool | int | float]] = {}
    if capture_fc is not None:
        per_kernel.update(decode_capture_function_constants(capture_fc))

    flat_json: dict[str, Any] | None = None
    if fc_json is not None:
        if not isinstance(fc_json, dict):
            raise ValueError("--fc-json must be a JSON object")
        if "pipelines" in fc_json and isinstance(fc_json["pipelines"], (dict, list)):
            per_kernel.update(decode_capture_function_constants(fc_json))
        elif fc_json and all(isinstance(v, dict) for v in fc_json.values()):
            for kpat, mapping in fc_json.items():
                if not isinstance(kpat, str) or not kpat.strip():
                    raise ValueError(f"invalid kernel pattern in --fc-json: {kpat!r}")
                per_kernel[kpat.strip()] = parse_function_constants(None, mapping)
        else:
            flat_json = fc_json

    global_fc = parse_function_constants(fc_items, flat_json)
    return global_fc, per_kernel


def _resolve_kernel_fc(
    kernel_name: str,
    target_fn: str,
    global_fc: dict[int, bool | int | float],
    per_kernel_fc: dict[str, dict[int, bool | int | float]],
    *,
    capture_keys: set[str] | None = None,
) -> tuple[dict[int, bool | int | float], str | None]:
    """Resolve effective FC values for one hotspot kernel (per-kernel match merged with global overrides)."""
    matched_key: str | None = None
    matched_map: dict[int, bool | int | float] = {}
    sep_idx = kernel_name.find("__", 1)
    stem = kernel_name[:sep_idx] if sep_idx > 0 else kernel_name
    for candidate in (kernel_name, target_fn, stem):
        if candidate in per_kernel_fc:
            matched_key = candidate
            matched_map = dict(per_kernel_fc[candidate])
            break
    if matched_key is None:
        for pat, mapping in per_kernel_fc.items():
            if fnmatch.fnmatchcase(kernel_name, pat) or fnmatch.fnmatchcase(target_fn, pat):
                matched_key = pat
                matched_map = dict(mapping)
                break
    eff = dict(matched_map)
    eff.update(global_fc)
    if matched_key is None and not eff:
        return {}, None
    if matched_key is not None and not global_fc:
        if capture_keys and matched_key in capture_keys:
            return eff, "capture"
        return eff, "per_kernel_json"
    if matched_key is not None and global_fc:
        return eff, "capture+cli" if (capture_keys and matched_key in capture_keys) else "per_kernel_json+cli"
    return eff, "cli"


def index_metal_sources(source_dirs: Sequence[str | Path]) -> dict[str, Path]:
    """Scan `.metal` files under `source_dirs` (directories or individual `.metal` files)."""
    index: dict[str, Path] = {}
    for raw_entry in source_dirs:
        root = Path(raw_entry).expanduser().resolve(strict=True)
        if root.is_file():
            paths = [root]
        elif root.is_dir():
            paths = sorted(root.rglob("*.metal"))
        else:
            raise ValueError(f"source path is neither a file nor directory: {raw_entry}")
        for path in paths:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            masked_code = mask_noncode(text)
            for m in _KERNEL_DEF_RE.finditer(masked_code):
                index.setdefault(m.group(1), path)
            comment_free = _COMMENT_RE.sub(" ", text)
            for rx in (_HOST_NAME_RE, _INSTANTIATE_RE):
                for m in rx.finditer(comment_free):
                    index.setdefault(m.group(1), path)
    return index


def _resolve_kernel_source(kernel_name: str, symbol_index: dict[str, Path]) -> tuple[Path | None, str]:
    """Match an xctrace shader name to a source file and target function name without cross-wiring specializations."""
    if kernel_name in symbol_index:
        return symbol_index[kernel_name], kernel_name
    sep_idx = kernel_name.find("__", 1)
    if sep_idx > 0:
        stem = kernel_name[:sep_idx]
        # Only fall back to an unspecialized template stem (never a different `stem__other_dtype`!).
        # Preserve `kernel_name` as target_fn so `parse_air_llvm_ir` selects the exact mangled symbol first.
        if stem in symbol_index:
            return symbol_index[stem], kernel_name
        return None, kernel_name
    prefix = kernel_name + "__"
    matches = [(path, sym) for sym, path in symbol_index.items() if sym.startswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        unique_paths = {p for p, _ in matches}
        if len(unique_paths) == 1:
            return matches[0][0], kernel_name
    return None, kernel_name


def _validate_kernel_row(raw: Any, index: int, *, dispatch: bool = False) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"trace kernels[{index}] must be a JSON object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"trace kernels[{index}] requires a non-empty string 'name'")

    def _num(key: str) -> float:
        val = raw.get(key)
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0:
            raise ValueError(f"trace kernels[{index}] has invalid numeric field {key!r}")
        return float(val)

    if dispatch:
        share = _num("share_pct") / 100.0
        seconds = _num("gpu_ms") / 1000.0
        samples_raw = raw.get("calls")
        raw = {**raw, "grid": raw.get("sample_grid"), "tg": raw.get("sample_tg"),
               "pso_max_threads_per_tg": raw.get("max_threads_per_tg"),
               "pso_static_tg_bytes": raw.get("static_tg_bytes")}
    else:
        share = _num("share")
        seconds = _num("seconds")
        samples_raw = raw.get("samples", 0)
    if share > 1:
        raise ValueError(f"trace kernels[{index}] share exceeds 100%")
    if isinstance(samples_raw, bool) or not isinstance(samples_raw, int) or samples_raw < 0:
        raise ValueError(f"trace kernels[{index}] has invalid integer field 'samples'")
    avg_us = _num("avg_us") if "avg_us" in raw and raw["avg_us"] is not None else (
        (seconds * 1e6 / samples_raw) if samples_raw > 0 else 0.0
    )
    if "avg_us" in raw and raw["avg_us"] is None:
        raise ValueError(f"trace kernels[{index}] has invalid numeric field 'avg_us'")
    out_row: dict[str, Any] = {
        "name": name.strip(),
        "share": share,
        "seconds": seconds,
        "samples": samples_raw,
        "avg_us": avg_us,
    }
    if raw.get("fc_values") is not None:
        if not isinstance(raw["fc_values"], dict):
            raise ValueError(f"trace kernels[{index}] 'fc_values' must be an object")
        parsed_fc: dict[int, bool | int | float] = {}
        for k, v in raw["fc_values"].items():
            if type(k) is int and k >= 0:
                idx_fc = k
            elif isinstance(k, str) and k.strip().isascii() and k.strip().isdigit():
                idx_fc = int(k.strip())
            else:
                raise ValueError(f"trace kernels[{index}] has invalid fc_values index: {k!r}")
            if isinstance(v, bool):
                parsed_fc[idx_fc] = v
            elif type(v) is int:
                parsed_fc[idx_fc] = v
            elif isinstance(v, float) and math.isfinite(v):
                parsed_fc[idx_fc] = v
            else:
                raise ValueError(f"trace kernels[{index}] has invalid fc_values[{idx_fc}]: {v!r}")
        out_row["fc_values"] = parsed_fc
    if type(raw.get("pso_max_threads_per_tg")) is int and raw["pso_max_threads_per_tg"] > 0:
        out_row["pso_max_threads_per_tg"] = raw["pso_max_threads_per_tg"]
    if type(raw.get("pso_static_tg_bytes")) is int and raw["pso_static_tg_bytes"] >= 0:
        out_row["pso_static_tg_bytes"] = raw["pso_static_tg_bytes"]
    for dim in ("grid", "tg"):
        dims = raw.get(dim)
        if dims is None or (dispatch and dims == [0, 0, 0]):
            continue
        if (not isinstance(dims, list) or not 1 <= len(dims) <= 3
                or any(type(x) is not int or x <= 0 for x in dims)):
            raise ValueError(f"trace kernels[{index}] has invalid {dim} dimensions")
        out_row[dim] = dims
    for opt_k in ("mixed_geometry", "mixed_pso"):
        if type(raw.get(opt_k, False)) is not bool:
            raise ValueError(f"trace kernels[{index}] has invalid {opt_k} flag")
        if raw.get(opt_k):
            out_row[opt_k] = True
    if out_row.get("mixed_pso"):
        out_row.pop("pso_max_threads_per_tg", None)
        out_row.pop("pso_static_tg_bytes", None)
    for opt_k in ("phases", "device_family"):
        if raw.get(opt_k) is not None:
            out_row[opt_k] = raw[opt_k]
    return out_row


def _load_m4_timeline_summary(
    source: str | Path,
    *,
    trace_label: str | Path,
    start_after: float | None,
    end_before: float | None,
    phase: int | None,
) -> dict[str, Any]:
    events = parse_timeline_jsonl(source, start_after=start_after, end_before=end_before)
    has_any_dispatch = any(ev.get("event") == "gpu.dispatch" for ev in events)
    summary = summarize_metal4_dispatches(events, phase=phase, top=100)
    if not summary["kernels"]:
        if has_any_dispatch and phase is not None:
            raise ValueError(f"timeline JSONL contains no gpu.dispatch events matching --phase {phase}: {trace_label}")
        raise ValueError(
            f"timeline JSONL contains no gpu.dispatch events (re-run Sushi with SUSHI_TIMELINE_DISPATCH=1): {trace_label}"
        )
    return summary


def _load_trace_kernels(
    trace_path: str | Path,
    *,
    pid: int | None = None,
    start_after: float | None = None,
    end_before: float | None = None,
    phase: int | None = None,
) -> dict[str, Any]:
    path = Path(trace_path).expanduser().resolve(strict=True)
    if path.suffix.lower() == ".xml":
        return parse_shader_intervals(
            path.read_text(encoding="utf-8"),
            pid=pid,
            start_after=start_after,
            end_before=end_before,
        )
    if path.suffix.lower() == ".jsonl":
        return _load_m4_timeline_summary(
            path, trace_label=trace_path, start_after=start_after, end_before=end_before, phase=phase
        )
    raw_text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except ValueError:
        try:
            return _load_m4_timeline_summary(
                raw_text, trace_label=trace_path, start_after=start_after, end_before=end_before, phase=phase
            )
        except ValueError as exc:
            if "matching --phase" in str(exc) or "gpu.dispatch" in str(exc):
                raise
            raise ValueError(
                f"trace file must be shader-profile.json, shader-intervals.xml, or sushi.timeline.v1 JSONL: {trace_path}"
            ) from exc
    if isinstance(data, dict) and "kernels" not in data and ("event" in data or "ts_ns" in data):
        return _load_m4_timeline_summary(
            raw_text, trace_label=trace_path, start_after=start_after, end_before=end_before, phase=phase
        )
    if not isinstance(data, dict) or not isinstance(data.get("kernels"), list):
        raise ValueError(
            f"trace file must be shader-profile.json, shader-intervals.xml, or sushi.timeline.v1 JSONL: {trace_path}"
        )
    return data


def analyze_trace_hotspots(
    trace_path: str | Path,
    source_dirs: Sequence[str | Path],
    *,
    top: int = 8,
    min_share: float = 0.0,
    chip_id: str | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    function_constants: dict[int, bool | int | float] | None = None,
    per_kernel_fc: dict[str, dict[int, bool | int | float]] | None = None,
    capture_fc: str | Path | dict[str, Any] | None = None,
    reflect_pso: bool = False,
    allow_remote: bool = False,
    pid: int | None = None,
    start_after: float | None = None,
    end_before: float | None = None,
    phase: int | None = None,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Resolve top-N hottest kernels from a trace to `.metal` files and run AIR forensics on each."""
    if type(top) is not int or top < 1 or top > 100:
        raise ValueError("top must be an integer in [1, 100]")
    if isinstance(min_share, bool) or not isinstance(min_share, (int, float)) or not (0.0 <= float(min_share) <= 1.0):
        raise ValueError("min_share must be in [0.0, 1.0]")
    trace = _load_trace_kernels(trace_path, pid=pid, start_after=start_after, end_before=end_before, phase=phase)
    dispatch = trace.get("schema_version") == DISPATCH_SCHEMA
    recorded_family = None
    if dispatch:
        total_ms = trace.get("total_gpu_ms")
        if type(total_ms) not in (int, float) or not math.isfinite(total_ms) or total_ms < 0:
            raise ValueError("dispatch profile requires finite nonnegative total_gpu_ms")
        trace["total_seconds"] = total_ms / 1000.0
        recorded = trace.get("chip") or {}
        if not isinstance(recorded, dict):
            raise ValueError("dispatch profile chip must be an object")
        device = _infer_chip_from_device_name(str(trace.get("device_name") or ""))
        recorded_family = device.gpu_family if device else recorded.get("gpu_family")
        if chip_id is None:
            chip_id = recorded.get("chip_id") or (device.chip_id if device else None)
            if chip_id is not None and not isinstance(chip_id, str):
                raise ValueError("dispatch profile chip_id must be a string")
    validated_kernels = [_validate_kernel_row(k, idx, dispatch=dispatch)
                         for idx, k in enumerate(trace["kernels"])]
    chip = resolve_chip_profile(chip_id)
    inc = normalize_include_dirs(include_dirs)
    defs = normalize_defines(defines)
    fc = dict(function_constants or {})
    pk_fc: dict[str, dict[int, bool | int | float]] = {}
    explicit_pk_fc: dict[str, dict[int, bool | int | float]] = {}
    capture_keys: set[str] = set()
    capture_details: dict[str, dict[str, Any]] = {}
    if capture_fc is not None:
        capture_details = inspect_capture_function_constants(capture_fc)
        for k_fn, c_info in capture_details.items():
            if not c_info["ambiguous_tie"] and c_info["selected_constants"] is not None:
                pk_fc[k_fn] = dict(c_info["selected_constants"])
                capture_keys.add(k_fn)
    if per_kernel_fc:
        for kpat, mapping in per_kernel_fc.items():
            kstr = str(kpat)
            pk_fc[kstr] = dict(mapping)
            explicit_pk_fc[kstr] = dict(mapping)
            capture_keys.discard(kstr)
    symbol_index = index_metal_sources(source_dirs)

    validated_kernels.sort(key=lambda k: (-k["share"], -k["seconds"]))
    selected = [k for k in validated_kernels if k["share"] >= float(min_share)][:top]

    # Cache compiled AIR per (source file, typed specialized FC tuple) so bool/int/float tiers never collide.
    file_cache: dict[tuple[Path, tuple[tuple[int, type, bool | int | float], ...]], tuple[str | None, str | None, str, str | None, dict[str, Any]]] = {}
    entries: list[dict[str, Any]] = []
    analyzed_count = 0
    unmatched_count = 0
    unspecialized_fc_count = 0

    for rank, k in enumerate(selected, 1):
        name = k["name"]
        src_path, target_fn = _resolve_kernel_source(name, symbol_index)
        row: dict[str, Any] = {
            "rank": rank,
            "name": name,
            "share": round(k["share"], 4),
            "seconds": round(k["seconds"], 6),
            "samples": k["samples"],
            "avg_us": round(k["avg_us"], 2),
            "source_file": str(src_path) if src_path else None,
        }
        # Only a ceiling for the profiled GPU time. CPU work and overlap are unknown.
        row["max_gpu_speedup"] = round(1 / (1 - k["share"]), 3) if k["share"] < 1 else None
        for key in ("grid", "tg", "mixed_geometry", "mixed_pso"):
            if key in k:
                row[key] = k[key]
        if dispatch:
            row["geometry_source"] = "sample"
        if k.get("pso_max_threads_per_tg") is not None or k.get("pso_static_tg_bytes") is not None:
            row["dispatch_pso" if dispatch else "live_m4_pso"] = {
                key: k[key] for key in ("pso_max_threads_per_tg", "pso_static_tg_bytes", "grid", "tg", "phases")
                if key in k
            }
        if src_path is None:
            row["status"] = "source_not_found"
            unmatched_count += 1
            entries.append(row)
            continue

        eff_fc, fc_source = _resolve_kernel_fc(name, target_fn, fc, pk_fc, capture_keys=capture_keys)
        explicit_override, _ = _resolve_kernel_fc(name, target_fn, fc, explicit_pk_fc, capture_keys=set())
        sep_idx_c = name.find("__", 1)
        stem_c = name[:sep_idx_c] if sep_idx_c > 0 else name
        cap_detail = next((capture_details[ck] for ck in (name, target_fn, stem_c) if ck in capture_details), None)
        if cap_detail is not None:
            resolved_tie_fc = resolve_tied_capture_constants(cap_detail, explicit_override)
            if resolved_tie_fc is not None:
                eff_fc = resolved_tie_fc
                fc_source = "capture+cli"
                row["capture_fc"] = {**cap_detail, "tie_resolved": True}
            else:
                row["capture_fc"] = cap_detail
        live_fc = k.get("fc_values")
        if live_fc is not None and fc_source is None:
            eff_fc = dict(live_fc)
            fc_source = "timeline_m4"
        elif live_fc is not None and fc_source in ("cli", "per_kernel_json", "per_kernel_json+cli"):
            merged = dict(live_fc)
            merged.update(eff_fc)
            eff_fc = merged
            fc_source = f"timeline_m4+{fc_source}"
        mat_unset = bool(fc_source and fc_source.split("+", 1)[0] in ("capture", "per_kernel_json", "timeline_m4"))
        cache_key = (
            src_path,
            mat_unset,
            tuple((idx_k, type(val_k), struct.pack("<d", val_k) if isinstance(val_k, float) else val_k) for idx_k, val_k in sorted(eff_fc.items())),
        )
        if cache_key not in file_cache:
            raw_code = src_path.read_text(encoding="utf-8")
            eff_code: str | None = raw_code
            prep_info: dict[str, Any] = {}
            prep_err: str | None = None
            if inc or defs or eff_fc or mat_unset:
                eff_code, prep_info, prep_err = prepare_msl_for_analysis(
                    raw_code,
                    metal_std=chip.metal_std,
                    include_dirs=inc,
                    defines=defs,
                    function_constants=eff_fc,
                    materialize_unset_optionals=mat_unset,
                    allow_remote=allow_remote,
                )
            if eff_code is None:
                file_cache[cache_key] = (None, None, "compile_failed", prep_err, prep_info)
            else:
                ir_txt, backend, err = compile_msl_to_air(
                    eff_code, metal_std=chip.metal_std, allow_remote=allow_remote,
                )
                file_cache[cache_key] = (eff_code, ir_txt, backend, err, prep_info)

        eff_code, ir_txt, backend, err, prep_info = file_cache[cache_key]
        if not ir_txt:
            row["status"] = "compile_failed"
            row["compile_error"] = err
            entries.append(row)
            continue

        try:
            air = parse_air_llvm_ir(
                ir_txt,
                function_name=target_fn,
                backend_tag=backend,
                metal_std=chip.metal_std,
                original_msl=eff_code,
            )
            if not capture_tie_is_resolved(cap_detail, explicit_override):
                air.eligible_for_ranking = False
                air.limitations.append(
                    "CAPTURE_FC_AMBIGUOUS_TIE: capture contains tied top specialization dispatch counts; "
                    "pass --fc or per-kernel --fc-json covering all differing indices before ranking."
                )
            elif not capture_unsupported_is_resolved(cap_detail, explicit_override):
                air.eligible_for_ranking = False
                air.limitations.append(
                    f"CAPTURE_FC_UNSUPPORTED_ENCODING: {cap_detail['unsupported_encoding']}; pass --fc explicitly."
                )
            elif cap_detail is not None and cap_detail.get("zero_dispatches") and not explicit_override:
                air.eligible_for_ranking = False
                air.limitations.append(
                    "CAPTURE_FC_ZERO_DISPATCHES: capture recorded 0 dispatches for this kernel; "
                    "pass --fc explicitly before ranking."
                )
        except ValueError as exc:
            row["status"] = "parse_failed"
            row["error"] = str(exc)
            entries.append(row)
            continue

        applied_fc = (prep_info.get("function_constants") or {}).get("applied") or {}
        if air.unspecialized_fc:
            unspecialized_fc_count += 1
            row["fc_status"] = "UNSPECIALIZED_FC"
            row["unresolved_function_constants"] = list(air.unresolved_function_constants)
            if reflect_pso:
                row["pso_skipped_reason"] = "UNSPECIALIZED_FC"
        else:
            if applied_fc:
                row["fc_status"] = "SPECIALIZED"
                row["applied_function_constants"] = applied_fc
                if fc_source:
                    row["fc_source"] = fc_source
            else:
                row["fc_status"] = "NONE"
            if reflect_pso and eff_code is not None:
                pso = reflect_pso_local(
                    eff_code,
                    [{"label": "default", "threads": [1, 1, 1]}],
                    function_name=air.function_name,
                    metal_std=air.metal_std,
                    fast_math=bool(air.compile_provenance.get("fast_math", True)),
                    defines=defs,
                )
                pso_skip = apply_verified_pso_reflection(
                    air,
                    pso,
                    expected_metal_std=air.metal_std,
                    expected_fast_math=bool(air.compile_provenance.get("fast_math", True)),
                    expected_defines=defs,
                    target_chip_family=chip.gpu_family,
                )
                if pso_skip:
                    row["pso_skipped_reason"] = pso_skip
                if air.pso_reflection_device:
                    row["pso_reflection_device"] = air.pso_reflection_device
            elif k.get("pso_max_threads_per_tg") is not None or k.get("pso_static_tg_bytes") is not None:
                rec_dev_fam = recorded_family if dispatch else k.get("device_family")
                family_ok = (rec_dev_fam == chip.gpu_family if dispatch else
                             chip.gpu_family in ("apple9", "apple10") and
                             (not rec_dev_fam or rec_dev_fam == chip.gpu_family))
                if fc_source in (None, "timeline_m4") and not defs and family_ok:
                    if k.get("pso_max_threads_per_tg") is not None:
                        air.pso_max_threads_per_tg = int(k["pso_max_threads_per_tg"])
                    if k.get("pso_static_tg_bytes") is not None:
                        air.pso_static_tg_bytes = int(k["pso_static_tg_bytes"])
                    if not rec_dev_fam:
                        air.limitations.append(
                            "PSO limits taken from sushi.timeline.v1 gpu.dispatch metadata; "
                            "ensure --chip matches the GPU family that recorded the timeline."
                        )
                else:
                    row["pso_skipped_reason"] = ("DISPATCH_CHIP_OR_OPTION_MISMATCH" if dispatch
                                                 else "TIMELINE_M4_CHIP_OR_OPTION_MISMATCH")

        if "grid" in k and "tg" in k and not k.get("mixed_geometry"):
            row["dispatch_flags"] = sorted(dispatch_flags(air, chip, math.prod(k["tg"]), math.prod(k["grid"])))
        analyzed_count += 1
        row["status"] = "ok"
        row["air"] = compact_air_summary(air) if summary_only else air.to_dict()
        entries.append(row)

    return {
        "ok": analyzed_count > 0,
        "kind": "trace_air_analysis",
        "trace_path": str(Path(trace_path).expanduser().resolve()),
        "chip": chip.chip_id,
        "total_seconds": trace.get("total_seconds", 0.0),
        **({"attribution_mode": trace.get("attribution_mode", "unknown")} if dispatch else {}),
        "indexed_symbols": len(symbol_index),
        "analyzed_count": analyzed_count,
        "unmatched_count": unmatched_count,
        "unspecialized_fc_count": unspecialized_fc_count,
        "hotspots": entries,
    }
