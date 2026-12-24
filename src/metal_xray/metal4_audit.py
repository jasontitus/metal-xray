"""Metal 4 / MetalPerformancePrimitives (`MPP` / `cooperative_tensor` / NAX) seam auditor
and capability-aware worker routing (`Apple9/10` vs `Apple7/8`).
"""
from __future__ import annotations

import re
from typing import Any, Callable

from .chip_profiles import CHIP_PROFILES, resolve_chip_profile
from .hosts import host_chip_map
from .msl_source import mask_comments, mask_noncode

_METAL4_CONSTRUCT_RE = re.compile(
    r"\b(?:cooperative_tensor|matmul2d|matmul2d_descriptor|tensor_inline|tensor_handle|execution_simdgroups)\b"
)
_METAL41_NAX_UNAMBIGUOUS_RE = re.compile(
    r"(?:matmul2d_cooperative_tensor_layout::linear"
    r"|\bget_row_reduction_destination_cooperative_tensor\b|\bget_column_reduction_destination_cooperative_tensor\b"
    r"|\bmetal_fp4_e2m1_format\b|\bmetal_fp8_e4m3_format\b|\bmetal_fp8_e5m2_format\b"
    r"|\bu?int4b_format\b|\bu?int2b_format\b)"
)
_METAL41_NAX_CONTEXTUAL_RE = re.compile(
    r"(?:\blayout::linear\b|\breduce_rows\s*\(|\breduce_columns\s*\()"
)
_METAL_TENSOR_INCLUDE_RE = re.compile(r"#\s*include\s*<\s*metal_tensor\s*>")
_MPP_INCLUDE_RE = re.compile(r"#\s*include\s*<\s*MetalPerformancePrimitives/MetalPerformancePrimitives\.h\s*>")
_TENSOR_TYPE_RE = re.compile(r"\b(?:tensor_inline|tensor_handle)\b|(?:^|[^\w:])tensor\s*<")
_MPP_MATMUL_RE = re.compile(r"\b(?:matmul2d|matmul2d_descriptor|cooperative_tensor)\b")
_TG_COOP_TENSOR_RE = re.compile(r"\bthreadgroup\s+(?:[A-Za-z0-9_:]+\s+)*cooperative_tensor\s*<")
_EXEC_SG_RE = re.compile(r"\bexecution_simdgroups\s*<\s*(\d+)\s*>")
_SIMDGROUP_MATRIX_RE = re.compile(r"\bsimdgroup_matrix\s*<")
_COOP_TENSOR_RE = re.compile(r"\bcooperative_tensor\s*<")
_INT8_TENSOR_RE = re.compile(
    r"(?:\btensor(?:_inline|_handle)?\s*<\s*(?:device|threadgroup|constant)?\s*(?:const\s+)?(?:int8_t|\bchar\b)"
    r"|\bthreadgroup\s+(?:alignas\s*\(\s*\d+\s*\)\s*)?(?:int8_t|char)\b)"
)


def _extract_dest_coop_accum_types(clean_code: str) -> list[str]:
    out: list[str] = []
    pat = re.compile(r"\bget_destination_cooperative_tensor\s*<")
    for m in pat.finditer(clean_code):
        i = m.end()
        depth = 1
        cur: list[str] = []
        args: list[str] = []
        while i < len(clean_code) and depth > 0:
            ch = clean_code[i]
            if ch == "<":
                depth += 1
                cur.append(ch)
            elif ch == ">":
                depth -= 1
                if depth == 0:
                    args.append("".join(cur).strip())
                    break
                cur.append(ch)
            elif ch == "," and depth == 1:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
            i += 1
        if len(args) >= 3:
            out.append(args[2])
    return out


def _has_base_metal4_context(msl_source: str, clean: str) -> bool:
    uncommented = mask_comments(msl_source or "")
    return bool(
        _METAL_TENSOR_INCLUDE_RE.search(uncommented)
        or _MPP_INCLUDE_RE.search(uncommented)
        or _METAL4_CONSTRUCT_RE.search(clean)
        or re.search(r"\b(?:mpp::|tensor_ops)\b", clean)
    )


def requires_metal41_nax(msl_source: str, *, metal_std: str | None = None) -> bool:
    """Return True if `msl_source` uses Metal 4.1 / Apple10 NAX-only cooperative tensor features."""
    if isinstance(metal_std, str) and metal_std.strip().lower() == "metal4.1":
        return True
    clean = mask_noncode(msl_source or "")
    if _METAL41_NAX_UNAMBIGUOUS_RE.search(clean):
        return True
    if _METAL41_NAX_CONTEXTUAL_RE.search(clean) and _has_base_metal4_context(msl_source or "", clean):
        return True
    return False


def requires_metal4_mpp(msl_source: str, *, metal_std: str | None = None) -> bool:
    """Return True if `msl_source` (ignoring comments/strings) uses Metal 4 / MPP / tensor constructs."""
    if requires_metal41_nax(msl_source, metal_std=metal_std):
        return True
    if isinstance(metal_std, str) and metal_std.strip().lower().startswith("metal4"):
        return True
    clean = mask_noncode(msl_source or "")
    return _has_base_metal4_context(msl_source or "", clean)


def _std_rank(metal_std: str | None) -> tuple[int, int]:
    if not metal_std:
        return (3, 2)
    m = re.search(r"metal(\d+)(?:\.(\d+))?", metal_std.strip().lower())
    if not m:
        return (3, 2)
    return (int(m.group(1)), int(m.group(2) or 0))


def audit_metal4_kernel_seams(
    msl_source: str,
    *,
    metal_std: str | None = "metal3.2",
    dispatch: dict[str, Any] | None = None,
    chip: str | None = None,
) -> dict[str, Any]:
    """Static pre-compile lint for common LLM hallucinations on Metal 4.0 / 4.1 NAX / MPP kernels."""
    clean = mask_noncode(msl_source or "")
    uses_m41 = requires_metal41_nax(msl_source, metal_std=metal_std)
    uses_m4 = requires_metal4_mpp(msl_source, metal_std=metal_std)
    issues: list[dict[str, Any]] = []
    optimization_hints: list[dict[str, Any]] = []

    uncommented = mask_comments(msl_source or "")
    has_tensor_inc = bool(_METAL_TENSOR_INCLUDE_RE.search(uncommented))
    has_mpp_inc = bool(_MPP_INCLUDE_RE.search(uncommented))

    if _TENSOR_TYPE_RE.search(clean) and not has_tensor_inc and not has_mpp_inc:
        issues.append({
            "code": "MISSING_METAL_TENSOR_INCLUDE",
            "severity": "error",
            "message": "Kernel uses `tensor<...>`, `tensor_inline`, or `tensor_handle` without `#include <metal_tensor>`.",
            "fix": "Add `#include <metal_tensor>` at the top of the Metal source.",
        })

    if _MPP_MATMUL_RE.search(clean) and not has_mpp_inc:
        issues.append({
            "code": "MISSING_MPP_MATMUL2D_INCLUDE",
            "severity": "error",
            "message": "Kernel uses `matmul2d`, `matmul2d_descriptor`, or `cooperative_tensor` without `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>`.",
            "fix": "Add `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (and `#include <metal_tensor>` when binding tensor descriptors).",
        })

    if uses_m41 and _std_rank(metal_std) < (4, 1):
        issues.append({
            "code": "METAL41_STD_TOO_LOW",
            "severity": "error",
            "message": (
                f"Metal 4.1 NAX constructs (`layout::linear`, `reduce_rows`/`reduce_columns`, low-bit `fp4`/`fp8`/`int4b`) "
                f"require `-std=metal4.1` on macOS 27.3+ / Apple10 M5 (got {metal_std!r})."
            ),
            "fix": "Compile with `metal_std='metal4.1'` and target an Apple10 (M5) NAX device.",
        })
    elif uses_m4 and _std_rank(metal_std) < (3, 2):
        issues.append({
            "code": "METAL4_STD_TOO_LOW",
            "severity": "error",
            "message": f"Metal 4 / MPP constructs require at least `-std=metal3.2` or `-std=metal4.0` (got {metal_std!r}).",
            "fix": "Compile and reflect PSOs with `metal_std='metal3.2'` or `'metal4.0'` on an Apple9/Apple10 target.",
        })

    if chip is not None and (uses_m4 or uses_m41):
        try:
            chip_prof = resolve_chip_profile(chip)
        except ValueError:
            chip_prof = None
        if chip_prof is not None:
            if uses_m41 and chip_prof.gpu_family != "apple10":
                issues.append({
                    "code": "METAL41_NAX_REQUIRES_APPLE10",
                    "severity": "error",
                    "message": (
                        f"Kernel uses Metal 4.1 NAX-only constructs, which require `Apple10` (M5), "
                        f"but target chip {chip_prof.chip_id!r} is `{chip_prof.gpu_family}`."
                    ),
                    "fix": "Target an `Apple10` (M5) host or use portable Metal 4.0 `matmul2d` (`apple9`/`apple10`) / Metal 3.1 `simdgroup_matrix`.",
                })
            elif uses_m4 and chip_prof.gpu_family not in ("apple9", "apple10"):
                issues.append({
                    "code": "METAL4_UNSUPPORTED_ON_APPLE7_8",
                    "severity": "error",
                    "message": (
                        f"Kernel uses Metal 4 / MPP constructs, which require `Apple9` (M3/M4) or `Apple10` (M5), "
                        f"but target chip {chip_prof.chip_id!r} is `{chip_prof.gpu_family}`."
                    ),
                    "fix": "Use Metal 3.1 `simdgroup_matrix` (`mma_1024_plus` / `simd_sum`) on `Apple7`/`Apple8`.",
                })

    if _TG_COOP_TENSOR_RE.search(clean):
        issues.append({
            "code": "COOPERATIVE_TENSOR_THREADGROUP_STORAGE",
            "severity": "error",
            "message": "`cooperative_tensor` cannot be declared in `threadgroup` address space; it is a register-resident cooperative value.",
            "fix": "Declare `auto cT = op.get_destination_cooperative_tensor<...>()` in thread/register scope and store final results to `threadgroup` or `device` memory.",
        })

    exec_sg_counts = [int(m.group(1)) for m in _EXEC_SG_RE.finditer(clean)]
    if exec_sg_counts and isinstance(dispatch, dict):
        threads = dispatch.get("threads")
        if isinstance(threads, (list, tuple)) and threads and all(type(x) is int and x > 0 for x in threads):
            total_threads = 1
            for dim in threads:
                total_threads *= dim
            req_threads = max(exec_sg_counts) * 32
            if total_threads < req_threads:
                issues.append({
                    "code": "EXECUTION_SIMDGROUPS_UNDERLAUNCH",
                    "severity": "error",
                    "message": (
                        f"Kernel specifies `execution_simdgroups<{max(exec_sg_counts)}>` "
                        f"({req_threads} threads minimum) but dispatch `threads={list(threads)}` launches only {total_threads} threads/TG."
                    ),
                    "fix": f"Set threadgroup size >= {req_threads} (e.g. `[{req_threads}, 1, 1]`) or reduce `execution_simdgroups<N>`.",
                })

    if _SIMDGROUP_MATRIX_RE.search(clean) and _COOP_TENSOR_RE.search(clean):
        issues.append({
            "code": "MIXED_LEGACY_SIMDGROUP_MATRIX_AND_COOP_TENSOR",
            "severity": "warning",
            "message": "Kernel mixes legacy Metal 3 `simdgroup_matrix` and Metal 4 `cooperative_tensor` in the same translation unit.",
            "fix": "Prefer one tensor-core abstraction per kernel to avoid severe register pressure and NAX scheduling stalls.",
        })

    accum_types = _extract_dest_coop_accum_types(clean)
    has_fp16_accum = any(re.search(r"\b(?:half|float16_t)\b", a) for a in accum_types)
    has_i32_accum = any(re.search(r"\b(?:int32_t|int)\b", a) for a in accum_types) or bool(
        re.search(r"\bcooperative_tensor\s*<[^>;]*\b(?:int32_t|int)\s*>", clean)
    )
    uses_int8_matmul = bool(
        re.search(r"\bmatmul2d\b", clean)
        and (_INT8_TENSOR_RE.search(clean) or re.search(r"\bget_destination_cooperative_tensor\s*<\s*(?:int8_t|char)\b", clean))
    )
    if uses_int8_matmul and has_fp16_accum:
        issues.append({
            "code": "INT8_MATMUL2D_FP16_ACCUMULATOR_OVERFLOW",
            "severity": "warning",
            "message": "`INT8 x INT8` `matmul2d` accumulates into an `fp16` (`half`) cooperative tensor, which overflows `65504` on `K >= 16` tiles.",
            "fix": "Accumulate `int8_t` `matmul2d` tiles into an `int32_t` `cooperative_tensor` and fold per-group scales into `float4` via `fma`.",
        })
    if uses_int8_matmul and has_i32_accum:
        run_calls = len(re.findall(r"\.run\s*\(", clean))
        has_multi_tile_loop_or_array = bool(re.search(r"get_destination_cooperative_tensor[^;]*;", clean) and re.search(r"\bfor\s*\([^)]*<\s*2\b", clean))
        if run_calls == 1 and not has_multi_tile_loop_or_array:
            optimization_hints.append({
                "code": "INT8_MATMUL2D_DUAL_TILE_HINT",
                "message": (
                    "Single-tile `INT8 x INT8 -> INT32` `matmul2d` serializes scale folding after each `.run(...)`. "
                    "Consider dual-tile `i8_step2` overlap: issue two `.run(...)` calls back-to-back over the staged "
                    "`threadgroup int8_t` weight tile before folding `int32` quads into `float4` accumulators (`+15-21%` prefill on M5 Max)."
                ),
            })

    errors = [i for i in issues if i["severity"] == "error"]
    return {
        "ok": len(errors) == 0,
        "uses_metal4_mpp": uses_m4,
        "uses_metal41_nax": uses_m41,
        "requires_apple9_or_apple10": uses_m4,
        "requires_apple10_nax": uses_m41,
        "all_seams_safe": len(issues) == 0,
        "error_count": len(errors),
        "warning_count": len(issues) - len(errors),
        "issues": issues,
        "optimization_hints": optimization_hints,
    }


def host_supports_metal4(
    host: str | None,
    *,
    requires_m41_nax: bool = False,
    chip_map: dict[str, str] | None = None,
    identity_fn: Callable[[str | None], dict[str, Any]] | None = None,
) -> tuple[bool | None, str]:
    """Determine if `host` supports Metal 4.0 MPP (`Apple9/10`) or Metal 4.1 NAX (`Apple10`).

    Returns `(True, reason)`, `(False, reason)`, or `(None, 'unknown')` when
    offline metadata cannot determine the family without probing.
    """
    allowed_families = ("apple10",) if requires_m41_nax else ("apple9", "apple10")
    allowed_prefixes = ("m5",) if requires_m41_nax else ("m3", "m4", "m5")
    rejected_prefixes = ("m1", "m2", "m3", "m4") if requires_m41_nax else ("m1", "m2")

    norm_key = "local" if (host is None or not str(host).strip() or str(host).strip().lower() == "local") else str(host).strip().lower()
    cmap = chip_map if chip_map is not None else host_chip_map()
    mapped_chip = cmap.get(norm_key)
    if mapped_chip:
        base_chip = mapped_chip.split(":", 1)[0]
        prof = CHIP_PROFILES.get(base_chip)
        if prof is not None:
            fam = prof.gpu_family.lower()
            ok = fam in allowed_families
            return ok, f"chip_profile={prof.chip_id}({fam})"
        if base_chip.startswith(allowed_prefixes):
            return True, f"chip_hint={base_chip}"
        if base_chip.startswith(rejected_prefixes):
            return False, f"chip_hint={base_chip}"

    if identity_fn is not None:
        try:
            ident = identity_fn(None if norm_key == "local" else host)
            fams = [str(f).lower() for f in (ident.get("families") or [])]
            if fams:
                ok = any(af in fams for af in allowed_families)
                return ok, f"device_families={fams}"
            dev_name = str(ident.get("name") or "").lower()
            if any(tag in dev_name for tag in allowed_prefixes):
                return True, f"device_name={ident.get('name')}"
            if any(tag in dev_name for tag in rejected_prefixes):
                return False, f"device_name={ident.get('name')}"
        except Exception as exc:
            return None, f"probe_unavailable:{exc}"

    return None, "unmapped_host"


def filter_metal4_capable_hosts(
    hosts: list[str | None] | tuple[str | None, ...],
    *,
    requires_m4: bool,
    requires_m41_nax: bool = False,
    explicit_single_host: bool = False,
    chip_map: dict[str, str] | None = None,
    identity_fn: Callable[[str | None], dict[str, Any]] | None = None,
) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    """Filter or validate `hosts` when a kernel requires `Apple9/10` Metal 4.0 MPP or `Apple10` Metal 4.1 NAX."""
    normalized = tuple("local" if (h is None or not str(h).strip()) else str(h).strip() for h in hosts)
    if (not requires_m4 and not requires_m41_nax) or not normalized:
        return normalized, []

    capable: list[str] = []
    unknown: list[str] = []
    skipped: list[dict[str, str]] = []
    for h in normalized:
        ok, reason = host_supports_metal4(
            h, requires_m41_nax=requires_m41_nax, chip_map=chip_map, identity_fn=identity_fn
        )
        if ok is True:
            capable.append(h)
        elif ok is False:
            if explicit_single_host and len(normalized) == 1:
                req_desc = (
                    "Metal 4.1 NAX linear/low-bit cooperative_tensor (requires Apple10 M5 worker)"
                    if requires_m41_nax
                    else "Metal 4 / cooperative_tensor / MPP (requires Apple9 M3/M4 or Apple10 M5 worker)"
                )
                raise ValueError(f"Host {h!r} ({reason}) does not support {req_desc}")
            skipped.append({"host": h, "reason": reason})
        else:
            unknown.append(h)

    selected = tuple(capable + unknown)
    return selected, skipped
