"""Metal 4 / MetalPerformancePrimitives (`MPP` / `cooperative_tensor` / NAX) seam auditor
and capability-aware worker routing (`Apple9/10` vs `Apple7/8`).
"""
from __future__ import annotations

import re
from typing import Any, Callable

from .chip_profiles import CHIP_PROFILES
from .hosts import host_chip_map
from .msl_source import mask_noncode

_METAL4_CONSTRUCT_RE = re.compile(
    r"\b(?:cooperative_tensor|matmul2d|matmul2d_descriptor|tensor_inline|tensor_handle|execution_simdgroups)\b"
)
_METAL_TENSOR_INCLUDE_RE = re.compile(r"#\s*include\s*<\s*metal_tensor\s*>")
_MPP_INCLUDE_RE = re.compile(r"#\s*include\s*<\s*MetalPerformancePrimitives/MetalPerformancePrimitives\.h\s*>")
_TENSOR_TYPE_RE = re.compile(r"\b(?:tensor_inline|tensor_handle)\b|(?:^|[^\w:])tensor\s*<")
_MPP_MATMUL_RE = re.compile(r"\b(?:matmul2d|matmul2d_descriptor|cooperative_tensor)\b")
_TG_COOP_TENSOR_RE = re.compile(r"\bthreadgroup\s+(?:[A-Za-z0-9_:]+\s+)*cooperative_tensor\s*<")
_EXEC_SG_RE = re.compile(r"\bexecution_simdgroups\s*<\s*(\d+)\s*>")
_SIMDGROUP_MATRIX_RE = re.compile(r"\bsimdgroup_matrix\s*<")
_COOP_TENSOR_RE = re.compile(r"\bcooperative_tensor\s*<")


def requires_metal4_mpp(msl_source: str, *, metal_std: str | None = None) -> bool:
    """Return True if `msl_source` (ignoring comments/strings) uses Metal 4 / MPP / tensor constructs."""
    if isinstance(metal_std, str) and metal_std.strip().lower().startswith("metal4"):
        return True
    clean = mask_noncode(msl_source or "")
    if _METAL_TENSOR_INCLUDE_RE.search(msl_source or "") or _MPP_INCLUDE_RE.search(msl_source or ""):
        return True
    return bool(_METAL4_CONSTRUCT_RE.search(clean))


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
) -> dict[str, Any]:
    """Static pre-compile lint for common LLM hallucinations on Metal 4 / MPP kernels."""
    clean = mask_noncode(msl_source or "")
    uses_m4 = requires_metal4_mpp(msl_source, metal_std=metal_std)
    issues: list[dict[str, Any]] = []

    has_tensor_inc = bool(_METAL_TENSOR_INCLUDE_RE.search(msl_source or ""))
    has_mpp_inc = bool(_MPP_INCLUDE_RE.search(msl_source or ""))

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

    if uses_m4 and _std_rank(metal_std) < (3, 2):
        issues.append({
            "code": "METAL4_STD_TOO_LOW",
            "severity": "error",
            "message": f"Metal 4 / MPP constructs require at least `-std=metal3.2` or `-std=metal4.0` (got {metal_std!r}).",
            "fix": "Compile and reflect PSOs with `metal_std='metal3.2'` or `'metal4.0'` on an Apple9/Apple10 target.",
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

    errors = [i for i in issues if i["severity"] == "error"]
    return {
        "ok": len(errors) == 0,
        "uses_metal4_mpp": uses_m4,
        "requires_apple9_or_apple10": uses_m4,
        "all_seams_safe": len(issues) == 0,
        "error_count": len(errors),
        "warning_count": len(issues) - len(errors),
        "issues": issues,
    }


def host_supports_metal4(
    host: str | None,
    *,
    chip_map: dict[str, str] | None = None,
    identity_fn: Callable[[str | None], dict[str, Any]] | None = None,
) -> tuple[bool | None, str]:
    """Determine if `host` supports Metal 4 / MPP (`Apple9` M3/M4 or `Apple10` M5).

    Returns `(True, reason)`, `(False, reason)`, or `(None, 'unknown')` when
    offline metadata cannot determine the family without probing.
    """
    norm_key = "local" if (host is None or not str(host).strip() or str(host).strip().lower() == "local") else str(host).strip().lower()
    cmap = chip_map if chip_map is not None else host_chip_map()
    mapped_chip = cmap.get(norm_key)
    if mapped_chip:
        base_chip = mapped_chip.split(":", 1)[0]
        prof = CHIP_PROFILES.get(base_chip)
        if prof is not None:
            fam = prof.gpu_family.lower()
            ok = fam in ("apple9", "apple10")
            return ok, f"chip_profile={prof.chip_id}({fam})"
        if base_chip.startswith(("m3", "m4", "m5")):
            return True, f"chip_hint={base_chip}"
        if base_chip.startswith(("m1", "m2")):
            return False, f"chip_hint={base_chip}"

    if identity_fn is not None:
        try:
            ident = identity_fn(None if norm_key == "local" else host)
            fams = [str(f).lower() for f in (ident.get("families") or [])]
            if fams:
                ok = ("apple9" in fams) or ("apple10" in fams)
                return ok, f"device_families={fams}"
            dev_name = str(ident.get("name") or "").lower()
            if any(tag in dev_name for tag in ("m3", "m4", "m5")):
                return True, f"device_name={ident.get('name')}"
            if any(tag in dev_name for tag in ("m1", "m2")):
                return False, f"device_name={ident.get('name')}"
        except Exception as exc:
            return None, f"probe_unavailable:{exc}"

    return None, "unmapped_host"


def filter_metal4_capable_hosts(
    hosts: list[str | None] | tuple[str | None, ...],
    *,
    requires_m4: bool,
    explicit_single_host: bool = False,
    chip_map: dict[str, str] | None = None,
    identity_fn: Callable[[str | None], dict[str, Any]] | None = None,
) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    """Filter or validate `hosts` when a kernel requires `Apple9/10` Metal 4 / MPP hardware."""
    normalized = tuple("local" if (h is None or not str(h).strip()) else str(h).strip() for h in hosts)
    if not requires_m4 or not normalized:
        return normalized, []

    capable: list[str] = []
    unknown: list[str] = []
    skipped: list[dict[str, str]] = []
    for h in normalized:
        ok, reason = host_supports_metal4(h, chip_map=chip_map, identity_fn=identity_fn)
        if ok is True:
            capable.append(h)
        elif ok is False:
            if explicit_single_host and len(normalized) == 1:
                raise ValueError(
                    f"Host {h!r} ({reason}) does not support Metal 4 / cooperative_tensor / MPP "
                    "(requires Apple9 M3/M4 or Apple10 M5 worker)"
                )
            skipped.append({"host": h, "reason": reason})
        else:
            unknown.append(h)

    # Prefer verified Apple9/10 hosts first, followed by unmapped hosts (never known-incapable Apple7/8 hosts).
    selected = tuple(capable + unknown)
    return selected, skipped
