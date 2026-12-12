"""Join `shader-profile.json` / `shader-intervals.xml` hotspots with AIR compiler forensics."""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
from typing import Any

from .air_analyzer import (
    AIRKernelProfile,
    compile_msl_to_air,
    normalize_defines,
    normalize_include_dirs,
    parse_air_llvm_ir,
    prepare_msl_for_analysis,
)
from .autotuner import reflect_pso_local
from .chip_profiles import resolve_chip_profile
from .engine_profile import parse_shader_intervals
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
    )
    return {k: d.get(k) for k in keys if d.get(k) not in (None, [], {}, 0, False) or k in (
        "function_name", "eligible_for_ranking", "static_tg_bytes", "est_live_regs_32b", "max_vec_load_bytes",
    )}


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


def _validate_kernel_row(raw: Any, index: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"trace kernels[{index}] must be a JSON object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"trace kernels[{index}] requires a non-empty string 'name'")

    def _num(key: str, default: float = 0.0) -> float:
        val = raw.get(key, default)
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0:
            raise ValueError(f"trace kernels[{index}] has invalid numeric field {key!r}")
        return float(val)

    samples_raw = raw.get("samples", 0)
    if isinstance(samples_raw, bool) or not isinstance(samples_raw, int) or samples_raw < 0:
        raise ValueError(f"trace kernels[{index}] has invalid integer field 'samples'")
    share = _num("share", 0.0)
    seconds = _num("seconds", 0.0)
    avg_us = _num("avg_us") if "avg_us" in raw and raw["avg_us"] is not None else (
        (seconds * 1e6 / samples_raw) if samples_raw > 0 else 0.0
    )
    if "avg_us" in raw and raw["avg_us"] is None:
        raise ValueError(f"trace kernels[{index}] has invalid numeric field 'avg_us'")
    return {
        "name": name.strip(),
        "share": share,
        "seconds": seconds,
        "samples": samples_raw,
        "avg_us": avg_us,
    }


def _load_trace_kernels(
    trace_path: str | Path,
    *,
    pid: int | None = None,
    start_after: float | None = None,
    end_before: float | None = None,
) -> dict[str, Any]:
    path = Path(trace_path).expanduser().resolve(strict=True)
    if path.suffix.lower() == ".xml":
        return parse_shader_intervals(
            path.read_text(encoding="utf-8"),
            pid=pid,
            start_after=start_after,
            end_before=end_before,
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("kernels"), list):
        raise ValueError(f"trace file must be shader-profile.json or shader-intervals.xml: {trace_path}")
    return data


def analyze_trace_hotspots(
    trace_path: str | Path,
    source_dirs: Sequence[str | Path],
    *,
    top: int = 8,
    min_share: float = 0.0,
    chip_id: str = "m5_max_40c",
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    function_constants: dict[int, bool | int | float] | None = None,
    reflect_pso: bool = False,
    allow_remote: bool = False,
    pid: int | None = None,
    start_after: float | None = None,
    end_before: float | None = None,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Resolve top-N hottest kernels from a trace to `.metal` files and run AIR forensics on each."""
    if type(top) is not int or top < 1 or top > 100:
        raise ValueError("top must be an integer in [1, 100]")
    if isinstance(min_share, bool) or not isinstance(min_share, (int, float)) or not (0.0 <= float(min_share) <= 1.0):
        raise ValueError("min_share must be in [0.0, 1.0]")
    trace = _load_trace_kernels(trace_path, pid=pid, start_after=start_after, end_before=end_before)
    validated_kernels = [_validate_kernel_row(k, idx) for idx, k in enumerate(trace.get("kernels", []))]
    chip = resolve_chip_profile(chip_id)
    inc = normalize_include_dirs(include_dirs)
    defs = normalize_defines(defines)
    fc = dict(function_constants or {})
    symbol_index = index_metal_sources(source_dirs)

    selected = [k for k in validated_kernels if k["share"] >= float(min_share)][:top]

    # Cache compiled AIR per source file so multiple hotspots from one .metal compile once!
    file_cache: dict[Path, tuple[str | None, str | None, str, str | None]] = {}
    entries: list[dict[str, Any]] = []
    analyzed_count = 0
    unmatched_count = 0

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
        if src_path is None:
            row["status"] = "source_not_found"
            unmatched_count += 1
            entries.append(row)
            continue

        if src_path not in file_cache:
            raw_code = src_path.read_text(encoding="utf-8")
            eff_code: str | None = raw_code
            prep_err: str | None = None
            if inc or defs or fc:
                eff_code, _, prep_err = prepare_msl_for_analysis(
                    raw_code,
                    metal_std=chip.metal_std,
                    include_dirs=inc,
                    defines=defs,
                    function_constants=fc,
                    allow_remote=allow_remote,
                )
            if eff_code is None:
                file_cache[src_path] = (None, None, "compile_failed", prep_err)
            else:
                ir_txt, backend, err = compile_msl_to_air(
                    eff_code, metal_std=chip.metal_std, allow_remote=allow_remote,
                )
                file_cache[src_path] = (eff_code, ir_txt, backend, err)

        eff_code, ir_txt, backend, err = file_cache[src_path]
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
        except ValueError as exc:
            row["status"] = "parse_failed"
            row["error"] = str(exc)
            entries.append(row)
            continue

        if reflect_pso and eff_code is not None:
            pso = reflect_pso_local(
                eff_code,
                [{"label": "default", "threads": [128, 1, 1]}],
                function_name=air.function_name,
            )
            pso_rows = pso.get("results") or []
            if pso.get("ok") and pso_rows and pso_rows[0].get("ok"):
                air.pso_max_threads_per_tg = int(pso_rows[0]["pso_max_threads_per_tg"])
                air.pso_static_tg_bytes = int(pso_rows[0]["pso_static_tg_bytes"])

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
        "indexed_symbols": len(symbol_index),
        "analyzed_count": analyzed_count,
        "unmatched_count": unmatched_count,
        "hotspots": entries,
    }
