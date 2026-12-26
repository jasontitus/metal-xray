"""Zero-Xcode Metal compute dispatch profiler (`libmetal_dispatch_prof.dylib`).

Compiles `native/metal_dispatch_prof.mm` with CommandLineTools `clang++` (no
Xcode or `xctrace` required), injects it via `DYLD_INSERT_LIBRARIES`, captures
per-kernel hardware `GPUEndTime - GPUStartTime` and pipeline metadata, and
renders chip-aware JSON + Markdown reports.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
from typing import Any

from .chip_profiles import ChipProfile, PSO_THREAD_CAP_ADVICE, pso_thread_cap_flag, resolve_chip_profile
from .reporting import _render_table, short_kernel_name, tg_occupancy_tier

SCHEMA_VERSION = "metal_xray.dispatch_profile.v1"
HERE = Path(__file__).resolve().parent
DISPATCH_PROF_SRC = HERE / "native" / "metal_dispatch_prof.mm"

_COMPILE_FLAGS: tuple[str, ...] = (
    "-O2",
    "-std=c++17",
    "-fobjc-arc",
    "-shared",
    "-framework",
    "Foundation",
    "-framework",
    "Metal",
)


def default_cache_dir() -> Path:
    env_dir = os.environ.get("METAL_XRAY_CACHE_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser() / "dispatch-prof"
    return Path.home() / ".cache" / "metal-xray" / "dispatch-prof"


def _probe_cmd_stdout(cmd: list[str], *, timeout: float = 10.0) -> str:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except OSError:
        pass
    return ""


def resolve_clang_toolchain() -> dict[str, str]:
    """Resolve CommandLineTools `clang++`, SDK identity, and host arch without requiring Xcode."""
    compiler = _probe_cmd_stdout(["/usr/bin/xcrun", "--find", "clang++"])
    if not compiler:
        compiler = shutil.which("clang++") or "/usr/bin/clang++"
    sdk_path = _probe_cmd_stdout(["/usr/bin/xcrun", "--show-sdk-path"])
    sdk_build = _probe_cmd_stdout(["/usr/bin/xcrun", "--show-sdk-build-version"])
    sdk_version = _probe_cmd_stdout(["/usr/bin/xcrun", "--show-sdk-version"])
    compiler_version = _probe_cmd_stdout([compiler, "--version"]).splitlines()
    return {
        "compiler": compiler,
        "compiler_version": compiler_version[0].strip() if compiler_version else "",
        "sdk_path": sdk_path,
        "sdk_build": sdk_build,
        "sdk_version": sdk_version,
        "arch": platform.machine() or "arm64",
    }


def compute_dylib_cache_key(
    source_bytes: bytes,
    *,
    sdk_id: str,
    arch: str,
    compiler_version: str = "",
    flags: tuple[str, ...] = _COMPILE_FLAGS,
) -> str:
    """Compute a deterministic SHA-256 cache key for the compiled profiler dylib."""
    payload = {
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "sdk_id": sdk_id,
        "arch": arch,
        "compiler_version": compiler_version,
        "flags": list(flags),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def build_dispatch_profiler_dylib(
    *,
    cache_dir: Path | None = None,
    src_path: Path | None = None,
    force_rebuild: bool = False,
) -> Path:
    """Compile `metal_dispatch_prof.mm` into a cached `.dylib` using CommandLineTools `clang++`."""
    if platform.system() != "Darwin":
        raise OSError("metal-xray dispatch-profile requires macOS (Darwin)")
    source_file = Path(src_path) if src_path is not None else DISPATCH_PROF_SRC
    if not source_file.is_file():
        raise FileNotFoundError(f"Dispatch profiler source not found: {source_file}")

    source_bytes = source_file.read_bytes()
    tc = resolve_clang_toolchain()
    sdk_id = "|".join(filter(None, (tc["sdk_build"], tc["sdk_version"], tc["sdk_path"]))) or "default-sdk"
    key = compute_dylib_cache_key(
        source_bytes,
        sdk_id=sdk_id,
        arch=tc["arch"],
        compiler_version=tc["compiler_version"],
    )

    out_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"libmetal_dispatch_prof-{key[:16]}.dylib"
    if target.is_file() and not force_rebuild:
        return target

    cmd = [tc["compiler"], *_COMPILE_FLAGS]
    if tc["sdk_path"]:
        cmd.extend(["-isysroot", tc["sdk_path"]])

    fd, tmp_name = tempfile.mkstemp(prefix=".libmetal_dispatch_prof-", suffix=".dylib", dir=str(out_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd.extend([str(source_file), "-o", str(tmp_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr
            )
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def describe_sram_occupancy(static_tg_bytes: int, chip: ChipProfile) -> str:
    """Return a chip-aware SRAM occupancy note for Apple7/8 fixed pool vs Apple9/10 Dynamic Caching."""
    max_tg_bytes = int(chip.max_tg_mem_kb * 1024)
    if static_tg_bytes <= 0:
        if chip.has_dynamic_caching:
            pool_kb = int(chip.sram_pool_per_core_kb)
            return f"0 B static TG SRAM (full {pool_kb} KiB Dynamic Caching pool free for registers + L1)"
        return f"0 B static TG SRAM (no static SRAM cap on {chip.gpu_family.upper()} 32 KiB fixed pool)"

    if static_tg_bytes > max_tg_bytes:
        return (
            f"{static_tg_bytes:,} B exceeds {int(chip.max_tg_mem_kb)} KiB Metal threadgroup limit "
            f"on {chip.display_name}"
        )

    if chip.has_dynamic_caching:
        pool_bytes = max(1.0, chip.sram_pool_per_core_kb * 1024.0)
        pool_kb = int(chip.sram_pool_per_core_kb)
        pct = 100.0 * float(static_tg_bytes) / pool_bytes
        if static_tg_bytes > 16384:
            return (
                f"{static_tg_bytes:,} B ({pct:.0f}% of {pool_kb} KiB Dynamic Caching pool/TG): "
                "heavy SRAM pressure; shrinks shared register/L1 residency"
            )
        if static_tg_bytes > 8192:
            return (
                f"{static_tg_bytes:,} B ({pct:.0f}% of {pool_kb} KiB Dynamic Caching pool/TG): "
                "shares SRAM with registers & L1; consider simd_shuffle/register tiling if L1-bound"
            )
        return (
            f"{static_tg_bytes:,} B ({pct:.0f}% of {pool_kb} KiB Dynamic Caching pool/TG): "
            "low SRAM pressure on unified Dynamic Caching pool"
        )

    # Apple7 / Apple8 fixed 32 KiB dedicated threadgroup SRAM pool
    if static_tg_bytes <= 8192:
        return f"{static_tg_bytes:,} B (<= 8 KiB: up to 4 TGs/core on {chip.gpu_family.upper()} 32 KiB fixed pool)"
    if static_tg_bytes <= 8320:
        over = static_tg_bytes - 8192
        return (
            f"{static_tg_bytes:,} B (+{over} B over 8 KiB cliff: drops 4 -> 3 TGs/core "
            f"on {chip.gpu_family.upper()} 32 KiB fixed pool)"
        )
    if static_tg_bytes <= 10922:
        return f"{static_tg_bytes:,} B (<= 10.6 KiB: up to 3 TGs/core on {chip.gpu_family.upper()} 32 KiB fixed pool)"
    if static_tg_bytes <= 16384:
        return f"{static_tg_bytes:,} B (<= 16 KiB: up to 2 TGs/core on {chip.gpu_family.upper()} 32 KiB fixed pool)"
    return (
        f"{static_tg_bytes:,} B (> 16 KiB: 1 TG/core occupancy cliff on {chip.gpu_family.upper()} "
        "32 KiB fixed pool; trim <= 16 KiB for >= 2 TGs/core)"
    )


def _infer_chip_from_device_name(device_name: str) -> ChipProfile | None:
    lower = device_name.strip().lower()
    if not lower:
        return None
    for token, profile_id in (
        ("m5 ultra", "m5_ultra_80c"),
        ("m5 max", "m5_max_40c"),
        ("m5 pro", "m5_pro_20c"),
        ("m5", "m5_10c"),
        ("m4 ultra", "m4_ultra_80c"),
        ("m4 max", "m4_max_40c"),
        ("m4 pro", "m4_pro_16c"),
        ("m4", "m4_10c"),
        ("m3 ultra", "m3_ultra_80c"),
        ("m3 max", "m3_max_40c"),
        ("m3 pro", "m3_pro_18c"),
        ("m3", "m3_10c"),
        ("m2 ultra", "m2_ultra_76c"),
        ("m2 max", "m2_max_38c"),
        ("m2 pro", "m2_pro_19c"),
        ("m2", "m2_10c"),
        ("m1 ultra", "m1_ultra_64c"),
        ("m1 max", "m1_max_32c"),
        ("m1 pro", "m1_pro_16c"),
        ("m1", "m1_mini_8c"),
    ):
        if token in lower:
            try:
                return resolve_chip_profile(profile_id)
            except ValueError:
                return None
    return None


def _resolve_chip(chip: str | ChipProfile | None, device_name: str = "") -> ChipProfile:
    if isinstance(chip, ChipProfile):
        return chip
    if isinstance(chip, str) and chip.strip():
        return resolve_chip_profile(chip)
    inferred = _infer_chip_from_device_name(device_name)
    if inferred is not None:
        return inferred
    return resolve_chip_profile("local")


def _coerce_dim3(val: Any) -> list[int]:
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return [int(val[0]), int(val[1]), int(val[2])]
    return [0, 0, 0]


def parse_dispatch_report(
    raw: dict[str, Any] | str | Path,
    *,
    chip: str | ChipProfile | None = None,
    per_op: bool = False,
    command: list[str] | None = None,
    raw_path: str | None = None,
) -> dict[str, Any]:
    """Parse raw JSON emitted by `libmetal_dispatch_prof.dylib` into an enriched report dict."""
    if isinstance(raw, Path):
        data = json.loads(raw.read_text(encoding="utf-8"))
    elif isinstance(raw, str):
        p = Path(raw)
        if "\n" not in raw and not raw.lstrip().startswith("{") and p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            data = json.loads(raw)
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ValueError(f"Unsupported raw dispatch report type: {type(raw).__name__}")

    device_name = str(data.get("device_name") or "")
    chip_prof = _resolve_chip(chip, device_name=device_name)
    device = _infer_chip_from_device_name(device_name)
    family_matches = device is None or device.gpu_family == chip_prof.gpu_family

    total_gpu_ms = float(data.get("total_gpu_ms") or 0.0)
    total_dispatches = int(data.get("total_dispatches", data.get("dispatch_count", 0)) or 0)
    total_cbs = int(data.get("total_command_buffers", data.get("cb_count", 0)) or 0)
    timed_cbs = int(data.get("timed_command_buffers", total_cbs) or 0)
    skipped_cbs = int(data.get("skipped_command_buffers", 0) or 0)

    raw_kernels = data.get("kernels") or []
    enriched: list[dict[str, Any]] = []
    total_exact_calls = 0
    total_kernel_calls = 0

    for item in raw_kernels:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "<unnamed>")
        gpu_ms = float(item.get("gpu_ms", item.get("cb_weighted_gpu_ms", 0.0)) or 0.0)
        calls = int(item.get("calls") or 0)
        exact_cb_calls = int(item.get("exact_cb_calls") or 0)
        # An indirect dispatch makes the aggregate group count unknowable at encode time.
        total_tgs = int(item["total_tgs"]) if item.get("total_tgs") is not None else None
        static_tg_bytes = int(item["static_tg_bytes"]) if item.get("static_tg_bytes") is not None else None
        max_threads_per_tg = int(item.get("max_threads_per_tg") or 0)
        simd_width = int(item.get("simd_width") or 0)
        sample_grid = _coerce_dim3(item.get("sample_grid"))
        sample_tg = _coerce_dim3(item.get("sample_tg"))

        if not 0 <= exact_cb_calls <= calls:
            raise ValueError("exact_cb_calls must be between zero and calls")
        total_exact_calls += exact_cb_calls
        total_kernel_calls += calls

        share_pct = (100.0 * gpu_ms / total_gpu_ms) if total_gpu_ms > 0.0 else 0.0
        avg_us = (gpu_ms * 1000.0 / calls) if calls > 0 else 0.0
        avg_tgs = total_tgs / calls if total_tgs is not None and calls > 0 else None

        sram_known = static_tg_bytes is not None and not item.get("mixed_pso")
        sram_tier = tg_occupancy_tier(static_tg_bytes, chip=chip_prof) if sram_known else None
        sram_note = describe_sram_occupancy(static_tg_bytes, chip_prof) if sram_known else None
        low_grid_warning = avg_tgs is not None and 0 < avg_tgs < chip_prof.gpu_cores and share_pct >= 2.0

        enriched.append(
            {
                "name": name,
                "gpu_ms": round(gpu_ms, 6),
                "share_pct": round(share_pct, 3),
                "avg_us": round(avg_us, 3),
                "calls": calls,
                "exact_cb_calls": exact_cb_calls,
                "total_tgs": total_tgs,
                "avg_tgs_per_call": round(avg_tgs, 2) if avg_tgs is not None else None,
                "static_tg_bytes": static_tg_bytes,
                "max_threads_per_tg": max_threads_per_tg,
                "pso_thread_cap": (pso_thread_cap_flag(max_threads_per_tg, chip_prof)
                                   if family_matches and not item.get("mixed_pso") else None),
                **{key: True for key in ("mixed_pso", "mixed_geometry") if item.get(key) is True},
                "simd_width": simd_width,
                "sample_grid": sample_grid,
                "sample_tg": sample_tg,
                "tg_occupancy_tier": sram_tier,
                "sram_note": sram_note,
                "low_grid_warning": low_grid_warning,
            }
        )

    enriched.sort(key=lambda k: (-k["gpu_ms"], -k["calls"], k["name"]))

    exact_ratio = (float(total_exact_calls) / total_kernel_calls) if total_kernel_calls > 0 else 0.0
    if total_kernel_calls > 0 and total_exact_calls == total_kernel_calls:
        attribution_mode = "exact_per_op"
    elif total_exact_calls > 0:
        attribution_mode = "mixed_cb_weighted"
    else:
        attribution_mode = "cb_weighted"

    sram_summary_notes: list[str] = []
    if not family_matches:
        sram_summary_notes.append("DEVICE_MISMATCH — requested chip family differs from the recorded device. "
                                  "Thread-cap advice withheld.")
    if chip_prof.has_dynamic_caching:
        sram_summary_notes.append(
            f"{chip_prof.display_name} ({chip_prof.gpu_family.upper()}) uses Dynamic Caching "
            f"({int(chip_prof.sram_pool_per_core_kb)} KiB unified SRAM pool/core shared across "
            "registers, L1 cache, and threadgroup memory)."
        )
    else:
        sram_summary_notes.append(
            f"{chip_prof.display_name} ({chip_prof.gpu_family.upper()}) uses a fixed "
            f"{int(chip_prof.max_tg_mem_kb)} KiB dedicated threadgroup SRAM pool/core "
            "(<= 8 KiB = 4 TGs/core, <= 10.6 KiB = 3 TGs/core, <= 16 KiB = 2 TGs/core, > 16 KiB = 1 TG/core)."
        )

    for k in enriched[:10]:
        if k["sram_note"] and k["static_tg_bytes"] > 8192:
            sram_summary_notes.append(
                f"`{short_kernel_name(k['name'], 48)}` ({k['share_pct']:.1f}% GPU): {k['sram_note']}"
            )
        if k["low_grid_warning"]:
            sram_summary_notes.append(
                f"`{short_kernel_name(k['name'], 48)}` ({k['share_pct']:.1f}% GPU): "
                f"avg {k['avg_tgs_per_call']:.1f} TGs/dispatch < {chip_prof.gpu_cores} GPU cores "
                "(under-fills GPU cores)"
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "profiler": "dyld_dispatch_swizzle",
        "per_op": bool(per_op),
        "attribution_mode": attribution_mode,
        "exact_dispatch_ratio": round(exact_ratio, 4),
        "command": list(command) if command else None,
        "raw_path": raw_path,
        "device_name": device_name,
        "gpu_processes": int(data.get("gpu_processes") or 1),
        "chip": {
            "chip_id": chip_prof.chip_id,
            "display_name": chip_prof.display_name,
            "gpu_family": chip_prof.gpu_family,
            "gpu_cores": chip_prof.gpu_cores,
            "has_dynamic_caching": chip_prof.has_dynamic_caching,
            "max_tg_mem_kb": chip_prof.max_tg_mem_kb,
            "sram_pool_per_core_kb": chip_prof.sram_pool_per_core_kb,
        },
        "total_gpu_ms": round(total_gpu_ms, 6),
        "total_dispatches": total_dispatches,
        "total_command_buffers": total_cbs,
        "timed_command_buffers": timed_cbs,
        "skipped_command_buffers": skipped_cbs,
        "kernel_count": len(enriched),
        "sram_summary_notes": sram_summary_notes,
        "kernels": enriched,
    }


def _fmt_dim3(dims: list[int]) -> str:
    return f"{dims[0]}x{dims[1]}x{dims[2]}"


def render_dispatch_markdown(report: dict[str, Any], *, top_n: int = 25) -> str:
    """Render an enriched dispatch profile report as a Markdown document."""
    chip = report.get("chip") or {}
    chip_name = chip.get("display_name") or chip.get("chip_id") or "Unknown"
    gpu_family = str(chip.get("gpu_family") or "").upper()
    dyn = bool(chip.get("has_dynamic_caching"))
    sram_mode = (
        f"Dynamic Caching ({int(chip.get('sram_pool_per_core_kb', 64))} KiB unified pool/core)"
        if dyn
        else f"Fixed {int(chip.get('max_tg_mem_kb', 32))} KiB TG SRAM/core"
    )

    lines: list[str] = [
        "# Metal X-Ray Dispatch Profile (Zero-Xcode)",
        "",
        f"- **Target Chip**: {chip_name} (`{gpu_family}`, {chip.get('gpu_cores', '?')} cores, {sram_mode})",
    ]
    if report.get("device_name"):
        lines.append(f"- **Metal Device**: `{report['device_name']}`")
    lines.extend(
        [
            f"- **Total GPU Time**: `{report.get('total_gpu_ms', 0.0):.3f} ms` across "
            f"`{report.get('total_dispatches', 0):,}` dispatches "
            f"(`{report.get('timed_command_buffers', 0):,}` timed / "
            f"`{report.get('total_command_buffers', 0):,}` total CBs; "
            f"`{report.get('skipped_command_buffers', 0):,}` skipped invalid timestamps)",
            f"- **Attribution Mode**: `{report.get('attribution_mode', 'cb_weighted')}` "
            f"(per-op=`{bool(report.get('per_op'))}`, exact CB ratio=`{report.get('exact_dispatch_ratio', 0.0):.1%}`)",
        ]
    )
    if report.get("gpu_processes", 1) > 1:
        lines.append(f"- **Processes**: the work of {report['gpu_processes']} GPU processes is added up")
    if report.get("incomplete"):
        lines.append(f"- **Incomplete**: {report['incomplete']}")
    if report.get("command"):
        lines.append(f"- **Command**: `{' '.join(report['command'])}`")
    lines.append("")

    kernels = list(report.get("kernels") or [])
    if not kernels:
        lines.append("_No Metal compute dispatches were recorded._")
        return "\n".join(lines) + "\n"

    headers = [
        "#",
        "Kernel",
        "GPU (ms)",
        "Share",
        "Calls",
        "Avg (us)",
        "Avg TGs",
        "Sample Grid",
        "Sample TG",
        "Static TG SRAM",
        "Max Thr/TG",
    ]
    rows: list[list[str]] = []
    for idx, k in enumerate(kernels[:top_n], start=1):
        rows.append(
            [
                str(idx),
                f"`{short_kernel_name(k['name'], 48)}`",
                f"{k['gpu_ms']:.3f}",
                f"{k['share_pct']:.1f}%",
                f"{k['calls']:,}",
                f"{k['avg_us']:.1f}",
                f"{k['avg_tgs_per_call']:.1f}" if k.get("avg_tgs_per_call") is not None else "unknown",
                _fmt_dim3(k["sample_grid"]) if any(k.get("sample_grid") or []) else "unknown",
                _fmt_dim3(k.get("sample_tg") or [0, 0, 0]),
                "mixed" if k.get("mixed_pso") else str(k.get("tg_occupancy_tier") or "unknown"),
                "mixed" if k.get("mixed_pso") else str(k.get("max_threads_per_tg") or 0),
            ]
        )

    lines.append(f"## Top Kernels (showing {min(len(kernels), top_n)} of {len(kernels)})")
    lines.append("")
    lines.append(_render_table(headers, rows, markdown=True))
    lines.append("")

    notes = list(report.get("sram_summary_notes") or [])
    capped = [k for k in kernels[:top_n] if k.get("pso_thread_cap")]
    if capped:
        notes.extend(f"`{short_kernel_name(k['name'], 48)}` {k['pso_thread_cap']}" for k in capped)
        notes.append(PSO_THREAD_CAP_ADVICE)
    if notes:
        lines.append("## Chip-Aware SRAM & Occupancy Notes")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")

    if report.get("attribution_mode") != "exact_per_op":
        lines.append(
            "> Some dispatches lack individual timings. Time for shared command buffers was divided evenly. "
            "For MLX, `--per-op` sets `MLX_MAX_OPS_PER_BUFFER=1`. Check the observed exact CB ratio."
        )
        lines.append("")

    return "\n".join(lines)


def _merge_process_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Add up the raw reports of the processes that dispatched work; a launcher's empty one adds nothing."""
    active = [report for report in reports if report.get("total_dispatches")]
    if len(active) < 2:
        return (active or reports)[0]
    merged = {**active[0], "gpu_processes": len(active)}
    for key in ("total_gpu_ms", "total_dispatches", "total_command_buffers", "timed_command_buffers",
                "skipped_command_buffers"):
        merged[key] = sum(report.get(key) or 0 for report in active)
    kernels: dict[str, dict[str, Any]] = {}
    for item in (item for report in active for item in report.get("kernels") or []):
        known = kernels.get(item["name"])
        if known is None:
            kernels[item["name"]] = dict(item)
            continue
        pso_keys, geometry_keys = ("static_tg_bytes", "max_threads_per_tg", "simd_width"), ("sample_grid", "sample_tg")
        for flag, keys in (("mixed_pso", pso_keys), ("mixed_geometry", geometry_keys)):
            known[flag] = bool(known.get(flag) or item.get(flag) or any(known.get(k) != item.get(k) for k in keys))
        for key in ("gpu_ms", "calls", "exact_cb_calls"):
            known[key] += item[key]
        groups = (known["total_tgs"], item["total_tgs"])
        known["total_tgs"] = None if None in groups else sum(groups)
    merged["kernels"] = list(kernels.values())
    return merged


def run_dispatch_profile(
    command: list[str],
    *,
    per_op: bool = False,
    chip: str | ChipProfile | None = None,
    cache_dir: Path | None = None,
    keep_raw: bool = False,
    raw_out_path: Path | None = None,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
    timeout: float | None = None,
    force_rebuild: bool = False,
) -> tuple[dict[str, Any], int]:
    """Compile the profiler dylib, run `command` under `DYLD_INSERT_LIBRARIES`, and return `(report, exit_code)`."""
    if not command:
        raise ValueError("No target command specified for dispatch-profile")

    dylib = build_dispatch_profiler_dylib(cache_dir=cache_dir, force_rebuild=force_rebuild)

    cleanup_raw = False
    if raw_out_path is not None:
        out_path = Path(raw_out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        fd, tmp_json = tempfile.mkstemp(prefix="metal-xray-dispatch-", suffix=".json")
        os.close(fd)
        out_path = Path(tmp_json)
        out_path.unlink(missing_ok=True)
        cleanup_raw = not keep_raw

    run_env = dict(os.environ if env is None else env)
    existing_dyld = run_env.get("DYLD_INSERT_LIBRARIES", "").strip()
    run_env["DYLD_INSERT_LIBRARIES"] = f"{dylib}:{existing_dyld}" if existing_dyld else str(dylib)
    run_env.setdefault("METAL_XRAY_DISPATCH_ACTIVE", "1")
    if per_op:
        run_env["MLX_MAX_OPS_PER_BUFFER"] = "1"

    try:
        # Every process that the command starts inherits the profiler and writes its own report.
        with tempfile.TemporaryDirectory(prefix="metal-xray-dispatch-") as directory:
            run_env["METAL_XRAY_DISPATCH_OUT"] = str(Path(directory) / "dispatch.json")
            proc = subprocess.run(
                command,
                env=run_env,
                cwd=str(cwd) if cwd is not None else None,
                timeout=timeout,
                check=False,
            )
            reports = [json.loads(path.read_text(encoding="utf-8"))
                       for path in sorted(Path(directory).iterdir())
                       if re.fullmatch(r"dispatch\.json\.\d+", path.name)]
        # A process writes its report when it exits. How the children ended is not known here, only the command itself.
        killed = (f"The command was ended by signal {-proc.returncode}, so it wrote no report of its own dispatches."
                  if proc.returncode < 0 else "")
        if reports:
            out_path.write_text(json.dumps(_merge_process_reports(reports)), encoding="utf-8")
        else:
            raise FileNotFoundError(
                "Dispatch profiler did not produce output JSON "
                f"(target exit code {proc.returncode}). " + (f"{killed} " if killed else "") +
                "If invoking a SIP-protected binary like /usr/bin/python3, use a non-SIP binary "
                "(e.g., Homebrew/uv/conda python) so macOS honors DYLD_INSERT_LIBRARIES."
            )
        report = parse_dispatch_report(
            out_path,
            chip=chip,
            per_op=per_op,
            command=command,
            raw_path=str(out_path) if (keep_raw or raw_out_path is not None) else None,
        )
        report["exit_code"] = int(proc.returncode)
        if killed:
            report["incomplete"] = killed
        return report, int(proc.returncode)
    finally:
        if cleanup_raw:
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass
