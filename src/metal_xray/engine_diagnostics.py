"""Compiler-grounded AIR evidence for engine kernels, without executing them.

The string compiler API cannot resolve engine include trees, so this module
invokes the local Metal compiler on the frozen source file with explicit include
roots. Evidence is advisory static fact: it never claims measured occupancy,
speedup, or a correctness result.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .air_analyzer import parse_air_llvm_ir


_MAX_ERROR = 300


def _first_error(stderr: str) -> str:
    for line in stderr.splitlines():
        if "error:" in line:
            return line.strip()[:_MAX_ERROR]
    lines = stderr.strip().splitlines()
    return (lines[0] if lines else "Metal compiler failed")[:_MAX_ERROR]


def air_evidence(source_path: Any, *, include_dirs: list, function: str, metal_std: str,
                 timeout: int = 30) -> dict:
    """Compile one frozen file locally and parse the selected AIR entrypoint."""
    path = Path(source_path).resolve(strict=True)
    roots = [str(Path(root).resolve(strict=True)) for root in include_dirs]
    command = ["xcrun", "metal", f"-std={metal_std}", *(f"-I{root}" for root in roots),
               "-S", "-emit-llvm", "-o", "-", str(path)]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc)[:_MAX_ERROR]}
    if process.returncode != 0 or not process.stdout.strip():
        return {"ok": False, "error": _first_error(process.stderr)}
    try:
        air = parse_air_llvm_ir(process.stdout, function_name=function,
                                backend_tag="xcrun_metal_local", metal_std=metal_std,
                                original_msl=path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return {"ok": False, "error": str(exc)[:_MAX_ERROR]}
    if not air.available:
        return {"ok": False, "error": "; ".join(air.limitations)[:_MAX_ERROR]}
    return {"ok": True, "air": air}


def air_facts(evidence: dict) -> dict | None:
    """Concrete facts that decide whether a hypothesis direction applies."""
    if not evidence.get("ok"):
        return None
    air = evidence["air"]
    device = getattr(air, "device_barriers", 0) or 0
    return {"bank_conflicts": len(getattr(air, "bank_conflict_arrays", None) or []),
            "barriers_total": air.barriers_total,
            "barriers_in_loop": air.barriers_in_loop,
            "device_barriers": device,
            "threadgroup_barriers": max(0, air.barriers_total - device)}


def _bottleneck(air):
    """Training-aligned bottleneck tag and directive from compiler facts."""
    vectorized = air.loop_vec_coalesced_loads
    scalar = air.loop_scalar_coalesced_loads
    gather = air.loop_strided_or_gather_loads
    barriers = air.barriers_total
    device = getattr(air, "device_barriers", 0) or 0
    threadgroup = max(0, barriers - device)
    if not vectorized and (scalar or gather) and threadgroup:
        tag = "MEMORY_COALESCING_AND_SYNC"
        directive = ("Vectorize hot-loop loads/stores to the natural per-thread width (bfloat4 = 8B for "
                     "4 bfloat16; float4 = 16B for 4 float) with unrolling and reduce threadgroup "
                     "barriers using simd_sum.")
    elif not vectorized and (scalar or gather):
        tag = "MEMORY_COALESCING"
        directive = ("Vectorize hot-loop loads/stores to the natural per-thread width (bfloat4 = 8B for "
                     "4 bfloat16; float4 = 16B for 4 float) with unrolling; keep generic tails correct.")
    elif threadgroup:
        tag = "SYNCHRONIZATION"
        directive = ("Remove only provably redundant barriers; prefer simd_sum and keep lane "
                     "participation uniform.")
    elif device:
        tag = "DEVICE_SYNCHRONIZATION"
        directive = ("Preserve device-scope memory ordering; reduce only threadgroup synchronization "
                     "that is provably redundant.")
    elif air.est_live_regs_32b >= 48:
        tag = "REGISTER_PRESSURE"
        directive = ("Shorten live ranges and avoid oversized vector temporaries; keep exact "
                     "arithmetic order.")
    else:
        tag = "INSTRUCTION_MIX"
        directive = ("Simplify invariant indexing and unroll small constant loops without changing "
                     "launch geometry.")
    load_label = "scalar loads" if scalar else "coalesced loads"
    facts = "vec_coalesced=%d, %dB/iter %s, strided_or_gather=%d, barriers=%d, regs=%d" % (
        vectorized, air.loop_coalesced_bytes_per_iter, load_label, gather, barriers,
        air.est_live_regs_32b)
    return ["Bottleneck: %s (%s)" % (tag, facts), "Directive: " + directive]


def digest_lines(evidence: dict, *, limit: int = 9) -> list[str]:
    """Render bounded compiler facts; no invented register, occupancy or speedup claim."""
    if not evidence.get("ok"):
        return ["AIR unavailable: " + str(evidence.get("error", "unknown compiler failure"))[:_MAX_ERROR]]
    air = evidence["air"]
    conflicts = getattr(air, "bank_conflict_arrays", None) or []
    lines = [
        "AIR evidence: compiler-generated Metal IR; static counts only, not measured occupancy or speedup.",
        "Barriers: total=%s in_loop=%s device=%s" % (
            air.barriers_total, air.barriers_in_loop, air.device_barriers),
        "Live registers: est_32b=%s" % air.est_live_regs_32b,
        "Threadgroup bank conflicts: arrays=%d" % len(conflicts),
        "Loops: max_depth=%s vec_coalesced=%s scalar_coalesced=%s strided_or_gather=%s" % (
            air.max_loop_depth, air.loop_vec_coalesced_loads,
            air.loop_scalar_coalesced_loads, air.loop_strided_or_gather_loads),
        "Loop bytes/iter: uniform=%s coalesced=%s gather=%s stores=%s" % (
            air.loop_uniform_bytes_per_iter, air.loop_coalesced_bytes_per_iter,
            air.loop_gather_bytes_per_iter, air.loop_store_bytes_per_iter),
        "Loop ops: fp32=%s half_bf16=%s tg_loads=%s tg_stores=%s" % (
            air.loop_fp32_ops, air.loop_fp16_bf16_ops, air.loop_tg_loads, air.loop_tg_stores),
    ]
    lines.extend(_bottleneck(air))
    return lines[:limit]
