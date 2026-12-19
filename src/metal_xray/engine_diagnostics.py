"""Compiler-grounded AIR evidence for engine kernels, without executing them.

The string compiler API cannot resolve engine include trees, so this module
invokes the local Metal compiler on the frozen source file with explicit include
roots. Evidence is advisory static fact: it never claims measured occupancy,
speedup, or a correctness result.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .air_analyzer import local_xcrun_env, parse_air_llvm_ir
from .chip_profiles import pso_thread_cap_flag, resolve_chip_profile


_MAX_ERROR = 300
_DEFINE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:=[A-Za-z0-9_./+-]+)?$")
_MAX_HELPER_SIG = 120
_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
    re.S,
)
_PRIORITY_HELPER_RE = re.compile(
    r"Loader|Half|Block|Tile|MMA|Dequant|Pack|Unpack|use_|gemm_loop",
    re.IGNORECASE,
)
_STRUCT_DECL_RE = re.compile(r"^(?:struct|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_FUNC_QUAL_RE = re.compile(r"\b(?:static\s+inline|inline|METAL_FUNC)\b")
_ATTR_RE = re.compile(r"\[\[.*?\]\]|__attribute__\s*\(\(.*?\)\)")
_PP_DIRECTIVE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)")


def _strip_comments_preserving_splices(source: str) -> str:
    joined = re.sub(r"\\\r?\n", "", source)
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("//"):
            return ""
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        return tok
    return _COMMENT_OR_STRING_RE.sub(_repl, joined)


def _strip_leading_template(header: str) -> str:
    text = header.lstrip()
    while text.startswith("template"):
        rest = text[len("template"):].lstrip()
        if not rest.startswith("<"):
            break
        angle = 0
        paren = 0
        end = -1
        for i, ch in enumerate(rest):
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif paren == 0:
                if ch == "<":
                    angle += 1
                elif ch == ">":
                    angle -= 1
                    if angle == 0:
                        end = i + 1
                        break
        if end < 0:
            break
        text = rest[end:].lstrip()
    return text


def _extract_top_level_headers(cleaned: str) -> list[str]:
    headers: list[str] = []
    brace_stack: list[str] = []
    paren_depth = 0
    buf: list[str] = []
    pp_stack: list[tuple[list[str], int, list[str]]] = []
    at_line_start = True
    i = 0
    n = len(cleaned)
    while i < n:
        if at_line_start:
            j = i
            while j < n and cleaned[j] in (" ", "\t", "\r"):
                j += 1
            if j < n and cleaned[j] == "#":
                end = cleaned.find("\n", j)
                if end == -1:
                    end = n
                dm = _PP_DIRECTIVE_RE.match(cleaned[j + 1 : end])
                if dm:
                    kw = dm.group(1)
                    if kw in ("if", "ifdef", "ifndef"):
                        pp_stack.append((list(brace_stack), paren_depth, list(buf)))
                    elif kw in ("elif", "elifdef", "elifndef", "else"):
                        if pp_stack:
                            saved_braces, saved_paren, saved_buf = pp_stack[-1]
                            brace_stack = list(saved_braces)
                            paren_depth = saved_paren
                            buf = list(saved_buf)
                    elif kw == "endif":
                        if pp_stack:
                            pp_stack.pop()
                if "other" not in brace_stack and buf:
                    buf.append("\n")
                i = end + 1 if end < n else n
                at_line_start = True
                continue
            at_line_start = False
        ch = cleaned[i]
        if ch == "\n":
            if "other" not in brace_stack:
                buf.append(ch)
            at_line_start = True
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            start = i
            i += 1
            while i < n:
                if cleaned[i] == "\\":
                    i += 2
                    continue
                if cleaned[i] == quote:
                    i += 1
                    break
                i += 1
            if "other" not in brace_stack:
                buf.append(cleaned[start:i])
            continue
        if "other" not in brace_stack:
            if ch == "(":
                paren_depth += 1
                buf.append(ch)
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
                buf.append(ch)
            elif ch == ";" and paren_depth == 0:
                buf.clear()
            elif ch == "{" and paren_depth == 0:
                hdr = " ".join("".join(buf).split())
                buf.clear()
                if re.match(r"^(?:inline\s+)?namespace\b", hdr):
                    brace_stack.append("namespace")
                else:
                    brace_stack.append("other")
                    if hdr:
                        headers.append(hdr)
            elif ch == "}":
                buf.clear()
                if brace_stack:
                    brace_stack.pop()
            else:
                buf.append(ch)
        else:
            if ch == "{":
                brace_stack.append("other")
            elif ch == "}":
                if brace_stack:
                    brace_stack.pop()
        i += 1
    return headers


def discover_sibling_helpers(
    source_path: Any,
    *,
    target_function_name: str | None = None,
    max_helpers: int = 6,
) -> list[str]:
    """Discover top-level template structs/classes and inline helpers in the same TU."""
    if max_helpers <= 0:
        return []
    try:
        raw = Path(source_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    stripped = _strip_comments_preserving_splices(raw)
    candidates: list[tuple[int, int, str, str]] = []
    seen_names: set[str] = set()
    for idx, hdr in enumerate(_extract_top_level_headers(stripped)):
        decl_body = _strip_leading_template(hdr)
        decl_clean = _ATTR_RE.sub(" ", decl_body).strip()
        name: str | None = None
        sm = _STRUCT_DECL_RE.match(decl_clean)
        if sm:
            name = sm.group(1)
        elif _FUNC_QUAL_RE.search(decl_clean) and not re.search(r"\bkernel\b", decl_clean):
            lparen = decl_clean.find("(")
            if lparen > 0:
                prefix = decl_clean[:lparen].strip()
                id_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", prefix)
                if id_m:
                    name = id_m.group(1)
        if not name or name == target_function_name or name in seen_names:
            continue
        seen_names.add(name)
        sig = " ".join(hdr.split())
        if len(sig) > _MAX_HELPER_SIG:
            sig = sig[: _MAX_HELPER_SIG - 3].rstrip() + "..."
        priority = 0 if _PRIORITY_HELPER_RE.search(name) else 1
        candidates.append((priority, idx, name, sig))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [sig for _, _, _, sig in candidates[:max_helpers]]


def _first_error(stderr: str) -> str:
    for line in stderr.splitlines():
        if "error:" in line:
            return line.strip()[:_MAX_ERROR]
    lines = stderr.strip().splitlines()
    return (lines[0] if lines else "Metal compiler failed")[:_MAX_ERROR]


def _validate_target_file(target_file: str) -> Path:
    if not isinstance(target_file, str) or not target_file or "\x00" in target_file:
        raise ValueError("diagnostics target_file must be a relative path")
    rel = Path(target_file)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError("diagnostics target_file must stay relative without '..'")
    return rel


def _validate_defines(defines: Any) -> list[str]:
    if defines is None:
        return []
    if not isinstance(defines, list) or len(defines) > 64:
        raise ValueError("diagnostics defines must be a bounded list")
    flags = []
    for item in defines:
        if not isinstance(item, str) or not _DEFINE.fullmatch(item):
            raise ValueError("invalid diagnostics macro define: " + repr(item))
        flags.append("-D" + item)
    return flags


def air_evidence(source_path: Any, *, include_dirs: list, function: str, metal_std: str,
                 translation_unit: Any = None, target_file: str | None = None,
                 defines: list[str] | None = None, timeout: int = 30,
                 fast_math: bool = True, discover_helpers: bool = True) -> dict:
    """Compile one frozen file or header overlay locally and parse the selected AIR entrypoint."""
    path = Path(source_path).resolve(strict=True)
    roots = [str(Path(root).resolve(strict=True)) for root in include_dirs]
    try:
        define_flags = _validate_defines(defines)
        rel_target = _validate_target_file(target_file) if target_file is not None else None
    except ValueError as exc:
        return {"ok": False, "error": str(exc)[:_MAX_ERROR]}
    if (rel_target is None) != (translation_unit is None):
        return {"ok": False, "error": "diagnostics translation_unit and target_file must be specified together"}
    with tempfile.TemporaryDirectory(prefix="metal-xray-air-overlay-") as temp:
        effective_roots = list(roots)
        compile_target = path
        if translation_unit is not None:
            tu_source = Path(translation_unit).resolve(strict=True)
            # Copy the translation unit into an isolated subdir so Clang's
            # current-file-directory include rule cannot bypass the overlay root.
            tu_dir = Path(temp) / "_tu"
            tu_dir.mkdir(parents=True, exist_ok=True)
            compile_target = tu_dir / tu_source.name
            shutil.copyfile(tu_source, compile_target)
            overlay = Path(temp) / rel_target
            overlay.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, overlay)
            effective_roots.insert(0, temp)
            tu_parent = str(tu_source.parent)
            if tu_parent not in effective_roots:
                effective_roots.append(tu_parent)
        language = ["-x", "metal"] if compile_target.suffix != ".metal" else []
        fast_math_flags = [] if fast_math else ["-fno-fast-math"]
        command = ["xcrun", "metal", *language, f"-std={metal_std}", *fast_math_flags,
                   *(f"-I{root}" for root in effective_roots), *define_flags,
                   "-S", "-emit-llvm", "-o", "-", str(compile_target)]
        try:
            process = subprocess.run(
                command, env=local_xcrun_env(), capture_output=True, text=True, timeout=timeout
            )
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
    result: dict[str, Any] = {"ok": True, "air": air, "fast_math": bool(fast_math)}
    if discover_helpers:
        result["sibling_helpers"] = discover_sibling_helpers(path, target_function_name=function)
    return result

def _effective_disjoint_tg(air) -> tuple[int, int, int]:
    raw_reclaim = getattr(air, "disjoint_tg_reclaimable_bytes", 0) or 0
    peak_tg = getattr(air, "disjoint_tg_peak_bytes", 0) or 0
    pso_tg = getattr(air, "pso_static_tg_bytes", None)
    static_tg = pso_tg if pso_tg is not None else (getattr(air, "static_tg_bytes", 0) or 0)
    eff_reclaim = max(0, static_tg - peak_tg) if (raw_reclaim > 0 and peak_tg > 0) else 0
    return static_tg, peak_tg, eff_reclaim


def air_facts(evidence: dict) -> dict | None:
    """Concrete facts that decide whether a hypothesis direction applies."""
    if not evidence.get("ok"):
        return None
    air = evidence["air"]
    device = getattr(air, "device_barriers", 0) or 0
    facts = {"bank_conflicts": len(getattr(air, "bank_conflict_arrays", None) or []),
             "barriers_total": air.barriers_total,
             "barriers_in_loop": air.barriers_in_loop,
             "device_barriers": device,
             "threadgroup_barriers": max(0, air.barriers_total - device)}
    _, peak_tg, reclaim = _effective_disjoint_tg(air)
    if reclaim > 0:
        facts["disjoint_tg_reclaimable_bytes"] = reclaim
        facts["disjoint_tg_peak_bytes"] = peak_tg
    return facts


def _bottleneck(air, chip=None):
    """Training-aligned bottleneck tag and directive from compiler facts."""
    vectorized = air.loop_vec_coalesced_loads
    scalar = air.loop_scalar_coalesced_loads
    gather = air.loop_strided_or_gather_loads
    barriers = air.barriers_total
    device = getattr(air, "device_barriers", 0) or 0
    convs = getattr(air, "loop_dtype_conversions", 0) or 0
    static_tg, peak_tg, reclaim = _effective_disjoint_tg(air)
    profile = resolve_chip_profile(chip) if isinstance(chip, str) else chip
    limit = int(profile.max_tg_mem_kb * 1024) if profile else 32768
    tgs_before = limit // static_tg if static_tg > 0 else 0
    tgs_after = limit // peak_tg if peak_tg > 0 else 0
    cap = getattr(air, "pso_max_threads_per_tg", None)
    flag = pso_thread_cap_flag(cap, profile) if profile and not getattr(air, "unspecialized_fc", False) else None
    threadgroup = max(0, barriers - device)
    if flag:
        tag = flag
        directive = "Check explicit thread limits. Shorten live ranges and stream inputs while preserving arithmetic order."
    elif reclaim >= 1024 and (static_tg > limit // 2 or tgs_after > tgs_before):
        tag = "DISJOINT_BRANCH_TG_ALIASING"
        directive = ("Alias mutually-exclusive branch threadgroup arrays onto one shared "
                     "alignas(16) threadgroup byte slab to cut static TG SRAM from %dB to %dB "
                     "%s" % (static_tg, peak_tg, "Check Dynamic Caching on device." if profile and profile.has_dynamic_caching
                             else "(%d->%d TGs/core on fixed 32 KiB SRAM)." % (tgs_before, tgs_after)))
    elif not vectorized and (scalar or gather) and threadgroup:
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
    elif convs >= 8:
        tag = "DTYPE_CONVERSION_OVERHEAD"
        directive = ("Keep hot-loop tile values in native half/bfloat or use a native half loader "
                     "instead of repeated per-element fpext/fptrunc conversions.")
    else:
        tag = "INSTRUCTION_MIX"
        directive = ("Simplify invariant indexing and unroll small constant loops without changing "
                     "launch geometry.")
    load_label = "scalar loads" if scalar else "coalesced loads"
    facts = "vec_coalesced=%d, %dB/iter %s, strided_or_gather=%d, barriers=%d, regs=%d" % (
        vectorized, air.loop_coalesced_bytes_per_iter, load_label, gather, barriers,
        air.est_live_regs_32b)
    if convs > 0:
        facts += ", convs=%d" % convs
    if reclaim > 0:
        facts += ", disjoint_tg=%dB->%dB" % (static_tg, peak_tg)
    return ["Bottleneck: %s (%s)" % (tag, facts), "Directive: " + directive]


def digest_lines(evidence: dict, *, limit: int = 9, sibling_helpers: list[str] | None = None) -> list[str]:
    """Render bounded compiler facts; no invented register, occupancy or speedup claim."""
    if not evidence.get("ok"):
        return ["AIR unavailable: " + str(evidence.get("error", "unknown compiler failure"))[:_MAX_ERROR]]
    air = evidence["air"]
    conflicts = getattr(air, "bank_conflict_arrays", None) or []
    convs = getattr(air, "loop_dtype_conversions", 0) or 0
    static_tg, peak_tg, reclaim = _effective_disjoint_tg(air)
    tg_alias_note = (" | Disjoint TG reclaimable: %dB (%dB->%dB)" % (reclaim, static_tg, peak_tg)
                     if reclaim > 0 else "")
    raw_helpers = evidence.get("sibling_helpers") if sibling_helpers is None else sibling_helpers
    helpers = [" ".join(str(item).split()) for item in (raw_helpers or []) if str(item).strip()]
    lines = [
        "AIR evidence: compiler-generated Metal IR; static counts only, not measured occupancy or speedup.",
        "Barriers: total=%s in_loop=%s device=%s" % (
            air.barriers_total, air.barriers_in_loop, air.device_barriers),
    ]
    if helpers:
        lines.append("Live registers: est_32b=%s | Bank conflict arrays: %d%s" % (
            air.est_live_regs_32b, len(conflicts), tg_alias_note))
    else:
        lines.append("Live registers: est_32b=%s" % air.est_live_regs_32b)
        lines.append("Threadgroup bank conflicts: arrays=%d%s" % (len(conflicts), tg_alias_note))
    lines.extend([
        "Loops: max_depth=%s vec_coalesced=%s scalar_coalesced=%s strided_or_gather=%s" % (
            air.max_loop_depth, air.loop_vec_coalesced_loads,
            air.loop_scalar_coalesced_loads, air.loop_strided_or_gather_loads),
        "Loop bytes/iter: uniform=%s coalesced=%s gather=%s stores=%s" % (
            air.loop_uniform_bytes_per_iter, air.loop_coalesced_bytes_per_iter,
            air.loop_gather_bytes_per_iter, air.loop_store_bytes_per_iter),
        "Loop ops: fp32=%s half_bf16=%s convs=%s tg_loads=%s tg_stores=%s" % (
            air.loop_fp32_ops, air.loop_fp16_bf16_ops, convs, air.loop_tg_loads, air.loop_tg_stores),
    ])
    if helpers:
        lines.append("Sibling helpers in TU: " + "; ".join(helpers))
    lines.extend(_bottleneck(air, evidence.get("chip")))
    return lines[:limit]
