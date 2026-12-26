"""Human-readable Markdown and terminal-table formatters for Metal X-Ray reports."""
from __future__ import annotations

from typing import Any

from .chip_profiles import PSO_THREAD_CAP_ADVICE, pso_thread_cap_flag


def short_kernel_name(name: str, max_len: int = 44) -> str:
    """Trim redundant `sushi_k_` prefix and trailing `__dtype` suffix for readable tables."""
    clean = name
    if clean.startswith("sushi_k_"):
        clean = clean[len("sushi_k_"):]
    sep_idx = clean.find("__", 1)
    if sep_idx > 0:
        clean = clean[:sep_idx]
    if len(clean) > max_len:
        return clean[: max_len - 1] + "…"
    return clean


def _resolve_reporting_chip(chip: Any):
    if chip is None:
        return None
    from .chip_profiles import ChipProfile, CHIP_PROFILES, resolve_chip_profile
    if isinstance(chip, ChipProfile):
        return chip
    if isinstance(chip, str) and chip.strip():
        s = chip.strip()
        if s in CHIP_PROFILES:
            return CHIP_PROFILES[s]
        try:
            return resolve_chip_profile(s)
        except Exception:
            return None
    return None


def tg_occupancy_tier(tg_bytes: int | None, *, chip: Any = None) -> str:
    """Format threadgroup SRAM bytes: fixed 32 KiB TG/core tiers on Apple7/8 vs Dynamic Caching pool share on Apple9/10."""
    if tg_bytes is None or tg_bytes <= 0:
        return "0 B"
    chip_prof = _resolve_reporting_chip(chip)
    max_tg_bytes = int((chip_prof.max_tg_mem_kb if chip_prof is not None else 32.0) * 1024)
    if tg_bytes > max_tg_bytes:
        return f"{tg_bytes:,} B (>{max_tg_bytes // 1024} KiB limit!)"
    if chip_prof is not None and chip_prof.has_dynamic_caching:
        pool_kb = int(chip_prof.sram_pool_per_core_kb)
        pct = 100.0 * float(tg_bytes) / max(1.0, chip_prof.sram_pool_per_core_kb * 1024.0)
        return f"{tg_bytes:,} B ({pct:.0f}% of {pool_kb} KiB dyn pool/TG)"
    if tg_bytes <= 8192:
        return f"{tg_bytes:,} B (4 TG/c)"
    if tg_bytes <= 8320:
        return f"{tg_bytes:,} B (+{tg_bytes - 8192}B over 8KiB!)"
    if tg_bytes <= 10922:
        return f"{tg_bytes:,} B (3 TG/c)"
    if tg_bytes <= 16384:
        return f"{tg_bytes:,} B (2 TG/c)"
    return f"{tg_bytes:,} B (1 TG/c)"


def _sanitize_cell(cell: Any, *, markdown: bool) -> str:
    text = str(cell).replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|") if markdown else text


def _render_table(headers: list[str], rows: list[list[str]], *, markdown: bool) -> str:
    clean_headers = [_sanitize_cell(h, markdown=markdown) for h in headers]
    clean_rows = [[_sanitize_cell(c, markdown=markdown) for c in row] for row in rows]
    widths = [len(h) for h in clean_headers]
    for row in clean_rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    if markdown:
        lines = [
            "| " + " | ".join(clean_headers) + " |",
            "| " + " | ".join("---" for _ in clean_headers) + " |",
        ]
        for row in clean_rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*clean_headers), "  ".join("-" * w for w in widths)]
    for row in clean_rows:
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def _format_unresolved_fc_tag(air: dict[str, Any]) -> str:
    fcs = air.get("unresolved_function_constants") or []
    if not fcs:
        return "UNSPECIALIZED_FC (re-run with --fc)"
    parts = [f"fc{fc['index']}:{fc['name']}" for fc in fcs[:4]]
    suffix = f", +{len(fcs) - 4}" if len(fcs) > 4 else ""
    return f"UNSPECIALIZED_FC ({', '.join(parts)}{suffix}; re-run with --fc)"


def _static_tg_bytes(air: dict[str, Any]) -> int:
    reflected = air.get("pso_static_tg_bytes")
    return int(reflected if reflected is not None else air.get("static_tg_bytes") or 0)


def _hotspot_findings(air: dict[str, Any], *, chip: Any = None) -> list[str]:
    findings: list[str] = []
    chip_prof = _resolve_reporting_chip(chip)
    dyn_cache = bool(chip_prof is not None and chip_prof.has_dynamic_caching)
    max_tg_bytes = int((chip_prof.max_tg_mem_kb if chip_prof is not None else 32.0) * 1024)
    unspec_fc = bool(air.get("unspecialized_fc"))
    if unspec_fc:
        findings.append(_format_unresolved_fc_tag(air))
    if chip_prof and not unspec_fc:
        cap = pso_thread_cap_flag(air.get("pso_max_threads_per_tg"), chip_prof)
        if cap:
            findings.append(cap)
    tg = _static_tg_bytes(air)
    reclaim = int(air.get("disjoint_tg_reclaimable_bytes") or 0)
    if not unspec_fc:
        if tg > max_tg_bytes:
            findings.append(f"TG SRAM {tg:,} B (>{max_tg_bytes // 1024} KiB limit!)")
        elif dyn_cache:
            pool_kb = int(chip_prof.sram_pool_per_core_kb)
            if tg >= 24576:
                pct = 100.0 * float(tg) / max(1.0, chip_prof.sram_pool_per_core_kb * 1024.0)
                findings.append(f"TG SRAM {tg:,} B ({pct:.0f}% of {pool_kb} KiB dyn pool/TG)")
        else:
            if 8192 < tg <= 8320:
                findings.append(f"TG SRAM +{tg - 8192} B over 8 KiB cliff")
            elif tg > 16384:
                findings.append(f"TG SRAM {tg:,} B (>16 KiB = 1 TG/core)")
        if reclaim > 0:
            findings.append(f"reclaim {reclaim:,} B disjoint TG")
    bc = air.get("bank_conflict_details") or []
    if bc:
        ver_bc = [str(b.get("array", b.get("raw_name", "?"))) for b in bc if isinstance(b, dict) and b.get("stride_verified")]
        hint_bc = [str(b.get("array", b.get("raw_name", "?"))) for b in bc if isinstance(b, dict) and not b.get("stride_verified")]
        if ver_bc:
            findings.append(f"bank conflict: {', '.join(ver_bc[:2])}")
        if hint_bc:
            findings.append(f"pow2 TG layout hint: {', '.join(hint_bc[:2])}")
    elif air.get("bank_conflict_arrays"):
        findings.append(f"pow2 TG layout hint: {', '.join(air['bank_conflict_arrays'][:2])}")
    max_vec = int(air.get("max_vec_load_bytes") or 0)
    scalar_loads = int(air.get("loop_scalar_coalesced_loads") or 0) + int(air.get("loop_strided_or_gather_loads") or 0)
    if 0 < max_vec <= 2 and scalar_loads > 0:
        bufs = sorted({
            str(d["buffer"]) for d in (air.get("loop_load_details") or [])
            if d.get("load_bytes", 0) <= 2 and d.get("buffer") and d.get("buffer") != "<unknown>"
        })
        buf_note = f" ({','.join(bufs[:3])})" if bufs else ""
        findings.append(f"scalar {max_vec}B loads{buf_note}")
    alloca = int(air.get("private_alloca_bytes") or 0)
    if not unspec_fc and alloca >= 128:
        findings.append(f"alloca {alloca} B")
    bar_loop = int(air.get("barriers_in_loop") or 0)
    if bar_loop >= 2:
        findings.append(f"{bar_loop} loop barriers")
    oa_list = air.get("unaligned_vec_accesses") or []
    if oa_list:
        oa_bufs = sorted({str(x.get("buffer") or "?") for x in oa_list if isinstance(x, dict)})
        if oa_bufs:
            findings.append(f"overaligned slice vec cast ({','.join(oa_bufs[:3])})")
    nan_ops = air.get("nan_swallow_ops") or []
    if nan_ops:
        findings.append(f"NaN-swallow ({','.join(str(x) for x in nan_ops[:3])})")
    return findings


def format_analyze_report(payload: dict[str, Any], fmt: str = "markdown") -> str:
    """Render `metal-xray analyze` JSON output as Markdown or aligned terminal table."""
    markdown = fmt == "markdown"
    ap = payload.get("summary") or payload.get("air_profile") or {}
    fn = ap.get("function_name", "unknown")
    lines: list[str] = []
    if markdown:
        lines.append(f"### AIR Analysis: `{fn}`")
        lines.append("")
    else:
        lines.append(f"AIR Analysis: {fn}")
    if payload.get("compile_error"):
        lines.append(f"Compile error: {payload['compile_error']}")
        if payload.get("backend") != "static_msl_fallback":
            return "\n".join(lines)
        lines.append("")

    chip_ref = payload.get("chip") or (payload.get("cost_estimate") or {}).get("chip_id")
    unspec_fc = bool(ap.get("unspecialized_fc"))
    tg_val = (
        f"~{int(ap.get('static_tg_bytes') or 0):,} B (unspec FC)"
        if unspec_fc
        else tg_occupancy_tier(ap.get("static_tg_bytes"), chip=chip_ref)
    )
    reclaim_val = (
        f"~{int(ap.get('disjoint_tg_reclaimable_bytes') or 0):,} B (unspec FC)"
        if unspec_fc
        else f"{int(ap.get('disjoint_tg_reclaimable_bytes') or 0):,} B"
    )
    reg_num = int(ap.get("est_live_regs_32b") or 0)
    reg_val = f"~{reg_num} (unspec FC)" if unspec_fc else str(reg_num)
    alloca_val = (
        f"~{int(ap.get('private_alloca_bytes') or 0):,} B (unspec FC)"
        if unspec_fc
        else f"{int(ap.get('private_alloca_bytes') or 0):,} B"
    )
    metric_rows = [
        ["Backend / Std", f"{payload.get('backend', '?')} / {ap.get('metal_std', '?')}"],
        ["Ranking Eligible", str(bool(ap.get("eligible_for_ranking", False)))],
        ["Static TG SRAM", tg_val],
        ["Disjoint TG Reclaimable", reclaim_val],
        ["Est Live Regs (32b)", reg_val],
        ["Private Alloca", alloca_val],
        ["Max Vec Load", f"{int(ap.get('max_vec_load_bytes') or 0)} B"],
        ["Barriers (total / loop)", f"{ap.get('barriers_total', 0)} / {ap.get('barriers_in_loop', 0)}"],
        ["MMA / Metal4 Tensor Ops", f"{ap.get('mma_ops', 0)} / {ap.get('metal4_tensor_ops', 0)}"],
    ]
    if unspec_fc:
        metric_rows.append(["FC Specialization", _format_unresolved_fc_tag(ap)])
    if ap.get("pso_reflection_device") or payload.get("pso_reflection_device"):
        metric_rows.append(["PSO Reflection Device", str(ap.get("pso_reflection_device") or payload.get("pso_reflection_device"))])
    if ap.get("pso_max_threads_per_tg") is not None:
        metric_rows.append(["PSO Max Threads/TG", str(ap["pso_max_threads_per_tg"])])
    if ap.get("pso_static_tg_bytes") is not None:
        metric_rows.append(["PSO Static TG SRAM", tg_occupancy_tier(ap["pso_static_tg_bytes"], chip=chip_ref)])
    elif payload.get("pso_skipped_reason") == "UNSPECIALIZED_FC":
        metric_rows.append(["PSO Reflection", "skipped (UNSPECIALIZED_FC — supply --fc)"])
    elif payload.get("pso_skipped_reason"):
        metric_rows.append(["PSO Reflection", f"withheld ({payload['pso_skipped_reason']})"])
    oa_ap = ap.get("unaligned_vec_accesses") or []
    if oa_ap:
        oa_desc = ", ".join(
            f"{x.get('buffer', '?')} (align {x.get('required_align', '?')} > {x.get('declared_elem_bytes', '?')} B)"
            for x in oa_ap[:4] if isinstance(x, dict)
        )
        if oa_desc:
            metric_rows.append(["Overaligned Vec Casts", oa_desc])
    nan_ap = ap.get("nan_swallow_ops") or []
    if nan_ap:
        metric_rows.append(["NaN-Absorbing Ops", ", ".join(str(x) for x in nan_ap)])

    lines.append(_render_table(["Metric", "Value"], metric_rows, markdown=markdown))

    profile = _resolve_reporting_chip(chip_ref)
    if profile and not unspec_fc:
        cap = pso_thread_cap_flag(ap.get("pso_max_threads_per_tg"), profile)
        if cap:
            lines.extend(["", f"{cap} — {PSO_THREAD_CAP_ADVICE}"])
    bc_details = ap.get("bank_conflict_details") or []
    if bc_details:
        lines.append("")
        has_verified_bc = any(isinstance(b, dict) and b.get("stride_verified") for b in bc_details)
        heading = "Bank-Conflict Candidates" if has_verified_bc else "Threadgroup Power-of-Two Layout Hints"
        lines.append(f"#### {heading}" if markdown else f"{heading}:")
        for item in bc_details:
            vtag = "stride-verified" if item.get("stride_verified") else "layout hint"
            lines.append(f"- `{item['array']}` ({item['bytes']:,} B, {vtag}): {item['suggestion']}" if markdown
                         else f"  - {item['array']} ({item['bytes']:,} B, {vtag}): {item['suggestion']}")

    load_details = ap.get("loop_load_details") or []
    if load_details:
        lines.append("")
        lines.append("#### Loop Global Loads" if markdown else "Loop Global Loads:")
        lrows = [
            [str(d["buffer"]), str(d["kind"]), f"{d['load_bytes']} B", str(d["type"]), str(d["count"])]
            for d in load_details
        ]
        lines.append(_render_table(["Buffer", "Kind", "Width", "IR Type", "Loads"], lrows, markdown=markdown))

    prep = payload.get("preprocessing") or {}
    fc = (prep.get("function_constants") or {}).get("applied") or {}
    if fc:
        fc_str = ", ".join(f"{name}={info['value']} (fc{info['index']})" for name, info in fc.items())
        lines.append("")
        lines.append(f"Specialized FCs: {fc_str}")
    cap_fc = payload.get("capture_fc")
    if isinstance(cap_fc, dict):
        lines.append("")
        if cap_fc.get("ambiguous_tie") and not cap_fc.get("tie_resolved"):
            lines.append(
                f"Capture FC tie: top dispatch count {cap_fc.get('selected_step_count')}/{cap_fc.get('total_step_count')} "
                "is tied across multiple specializations; pass `--fc` explicitly."
            )
        else:
            pids = ", ".join(cap_fc.get("selected_pipeline_ids") or []) or "?"
            lines.append(
                f"Capture FC selection: pipeline `{pids}` ({cap_fc.get('selected_step_count')}/{cap_fc.get('total_step_count')} dispatches; "
                f"{cap_fc.get('note', '')})"
            )
    if unspec_fc:
        unres = ap.get("unresolved_function_constants") or []
        hint = " ".join(f"--fc {item['index']}=<val>" for item in unres[:8])
        lines.append("")
        lines.append(
            f"Note: UNSPECIALIZED_FC — TG SRAM, register, and alloca figures reflect unspecialized branches/tiers "
            f"(TG-cliff and spill alarms suppressed). Re-run with `{hint or '--fc INDEX=VALUE'}`."
        )
    seam_audit = payload.get("mlx_seam_audit")
    if isinstance(seam_audit, dict):
        lines.append("")
        lines.append("#### MLX Seam Audit" if markdown else "MLX Seam Audit:")
        if not seam_audit.get("available", True):
            status_str = f"UNAVAILABLE ({seam_audit.get('reason', 'compiler unavailable')})"
        elif not seam_audit.get("baseline_ok"):
            status_str = f"BASELINE_COMPILE_FAILED ({seam_audit.get('baseline_compile_error', 'failed')})"
        elif seam_audit.get("all_seams_safe"):
            status_str = "SAFE"
        else:
            status_str = "UNSAFE"
        lines.append(f"Status: `{status_str}`" if markdown else f"  Status: {status_str}")
        seam_inputs = seam_audit.get("inputs") or {}
        if isinstance(seam_inputs, dict) and seam_inputs:
            s_rows = [
                [
                    str(in_nm),
                    "PASS" if info.get("constant_ptr_ok") else "FAIL",
                    "PASS" if info.get("scalar_ref_ok") else "FAIL",
                ]
                for in_nm, info in seam_inputs.items()
                if isinstance(info, dict)
            ]
            if s_rows:
                lines.append(_render_table(["Input", "const constant T* (<8 elems)", "const constant T& (0-D)"], s_rows, markdown=markdown))
        for rec in seam_audit.get("recommendations") or []:
            lines.append(f"- {rec}" if markdown else f"  - {rec}")
    return "\n".join(lines)


def format_trace_analysis_report(report: dict[str, Any], fmt: str = "markdown") -> str:
    """Render `metal-xray analyze-trace` report as Markdown or terminal table."""
    markdown = fmt == "markdown"
    lines: list[str] = []
    title = (
        f"Trace Hotspot Forensics (`{report.get('chip', '?')}`, "
        f"{float(report.get('total_seconds', 0.0)) * 1000:.1f} ms sampled, "
        f"{report.get('analyzed_count', 0)}/{len(report.get('hotspots', []))} analyzed)"
    )
    lines.append(f"### {title}" if markdown else title)
    lines.append("")

    headers = ["#", "Share", "GPU ceiling", "Avg µs", "Kernel", "TG SRAM", "Regs", "Alloca", "MaxVec", "Bar(L)", "Findings"]
    rows: list[list[str]] = []
    unspec_notes: list[str] = []
    has_cap = False
    for h in report.get("hotspots", []):
        kname = short_kernel_name(str(h.get("name", "?")), max_len=38)
        if markdown:
            kname = f"`{kname}`"
        share_s = f"{float(h.get('share', 0.0)) * 100:.2f}%"
        avg_s = f"{float(h.get('avg_us', 0.0)):.1f}"
        ceiling = h.get("max_gpu_speedup")
        ceiling_s = f"{ceiling:.2f}x" if ceiling is not None else "—"
        if h.get("status") != "ok":
            rows.append([str(h["rank"]), share_s, ceiling_s, avg_s, kname, "—", "—", "—", "—", "—", str(h.get("status"))])
            continue
        air = h.get("air") or {}
        unspec = bool(air.get("unspecialized_fc")) or h.get("fc_status") == "UNSPECIALIZED_FC"
        if unspec and not air.get("unspecialized_fc"):
            air = {**air, "unspecialized_fc": True, "unresolved_function_constants": h.get("unresolved_function_constants") or []}
        row_findings = _hotspot_findings(air, chip=report.get("chip"))
        row_findings.extend(flag for flag in h.get("dispatch_flags", []) if flag not in row_findings)
        has_cap |= any(flag.startswith("PSO_THREAD_CAP(") for flag in row_findings)
        if h.get("mixed_geometry"):
            row_findings.append("mixed dispatch shapes")
        if h.get("mixed_pso"):
            row_findings.append("mixed pipeline limits")
        if (
            isinstance(h.get("capture_fc"), dict)
            and h["capture_fc"].get("ambiguous_tie")
            and not h["capture_fc"].get("tie_resolved")
            and h.get("fc_source") != "capture+cli"
        ):
            row_findings.append("capture FC tie (pass --fc)")
        if h.get("pso_skipped_reason") and h.get("pso_skipped_reason") != "UNSPECIALIZED_FC":
            row_findings.append(f"PSO withheld ({h['pso_skipped_reason']})")
        findings = "; ".join(row_findings) or "clean"
        if unspec:
            tg_cell = f"~{int(air.get('static_tg_bytes') or 0):,} B (unspec FC)"
            reg_cell = f"~{int(air.get('est_live_regs_32b') or 0)}"
            alloca_cell = f"~{int(air.get('private_alloca_bytes') or 0)} B"
            unres = air.get("unresolved_function_constants") or []
            fc_args = " ".join(f"--fc {item['index']}=<val>" for item in unres[:6])
            unspec_notes.append(f"{short_kernel_name(str(h.get('name', '?')), 44)}: `{fc_args or '--fc INDEX=VALUE'}`")
        else:
            tg_cell = tg_occupancy_tier(_static_tg_bytes(air), chip=report.get("chip"))
            reg_cell = str(int(air.get("est_live_regs_32b") or 0))
            alloca_cell = f"{int(air.get('private_alloca_bytes') or 0)} B"
        rows.append([
            str(h["rank"]),
            share_s,
            ceiling_s,
            avg_s,
            kname,
            tg_cell,
            reg_cell,
            alloca_cell,
            f"{int(air.get('max_vec_load_bytes') or 0)} B",
            f"{air.get('barriers_total', 0)}({air.get('barriers_in_loop', 0)})",
            findings,
        ])
    lines.append(_render_table(headers, rows, markdown=markdown))
    lines.extend(["", "GPU ceiling assumes eliminating this kernel from the profiled GPU time. "
                  "End-to-end speedup also depends on CPU work and overlap."])
    if "attribution_mode" in report:
        lines.append(f"Dispatch attribution is {report['attribution_mode']}. Geometry flags use a sampled shape.")
    if has_cap:
        lines.append(PSO_THREAD_CAP_ADVICE)
    if unspec_notes:
        lines.append("")
        lines.append(
            "Note: `UNSPECIALIZED_FC` rows suppress TG-cliff/register-spill/alloca alarms because unspecialized "
            "`[[function_constant]]` branches can union-sum TG memory or inflate switch spills. "
            "Pass `--capture-fc <capture.json>`, per-kernel `--fc-json`, or `--fc` to specialize:"
        )
        for note in unspec_notes:
            lines.append(f"- {note}")
    return "\n".join(lines)


def format_shader_profile_report(report: dict[str, Any], fmt: str = "markdown") -> str:
    """Render `metal-xray shader-profile` report as Markdown or terminal table."""
    markdown = fmt == "markdown"
    lines: list[str] = []
    if not report.get("ok"):
        return f"shader-profile failed: {report.get('reason', 'unknown error')}"

    tot_ms = float(report.get("total_seconds", 0.0)) * 1000.0
    header = f"Shader Profile ({tot_ms:.2f} ms across {report.get('matched_rows', 0):,} dispatches)"
    lines.append(f"### {header}" if markdown else header)
    lines.append("")

    rows: list[list[str]] = []
    cum = 0.0
    for idx, k in enumerate(report.get("kernels", [])[:20], 1):
        sh = float(k.get("share", 0.0)) * 100.0
        cum += sh
        kname = short_kernel_name(str(k.get("name", "?")), max_len=46)
        if markdown:
            kname = f"`{kname}`"
        rows.append([
            str(idx),
            f"{sh:.2f}%",
            f"{cum:.1f}%",
            f"{float(k.get('seconds', 0.0)) * 1000.0:.2f} ms",
            str(k.get("samples", 0)),
            f"{float(k.get('avg_us', 0.0)):.1f} µs",
            kname,
        ])
    lines.append(_render_table(["#", "Share", "Cum", "Total", "Calls", "Avg", "Kernel"], rows, markdown=markdown))
    if report.get("metal3_counters_forced") or any("SUSHI_METAL4=0" in str(lim) for lim in (report.get("limitations") or [])):
        lines.append("")
        lines.append(
            "Note (Metal 3 Counter Proxy): `xctrace` shader-profiler intervals do not fire on Metal 4 command buffers, "
            "so `--metal3-counters` profiled under `SUSHI_METAL4=0`. Relative shares can under/over-weight Metal 4 "
            "NAX / `cooperative_tensor` kernels; cross-check total Metal 4 GPU busy/idle with `stream-profile` "
            "and confirm speedups under native Metal 4."
        )

    buckets = report.get("buckets") or []
    if buckets:
        lines.append("")
        lines.append("#### Wall-Time Phase Buckets" if markdown else "Wall-Time Phase Buckets:")
        brows = []
        for b in buckets:
            top_s = ", ".join(
                f"{short_kernel_name(t['name'], 24)}:{t['share'] * 100:.0f}%"
                for t in b.get("top_kernels", [])[:2]
            )
            brows.append([f"{b['start_s']:.0f}..{b['end_s']:.0f}s", f"{b['total_ms']:.1f} ms", str(b["samples"]), top_s])
        lines.append(_render_table(["Window", "GPU Time", "Calls", "Top Kernels"], brows, markdown=markdown))
        if report.get("suggested_steady_state_start_s") is not None:
            lines.append(f"\nSuggested steady-state decode window: `--start-after {report['suggested_steady_state_start_s']}`")

    eng = report.get("engine_telemetry") or {}
    if eng:
        parts = []
        if eng.get("gpu_busy_pct") is not None:
            parts.append(f"GPU busy {eng['gpu_busy_pct']}% ({eng.get('gpu_busy_ms', '?')} ms busy / {eng.get('gpu_idle_ms', '?')} ms idle)")
        if eng.get("mtp_trace"):
            mt = eng["mtp_trace"]
            parts.append(f"MTP round total={mt.get('total_ms')}ms (build={mt.get('build_ms')}ms, wait={mt.get('wait_ms')}ms, ple_sync={mt.get('ple_sync_ms')}ms)")
        if eng.get("decode_tok_s") is not None:
            parts.append(f"decode={eng['decode_tok_s']} tok/s")
        if parts:
            lines.append("")
            lines.append("Engine telemetry: " + " | ".join(parts))

    tel = report.get("telemetry") or {}
    if tel.get("available"):
        idle_excl = int(tel.get("idle_samples_excluded") or 0)
        idle_note = f", excluded {idle_excl} idle/load sample(s)" if idle_excl > 0 else ""
        lines.append(
            f"Thermal/Clock: active median {tel.get('gpu_mhz_median')} MHz "
            f"(min {tel.get('gpu_mhz_min')} MHz{idle_note}), "
            f"GPU {tel.get('gpu_temp_start_c')}→{tel.get('gpu_temp_peak_c')}°C, "
            f"CPU peak {tel.get('cpu_temp_peak_c')}°C"
        )
    return "\n".join(lines)


def format_stream_report(report: dict[str, Any], fmt: str = "markdown") -> str:
    """Render CPU/GPU/SSD cross-boundary `stream-xray` report as Markdown or terminal table."""
    markdown = fmt == "markdown"
    if not report.get("ok"):
        return f"stream-xray failed: {report.get('reason', 'unknown error')}"
    cp = report.get("critical_path") or {}
    ssd = report.get("ssd") or {}
    cpu = report.get("cpu") or {}
    lines: list[str] = []

    def ssd_cells(ms_key: str, pct_key: str, of: str = "") -> list[str]:
        ms, pct = cp.get(ms_key, 0), cp.get(pct_key, 0)
        if ms is None:
            return ["not measured", "n/a"]
        least = "at least " if ssd.get("lower_bound") else ""
        return [f"{least}{ms:.2f} ms", f"{'' if of else least}{pct:.1f}%{of}"]

    scope_s = cp.get("window_scope", "observed_event_span")
    hdr = (
        f"CPU / GPU / SSD Stream X-Ray ({cp.get('window_ms', 0):.1f} ms window [{scope_s}], "
        f"{report.get('event_count', 0):,} events, {cp.get('attribution_mode', '?')})"
    )
    lines.append(f"### {hdr}" if markdown else hdr)
    lines.append("")

    cp_rows = [
        ["Window Denominator Scope", f"{cp.get('window_ms', 0):.2f} ms", f"{scope_s} (occupied span {cp.get('observed_event_span_ms', cp.get('window_ms', 0)):.2f} ms)"],
        ["GPU Busy (Compute)", f"{cp.get('gpu_busy_ms', 0):.2f} ms", f"{cp.get('gpu_busy_pct', 0):.1f}%"],
        ["GPU Stalled on SSD", *ssd_cells("stalled_on_ssd_ms", "stalled_on_ssd_pct")],
        ["GPU Stalled on CPU", f"{cp.get('stalled_on_cpu_ms', 0):.2f} ms", f"{cp.get('stalled_on_cpu_pct', 0):.1f}%"],
        ["Unattributed GPU Idle", f"{cp.get('unattributed_idle_ms', 0):.2f} ms", f"{cp.get('unattributed_idle_pct', 0):.1f}%"],
        ["Hidden / Overlapped SSD", *ssd_cells("ssd_overlapped_ms", "ssd_overlap_pct", " of SSD time")],
    ]
    edge_ms = float(cp.get("unobserved_edge_ms") or 0.0)
    win_ms = max(float(cp.get("window_ms") or 0.0), 1e-6)
    if edge_ms > 0.0:
        cp_rows.append(["Unobserved Window Edges", f"{edge_ms:.2f} ms", f"{100.0 * edge_ms / win_ms:.1f}% of window"])
    lines.append(_render_table(["Critical-Path Component", "Time", "Share"], cp_rows, markdown=markdown))

    if ssd.get("reads") or ssd.get("writes"):
        lines.append("")
        lines.append("#### SSD / NVMe Forensics" if markdown else "SSD / NVMe Forensics:")
        hit_s = f"{ssd['cache_hit_pct']:.1f}% ({ssd['cache_hits']}/{ssd['cache_hits'] + ssd['cache_misses']})" if ssd.get("cache_hit_pct") is not None else "n/a"
        hist = ssd.get("read_size_histogram") or {}
        hist_s = ", ".join(f"{k}:{v}" for k, v in hist.items() if v) or "none"
        s_rows = [
            ["Reads / Direct / Workers", f"{ssd.get('reads', 0)} / {ssd.get('reads_direct', 0)} / {ssd.get('workers_observed', 0)}"],
            ["Read / Write Volume", f"{ssd.get('read_mb', 0):.2f} MiB read, {ssd.get('write_mb', 0):.2f} MiB written"],
            ["Active / Wall Read GB/s", f"{ssd.get('active_read_gbs', 0):.2f} GB/s active, {ssd.get('wall_read_gbs', 0):.2f} GB/s wall (ceiling ~{ssd.get('nvme_ceiling_gbs', 6.5):.1f} GB/s)"],
            ["Read Latency p50 / p95 / p99", f"{ssd.get('read_lat_p50_us', 0):.1f} / {ssd.get('read_lat_p95_us', 0):.1f} / {ssd.get('read_lat_p99_us', 0):.1f} µs"],
            ["Read Size Histogram", f"{hist_s} (<64KiB: {ssd.get('small_read_pct', 0):.1f}%)"],
            ["Streamed Cache Hit Rate", hit_s],
        ]
        lines.append(_render_table(["Metric", "Value"], s_rows, markdown=markdown))

    if cpu:
        lines.append("")
        lines.append("#### CPU Boundary Breakdown" if markdown else "CPU Boundary Breakdown:")
        c_rows = [
            [f"`{name}`" if markdown else name, str(st["count"]), f"{st['total_ms']:.2f} ms", f"{st['p50_us']:.1f} µs", f"{st['p95_us']:.1f} µs"]
            for name, st in list(cpu.items())[:10]
        ]
        lines.append(_render_table(["Event", "Count", "Total", "p50", "p95"], c_rows, markdown=markdown))

    gpu_passes = report.get("gpu") or {}
    if gpu_passes:
        lines.append("")
        lines.append("#### GPU Pass Breakdown" if markdown else "GPU Pass Breakdown:")
        g_rows = [
            [
                f"`{name}`" if markdown else name,
                str(st["count"]),
                f"{st['total_ms']:.2f} ms",
                f"{st.get('share_of_gpu_busy_pct', 0.0):.1f}%",
                f"{st['p50_us']:.1f} µs",
                f"{st['p95_us']:.1f} µs",
            ]
            for name, st in list(gpu_passes.items())[:12]
        ]
        lines.append(_render_table(["GPU Pass / Label", "Count", "Total", "GPU Share", "p50", "p95"], g_rows, markdown=markdown))

    layers = [r for r in (report.get("layer_hotspots") or []) if r["wait_ms"] > 0 or r["ssd_ms"] > 0 or r["engram_ms"] > 0][:10]
    if layers:
        lines.append("")
        lines.append("#### Top Stalled Layers" if markdown else "Top Stalled Layers:")
        l_rows = [
            [
                f"L{r['layer']}",
                f"{r['wait_ms']:.2f} ms",
                f"{r['ssd_ms']:.2f} ms",
                f"{r['read_mb']:.2f} MiB",
                str(r["reads"]),
                f"{r['hit_pct']:.0f}%" if r.get("hit_pct") is not None else "—",
                f"{r['engram_ms']:.2f} ms",
            ]
            for r in layers
        ]
        lines.append(_render_table(["Layer", "GPU Wait", "SSD I/O", "Read", "Reads", "Hit%", "Engram"], l_rows, markdown=markdown))

    m4_kernels = report.get("metal4_kernels") or []
    if m4_kernels:
        lines.append("")
        lines.append(
            "#### Top Metal 4 Kernels (MTL4CounterHeap + Live FCs)"
            if markdown
            else "Top Metal 4 Kernels (MTL4CounterHeap + Live FCs):"
        )
        m4_rows = []
        for idx, k in enumerate(m4_kernels[:15], 1):
            kname = short_kernel_name(str(k.get("name", "?")), max_len=40)
            if markdown:
                kname = f"`{kname}`"
            fc_map = k.get("fc_values") or {}
            fc_str = ",".join(f"{fk}={fv}" for fk, fv in sorted(fc_map.items())) if fc_map else "—"
            if len(fc_str) > 28:
                fc_str = fc_str[:27] + "…"
            pso_tg = f"{int(k['pso_static_tg_bytes']):,} B" if k.get("pso_static_tg_bytes") is not None else "—"
            pso_thr = str(k["pso_max_threads_per_tg"]) if k.get("pso_max_threads_per_tg") is not None else "—"
            m4_rows.append([
                str(idx),
                f"{float(k.get('share', 0.0)) * 100:.2f}%",
                f"{float(k.get('seconds', 0.0)) * 1000:.2f} ms",
                str(k.get("samples", 0)),
                f"{float(k.get('avg_us', 0.0)):.1f} µs",
                pso_tg,
                pso_thr,
                fc_str,
                kname,
            ])
        lines.append(
            _render_table(
                ["#", "Share", "Total", "Calls", "Avg", "PSO TG", "MaxThr", "Live FCs", "Kernel"],
                m4_rows,
                markdown=markdown,
            )
        )

    findings = report.get("findings") or []
    if findings:
        lines.append("")
        lines.append("#### Findings" if markdown else "Findings:")
        for f in findings:
            lines.append(f"- **[{f['severity'].upper()}]** {f['message']}" if markdown else f"  - [{f['severity'].upper()}] {f['message']}")

    if report.get("perfetto_path"):
        lines.append("")
        lines.append(f"Perfetto trace: `{report['perfetto_path']}` (open in https://ui.perfetto.dev)" if markdown else f"Perfetto trace: {report['perfetto_path']}")

    tel = report.get("telemetry") or {}
    if tel.get("available"):
        idle_excl = int(tel.get("idle_samples_excluded") or 0)
        idle_note = f", excluded {idle_excl} idle/load sample(s)" if idle_excl > 0 else ""
        lines.append(
            f"Thermal/Clock: active median {tel.get('gpu_mhz_median')} MHz "
            f"(min {tel.get('gpu_mhz_min')} MHz{idle_note}), "
            f"GPU {tel.get('gpu_temp_start_c')}→{tel.get('gpu_temp_peak_c')}°C, "
            f"CPU peak {tel.get('cpu_temp_peak_c')}°C"
        )
    return "\n".join(lines)
