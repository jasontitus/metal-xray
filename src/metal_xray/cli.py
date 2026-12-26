"""Command-Line Interface (`metal-xray`) for Metal X-Ray v0.2."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from . import __version__
from .hosts import worker_hosts
from .air_analyzer import (
    _KERNEL_DEF_CHECK_RE,
    analyze_msl_source_fallback,
    audit_mlx_fast_kernel_seams,
    compile_msl_to_air,
    normalize_defines,
    normalize_include_dirs,
    parse_air_llvm_ir,
    parse_function_constants,
    prepare_msl_for_analysis,
    wrap_mlx_fast_kernel,
)
from .autotuner import check_remote_worker_status, local_gpu_lock_is_free, local_worker_hygiene, reflect_pso_local, run_probe_local, run_probe_on_remote_mac
from .chip_profiles import APPLE_SILICON_PROFILES, resolve_chip_profile
from .cost_model import (
    evaluate_kernel_cost,
    render_compact_turn2_digest,
    render_synthesis_dossier,
    render_turn1_guardrails,
)
from .diff_tester import default_dims, run_differential_micro_fuzz
from .fusion_planner import OpNode, SubgraphDAG, TensorEdge, plan_subgraph_fusion, render_fusion_plan_dossier
from .source_loader import load_metal_source


def _load_json_arg(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    p = Path(raw)
    try:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    except OSError:
        pass
    return json.loads(raw)


def _dims_arg(raw: str | None) -> list[str] | None:
    """--dims as a list; None if the option was not given."""
    return None if raw is None else [name.strip() for name in raw.split(",") if name.strip()]


def _load_optional_json_arg(raw: str | None, flag: str) -> Any:
    if raw is None:
        return None
    if not raw.strip():
        raise ValueError(f"{flag} must not be empty")
    return _load_json_arg(raw, None)


def cmd_analyze(args: argparse.Namespace) -> int:
    raw_code = load_metal_source(args.kernel, zig_symbol=args.zig_symbol, cpp_symbol=getattr(args, "cpp_symbol", None))
    chip = resolve_chip_profile(args.chip)
    mlx_in_raw = getattr(args, "mlx_inputs", None)
    mlx_out_raw = getattr(args, "mlx_outputs", None)
    mlx_audit_flag = bool(getattr(args, "mlx_audit", False))
    metal4_audit_flag = bool(getattr(args, "metal4_audit", False))
    metal4_seam_report: dict[str, Any] | None = None
    mlx_targs = _load_optional_json_arg(getattr(args, "mlx_template_args", None), "--mlx-template-args")
    if mlx_targs is not None and not isinstance(mlx_targs, dict):
        raise ValueError("--mlx-template-args must be a JSON object")
    mlx_in_dtypes = _load_optional_json_arg(getattr(args, "mlx_input_dtypes", None), "--mlx-input-dtypes")
    if mlx_in_dtypes is not None and not isinstance(mlx_in_dtypes, dict):
        raise ValueError("--mlx-input-dtypes must be a JSON object")
    mlx_out_dtypes = _load_optional_json_arg(getattr(args, "mlx_output_dtypes", None), "--mlx-output-dtypes")
    if mlx_out_dtypes is not None and not isinstance(mlx_out_dtypes, dict):
        raise ValueError("--mlx-output-dtypes must be a JSON object")
    mlx_hdr_raw = getattr(args, "mlx_header", None)
    mlx_hdr = ""
    if mlx_hdr_raw:
        hdr_p = Path(mlx_hdr_raw)
        try:
            mlx_hdr = hdr_p.read_text(encoding="utf-8") if hdr_p.is_file() else str(mlx_hdr_raw)
        except OSError:
            mlx_hdr = str(mlx_hdr_raw)
    has_mlx_wrap = (
        any(x is not None for x in (mlx_in_raw, mlx_out_raw, mlx_targs, mlx_in_dtypes, mlx_out_dtypes, mlx_hdr_raw))
        or mlx_audit_flag
    )
    mlx_seam_report: dict[str, Any] | None = None
    in_names: list[str] = []
    out_names: list[str] = []
    k_entry: str | None = args.function
    if has_mlx_wrap:
        from .msl_source import mask_noncode

        if _KERNEL_DEF_CHECK_RE.search(mask_noncode(raw_code)):
            raise ValueError("MLX kernel wrapping/auditing expects a headerless MLX body, not standalone MSL")
        in_names = [s.strip() for s in (mlx_in_raw or "").split(",") if s.strip()]
        out_names = [s.strip() for s in (mlx_out_raw or "").split(",") if s.strip()]
        if not out_names:
            raise ValueError("MLX kernel wrapping/auditing requires --mlx-outputs")
        k_entry = args.function or "mlx_fast_kernel_entry"
        code = wrap_mlx_fast_kernel(
            raw_code,
            kernel_name=k_entry,
            input_names=in_names,
            output_names=out_names,
            template_args=mlx_targs,
            header_source=mlx_hdr,
            input_dtypes=mlx_in_dtypes,
            output_dtypes=mlx_out_dtypes,
        )
    else:
        code = raw_code
    dispatch = _load_json_arg(args.dispatch, {"threads": [128, 1, 1], "grid": [64, 1, 1]})
    if metal4_audit_flag:
        from .metal4_audit import audit_metal4_kernel_seams
        metal4_seam_report = audit_metal4_kernel_seams(code, metal_std=chip.metal_std, dispatch=dispatch)
    workloads = _load_json_arg(args.workloads, [{"M": 64, "N": 1024, "K": 1024}])
    include_dirs = normalize_include_dirs(getattr(args, "include_dirs", None))
    defines = normalize_defines(getattr(args, "defines", None))
    fc_json = _load_optional_json_arg(getattr(args, "fc_json", None), "--fc-json")
    capture_fc_arg = getattr(args, "capture_fc", None)
    fc_source: str | None = None
    capture_fc_detail: dict[str, Any] | None = None
    explicit_fc_override: dict[int, bool | int | float] = {}
    if capture_fc_arg is not None or (
        isinstance(fc_json, dict) and (
            ("pipelines" in fc_json and isinstance(fc_json.get("pipelines"), (dict, list)))
            or (fc_json and all(isinstance(v, dict) for v in fc_json.values()))
        )
    ):
        from .msl_source import mask_noncode
        from .trace_analyzer import (
            _KERNEL_DEF_RE,
            _resolve_kernel_fc,
            capture_tie_is_resolved,
            capture_unsupported_is_resolved,
            inspect_capture_function_constants,
            parse_trace_function_constants,
            resolve_tied_capture_constants,
        )
        cap_inspected: dict[str, dict[str, Any]] = {}
        is_cap_json = isinstance(fc_json, dict) and "pipelines" in fc_json and isinstance(fc_json.get("pipelines"), (dict, list))
        if capture_fc_arg is not None:
            cap_inspected.update(inspect_capture_function_constants(capture_fc_arg))
        elif is_cap_json:
            cap_inspected.update(inspect_capture_function_constants(fc_json))
        global_fc, per_kernel_fc = parse_trace_function_constants(
            getattr(args, "fc_items", None),
            fc_json,
            capture_fc=capture_fc_arg,
        )
        _, explicit_per_kernel = parse_trace_function_constants(
            getattr(args, "fc_items", None),
            None if is_cap_json else fc_json,
            capture_fc=None,
        )
        cap_keys = {
            k for k, info in cap_inspected.items()
            if not info.get("ambiguous_tie") and info.get("selected_constants") is not None
        } - set(explicit_per_kernel)
        target_name = args.function
        if not target_name:
            k_names = [m.group(1) for m in _KERNEL_DEF_RE.finditer(mask_noncode(code))]
            if len(k_names) == 1:
                target_name = k_names[0]
        if target_name:
            sep_i = target_name.find("__", 1)
            stem_t = target_name[:sep_i] if sep_i > 0 else target_name
            capture_fc_detail = next((cap_inspected[ck] for ck in (target_name, stem_t) if ck in cap_inspected), None)
            fc_values, fc_source = _resolve_kernel_fc(target_name, target_name, global_fc, per_kernel_fc, capture_keys=cap_keys)
            explicit_fc_override, _ = _resolve_kernel_fc(target_name, target_name, global_fc, explicit_per_kernel, capture_keys=set())
        elif len(cap_inspected) == 1 and not global_fc:
            only_fn, only_detail = next(iter(cap_inspected.items()))
            capture_fc_detail = only_detail
            if only_fn in per_kernel_fc:
                fc_values = dict(per_kernel_fc[only_fn])
                fc_source = "capture"
            else:
                fc_values = {}
            explicit_fc_override = dict(explicit_per_kernel.get(only_fn, {}))
        elif len(per_kernel_fc) == 1 and not global_fc:
            fc_values = dict(next(iter(per_kernel_fc.values())))
            fc_source = "per_kernel_json"
            explicit_fc_override = dict(fc_values)
        else:
            fc_values = global_fc
            fc_source = "cli" if global_fc else None
            explicit_fc_override = dict(global_fc)
        if capture_fc_detail is not None:
            resolved_tie_cli = resolve_tied_capture_constants(capture_fc_detail, explicit_fc_override)
            if resolved_tie_cli is not None:
                fc_values = resolved_tie_cli
                fc_source = "capture+cli"
                capture_fc_detail = {**capture_fc_detail, "tie_resolved": True}
    else:
        from .trace_analyzer import capture_tie_is_resolved, capture_unsupported_is_resolved
        fc_values = parse_function_constants(getattr(args, "fc_items", None), fc_json)
        explicit_fc_override = dict(fc_values)
        fc_source = "cli" if fc_values else None

    prep_info: dict[str, Any] = {}
    effective_code = code
    out_fmt = getattr(args, "output_format", "json")
    mat_unset_cli = bool(fc_source and fc_source.split("+", 1)[0] in ("capture", "per_kernel_json", "timeline_m4"))
    target_fn = k_entry if has_mlx_wrap else args.function
    if has_mlx_wrap and mlx_audit_flag:
        mlx_seam_report = audit_mlx_fast_kernel_seams(
            raw_code,
            kernel_name=k_entry or "mlx_fast_kernel_entry",
            input_names=in_names,
            output_names=out_names,
            template_args=mlx_targs,
            header_source=mlx_hdr,
            input_dtypes=mlx_in_dtypes,
            output_dtypes=mlx_out_dtypes,
            metal_std=chip.metal_std,
            allow_remote=not args.offline,
            include_dirs=include_dirs,
            defines=defines,
            function_constants=fc_values,
            materialize_unset_optionals=mat_unset_cli,
        )
    if include_dirs or defines or fc_values or fc_source is not None:
        prepared, prep_info, prep_err = prepare_msl_for_analysis(
            code,
            metal_std=chip.metal_std,
            include_dirs=include_dirs,
            defines=defines,
            function_constants=fc_values,
            materialize_unset_optionals=mat_unset_cli,
            allow_remote=not args.offline,
        )
        if prepared is None:
            air = analyze_msl_source_fallback(
                code,
                target_fn,
                backend_tag="compile_failed",
                metal_std=chip.metal_std,
                compile_error=prep_err,
            )
            est = evaluate_kernel_cost(air, dispatch, workloads, chip, family=args.family)
            if getattr(args, "summary", False) or out_fmt != "json":
                from .reporting import format_analyze_report
                from .trace_analyzer import compact_air_summary
                out_err: dict[str, Any] = {
                    "backend": "compile_failed",
                    "compile_error": prep_err,
                    "summary": compact_air_summary(air),
                }
                if prep_info:
                    out_err["preprocessing"] = prep_info
                if mlx_seam_report is not None:
                    out_err["mlx_seam_audit"] = mlx_seam_report
                if metal4_seam_report is not None:
                    out_err["metal4_seam_audit"] = metal4_seam_report
                if out_fmt == "json":
                    print(json.dumps(out_err, indent=2))
                else:
                    print(format_analyze_report(out_err, fmt=out_fmt))
                return 2
            out = {
                "backend": "compile_failed",
                "compile_error": prep_err,
                "air_profile": air.to_dict(),
                "cost_estimate": est.to_dict(),
            }
            if prep_info:
                out["preprocessing"] = prep_info
            if mlx_seam_report is not None:
                out["mlx_seam_audit"] = mlx_seam_report
            if metal4_seam_report is not None:
                out["metal4_seam_audit"] = metal4_seam_report
            print(json.dumps(out, indent=2))
            return 2
        effective_code = prepared

    ir_txt, backend, err = compile_msl_to_air(effective_code, metal_std=chip.metal_std, allow_remote=not args.offline)
    air = (
        parse_air_llvm_ir(ir_txt, function_name=target_fn, backend_tag=backend, metal_std=chip.metal_std, original_msl=effective_code)
        if ir_txt else analyze_msl_source_fallback(effective_code, target_fn, backend_tag=backend, metal_std=chip.metal_std, compile_error=err)
    )
    tie_blocked = not capture_tie_is_resolved(capture_fc_detail, explicit_fc_override)
    unsup_blocked = not capture_unsupported_is_resolved(capture_fc_detail, explicit_fc_override)
    zero_blocked = bool(capture_fc_detail is not None and capture_fc_detail.get("zero_dispatches") and not explicit_fc_override)
    if tie_blocked:
        air.eligible_for_ranking = False
        air.limitations.append(
            "CAPTURE_FC_AMBIGUOUS_TIE: capture contains tied top specialization dispatch counts; "
            "pass --fc explicitly before ranking."
        )
    elif unsup_blocked and capture_fc_detail is not None:
        air.eligible_for_ranking = False
        air.limitations.append(
            f"CAPTURE_FC_UNSUPPORTED_ENCODING: {capture_fc_detail['unsupported_encoding']}; pass --fc explicitly."
        )
    elif zero_blocked:
        air.eligible_for_ranking = False
        air.limitations.append(
            "CAPTURE_FC_ZERO_DISPATCHES: capture recorded 0 dispatches for this kernel; pass --fc explicitly."
        )
    pso_skipped_reason: str | None = None
    if args.reflect_pso:
        if not air.available:
            pso_skipped_reason = "AIR_UNAVAILABLE"
        elif air.unspecialized_fc:
            pso_skipped_reason = "UNSPECIALIZED_FC"
        else:
            from .autotuner import apply_verified_pso_reflection
            eff_fast_math = bool(air.compile_provenance.get("fast_math", True))
            pso = reflect_pso_local(
                effective_code,
                [{"label": "default", "threads": [1, 1, 1]}],
                function_name=air.function_name,
                metal_std=air.metal_std,
                fast_math=eff_fast_math,
                defines=defines,
            )
            pso_skipped_reason = apply_verified_pso_reflection(
                air,
                pso,
                expected_metal_std=air.metal_std,
                expected_fast_math=eff_fast_math,
                expected_defines=defines,
                target_chip_family=chip.gpu_family,
            )

    est = evaluate_kernel_cost(air, dispatch, workloads, chip, family=args.family)
    if getattr(args, "summary", False) or out_fmt != "json":
        from .reporting import format_analyze_report
        from .trace_analyzer import compact_air_summary
        out: dict[str, Any] = {
            "backend": backend,
            "chip": chip.chip_id,
            "compile_error": err if not ir_txt else None,
            "summary": compact_air_summary(air),
        }
        if prep_info:
            out["preprocessing"] = prep_info
        if capture_fc_detail is not None:
            out["capture_fc"] = capture_fc_detail
        if pso_skipped_reason:
            out["pso_skipped_reason"] = pso_skipped_reason
        if air.pso_reflection_device:
            out["pso_reflection_device"] = air.pso_reflection_device
        if mlx_seam_report is not None:
            out["mlx_seam_audit"] = mlx_seam_report
        if metal4_seam_report is not None:
            out["metal4_seam_audit"] = metal4_seam_report
        if out_fmt == "json":
            print(json.dumps(out, indent=2))
        else:
            print(format_analyze_report(out, fmt=out_fmt))
        seam_ok = (mlx_seam_report is None or bool(mlx_seam_report.get("ok") and mlx_seam_report.get("all_seams_safe"))) and (metal4_seam_report is None or bool(metal4_seam_report.get("ok")))
        return 0 if (
            air.available
            and seam_ok
            and not tie_blocked
            and not unsup_blocked
            and not zero_blocked
            and not (pso_skipped_reason and pso_skipped_reason != "UNSPECIALIZED_FC")
        ) else 2
    out = {
        "backend": backend,
        "chip": chip.chip_id,
        "compile_error": err if not ir_txt else None,
        "air_profile": air.to_dict(),
        "cost_estimate": est.to_dict(),
    }
    if prep_info:
        out["preprocessing"] = prep_info
    if capture_fc_detail is not None:
        out["capture_fc"] = capture_fc_detail
    if pso_skipped_reason:
        out["pso_skipped_reason"] = pso_skipped_reason
    if air.pso_reflection_device:
        out["pso_reflection_device"] = air.pso_reflection_device
    if mlx_seam_report is not None:
        out["mlx_seam_audit"] = mlx_seam_report
    if metal4_seam_report is not None:
        out["metal4_seam_audit"] = metal4_seam_report
    print(json.dumps(out, indent=2))
    seam_ok = (mlx_seam_report is None or bool(mlx_seam_report.get("ok") and mlx_seam_report.get("all_seams_safe"))) and (metal4_seam_report is None or bool(metal4_seam_report.get("ok")))
    return 0 if air.available and est.eligible_for_ranking and seam_ok else 2


def cmd_analyze_trace(args: argparse.Namespace) -> int:
    from .reporting import format_trace_analysis_report
    from .trace_analyzer import analyze_trace_hotspots, parse_trace_function_constants
    fc_json = _load_optional_json_arg(getattr(args, "fc_json", None), "--fc-json")
    is_cap_fc_json = isinstance(fc_json, dict) and "pipelines" in fc_json and isinstance(fc_json.get("pipelines"), (dict, list))
    fc_values, per_kernel_fc = parse_trace_function_constants(
        getattr(args, "fc_items", None),
        None if is_cap_fc_json else fc_json,
    )
    eff_capture_fc = getattr(args, "capture_fc", None)
    if eff_capture_fc is None and is_cap_fc_json:
        eff_capture_fc = fc_json
    out_fmt = getattr(args, "output_format", "json")
    report = analyze_trace_hotspots(
        args.trace,
        args.source_dirs,
        top=args.top,
        min_share=args.min_share,
        chip_id=args.chip,
        include_dirs=args.include_dirs,
        defines=args.defines,
        function_constants=fc_values or None,
        per_kernel_fc=per_kernel_fc or None,
        capture_fc=eff_capture_fc,
        reflect_pso=args.reflect_pso,
        allow_remote=not args.offline,
        pid=args.pid,
        start_after=args.start_after,
        end_before=args.end_before,
        phase=getattr(args, "phase", None),
        summary_only=args.summary or out_fmt != "json",
    )
    if getattr(args, "report_md", None):
        md_path = Path(args.report_md).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_trace_analysis_report(report, fmt="markdown") + "\n", encoding="utf-8")
    if out_fmt == "json":
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_trace_analysis_report(report, fmt=out_fmt))
    return 0 if report.get("analyzed_count", 0) > 0 else 2


def cmd_engine_explore(args: argparse.Namespace) -> int:
    from .engine_explore import explore, format_markdown, plan_template

    if args.template:
        if (args.timeline is not None or args.profile is not None or args.start_after is not None
                or args.end_before is not None or args.output_format != "json"):
            raise ValueError("--template produces a blank JSON plan without evidence or window options")
        print(json.dumps(plan_template(), indent=2))
        return 0
    report = explore(args.plan, timeline=args.timeline, profile=args.profile,
                     start_after=args.start_after, end_before=args.end_before)
    print(format_markdown(report) if args.output_format == "markdown" else json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_stream_analyze(args: argparse.Namespace) -> int:
    from .reporting import format_stream_report
    from .stream_xray import analyze_stream_timeline, export_perfetto_trace, parse_timeline_jsonl
    events = parse_timeline_jsonl(Path(args.timeline), start_after=args.start_after, end_before=args.end_before)
    report = analyze_stream_timeline(events, nvme_ceiling_gbs=args.nvme_ceiling_gbs)
    if args.perfetto and events:
        pf = export_perfetto_trace(events, args.perfetto)
        report["perfetto_path"] = str(pf)
    if args.report_md:
        md_path = Path(args.report_md).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_stream_report(report, fmt="markdown") + "\n", encoding="utf-8")
    if args.output_format == "json":
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_stream_report(report, fmt=args.output_format))
    return 0 if report.get("ok") else 2


def cmd_dispatch_profile(args: argparse.Namespace) -> int:
    from .dispatch_profile import render_dispatch_markdown, run_dispatch_profile

    cmd = list(args.command or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("dispatch-profile requires a target command (e.g. metal-xray dispatch-profile -- python3 script.py)")

    report, exit_code = run_dispatch_profile(
        cmd,
        per_op=bool(args.per_op),
        chip=args.chip,
        keep_raw=bool(args.keep_raw),
    )
    md_text = render_dispatch_markdown(report, top_n=args.top)
    if args.json_out:
        json_path = Path(args.json_out).expanduser()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.md_out:
        md_path = Path(args.md_out).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding="utf-8")
    if args.output_format == "json":
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(md_text, end="")
    return exit_code


def cmd_stream_profile(args: argparse.Namespace) -> int:
    from .reporting import format_stream_report
    from .stream_xray import stream_profile
    report = stream_profile(
        args.manifest,
        args.output,
        prompt=args.prompt,
        seconds=args.seconds,
        max_tokens=args.max_tokens,
        start_after=args.start_after,
        end_before=args.end_before,
        thermal_gate_c=args.thermal_gate,
        use_xctrace=args.xctrace,
        dispatch_mode=getattr(args, "dispatch_mode", None),
        nvme_ceiling_gbs=args.nvme_ceiling_gbs,
        perfetto_path=args.perfetto,
    )
    if args.report_md:
        md_path = Path(args.report_md).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_stream_report(report, fmt="markdown") + "\n", encoding="utf-8")
    if args.output_format == "json":
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_stream_report(report, fmt=args.output_format))
    return 0 if report.get("ok") else 2


def cmd_dossier(args: argparse.Namespace) -> int:
    cpp_sym = getattr(args, "cpp_symbol", None)
    code = load_metal_source(args.kernel, zig_symbol=args.zig_symbol, cpp_symbol=cpp_sym) if args.kernel else ""
    if args.zig_symbol is not None and not args.kernel:
        raise ValueError("--zig-symbol requires --kernel")
    if cpp_sym is not None and not args.kernel:
        raise ValueError("--cpp-symbol requires --kernel")
    chips = [c.strip() for c in args.chips.split(",") if c.strip()]
    if not chips:
        raise ValueError("at least one chip is required")
    if args.phase != "turn1" and not args.kernel:
        raise ValueError("--kernel is required for turn2 and full dossiers")
    dispatch = _load_json_arg(args.dispatch, {"threads": [128, 1, 1], "grid": [64, 1, 1]})
    workloads = _load_json_arg(args.workloads, [{"M": 64, "N": 1024, "K": 1024}])

    if args.phase == "turn1":
        print(render_turn1_guardrails(chips[0], family=args.family))
    elif args.phase == "turn2":
        print(render_compact_turn2_digest(code, dispatch, workloads, chips[0], family=args.family, function_name=args.function, require_available=True, allow_remote=not args.offline))
    else:
        print(render_synthesis_dossier(code, dispatch, workloads, chips, family=args.family, function_name=args.function, require_available=True, allow_remote=not args.offline))
    return 0


def cmd_diff_test(args: argparse.Namespace) -> int:
    base_code = load_metal_source(args.baseline, zig_symbol=args.baseline_zig_symbol, cpp_symbol=getattr(args, "baseline_cpp_symbol", None))
    cand_code = load_metal_source(args.candidate, zig_symbol=args.candidate_zig_symbol, cpp_symbol=getattr(args, "candidate_cpp_symbol", None))
    base_disp = _load_json_arg(args.base_dispatch, {"threads": [64, 1, 1], "grid": ["ceil_div(N, 64)", 1, 1]})
    cand_disp = _load_json_arg(args.cand_dispatch, base_disp)
    params_abi = _load_json_arg(args.params_abi, None)
    workload = _load_json_arg(args.workload, None)
    cases = _load_json_arg(args.cases, None)
    dims = _dims_arg(args.dims)
    if dims is None:
        first_case = cases[0] if isinstance(cases, list) and cases else None
        dims = default_dims(first_case if workload is None else workload)
    hosts = _host_list(args.hosts)

    verdict = run_differential_micro_fuzz(
        base_code,
        base_disp,
        [{"label": "candidate", "code": cand_code, "dispatch": cand_disp}],
        function_name=args.function,
        params_abi=params_abi,
        dims=dims,
        preferred_hosts=hosts,
        atol=args.atol,
        rtol=args.rtol,
        output_elements=args.output_elements,
        sample_workload=workload,
        buffer_elements={int(k): v for k, v in _load_json_arg(args.buffer_elements, {}).items()},
        representative_cases=cases,
        work_contract=_load_json_arg(args.work, None),
        check_nonfinite=bool(getattr(args, "check_nonfinite", False)),
        check_unaligned_slices=bool(getattr(args, "check_unaligned", False)),
    )
    out_dict = verdict.to_dict()
    if getattr(args, "llm_feedback", False):
        from .diff_tester import format_diff_test_llm_feedback
        out_dict["llm_feedback"] = format_diff_test_llm_feedback(
            verdict,
            baseline_source=base_code,
            candidate_source=cand_code,
            function_name=args.function,
            min_speedup=float(getattr(args, "min_speedup", 1.15)),
        )
    print(json.dumps(out_dict, indent=2))
    if not verdict.ok:
        return 130 if verdict.bug_category == "INTERRUPTED" else 2
    return 0 if verdict.parity_passed else 2


def cmd_plan_fusion(args: argparse.Namespace) -> int:
    spec = _load_json_arg(args.dag_json, {})
    tensors = {
        k: TensorEdge(
            name=k,
            shape=v["shape"],
            dtype_bytes=float(v.get("dtype_bytes", 2.0)),
            is_graph_input=bool(v.get("is_graph_input", False)),
            is_graph_output=bool(v.get("is_graph_output", False)),
        )
        for k, v in (spec.get("tensors") or {}).items()
    }
    ops = [OpNode(**op) for op in (spec.get("ops") or [])]
    dag = SubgraphDAG(name=spec.get("name", "subgraph"), seq_len=int(spec.get("seq_len", 1)), tensors=tensors, ops=ops)
    if args.json:
        chips = [c.strip() for c in args.chip.split(",") if c.strip()]
        if not chips:
            raise ValueError("at least one chip is required")
        plan = plan_subgraph_fusion(dag, chips[0]) if len(chips) == 1 else None
        print(json.dumps(plan.to_dict() if plan else {c: plan_subgraph_fusion(dag, c).to_dict() for c in chips}, indent=2))
    else:
        chips = [c.strip() for c in args.chip.split(",") if c.strip()]
        print(render_fusion_plan_dossier(dag, chips))
    return 0


def _host_list(raw: str | None) -> tuple[str, ...]:
    """An explicit --hosts list, or the configured worker hosts."""
    if raw is None:
        return worker_hosts()
    return tuple(h.strip() for h in raw.split(",") if h.strip())


def cmd_worker_status(args: argparse.Namespace) -> int:
    hosts = list(_host_list(args.hosts))
    report: dict[str, Any] = {}
    local_hygiene = local_worker_hygiene()
    local_dev: dict[str, Any] = {}
    try:
        dres = run_probe_local({"mode": "device_info"}, require_free_lock=False)
        if dres.get("ok"):
            local_dev = dres.get("device") or {}
    except Exception as exc:
        local_dev = {"error": str(exc)}
    report["local"] = {**local_hygiene, "device": local_dev}

    for h in hosts:
        if h == "local":
            continue
        st = check_remote_worker_status(h)
        if st.get("reachable") and args.deep_device_info:
            try:
                dres = run_probe_on_remote_mac(h, {"mode": "device_info"}, require_free_lock=False)
                st["device"] = dres.get("device")
            except Exception as exc:
                st["device_error"] = str(exc)
        report[h] = st
    print(json.dumps(report, indent=2))
    return 0


def cmd_evidence(args: argparse.Namespace) -> int:
    if args.cmd == "experiment":
        from .experiments import run_experiment
        report = run_experiment(args.manifest, args.output)
    elif args.cmd == "abba":
        from .measurement import controlled_compare
        report = controlled_compare(_load_json_arg(args.request, {}), host=args.host, rounds=args.rounds)
    elif args.cmd == "workload":
        from .workload import analyze_workload
        report = analyze_workload(args.manifest)
    elif args.cmd == "probe":
        from .search import run_probe
        report = run_probe(args.manifest, args.output)
    elif args.cmd == "rank-hypotheses":
        from .search import rank_hypotheses
        report = rank_hypotheses(args.manifest)
    else:
        from .search import evaluate_search
        report = evaluate_search(args.manifest)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get("ok", True) and report.get("status") not in ("failed", "unavailable", "error") else 2


def cmd_counters(args: argparse.Namespace) -> int:
    payload = _load_json_arg(args.request, {})
    if not isinstance(payload, dict):
        raise ValueError("counter request must be a JSON object")
    payload["diagnostic_counters"] = True
    if args.counter_set:
        payload["counter_set"] = args.counter_set
    result = run_probe_local(payload) if args.host == "local" else run_probe_on_remote_mac(args.host, payload)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("ok") and result.get("counters", {}).get("available") else 2


def cmd_capture(args: argparse.Namespace) -> int:
    from .capture import capture_command, prepare_capture, replay_capture, validate_capture
    if args.cmd == "capture-prepare":
        report = prepare_capture(args.backend, args.source, args.output, engine=args.engine)
    elif args.cmd == "capture-run":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        report = capture_command(command, args.output, backend=args.backend, match=args.match,
                                 dispatches=args.dispatches, max_bytes=args.max_bytes,
                                 timeout=args.timeout, cwd=args.cwd, checkpoints=args.checkpoints, phase=args.phase)
    elif args.cmd == "capture-validate":
        capture = validate_capture(args.bundle)
        report = {"ok": True, "backend": capture["backend"], "dispatches": len(capture["steps"]),
                  "scope": "capture integrity and replay schema; not execution or performance"}
    elif args.cmd == "capture-replay":
        report = replay_capture(args.bundle, candidate_source=args.candidate_source,
                                candidate_manifest=args.candidate_manifest, pipeline=args.pipeline,
                                repeats=args.repeats, math_mode=args.math_mode,
                                tolerance=_load_optional_json_arg(args.tolerance, "--tolerance"))
    else:
        from .engine_adapter import capture_engine
        report = capture_engine(args.manifest, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get("ok") is True and report.get("correctness_eligible", True) is True else 2


def cmd_engine_workflow(args: argparse.Namespace) -> int:
    if args.cmd == "optimize-engines":
        from .optimization_campaign import run_campaign
        import warnings
        output_available = True

        def progress(event):
            nonlocal output_available
            if not output_available:
                return
            line = json.dumps(event, allow_nan=False)
            try:
                print(line, flush=True)
            except (OSError, ValueError):
                output_available = False
                warnings.warn("Progress output unavailable; execution continues with retained evidence.",
                              RuntimeWarning)

        report = run_campaign(args.manifest, args.output, resume=args.resume, on_progress=progress)
        return 0 if report["ok"] else 2
    if args.cmd == "pick":
        from .pick import pick, pick_across_hosts
        if getattr(args, "hosts", None) and args.host:
            raise ValueError("Specify either --host or --hosts, not both")
        if getattr(args, "hosts", None):
            host_list = [h.strip() for h in args.hosts.split(",") if h.strip()]
            report = pick_across_hosts(
                args.manifest, host_list,
                cache_path=args.cache, force=args.force,
                rounds=args.rounds, repeats=args.repeats, warmup=args.warmup,
                lock_max_min=args.lock_max_min, timeout_s=args.timeout,
                require_free_lock=args.require_free_lock, allow_contended=args.allow_contended,
            )
        else:
            try:
                report = pick(args.manifest, cache_path=args.cache, force=args.force, host=args.host,
                              rounds=args.rounds, repeats=args.repeats, warmup=args.warmup,
                              lock_max_min=args.lock_max_min, timeout_s=args.timeout,
                              require_free_lock=args.require_free_lock, allow_contended=args.allow_contended)
            except ValueError as exc:
                if not getattr(args, "llm_feedback", False):
                    raise
                from .pick import format_pick_llm_feedback
                report = {"ok": False, "error": str(exc), "llm_feedback": format_pick_llm_feedback(None, error_message=str(exc))}
                print(json.dumps(report, indent=2, allow_nan=False))
                return 2
        if getattr(args, "llm_feedback", False) and "llm_feedback" not in report:
            from .pick import format_pick_llm_feedback
            report["llm_feedback"] = format_pick_llm_feedback(report)
        if getattr(args, "emit_xray_trace", None) and report.get("ok") and "winner" in report:
            from .ir_vault import append_ir_vault_record
            from .pick import _source as _pk_src, _variants as _pk_vars, load_spec as _pk_load
            doc_p, base_p = _pk_load(args.manifest)
            src_p = _pk_src(doc_p, base_p)
            vars_p = _pk_vars(doc_p)
            win_lbl = report.get("winner")
            base_lbl = report.get("baseline_label")
            win_var = next((v for v in vars_p if v.get("label") == win_lbl), None)
            base_var = next((v for v in vars_p if v.get("label") == base_lbl), vars_p[0])
            ident_p = report.get("identity") or {}
            report["ir_vault"] = append_ir_vault_record(
                args.emit_xray_trace,
                domain="metal",
                task_id=str(doc_p.get("id") or "pick_task"),
                baseline_code=f"// variant={base_lbl} fn={base_var.get('function_name')} constants={base_var.get('constants')}\n" + src_p,
                winner_code=f"// variant={win_lbl} fn={(win_var or {}).get('function_name')} constants={(win_var or {}).get('constants')}\n" + src_p if win_lbl != base_lbl else src_p,
                speedup_x=float(report.get("speedup_vs_baseline") or 1.0),
                parity_passed=True,
                bit_exact=(float(doc_p.get("atol", 0.0)) == 0.0 and float(doc_p.get("rtol", 0.0)) == 0.0),
                contended=bool(report.get("contended")),
                split=getattr(args, "trace_split", "unspecified_quarantine"),
                hardware_id=str(ident_p.get("name") or "apple_gpu"),
                source_path=str(doc_p.get("source_file") or args.manifest),
                function_name=str((win_var or base_var).get("function_name") or ""),
                forensics={"variants": report.get("variants")},
            )
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report.get("ok") else 2
    if args.cmd == "optimize-engine":
        from .optimization_coordinator import run_optimization
        report = run_optimization(args.manifest, args.output, resume=args.resume)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["ok"] else 2
    if args.cmd == "capture-benchmark":
        from .capture_benchmark import controlled_compare_capture
        report = controlled_compare_capture(args.bundle, candidate_source=args.candidate_source,
                                            pipeline=args.pipeline, rounds=args.rounds,
                                            provenance_manifest=args.provenance,
                                            candidate_output=args.candidate_output,
                                            candidate_manifest=args.candidate_manifest,
                                            math_mode=args.math_mode,
                                            tolerance=_load_optional_json_arg(args.tolerance, "--tolerance"))
    elif args.cmd == "engine-benchmark":
        from .engine_benchmark import run_served_experiment
        report = run_served_experiment(args.manifest, args.output)
    elif args.cmd == "engine-profile":
        from .engine_profile import ProfileConfig, profile_engine
        report = profile_engine(args.manifest, args.output,
                                ProfileConfig(seconds=args.seconds, native_metal=args.native_metal))
    elif args.cmd == "shader-profile":
        from .engine_profile import shader_profile
        sp_kwargs: dict[str, Any] = {"max_tokens": args.max_tokens}
        if args.start_after is not None:
            sp_kwargs["start_after"] = args.start_after
        if args.end_before is not None:
            sp_kwargs["end_before"] = args.end_before
        if args.bucket_seconds is not None:
            sp_kwargs["bucket_seconds"] = args.bucket_seconds
        if args.metal3_counters:
            sp_kwargs["metal3_counters"] = True
        if args.thermal_gate is not None:
            sp_kwargs["thermal_gate_c"] = args.thermal_gate
        report = shader_profile(args.manifest, args.output, args.prompt, args.seconds, **sp_kwargs)
    elif args.cmd == "capture-corpus":
        from .capture_corpus import run_corpus
        report = run_corpus(args.manifest, args.output)
    elif args.cmd == "capture-search":
        from .capture_search import run_capture_search
        report = run_capture_search(args.manifest, args.output, database=args.database)
    elif args.cmd == "engine-build":
        from .engine_build import run_recipe
        report = run_recipe(args.manifest, args.output)
    elif args.cmd == "capture-seal":
        from .capture_provenance import seal_from_manifest
        report = seal_from_manifest(args.manifest, args.output)
    else:
        from .capture_provenance import prepare_candidate
        report = prepare_candidate(args.manifest, args.source, args.output)
    report = {"ok": True, **report}
    if args.cmd == "shader-profile":
        from .reporting import format_shader_profile_report
        if getattr(args, "report_md", None):
            md_path = Path(args.report_md).expanduser()
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(format_shader_profile_report(report, fmt="markdown") + "\n", encoding="utf-8")
        out_fmt = getattr(args, "output_format", "json")
        if out_fmt != "json":
            print(format_shader_profile_report(report, fmt=out_fmt))
            return 0 if report["ok"] is True else 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["ok"] is True else 2


def cmd_llmprobe(args: argparse.Namespace) -> int:
    from .llmprobe_runner import probe_live_endpoint, run_llmprobe_abba
    if args.url:
        if args.baseline_cmd or args.candidate_cmd:
            raise ValueError("--url cannot be combined with --baseline-cmd or --candidate-cmd")
        ep_kwargs: dict[str, Any] = {}
        if args.thermal_gate is not None:
            ep_kwargs["thermal_gate_c"] = args.thermal_gate
        report = probe_live_endpoint(
            args.url,
            args.output,
            model=args.model,
            rungs=args.rungs,
            runs=args.runs,
            full=args.full,
            label=args.label,
            llmprobe_cmd=args.llmprobe_cmd,
            timeout_s=args.timeout,
            **ep_kwargs,
        )
    else:
        if not (args.baseline_cmd and args.candidate_cmd):
            raise ValueError("Provide either --url (live server) or both --baseline-cmd and --candidate-cmd (owned ABBA)")
        abba_kwargs: dict[str, Any] = {}
        if args.thermal_gate is not None:
            abba_kwargs["thermal_gate_c"] = args.thermal_gate
            abba_kwargs["max_clock_drift_mhz"] = args.max_clock_drift_mhz
        report = run_llmprobe_abba(
            args.baseline_cmd,
            args.candidate_cmd,
            args.output,
            host=args.host,
            port=args.port,
            model=args.model,
            rungs=args.rungs,
            runs=args.runs,
            full=args.full,
            rounds=args.rounds,
            settle_seconds=args.settle_seconds,
            ready_timeout_s=args.ready_timeout,
            probe_timeout_s=args.timeout,
            llmprobe_cmd=args.llmprobe_cmd,
            allow_contended=args.allow_contended,
            lock_max_min=args.lock_max_min,
            isolate_home=not args.no_isolate_home,
            **abba_kwargs,
        )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get("ok") else 2


def cmd_export_adapter(args: argparse.Namespace) -> int:
    from .inkling_export import export_pack, verify_export
    if args.verify is not None:
        if args.base or args.adapter or args.out:
            raise ValueError("--verify cannot be combined with --base, --adapter, or --out")
        receipt = verify_export(Path(args.verify))
        print(json.dumps({"ok": True, "verified": str(args.verify), "serve_passes": receipt.get("serve_passes")}, indent=2))
        return 0
    if not (args.base and args.adapter and args.out):
        raise ValueError("--base, --adapter, and --out are required unless --verify is set")
    report = export_pack(
        Path(args.base),
        Path(args.adapter),
        Path(args.out),
        int(args.passes),
        allow_cross_baseline=not args.strict_baseline,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_optimize_report(args: argparse.Namespace) -> int:
    from .optimization_report import export_pr_dossier, summarize
    if args.export_pr is not None and not args.export_pr.strip():
        raise ValueError("--export-pr must not be empty")
    if args.target_relpath is not None:
        if args.export_pr is None:
            raise ValueError("--target-relpath requires --export-pr")
        if not args.target_relpath.strip():
            raise ValueError("--target-relpath must not be empty")
    summary = summarize(args.path)
    if args.export_pr is not None:
        summary["pr_dossier"] = export_pr_dossier(
            args.path, args.export_pr, target_relpath=args.target_relpath)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 2 if summary.get("ok") is False else 0


def cmd_optimize(args: argparse.Namespace) -> int:
    from .llm_optimizer import resolve_api_endpoint, run_lazy_best_of_k_metal_optimization
    base_url, api_key = resolve_api_endpoint(args.api_base, args.api_key_env)
    base_disp = _load_json_arg(args.base_dispatch, {"threads": [64, 1, 1], "grid": ["ceil_div(N, 64)", 1, 1]})
    workload = _load_json_arg(args.workload, None)
    if not isinstance(workload, dict) or not workload:
        raise ValueError("--workload JSON object is required for `metal-xray optimize`")
    buf_elems = {int(k): v for k, v in _load_json_arg(args.buffer_elements, {}).items()}
    dims = _dims_arg(args.dims)
    hosts = _host_list(args.hosts)
    report = run_lazy_best_of_k_metal_optimization(
        args.baseline,
        function_name=args.function,
        model=args.model,
        api_base=base_url,
        api_key=api_key,
        output_elements=args.output_elements,
        buffer_elements=buf_elems,
        base_dispatch=base_disp,
        workload=workload,
        representative_cases=_load_json_arg(args.cases, None),
        work_contract=_load_json_arg(args.work, None),
        params_abi=_load_json_arg(args.params_abi, None),
        dims=dims,
        k=args.k,
        turns=args.turns,
        mode=args.mode,
        max_finalists=args.max_finalists,
        min_speedup=args.min_speedup,
        atol=args.atol,
        rtol=args.rtol,
        check_nonfinite=not args.no_check_nonfinite,
        check_unaligned=not args.no_check_unaligned,
        chip=args.chip,
        hosts=hosts,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        reasoning_budget_tokens=args.reasoning_budget_tokens,
        emit_xray_trace=args.emit_xray_trace,
        trace_split=args.trace_split,
    )
    if args.out_metal and report.get("best_winner"):
        out_m = Path(args.out_metal).expanduser()
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(report["best_winner"]["code"].rstrip() + "\n", encoding="utf-8")
    if args.out_json:
        out_j = Path(args.out_json).expanduser()
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    if report.get("ok"):
        return 0
    return 130 if report.get("interrupted") else 2

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="metal-xray",
        description="Metal X-Ray: Static AIR Forensics, Multi-Silicon Cost Model, Subgraph Fusion Planner & Differential Micro-Fuzzer",
    )
    p.add_argument("--version", action="version", version=f"metal-xray {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="Compile Metal, Zig-embedded Metal, or C++/MLX Metal headers to AIR IR and evaluate AGX cost")
    pa.add_argument("kernel", help="Path to .metal, .zig, or C++/MLX header source")
    pa.add_argument("--zig-symbol", default=None, help="Unique Zig const containing MSL (auto-select if unambiguous)")
    pa.add_argument("--cpp-symbol", default=None, help="Unique C++ const/constexpr containing MSL (auto-select if unambiguous)")
    pa.add_argument("--function", default=None, help="Entry kernel function name")
    pa.add_argument("--chip", default="m5_max_40c", help=f"Chip profile (`local`, `<chip>:<N>c` override, or one of: {', '.join(APPLE_SILICON_PROFILES)})")
    pa.add_argument("--family", default="", help="Kernel family hint (e.g. quant, norm, matmul, attention)")
    pa.add_argument("--dispatch", default=None, help="Dispatch JSON string or file (`{\"threads\":[128,1,1],\"grid\":[64,1,1]}`)")
    pa.add_argument("--workloads", default=None, help="Workloads JSON list or file")
    pa.add_argument(
        "--reflect-pso", action="store_true",
        help="Query local Metal PSO thread/threadgroup limits with matching compile options (pass `--chip local`; "
             "withholds PSO limits and exits 2 if `--chip` GPU family differs from local hardware)",
    )
    pa.add_argument("-I", "--include-dir", action="append", default=[], dest="include_dirs", help="Include directory passed to `xcrun metal` (repeatable)")
    pa.add_argument("-D", "--define", action="append", default=[], dest="defines", help="Preprocessor macro definition NAME or NAME=VALUE (repeatable)")
    pa.add_argument("--fc", action="append", default=[], dest="fc_items", help="Materialize Metal function_constant INDEX=VALUE before AIR/PSO analysis (repeatable, e.g. --fc 0=64 --fc 1=8)")
    pa.add_argument("--fc-json", default=None, help="JSON object or file of global {idx: val}, per-kernel {pattern: {idx: val}}, or capture manifest pipelines")
    pa.add_argument("--capture-fc", default=None, help="Path to a metal-xray capture manifest JSON (or bundle dir) to pull live MTLFunctionConstantValues")
    pa.add_argument("--mlx-inputs", default=None, help="Comma-separated input names to wrap a headerless mx.fast.metal_kernel body")
    pa.add_argument("--mlx-outputs", default=None, help="Comma-separated output names to wrap a headerless mx.fast.metal_kernel body")
    pa.add_argument("--mlx-template-args", default=None, help="JSON object of template_args for mx.fast.metal_kernel wrapping (e.g. '{\"T\":\"bfloat16\"}')")
    pa.add_argument("--mlx-input-dtypes", default=None, help="JSON object mapping input names to MLX/MSL dtypes (e.g. '{\"u\":\"bfloat16\",\"idx\":\"uint32\"}')")
    pa.add_argument("--mlx-output-dtypes", default=None, help="JSON object mapping output names to MLX/MSL dtypes (e.g. '{\"out\":\"float32\"}')")
    pa.add_argument("--mlx-header", default=None, help="Header MSL text or file path for mx.fast.metal_kernel wrapping")
    pa.add_argument("--mlx-audit", action="store_true", help="Audit mx.fast.metal_kernel body across <8-element constant-ptr promotion, 0-D scalar-ref promotion, slice alignment, and NaN-swallow seams")
    pa.add_argument("--metal4-audit", action="store_true", help="Audit Metal 4 / MPP (`cooperative_tensor`, `matmul2d`, `metal_tensor`) includes, language standard, storage classes, and simdgroup launch bounds")
    pa.add_argument("--summary", action="store_true", help="Emit compact high-signal AIR summary JSON and exit 0 on clean compile")
    pa.add_argument("--format", choices=["json", "table", "markdown"], default="json", dest="output_format", help="Output format (default: json)")
    pa.add_argument("--offline", action="store_true", help="Disable remote SSH `xcrun metal` compiler fallback")
    pa.set_defaults(func=cmd_analyze)

    pat = sub.add_parser("analyze-trace", help="Resolve top-N hottest kernels from dispatch-profile JSON, shader-profile.json, shader-intervals.xml, or Metal 4 sushi.timeline.v1 JSONL to .metal sources and run AIR forensics")
    pat.add_argument("trace", help="Path to dispatch-profile JSON, shader-profile.json, shader-intervals.xml, or sushi.timeline.v1 .jsonl (with gpu.dispatch events)")
    pat.add_argument("--source-dir", action="append", required=True, dest="source_dirs", help="Directory or .metal file containing shader sources (repeatable)")
    pat.add_argument("--top", type=int, default=8, help="Maximum number of hottest kernels to analyze (default: 8)")
    pat.add_argument("--min-share", type=float, default=0.0, help="Minimum GPU share [0..1] to include")
    pat.add_argument("--chip", default=None, help=f"Defaults to the dispatch profile chip or m5_max_40c. Chip profile (`local`, `<chip>:<N>c` override, or one of: {', '.join(APPLE_SILICON_PROFILES)})")
    pat.add_argument("-I", "--include-dir", action="append", default=[], dest="include_dirs", help="Include directory passed to `xcrun metal` (repeatable)")
    pat.add_argument("-D", "--define", action="append", default=[], dest="defines", help="Preprocessor macro definition NAME or NAME=VALUE (repeatable)")
    pat.add_argument("--fc", action="append", default=[], dest="fc_items", help="Materialize function_constant INDEX=VALUE (repeatable)")
    pat.add_argument("--fc-json", default=None, help="JSON object or file of global {idx: val}, per-kernel {pattern: {idx: val}}, or capture manifest pipelines")
    pat.add_argument("--capture-fc", default=None, help="Path to a metal-xray capture manifest JSON (or bundle dir) to pull live MTLFunctionConstantValues per kernel")
    pat.add_argument("--pid", type=int, default=None, help="Process PID filter when input is shader-intervals.xml")
    pat.add_argument("--start-after", type=float, default=None, help="Trace window start in seconds (for shader-intervals.xml or timeline.jsonl)")
    pat.add_argument("--end-before", type=float, default=None, help="Trace window end in seconds (for shader-intervals.xml or timeline.jsonl)")
    pat.add_argument("--phase", type=int, default=None, help="Filter gpu.dispatch events by engine phase integer (for sushi.timeline.v1 JSONL)")
    pat.add_argument(
        "--reflect-pso", action="store_true",
        help="Query local Metal PSO thread/threadgroup limits with matching compile options (pass `--chip local`; "
             "withholds PSO limits on cross-family GPU mismatch)",
    )
    pat.add_argument("--summary", action="store_true", help="Emit compact high-signal AIR summaries per hotspot")
    pat.add_argument("--format", choices=["json", "table", "markdown"], default="json", dest="output_format", help="Output format (default: json)")
    pat.add_argument("--report-md", default=None, help="Also write a PR-ready Markdown report to this path")
    pat.add_argument("--offline", action="store_true", help="Disable remote SSH `xcrun metal` compiler fallback")
    pat.set_defaults(func=cmd_analyze_trace)

    explore = sub.add_parser("engine-explore", help="Compare an architecture hypothesis with recorded engine evidence (offline, advisory)")
    plan = explore.add_mutually_exclusive_group(required=True)
    plan.add_argument("--template", action="store_true", help="Print a blank plan to fill before reading the profile")
    plan.add_argument("--plan", type=Path, help="Completed JSON plan with an experiment, prediction and falsifier")
    evidence = explore.add_mutually_exclusive_group()
    evidence.add_argument("--timeline", type=Path, help="sushi.timeline.v1 JSONL from stream-profile")
    evidence.add_argument("--profile", type=Path, help="profile.json from engine-profile")
    explore.add_argument("--start-after", type=float, help="Timeline window start in relative seconds")
    explore.add_argument("--end-before", type=float, help="Timeline window end in relative seconds")
    explore.add_argument("--format", choices=["json", "markdown"], default="json", dest="output_format")
    explore.set_defaults(func=cmd_engine_explore)

    psa = sub.add_parser("stream-analyze", help="Analyze a CPU/GPU/SSD timeline JSONL (`SUSHI_TIMELINE_TRACE`) for critical-path stalls and SSD forensics")
    psa.add_argument("timeline", help="Path to sushi.timeline.v1 JSONL file")
    psa.add_argument("--start-after", type=float, default=None, help="Exclude events ending before this relative second")
    psa.add_argument("--end-before", type=float, default=None, help="Exclude events starting at or after this relative second")
    psa.add_argument("--nvme-ceiling-gbs", type=float, default=6.5, help="Reference NVMe sequential read ceiling in GB/s (default: 6.5)")
    psa.add_argument("--perfetto", default=None, help="Export Perfetto/Chrome Trace JSON (.pftrace.json) to this path")
    psa.add_argument("--format", choices=["json", "table", "markdown"], default="json", dest="output_format", help="Output format (default: json)")
    psa.add_argument("--report-md", default=None, help="Also write a PR-ready Markdown report to this path")
    psa.set_defaults(func=cmd_stream_analyze)

    psp = sub.add_parser("stream-profile", help="Run an owned engine under CPU/GPU/SSD timeline tracing (Metal 4 native) and/or xctrace")
    psp.add_argument("manifest", help="Path to version-1 engine manifest JSON")
    psp.add_argument("--output", required=True, help="New private evidence directory")
    psp.add_argument("--prompt", default=None, help="Prompt text (required for mlx-serve; optional for sushi)")
    psp.add_argument("--seconds", type=int, default=35)
    psp.add_argument("--max-tokens", type=int, default=256)
    psp.add_argument("--start-after", type=float, default=None)
    psp.add_argument("--end-before", type=float, default=None)
    psp.add_argument("--thermal-gate", type=float, default=None, help="Wait for GPU & CPU < TEMP_C via macmon before profiling")
    psp.add_argument("--xctrace", action="store_true", help="Also capture Tier 1 xctrace Metal System Trace + System Call Trace")
    psp.add_argument("--dispatch", nargs="?", const="precise", default=None, choices=["precise", "relaxed"], dest="dispatch_mode", help="Enable Metal 4 per-dispatch MTL4CounterHeap kernel timing + live FC capture (`precise` or `relaxed`)")
    psp.add_argument("--nvme-ceiling-gbs", type=float, default=6.5)
    psp.add_argument("--perfetto", default=None, help="Optional custom output path for Perfetto JSON")
    psp.add_argument("--format", choices=["json", "table", "markdown"], default="json", dest="output_format", help="Output format (default: json)")
    psp.add_argument("--report-md", default=None, help="Also write a PR-ready Markdown report to this path")
    psp.set_defaults(func=cmd_stream_profile)

    pd = sub.add_parser("dossier", help="Render Two-Phase (`turn1`, `turn2`) or `full` LLM synthesis dossier")
    pd.add_argument("--kernel", default="", help="Path to .metal, .zig, or C++/MLX header source (required for turn2 and full)")
    pd.add_argument("--zig-symbol", default=None, help="Unique Zig const containing MSL")
    pd.add_argument("--cpp-symbol", default=None, help="Unique C++ const/constexpr containing MSL")
    pd.add_argument("--phase", choices=["turn1", "turn2", "full"], default="full", help="Prompt phase (`turn1` lean guardrails, `turn2` forensics, or `full`)")
    pd.add_argument("--chips", default="m4_pro_16c,m5_max_40c", help="Comma-separated chip IDs (supports `local` and `<chip>:<N>c`)")
    pd.add_argument("--function", default=None, help="Entry kernel function name")
    pd.add_argument("--family", default="", help="Kernel family hint")
    pd.add_argument("--dispatch", default=None, help="Dispatch JSON string or file (`{\"threads\":[128,1,1],\"grid\":[64,1,1]}`)")
    pd.add_argument("--workloads", default=None, help="Workloads JSON string or file")
    pd.add_argument("--offline", action="store_true", help="Disable remote SSH `xcrun metal` compiler fallback")
    pd.set_defaults(func=cmd_dossier)

    pt = sub.add_parser(
        "diff-test",
        help="Run differential aligned + odd-tail poison-buffer micro-fuzzer against baseline (exits 2 on mismatch/refusal, 130 on INTERRUPTED)",
    )
    pt.add_argument("--baseline", required=True, help="Path to reference .metal, .zig, or C++/MLX header source")
    pt.add_argument("--candidate", required=True, help="Path to candidate .metal, .zig, or C++/MLX header source")
    pt.add_argument("--baseline-zig-symbol", default=None, help="Reference Zig source const")
    pt.add_argument("--candidate-zig-symbol", default=None, help="Candidate Zig source const")
    pt.add_argument("--baseline-cpp-symbol", default=None, help="Reference C++ source const/constexpr")
    pt.add_argument("--candidate-cpp-symbol", default=None, help="Candidate C++ source const/constexpr")
    pt.add_argument("--function", required=True, help="Kernel entry function name")
    pt.add_argument("--base-dispatch", default=None, help="Baseline dispatch JSON")
    pt.add_argument("--cand-dispatch", default=None, help="Candidate dispatch JSON")
    pt.add_argument("--params-abi", default=None, help="Params struct ABI JSON list (`[{\"name\":\"N\",\"metal_type\":\"uint\"}]`)")
    pt.add_argument("--dims", default=None, help="Comma-separated workload dimensions to vary for boundary shapes (default: those of M,N,K that the workload has as integers; '' varies none)")
    pt.add_argument("--hosts", default=None, help="Ordered worker hosts (default: $METAL_XRAY_WORKER_HOSTS or local)")
    pt.add_argument("--atol", type=float, default=1e-2, help="Absolute numeric parity tolerance (default: 0.01; pass --atol 0 --rtol 0 for bit-exact parity)")
    pt.add_argument("--rtol", type=float, default=1e-2, help="Relative numeric parity tolerance (default: 0.01; pass --atol 0 --rtol 0 for bit-exact parity)")
    pt.add_argument("--output-elements", required=True, help="Exact output element count or shape expression, e.g. M*N")
    pt.add_argument("--workload", default=None, help="Concrete shape/parameter JSON; never inferred output extents")
    pt.add_argument("--buffer-elements", required=True, help="Input binding to exact element-count expression JSON, e.g. {\"0\":\"M*N\",\"1\":\"N\"}")
    pt.add_argument("--cases", default=None, help="Explicit representative workload cases for controlled performance selection")
    pt.add_argument("--work", default=None, help="Equal-work and reset/idempotence contract JSON for timing")
    pt.add_argument("--check-nonfinite", action="store_true", help="Inject NaN/±Inf and all-(-Inf) canary cases per floating input buffer to verify IEEE non-finite propagation")
    pt.add_argument("--check-unaligned", action="store_true", help="Bind sub-16B scalar/short-vector device buffers at +elem_bytes offsets to catch unguarded float4*/uint4* slice-view UB")
    pt.add_argument("--llm-feedback", action="store_true", help="Attach structured Turn-2 LLM counterexample or PSO/AIR mechanism-delta repair block (`llm_feedback`)")
    pt.add_argument("--min-speedup", type=float, default=1.15, help="Target speedup threshold for `--llm-feedback` slow-kernel PSO diagnostics (default: 1.15)")
    pt.set_defaults(func=cmd_diff_test)

    pf = sub.add_parser("plan-fusion", help="Plan optimal S=1 decode vs S>>1 prefill subgraph fusion boundaries")
    pf.add_argument("dag_json", help="Path to subgraph DAG JSON file or inline JSON")
    pf.add_argument("--chip", default="m4_pro_16c,m5_max_40c", help="Chip ID(s)")
    pf.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of markdown dossier")
    pf.set_defaults(func=cmd_plan_fusion)

    pw = sub.add_parser("worker-status", help="Inspect local and remote Apple Silicon workers, locks, QUIET markers, and workloads")
    pw.add_argument("--hosts", default=None, help="Comma-separated SSH hosts (default: $METAL_XRAY_WORKER_HOSTS or local)")
    pw.add_argument("--deep-device-info", action="store_true", help="Query `MTLDevice` families and `MTLCounterSet` names on reachable workers")
    pw.set_defaults(func=cmd_worker_status)

    for command, help_text in (
        ("experiment", "Freeze and verify a GPU workload matrix with fresh confirmation"),
        ("probe", "Test one preregistered diagnostic hypothesis; never accept a production winner"),
        ("workload", "Validate provenance-bound GPU workload telemetry"),
        ("rank-hypotheses", "Rank explicitly supported hypotheses using scoped evidence"),
        ("evaluate-search", "Evaluate declared held-out fixes and regressions without history leakage"),
    ):
        pe = sub.add_parser(command, help=help_text)
        pe.add_argument("manifest", help="Path to versioned JSON manifest")
        if command in ("experiment", "probe"):
            pe.add_argument("--output", required=True, help="New evidence bundle directory; never overwritten")
        pe.set_defaults(func=cmd_evidence)

    pb = sub.add_parser("abba", help="Correctness-checked GPU timestamp comparison with before/after A/A controls")
    pb.add_argument("request", help="Native two-candidate request JSON file")
    pb.add_argument("--host", default="local")
    pb.add_argument("--rounds", type=int, default=5)
    pb.set_defaults(func=cmd_evidence)

    pc = sub.add_parser("counters", help="Collect supported GPU counters in a separate diagnostic dispatch")
    pc.add_argument("request", help="Native request JSON file")
    pc.add_argument("--host", default="local")
    pc.add_argument("--counter-set", default=None, help="Exact supported Metal counter-set name")
    pc.set_defaults(func=cmd_counters)

    pp = sub.add_parser("capture-prepare", help="Create a version-checked MLX/Cooler source overlay; never modify the engine")
    pp.add_argument("source", help="Backend checkout, or server checkout with --engine mlx-serve")
    pp.add_argument("--backend", choices=["mlx", "sushi-cooler"], required=True)
    pp.add_argument("--engine", choices=["mlx-serve"], help="Include reviewed engine-owned Metal extensions")
    pp.add_argument("--output", required=True, help="New source-overlay directory outside the engine checkout")
    pp.set_defaults(func=cmd_capture)

    pr = sub.add_parser("capture-run", help="Capture a bounded window from an owned instrumented finite workload")
    pr.add_argument("--backend", choices=["mlx", "sushi-cooler"], required=True)
    pr.add_argument("--output", required=True)
    pr.add_argument("--match", default="", help="Starting pipeline substring; not an inferred phase")
    pr.add_argument("--phase", choices=["prefill", "decode"], help="Require verified engine phase attribution")
    pr.add_argument("--dispatches", type=int, default=1)
    pr.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024)
    pr.add_argument("--timeout", type=float, default=30)
    pr.add_argument("--cwd")
    pr.add_argument("--checkpoints", action="store_true", help="Retain per-step allocation oracles")
    pr.add_argument("command", nargs=argparse.REMAINDER, help="-- executable arguments")
    pr.set_defaults(func=cmd_capture)

    pv = sub.add_parser("capture-validate", help="Verify complete capture metadata and all artifact hashes")
    pv.add_argument("bundle")
    pv.set_defaults(func=cmd_capture)

    replay = sub.add_parser("capture-replay", help="Replay captured allocations and dependencies against the captured oracle")
    replay.add_argument("bundle")
    replay.add_argument("--candidate-source")
    replay.add_argument("--candidate-manifest", help="Verified source-backed metallib candidate receipt")
    replay.add_argument("--pipeline")
    replay.add_argument("--repeats", type=int, default=1)
    replay.add_argument("--math-mode", choices=["safe", "relaxed", "fast"], default=None)
    replay.add_argument("--tolerance", default=None, help="Opt-in typed tolerance JSON or file path")
    replay.set_defaults(func=cmd_capture)

    pe = sub.add_parser("engine-capture", help="Warm and capture one request in an owned instrumented HTTP engine")
    pe.add_argument("manifest")
    pe.add_argument("--output", required=True)
    pe.set_defaults(func=cmd_capture)

    benchmark = sub.add_parser("capture-benchmark", help="A/A-controlled ABBA on exact captured allocations")
    benchmark.add_argument("bundle")
    benchmark.add_argument("--candidate-source")
    benchmark.add_argument("--candidate-manifest", help="Previously sealed source-backed metallib candidate")
    benchmark.add_argument("--pipeline")
    benchmark.add_argument("--provenance", help="Sealed offline compilation manifest for metallib candidates")
    benchmark.add_argument("--candidate-output", help="New frozen candidate compilation directory")
    benchmark.add_argument("--rounds", type=int, default=5)
    benchmark.add_argument("--math-mode", choices=["safe", "relaxed", "fast"], default=None)
    benchmark.add_argument("--tolerance", default=None, help="Opt-in typed tolerance JSON or file path")
    benchmark.set_defaults(func=cmd_engine_workflow)
    for name, description in (
        ("engine-benchmark", "Uninstrumented served A/A, ABBA, and independent confirmation"),
        ("engine-profile", "Profile an owned production engine without capture injection"),
        ("shader-profile", "Rank Metal kernels by sampled GPU time from a prompt-mode trace"),
        ("capture-corpus", "Check a frozen representative capture and candidate corpus"),
        ("capture-search", "Screen kernel candidates with resident replay resources and confirm one finalist"),
        ("optimize-engine", "Iterate local model proposals against recorded GPU workloads"),
        ("optimize-engines", "Run serial multi-engine candidate batches with live JSONL progress"),
        ("engine-build", "Execute a reproducible isolated engine build recipe"),
        ("capture-seal", "Prove offline source compilation matches a captured metallib"),
        ("capture-candidate", "Compile a candidate against sealed baseline provenance"),
    ):
        command = sub.add_parser(name, help=description)
        command.add_argument("manifest")
        if name == "capture-candidate":
            command.add_argument("source")
        if name == "capture-search":
            command.add_argument("--database", help="Append search outcomes to this SQLite database")
        if name in ("optimize-engine", "optimize-engines"):
            command.add_argument("--resume", action="store_true", help="Resume matching retained optimization evidence")
        if name == "engine-profile":
            command.add_argument("--seconds", type=int, default=2)
            command.add_argument("--native-metal", action="store_true")
        if name == "shader-profile":
            command.add_argument("--prompt", default=None, help="Prompt text (required for mlx-serve; optional for sushi bench mode)")
            command.add_argument("--seconds", type=int, default=10)
            command.add_argument("--max-tokens", type=int, default=128)
            command.add_argument("--start-after", type=float, default=None, help="Exclude shader samples before this trace timestamp in seconds (e.g. skip model load/prefill)")
            command.add_argument("--end-before", type=float, default=None, help="Exclude shader samples at or after this trace timestamp in seconds")
            command.add_argument("--bucket-seconds", type=float, default=None, help="Emit wall-time phase buckets of this width in seconds")
            command.add_argument("--metal3-counters", action="store_true", help="Force SUSHI_METAL4=0 so xctrace emits Metal GPU shader-profiler intervals")
            command.add_argument("--thermal-gate", type=float, default=None, help="Wait for GPU & CPU < TEMP_C via macmon before tracing and record clock/thermal telemetry")
            command.add_argument("--format", choices=["json", "table", "markdown"], default="json", dest="output_format", help="Output format (default: json)")
            command.add_argument("--report-md", default=None, help="Also write a PR-ready Markdown report to this path")
        command.add_argument("--output", required=True, help="New private evidence directory")
        command.set_defaults(func=cmd_engine_workflow)

    pk = sub.add_parser("pick", help="Time bit-identical kernel variants on this GPU and cache the winner")
    pk.add_argument("manifest", help="Variant spec JSON: id, source/source_file, variants, buffers, check_*")
    pk.add_argument("--cache", default=None, help="Pick cache path (default: $METAL_XRAY_PICK_CACHE or ~/.metal-xray/pick.json)")
    pk.add_argument("--force", action="store_true", help="Re-time even when this device has a cached pick")
    pk.add_argument("--host", default=None, help="Run the probe on this SSH host instead of locally")
    pk.add_argument("--hosts", default=None, help="Comma-separated target hosts (e.g. local,worker-a) to probe concurrently in parallel")
    pk.add_argument("--rounds", type=int, default=5, help="Rotated palindromic ABBA rounds (2-4 variants) or alternating pass pairs (5+ variants)")
    pk.add_argument("--repeats", type=int, default=20, help="Dispatches per sample")
    pk.add_argument("--warmup", type=int, default=6)
    pk.add_argument("--lock-max-min", type=int, default=2, help="Declared GPU lock duration limit in minutes")
    pk.add_argument("--timeout", type=int, default=900, help="Total queue + probe timeout in seconds")
    pk.add_argument("--require-free-lock", action="store_true", help="Fail immediately if gpu-lock.sh is held instead of queueing")
    pk.add_argument("--allow-contended", action="store_true", help="Allow probing even when QUIET or unlocked GPU workloads are active")
    pk.add_argument("--llm-feedback", action="store_true", help="Attach structured Turn-2 LLM occupancy/SRAM/parity feedback (`llm_feedback`)")
    pk.add_argument("--emit-xray-trace", default=None, help="Append verified bit-exact ABBA winner to split-quarantined IR vault JSONL")
    pk.add_argument("--trace-split", choices=["train", "eval_quarantine", "unspecified_quarantine"], default="unspecified_quarantine", help="Dataset split tag for `--emit-xray-trace` (default: unspecified_quarantine)")
    pk.set_defaults(func=cmd_engine_workflow)


    popt = sub.add_parser("optimize", help="Backend-agnostic Two-Stage Lazy Best-of-k + Counterexample/PSO-Delta Repair optimizer over any OpenAI-compatible endpoint")
    popt.add_argument("baseline", help="Path to baseline .metal, .zig, or C++/MLX header source")
    popt.add_argument("--function", required=True, help="Target Metal kernel function name")
    popt.add_argument("--model", required=True, help="Served model ID on the OpenAI-compatible endpoint")
    popt.add_argument("--api-base", default="", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:11434/v1)")
    popt.add_argument("--api-key-env", default="", help="Environment variable holding API key")
    popt.add_argument("--k", type=int, default=4, help="Rollout budget per turn along temperature ladder 0 -> 0.35 -> 0.55 -> 0.80 (default: 4)")
    popt.add_argument("--turns", type=int, default=2, help="Maximum optimization/repair turns (default: 2)")
    popt.add_argument("--mode", choices=["best-of-k", "lazy-pass"], default="best-of-k", help="`best-of-k` pre-filters all k via AIR/canaries for peak speedup; `lazy-pass` stops on first >= --min-speedup")
    popt.add_argument("--max-finalists", type=int, default=4, help="Max distinct AIR-deduplicated survivors timed per turn (default: 4)")
    popt.add_argument("--min-speedup", type=float, default=1.15, help="Minimum verified GPU speedup threshold (default: 1.15)")
    popt.add_argument("--output-elements", required=True, help="Exact output scalar element count or expression, e.g. M*N")
    popt.add_argument("--buffer-elements", required=True, help="Input binding to element-count expression JSON, e.g. {\"0\":\"M*N\",\"1\":\"N\"}")
    popt.add_argument("--workload", required=True, help="Concrete shape/parameter JSON, e.g. {\"M\":64,\"N\":128}")
    popt.add_argument("--base-dispatch", default=None, help="Baseline dispatch JSON")
    popt.add_argument("--cases", default=None, help="Representative timing workload cases JSON list")
    popt.add_argument("--work", default=None, help="Equal-work timing contract JSON, e.g. {\"work\":{\"fixed\":true,\"operations\":\"M*N\"},\"execution\":{\"idempotent\":true,\"reset\":\"before_sample\"}}; required, because without it nothing can be timed")
    popt.add_argument("--params-abi", default=None, help="Params struct ABI JSON list")
    popt.add_argument("--dims", default=None, help="Comma-separated workload dimensions to vary for boundary shapes (default: those of M,N,K that the workload has as integers; '' varies none)")
    popt.add_argument("--atol", type=float, default=0.0, help="Absolute parity tolerance (default: 0.0 bit-exact)")
    popt.add_argument("--rtol", type=float, default=0.0, help="Relative parity tolerance (default: 0.0 bit-exact)")
    popt.add_argument("--no-check-nonfinite", action="store_true", help="Disable automatic IEEE NaN/±Inf/-Inf input canaries")
    popt.add_argument("--no-check-unaligned", action="store_true", help="Disable automatic sub-16B slice-offset canaries")
    popt.add_argument("--chip", default="local", help="Target chip profile (default: local)")
    popt.add_argument("--hosts", default=None, help="Ordered worker hosts (default: $METAL_XRAY_WORKER_HOSTS or local)")
    popt.add_argument("--concurrency", type=int, default=4, help="Parallel LLM sampling concurrency in best-of-k mode (default: 4)")
    popt.add_argument("--max-tokens", type=int, default=8192, help="Max completion tokens per rollout (default: 8192)")
    popt.add_argument("--reasoning-budget-tokens", type=int, default=None, help="Optional soft `<think>` reasoning token budget (e.g. 2048 on Sushi)")
    popt.add_argument("--emit-xray-trace", default=None, help="Append verified winner to split-quarantined IR vault JSONL")
    popt.add_argument("--trace-split", choices=["train", "eval_quarantine", "unspecified_quarantine"], default="unspecified_quarantine", help="Dataset split tag for `--emit-xray-trace`")
    popt.add_argument("--out-metal", default=None, help="Write winning `.metal` kernel source to this path")
    popt.add_argument("--out-json", default=None, help="Write optimization receipt JSON to this path")
    popt.set_defaults(func=cmd_optimize)

    report = sub.add_parser("optimize-report", help="Summarize retained optimization/campaign evidence")
    report.add_argument("path", help="Engine output directory or serial campaign directory")
    report.add_argument("--export-pr", default=None, help="Export PR patch and Markdown summary dossier to this new directory")
    report.add_argument("--target-relpath", default=None, help="Override target relative path for unified diff headers")
    report.set_defaults(func=cmd_optimize_report)

    lp = sub.add_parser("llmprobe", help="Engine-agnostic external HTTP benchmark via `npx llmprobe --bench-only` (single URL or symmetric ABBA)")
    lp.add_argument("--url", default=None, help="Existing server endpoint (e.g. 127.0.0.1:11234); never stopped by metal-xray")
    lp.add_argument("--baseline-cmd", default=None, help="Baseline server command template (use {port} placeholder)")
    lp.add_argument("--candidate-cmd", default=None, help="Candidate server command template (use {port} placeholder)")
    lp.add_argument("--host", default="127.0.0.1", help="Loopback bind host for owned ABBA boots (default: 127.0.0.1)")
    lp.add_argument("--port", type=int, default=18250, help="Loopback TCP port for owned ABBA boots (default: 18250)")
    lp.add_argument("-m", "--model", default=None, help="Model ID passed to llmprobe -m (auto-discovered from /v1/models if omitted)")
    lp.add_argument("--rungs", default=None, help="Comma-separated context ladder rungs for llmprobe --rungs (e.g. 4k,16k)")
    lp.add_argument("--runs", type=int, default=None, help="Measured runs per scenario after warmup (llmprobe --runs)")
    lp.add_argument("--full", action="store_true", help="Pass --full to llmprobe (median of 3 per rung up to 64k)")
    lp.add_argument("--rounds", type=int, default=1, help="Symmetric ABBA rounds (1 round = 4 server passes: A, B, B, A)")
    lp.add_argument("--settle-seconds", type=float, default=5.0, help="Cooldown seconds between server shutdowns (default: 5.0)")
    lp.add_argument("--ready-timeout", type=float, default=240.0, help="Seconds to wait for /health or /v1/models readiness")
    lp.add_argument("--timeout", type=float, default=1800.0, help="Per-pass llmprobe timeout in seconds")
    lp.add_argument("--label", default=None, help="Optional label passed to llmprobe --label")
    lp.add_argument("--llmprobe-cmd", default=None, help="Override launcher (default: `npx -y llmprobe@latest`)")
    lp.add_argument("--lock-max-min", type=int, default=15, help="GPU lock reservation minutes per pass")
    lp.add_argument("--no-isolate-home", action="store_true", help="Keep caller HOME instead of isolating per-pass HOME")
    lp.add_argument("--allow-contended", action="store_true", help="Allow running even when QUIET or competing GPU processes exist")
    lp.add_argument("--thermal-gate", type=float, default=None, help="Wait for GPU & CPU < TEMP_C via macmon before each pass, stop if that fails, and record clock/thermal telemetry")
    lp.add_argument("--max-clock-drift-mhz", type=float, default=25.0, help="Flag ABBA clock_valid=false if baseline vs candidate median GPU MHz differs by more than this (default: 25)")
    lp.add_argument("--output", required=True, help="New output directory for saved llmprobe JSONs, server logs, and summary.json")
    lp.set_defaults(func=cmd_llmprobe)

    dp = sub.add_parser(
        "dispatch-profile",
        help="Zero-Xcode Metal dispatch profiler via DYLD_INSERT_LIBRARIES (CommandLineTools fallback when xctrace is unavailable)",
    )
    dp.add_argument(
        "--per-op",
        action="store_true",
        help="Set MLX_MAX_OPS_PER_BUFFER=1 for exact per-kernel MLX hardware GPU time attribution",
    )
    dp.add_argument(
        "--chip",
        default=None,
        help="Target chip profile for SRAM occupancy notes (e.g. m1_mini_8c, m4_pro_16c, local; default: infer from Metal device)",
    )
    dp.add_argument("--json-out", default=None, help="Write enriched JSON dispatch profile to this path")
    dp.add_argument("--md-out", default=None, help="Write Markdown dispatch profile report to this path")
    dp.add_argument("--keep-raw", action="store_true", help="Keep the raw JSON emitted by the profiler dylib")
    dp.add_argument("--top", type=int, default=25, help="Max kernels to display in the Markdown table (default: 25)")
    dp.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        dest="output_format",
        help="Stdout output format (default: markdown)",
    )
    dp.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Target command to profile (prefix with `--`, e.g. `-- python3 bench.py`)",
    )
    dp.set_defaults(func=cmd_dispatch_profile)

    ea = sub.add_parser("export-adapter", help="Fuse a 140 MB Inkling Metal-Loop adapter onto a local quantized MLX base using shard symlinks")
    ea.add_argument("--base", default=None, help="Local ddalcu/Inkling-2-Mini-MLX-8bit base directory")
    ea.add_argument("--adapter", default=None, help="Local sliderforthewin/inkling-2-mini-metal-loop-r6 adapter directory")
    ea.add_argument("--out", default=None, help="New output pack directory (must not exist)")
    ea.add_argument("--passes", type=int, default=3, help="Recurrent loop passes num_passes (default: 3; trained on 3, 6, 9, 12)")
    ea.add_argument("--strict-baseline", action="store_true", help="Refuse quantized bases whose upstream full-precision commit is UNKNOWN")
    ea.add_argument("--verify", default=None, help="Verify an existing exported pack directory instead of exporting")
    ea.set_defaults(func=cmd_export_adapter)

    return p


_CLEANUP_GRACE_S = 10.0  # owned processes get at most 5 s to end before they are killed


@contextmanager
def _termination_as_interrupt():
    """Handle SIGTERM and a closed terminal like Ctrl-C.

    Servers and native tools run in their own sessions, so the default action
    would leave them running. Yields the list of signals that arrived. A handler
    or an ignore (nohup) that someone else installed stays.

    A closed terminal can send SIGHUP twice, from the kernel and from the shell. A
    second interrupt would break off the clean-up that the first one started, so
    repeats are ignored for a while; Ctrl-C still works.
    """
    received: list[int] = []
    cleanup_until = 0.0

    def interrupt(signum, frame):
        nonlocal cleanup_until
        now = time.monotonic()
        if now < cleanup_until:
            return
        cleanup_until = now + _CLEANUP_GRACE_S
        received.append(signum)
        raise KeyboardInterrupt

    replaced = []
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(signum) == signal.SIG_DFL:
                signal.signal(signum, interrupt)
                replaced.append(signum)
    try:
        yield received
    finally:
        for signum in replaced:
            signal.signal(signum, signal.SIG_DFL)


def main(argv: list[str] | None = None) -> int:
    eff_argv = list(sys.argv[1:] if argv is None else argv)
    if eff_argv and eff_argv[0] == "stream-profile":
        for idx_a, tok_a in enumerate(eff_argv[:-1]):
            if (
                tok_a == "--dispatch"
                and eff_argv[idx_a + 1] not in ("precise", "relaxed")
                and not eff_argv[idx_a + 1].startswith("-")
                and eff_argv[idx_a + 1].lower().endswith(".json")
            ):
                eff_argv[idx_a] = "--dispatch=precise"
    parser = build_parser()
    args = parser.parse_args(eff_argv)
    with _termination_as_interrupt() as received:
        try:
            status = int(args.func(args))
            # Some commands turn the interrupt into a failed report and return a status of their own.
            return 128 + received[-1] if received and status else status
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print(json.dumps({"ok": False, "error": "interrupted"}), file=sys.stderr)
            return 128 + (received[-1] if received else signal.SIGINT)


if __name__ == "__main__":
    sys.exit(main())
