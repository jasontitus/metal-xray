"""Command-Line Interface (`metal-xray`) for Metal X-Ray v0.2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from . import __version__
from .air_analyzer import analyze_msl_source_fallback, compile_msl_to_air, parse_air_llvm_ir
from .autotuner import check_remote_worker_status, local_gpu_lock_is_free, reflect_pso_local, run_probe_local, run_probe_on_remote_mac
from .chip_profiles import APPLE_SILICON_PROFILES, resolve_chip_profile
from .cost_model import (
    evaluate_kernel_cost,
    render_compact_turn2_digest,
    render_synthesis_dossier,
    render_turn1_guardrails,
)
from .diff_tester import run_differential_micro_fuzz
from .fusion_planner import OpNode, SubgraphDAG, TensorEdge, plan_subgraph_fusion, render_fusion_plan_dossier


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


def cmd_analyze(args: argparse.Namespace) -> int:
    code = Path(args.kernel).read_text(encoding="utf-8")
    chip = resolve_chip_profile(args.chip)
    dispatch = _load_json_arg(args.dispatch, {"threads": [128, 1, 1], "grid": [64, 1, 1]})
    workloads = _load_json_arg(args.workloads, [{"M": 64, "N": 1024, "K": 1024}])

    ir_txt, backend, err = compile_msl_to_air(code, metal_std=chip.metal_std, allow_remote=not args.offline)
    air = (
        parse_air_llvm_ir(ir_txt, function_name=args.function, backend_tag=backend, metal_std=chip.metal_std, original_msl=code)
        if ir_txt else analyze_msl_source_fallback(code, args.function or "kernel_fn")
    )
    if args.reflect_pso:
        pso = reflect_pso_local(code, [{"label": "default", "threads": dispatch.get("threads", [128, 1, 1])}], function_name=air.function_name)
        rows = pso.get("results") or []
        if pso.get("ok") and rows and rows[0].get("ok"):
            air.pso_max_threads_per_tg = int(rows[0]["pso_max_threads_per_tg"])
            air.pso_static_tg_bytes = int(rows[0]["pso_static_tg_bytes"])

    est = evaluate_kernel_cost(air, dispatch, workloads, chip, family=args.family)
    out = {
        "backend": backend,
        "compile_error": err if not ir_txt else None,
        "air_profile": air.to_dict(),
        "cost_estimate": est.to_dict(),
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_dossier(args: argparse.Namespace) -> int:
    code = Path(args.kernel).read_text(encoding="utf-8") if args.kernel else ""
    chips = [c.strip() for c in args.chips.split(",") if c.strip()]
    dispatch = _load_json_arg(args.dispatch, {"threads": [128, 1, 1], "grid": [64, 1, 1]})
    workloads = _load_json_arg(args.workloads, [{"M": 64, "N": 1024, "K": 1024}])

    if args.phase == "turn1":
        print(render_turn1_guardrails(chips[0], family=args.family))
    elif args.phase == "turn2":
        print(render_compact_turn2_digest(code, dispatch, workloads, chips[0], family=args.family, function_name=args.function))
    else:
        print(render_synthesis_dossier(code, dispatch, workloads, chips, family=args.family, function_name=args.function))
    return 0


def cmd_diff_test(args: argparse.Namespace) -> int:
    base_code = Path(args.baseline).read_text(encoding="utf-8")
    cand_code = Path(args.candidate).read_text(encoding="utf-8")
    base_disp = _load_json_arg(args.base_dispatch, {"threads": [64, 1, 1], "grid": ["ceil_div(N, 64)", 1, 1]})
    cand_disp = _load_json_arg(args.cand_dispatch, base_disp)
    params_abi = _load_json_arg(args.params_abi, None)
    dims = [d.strip() for d in args.dims.split(",") if d.strip()] if args.dims else []
    hosts = tuple(h.strip() for h in args.hosts.split(",") if h.strip())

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
    )
    print(json.dumps(verdict.to_dict(), indent=2))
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
        plan = plan_subgraph_fusion(dag, args.chip)
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        chips = [c.strip() for c in args.chip.split(",") if c.strip()]
        print(render_fusion_plan_dossier(dag, chips))
    return 0


def cmd_worker_status(args: argparse.Namespace) -> int:
    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    report: dict[str, Any] = {}
    free_local, st_local = local_gpu_lock_is_free()
    local_dev: dict[str, Any] = {}
    try:
        dres = run_probe_local({"mode": "device_info"}, require_free_lock=False)
        if dres.get("ok"):
            local_dev = dres.get("device") or {}
    except Exception as exc:
        local_dev = {"error": str(exc)}
    report["local"] = {"lock_free": free_local, "lock_status": st_local, "device": local_dev}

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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="metal-xray",
        description="Metal X-Ray: Static AIR Forensics, Multi-Silicon Cost Model, Subgraph Fusion Planner & Differential Micro-Fuzzer",
    )
    p.add_argument("--version", action="version", version=f"metal-xray {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="Compile `.metal` to AIR IR and evaluate 3-regime AGX cost model")
    pa.add_argument("kernel", help="Path to `.metal` source file")
    pa.add_argument("--function", default=None, help="Entry kernel function name")
    pa.add_argument("--chip", default="m5_max_40c", help=f"Chip profile ({', '.join(APPLE_SILICON_PROFILES)})")
    pa.add_argument("--family", default="", help="Kernel family hint (e.g. quant, norm, matmul, attention)")
    pa.add_argument("--dispatch", default=None, help="Dispatch JSON string or file (`{\"threads\":[128,1,1],\"grid\":[64,1,1]}`)")
    pa.add_argument("--workloads", default=None, help="Workloads JSON list or file")
    pa.add_argument("--reflect-pso", action="store_true", help="Query local Metal PSO register/threadgroup caps (CPU-only)")
    pa.add_argument("--offline", action="store_true", help="Disable remote SSH `xcrun metal` compiler fallback")
    pa.set_defaults(func=cmd_analyze)

    pd = sub.add_parser("dossier", help="Render Two-Phase (`turn1`, `turn2`) or `full` LLM synthesis dossier")
    pd.add_argument("--kernel", default="", help="Path to `.metal` source file (required for `turn2` and `full`)")
    pd.add_argument("--phase", choices=["turn1", "turn2", "full"], default="full", help="Prompt phase (`turn1` lean guardrails, `turn2` forensics, or `full`)")
    pd.add_argument("--chips", default="m4_pro_14c,m5_max_40c", help="Comma-separated chip IDs")
    pd.add_argument("--function", default=None, help="Entry kernel function name")
    pd.add_argument("--family", default="", help="Kernel family hint")
    pd.add_argument("--dispatch", default=None, help="Dispatch JSON string or file")
    pd.add_argument("--workloads", default=None, help="Workloads JSON string or file")
    pd.set_defaults(func=cmd_dossier)

    pt = sub.add_parser("diff-test", help="Run differential aligned + odd-tail poison-buffer micro-fuzzer against baseline")
    pt.add_argument("--baseline", required=True, help="Path to reference `.metal` source")
    pt.add_argument("--candidate", required=True, help="Path to candidate `.metal` source")
    pt.add_argument("--function", required=True, help="Kernel entry function name")
    pt.add_argument("--base-dispatch", default=None, help="Baseline dispatch JSON")
    pt.add_argument("--cand-dispatch", default=None, help="Candidate dispatch JSON")
    pt.add_argument("--params-abi", default=None, help="Params struct ABI JSON list (`[{\"name\":\"N\",\"metal_type\":\"uint\"}]`)")
    pt.add_argument("--dims", default="M,N,K", help="Comma-separated symbolic dimension names")
    pt.add_argument("--hosts", default="m1-mini.local,m4-mini.local,local", help="Ordered worker hosts")
    pt.add_argument("--atol", type=float, default=1e-2)
    pt.add_argument("--rtol", type=float, default=1e-2)
    pt.set_defaults(func=cmd_diff_test)

    pf = sub.add_parser("plan-fusion", help="Plan optimal S=1 decode vs S>>1 prefill subgraph fusion boundaries")
    pf.add_argument("dag_json", help="Path to subgraph DAG JSON file or inline JSON")
    pf.add_argument("--chip", default="m4_pro_14c,m5_max_40c", help="Chip ID(s)")
    pf.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of markdown dossier")
    pf.set_defaults(func=cmd_plan_fusion)

    pw = sub.add_parser("worker-status", help="Inspect local and remote Apple Silicon workers, locks, and counter sets")
    pw.add_argument("--hosts", default="m1-mini.local,m4-mini.local,mac-studio.local", help="Comma-separated SSH hosts")
    pw.add_argument("--deep-device-info", action="store_true", help="Query `MTLDevice` families and `MTLCounterSet` names on reachable workers")
    pw.set_defaults(func=cmd_worker_status)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
