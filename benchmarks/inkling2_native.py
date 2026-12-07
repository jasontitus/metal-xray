"""Native, controlled Inkling 2 kernel experiments; never an end-to-end speed claim."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from metal_xray.air_analyzer import (
    compile_msl_to_air, parse_air_llvm_ir, wrap_mlx_fast_kernel,
)
from metal_xray.autotuner import reflect_pso_local, run_probe_local
from metal_xray.measurement import controlled_compare


INPUTS = ["X", "WQ", "WS", "WB", "SCR", "RB", "RS", "IDX", "SC", "PR"]
DTYPES = dict(zip(INPUTS, ["bfloat16", "uint32", "uint8", "uint8", "float32",
                          "float32", "float32", "uint32", "float32", "float32"]))
OUTPUTS = {"ACT": "bfloat16", "PIDX": "uint32", "PWTS": "float32"}
HELPERS = ["kernels/moe/moe_fp4_nv_scale.metal", "kernels/moe/moe_fp4_e2m1x2_header.metal",
           "kernels/moe/moe_fp4_dot16.metal", "kernels/qmm/mxfp8_qmv_header.metal",
           "plugins/inkling2/kernels/bank_header.metal"]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def buffer(size, init="zeros", **kwargs) -> dict:
    return dict(size_bytes=size, init=init, writable=False, **kwargs)


def ups_source(body, header, rows=2, groups=8, route=True):
    return wrap_mlx_fast_kernel(
        body, kernel_name="ups", input_names=INPUTS, output_names=list(OUTPUTS),
        input_dtypes=DTYPES, output_dtypes=OUTPUTS, header_source=header,
        template_args=dict(T="bfloat16", K=2304, I=1152, GS=16, FMT=0,
                           ROWS=rows, BITS=4, S="uint8", SCALED=True,
                           KSEL=8, E=128, SGS=groups, ROUTE=route, FAST3=True),
    )


def ups_request(body, header, rows, groups, split, topk) -> dict:
    count = 8 * 1152
    pack = """#include <metal_stdlib>
using namespace metal;
kernel void pack(device const bfloat* a [[buffer(10)]],
                 device const uint* ids [[buffer(11)]],
                 device const float* weights [[buffer(12)]],
                 device float* out [[buffer(13)]], uint i [[thread_position_in_grid]]) {
    if (i < 9216) out[i] = float(a[i]);
    else if (i < 9224) out[i] = float(ids[i - 9216]);
    else if (i < 9232) out[i] = weights[i - 9224];
}
"""
    pack_step = dict(source=pack, function_name="pack", grid=[(count + 79) // 64, 1, 1], threads=[64, 1, 1])
    base_source = ups_source(body, header)
    candidate_source = ups_source(body, header, rows, groups, not split)
    # Native grid is threadgroup counts, unlike MLX's total-thread grid.
    base_step = dict(source=base_source, function_name="ups", grid=[1, 72, 8], threads=[32, 8, 1])
    candidate_step: dict = dict(source=candidate_source, function_name="ups",
                               grid=[1, 1152 // rows // groups, 8], threads=[32, groups, 1])
    steps = []
    if split:
        route_source = wrap_mlx_fast_kernel(
            topk, kernel_name="route", input_names=["SC", "RB", "PR"], output_names=["IDX", "WTS"],
            input_dtypes={"SC": "float32", "RB": "float32", "PR": "float32"},
            output_dtypes={"IDX": "uint32", "WTS": "float32"}, template_args={"E": 128, "K": 8},
        )
        steps.append(dict(source=route_source, function_name="route", grid=[1, 1, 1], threads=[128, 1, 1],
                          buffer_indices={"0": 4, "1": 5, "2": 6, "3": 11, "4": 12}))
        candidate_step["buffer_indices"] = {str(i): (11 if i == 7 else i) for i in range(13)}
    steps.extend([candidate_step, pack_step])
    # The router still ranks 128 experts; the scores select the eight resident
    # synthetic banks. This reduces setup memory, not executed projection work.
    buffers = [buffer(2304 * 2, "bf16_rand"), buffer(8 * 2304 * 2304 // 2, "u8_quant"),
               buffer(8 * 2304 * 144, "u8_quant"), buffer(1),
               buffer(128 * 4, "f32_rand"),
               buffer(128 * 4, "f32_array", values=[0.0] * 8 + [-100.0] * 120),
               buffer(4, "scalar_f32", value=8), buffer(32, "u32_array", values=list(range(8))),
               buffer(32, "f32_array", values=[0.01] * 8),
               buffer(16, "f32_array", values=[0.25, 4.0, 0.04, 25.0]),
               dict(size_bytes=count * 2, writable=True), dict(size_bytes=32, writable=True),
               dict(size_bytes=32, writable=True), dict(size_bytes=(count + 16) * 4, writable=True)]
    return dict(candidates=[dict(label="baseline", steps=[base_step, pack_step]), dict(label="candidate", steps=steps)],
                buffers=buffers, check_buffer_index=13, check_elements=count + 16, check_dtype="f32",
                atol=0, rtol=0, warmup=4, iters=5, repeats_per_cb=1024,
                work=dict(fixed=True, operations=1, tokens=1),
                execution=dict(idempotent=True, reset="before_sample"), fast_math=True)


def oproj_request(body, header, rows) -> dict:
    def source(n):
        return wrap_mlx_fast_kernel(
            body, kernel_name="oproj", input_names=["ATT", "GATE", "WQ", "WS", "WB"], output_names=["Y"],
            input_dtypes=dict(ATT="bfloat16", GATE="float32", WQ="uint32", WS="bfloat16", WB="bfloat16"),
            output_dtypes={"Y": "bfloat16"}, header_source=header,
            template_args=dict(T="bfloat16", S="bfloat16", K=3072, GS=64, BITS=8, FMT=3, ROWS=n),
        )
    return dict(candidates=[dict(label=label, source=source(n), function_name="oproj",
                                grid=[1, 2304 // n // 4, 1], threads=[32, 4, 1])
                            for label, n in [("baseline", 4), ("candidate", rows)]],
                buffers=[buffer(3072 * 2, "bf16_rand"), buffer(3072 * 4, "f32_rand"),
                         buffer(2304 * 3072, "u8_quant"), buffer(2304 * 48 * 2, "bf16_rand"),
                         buffer(2304 * 48 * 2, "bf16_rand"), dict(size_bytes=2304 * 2, writable=True)],
                check_buffer_index=5, check_elements=2304, check_dtype="bf16", atol=0, rtol=0,
                warmup=4, iters=5, repeats_per_cb=1024, work=dict(fixed=True, operations=1, tokens=1),
                execution=dict(idempotent=True, reset="before_sample"), fast_math=True)


def _edge_passed(raw, request):
    results = raw.get("results", [])
    return (raw.get("ok") is True and raw.get("correctness_eligible") is True
            and len(results) == len(request["candidates"])
            and all(row.get("ok") is True and row.get("parity_ok") is True
                    and row.get("correctness_checked") is True
                    and row.get("total_checked_elems", 0) >= request["check_elements"]
                    and row.get("guard_corrupted_bytes", 0) == 0
                    and row.get("input_mutated_bytes", 0) == 0
                    for row in results))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--engine-src", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=["ups", "oproj"], default="ups")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--groups", type=int)
    parser.add_argument("--body", type=Path)
    parser.add_argument("--split-route", action="store_true")
    parser.add_argument("--hypothesis", required=True)
    args = parser.parse_args()
    if args.kind == "oproj":
        unsupported = [flag for flag, supplied in (
            ("--body", args.body is not None), ("--split-route", args.split_route),
            ("--groups", args.groups is not None)) if supplied]
        if unsupported:
            parser.error("--kind oproj does not support " + ", ".join(unsupported))
    groups = (8 if args.groups is None else args.groups) if args.kind == "ups" else 4
    extent = 1152 if args.kind == "ups" else 2304
    if args.rows < 1 or not 1 <= groups <= 32 or extent % (args.rows * groups):
        parser.error("rows times groups must divide the output extent; groups must be 1..32")
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.engine_src
    paths = HELPERS + [f"plugins/inkling2/kernels/{args.kind}.metal", "plugins/inkling2/kernels/topk.metal"]
    texts = {p: (root / p).read_text() for p in paths}
    save(args.output / "inputs.json", {p: hashlib.sha256(v.encode()).hexdigest() for p, v in texts.items()})
    header = "\n".join(texts[p] for p in HELPERS)
    baseline = texts[f"plugins/inkling2/kernels/{args.kind}.metal"]
    if args.kind == "ups":
        request = ups_request(baseline, header, args.rows, groups, args.split_route,
                              texts["plugins/inkling2/kernels/topk.metal"])
        if args.body:
            request["candidates"][1]["steps"][-2]["source"] = ups_source(args.body.read_text(), header, args.rows, groups, not args.split_route)
    else:
        request = oproj_request(baseline, header, args.rows)
    save(args.output / "request.json", request)
    report = {"hypothesis": args.hypothesis, "scope": "synthetic selected-bank GPU microbenchmark; not served throughput", "static": []}
    for i, candidate in enumerate(request["candidates"]):
        step = candidate.get("steps", [candidate])[-2 if "steps" in candidate else 0]
        source = step["source"]
        (args.output / f"arm-{i}.metal").write_text(source)
        ir, backend, error = compile_msl_to_air(source, metal_std="metal4.1", allow_remote=False)
        profile = parse_air_llvm_ir(ir, function_name=step["function_name"], backend_tag=backend, original_msl=source).to_dict() if ir else {"available": False, "error": error}
        if ir:
            (args.output / f"arm-{i}.ll").write_text(ir)
        reflection = reflect_pso_local(source, candidates=[step], function_name=step["function_name"])
        report["static"].append(dict(air=profile, reflection=reflection))
    save(args.output / "static.json", report)
    report["measurement"] = controlled_compare(request, rounds=5)
    # Routing ties and reverse order are separate correctness-only cases.
    if args.kind == "ups":
        edges = {}
        for name, scores in [("ties", [0.0] * 128), ("ascending", list(range(8)) + [0.0] * 120),
                             ("descending", list(range(7, -1, -1)) + [0.0] * 120)]:
            edge = copy.deepcopy(request)
            edge.update(mode="parity_only", repeats_per_cb=1)
            edge["buffers"][4] = buffer(512, "f32_array", values=scores)
            edges[name] = run_probe_local(edge)
        save(args.output / "edges.json", edges)
        report["edge_parity"] = {name: _edge_passed(raw, request) for name, raw in edges.items()}
        failed = [name for name, passed in report["edge_parity"].items() if not passed]
        if failed:
            measured = report["measurement"]
            measured["screening_result"] = {key: measured.get(key) for key in (
                "ok", "eligible", "verdict", "gpu_speedup", "uncertainty", "error")}
            measured.update(ok=False, eligible=False, verdict="EVIDENCE_FAILED",
                            gpu_speedup=None, uncertainty=None,
                            error="edge correctness failed: " + ", ".join(failed))
    save(args.output / "result.json", report)
    measured = report["measurement"]
    print(json.dumps({k: measured.get(k) for k in ("verdict", "gpu_speedup", "uncertainty", "error")}), flush=True)
    if "edge_parity" in report:
        print("edge parity", report["edge_parity"], flush=True)
    return 0 if measured.get("ok") is True and measured.get("eligible") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
