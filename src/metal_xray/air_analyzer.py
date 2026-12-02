"""Static AIR (Apple Intermediate Representation / LLVM IR) compiler driver, MLX wrapper, and analyzer.

Hardened post-adversarial review:
  - Exact CFG Dominator computation (`Dom(u)`) for natural-loop backedge detection (immune to `-O2` block reordering).
  - Affine lane-stride tracking (`delta_lane` in `{0: uniform, 1: unit_coalesced, 2: strided, 3: indirect}`) so
    `row * K + lane` (`(gid / 32) * K + (gid % 32)` or `tid.y * K + tid.x`) is recognized as unit-stride coalesced.
  - Backward SSA live-variable analysis (`live_in` / `live_out` in 32-bit scalar register units + private `alloca` bytes)
    so `#pragma unroll` is not falsely penalized as register spilling while vector/array accumulators are caught.
  - Exact per-iteration loaded byte accounting (`loop_lane_bytes`, `loop_uniform_bytes`, `loop_gather_bytes`) for
    algorithmic data-reuse modeling in `cost_model.py`.
  - Native `wrap_mlx_fast_kernel(...)` synthesizer for headerless MLX / `mlx-serve` `.metal` kernel bodies.
  - Lock-polite remote `xcrun metal` compilation (`nice -n 15`, preferring idle hosts first).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any

DEFAULT_REMOTE_COMPILER_HOSTS = ("m4-mini.local", "mac-studio.local")


def _get_air_cache_dir() -> Path:
    base = os.environ.get("METAL_XRAY_CACHE_DIR")
    root = Path(base) if base else (Path.home() / ".cache" / "metal_xray")
    return root / "air_ir"


@dataclass
class AIRBufferArg:
    ir_arg: str
    location_index: int
    name: str
    type_name: str
    addrspace: int        # 1=device, 2=constant, 3=threadgroup
    access: str           # "read", "write", "read_write"
    elem_bytes: int


@dataclass
class AIRKernelProfile:
    function_name: str
    compile_backend: str
    metal_std: str
    buffers: list[AIRBufferArg] = field(default_factory=list)
    thread_attrs: dict[str, str] = field(default_factory=dict)

    # Static threadgroup memory globals (post-constexpr!)
    static_tg_bytes: int = 0
    private_alloca_bytes: int = 0
    tg_arrays: list[dict[str, Any]] = field(default_factory=list)
    bank_conflict_arrays: list[str] = field(default_factory=list)

    # Loop & CFG metrics (Dominator-verified natural loops)
    num_basic_blocks: int = 0
    num_loops: int = 0
    max_loop_depth: int = 0
    loop_step_hint: int = 0  # Detected induction step (e.g. `128` in `i += 128`)

    # Global memory (addrspace 1) load/store classification inside loops vs outer
    loop_vec_coalesced_loads: int = 0
    loop_scalar_coalesced_loads: int = 0
    loop_strided_or_gather_loads: int = 0
    loop_uniform_loads: int = 0
    loop_global_stores: int = 0
    outer_global_loads: int = 0
    outer_global_stores: int = 0
    max_vec_load_bytes: int = 0

    # Per-loop-iteration byte volume per thread/lane (for algorithmic tile-reuse modeling)
    loop_coalesced_bytes_per_iter: int = 0
    loop_gather_bytes_per_iter: int = 0
    loop_uniform_bytes_per_iter: int = 0
    loop_store_bytes_per_iter: int = 0
    multi_pass_buffers: list[str] = field(default_factory=list)

    # Shared memory (addrspace 3) & synchronization
    loop_tg_loads: int = 0
    loop_tg_stores: int = 0
    barriers_total: int = 0
    barriers_in_loop: int = 0
    device_barriers: int = 0
    global_atomics: int = 0
    tg_atomics: int = 0

    # Compute & intrinsic mix
    simd_collectives: int = 0
    mma_ops: int = 0
    metal4_tensor_ops: int = 0
    uses_bf16: bool = False
    loop_fp32_ops: int = 0
    loop_fp16_bf16_ops: int = 0
    loop_int_bitops: int = 0
    loop_fdiv_transcendentals: int = 0

    # True backward-liveness register estimate (32-bit scalar-equivalent regs) + optional PSO hardware reflection
    est_live_regs_32b: int = 0
    pso_max_threads_per_tg: int | None = None
    pso_static_tg_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# MLX `mlx_fast_metal_kernel` Body Wrapper Synthesizer (`P1.1`)
# ---------------------------------------------------------------------------

_MLX_TYPE_MAP = {
    "float32": "float",
    "float16": "half",
    "bfloat16": "bfloat",
    "uint32": "uint",
    "int32": "int",
    "uint8": "uchar",
    "int8": "char",
    "uint16": "ushort",
    "int16": "short",
    "uint64": "ulong",
}


def wrap_mlx_fast_kernel(
    body_source: str,
    *,
    kernel_name: str = "mlx_fast_kernel_entry",
    input_names: list[str],
    output_names: list[str],
    template_args: dict[str, Any] | None = None,
    header_source: str = "",
    input_dtypes: dict[str, str] | None = None,
    output_dtypes: dict[str, str] | None = None,
    default_dtype: str = "bfloat",
    contiguous: bool = True,
) -> str:
    """Wrap a headerless MLX / `mlx-serve` `fast::metal_kernel` snippet into standalone compilable MSL."""
    if re.search(r"\bkernel\s+void\s+\w+", body_source):
        return body_source  # Already standalone MSL

    targs = dict(template_args or {})
    lines: list[str] = [
        "#include <metal_stdlib>",
        "#include <metal_simdgroup>",
        "#include <metal_simdgroup_matrix>",
        "using namespace metal;",
    ]
    if header_source.strip():
        lines.append(header_source.strip())

    type_aliases: dict[str, str] = {}
    for k, v in targs.items():
        if isinstance(v, str):
            msl_t = _MLX_TYPE_MAP.get(v, v)
            lines.append(f"using {k} = {msl_t};")
            type_aliases[k] = msl_t
        elif isinstance(v, bool):
            lines.append(f"constant constexpr bool {k} = {'true' if v else 'false'};")
        elif isinstance(v, int):
            lines.append(f"constant constexpr int {k} = {v};")
        elif isinstance(v, float):
            lines.append(f"constant constexpr float {k} = {v}f;")

    in_dtypes = dict(input_dtypes or {})
    out_dtypes = dict(output_dtypes or {})
    in_elem_t = type_aliases.get("T", default_dtype)
    params: list[str] = []
    buf_idx = 0
    for name in input_names:
        inferred_t = _MLX_TYPE_MAP.get(in_dtypes[name], in_dtypes[name]) if name in in_dtypes else (
            "float" if name in ("PR", "Y", "RT", "SC", "RB", "sinks", "scale") else in_elem_t
        )
        params.append(f"    device const {inferred_t}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1
        if not contiguous or f"{name}_shape" in body_source or f"{name}_strides" in body_source or f"{name}_ndim" in body_source:
            params.append(f"    constant const int* {name}_shape [[buffer({buf_idx})]]")
            buf_idx += 1
            params.append(f"    constant const int64_t* {name}_strides [[buffer({buf_idx})]]")
            buf_idx += 1

    for name in output_names:
        if name in out_dtypes:
            out_t = _MLX_TYPE_MAP.get(out_dtypes[name], out_dtypes[name])
        elif name in ("SCORES", "OUT", "RES", "X32", "M", "MSGO", "A", "NORMED", "WTS", "CONF"):
            out_t = "float"
        elif name in ("IDX", "TOKN"):
            out_t = "uint"
        else:
            out_t = in_elem_t
        params.append(f"    device {out_t}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1

    params.extend(
        [
            "    uint3 thread_position_in_grid [[thread_position_in_grid]]",
            "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint3 threads_per_threadgroup [[threads_per_threadgroup]]",
            "    uint3 threads_per_grid [[threads_per_grid]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        ]
    )

    lines.append(f"kernel void {kernel_name}(")
    lines.append(",\n".join(params))
    lines.append(") {")
    lines.append(body_source)
    lines.append("}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Compiler Driver (Cache -> Local `xcrun metal` -> Lock-Polite Remote `xcrun metal`)
# ---------------------------------------------------------------------------

def _detect_metal_std(code: str, requested_std: str | None = None) -> str:
    if requested_std:
        return requested_std
    if any(tok in code for tok in ("cooperative_tensor", "mpp::", "metal4", "tensor_ops")):
        return "metal4.0"
    return "metal3.1"


def _cache_key(code: str, std: str) -> str:
    h = hashlib.sha256()
    h.update(b"v2\0")
    h.update(std.encode("utf-8"))
    h.update(b"\0")
    h.update(code.encode("utf-8"))
    return h.hexdigest()


_LOCAL_METAL_WORKS: bool | None = None


def _check_local_xcrun_metal() -> bool:
    global _LOCAL_METAL_WORKS
    if _LOCAL_METAL_WORKS is not None:
        return _LOCAL_METAL_WORKS
    try:
        r = subprocess.run(["xcrun", "metal", "-v"], capture_output=True, text=True, timeout=5)
        _LOCAL_METAL_WORKS = r.returncode == 0
    except Exception:
        _LOCAL_METAL_WORKS = False
    return _LOCAL_METAL_WORKS


def _select_polite_remote_host(candidates: tuple[str, ...]) -> list[str]:
    """Order remote `xcrun metal` CPU hosts so unlocked/non-timing nodes come first (`P1.3`)."""
    env_override = os.environ.get("METAL_XRAY_COMPILER_HOST")
    if env_override:
        return [env_override]
    free_hosts: list[str] = []
    busy_hosts: list[str] = []
    for h in candidates:
        try:
            p = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", h,
                    "if [ -x \"$HOME/experiments/sushi/scripts/gpu-lock.sh\" ]; then "
                    "\"$HOME/experiments/sushi/scripts/gpu-lock.sh\" status 2>/dev/null | head -n 1; "
                    "else echo free; fi",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if p.returncode == 0:
                st = p.stdout.strip().lower()
                if st == "free" or not st:
                    free_hosts.append(h)
                else:
                    busy_hosts.append(h)
        except Exception:
            continue
    return free_hosts + busy_hosts


def compile_msl_batch_to_air(
    items: list[tuple[str, str | None]],
    *,
    remote_hosts: tuple[str, ...] = DEFAULT_REMOTE_COMPILER_HOSTS,
    allow_remote: bool = True,
) -> list[tuple[str | None, str, str | None]]:
    """Compile `(msl_code, metal_std)` items to `(llvm_ir | None, backend_tag, err_or_none)`."""
    cache_dir = _get_air_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    results: list[tuple[str | None, str, str | None] | None] = [None] * len(items)
    uncached_indices: list[int] = []
    uncached_payload: list[dict[str, str]] = []

    for idx, (code, req_std) in enumerate(items):
        std = _detect_metal_std(code, req_std)
        key = _cache_key(code, std)
        cache_file = cache_dir / f"{key}.json"
        try:
            if cache_file.is_file():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                results[idx] = (cached.get("ir"), cached.get("backend", "disk_cache"), cached.get("err"))
                continue
        except Exception:
            pass
        uncached_indices.append(idx)
        uncached_payload.append({"key": key, "std": std, "code": code})

    if not uncached_indices:
        return [r for r in results if r is not None]

    if _check_local_xcrun_metal():
        for idx, item in zip(uncached_indices, uncached_payload):
            ir, err = _run_single_local_xcrun(item["code"], item["std"])
            backend = "local_xcrun_air"
            _save_cache(cache_dir, item["key"], ir, backend if ir else "compile_failed", err)
            results[idx] = (ir, backend if ir else "compile_failed", err)
        return [r for r in results if r is not None]

    if allow_remote and os.environ.get("METAL_XRAY_NO_REMOTE") != "1":
        remote_script = (
            "import json, subprocess, sys\n"
            "items = json.loads(sys.stdin.read())\n"
            "out = []\n"
            "for it in items:\n"
            "    stds = [it['std']] + (['metal3.2', 'metal3.1'] if it['std'] == 'metal4.0' else [])\n"
            "    ir, err, used = None, '', stds[0]\n"
            "    for st in stds:\n"
            "        p = subprocess.run(['nice', '-n', '15', 'xcrun', 'metal', '-x', 'metal', f'-std={st}', '-O2', '-S', '-emit-llvm', '-', '-o', '-'],\n"
            "                           input=it['code'], text=True, capture_output=True, timeout=15)\n"
            "        if p.returncode == 0 and p.stdout.strip():\n"
            "            ir, err, used = p.stdout, None, st\n"
            "            break\n"
            "        err = p.stderr[-600:]\n"
            "    out.append({'ir': ir, 'err': err, 'std': used})\n"
            "sys.stdout.write(json.dumps(out))\n"
        )
        ordered_hosts = _select_polite_remote_host(remote_hosts)
        for host in ordered_hosts:
            try:
                batch_outs: list[dict[str, Any]] = []
                ok_host = True
                for start in range(0, len(uncached_payload), 30):
                    chunk = uncached_payload[start : start + 30]
                    remote_cmd = f"/usr/bin/python3 -c {shlex.quote(remote_script)}"
                    proc = subprocess.run(
                        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, remote_cmd],
                        input=json.dumps(chunk),
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if proc.returncode != 0 or not proc.stdout.strip():
                        ok_host = False
                        break
                    batch_outs.extend(json.loads(proc.stdout))
                if ok_host and len(batch_outs) == len(uncached_payload):
                    backend = f"remote_xcrun_air:{host}"
                    for idx, item, res in zip(uncached_indices, uncached_payload, batch_outs):
                        ir = res.get("ir")
                        err = res.get("err")
                        _save_cache(cache_dir, item["key"], ir, backend if ir else "compile_failed", err)
                        results[idx] = (ir, backend if ir else "compile_failed", err)
                    return [r for r in results if r is not None]
            except Exception:
                continue

    for idx in uncached_indices:
        results[idx] = (None, "static_msl_fallback", "xcrun metal unavailable in current environment")
    return [r for r in results if r is not None]


def compile_msl_to_air(
    code: str,
    *,
    metal_std: str | None = None,
    allow_remote: bool = True,
) -> tuple[str | None, str, str | None]:
    return compile_msl_batch_to_air([(code, metal_std)], allow_remote=allow_remote)[0]


def _run_single_local_xcrun(code: str, std: str) -> tuple[str | None, str | None]:
    stds = [std] + (["metal3.2", "metal3.1"] if std == "metal4.0" else [])
    last_err = ""
    for st in stds:
        p = subprocess.run(
            ["xcrun", "metal", "-x", "metal", f"-std={st}", "-O2", "-S", '-emit-llvm', '-', '-o', '-'],
            input=code,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout, None
        last_err = p.stderr[-600:]
    return None, last_err


def _save_cache(cache_dir: Path, key: str, ir: str | None, backend: str, err: str | None) -> None:
    try:
        (cache_dir / f"{key}.json").write_text(
            json.dumps({"ir": ir, "backend": backend, "err": err}),
            encoding="utf-8",
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Hardened AIR LLVM IR Parser (Dominators + Affine Stride + Backward Liveness)
# ---------------------------------------------------------------------------

_TYPE_BYTE_MAP = {
    "i1": 1, "i8": 1, "i16": 2, "half": 2, "bfloat": 2,
    "i32": 4, "float": 4, "i64": 8, "double": 8,
}

_TG_GLOBAL_RE = re.compile(r"^@(\S+)\s*=.*?addrspace\(3\)\s+global\s+(.+?)(?:,\s*align\s+\d+)?\s*$")
_DEFINE_RE = re.compile(r"^define\s+(?:[\w_]+\s+)*void\s+@([A-Za-z0-9_$.]+)\((.*)\)")
_MD_NODE_RE = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!\{(.*)\}\s*$")
_BR_LABELS_RE = re.compile(r"label\s+%([A-Za-z0-9_$.]+)")
_VEC_TYPE_RE = re.compile(r"<\s*(\d+)\s*x\s*([a-zA-Z0-9_]+)\s*>")
_SSA_REG_RE = re.compile(r"%[A-Za-z0-9_$.]+")


def _ir_type_bytes(ty_str: str) -> tuple[int, int]:
    """Return `(total_bytes, vector_lanes)` for an LLVM IR scalar/vector/array type."""
    t = ty_str.strip()
    m = _VEC_TYPE_RE.search(t)
    if m:
        lanes = int(m.group(1))
        elem = m.group(2)
        return lanes * _TYPE_BYTE_MAP.get(elem, 4), lanes
    if t in _TYPE_BYTE_MAP:
        return _TYPE_BYTE_MAP[t], 1
    am = re.match(r"^\[\s*(\d+)\s*x\s*(.+)\]\s*$", t)
    if am:
        cnt = int(am.group(1))
        sub_b, _ = _ir_type_bytes(am.group(2))
        return cnt * sub_b, 1
    return 4, 1


def _parse_tg_array_shape(ty_str: str) -> tuple[list[int], str, int]:
    dims: list[int] = []
    cur = ty_str.strip()
    while cur.startswith("["):
        m = re.match(r"^\[\s*(\d+)\s*x\s*(.+)\]\s*$", cur)
        if not m:
            break
        dims.append(int(m.group(1)))
        cur = m.group(2).strip()
    elem_b, _ = _ir_type_bytes(cur)
    total = elem_b
    for d in dims:
        total *= d
    return dims, cur, total


def _compute_dominators(entry: str, labels: list[str], preds: dict[str, set[str]]) -> dict[str, set[str]]:
    """Iterative CFG dominator solver: `dom[n]` = set of blocks dominating `n` (`P0.1` fix)."""
    reachable: set[str] = {entry}
    changed = True
    while changed:
        changed = False
        for b in labels:
            if b not in reachable and (preds.get(b, set()) & reachable):
                reachable.add(b)
                changed = True

    dom: dict[str, set[str]] = {}
    for b in labels:
        dom[b] = {entry} if b == entry else (set(reachable) if b in reachable else {b})

    changed = True
    while changed:
        changed = False
        for b in labels:
            if b == entry or b not in reachable:
                continue
            r_preds = [p for p in preds.get(b, set()) if p in reachable]
            if not r_preds:
                continue
            inter = set(dom[r_preds[0]])
            for p in r_preds[1:]:
                inter &= dom[p]
            new_dom = inter | {b}
            if new_dom != dom[b]:
                dom[b] = new_dom
                changed = True
    return dom


def _reg_width_32b(rhs: str) -> int:
    """Estimate how many 32-bit register slots an SSA definition occupies."""
    vm = _VEC_TYPE_RE.search(rhs)
    if vm:
        lanes = int(vm.group(1))
        elem = vm.group(2)
        eb = _TYPE_BYTE_MAP.get(elem, 4)
        return max(1, (lanes * eb + 3) // 4)
    if "i64" in rhs or "double" in rhs:
        return 2
    return 1


def parse_air_llvm_ir(
    ir_text: str,
    *,
    function_name: str | None = None,
    backend_tag: str = "xcrun_air",
    metal_std: str = "metal3.1",
    original_msl: str = "",
) -> AIRKernelProfile:
    """Parse Apple AIR LLVM IR (`air64`) into a verified `AIRKernelProfile`."""
    lines = ir_text.splitlines()

    md_nodes: dict[str, str] = {}
    kernel_md_roots: list[str] = []
    for line in lines:
        if line.startswith("!air.kernel"):
            kernel_md_roots = re.findall(r"!(\d+)", line)
        m = _MD_NODE_RE.match(line)
        if m:
            md_nodes[m.group(1)] = m.group(2)

    kernel_arg_mds: dict[str, list[str]] = {}
    for root_id in kernel_md_roots:
        body = md_nodes.get(root_id, "")
        fn_m = re.search(r"@([A-Za-z0-9_$.]+)", body)
        refs = re.findall(r"!(\d+)", body)
        if fn_m and refs:
            fn = fn_m.group(1)
            arg_list_body = md_nodes.get(refs[-1], "")
            arg_ids = re.findall(r"!(\d+)", arg_list_body)
            kernel_arg_mds[fn] = [md_nodes.get(aid, "") for aid in arg_ids]

    func_blocks: dict[str, tuple[str, list[str]]] = {}
    idx = 0
    while idx < len(lines):
        dm = _DEFINE_RE.match(lines[idx])
        if dm:
            fn_name = dm.group(1)
            sig_args = dm.group(2)
            body_lines: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].strip() != "}":
                body_lines.append(lines[idx])
                idx += 1
            func_blocks[fn_name] = (sig_args, body_lines)
        idx += 1

    chosen_fn = function_name
    if not chosen_fn or chosen_fn not in func_blocks:
        for k in kernel_arg_mds:
            if k in func_blocks:
                chosen_fn = k
                break
        if (not chosen_fn or chosen_fn not in func_blocks) and func_blocks:
            chosen_fn = next(iter(func_blocks))

    prof = AIRKernelProfile(
        function_name=chosen_fn or (function_name or "unknown"),
        compile_backend=backend_tag,
        metal_std=metal_std,
        uses_bf16=("bfloat" in ir_text or "bf16" in ir_text or "bfloat" in original_msl),
    )

    for line in lines:
        gm = _TG_GLOBAL_RE.match(line.strip())
        if gm:
            sym, ty_part = gm.group(1), gm.group(2)
            if chosen_fn and chosen_fn not in sym and len(func_blocks) > 1:
                continue
            ty_clean = re.sub(r"\s+(?:undef|zeroinitializer|poison)\s*$", "", ty_part.strip())
            dims, elem_ty, nbytes = _parse_tg_array_shape(ty_clean)
            clean_name = sym.split("E")[-1] if "E" in sym else sym
            prof.static_tg_bytes += nbytes
            prof.tg_arrays.append({"name": clean_name, "dims": dims, "elem_type": elem_ty, "bytes": nbytes})
            inner = dims[-1] if len(dims) >= 2 else (dims[0] if dims else 0)
            eb, _ = _ir_type_bytes(elem_ty)
            if nbytes >= 512 and inner >= 32 and (inner & (inner - 1)) == 0 and eb in (2, 4):
                prof.bank_conflict_arrays.append(f"{clean_name}{dims}")

    if not chosen_fn or chosen_fn not in func_blocks:
        return prof

    sig_str, body_lines = func_blocks[chosen_fn]

    sig_params: list[str] = []
    if sig_str.strip():
        depth = 0
        cur_p: list[str] = []
        for ch in sig_str:
            if ch in "<(":
                depth += 1
            elif ch in ">)":
                depth -= 1
            if ch == "," and depth == 0:
                sig_params.append("".join(cur_p).strip())
                cur_p = []
            else:
                cur_p.append(ch)
        if cur_p:
            sig_params.append("".join(cur_p).strip())

    ir_param_names: list[str] = []
    for i, p in enumerate(sig_params):
        pm = re.search(r"(%[A-Za-z0-9_$.]+)\s*$", p)
        ir_param_names.append(pm.group(1) if pm else f"%{i}")

    stride_state: dict[str, int] = {}
    vec_thread_pos_regs: set[str] = set()
    buffer_ssa_to_name: dict[str, str] = {}

    for arg_md in kernel_arg_mds.get(chosen_fn, []):
        idx_m = re.match(r"i32\s+(\d+)", arg_md.strip())
        if not idx_m:
            continue
        arg_i = int(idx_m.group(1))
        ir_reg = ir_param_names[arg_i] if arg_i < len(ir_param_names) else f"%{arg_i}"
        name_m = re.search(r'!"air\.arg_name",\s*!"([^"]+)"', arg_md)
        ty_m = re.search(r'!"air\.arg_type_name",\s*!"([^"]+)"', arg_md)
        arg_name = name_m.group(1) if name_m else ir_reg
        ty_name = ty_m.group(1) if ty_m else "unknown"

        if '!"air.buffer"' in arg_md:
            loc_m = re.search(r'!"air\.location_index",\s*i32\s+(\d+)', arg_md)
            as_m = re.search(r'!"air\.address_space",\s*i32\s+(\d+)', arg_md)
            sz_m = re.search(r'!"air\.arg_type_size",\s*i32\s+(\d+)', arg_md)
            access = "read_write" if '!"air.read_write"' in arg_md else ("write" if '!"air.write"' in arg_md else "read")
            addr_sp = int(as_m.group(1)) if as_m else 1
            b_arg = AIRBufferArg(
                ir_arg=ir_reg,
                location_index=int(loc_m.group(1)) if loc_m else arg_i,
                name=arg_name,
                type_name=ty_name,
                addrspace=addr_sp,
                access=access,
                elem_bytes=int(sz_m.group(1)) if sz_m else 4,
            )
            prof.buffers.append(b_arg)
            if addr_sp == 1:
                buffer_ssa_to_name[ir_reg] = arg_name
        else:
            for attr_key in (
                "thread_index_in_threadgroup",
                "thread_position_in_threadgroup",
                "thread_index_in_simdgroup",
                "simdgroup_index_in_threadgroup",
                "thread_position_in_grid",
                "threadgroup_position_in_grid",
            ):
                if f'!"air.{attr_key}"' in arg_md:
                    prof.thread_attrs[ir_reg] = attr_key
                    if attr_key in ("threadgroup_position_in_grid", "simdgroup_index_in_threadgroup"):
                        stride_state[ir_reg] = 0
                    elif attr_key in ("thread_position_in_threadgroup", "thread_position_in_grid") and ty_name.endswith(("2", "3")):
                        vec_thread_pos_regs.add(ir_reg)
                        stride_state[ir_reg] = 1
                    else:
                        stride_state[ir_reg] = 1

    blocks: list[tuple[str, list[str]]] = []
    cur_label = str(len(ir_param_names))
    cur_insns: list[str] = []
    for raw in body_lines:
        s = raw.strip()
        if not s or s.startswith(";"):
            continue
        lbl_m = re.match(r"^([A-Za-z0-9_$.]+):\s*(?:;.*)?$", s)
        if lbl_m:
            if cur_insns:
                blocks.append((cur_label, cur_insns))
            cur_label = lbl_m.group(1)
            cur_insns = []
        else:
            cur_insns.append(s)
    if cur_insns:
        blocks.append((cur_label, cur_insns))

    prof.num_basic_blocks = len(blocks)
    if not blocks:
        return prof

    block_labels = [lbl for lbl, _ in blocks]
    label_set = set(block_labels)
    preds: dict[str, set[str]] = {lbl: set() for lbl in block_labels}
    succs: dict[str, list[str]] = {lbl: [] for lbl in block_labels}

    for lbl, insns in blocks:
        if not insns:
            continue
        term = insns[-1]
        if term.startswith(("br ", "switch ")):
            for tgt in _BR_LABELS_RE.findall(term):
                if tgt in label_set:
                    succs[lbl].append(tgt)
                    preds[tgt].add(lbl)

    entry_lbl = block_labels[0]
    dom = _compute_dominators(entry_lbl, block_labels, preds)

    backedges: list[tuple[str, str]] = []
    for tail in block_labels:
        for header in succs[tail]:
            if header in dom.get(tail, set()):
                backedges.append((tail, header))

    loops_by_header: dict[str, set[str]] = {}
    for tail, header in backedges:
        loop_set = loops_by_header.setdefault(header, {header})
        if tail not in loop_set:
            loop_set.add(tail)
            stack = [tail]
            while stack:
                n = stack.pop()
                for p in preds.get(n, set()):
                    if p not in loop_set and header in dom.get(p, set()):
                        loop_set.add(p)
                        stack.append(p)

    natural_loops = list(loops_by_header.values())
    prof.num_loops = len(natural_loops)
    block_loop_depth: dict[str, int] = {
        lbl: sum(1 for lp in natural_loops if lbl in lp) for lbl in block_labels
    }
    prof.max_loop_depth = max(block_loop_depth.values(), default=0)

    ptr_origin: dict[str, str] = dict(buffer_ssa_to_name)
    def_width_32b: dict[str, int] = {r: 1 for r in ir_param_names}

    for pass_idx in range(3):
        for lbl, insns in blocks:
            for ins in insns:
                lhs_m = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
                if not lhs_m:
                    continue
                lhs, rhs = lhs_m.group(1), lhs_m.group(2)
                if pass_idx == 0:
                    def_width_32b[lhs] = _reg_width_32b(rhs)
                    if rhs.startswith("alloca "):
                        am = re.match(r"alloca\s+(.+?)(?:,\s*align\s+\d+)?$", rhs)
                        if am:
                            ab, _ = _ir_type_bytes(am.group(1))
                            prof.private_alloca_bytes += ab

                if rhs.startswith("phi "):
                    ops_used = re.findall(r"\[\s*(%[A-Za-z0-9_$.]+)\s*,", rhs)
                else:
                    ops_used = [
                        r for r in _SSA_REG_RE.findall(rhs)
                        if r != lhs and r[1:] not in label_set
                    ]

                if rhs.startswith(("getelementptr", "bitcast", "addrspacecast")):
                    for r in ops_used:
                        if r in ptr_origin:
                            ptr_origin[lhs] = ptr_origin[r]
                            break

                if rhs.startswith("extractelement "):
                    vec_src = ops_used[0] if ops_used else ""
                    idx_const = re.search(r",\s*i(?:32|64)\s+(\d+)\s*$", rhs)
                    if vec_src in vec_thread_pos_regs and idx_const:
                        comp = int(idx_const.group(1))
                        stride_state[lhs] = 1 if comp == 0 else 0
                        continue

                op_states = [stride_state.get(r, 0) for r in ops_used]
                max_st = max(op_states, default=0)

                if rhs.startswith(("udiv ", "sdiv ")):
                    div_c = re.search(r",\s*(\d+)\s*$", rhs)
                    if max_st == 1 and div_c and int(div_c.group(1)) >= 32:
                        stride_state[lhs] = 0
                    else:
                        stride_state[lhs] = max_st
                elif rhs.startswith("lshr "):
                    sh_c = re.search(r",\s*(\d+)\s*$", rhs)
                    if max_st == 1 and sh_c and int(sh_c.group(1)) >= 5:
                        stride_state[lhs] = 0
                    else:
                        stride_state[lhs] = max_st
                elif rhs.startswith(("urem ", "and ")):
                    mask_c = re.search(r",\s*(\d+)\s*$", rhs)
                    if max_st in (1, 2) and mask_c and int(mask_c.group(1)) in (31, 32):
                        stride_state[lhs] = 1
                    else:
                        stride_state[lhs] = max_st
                elif rhs.startswith("mul "):
                    if max_st == 0:
                        stride_state[lhs] = 0
                    elif max_st == 1:
                        mul_c = re.search(r",\s*(-?\d+)\s*$", rhs)
                        if mul_c:
                            c_abs = abs(int(mul_c.group(1)))
                            stride_state[lhs] = 0 if c_abs == 0 else (1 if c_abs <= 16 else 2)
                        else:
                            stride_state[lhs] = 2
                    else:
                        stride_state[lhs] = max_st
                elif rhs.startswith("shl "):
                    if max_st == 0:
                        stride_state[lhs] = 0
                    elif max_st == 1:
                        sh_c = re.search(r",\s*(\d+)\s*$", rhs)
                        stride_state[lhs] = 2 if (sh_c and int(sh_c.group(1)) >= 5) else 1
                    else:
                        stride_state[lhs] = max_st
                elif rhs.startswith(("add ", "sub ", "or ")):
                    stride_state[lhs] = max_st
                    if pass_idx == 0 and block_loop_depth.get(lbl, 0) > 0 and rhs.startswith("add "):
                        step_m = re.search(r",\s*(\d+)\s*$", rhs)
                        if step_m:
                            st_val = int(step_m.group(1))
                            if 16 <= st_val <= 4096:
                                prof.loop_step_hint = max(prof.loop_step_hint, st_val)
                elif rhs.startswith("load "):
                    if "addrspace(2)" in rhs:
                        stride_state[lhs] = 0
                    else:
                        stride_state[lhs] = 3 if max_st >= 1 else 0
                elif rhs.startswith("getelementptr"):
                    idx_ops = ops_used[1:] if len(ops_used) >= 2 else ops_used
                    idx_st = max((stride_state.get(r, 0) for r in idx_ops), default=0)
                    base_st = stride_state.get(ops_used[0], 0) if ops_used else 0
                    stride_state[lhs] = max(base_st if ops_used and ops_used[0] not in buffer_ssa_to_name else 0, idx_st)
                else:
                    stride_state[lhs] = max_st

    use_sets: dict[str, set[str]] = {}
    def_sets: dict[str, set[str]] = {}
    block_insns_parsed: dict[str, list[tuple[str | None, list[str]]]] = {}

    for lbl, insns in blocks:
        u_blk: set[str] = set()
        d_blk: set[str] = set()
        parsed_list: list[tuple[str | None, list[str]]] = []
        for ins in insns:
            lhs_m = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
            lhs = lhs_m.group(1) if lhs_m else None
            rhs = lhs_m.group(2) if lhs_m else ins
            if rhs.startswith("phi "):
                used = re.findall(r"\[\s*(%[A-Za-z0-9_$.]+)\s*,", rhs)
            else:
                used = [r for r in _SSA_REG_RE.findall(rhs) if r[1:] not in label_set]
            for r in used:
                if r not in d_blk:
                    u_blk.add(r)
            if lhs:
                d_blk.add(lhs)
            parsed_list.append((lhs, used))
        use_sets[lbl] = u_blk
        def_sets[lbl] = d_blk
        block_insns_parsed[lbl] = parsed_list

    live_in: dict[str, set[str]] = {lbl: set() for lbl in block_labels}
    live_out: dict[str, set[str]] = {lbl: set() for lbl in block_labels}
    changed = True
    while changed:
        changed = False
        for lbl in reversed(block_labels):
            new_out: set[str] = set()
            for s in succs[lbl]:
                new_out |= live_in[s]
            new_in = use_sets[lbl] | (new_out - def_sets[lbl])
            if new_out != live_out[lbl] or new_in != live_in[lbl]:
                live_out[lbl] = new_out
                live_in[lbl] = new_in
                changed = True

    peak_regs = 0
    for lbl in block_labels:
        live_now = set(live_out[lbl])
        cur_regs = sum(def_width_32b.get(r, 1) for r in live_now)
        peak_regs = max(peak_regs, cur_regs)
        for lhs, used in reversed(block_insns_parsed[lbl]):
            if lhs and lhs in live_now:
                live_now.remove(lhs)
            for r in used:
                live_now.add(r)
            cur_regs = sum(def_width_32b.get(r, 1) for r in live_now)
            peak_regs = max(peak_regs, cur_regs)

    prof.est_live_regs_32b = peak_regs + (prof.private_alloca_bytes // 4)

    buf_loops_touched: dict[str, set[int]] = {b.name: set() for b in prof.buffers if b.addrspace == 1}

    for lbl, insns in blocks:
        depth = block_loop_depth.get(lbl, 0)
        in_loop = depth > 0
        loop_ids = {li for li, lp in enumerate(natural_loops) if lbl in lp}

        for ins in insns:
            if "@air.wg.barrier" in ins:
                prof.barriers_total += 1
                if in_loop:
                    prof.barriers_in_loop += 1
                bm = re.search(r"@air\.wg\.barrier\(i32\s+(\d+)", ins)
                if bm and (int(bm.group(1)) & 1):
                    prof.device_barriers += 1
                continue

            if any(k in ins for k in ("@air.simd_", "@air.quad_")):
                prof.simd_collectives += 1

            if any(k in ins for k in ("simdgroup_matrix", "simdgroup_multiply_accumulate", "mpp", "tensor_ops", "cooperative_tensor")):
                prof.mma_ops += 1
                if any(k in ins for k in ("mpp", "tensor_ops", "cooperative_tensor")):
                    prof.metal4_tensor_ops += 1

            if "atomicrmw" in ins or "cmpxchg" in ins or "@air.atomic." in ins:
                if "addrspace(3)" in ins or "local." in ins:
                    prof.tg_atomics += 1
                else:
                    prof.global_atomics += 1

            if "= load " in ins or ins.startswith("load "):
                rhs = ins.split("=", 1)[-1].strip() if "=" in ins else ins
                lm = re.match(r"load\s+(?:atomic\s+|volatile\s+)*(.+?),\s*.+?addrspace\((\d+)\)\*\s*(%[A-Za-z0-9_$.]+|@[A-Za-z0-9_$.]+)", rhs)
                if lm:
                    loaded_ty, addr_sp_s, ptr_reg = lm.group(1), lm.group(2), lm.group(3)
                    addr_sp = int(addr_sp_s)
                    nbytes, lanes = _ir_type_bytes(loaded_ty)
                    if addr_sp == 1:
                        prof.max_vec_load_bytes = max(prof.max_vec_load_bytes, nbytes)
                        bname = ptr_origin.get(ptr_reg)
                        if bname and loop_ids:
                            buf_loops_touched.setdefault(bname, set()).update(loop_ids)
                        if not in_loop:
                            prof.outer_global_loads += 1
                        else:
                            st = stride_state.get(ptr_reg, 1)
                            if st == 0:
                                prof.loop_uniform_loads += 1
                                prof.loop_uniform_bytes_per_iter += nbytes
                            elif st >= 2 or (nbytes == 1 and lanes == 1):
                                prof.loop_strided_or_gather_loads += 1
                                prof.loop_gather_bytes_per_iter += nbytes
                            else:
                                prof.loop_coalesced_bytes_per_iter += nbytes
                                if lanes >= 2 or nbytes >= 8:
                                    prof.loop_vec_coalesced_loads += 1
                                else:
                                    prof.loop_scalar_coalesced_loads += 1
                    elif addr_sp == 3 and in_loop:
                        prof.loop_tg_loads += 1
                continue

            if ins.startswith("store "):
                sm = re.match(r"store\s+(?:atomic\s+|volatile\s+)*(.+?)\s+(?:%[A-Za-z0-9_$.]+|\S+),\s*.+?addrspace\((\d+)\)\*\s*(%[A-Za-z0-9_$.]+|@[A-Za-z0-9_$.]+)", ins)
                if sm:
                    stored_ty, addr_sp = sm.group(1), int(sm.group(2))
                    nbytes, _ = _ir_type_bytes(stored_ty)
                    if addr_sp == 1:
                        if in_loop:
                            prof.loop_global_stores += 1
                            prof.loop_store_bytes_per_iter += nbytes
                        else:
                            prof.outer_global_stores += 1
                    elif addr_sp == 3 and in_loop:
                        prof.loop_tg_stores += 1
                continue

            if in_loop:
                weight = 2 if depth >= 2 else 1
                if any(op in ins for op in ("fadd ", "fsub ", "fmul ", "@air.fma", "@air.dot")):
                    vm = _VEC_TYPE_RE.search(ins)
                    vlanes = int(vm.group(1)) if vm else 1
                    if "half" in ins or "bfloat" in ins or "f16" in ins or "bf16" in ins:
                        prof.loop_fp16_bf16_ops += vlanes * weight
                    else:
                        prof.loop_fp32_ops += vlanes * weight
                elif any(op in ins for op in ("fdiv ", "@air.fast_rsqrt", "@air.rsqrt", "@air.exp", "@air.log", "@air.sin", "@air.cos", "@air.tanh")):
                    prof.loop_fdiv_transcendentals += weight
                elif any(op in ins for op in ("lshr ", "ashr ", "shl ", "and ", "or ", "xor ")):
                    if "i64" not in ins:
                        prof.loop_int_bitops += weight

    prof.multi_pass_buffers = sorted(b for b, lset in buf_loops_touched.items() if len(lset) >= 2)

    if original_msl:
        if prof.mma_ops == 0 and re.search(r"\bsimdgroup_(?:matrix|float8x8|half8x8|bfloat8x8|multiply_accumulate)\w*\b", original_msl):
            prof.mma_ops = len(re.findall(r"\bsimdgroup_multiply_accumulate\b", original_msl)) or 1
        if prof.metal4_tensor_ops == 0 and re.search(r"\b(?:cooperative_tensor|tensor_ops|matmul2d)\b", original_msl):
            prof.metal4_tensor_ops = 1
            prof.mma_ops = max(prof.mma_ops, 1)

    return prof


def analyze_msl_source_fallback(code: str, function_name: str = "kernel_fn") -> AIRKernelProfile:
    """Pure-Python static fallback when `xcrun metal` is offline/disabled."""
    prof = AIRKernelProfile(
        function_name=function_name,
        compile_backend="static_msl_fallback",
        metal_std=_detect_metal_std(code),
        uses_bf16=("bfloat" in code),
    )
    prof.num_loops = len(re.findall(r"\b(?:for|while)\s*\(", code))
    prof.max_loop_depth = min(2, prof.num_loops)
    vec_hits = len(re.findall(r"\b(?:float|half|bfloat|uint|int)[48]\b|\b(?:uchar16|ushort8|ulong2|ulong4)\b", code))
    prof.loop_vec_coalesced_loads = vec_hits
    prof.max_vec_load_bytes = 16 if vec_hits else 4
    prof.loop_coalesced_bytes_per_iter = 16 * max(1, min(vec_hits, 4)) if vec_hits else 4
    if vec_hits == 0 and prof.num_loops > 0:
        prof.loop_scalar_coalesced_loads = max(1, prof.num_loops)
    if re.search(r"\b(?:uchar|char)\s*\*", code) and vec_hits == 0:
        prof.loop_strided_or_gather_loads += 2
        prof.loop_gather_bytes_per_iter += 4
    prof.simd_collectives = len(re.findall(r"\bsimd_(?:sum|max|min|shuffle|shuffle_down|shuffle_xor|broadcast|prefix)\w*\b", code))
    prof.mma_ops = len(re.findall(r"\bsimdgroup_(?:multiply_accumulate|matrix)\w*\b|\bcooperative_tensor\b|\bmatmul2d\b", code))
    prof.barriers_total = len(re.findall(r"\bthreadgroup_barrier\s*\(", code))
    prof.barriers_in_loop = max(0, prof.barriers_total - 1) if prof.num_loops >= 2 else 0
    prof.est_live_regs_32b = 24
    for m in re.finditer(r"\bthreadgroup\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\[(\d+)\]", code):
        eb = 2 if m.group(1) in ("half", "bfloat", "ushort", "short") else 4
        cnt = int(m.group(3))
        prof.static_tg_bytes += cnt * eb
        if cnt >= 256 and (cnt & (cnt - 1)) == 0:
            prof.bank_conflict_arrays.append(f"{m.group(2)}[{cnt}]")
    return prof
