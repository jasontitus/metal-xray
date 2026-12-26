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

from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass, field
import fnmatch
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import threading
from typing import Any

from . import hosts as _hosts

# Remote `xcrun metal` hosts are machine-specific: configured via METAL_XRAY_REMOTE_COMPILER_HOSTS.
DEFAULT_REMOTE_COMPILER_HOSTS = _hosts.remote_compiler_hosts()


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
    elem_align_bytes: int = 0


@dataclass
class AIRKernelProfile:
    function_name: str
    compile_backend: str
    metal_std: str
    buffers: list[AIRBufferArg] = field(default_factory=list)
    thread_attrs: dict[str, str] = field(default_factory=dict)

    # Static threadgroup memory globals (post-constexpr!) and static constant-space LUT tables
    static_tg_bytes: int = 0
    static_const_lut_bytes: int = 0
    private_alloca_bytes: int = 0
    tg_arrays: list[dict[str, Any]] = field(default_factory=list)
    const_lut_arrays: list[dict[str, Any]] = field(default_factory=list)
    bank_conflict_arrays: list[str] = field(default_factory=list)
    bank_conflict_details: list[dict[str, Any]] = field(default_factory=list)
    disjoint_tg_peak_bytes: int = 0
    disjoint_tg_reclaimable_bytes: int = 0
    disjoint_tg_alias_groups: list[list[str]] = field(default_factory=list)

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
    loop_load_details: list[dict[str, Any]] = field(default_factory=list)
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
    loop_dtype_conversions: int = 0
    called_helpers_analyzed: list[str] = field(default_factory=list)

    # AIR backward-liveness proxy (not allocated GPU registers) and optional PSO reflection.
    est_live_regs_32b: int = 0
    pso_max_threads_per_tg: int | None = None
    pso_static_tg_bytes: int | None = None
    pso_reflection_device: str | None = None

    # Unspecialized [[function_constant(...)]] detection (prevents union-summed TG / switch-spill false alarms)
    unspecialized_fc: bool = False
    unresolved_function_constants: list[dict[str, Any]] = field(default_factory=list)

    # Slice-offset vector alignment & NaN-absorbing intrinsic forensics
    unaligned_vec_accesses: list[dict[str, Any]] = field(default_factory=list)
    nan_swallow_ops: list[str] = field(default_factory=list)

    available: bool = False
    eligible_for_ranking: bool = False
    evidence_kind: str = "unavailable"
    compile_provenance: dict[str, Any] = field(default_factory=dict)
    field_evidence: dict[str, str] = field(default_factory=dict)
    specialization_identity: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# MLX `mlx_fast_metal_kernel` Body Wrapper Synthesizer (`P1.1`)
# ---------------------------------------------------------------------------

_MLX_TYPE_MAP = {
    "bool": "bool",
    "bool_": "bool",
    "float32": "float",
    "float16": "half",
    "bfloat16": "bfloat",
    "float64": "double",
    "uint32": "uint",
    "int32": "int",
    "uint8": "uchar",
    "int8": "char",
    "uint16": "ushort",
    "int16": "short",
    "uint64": "ulong",
    "int64": "int64_t",
}

_CPP_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MSL_TYPE_EXPR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_:\s]*$")
_KERNEL_DEF_CHECK_RE = re.compile(
    r"(?:\b(?:kernel|__kernel)|\[\[\s*kernel\s*\]\])\s+void\s+[A-Za-z_]\w*\s*\("
)
_MLX_OPTIONAL_THREAD_ATTRS: tuple[tuple[str, str], ...] = (
    ("uint", "thread_index_in_threadgroup"),
    ("uint3", "threadgroups_per_grid"),
    ("uint", "simdgroups_per_threadgroup"),
    ("uint", "thread_execution_width"),
    ("uint", "threads_per_simdgroup"),
    ("uint", "quadgroup_index_in_threadgroup"),
    ("uint", "quadgroups_per_threadgroup"),
    ("uint", "thread_index_in_quadgroup"),
    ("uint3", "grid_origin"),
    ("uint3", "grid_size"),
    ("uint", "dispatch_quadgroups_per_threadgroup"),
    ("uint", "dispatch_simdgroups_per_threadgroup"),
    ("uint3", "dispatch_threads_per_threadgroup"),
)


def _validate_mlx_msl_type(raw_type: str, label: str) -> str:
    mapped = _MLX_TYPE_MAP.get(raw_type.strip(), raw_type.strip()) if isinstance(raw_type, str) else ""
    norm = " ".join(mapped.split())
    if not norm or not _MSL_TYPE_EXPR_RE.fullmatch(norm):
        raise ValueError(f"Invalid MSL type for {label}: {raw_type!r}")
    return norm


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
    constant_inputs: Sequence[str] = (),
    scalar_inputs: Sequence[str] = (),
) -> str:
    """Wrap a headerless MLX / `mlx-serve` `fast::metal_kernel` snippet into standalone compilable MSL.

    ``constant_inputs`` models MLX's runtime promotion of small (`arr.size < 8`,
    `max_constant_array_size = 8` elements) contiguous inputs from ``device const T*`` to ``const constant T*``.
    ``scalar_inputs`` models MLX's runtime promotion of ``0-D`` scalar inputs to ``const constant T&``
    (which also omits ``{name}_shape``, ``{name}_strides``, and ``{name}_ndim``).
    """
    from .msl_source import mask_noncode

    if not isinstance(kernel_name, str) or not _CPP_IDENT_RE.fullmatch(kernel_name):
        raise ValueError(f"Invalid kernel_name identifier: {kernel_name!r}")
    for kind_lbl, seq in (("input_names", input_names), ("output_names", output_names)):
        seen_names: set[str] = set()
        for nm in seq:
            if not isinstance(nm, str) or not _CPP_IDENT_RE.fullmatch(nm):
                raise ValueError(f"Invalid identifier in {kind_lbl}: {nm!r}")
            if nm in seen_names:
                raise ValueError(f"Duplicate identifier in {kind_lbl}: {nm!r}")
            seen_names.add(nm)
    io_overlap = sorted(set(input_names) & set(output_names))
    if io_overlap:
        raise ValueError(f"Identifiers cannot appear in both input_names and output_names: {', '.join(io_overlap)}")

    const_set = set(constant_inputs or ())
    scalar_set = set(scalar_inputs or ())
    known_inputs = set(input_names)
    unknown_special = sorted((const_set | scalar_set) - known_inputs)
    if unknown_special:
        raise ValueError(f"Unknown constant_inputs/scalar_inputs not in input_names: {', '.join(unknown_special)}")
    overlap_special = sorted(const_set & scalar_set)
    if overlap_special:
        raise ValueError(f"Inputs cannot be in both constant_inputs and scalar_inputs: {', '.join(overlap_special)}")

    masked_body = mask_noncode(body_source)
    if _KERNEL_DEF_CHECK_RE.search(masked_body):
        if const_set or scalar_set:
            raise ValueError("constant_inputs/scalar_inputs require a headerless MLX body_source, not standalone MSL")
        return body_source  # Already standalone MSL

    targs = dict(template_args or {})
    lines: list[str] = [
        "#include <metal_stdlib>",
        "using namespace metal;",
        "using float16_t = half;",
        "using bfloat16_t = bfloat;",
    ]
    if header_source.strip():
        lines.append(header_source.strip())

    type_aliases: dict[str, str] = {}
    for k, v in targs.items():
        if not isinstance(k, str) or not _CPP_IDENT_RE.fullmatch(k):
            raise ValueError(f"Invalid template_args identifier: {k!r}")
        if isinstance(v, str):
            msl_t = _validate_mlx_msl_type(v, f"template_args[{k!r}]")
            lines.append(f"using {k} = {msl_t};")
            type_aliases[k] = msl_t
        elif isinstance(v, bool):
            lines.append(f"constant constexpr bool {k} = {'true' if v else 'false'};")
        elif isinstance(v, int):
            if not (-2147483648 <= v <= 2147483647):
                raise ValueError(f"template_args[{k!r}] int {v} out of 32-bit int range")
            int_lit = "(-2147483647 - 1)" if v == -2147483648 else str(v)
            lines.append(f"constant constexpr int {k} = {int_lit};")
        elif isinstance(v, float):
            if not math.isfinite(v) or abs(v) > 3.4028234663852886e38:
                raise ValueError(f"template_args[{k!r}] float must be finite and representable in float32")
            lines.append(f"constant constexpr float {k} = {float(v)!r}f;")
        else:
            raise ValueError(f"Unsupported template_args[{k!r}] value type: {type(v).__name__}")

    in_dtypes = {k: _validate_mlx_msl_type(v, f"input_dtypes[{k!r}]") for k, v in (input_dtypes or {}).items()}
    out_dtypes = {k: _validate_mlx_msl_type(v, f"output_dtypes[{k!r}]") for k, v in (output_dtypes or {}).items()}
    in_elem_t = type_aliases.get("T", _validate_mlx_msl_type(default_dtype, "default_dtype"))
    params: list[str] = []
    buf_idx = 0
    for name in input_names:
        inferred_t = in_dtypes[name] if name in in_dtypes else (
            "float" if name in ("PR", "Y", "RT", "SC", "RB", "sinks", "scale") else in_elem_t
        )
        if name in scalar_set:
            params.append(f"    const constant {inferred_t}& {name} [[buffer({buf_idx})]]")
            buf_idx += 1
            continue
        if name in const_set:
            params.append(f"    const constant {inferred_t}* {name} [[buffer({buf_idx})]]")
        else:
            params.append(f"    device const {inferred_t}* {name} [[buffer({buf_idx})]]")
        buf_idx += 1
        esc = re.escape(name)
        uses_shape = bool(re.search(rf"\b{esc}_shape\b", masked_body))
        uses_strides = bool(re.search(rf"\b{esc}_strides\b", masked_body))
        uses_ndim = bool(re.search(rf"\b{esc}_ndim\b", masked_body))
        if not contiguous or uses_shape:
            params.append(f"    constant const int* {name}_shape [[buffer({buf_idx})]]")
            buf_idx += 1
        if not contiguous or uses_strides:
            params.append(f"    constant const int64_t* {name}_strides [[buffer({buf_idx})]]")
            buf_idx += 1
        if uses_ndim:
            params.append(f"    constant const int& {name}_ndim [[buffer({buf_idx})]]")
            buf_idx += 1

    for name in output_names:
        if name in out_dtypes:
            out_t = out_dtypes[name]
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
    for attr_ty, attr_name in _MLX_OPTIONAL_THREAD_ATTRS:
        if re.search(rf"\b{attr_name}\b", masked_body):
            params.append(f"    {attr_ty} {attr_name} [[{attr_name}]]")

    lines.append(f"kernel void {kernel_name}(")
    lines.append(",\n".join(params))
    lines.append(") {")
    lines.append(body_source)
    lines.append("}")
    return "\n".join(lines) + "\n"


def audit_mlx_fast_kernel_seams(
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
    metal_std: str = "metal3.1",
    allow_remote: bool = False,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    function_constants: dict[int, bool | int | float] | None = None,
    materialize_unset_optionals: bool = False,
    fast_math: bool = True,
) -> dict[str, Any]:
    """Audit an ``mx.fast.metal_kernel`` snippet across MLX runtime promotion and alignment seams.

    Compiles (CPU-only ``xcrun metal``, 0 GPU contention):
      1. Baseline ``device const T*`` bindings + AIR alignment / NaN-swallowing forensics,
      2. Per-input ``const constant T*`` promotion (triggered by MLX on ``arr.size < 8`` contiguous buffers),
      3. Per-input ``const constant T&`` promotion (triggered by MLX on ``0-D`` scalar tensors, omitting shape/strides/ndim).
    """
    from .msl_source import mask_noncode

    if not output_names:
        raise ValueError("audit_mlx_fast_kernel_seams requires at least one output name")
    if _KERNEL_DEF_CHECK_RE.search(mask_noncode(body_source)):
        raise ValueError("audit_mlx_fast_kernel_seams expects a headerless MLX body_source, not standalone MSL")

    inc = normalize_include_dirs(include_dirs)
    defs = normalize_defines(defines)
    fc_map = dict(function_constants or {})

    common_kw: dict[str, Any] = {
        "kernel_name": kernel_name,
        "input_names": list(input_names),
        "output_names": list(output_names),
        "template_args": template_args,
        "header_source": header_source,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "default_dtype": default_dtype,
        "contiguous": contiguous,
    }
    raw_sources: list[str] = [wrap_mlx_fast_kernel(body_source, **common_kw)]
    probe_tags: list[tuple[str, str]] = []
    for name in input_names:
        raw_sources.append(wrap_mlx_fast_kernel(body_source, **common_kw, constant_inputs=[name]))
        probe_tags.append((name, "constant_ptr"))
        raw_sources.append(wrap_mlx_fast_kernel(body_source, **common_kw, scalar_inputs=[name]))
        probe_tags.append((name, "scalar_ref"))

    sources: list[str] = []
    prep_errors: list[str | None] = []
    needs_fc_prep = bool(fc_map or materialize_unset_optionals)
    if needs_fc_prep:
        for s in raw_sources:
            prep_s, _, prep_err = prepare_msl_for_analysis(
                s,
                metal_std=metal_std,
                include_dirs=inc,
                defines=defs,
                function_constants=fc_map,
                materialize_unset_optionals=materialize_unset_optionals,
                fast_math=fast_math,
                allow_remote=allow_remote,
            )
            sources.append(prep_s if prep_s is not None else s)
            prep_errors.append(prep_err if prep_s is None else None)
    else:
        sources = raw_sources
        prep_errors = [None] * len(raw_sources)

    compiled = compile_msl_batch_to_air(
        [(s, metal_std) for s in sources],
        allow_remote=allow_remote,
        fast_math=fast_math,
        include_dirs=() if needs_fc_prep else inc,
        defines=() if needs_fc_prep else defs,
    )
    base_ir, base_backend, base_err = compiled[0]
    if prep_errors[0] is not None:
        base_ir = None
        base_err = prep_errors[0]

    base_prov = getattr(base_backend, "provenance", {}) or {}
    base_tc = base_prov.get("toolchain") or {}
    toolchain_missing = (
        str(base_backend) == "static_msl_fallback"
        or (
            base_ir is None
            and isinstance(base_prov, dict)
            and bool(base_prov)
            and not base_tc.get("compiler_path")
            and not base_tc.get("compiler_version")
        )
    )
    if base_ir is None and toolchain_missing:
        fallback_prof = analyze_msl_source_fallback(
            raw_sources[0], kernel_name, backend_tag=base_backend, metal_std=metal_std, compile_error=base_err
        )
        return {
            "ok": False,
            "available": False,
            "backend": str(base_backend),
            "reason": str(base_err or "xcrun metal unavailable"),
            "baseline_ok": False,
            "all_seams_safe": False,
            "inputs": {},
            "unaligned_vec_accesses": fallback_prof.unaligned_vec_accesses,
            "nan_swallow_ops": fallback_prof.nan_swallow_ops,
            "recommendations": [],
        }

    if base_ir is None:
        return {
            "ok": True,
            "available": True,
            "backend": str(base_backend),
            "baseline_ok": False,
            "baseline_compile_error": str(base_err or "baseline compile failed"),
            "all_seams_safe": False,
            "inputs": {},
            "unaligned_vec_accesses": [],
            "nan_swallow_ops": [],
            "recommendations": ["Fix baseline Metal compilation error under standard `device const T*` bindings first."],
        }

    air_prof = parse_air_llvm_ir(
        base_ir, function_name=kernel_name, backend_tag=base_backend, metal_std=metal_std, original_msl=sources[0]
    )
    per_input: dict[str, dict[str, Any]] = {
        name: {"constant_ptr_ok": True, "constant_ptr_error": None, "scalar_ref_ok": True, "scalar_ref_error": None}
        for name in input_names
    }
    for idx_p, ((name, kind), (ir_txt, _, err_txt)) in enumerate(zip(probe_tags, compiled[1:]), start=1):
        p_err = prep_errors[idx_p]
        passed = (ir_txt is not None) and (p_err is None)
        per_input[name][f"{kind}_ok"] = passed
        if not passed:
            per_input[name][f"{kind}_error"] = str(p_err or err_txt or "compile failed")

    failed_const = [n for n, d in per_input.items() if not d["constant_ptr_ok"]]
    failed_scalar = [n for n, d in per_input.items() if not d["scalar_ref_ok"]]
    recs: list[str] = []
    if failed_const:
        recs.append(
            f"Inputs {failed_const} fail when MLX promotes `< 8`-element (`max_constant_array_size = 8`) contiguous tensors to `const constant T*`: "
            "overload pointer helpers on both `device const` and `const constant` (or template `PtrT`), or route tiny tensors (`arr.size < 8`) on the Python host."
        )
    if failed_scalar:
        recs.append(
            f"Inputs {failed_scalar} fail when MLX promotes `0-D` scalars to `const constant T&` (and omits `*_shape`/`*_strides`/`*_ndim`): "
            "guard `arr.ndim == 0` (or `arr.reshape(-1)` with `size >= min_elems`) on the Python host before `mx.fast.metal_kernel`."
        )
    if air_prof.unaligned_vec_accesses:
        bufs = sorted({str(u.get("buffer")) for u in air_prof.unaligned_vec_accesses})
        recs.append(
            f"Buffers {bufs} perform over-aligned vector loads/stores without a dominating `uintptr_t` alignment guard: "
            "zero-copy MLX slices (`arr[1:]`) bind non-16B `MTLBuffer` offsets; use `packed_float4`/`packed_float2` or guard `(uintptr_t(ptr) & 15u) == 0`."
        )
    if air_prof.nan_swallow_ops:
        recs.append(
            f"Kernel uses NaN-absorbing `{air_prof.nan_swallow_ops}` without a surviving per-operand `metal::isnan` guard "
            "(note `-ffast-math` deletes `v != v`): verify `NaN`/`±Inf` propagation with `diff-test --check-nonfinite`."
        )

    all_safe = (
        not failed_const
        and not failed_scalar
        and not air_prof.unaligned_vec_accesses
    )
    return {
        "ok": True,
        "available": True,
        "backend": str(base_backend),
        "baseline_ok": True,
        "baseline_compile_error": None,
        "all_seams_safe": all_safe,
        "inputs": per_input,
        "unaligned_vec_accesses": air_prof.unaligned_vec_accesses,
        "nan_swallow_ops": air_prof.nan_swallow_ops,
        "recommendations": recs,
    }


# ---------------------------------------------------------------------------
# Compiler Driver (Cache -> Local `xcrun metal` -> Lock-Polite Remote `xcrun metal`)
# ---------------------------------------------------------------------------

def _detect_metal_std(code: str, requested_std: str | None = None) -> str:
    if requested_std:
        return requested_std
    from .metal4_audit import requires_metal41_nax, requires_metal4_mpp
    if requires_metal41_nax(code):
        return "metal4.1"
    if requires_metal4_mpp(code):
        return "metal4.0"
    return "metal3.1"


_PROVENANCE_PREFIX = "; metal-xray-provenance: "
_COMPILE_OPTIONS = ["-x", "metal", "-O2", "-S", "-emit-llvm", "-", "-o", "-"]
_PREPROCESS_OPTIONS = [option for option in _COMPILE_OPTIONS if option not in {"-S", "-emit-llvm"}] + ["-E", "-P"]


class _CompileBackend(str):
    """String-compatible backend carrying provenance even when compilation fails."""

    def __new__(cls, value: str, provenance: dict[str, Any] | None = None) -> "_CompileBackend":
        obj = super().__new__(cls, value)
        obj.provenance = provenance or {}
        return obj


_DEFAULT_SUBPROCESS_RUN = subprocess.run
_AIR_CACHE_LOCK = threading.RLock()
_PREP_CACHE_MAX = 512
# Value: whether `TOOLCHAINS=Metal` must be added. Never a frozen `os.environ` snapshot:
# the override env is rebuilt from the live environment on every use.
_XCRUN_ENV_CACHE: dict[tuple[str | None, ...], bool] = {}
_TOOLCHAIN_IDENTITY_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...] | None, dict[str, Any]]] = {}
_XCODE_SELECT_LINK = "/var/db/xcode_select_link"
_PREP_EVIDENCE_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_AUTO_XCRUN_ENV = object()


def _env_toolchain_key() -> tuple[str | None, ...]:
    xcode_link_sig: tuple[int, int, int, int, int] | None = None
    try:
        st = Path(_XCODE_SELECT_LINK).lstat()
        xcode_link_sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        xcode_link_sig = None
    return (
        os.environ.get("DEVELOPER_DIR"),
        os.environ.get("SDKROOT"),
        os.environ.get("TOOLCHAINS"),
        os.environ.get("PATH"),
        str(xcode_link_sig) if xcode_link_sig is not None else None,
    )


def _file_stat_sig(path: str | Path | None) -> tuple[int, int, int, int, int] | None:
    if not path:
        return None
    try:
        st = Path(path).stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def _toolchain_pin(identity: dict[str, Any]) -> tuple[Any, ...] | None:
    """Spawn-free signature of everything a memoized identity depends on.

    Pins the hashed compiler binary, the SDK directory and the `xcode-select`
    active-developer link, so switching Xcode/toolchains invalidates the memo.
    """
    comp_sig = _file_stat_sig(identity.get("compiler_path"))
    if comp_sig is None:
        return None
    try:
        xcode_link: str | None = os.readlink(_XCODE_SELECT_LINK)
    except OSError:
        xcode_link = None
    return (comp_sig, _file_stat_sig(identity.get("sdk_path")), xcode_link)


def _override_env(needs_toolchains: bool) -> dict[str, str] | None:
    return {**os.environ, "TOOLCHAINS": "Metal"} if needs_toolchains else None


def clear_toolchain_caches() -> None:
    """Clear in-process xcrun/toolchain/preprocess memoization caches."""
    with _AIR_CACHE_LOCK:
        _XCRUN_ENV_CACHE.clear()
        _TOOLCHAIN_IDENTITY_CACHE.clear()
        _PREP_EVIDENCE_CACHE.clear()


def local_xcrun_env(*, refresh: bool = False) -> dict[str, str] | None:
    """Return an env dict for local `xcrun metal`, falling back to `TOOLCHAINS=Metal` on macOS 26+/27 cryptex installs."""
    can_cache = subprocess.run is _DEFAULT_SUBPROCESS_RUN
    env_key = _env_toolchain_key()
    if can_cache and not refresh:
        with _AIR_CACHE_LOCK:
            if env_key in _XCRUN_ENV_CACHE:
                return _override_env(_XCRUN_ENV_CACHE[env_key])
    resolved: dict[str, str] | None = None
    found = False
    try:
        probe = subprocess.run(["xcrun", "metal", "-v"], capture_output=True, text=True, timeout=10)
        if probe.returncode == 0:
            resolved = None
            found = True
        else:
            err = (probe.stderr or "") + (probe.stdout or "")
            if "missing Metal Toolchain" in err and "Operation not permitted" not in err:
                if not os.environ.get("TOOLCHAINS"):
                    alt_env = {**os.environ, "TOOLCHAINS": "Metal"}
                    retry = subprocess.run(["xcrun", "metal", "-v"], env=alt_env, capture_output=True, text=True, timeout=10)
                    if retry.returncode == 0:
                        resolved = alt_env
                        found = True
                if not found:
                    # Sandboxed `xcrun` calls on macOS 26+/27 (where Metal.xctoolchain mounts
                    # under /var/run/com.apple.security.cryptexd/mnt) can poison xcrun_db.
                    # If we are currently inside a sandbox that blocks reading cryptexd/mnt,
                    # skip `xcrun -k` so we neither waste ~20s nor poison xcrun_db for the host.
                    cryptex_blocked = (
                        subprocess.run is _DEFAULT_SUBPROCESS_RUN
                        and os.path.exists("/var/run/com.apple.security.cryptexd")
                        and not os.access("/var/run/com.apple.security.cryptexd/mnt", os.R_OK)
                    )
                    kill_res = (
                        None
                        if cryptex_blocked
                        else subprocess.run(["xcrun", "-k"], capture_output=True, text=True, timeout=5)
                    )
                    if kill_res is not None and kill_res.returncode == 0:
                        reprobe = subprocess.run(["xcrun", "metal", "-v"], capture_output=True, text=True, timeout=10)
                        if reprobe.returncode == 0:
                            resolved = None
                            found = True
                        elif not os.environ.get("TOOLCHAINS"):
                            alt_env = {**os.environ, "TOOLCHAINS": "Metal"}
                            retry2 = subprocess.run(["xcrun", "metal", "-v"], env=alt_env, capture_output=True, text=True, timeout=10)
                            if retry2.returncode == 0:
                                resolved = alt_env
                                found = True
                found = True
            elif "Operation not permitted" not in err:
                found = True
    except (OSError, subprocess.SubprocessError):
        pass
    if can_cache and found:
        with _AIR_CACHE_LOCK:
            _XCRUN_ENV_CACHE[env_key] = resolved is not None
    return resolved


_local_xcrun_env = local_xcrun_env


def _toolchain_identity(xcrun_env: Any = _AUTO_XCRUN_ENV, *, refresh: bool = False) -> dict[str, Any]:
    return _toolchain_identity_ex(xcrun_env, refresh=refresh)[0]


def _toolchain_identity_ex(
    xcrun_env: Any = _AUTO_XCRUN_ENV, *, refresh: bool = False
) -> tuple[dict[str, Any], bool]:
    """Return `(identity, served_from_memo)`; `refresh=True` bypasses the memo (and repopulates it)."""
    auto_env = xcrun_env is _AUTO_XCRUN_ENV
    if auto_env:
        xcrun_env = local_xcrun_env(refresh=refresh)
    can_cache = subprocess.run is _DEFAULT_SUBPROCESS_RUN
    eff_toolchains = (xcrun_env or {}).get("TOOLCHAINS") or os.environ.get("TOOLCHAINS")
    cache_key = (_env_toolchain_key(), eff_toolchains)
    memo = None
    if can_cache and not refresh:
        with _AIR_CACHE_LOCK:
            memo = _TOOLCHAIN_IDENTITY_CACHE.get(cache_key)
    if memo is not None:
        expected_sig, cached_ident = memo
        if expected_sig is not None and _toolchain_pin(cached_ident) == expected_sig:
            return dict(cached_ident), True
    identity: dict[str, Any] = {}
    for name, args in (
        ("compiler_path", ["--find", "metal"]),
        ("compiler_version", ["metal", "-v"]),
        ("sdk_path", ["--show-sdk-path"]),
        ("sdk_version", ["--show-sdk-version"]),
        ("sdk_build", ["--show-sdk-build-version"]),
    ):
        try:
            result = subprocess.run(["xcrun", *args], env=xcrun_env, capture_output=True, text=True, timeout=5)
            identity[name] = (result.stdout.strip() or result.stderr.strip()) if result.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            identity[name] = None
    if xcrun_env and xcrun_env.get("TOOLCHAINS"):
        identity["toolchains_override"] = xcrun_env["TOOLCHAINS"]
    identity["compiler_sha256"] = None
    comp_sig = _toolchain_pin(identity)
    if identity["compiler_path"]:
        try:
            digest = hashlib.sha256()
            with Path(identity["compiler_path"]).open("rb") as compiler:
                for chunk in iter(lambda: compiler.read(1024 * 1024), b""):
                    digest.update(chunk)
            identity["compiler_sha256"] = digest.hexdigest()
        except OSError:
            comp_sig = None
    with _AIR_CACHE_LOCK:
        if can_cache and comp_sig is not None and identity.get("compiler_sha256"):
            _TOOLCHAIN_IDENTITY_CACHE[cache_key] = (comp_sig, dict(identity))
        elif can_cache:
            # A toolchain we cannot pin (unhashable compiler, missing tool) must not leave
            # an older pinned identity in place to be served again.
            _TOOLCHAIN_IDENTITY_CACHE.pop(cache_key, None)
    if auto_env and can_cache and not refresh and not identity.get("compiler_path"):
        # A concurrent sandboxed process may have poisoned per-user xcrun_db mid-process; heal once.
        return _toolchain_identity_ex(_AUTO_XCRUN_ENV, refresh=True)
    return identity, False


_DEFAULT_TOOLCHAIN_IDENTITY = _toolchain_identity


def _preprocessed_specialization_evidence(preprocessed: str | None, error: str | None = None) -> dict[str, Any]:
    """Inspect active compiler-expanded declarations, never inactive raw source.

    Must stay self-contained (stdlib `hashlib` + `re` only) because remote batch compilation
    embeds `inspect.getsource(_preprocessed_specialization_evidence)` over SSH.
    """
    evidence: dict[str, Any] = {
        "status": "unavailable", "origin": "compiler_preprocessor",
        "preprocessed_sha256": None, "error": error,
    }
    if preprocessed is None:
        return evidence
    evidence["preprocessed_sha256"] = hashlib.sha256(preprocessed.encode("utf-8")).hexdigest()
    tokens = re.sub(
        r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
        " ",
        re.sub(r"\\\r?\n", "", preprocessed),
        flags=re.S,
    )
    if re.search(r"(?m)^\s*(?:#|%:|\?\?=)\s*(?!pragma\b)[A-Za-z_]", tokens):
        evidence["error"] = "Compiler output still contains unexpanded preprocessor directives"
        return evidence

    fc_decl_re = re.compile(
        r"\b(?:static\s+)?(?:constant\s+(?:(?:constexpr|const)\s+)?|constexpr\s+(?:(?:constant|const)\s+)?)"
        r"(?:(?:unsigned|signed|short|long)\s+)*[A-Za-z_][A-Za-z0-9_:<>]*\s+"
        r"[A-Za-z_][A-Za-z0-9_]*\s*"
        r"\[\[\s*function_constant\s*\([^;\]]+\)\s*\]\]"
    )
    has_unmaterialized_decl = bool(fc_decl_re.search(tokens))
    # Distinguish `[[function_constant(N)]]` declarations from conditional binding references
    # like `[[buffer(1), function_constant(flag)]]`. Once `flag` is materialized into a `constant` /
    # `constexpr` declaration, the conditional binding is fully specialized; any non-identifier
    # `function_constant(...)` argument (such as `0`, `0u`, `0x0`, `(0)`, or `IDX + 1`) is a declaration.
    has_unresolved_cond_ref = False
    if not has_unmaterialized_decl and "function_constant" in tokens:
        materialized_names = {
            m.group(1)
            for m in re.finditer(
                r"\b(?:static\s+)?(?:constant\s+(?:(?:constexpr|const)\s+)?|constexpr\s+(?:(?:constant|const)\s+)?)"
                r"(?:(?:unsigned|signed|short|long)\s+)*[A-Za-z_][A-Za-z0-9_:<>]*\s+([A-Za-z_]\w*)\s*=",
                tokens,
            )
        }
        for fm in re.finditer(r"\bfunction_constant\s*\(([^)]*)\)", tokens):
            inner_arg = fm.group(1).strip()
            if not re.fullmatch(r"[A-Za-z_]\w*", inner_arg) or inner_arg not in materialized_names:
                has_unresolved_cond_ref = True
                break

    if has_unmaterialized_decl or has_unresolved_cond_ref:
        evidence["status"] = "unresolved"
    else:
        evidence["status"] = "materialized_or_absent"
    return evidence


_MACRO_DEFINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:=[^\x00\r\n]*)?$")
_FC_DECL_RE = re.compile(
    r"(?P<prefix>\b(?:static\s+)?constant\s+(?:const\s+)?)"
    r"(?P<type>(?:(?:unsigned|signed|short|long)\s+)*[A-Za-z_][A-Za-z0-9_:<>]*)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"\[\[\s*function_constant\s*\(\s*\(*\s*(?P<index>(?:0[xX][0-9a-fA-F]+|\d+))[uUlL]*\s*\)*\s*\)\s*\]\]\s*"
    r"(?:=\s*(?P<default>[^;]+?)\s*)?;"
)


def _parse_fc_index_literal(raw_idx: str) -> int:
    s = raw_idx.strip()
    if s.startswith(("0x", "0X")):
        return int(s, 16)
    if len(s) > 1 and s.startswith("0"):
        if any(ch not in "01234567" for ch in s):
            raise ValueError(f"Invalid octal function_constant index literal: {raw_idx!r}")
        return int(s, 8)
    return int(s, 10)


def extract_function_constants(source: str) -> list[dict[str, Any]]:
    """Extract sorted `[[function_constant(N)]]` declarations from MSL source."""
    from .msl_source import mask_noncode

    if not source or "function_constant" not in source:
        return []
    tokens = mask_noncode(source)
    found: dict[int, dict[str, Any]] = {}
    for m in _FC_DECL_RE.finditer(tokens):
        idx = _parse_fc_index_literal(m.group("index"))
        found.setdefault(idx, {
            "index": idx,
            "name": m.group("name"),
            "type": " ".join(m.group("type").split()),
        })
    return [found[idx] for idx in sorted(found)]


def normalize_include_dirs(include_dirs: Sequence[str] | None) -> tuple[str, ...]:
    """Validate and resolve `-I` include directories."""
    if not include_dirs:
        return ()
    resolved: list[str] = []
    for raw in include_dirs:
        if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
            raise ValueError(f"invalid include directory: {raw!r}")
        p = Path(raw).expanduser()
        try:
            real = p.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"include directory does not exist: {raw}") from exc
        if not real.is_dir():
            raise ValueError(f"include path is not a directory: {raw}")
        resolved.append(str(real))
    return tuple(resolved)


def normalize_defines(defines: Sequence[str] | None) -> tuple[str, ...]:
    """Validate `-D` preprocessor macro definitions (`NAME` or `NAME=VALUE`)."""
    if not defines:
        return ()
    out: list[str] = []
    for raw in defines:
        if not isinstance(raw, str) or not _MACRO_DEFINE_RE.match(raw):
            raise ValueError(f"invalid preprocessor define: {raw!r}")
        out.append(raw)
    return tuple(out)


def _coerce_fc_value(raw: Any, label: str) -> bool | int | float:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw):
            raise ValueError(f"function constant {label} must be finite")
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        low = s.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        try:
            return int(s, 0)
        except ValueError:
            pass
        try:
            f = float(s)
        except ValueError as exc:
            raise ValueError(f"invalid function constant value for {label}: {raw!r}") from exc
        if not math.isfinite(f):
            raise ValueError(f"function constant {label} must be finite")
        return f
    raise ValueError(f"unsupported function constant value type for {label}: {type(raw).__name__}")


def parse_function_constants(
    raw_items: Sequence[str] | None = None,
    raw_json: dict[str, Any] | None = None,
) -> dict[int, bool | int | float]:
    """Parse `--fc INDEX=VALUE` flags and/or `--fc-json` mapping into `{index: value}`."""
    parsed: dict[int, bool | int | float] = {}
    if raw_json is not None:
        if not isinstance(raw_json, dict):
            raise ValueError("--fc-json must be a JSON object mapping index -> value")
        for k, v in raw_json.items():
            if not isinstance(k, str) or not k.strip().isascii() or not k.strip().isdigit():
                raise ValueError(f"invalid function constant index in --fc-json: {k!r}")
            idx = int(k.strip())
            parsed[idx] = _coerce_fc_value(v, str(idx))
    for item in (raw_items or ()):
        if not isinstance(item, str) or "=" not in item:
            raise ValueError(f"invalid --fc specification (expected INDEX=VALUE): {item!r}")
        lhs, rhs = item.split("=", 1)
        lhs = lhs.strip()
        if not lhs.isascii() or not lhs.isdigit():
            raise ValueError(f"invalid function constant index: {lhs!r}")
        idx = int(lhs)
        val = _coerce_fc_value(rhs, lhs)
        if idx in parsed and (type(parsed[idx]) is not type(val) or parsed[idx] != val):
            raise ValueError(f"conflicting function constant values for index {idx}")
        parsed[idx] = val
    return parsed


_FC_INT_LIMITS: dict[str, tuple[int, int, str]] = {
    "char": (-128, 127, ""),
    "signed char": (-128, 127, ""),
    "int8_t": (-128, 127, ""),
    "uchar": (0, 255, "u"),
    "unsigned char": (0, 255, "u"),
    "uint8_t": (0, 255, "u"),
    "short": (-32768, 32767, ""),
    "signed short": (-32768, 32767, ""),
    "int16_t": (-32768, 32767, ""),
    "ushort": (0, 65535, "u"),
    "unsigned short": (0, 65535, "u"),
    "uint16_t": (0, 65535, "u"),
    "int": (-(2**31), 2**31 - 1, ""),
    "signed": (-(2**31), 2**31 - 1, ""),
    "signed int": (-(2**31), 2**31 - 1, ""),
    "int32_t": (-(2**31), 2**31 - 1, ""),
    "uint": (0, 2**32 - 1, "u"),
    "unsigned": (0, 2**32 - 1, "u"),
    "unsigned int": (0, 2**32 - 1, "u"),
    "uint32_t": (0, 2**32 - 1, "u"),
    "long": (-(2**63), 2**63 - 1, "l"),
    "signed long": (-(2**63), 2**63 - 1, "l"),
    "int64_t": (-(2**63), 2**63 - 1, "l"),
    "ulong": (0, 2**64 - 1, "ul"),
    "unsigned long": (0, 2**64 - 1, "ul"),
    "uint64_t": (0, 2**64 - 1, "ul"),
    "size_t": (0, 2**64 - 1, "ul"),
}


def _format_msl_fc_literal(msl_type: str, value: bool | int | float, name: str = "fc") -> str:
    norm = " ".join(msl_type.split())
    if norm.startswith("metal::"):
        norm = norm[len("metal::"):]
    if norm == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"function constant {name} ({msl_type}) requires a boolean value")
        return "true" if value else "false"
    if isinstance(value, bool):
        raise ValueError(f"function constant {name} ({msl_type}) does not accept a boolean value")
    if norm in _FC_INT_LIMITS:
        lo, hi, suffix = _FC_INT_LIMITS[norm]
        if not isinstance(value, int) or not (lo <= value <= hi):
            raise ValueError(f"function constant {name} ({msl_type}) requires an integer in [{lo}, {hi}]")
        return f"{value}{suffix}"
    if norm in ("float", "half", "bfloat"):
        max_abs = 65504.0 if norm == "half" else 3.4028234663852886e38
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or abs(float(value)) > max_abs:
            raise ValueError(f"function constant {name} ({msl_type}) requires a finite representable float")
        return f"{float(value)!r}f"
    raise ValueError(f"unsupported function constant type {msl_type!r} on {name}")


def _zero_msl_fc_literal(msl_type: str) -> str:
    norm = " ".join(msl_type.split())
    if norm.startswith("metal::"):
        norm = norm[len("metal::"):]
    if norm == "bool":
        return "false"
    if norm in _FC_INT_LIMITS:
        _, _, suffix = _FC_INT_LIMITS[norm]
        return f"0{suffix}"
    if norm in ("float", "half", "bfloat"):
        return f"{msl_type}(0.0f)" if norm in ("half", "bfloat") else "0.0f"
    return f"{msl_type}(0)"


def specialize_function_constants(
    source: str,
    fc_values: dict[int, bool | int | float],
    *,
    materialize_unset_optionals: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Materialize `[[function_constant(N)]]` declarations into `constexpr` constants for AIR/PSO analysis."""
    from .msl_source import mask_noncode

    if not fc_values and not materialize_unset_optionals:
        return source, {"requested": {}, "applied": {}, "unmatched_indices": []}
    tokens = mask_noncode(source)
    declarations: list[re.Match[str]] = list(_FC_DECL_RE.finditer(tokens))
    applied: dict[str, dict[str, Any]] = {}
    matched_indices: set[int] = set()
    edits: list[tuple[int, int, str]] = []
    defined_checks_by_name: dict[str, list[tuple[int, int]]] = {}

    for chk in re.finditer(r"\bis_function_constant_defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", tokens):
        defined_checks_by_name.setdefault(chk.group(1), []).append((chk.start(), chk.end()))

    for match in declarations:
        idx = _parse_fc_index_literal(match.group("index"))
        typ = match.group("type")
        name = match.group("name")
        prefix = match.group("prefix")
        default_span = match.span("default") if match.group("default") is not None else None
        if idx in fc_values:
            val = fc_values[idx]
            lit = _format_msl_fc_literal(typ, val, name=name)
            matched_indices.add(idx)
            applied[name] = {"index": idx, "value": val}
            edits.append((match.start(), match.end(), f"{prefix}constexpr {typ} {name} = {lit};"))
            for c_start, c_end in defined_checks_by_name.get(name, ()):
                edits.append((c_start, c_end, "true"))
        elif materialize_unset_optionals:
            if default_span is not None:
                for c_start, c_end in defined_checks_by_name.get(name, ()):
                    edits.append((c_start, c_end, "false"))
                default_expr = source[default_span[0]:default_span[1]].strip()
                edits.append((match.start(), match.end(), f"{prefix}constexpr {typ} {name} = {default_expr};"))
            elif defined_checks_by_name.get(name):
                # In Metal, an unset FC queried via `is_function_constant_defined(name)` is optional:
                # fold `is_function_constant_defined(name) -> false` and materialize a typed zero constant
                # if dead guarded branches still reference `name` (or elide if unreferenced elsewhere).
                excluded_spans = [(match.start(), match.end()), *defined_checks_by_name.get(name, ())]
                has_other_ref = any(
                    not any(es <= ref.start() and ref.end() <= ee for es, ee in excluded_spans)
                    for ref in re.finditer(rf"\b{re.escape(name)}\b", tokens)
                )
                for c_start, c_end in defined_checks_by_name.get(name, ()):
                    edits.append((c_start, c_end, "false"))
                if has_other_ref:
                    zero_lit = _zero_msl_fc_literal(typ)
                    edits.append((match.start(), match.end(), f"{prefix}constexpr {typ} {name} = {zero_lit};"))
                else:
                    edits.append((match.start(), match.end(), ""))
        elif defined_checks_by_name.get(name) and default_span is None:
            # Direct/partial specialization where `name` is ONLY queried via `is_function_constant_defined(name)`
            # and never read as a value anywhere else: safe to fold the query to `false` and elide the dead decl.
            excluded_spans = [(match.start(), match.end()), *defined_checks_by_name.get(name, ())]
            has_other_ref = any(
                not any(es <= ref.start() and ref.end() <= ee for es, ee in excluded_spans)
                for ref in re.finditer(rf"\b{re.escape(name)}\b", tokens)
            )
            if not has_other_ref:
                for c_start, c_end in defined_checks_by_name.get(name, ()):
                    edits.append((c_start, c_end, "false"))
                edits.append((match.start(), match.end(), ""))

    pieces: list[str] = []
    cursor = 0
    for start, stop, replacement in sorted(edits, key=lambda e: (e[0], e[1])):
        if start < cursor:
            continue
        pieces.extend((source[cursor:start], replacement))
        cursor = stop
    pieces.append(source[cursor:])
    out = "".join(pieces)

    meta = {
        "requested": {str(k): v for k, v in sorted(fc_values.items())},
        "applied": applied,
        "unmatched_indices": sorted(idx for idx in fc_values if idx not in matched_indices),
    }
    return out, meta


def _run_single_remote_preprocess(
    code: str,
    metal_std: str,
    *,
    fast_math: bool = True,
    defines: Sequence[str] = (),
    remote_hosts: tuple[str, ...] = DEFAULT_REMOTE_COMPILER_HOSTS,
) -> tuple[str | None, str | None]:
    def_flags = [f"-D{d}" for d in defines]
    opts = [*def_flags, *(_PREPROCESS_OPTIONS if fast_math else ["-fno-fast-math", *_PREPROCESS_OPTIONS])]
    script = (
        "import json, os, subprocess, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "env = None\n"
        "p = subprocess.run(['xcrun', 'metal', '-v'], text=True, capture_output=True, timeout=5)\n"
        "if p.returncode != 0 and 'missing Metal Toolchain' in (p.stderr or '') + (p.stdout or '') and not os.environ.get('TOOLCHAINS'):\n"
        "    alt = dict(os.environ, TOOLCHAINS='Metal')\n"
        "    if subprocess.run(['xcrun', 'metal', '-v'], env=alt, text=True, capture_output=True, timeout=5).returncode == 0:\n"
        "        env = alt\n"
        "res = subprocess.run(['nice', '-n', '15', 'xcrun', 'metal', '-std=' + req['std']] + req['opts'], env=env, input=req['code'], text=True, capture_output=True, timeout=15)\n"
        "sys.stdout.write(json.dumps({'ok': res.returncode == 0, 'out': res.stdout, 'err': res.stderr[-2000:]}))\n"
    )
    last_err = "Remote preprocessing unavailable"
    for host in _select_polite_remote_host(remote_hosts):
        try:
            proc = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, f"/usr/bin/python3 -c {shlex.quote(script)}"],
                input=json.dumps({"code": code, "std": metal_std, "opts": opts}),
                capture_output=True, text=True, timeout=30,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                resp = json.loads(proc.stdout)
                if resp.get("ok"):
                    return str(resp["out"]), None
                last_err = str(resp.get("err") or "Remote preprocessing failed")
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            last_err = str(exc)
    return None, last_err


def prepare_msl_for_analysis(
    code: str,
    *,
    metal_std: str | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    function_constants: dict[int, bool | int | float] | None = None,
    materialize_unset_optionals: bool = False,
    fast_math: bool = True,
    allow_remote: bool = False,
) -> tuple[str | None, dict[str, Any], str | None]:
    """Expand `-I`/`-D` preprocessor inputs and materialize `--fc` function constants before AIR/PSO analysis."""
    inc = normalize_include_dirs(include_dirs)
    defs = normalize_defines(defines)
    fc = dict(function_constants or {})
    if not inc and not defs and not fc and not materialize_unset_optionals:
        return code, {}, None
    std = _detect_metal_std(code, metal_std)
    preprocessed, err = _run_single_local_preprocess(
        code, std, fast_math=fast_math, include_dirs=inc, defines=defs,
    )
    if preprocessed is None and allow_remote and not inc and os.environ.get("METAL_XRAY_NO_REMOTE") != "1":
        preprocessed, err = _run_single_remote_preprocess(
            code, std, fast_math=fast_math, defines=defs,
        )
    if preprocessed is None:
        return None, {"include_dirs": list(inc), "defines": list(defs)}, err or "Preprocessing failed"
    info: dict[str, Any] = {
        "include_dirs": list(inc),
        "defines": list(defs),
        "preprocessed_std": std,
    }
    if fc or materialize_unset_optionals:
        preprocessed, fc_meta = specialize_function_constants(
            preprocessed, fc, materialize_unset_optionals=materialize_unset_optionals,
        )
        info["function_constants"] = fc_meta
    return preprocessed, info, None


def _compile_provenance(
    code: str,
    requested_std: str | None,
    toolchain: dict[str, Any],
    host: str,
    *,
    fast_math: bool = True,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
) -> dict[str, Any]:
    std = _detect_metal_std(code, requested_std)
    inc = tuple(include_dirs)
    defs = tuple(defines)
    # The string API has no source-root/include-path contract. Even macro includes
    # and conditional includes must disable reuse rather than hash just the MSL.
    untracked = (
        bool(inc) or bool(defs)
        or any(token in code for token in ("#", "%:", "??="))
        or bool(re.search(r"\b(?:import|__has_include)\b", code))
    )
    complete_toolchain = all(toolchain.get(k) for k in (
        "compiler_path", "compiler_version", "compiler_sha256", "sdk_path", "sdk_version", "sdk_build",
    ))
    extra_flags = ([] if fast_math else ["-fno-fast-math"]) + [f"-I{d}" for d in inc] + [f"-D{d}" for d in defs]
    return {
        "requested_metal_std": requested_std,
        "effective_metal_std": std,
        "fast_math": bool(fast_math),
        "include_dirs": list(inc),
        "defines": list(defs),
        "source_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "specialization_evidence": _preprocessed_specialization_evidence(None, "Preprocessing has not succeeded"),
        "options": [f"-std={std}", *extra_flags, *_COMPILE_OPTIONS],
        "preprocessing_options": [f"-std={std}", *extra_flags, *_PREPROCESS_OPTIONS],
        "toolchain": toolchain,
        "host": host,
        "dependencies": {
            "tracked": not untracked,
            "directives": re.findall(r"(?m)^\s*#.*$", code),
            "reason": "Preprocessor/include dependencies are not tracked by the string API." if untracked else None,
        },
        "environment": {
            **{k: os.environ.get(k) for k in (
                "DEVELOPER_DIR", "SDKROOT", "CPATH", "CPLUS_INCLUDE_PATH", "MACOSX_DEPLOYMENT_TARGET",
            )},
            "TOOLCHAINS": toolchain.get("toolchains_override") or os.environ.get("TOOLCHAINS"),
        } if host == "local" else None,
        "cache_eligible": not untracked and complete_toolchain and host == "local",
        "cache_hit": False,
        "compile_succeeded": False,
    }


def _compilation_identity(provenance: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in provenance.items() if key not in {
        "cache_hit", "compile_succeeded", "error",
    }}


def _pre_preprocess_key(provenance: dict[str, Any]) -> str:
    ident = {k: v for k, v in _compilation_identity(provenance).items() if k != "specialization_evidence"}
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode("utf-8")).hexdigest()


def _cache_key(provenance: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(_compilation_identity(provenance), sort_keys=True).encode("utf-8")).hexdigest()


def _with_provenance(ir: str, provenance: dict[str, Any]) -> str:
    return _PROVENANCE_PREFIX + json.dumps(provenance, sort_keys=True) + "\n" + ir


def _probe_remote_host_lock(host: str) -> tuple[str, str | None]:
    try:
        p = subprocess.run(
            [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host,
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
            return host, ("free" if (st == "free" or not st) else "busy")
    except Exception:
        pass
    return host, None


def _select_polite_remote_host(candidates: tuple[str, ...]) -> list[str]:
    """Order remote `xcrun metal` CPU hosts so unlocked/non-timing nodes come first (`P1.3`)."""
    env_override = os.environ.get("METAL_XRAY_COMPILER_HOST")
    if env_override:
        return [env_override]
    if not candidates:
        return []
    if len(candidates) > 1 and subprocess.run is _DEFAULT_SUBPROCESS_RUN:
        with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
            outcomes = list(pool.map(_probe_remote_host_lock, candidates))
    else:
        outcomes = [_probe_remote_host_lock(h) for h in candidates]
    free_hosts = [h for h, state in outcomes if state == "free"]
    busy_hosts = [h for h, state in outcomes if state == "busy"]
    return free_hosts + busy_hosts


def _try_load_cached_air(cache_dir: Path, key: str, provenance: dict[str, Any]) -> str | None:
    try:
        cached = json.loads((cache_dir / f"{key}.json").read_text(encoding="utf-8"))
        cached_ir = cached["ir"]
        cached_provenance = cached.get("provenance")
        if (
            isinstance(cached_provenance, dict)
            and cached_provenance.get("compile_succeeded") is True
            and _compilation_identity(cached_provenance) == _compilation_identity(provenance)
            and isinstance(cached_ir, str) and cached_ir.strip()
            and cached.get("ir_sha256") == hashlib.sha256(cached_ir.encode("utf-8")).hexdigest()
        ):
            return cached_ir
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def compile_msl_batch_to_air(
    items: list[tuple[str, str | None]],
    *,
    remote_hosts: tuple[str, ...] = DEFAULT_REMOTE_COMPILER_HOSTS,
    allow_remote: bool = True,
    fast_math: bool = True,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    _identity_retry: bool = True,
) -> list[tuple[str | None, str, str | None]]:
    """Compile exact standards; the backend string also exposes `.provenance`.

    Successful IR embeds the same provenance as an LLVM comment. Failed builds
    are never cached; includes disable caching until their transitive contents
    can be tracked. No standard is silently downgraded.
    """
    if not items:
        return []
    inc = normalize_include_dirs(include_dirs)
    defs = normalize_defines(defines)
    if _toolchain_identity is _DEFAULT_TOOLCHAIN_IDENTITY:
        toolchain, identity_from_memo = _toolchain_identity_ex()
    else:
        toolchain, identity_from_memo = _toolchain_identity(), False
    if toolchain.get("compiler_path") and toolchain.get("compiler_version"):
        results: list[tuple[str | None, str, str | None] | None] = [None] * len(items)
        cache_dir = _get_air_cache_dir()
        can_fast_prep = (
            subprocess.run is _DEFAULT_SUBPROCESS_RUN
            and _run_single_local_preprocess is _DEFAULT_LOCAL_PREPROCESS
        )
        can_parallel = (
            can_fast_prep
            and _run_single_local_xcrun is _DEFAULT_LOCAL_XCRUN
        )

        miss_groups: dict[tuple[str, str | None], list[int]] = {}
        miss_order: list[tuple[str, str | None]] = []

        for idx, (code, requested) in enumerate(items):
            provenance = _compile_provenance(
                code, requested, toolchain, "local",
                fast_math=fast_math, include_dirs=inc, defines=defs,
            )
            if provenance["cache_eligible"] and can_fast_prep:
                prep_key = _pre_preprocess_key(provenance)
                with _AIR_CACHE_LOCK:
                    cached_ev = _PREP_EVIDENCE_CACHE.get(prep_key)
                    if cached_ev is not None:
                        _PREP_EVIDENCE_CACHE.move_to_end(prep_key)
                        cached_ev = dict(cached_ev)
                if cached_ev is None:
                    try:
                        loaded_ev = json.loads((cache_dir / f"{prep_key}.prep").read_text(encoding="utf-8"))
                        if isinstance(loaded_ev, dict) and loaded_ev.get("status") != "unavailable":
                            cached_ev = loaded_ev
                            with _AIR_CACHE_LOCK:
                                _PREP_EVIDENCE_CACHE[prep_key] = dict(cached_ev)
                                while len(_PREP_EVIDENCE_CACHE) > _PREP_CACHE_MAX:
                                    _PREP_EVIDENCE_CACHE.popitem(last=False)
                    except (OSError, ValueError, TypeError):
                        cached_ev = None
                if cached_ev is not None:
                    candidate_prov = {**copy.deepcopy(provenance), "specialization_evidence": dict(cached_ev)}
                    fast_key = _cache_key(candidate_prov)
                    cached_ir = _try_load_cached_air(cache_dir, fast_key, candidate_prov)
                    if cached_ir is not None:
                        candidate_prov["cache_hit"] = True
                        candidate_prov["compile_succeeded"] = True
                        candidate_prov["error"] = None
                        backend = _CompileBackend("local_xcrun_air", candidate_prov)
                        results[idx] = (_with_provenance(cached_ir, candidate_prov), backend, None)
                        continue
            pair = (code, requested)
            if can_parallel:
                if pair not in miss_groups:
                    miss_groups[pair] = []
                    miss_order.append(pair)
                miss_groups[pair].append(idx)
            else:
                miss_order.append((code, requested, idx))  # type: ignore[arg-type]

        if miss_order and identity_from_memo:
            # Misses spawn the compiler anyway: re-derive the identity without the memo so the
            # IR is never labelled (and cached) under a toolchain `xcrun` no longer resolves to.
            refreshed = _toolchain_identity(refresh=True)
            if refreshed != toolchain and _identity_retry:
                # The memo was stale, so the cache hits above were keyed by the wrong compiler.
                # Redo the whole lookup under the live identity (now memoized).
                return compile_msl_batch_to_air(
                    items, remote_hosts=remote_hosts, allow_remote=allow_remote,
                    fast_math=fast_math, include_dirs=inc, defines=defs, _identity_retry=False,
                )
            toolchain = refreshed

        def _compile_miss(code: str, requested: str | None) -> tuple[str | None, _CompileBackend, str | None]:
            provenance = _compile_provenance(
                code, requested, toolchain, "local",
                fast_math=fast_math, include_dirs=inc, defines=defs,
            )
            prep_key = _pre_preprocess_key(provenance) if (provenance["cache_eligible"] and can_fast_prep) else None
            ir: str | None = None
            err: str | None = None
            extra_kw: dict[str, Any] = {}
            if not fast_math:
                extra_kw["fast_math"] = False
            if inc:
                extra_kw["include_dirs"] = inc
            if defs:
                extra_kw["defines"] = defs
            preprocessed, preprocess_error = _run_single_local_preprocess(
                code, provenance["effective_metal_std"], **extra_kw
            )
            provenance["specialization_evidence"] = _preprocessed_specialization_evidence(preprocessed, preprocess_error)
            provenance["cache_eligible"] = (
                provenance["cache_eligible"] and provenance["specialization_evidence"]["status"] != "unavailable"
            )
            key = _cache_key(provenance)
            if provenance["cache_eligible"]:
                ir = _try_load_cached_air(cache_dir, key, provenance)
                if ir is not None:
                    provenance["cache_hit"] = True
                    if can_fast_prep:
                        pk = prep_key or _pre_preprocess_key(provenance)
                        _save_prep_sidecar(cache_dir, pk, provenance["specialization_evidence"])
            if ir is None:
                ir, err = _run_single_local_xcrun(
                    code, provenance["effective_metal_std"], **extra_kw
                )
                provenance["compile_succeeded"] = ir is not None
                provenance["error"] = err
                if ir and provenance["cache_eligible"]:
                    _save_cache(cache_dir, key, ir, provenance)
                    if can_fast_prep:
                        pk = prep_key or _pre_preprocess_key(provenance)
                        _save_prep_sidecar(cache_dir, pk, provenance["specialization_evidence"])
            provenance["compile_succeeded"] = ir is not None
            provenance["error"] = err
            backend = _CompileBackend("local_xcrun_air" if ir else "compile_failed", provenance)
            return (_with_provenance(ir, provenance) if ir else None, backend, err)

        if can_parallel:
            if len(miss_order) > 1:
                local_xcrun_env()
                workers = min(len(miss_order), max(1, os.cpu_count() or 8))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    compiled_misses = list(pool.map(lambda p: _compile_miss(p[0], p[1]), miss_order))
            else:
                compiled_misses = [_compile_miss(c, r) for c, r in miss_order]
            for pair, outcome in zip(miss_order, compiled_misses):
                ir_text, base_backend, err_msg = outcome
                for dup_pos, idx in enumerate(miss_groups[pair]):
                    prov_copy = copy.deepcopy(getattr(base_backend, "provenance", {}))
                    if dup_pos > 0 and ir_text is not None and prov_copy.get("cache_eligible"):
                        prov_copy["cache_hit"] = True
                        raw_ir = ir_text.split("\n", 1)[1] if ir_text.startswith(_PROVENANCE_PREFIX) else ir_text
                        slot_ir = _with_provenance(raw_ir, prov_copy)
                    else:
                        slot_ir = ir_text
                    results[idx] = (slot_ir, _CompileBackend(str(base_backend), prov_copy), err_msg)
        else:
            for entry in miss_order:
                c, r, idx = entry  # type: ignore[misc]
                results[idx] = _compile_miss(c, r)

        return [res for res in results if res is not None]

    if allow_remote and os.environ.get("METAL_XRAY_NO_REMOTE") != "1":
        remote_script = (
            "from __future__ import annotations\n"
            "import hashlib, json, re, subprocess, sys\n"
            + inspect.getsource(_preprocessed_specialization_evidence) + "\n"
            "items = json.loads(sys.stdin.read())\n"
            "import os\n"
            "def _run(argv, env, **kw):\n"
            "    return subprocess.run(argv, env=env, text=True, capture_output=True, **kw)\n"
            "xenv = None\n"
            "try:\n"
            "    probe = _run(['xcrun', 'metal', '-v'], None, timeout=5)\n"
            "    if (probe.returncode != 0 and 'missing Metal Toolchain' in (probe.stderr or '') + (probe.stdout or '')\n"
            "            and not os.environ.get('TOOLCHAINS')):\n"
            "        alt = dict(os.environ, TOOLCHAINS='Metal')\n"
            "        if _run(['xcrun', 'metal', '-v'], alt, timeout=5).returncode == 0:\n"
            "            xenv = alt\n"
            "except (OSError, subprocess.SubprocessError):\n"
            "    pass\n"
            "toolchain = {}\n"
            "for name, args in [('compiler_path',['--find','metal']), ('compiler_version',['metal','-v']), "
            "('sdk_path',['--show-sdk-path']), ('sdk_version',['--show-sdk-version']), ('sdk_build',['--show-sdk-build-version'])]:\n"
            "    try:\n"
            "        p = _run(['xcrun'] + args, xenv, timeout=5)\n"
            "        toolchain[name] = (p.stdout.strip() or p.stderr.strip()) if p.returncode == 0 else None\n"
            "    except (OSError, subprocess.SubprocessError):\n"
            "        toolchain[name] = None\n"
            "if xenv is not None:\n"
            "    toolchain['toolchains_override'] = 'Metal'\n"
            "out = []\n"
            "for it in items:\n"
            "    try:\n"
            "        pp = _run(['nice','-n','15','xcrun','metal','-std=' + it['std']] + it['preprocess_options'], xenv,\n"
            "                  input=it['code'], timeout=15)\n"
            "        evidence = _preprocessed_specialization_evidence(pp.stdout if pp.returncode == 0 else None,\n"
            "                   None if pp.returncode == 0 else (pp.stderr[-2000:] or 'Preprocessing failed'))\n"
            "    except (OSError, subprocess.SubprocessError) as exc:\n"
            "        evidence = _preprocessed_specialization_evidence(None, str(exc))\n"
            "    try:\n"
            "        p = _run(['nice','-n','15','xcrun','metal','-std=' + it['std']] + it['options'], xenv,\n"
            "                 input=it['code'], timeout=15)\n"
            "        ir = p.stdout if p.returncode == 0 and p.stdout.strip() else None\n"
            "        err = None if ir else (p.stderr[-2000:] or 'Compiler produced no AIR')\n"
            "    except (OSError, subprocess.SubprocessError) as exc:\n"
            "        ir, err = None, str(exc)\n"
            "    out.append({'ir':ir, 'err':err, 'toolchain':toolchain, 'specialization_evidence':evidence})\n"
            "sys.stdout.write(json.dumps(out))\n"
        )
        def_flags = [f"-D{d}" for d in defs]
        remote_compile_opts = [*def_flags, *(_COMPILE_OPTIONS if fast_math else ["-fno-fast-math", *_COMPILE_OPTIONS])]
        remote_preprocess_opts = [*def_flags, *(_PREPROCESS_OPTIONS if fast_math else ["-fno-fast-math", *_PREPROCESS_OPTIONS])]
        payload = [
            {"code": code, "std": _detect_metal_std(code, std), "options": remote_compile_opts, "preprocess_options": remote_preprocess_opts}
            for code, std in items
        ]
        remote_failures: list[tuple[str | None, _CompileBackend, str | None]] | None = None
        for host in _select_polite_remote_host(remote_hosts):
            try:
                batch_outs: list[dict[str, Any]] = []
                for start in range(0, len(payload), 20):
                    proc = subprocess.run(
                        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host,
                         f"/usr/bin/python3 -c {shlex.quote(remote_script)}"],
                        input=json.dumps(payload[start:start + 20]),
                        capture_output=True, text=True, timeout=660,
                    )
                    if proc.returncode != 0:
                        raise ValueError("Remote compiler transport failed")
                    batch_outs.extend(json.loads(proc.stdout))
                if len(batch_outs) != len(items):
                    raise ValueError("Incomplete remote compiler response")
                if not all(
                    isinstance(res, dict) and isinstance(res.get("toolchain"), dict)
                    and isinstance(res.get("specialization_evidence"), dict)
                    and (res.get("ir") is None or isinstance(res.get("ir"), str))
                    for res in batch_outs
                ):
                    raise ValueError("Malformed remote compiler response")
                results = []
                any_success = False
                for (code, requested), res in zip(items, batch_outs):
                    provenance = _compile_provenance(code, requested, res["toolchain"], host, fast_math=fast_math)
                    provenance["specialization_evidence"] = res["specialization_evidence"]
                    ir, err = res["ir"], res["err"]
                    provenance["compile_succeeded"] = ir is not None
                    provenance["error"] = err
                    backend = _CompileBackend(f"remote_xcrun_air:{host}" if ir else "compile_failed", provenance)
                    results.append((_with_provenance(ir, provenance) if ir else None, backend, err))
                    any_success = any_success or ir is not None
                toolchain_complete = all(
                    isinstance(res.get("toolchain"), dict) and res["toolchain"].get("compiler_path")
                    and res["toolchain"].get("compiler_version") for res in batch_outs
                )
                if any_success or toolchain_complete:
                    # A working compiler's errors are the verdict; recompiling them on the next
                    # (possibly busy) host would only repeat them.
                    return results
                # No usable compiler on this host: try the next one, but keep these verdicts
                # rather than reporting the compiler as unavailable if every host is broken.
                remote_failures = results
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
                continue
        if remote_failures is not None:
            return remote_failures

    results = []
    for code, requested in items:
        provenance = _compile_provenance(code, requested, toolchain, "local", fast_math=fast_math)
        err = "xcrun metal unavailable in current environment"
        provenance["error"] = err
        results.append((None, _CompileBackend("static_msl_fallback", provenance), err))
    return results


def compile_msl_to_air(
    code: str,
    *,
    metal_std: str | None = None,
    allow_remote: bool = True,
    fast_math: bool = True,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
) -> tuple[str | None, str, str | None]:
    return compile_msl_batch_to_air(
        [(code, metal_std)],
        allow_remote=allow_remote,
        fast_math=fast_math,
        include_dirs=include_dirs,
        defines=defines,
    )[0]

def _cached_or_default_xcrun_env(xcrun_env: Any) -> dict[str, str] | None:
    if xcrun_env is not _AUTO_XCRUN_ENV:
        return xcrun_env
    if subprocess.run is _DEFAULT_SUBPROCESS_RUN:
        env_key = _env_toolchain_key()
        with _AIR_CACHE_LOCK:
            if env_key in _XCRUN_ENV_CACHE:
                return _override_env(_XCRUN_ENV_CACHE[env_key])
    return None


def _run_single_local_preprocess(
    code: str,
    std: str,
    *,
    fast_math: bool = True,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    xcrun_env: Any = _AUTO_XCRUN_ENV,
) -> tuple[str | None, str | None]:
    resolved_env = _cached_or_default_xcrun_env(xcrun_env)
    extra_flags = (
        ([] if fast_math else ["-fno-fast-math"])
        + [f"-I{d}" for d in include_dirs]
        + [f"-D{d}" for d in defines]
    )
    cmd = ["xcrun", "metal", f"-std={std}", *extra_flags, *_PREPROCESS_OPTIONS]
    try:
        process = subprocess.run(
            cmd, env=resolved_env, input=code, capture_output=True, text=True, timeout=15,
        )
        if (
            process.returncode != 0
            and xcrun_env is _AUTO_XCRUN_ENV
            and "missing Metal Toolchain" in ((process.stderr or "") + (process.stdout or ""))
        ):
            if not (resolved_env or os.environ).get("TOOLCHAINS"):
                alt_env = {**os.environ, "TOOLCHAINS": "Metal"}
                retry = subprocess.run(
                    cmd, env=alt_env, input=code, capture_output=True, text=True, timeout=15,
                )
                if retry.returncode == 0:
                    if subprocess.run is _DEFAULT_SUBPROCESS_RUN:
                        with _AIR_CACHE_LOCK:
                            _XCRUN_ENV_CACHE[_env_toolchain_key()] = True
                    process = retry
            if process.returncode != 0 and subprocess.run is _DEFAULT_SUBPROCESS_RUN:
                healed_env = local_xcrun_env(refresh=True)
                retry_healed = subprocess.run(
                    cmd, env=healed_env, input=code, capture_output=True, text=True, timeout=15,
                )
                if retry_healed.returncode == 0:
                    process = retry_healed
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    if process.returncode == 0:
        return process.stdout, None
    return None, process.stderr[-2000:] or "Preprocessing failed"


_DEFAULT_LOCAL_PREPROCESS = _run_single_local_preprocess


def _run_single_local_xcrun(
    code: str,
    std: str,
    *,
    fast_math: bool = True,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    xcrun_env: Any = _AUTO_XCRUN_ENV,
) -> tuple[str | None, str | None]:
    resolved_env = _cached_or_default_xcrun_env(xcrun_env)
    extra_flags = (
        ([] if fast_math else ["-fno-fast-math"])
        + [f"-I{d}" for d in include_dirs]
        + [f"-D{d}" for d in defines]
    )
    cmd = ["xcrun", "metal", f"-std={std}", *extra_flags, *_COMPILE_OPTIONS]
    try:
        p = subprocess.run(
            cmd, env=resolved_env, input=code, capture_output=True, text=True, timeout=15,
        )
        if (
            p.returncode != 0
            and xcrun_env is _AUTO_XCRUN_ENV
            and "missing Metal Toolchain" in ((p.stderr or "") + (p.stdout or ""))
        ):
            if not (resolved_env or os.environ).get("TOOLCHAINS"):
                alt_env = {**os.environ, "TOOLCHAINS": "Metal"}
                retry = subprocess.run(
                    cmd, env=alt_env, input=code, capture_output=True, text=True, timeout=15,
                )
                if retry.returncode == 0:
                    if subprocess.run is _DEFAULT_SUBPROCESS_RUN:
                        with _AIR_CACHE_LOCK:
                            _XCRUN_ENV_CACHE[_env_toolchain_key()] = True
                    p = retry
            if p.returncode != 0 and subprocess.run is _DEFAULT_SUBPROCESS_RUN:
                healed_env = local_xcrun_env(refresh=True)
                retry_healed = subprocess.run(
                    cmd, env=healed_env, input=code, capture_output=True, text=True, timeout=15,
                )
                if retry_healed.returncode == 0:
                    p = retry_healed
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    if p.returncode == 0 and p.stdout.strip():
        return p.stdout, None
    return None, p.stderr[-2000:] or "Compiler produced no AIR"


_DEFAULT_LOCAL_XCRUN = _run_single_local_xcrun


_UMASK_LOCK = threading.Lock()
_UMASK_VALUE: list[int] = []


def _read_umask_at_import() -> None:
    # Import runs before any compile worker exists, so the set-and-restore probe cannot race.
    current = os.umask(0o077)
    os.umask(current)
    _UMASK_VALUE.append(current)


_read_umask_at_import()


def _process_umask() -> int:
    """Read the umask once (set-and-restore is process-global, so serialize and memoize it)."""
    with _UMASK_LOCK:
        if not _UMASK_VALUE:
            # Probe with the most restrictive mask, so a file another thread creates in
            # this instant can only come out more private than intended, never less.
            current = os.umask(0o077)
            os.umask(current)
            _UMASK_VALUE.append(current)
        return _UMASK_VALUE[0]


def _atomic_write_text(target: Path, content: str) -> None:
    import tempfile
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    fd_owned = True
    try:
        # mkstemp creates 0600; restore the umask-governed mode a plain write would have used.
        os.fchmod(fd, 0o666 & ~_process_umask())
        fh = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned = False
        with fh:
            fh.write(content)
        os.replace(tmp_path, target)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _save_prep_sidecar(cache_dir: Path, prep_key: str, specialization_evidence: dict[str, Any]) -> None:
    with _AIR_CACHE_LOCK:
        _PREP_EVIDENCE_CACHE[prep_key] = dict(specialization_evidence)
        _PREP_EVIDENCE_CACHE.move_to_end(prep_key)
        while len(_PREP_EVIDENCE_CACHE) > _PREP_CACHE_MAX:
            _PREP_EVIDENCE_CACHE.popitem(last=False)
    try:
        _atomic_write_text(
            cache_dir / f"{prep_key}.prep",
            json.dumps(specialization_evidence, sort_keys=True),
        )
    except OSError:
        pass


def _save_cache(cache_dir: Path, key: str, ir: str, provenance: dict[str, Any]) -> None:
    try:
        _atomic_write_text(
            cache_dir / f"{key}.json",
            json.dumps({"ir": ir, "ir_sha256": hashlib.sha256(ir.encode("utf-8")).hexdigest(), "provenance": provenance}),
        )
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Hardened AIR LLVM IR Parser (Dominators + Affine Stride + Backward Liveness)
# ---------------------------------------------------------------------------

_TYPE_BYTE_MAP = {
    "i1": 1, "i8": 1, "i16": 2, "half": 2, "bfloat": 2,
    "i32": 4, "float": 4, "i64": 8, "double": 8,
}

_TG_GLOBAL_RE = re.compile(r"^@(\S+)\s*=.*?addrspace\(3\)\s+global\s+(.+?)(?:,\s*align\s+(\d+))?\s*$")
_CONST_GLOBAL_RE = re.compile(r'^@("[^"]+"|\S+)\s*=.*?addrspace\(2\)\s+constant\s+(.+?)(?:,\s*align\s+(\d+))?\s*$')


def _extract_leading_ir_array_type(ty_and_init: str) -> str | None:
    """Extract leading `[N x ...]` LLVM array type (including `metal::array` struct wrappers) before a constant initializer."""
    s = ty_and_init.lstrip()
    if not s.startswith("["):
        br = s.find("[")
        if br < 0 or br > 80:
            return None
        s = s[br:]
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return s[: idx + 1]
    return None
_DEFINE_RE = re.compile(r'^define\s+[^@]+@("[^"]+"|[A-Za-z0-9_$.]+)\s*\(')
_CALL_RE = re.compile(r'^(?:(?:tail|musttail|notail)\s+)?call\s+[^@]+@("[^"]+"|[A-Za-z0-9_$.]+)\s*\(')
_LOAD_ADDRSPACE_RE = re.compile(
    r"load\s+(?:atomic\s+|volatile\s+)*(.+?),\s*"
    r"(?:(?:[^,]*?\s+)?addrspace\((\d+)\)\*(?!\*)\s*|ptr\s+addrspace\((\d+)\)\s+)"
    r'(%[A-Za-z0-9_$.]+|@(?:"[^"]+"|[A-Za-z0-9_$.]+))'
)
_LOAD_GENERIC_RE = re.compile(
    r"load\s+(?:atomic\s+|volatile\s+)*(.+?),\s*"
    r'([^,]+?)\s*(%[A-Za-z0-9_$.]+|@(?:"[^"]+"|[A-Za-z0-9_$.]+))'
)
_STORE_ADDRSPACE_RE = re.compile(
    r"store\s+(?:atomic\s+|volatile\s+)*(.+?)\s+(?:%[A-Za-z0-9_$.]+|<[^>]+>|\S+),\s*"
    r"(?:(?:[^,]*?\s+)?addrspace\((\d+)\)\*(?!\*)\s*|ptr\s+addrspace\((\d+)\)\s+)"
    r'(%[A-Za-z0-9_$.]+|@(?:"[^"]+"|[A-Za-z0-9_$.]+))'
)
_MD_NODE_RE = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!\{(.*)\}\s*$")
_BR_LABELS_RE = re.compile(r"label\s+%([A-Za-z0-9_$.]+)")
_VEC_TYPE_RE = re.compile(r"<\s*(\d+)\s*x\s*([a-zA-Z0-9_]+)\s*>")
_SSA_REG_RE = re.compile(r"%[A-Za-z0-9_$.]+")
_MAX_HELPER_CALL_DEPTH = 2
_MAX_HELPER_CALL_EXPANSIONS = 32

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


def _ir_type_alloc_bytes(ty_str: str) -> int:
    """Return LLVM AIR DataLayout `TypeAllocSize` in bytes (`<3 x T>` is 4-element aligned)."""
    t = ty_str.strip()
    am = re.match(r"^\[\s*(\d+)\s*x\s*(.+)\]\s*$", t)
    if am:
        return int(am.group(1)) * _ir_type_alloc_bytes(am.group(2))
    m = _VEC_TYPE_RE.match(t)
    if m:
        lanes = int(m.group(1))
        alloc_lanes = 4 if lanes == 3 else lanes
        return alloc_lanes * _TYPE_BYTE_MAP.get(m.group(2), 4)
    if t in _TYPE_BYTE_MAP:
        return _TYPE_BYTE_MAP[t]
    sb, _ = _ir_type_bytes(t)
    return sb


def _parse_tg_array_shape(ty_str: str) -> tuple[list[int], str, int]:
    dims: list[int] = []
    cur = ty_str.strip()
    while cur.startswith("["):
        m = re.match(r"^\[\s*(\d+)\s*x\s*(.+)\]\s*$", cur)
        if not m:
            break
        dims.append(int(m.group(1)))
        cur = m.group(2).strip()
    elem_b = _ir_type_alloc_bytes(cur)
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


_CAST_OPS = (
    "trunc ", "zext ", "sext ", "fptrunc ", "fpext ", "fptoui ", "fptosi ", "uitofp ", "sitofp ",
    "ptrtoint ", "inttoptr ", "bitcast ", "addrspacecast ",
)


def _reg_width_32b(rhs: str) -> int:
    """Estimate how many 32-bit register slots an SSA definition's *result* occupies."""
    if rhs.startswith("extractelement "):
        vm = _VEC_TYPE_RE.search(rhs)
        if vm:
            return max(1, (_TYPE_BYTE_MAP.get(vm.group(2), 4) + 3) // 4)
    elif rhs.startswith(("icmp ", "fcmp ")):
        return 1
    elif rhs.startswith(_CAST_OPS):
        to_m = re.search(r"\bto\s+(.+?)\s*(?:,\s*!.*)?$", rhs)
        if to_m:
            return _reg_width_32b(to_m.group(1))
    elif rhs.startswith("load "):
        ty_m = re.match(r"load\s+(?:atomic\s+|volatile\s+)*(.+?),", rhs)
        if ty_m:
            return _reg_width_32b(ty_m.group(1))
    else:
        call_m = re.match(r"(?:(?:tail|musttail|notail)\s+)?call\s+([^@]*)@", rhs)
        if call_m:
            return _reg_width_32b(call_m.group(1))
    vm = _VEC_TYPE_RE.search(rhs)
    if vm:
        lanes = int(vm.group(1))
        elem = vm.group(2)
        eb = _TYPE_BYTE_MAP.get(elem, 4)
        return max(1, (lanes * eb + 3) // 4)
    if "i64" in rhs or "double" in rhs:
        return 2
    return 1


def _unquote_ir_sym(sym: str) -> str:
    return sym[1:-1] if len(sym) >= 2 and sym[0] == '"' and sym[-1] == '"' else sym


def _tg_global_belongs_to(sym: str, fn: str) -> bool:
    """Exact Itanium local-entity ownership: `_ZZ <encoding of fn> E <name>`.

    A plain kernel `gemm` owns `_ZZ4gemmE...`; a mangled function `_Z4gemmIDhEv...`
    owns `_ZZ4gemmIDhEv...E...`. Non-local symbols keep the legacy substring rule.
    """
    if not sym.startswith("_ZZ"):
        return fn in sym
    prefixes = [f"_ZZ{len(fn.encode('utf-8'))}{fn}E"]
    if fn.startswith("_Z") and len(fn) > 2:
        prefixes.append(f"_ZZ{fn[2:]}E")
    return any(sym.startswith(prefix) for prefix in prefixes)


def _extract_paren_contents(text: str, open_idx: int) -> str:
    depth = 0
    in_quote = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == '"':
            in_quote = not in_quote
            continue
        if in_quote:
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
    return text[open_idx + 1 :]


def _split_top_level_commas(text: str) -> list[str]:
    if not text.strip():
        return []
    parts: list[str] = []
    depth = 0
    in_quote = False
    cur: list[str] = []
    for ch in text:
        if ch == '"':
            in_quote = not in_quote
            cur.append(ch)
            continue
        if not in_quote:
            if ch in "<([{":
                depth += 1
            elif ch in ">)]}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _parse_ir_param_names(sig_str: str) -> list[str]:
    params = _split_top_level_commas(sig_str)
    names: list[str] = []
    for i, p in enumerate(params):
        pm = re.search(r"(%[A-Za-z0-9_$.]+)\s*$", p)
        names.append(pm.group(1) if pm else f"%{i}")
    return names


def _is_ir_pointer_type(ty_str: str) -> bool:
    t = ty_str.strip()
    return t.endswith("*") or t == "ptr" or t.startswith("ptr ")


def _parse_load_insn(rhs: str) -> tuple[str, int, str] | None:
    lm = _LOAD_ADDRSPACE_RE.match(rhs)
    if lm:
        return lm.group(1).strip(), int(lm.group(2) or lm.group(3)), lm.group(4)
    gm = _LOAD_GENERIC_RE.match(rhs)
    if gm:
        return gm.group(1).strip(), 0, gm.group(3)
    return None


@dataclass
class _AnalyzedIRFunction:
    name: str
    sig_str: str
    ir_param_names: list[str]
    blocks: list[tuple[str, list[str]]]
    block_labels: list[str]
    label_set: set[str]
    natural_loops: list[set[str]]
    block_loop_depth: dict[str, int]
    max_loop_depth: int
    private_alloca_bytes: int
    est_live_regs_32b: int
    uses_bf16: bool
    type_names: frozenset[str] = frozenset()
    succs: dict[str, list[str]] = field(default_factory=dict)
    preds: dict[str, set[str]] = field(default_factory=dict)
    dom: dict[str, set[str]] = field(default_factory=dict)


# Named types only: `%0 = type {...}` shares its spelling with the first unnamed SSA value.
_TYPE_DEF_RE = re.compile(r"^(%(?![0-9]+\s*=)[A-Za-z0-9_$.]+)\s*=\s*type\b")


def _analyze_ir_function(
    name: str, sig_str: str, body_lines: list[str], type_names: frozenset[str] = frozenset()
) -> _AnalyzedIRFunction:
    """`type_names`: module-level identified types (`%struct.X = type ...`), which are not SSA values."""
    ir_param_names = _parse_ir_param_names(sig_str)
    uses_bf16 = any(tok in (sig_str + "\n".join(body_lines)) for tok in ("bfloat", "bf16"))

    blocks: list[tuple[str, list[str]]] = []
    cur_label = str(len(ir_param_names))
    cur_insns: list[str] = []
    in_multiline_switch = False
    for raw in body_lines:
        s = raw.strip()
        if not s or s.startswith(";"):
            continue
        if in_multiline_switch:  # LLVM prints `switch ... [`, one case per line, and `]`
            cur_insns[-1] += " " + s
            in_multiline_switch = "]" not in s
            continue
        lbl_m = re.match(r"^([A-Za-z0-9_$.]+):\s*(?:;.*)?$", s)
        if lbl_m:
            if cur_insns:
                blocks.append((cur_label, cur_insns))
            cur_label = lbl_m.group(1)
            cur_insns = []
        else:
            cur_insns.append(s)
            in_multiline_switch = s.startswith("switch ") and "[" in s and "]" not in s
    if cur_insns:
        blocks.append((cur_label, cur_insns))

    if not blocks:
        return _AnalyzedIRFunction(
            name=name, sig_str=sig_str, ir_param_names=ir_param_names,
            blocks=[], block_labels=[], label_set=set(),
            natural_loops=[], block_loop_depth={}, max_loop_depth=0,
            private_alloca_bytes=0, est_live_regs_32b=0, uses_bf16=uses_bf16,
            type_names=type_names,
        )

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
    block_loop_depth = {
        lbl: sum(1 for lp in natural_loops if lbl in lp) for lbl in block_labels
    }
    max_loop_depth = max(block_loop_depth.values(), default=0)

    def_width_32b: dict[str, int] = {r: 1 for r in ir_param_names}
    private_alloca_bytes = 0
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
            if lhs:
                def_width_32b[lhs] = _reg_width_32b(rhs)
                if rhs.startswith("alloca "):
                    am = re.match(r"alloca\s+(.+?)(?:,\s*align\s+\d+)?$", rhs)
                    if am:
                        ab, _ = _ir_type_bytes(am.group(1))
                        private_alloca_bytes += ab
            if rhs.startswith("phi "):
                used = re.findall(r"\[\s*(%[A-Za-z0-9_$.]+)\s*,", rhs)
            else:
                used = [r for r in _SSA_REG_RE.findall(rhs) if r[1:] not in label_set and r not in type_names]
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

    return _AnalyzedIRFunction(
        name=name,
        sig_str=sig_str,
        ir_param_names=ir_param_names,
        blocks=blocks,
        block_labels=block_labels,
        label_set=label_set,
        natural_loops=natural_loops,
        block_loop_depth=block_loop_depth,
        max_loop_depth=max_loop_depth,
        private_alloca_bytes=private_alloca_bytes,
        est_live_regs_32b=peak_regs + (private_alloca_bytes // 4),
        uses_bf16=uses_bf16,
        type_names=type_names,
        succs=succs,
        preds=preds,
        dom=dom,
    )


def _compute_stride_state(
    fn_info: _AnalyzedIRFunction,
    initial_stride: dict[str, int],
    initial_ptr_origin: dict[str, str],
    base_buffer_ssas: set[str],
    vec_thread_pos_regs: set[str],
    *,
    is_helper: bool,
    prof: AIRKernelProfile,
    caller_depth: int = 0,
) -> tuple[dict[str, int], dict[str, str]]:
    stride_state: dict[str, int] = dict(initial_stride)
    ptr_origin: dict[str, str] = dict(initial_ptr_origin)
    label_set = fn_info.label_set

    for pass_idx in range(3):
        for lbl, insns in fn_info.blocks:
            effective_depth = caller_depth + fn_info.block_loop_depth.get(lbl, 0)
            for ins in insns:
                lhs_m = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
                if not lhs_m:
                    continue
                lhs, rhs = lhs_m.group(1), lhs_m.group(2)
                if rhs.startswith("phi "):
                    ops_used = re.findall(r"\[\s*(%[A-Za-z0-9_$.]+)\s*,", rhs)
                else:
                    ops_used = [
                        r for r in _SSA_REG_RE.findall(rhs)
                        if r != lhs and r[1:] not in label_set and r not in fn_info.type_names
                    ]

                if rhs.startswith(("getelementptr", "bitcast", "addrspacecast", "phi ", "select ")):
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
                    if pass_idx == 0 and effective_depth > 0 and rhs.startswith("add "):
                        step_m = re.search(r",\s*(\d+)\s*$", rhs)
                        if step_m:
                            st_val = int(step_m.group(1))
                            if 16 <= st_val <= 4096:
                                prof.loop_step_hint = max(prof.loop_step_hint, st_val)
                elif rhs.startswith("load "):
                    parsed_load = _parse_load_insn(rhs)
                    if parsed_load and parsed_load[1] == 2:
                        stride_state[lhs] = 0
                    elif parsed_load is None and "addrspace(2)" in rhs:
                        stride_state[lhs] = 0
                    elif is_helper and parsed_load and parsed_load[1] == 0 and _is_ir_pointer_type(parsed_load[0]):
                        stride_state[lhs] = max(1, max_st)
                    else:
                        stride_state[lhs] = 3 if max_st >= 1 else 0
                elif rhs.startswith("getelementptr"):
                    idx_ops = ops_used[1:] if len(ops_used) >= 2 else ops_used
                    idx_st = max((stride_state.get(r, 0) for r in idx_ops), default=0)
                    base_st = stride_state.get(ops_used[0], 0) if ops_used else 0
                    stride_state[lhs] = max(base_st if ops_used and ops_used[0] not in base_buffer_ssas else 0, idx_st)
                else:
                    stride_state[lhs] = max_st

    return stride_state, ptr_origin


_IR_GLOBAL_REF_RE = re.compile(r'@("[^"]+"|[A-Za-z0-9_$.]+)')
_PURE_PTR_PREFIXES = ("getelementptr ", "getelementptr\t", "getelementptr(", "bitcast ", "addrspacecast ", "select ", "phi ")
_VARYING_INTR_TOKENS = (
    "@air.get_thread_position_in_threadgroup",
    "@air.get_thread_index_in_threadgroup",
    "@air.get_thread_index_in_simdgroup",
    "@air.get_simdgroup_index_in_threadgroup",
    "@air.get_thread_index_in_quadgroup",
    "@air.get_quadgroup_index_in_threadgroup",
    "@air.get_thread_position_in_grid",
    "@air.simd_",
    "@air.quad_",
    "atomicrmw ",
    "cmpxchg ",
    "@air.atomic.",
)


def _extract_ir_globals(text: str, target_syms: set[str] | None = None) -> set[str]:
    found: set[str] = set()
    for gm in _IR_GLOBAL_REF_RE.finditer(text):
        sym = _unquote_ir_sym(gm.group(1))
        if target_syms is None or sym in target_syms:
            found.add(sym)
    return found


def _demangle_tg_display_name(sym: str, fallback: str) -> str:
    if sym.startswith("_ZZ"):
        for m in re.finditer(r"E(\d+)([A-Za-z_$][A-Za-z0-9_$.]*)$", sym):
            n = int(m.group(1))
            tail = m.group(2)
            if len(tail) >= n:
                rem = tail[n:]
                if rem == "" or re.match(r"^[._]\d+$", rem):
                    return tail[:n]
    return fallback


def _guards_contradict(g1: frozenset[tuple[int, bool]], g2: frozenset[tuple[int, bool]]) -> bool:
    if not g1 or not g2:
        return False
    for sid, arm in g1:
        if (sid, not arm) in g2:
            return True
    return False


def _callee_is_pure_uniform(callee: str) -> bool:
    if any(tok in ("@" + callee) for tok in _VARYING_INTR_TOKENS):
        return False
    if callee.startswith("llvm."):
        return True
    if callee.startswith("air."):
        return not any(
            callee.startswith(p)
            for p in (
                "air.get_thread_",
                "air.get_simdgroup_",
                "air.get_quadgroup_",
                "air.simd_",
                "air.quad_",
                "air.atomic.",
            )
        )
    return False


def _analyze_disjoint_tg_aliasing(
    chosen_fn: str,
    kernel_info: _AnalyzedIRFunction,
    func_blocks: dict[str, tuple[str, list[str]]],
    tg_globals: list[dict[str, Any]],
    thread_attrs: dict[str, str],
    *,
    has_kernel_arg_md: bool = True,
    module_escaped_syms: set[str] | None = None,
) -> tuple[int, int, list[list[str]]]:
    """Detect mutually-exclusive threadgroup-uniform branch `@addrspace(3)` globals."""
    total_static = sum(int(g["bytes"]) for g in tg_globals)
    if total_static <= 0:
        return 0, 0, []
    if len(tg_globals) < 2 or not kernel_info.blocks:
        return total_static, 0, []

    tg_syms = {str(g["sym"]) for g in tg_globals}
    escaped_syms: set[str] = set(module_escaped_syms or ()) & tg_syms
    label_set = kernel_info.label_set
    type_names = kernel_info.type_names
    succs = kernel_info.succs

    # 1. Forward single-thread CFG reachability + reverse-CFG post-dominators (for loop-safe control dependence).
    reachable: dict[str, set[str]] = {}
    for start in kernel_info.block_labels:
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in succs.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        reachable[start] = seen

    exit_node = "__EXIT__"
    rev_preds: dict[str, set[str]] = {lbl: set() for lbl in kernel_info.block_labels}
    rev_preds[exit_node] = set()
    exit_blocks = [lbl for lbl in kernel_info.block_labels if not succs.get(lbl)]
    for eb in exit_blocks:
        rev_preds[exit_node].add(eb)
        rev_preds[eb].add(exit_node)
    for u in kernel_info.block_labels:
        for v in succs.get(u, ()):
            rev_preds[u].add(v)
        if not any(eb in reachable[u] for eb in exit_blocks):
            rev_preds[u].add(exit_node)
    pdom = _compute_dominators(exit_node, [exit_node, *reversed(kernel_info.block_labels)], rev_preds)

    # 2. Pre-scan helpers for `@addrspace(3)` mentions and thread/warp-varying intrinsics.
    helper_syms: dict[str, set[str]] = {}
    helper_calls: dict[str, set[str]] = {}
    helper_varying: dict[str, bool] = {}
    for fn_name, (_, h_lines) in func_blocks.items():
        if fn_name == chosen_fn:
            continue
        body_txt = "\n".join(h_lines)
        helper_syms[fn_name] = _extract_ir_globals(body_txt, tg_syms)
        callees: set[str] = set()
        h_var = any(tok in body_txt for tok in _VARYING_INTR_TOKENS)
        for hl in h_lines:
            s_hl = hl.strip()
            lm = re.match(r"^%[A-Za-z0-9_$.]+\s*=\s*(.+)$", s_hl)
            rhs_hl = lm.group(1) if lm else s_hl
            if "call " in rhs_hl:
                refs = _extract_ir_globals(rhs_hl)
                if not refs:
                    h_var = True
                for c_name in refs:
                    if c_name in func_blocks and c_name != chosen_fn:
                        callees.add(c_name)
                    elif c_name not in tg_syms and not _callee_is_pure_uniform(c_name):
                        h_var = True
        helper_calls[fn_name] = callees
        helper_varying[fn_name] = h_var
    h_changed = True
    while h_changed:
        h_changed = False
        for fn_name, callees in helper_calls.items():
            cur_s = helper_syms[fn_name]
            before = len(cur_s)
            for c_name in callees:
                cur_s |= helper_syms.get(c_name, set())
                if helper_varying.get(c_name) and not helper_varying[fn_name]:
                    helper_varying[fn_name] = True
                    h_changed = True
            if len(cur_s) > before:
                h_changed = True

    # 3. Threadgroup-varying taint analysis (values that can differ across threads/warps/quads in one TG).
    tg_varying: set[str] = {
        reg for reg, attr in thread_attrs.items()
        if attr in (
            "thread_index_in_threadgroup",
            "thread_position_in_threadgroup",
            "thread_index_in_simdgroup",
            "simdgroup_index_in_threadgroup",
            "thread_index_in_quadgroup",
            "quadgroup_index_in_threadgroup",
            "thread_position_in_grid",
        )
    }
    if not has_kernel_arg_md:
        # Stripped AIR without `!air.kernel` metadata: fail closed on unannotated scalar params.
        raw_params = _split_top_level_commas(kernel_info.sig_str)
        for i, p_str in enumerate(raw_params):
            if i >= len(kernel_info.ir_param_names):
                break
            pm = re.match(r"^(.+?)\s+%[A-Za-z0-9_$.]+\s*$", p_str)
            p_ty = pm.group(1) if pm else p_str
            if not _is_ir_pointer_type(p_ty):
                tg_varying.add(kernel_info.ir_param_names[i])

    alloca_origin: dict[str, str] = {}
    for _, insns in kernel_info.blocks:
        for ins in insns:
            lm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
            if lm and lm.group(2).startswith("alloca "):
                alloca_origin[lm.group(1)] = lm.group(1)
    for _ in range(3):
        for _, insns in kernel_info.blocks:
            for ins in insns:
                lm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
                if not lm:
                    continue
                lhs, rhs = lm.group(1), lm.group(2)
                if rhs.startswith(("getelementptr", "bitcast", "addrspacecast", "phi ", "select ")):
                    for r in _SSA_REG_RE.findall(rhs):
                        if r != lhs and r in alloca_origin:
                            alloca_origin[lhs] = alloca_origin[r]
                            break

    def _call_is_varying(rhs_text: str) -> bool:
        refs = [s for s in _extract_ir_globals(rhs_text) if s not in tg_syms]
        if not refs:
            return True
        for c_name in refs:
            if c_name in helper_varying:
                if helper_varying[c_name]:
                    return True
            elif not _callee_is_pure_uniform(c_name):
                return True
        return False

    tainted_allocas: set[str] = set()
    changed = True
    while changed:
        changed = False
        divergent_merge_blocks: set[str] = set()
        divergent_arm_blocks: set[str] = set()
        for lbl, insns in kernel_info.blocks:
            out_succs = succs.get(lbl, ())
            if not insns or len(out_succs) < 2:
                continue
            term = insns[-1]
            term_regs = [r for r in _SSA_REG_RE.findall(term) if r[1:] not in label_set and r not in type_names]
            if any(r in tg_varying for r in term_regs):
                pdom_lbl = pdom.get(lbl, set())
                ctrl_dep = {b for b in (reachable[lbl] - {lbl}) if b not in pdom_lbl}
                divergent_arm_blocks |= ctrl_dep
                arms = [reachable[s] for s in out_succs]
                for i in range(len(arms)):
                    for j in range(i + 1, len(arms)):
                        divergent_merge_blocks |= (arms[i] & arms[j])
                for b in ctrl_dep:
                    for s_nxt in succs.get(b, ()):
                        if s_nxt in pdom_lbl:
                            divergent_merge_blocks.add(s_nxt)

        for lbl, insns in kernel_info.blocks:
            for ins in insns:
                if ins.startswith("store "):
                    ops = [r for r in _SSA_REG_RE.findall(ins) if r[1:] not in label_set and r not in type_names]
                    if ops:
                        ptr_reg = ops[-1]
                        base_a = alloca_origin.get(ptr_reg)
                        if base_a and base_a not in tainted_allocas:
                            if lbl in divergent_arm_blocks or any(r in tg_varying for r in ops):
                                tainted_allocas.add(base_a)
                                changed = True
                    continue
                lm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
                lhs = lm.group(1) if lm else None
                rhs = lm.group(2) if lm else ins
                ops = [r for r in _SSA_REG_RE.findall(rhs) if r != lhs and r[1:] not in label_set and r not in type_names]
                if "call " in rhs:
                    c_var = _call_is_varying(rhs)
                    arg_tainted = any(r in tg_varying or alloca_origin.get(r) in tainted_allocas for r in ops)
                    for r in ops:
                        base_a = alloca_origin.get(r)
                        if base_a and base_a not in tainted_allocas and (lbl in divergent_arm_blocks or c_var or arg_tainted):
                            tainted_allocas.add(base_a)
                            changed = True
                    if lhs and lhs not in tg_varying and (c_var or arg_tainted):
                        tg_varying.add(lhs)
                        changed = True
                    continue
                if lhs is None or lhs in tg_varying:
                    continue
                if rhs.startswith("phi "):
                    inc_regs = re.findall(r"\[\s*(%[A-Za-z0-9_$.]+)\s*,", rhs)
                    if lbl in divergent_merge_blocks or any(r in tg_varying for r in inc_regs):
                        tg_varying.add(lhs)
                        changed = True
                    continue
                is_tainted_load = rhs.startswith("load ") and any(alloca_origin.get(r) in tainted_allocas for r in ops)
                is_varying_intr = any(intr in rhs for intr in _VARYING_INTR_TOKENS)
                if any(r in tg_varying for r in ops) or is_tainted_load or is_varying_intr:
                    tg_varying.add(lhs)
                    changed = True

    # 4. Co-executability within one TG run: path reachability + concurrent divergent branch arms.
    coexec: dict[str, set[str]] = {lbl: set(reachable[lbl]) for lbl in kernel_info.block_labels}
    for u, rset in reachable.items():
        for v in rset:
            coexec[v].add(u)
    for lbl, insns in kernel_info.blocks:
        out_succs = succs.get(lbl, ())
        if not insns or len(out_succs) < 2:
            continue
        term_regs = [r for r in _SSA_REG_RE.findall(insns[-1]) if r[1:] not in label_set and r not in type_names]
        if any(r in tg_varying for r in term_regs):
            arms = [reachable[s] for s in out_succs]
            for i in range(len(arms)):
                for j in range(i + 1, len(arms)):
                    for u in arms[i]:
                        coexec[u].update(arms[j])
                    for v in arms[j]:
                        coexec[v].update(arms[i])

    # 5. Dispatch-invocation invariance for `select` conditions (must not vary across threads OR loop steps).
    cycle_blocks = {b for b in kernel_info.block_labels if any(b in reachable[nxt] for nxt in succs.get(b, ()))}
    invocation_varying: set[str] = set(tg_varying)
    loop_allocas: set[str] = set(tainted_allocas)
    for lbl, insns in kernel_info.blocks:
        if lbl not in cycle_blocks:
            continue
        for ins in insns:
            if ins.startswith("store ") or "call " in ins:
                for r in _SSA_REG_RE.findall(ins):
                    base_a = alloca_origin.get(r)
                    if base_a:
                        loop_allocas.add(base_a)
    inv_changed = True
    while inv_changed:
        inv_changed = False
        for lbl, insns in kernel_info.blocks:
            for ins in insns:
                if ins.startswith("store "):
                    ops = [r for r in _SSA_REG_RE.findall(ins) if r[1:] not in label_set and r not in type_names]
                    if ops and any(r in invocation_varying for r in ops):
                        base_a = alloca_origin.get(ops[-1])
                        if base_a and base_a not in loop_allocas:
                            loop_allocas.add(base_a)
                            inv_changed = True
                    continue
                lm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
                if not lm:
                    continue
                lhs, rhs = lm.group(1), lm.group(2)
                if lhs in invocation_varying:
                    continue
                ops = [r for r in _SSA_REG_RE.findall(rhs) if r != lhs and r[1:] not in label_set and r not in type_names]
                if (
                    (rhs.startswith("phi ") and lbl in cycle_blocks)
                    or ("call " in rhs and _call_is_varying(rhs))
                    or (rhs.startswith("load ") and lbl in cycle_blocks and "addrspace(2)" not in rhs)
                    or (rhs.startswith("load ") and any(alloca_origin.get(r) in loop_allocas for r in ops))
                    or any(r in invocation_varying for r in ops)
                ):
                    invocation_varying.add(lhs)
                    inv_changed = True

    # 6. Pointer provenance (with dispatch-invariant scalar `select` guard tags) -> actual memory/effect use events.
    ProvEntry = tuple[str, frozenset[tuple[int, bool]]]
    ptr_prov: dict[str, set[ProvEntry]] = {}
    uniform_select_ids: dict[tuple[str, int], int] = {}
    next_sel_id = 0
    for lbl, insns in kernel_info.blocks:
        for ins_idx, ins in enumerate(insns):
            lm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
            if not lm or not lm.group(2).startswith("select "):
                continue
            parts = _split_top_level_commas(lm.group(2)[len("select "):])
            cond_part = parts[0].lstrip() if len(parts) == 3 else ""
            if len(parts) == 3 and cond_part.startswith("i1 ") and "<" not in cond_part:
                cond_regs = [r for r in _SSA_REG_RE.findall(cond_part) if r[1:] not in label_set and r not in type_names]
                if not any(r in invocation_varying for r in cond_regs):
                    uniform_select_ids[(lbl, ins_idx)] = next_sel_id
                    next_sel_id += 1

    def _expr_prov(expr: str, exclude_reg: str | None = None) -> set[ProvEntry]:
        out: set[ProvEntry] = {(s, frozenset()) for s in _extract_ir_globals(expr, tg_syms)}
        for r in _SSA_REG_RE.findall(expr):
            if r == exclude_reg or r[1:] in label_set or r in type_names:
                continue
            out |= ptr_prov.get(r, set())
        return out

    p_changed = True
    while p_changed:
        p_changed = False
        for lbl, insns in kernel_info.blocks:
            for ins_idx, ins in enumerate(insns):
                lm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
                if not lm:
                    continue
                lhs, rhs = lm.group(1), lm.group(2)
                if not rhs.startswith(_PURE_PTR_PREFIXES):
                    continue
                if rhs.startswith("select "):
                    parts = _split_top_level_commas(rhs[len("select "):])
                    if len(parts) == 3 and (lbl, ins_idx) in uniform_select_ids:
                        sid = uniform_select_ids[(lbl, ins_idx)]
                        p_t = {(s, g | {(sid, True)}) for s, g in _expr_prov(parts[1], lhs)}
                        p_f = {(s, g | {(sid, False)}) for s, g in _expr_prov(parts[2], lhs)}
                        new_p = p_t | p_f
                    else:
                        new_p = _expr_prov(rhs, lhs)
                elif rhs.startswith("phi "):
                    inc_regs = re.findall(r"\[\s*(%[A-Za-z0-9_$.]+)\s*,", rhs)
                    new_p = {(s, frozenset()) for s in _extract_ir_globals(rhs, tg_syms)}
                    for r in inc_regs:
                        new_p |= ptr_prov.get(r, set())
                else:
                    new_p = _expr_prov(rhs, lhs)
                cur_p = ptr_prov.setdefault(lhs, set())
                if not new_p.issubset(cur_p):
                    cur_p |= new_p
                    p_changed = True

    use_events: dict[str, set[tuple[str, frozenset[tuple[int, bool]]]]] = {s: set() for s in tg_syms}
    for lbl, insns in kernel_info.blocks:
        for ins in insns:
            lm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
            lhs = lm.group(1) if lm else None
            rhs = lm.group(2) if lm else ins
            if lhs is not None and rhs.startswith(_PURE_PTR_PREFIXES):
                continue
            if rhs.startswith("store "):
                st_parts = _split_top_level_commas(rhs[len("store ") :])
                if len(st_parts) >= 2:
                    for sym_esc, _ in _expr_prov(st_parts[0], lhs):
                        escaped_syms.add(sym_esc)
            for sym, guards in _expr_prov(rhs, lhs):
                use_events[sym].add((lbl, guards))
            if "call " in rhs:
                for callee in _extract_ir_globals(rhs):
                    for sym in helper_syms.get(callee, ()):
                        use_events[sym].add((lbl, frozenset()))

    # 7. Conflict graph & constructive aligned byte-interval packing.
    active_indices = [
        i for i, g in enumerate(tg_globals)
        if (use_events[str(g["sym"])] or str(g["sym"]) in escaped_syms) and int(g["bytes"]) > 0
    ]
    unaccounted_indices = [
        i for i, g in enumerate(tg_globals)
        if not use_events[str(g["sym"])] and str(g["sym"]) not in escaped_syms and int(g["bytes"]) > 0
    ]
    if len(active_indices) < 2:
        return total_static, 0, []

    conflicts: dict[int, set[int]] = {i: set() for i in active_indices}
    for idx_a, i in enumerate(active_indices):
        sym_i = str(tg_globals[i]["sym"])
        ev_i = use_events[sym_i]
        for j in active_indices[idx_a + 1 :]:
            sym_j = str(tg_globals[j]["sym"])
            if sym_i in escaped_syms or sym_j in escaped_syms:
                conflicts[i].add(j)
                conflicts[j].add(i)
                continue
            ev_j = use_events[sym_j]
            is_conf = False
            for b1, g1 in ev_i:
                co_b1 = coexec.get(b1, set())
                for b2, g2 in ev_j:
                    if b2 in co_b1 and not _guards_contradict(g1, g2):
                        is_conf = True
                        break
                if is_conf:
                    break
            if is_conf:
                conflicts[i].add(j)
                conflicts[j].add(i)

    def _pack_order(order: list[int]) -> tuple[int, dict[int, tuple[int, int]]]:
        placed: dict[int, tuple[int, int]] = {}
        peak = 0
        for i in order:
            w_i = int(tg_globals[i]["bytes"])
            align_i = min(16, max(1, int(tg_globals[i].get("align", 16))))
            forb = sorted(placed[j] for j in conflicts[i] if j in placed)
            pos = 0
            while True:
                if pos > 0 and align_i > 1:
                    pos = (pos + align_i - 1) & ~(align_i - 1)
                bumped = False
                for lo, hi in forb:
                    if pos + w_i <= lo:
                        break
                    if hi > pos:
                        pos = hi
                        bumped = True
                        break
                if not bumped:
                    break
            placed[i] = (pos, pos + w_i)
            if pos + w_i > peak:
                peak = pos + w_i
        return peak, placed

    ord_by_size = sorted(active_indices, key=lambda i: (-int(tg_globals[i]["bytes"]), -len(conflicts[i]), i))
    ord_by_deg = sorted(active_indices, key=lambda i: (-len(conflicts[i]), -int(tg_globals[i]["bytes"]), i))
    peak1, placed1 = _pack_order(ord_by_size)
    peak2, placed2 = _pack_order(ord_by_deg)
    packed_peak, placed = (peak1, placed1) if peak1 <= peak2 else (peak2, placed2)

    unaccounted_bytes = sum(int(tg_globals[i]["bytes"]) for i in unaccounted_indices)
    effective_peak = packed_peak + unaccounted_bytes
    if effective_peak >= total_static:
        return total_static, 0, []

    # Connected components of overlapping placed intervals identify constructive alias groups.
    visited: set[int] = set()
    alias_groups: list[list[str]] = []
    for i in active_indices:
        if i in visited:
            continue
        comp = [i]
        visited.add(i)
        stack = [i]
        while stack:
            u = stack.pop()
            u_lo, u_hi = placed[u]
            for v in active_indices:
                if v in visited:
                    continue
                v_lo, v_hi = placed[v]
                if u_lo < v_hi and v_lo < u_hi:
                    visited.add(v)
                    comp.append(v)
                    stack.append(v)
        if len(comp) >= 2:
            comp.sort()
            alias_groups.append([str(tg_globals[k]["name"]) for k in comp])
    if not alias_groups:
        return total_static, 0, []

    return effective_peak, total_static - effective_peak, alias_groups


_LaneVec = tuple[int, ...]
_LANE_IDENTITY: _LaneVec = tuple(range(32))
_LANE_ZERO: _LaneVec = (0,) * 32
_LANE_ONE: _LaneVec = (1,) * 32
_LANE_QUAD_THREAD: _LaneVec = tuple(i & 3 for i in range(32))
_LANE_QUAD_GROUP: _LaneVec = tuple(i >> 2 for i in range(32))


def _gep_step_strides_bytes(pointee_ty: str, num_indices: int) -> list[int]:
    """Return byte strides `[s_0, s_1, ..., s_{num_indices-1}]` for `getelementptr pointee_ty, ptr, idx_0, ...`."""
    cur = re.sub(r"^(?:(?:inbounds|nusw|nuw|nsw)\s+)*", "", pointee_ty.strip())
    strides: list[int] = []
    for k in range(num_indices):
        if k == 0:
            strides.append(max(1, _ir_type_alloc_bytes(cur)))
            continue
        am = re.match(r"^\[\s*\d+\s*x\s*(.+)\]\s*$", cur)
        if am:
            cur = am.group(1).strip()
            strides.append(max(1, _ir_type_alloc_bytes(cur)))
            continue
        vm = _VEC_TYPE_RE.match(cur)
        if vm:
            cur = vm.group(2).strip()
            strides.append(max(1, _ir_type_alloc_bytes(cur)))
            continue
        strides.append(max(1, _ir_type_alloc_bytes(cur)))
    return strides


def _analyze_tg_simdgroup_bank_conflicts(
    chosen_fn: str,
    kernel_info: _AnalyzedIRFunction,
    func_blocks: dict[str, tuple[str, list[str]]],
    tg_meta_by_sym: dict[str, dict[str, Any]],
    thread_attrs: dict[str, str],
    vec_thread_pos_regs: set[str],
    *,
    has_kernel_arg_md: bool,
    type_names: frozenset[str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Evaluate 32-lane simdgroup address vectors on `addrspace(3)` accesses to distinguish real bank conflicts from broadcasts/unit-stride."""
    cand_syms = {
        sym for sym, meta in tg_meta_by_sym.items()
        if int(meta["nbytes"]) >= 512 and int(meta["eb"]) >= 2
    }
    if not cand_syms:
        return [], []

    stats: dict[str, dict[str, Any]] = {
        sym: {"max_ways": 0, "max_distinct_addrs": 0, "concrete_accesses": 0, "has_dynamic_lane": False}
        for sym in cand_syms
    }

    def _record_access(syms: set[str], off_val: _LaneVec | str, access_bytes: int) -> None:
        relevant = syms & cand_syms
        if not relevant:
            return
        if isinstance(off_val, str):
            for sym in relevant:
                stats[sym]["has_dynamic_lane"] = True
            return
        distinct_offsets = set(off_val)
        n_distinct = len(distinct_offsets)
        if n_distinct <= 1:
            ways = 1
        else:
            acc_b = max(1, access_bytes)
            lane_word_ranges = [
                range(byte_off >> 2, ((byte_off + acc_b - 1) >> 2) + 1)
                for byte_off in off_val
            ]
            max_words_per_lane = max((len(wr) for wr in lane_word_ranges), default=1)
            lanes_per_phase = max(1, 32 >> max(0, max_words_per_lane - 1).bit_length())
            ways = 1
            for p_start in range(0, 32, lanes_per_phase):
                bank_words: dict[int, set[int]] = {}
                for wr in lane_word_ranges[p_start : p_start + lanes_per_phase]:
                    for word in wr:
                        bank_words.setdefault(word & 31, set()).add(word)
                phase_ways = max((len(words) for words in bank_words.values()), default=1)
                if phase_ways > ways:
                    ways = phase_ways
        for sym in relevant:
            st = stats[sym]
            st["concrete_accesses"] += 1
            if ways > st["max_ways"]:
                st["max_ways"] = ways
            if n_distinct > st["max_distinct_addrs"]:
                st["max_distinct_addrs"] = n_distinct

    def _eval_fn(
        fn_info: _AnalyzedIRFunction,
        seed_lanes: dict[str, _LaneVec | str],
        seed_vecs: dict[str, tuple[_LaneVec, ...]],
        seed_ptrs: dict[str, tuple[set[str], _LaneVec | str]],
        seed_dyn_uniform: set[str],
        call_depth: int,
        call_stack: frozenset[str],
    ) -> None:
        lanes: dict[str, _LaneVec | str] = dict(seed_lanes)
        vecs: dict[str, tuple[_LaneVec, ...]] = dict(seed_vecs)
        ptrs: dict[str, tuple[set[str], _LaneVec | str]] = dict(seed_ptrs)
        dyn_uniform: set[str] = set(seed_dyn_uniform)
        latched_phis: set[str] = set()
        latched_ptr_phis: set[str] = set()

        def _extract_reg(tok: str) -> str | None:
            tm = re.match(
                r"^(?:(?:nsw|nuw|exact|inbounds|noundef|nonnull|signext|zeroext)\s+)*(?:i\d+\s+)?(%[A-Za-z0-9_$.]+)$",
                tok.strip(),
            )
            return tm.group(1) if tm else None

        def _eval_int_token(tok: str) -> _LaneVec | str | None:
            t = tok.strip()
            if not t:
                return None
            # Strip leading LLVM type token (`i32 %x`, `i64 0`, `i1 true`, `nuw i32 %x`).
            tm = re.match(r"^(?:(?:nsw|nuw|exact|inbounds|noundef|nonnull|signext|zeroext)\s+)*(?:i\d+\s+)?(.+)$", t)
            val_s = tm.group(1).strip() if tm else t
            if val_s in ("true", "false"):
                return _LANE_ONE if val_s == "true" else _LANE_ZERO
            if val_s in ("undef", "poison", "zeroinitializer", "null"):
                return _LANE_ZERO
            if re.fullmatch(r"-?\d+", val_s):
                iv = int(val_s)
                return (iv,) * 32
            rm = re.match(r"^(%[A-Za-z0-9_$.]+)$", val_s)
            if rm:
                reg = rm.group(1)
                return lanes.get(reg)
            return None

        def _combine_add(a: _LaneVec | str, b: _LaneVec | str, scale_b: int = 1) -> _LaneVec | str:
            if isinstance(a, str) or isinstance(b, str):
                return "unknown"
            return tuple(a[i] + b[i] * scale_b for i in range(32))

        def _resolve_ptr_expr(expr: str) -> tuple[set[str], _LaneVec | str] | None:
            s_ex = expr.strip()
            # Inline `getelementptr [inbounds|nusw|nuw|nsw] (T, base, idx0, ...)` constant/value expression.
            gm_in = re.search(r"\bgetelementptr\s+(?:(?:inbounds|nusw|nuw|nsw)\s+)*\(", s_ex)
            if gm_in:
                open_p = s_ex.find("(", gm_in.start())
                if open_p >= 0:
                    inner = _extract_paren_contents(s_ex, open_p)
                    gparts = _split_top_level_commas(inner)
                    if len(gparts) >= 2:
                        base_res = _resolve_ptr_expr(gparts[1])
                        if base_res is not None:
                            b_syms, b_off = base_res
                            strides = _gep_step_strides_bytes(gparts[0], len(gparts) - 2)
                            cur_off: _LaneVec | str = b_off
                            for idx_op, st_b in zip(gparts[2:], strides):
                                iv = _eval_int_token(idx_op)
                                if iv is None:
                                    cur_off = "unknown"
                                else:
                                    cur_off = _combine_add(cur_off, iv, st_b)
                            return b_syms, cur_off
            #Inline `bitcast (...)` or `addrspacecast (...)`
            cm_in = re.search(r"\b(?:bitcast|addrspacecast)\s*\(", s_ex)
            if cm_in:
                open_p = s_ex.find("(", cm_in.start())
                if open_p >= 0:
                    inner = _extract_paren_contents(s_ex, open_p)
                    to_idx = inner.rfind(" to ")
                    src_part = inner[:to_idx] if to_idx > 0 else inner
                    return _resolve_ptr_expr(src_part)
            for reg in re.findall(r"%[A-Za-z0-9_$.]+", s_ex):
                if reg in ptrs:
                    return ptrs[reg]
            direct_syms = {g for g in _extract_ir_globals(s_ex) if g in tg_meta_by_sym}
            if direct_syms:
                return direct_syms, _LANE_ZERO
            return None

        for pass_idx in range(3):
            for _lbl, insns in fn_info.blocks:
                for raw_insn in insns:
                    s = raw_insn.strip()
                    dm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", s)
                    if dm:
                        lhs, rhs = dm.group(1), dm.group(2).strip()
                        if rhs.startswith("extractelement "):
                            eparts = _split_top_level_commas(rhs[len("extractelement "):])
                            if len(eparts) >= 2:
                                vm_reg = re.search(r"(%[A-Za-z0-9_$.]+)\s*$", eparts[0].strip())
                                comp_v = _eval_int_token(eparts[1])
                                if vm_reg and vm_reg.group(1) in vecs and isinstance(comp_v, tuple) and len(set(comp_v)) == 1:
                                    c_idx = comp_v[0]
                                    vtup = vecs[vm_reg.group(1)]
                                    lanes[lhs] = vtup[c_idx] if 0 <= c_idx < len(vtup) else _LANE_ZERO
                                    continue
                        if rhs.startswith(("zext ", "sext ", "trunc ", "freeze ", "ptrtoint ", "bitcast ", "addrspacecast ")):
                            rhs_clean = rhs.split(", !")[0].strip()
                            cm_int = re.match(
                                r"^(zext|sext|trunc)\s+(?:(?:nneg|nuw|nsw)\s+)*i(\d+)\s+(.+?)\s+to\s+i(\d+)\b",
                                rhs_clean,
                            )
                            if cm_int:
                                cop, src_b, src_op, dst_b = (
                                    cm_int.group(1),
                                    max(1, min(int(cm_int.group(2)), 64)),
                                    cm_int.group(3).strip(),
                                    max(1, min(int(cm_int.group(4)), 64)),
                                )
                                iv = _eval_int_token(src_op)
                                s_reg = _extract_reg(src_op)
                                if s_reg and s_reg in dyn_uniform:
                                    dyn_uniform.add(lhs)
                                if isinstance(iv, tuple):
                                    if cop == "trunc":
                                        t_mask = (1 << dst_b) - 1
                                        t_sign = 1 << (dst_b - 1)
                                        lanes[lhs] = tuple(
                                            ((v & t_mask) - (1 << dst_b)) if (v & t_sign) else (v & t_mask)
                                            for v in iv
                                        )
                                    elif cop == "zext":
                                        s_mask = (1 << src_b) - 1
                                        lanes[lhs] = tuple(v & s_mask for v in iv)
                                    else:
                                        s_mask = (1 << src_b) - 1
                                        s_sign = 1 << (src_b - 1)
                                        lanes[lhs] = tuple(
                                            ((v & s_mask) - (1 << src_b)) if (v & s_sign) else (v & s_mask)
                                            for v in iv
                                        )
                                elif iv == "unknown":
                                    lanes[lhs] = "unknown"
                                continue
                            to_m = re.match(
                                r"^(?:zext|sext|trunc|freeze|ptrtoint|bitcast|addrspacecast)\s+(?:nneg\s+)?(.+?)(?:\s+to\s+.+)?$",
                                rhs_clean,
                            )
                            if to_m:
                                src_op = to_m.group(1).strip()
                                p_res = _resolve_ptr_expr(src_op)
                                if p_res is not None and rhs.startswith(("bitcast ", "addrspacecast ")):
                                    ptrs[lhs] = p_res
                                s_reg = _extract_reg(src_op)
                                if s_reg and s_reg in dyn_uniform:
                                    dyn_uniform.add(lhs)
                                iv = _eval_int_token(src_op)
                                if iv is not None:
                                    lanes[lhs] = iv
                            continue
                        if rhs.startswith("getelementptr "):
                            g_body = re.sub(r"^getelementptr\s+(?:(?:inbounds|nusw|nuw|nsw)\s+)*", "", rhs)
                            g_body = g_body.split(", !")[0]
                            gparts = _split_top_level_commas(g_body)
                            if len(gparts) >= 2:
                                base_res = _resolve_ptr_expr(gparts[1])
                                if base_res is not None:
                                    b_syms, b_off = base_res
                                    strides = _gep_step_strides_bytes(gparts[0], len(gparts) - 2)
                                    cur_off = b_off
                                    for idx_op, st_b in zip(gparts[2:], strides):
                                        iv = _eval_int_token(idx_op)
                                        if iv is None:
                                            cur_off = "unknown"
                                        else:
                                            cur_off = _combine_add(cur_off, iv, st_b)
                                    ptrs[lhs] = (b_syms, cur_off)
                            continue
                        if rhs.startswith("phi "):
                            lane_latched = lhs in latched_phis and isinstance(lanes.get(lhs), tuple)
                            ptr_latched = lhs in latched_ptr_phis and lhs in ptrs and isinstance(ptrs[lhs][1], tuple)
                            if lane_latched and (ptr_latched or lhs not in ptrs):
                                continue
                            inc_pairs: list[str] = []
                            fb_idx = rhs.find("[")
                            if fb_idx >= 0:
                                for raw_pair in _split_top_level_commas(rhs[fb_idx:].split(", !")[0]):
                                    rp = raw_pair.strip()
                                    if rp.startswith("[") and rp.endswith("]"):
                                        pp = _split_top_level_commas(rp[1:-1])
                                        if len(pp) >= 2:
                                            inc_pairs.append(pp[0].strip())
                            chosen_phi: _LaneVec | str | None = None
                            chosen_ptr: tuple[set[str], _LaneVec | str] | None = None
                            for val_tok in inc_pairs:
                                v_clean = val_tok.strip()
                                if v_clean == lhs:
                                    continue
                                if not ptr_latched:
                                    p_cand = _resolve_ptr_expr(v_clean)
                                    if p_cand is not None:
                                        if isinstance(p_cand[1], tuple):
                                            chosen_ptr = p_cand
                                        elif chosen_ptr is None:
                                            chosen_ptr = p_cand
                                if not lane_latched:
                                    iv = _eval_int_token(v_clean)
                                    if (isinstance(iv, tuple) and chosen_phi is None) or (isinstance(iv, tuple) and chosen_phi == "unknown"):
                                        chosen_phi = iv
                                    elif iv == "unknown" and chosen_phi is None:
                                        chosen_phi = "unknown"
                            if not ptr_latched and chosen_ptr is not None:
                                ptrs[lhs] = chosen_ptr
                                if isinstance(chosen_ptr[1], tuple):
                                    latched_ptr_phis.add(lhs)
                            if not lane_latched and chosen_phi is not None:
                                lanes[lhs] = chosen_phi
                                if isinstance(chosen_phi, tuple):
                                    latched_phis.add(lhs)
                            continue
                        if rhs.startswith("icmp "):
                            im = re.match(r"^icmp\s+(?:samesign\s+)?([a-z]+)\s+i(\d+)\s+(.+)$", rhs.split(", !")[0])
                            if im:
                                pred = im.group(1)
                                cmp_bits = max(1, min(int(im.group(2)), 64))
                                cmp_mask = (1 << cmp_bits) - 1
                                cmp_sign = 1 << (cmp_bits - 1)
                                ops = _split_top_level_commas(im.group(3))
                                if len(ops) == 2:
                                    va, vb = _eval_int_token(ops[0]), _eval_int_token(ops[1])
                                    ra, rb = _extract_reg(ops[0]), _extract_reg(ops[1])
                                    a_var = isinstance(va, tuple) and len(set(va)) > 1
                                    b_var = isinstance(vb, tuple) and len(set(vb)) > 1
                                    if (a_var and rb in dyn_uniform) or (b_var and ra in dyn_uniform):
                                        lanes[lhs] = "unknown"
                                    elif isinstance(va, tuple) and isinstance(vb, tuple):
                                        def _cmp(a_i: int, b_i: int) -> int:
                                            ua, ub = a_i & cmp_mask, b_i & cmp_mask
                                            sa = (ua - (1 << cmp_bits)) if (ua & cmp_sign) else ua
                                            sb = (ub - (1 << cmp_bits)) if (ub & cmp_sign) else ub
                                            if pred == "eq":
                                                return int(ua == ub)
                                            if pred == "ne":
                                                return int(ua != ub)
                                            if pred == "slt":
                                                return int(sa < sb)
                                            if pred == "sle":
                                                return int(sa <= sb)
                                            if pred == "sgt":
                                                return int(sa > sb)
                                            if pred == "sge":
                                                return int(sa >= sb)
                                            if pred == "ult":
                                                return int(ua < ub)
                                            if pred == "ule":
                                                return int(ua <= ub)
                                            if pred == "ugt":
                                                return int(ua > ub)
                                            if pred == "uge":
                                                return int(ua >= ub)
                                            return 0
                                        lanes[lhs] = tuple(_cmp(va[i], vb[i]) for i in range(32))
                                    elif va == "unknown" or vb == "unknown":
                                        lanes[lhs] = "unknown"
                            continue
                        if rhs.startswith("select "):
                            sparts = _split_top_level_commas(rhs[len("select "):].split(", !")[0])
                            if len(sparts) >= 3:
                                vc = _eval_int_token(sparts[0])
                                p1, p2 = _resolve_ptr_expr(sparts[1]), _resolve_ptr_expr(sparts[2])
                                if p1 is not None or p2 is not None:
                                    syms_u = (p1[0] if p1 else set()) | (p2[0] if p2 else set())
                                    if isinstance(vc, tuple) and p1 is not None and p2 is not None and isinstance(p1[1], tuple) and isinstance(p2[1], tuple):
                                        ptrs[lhs] = (syms_u, tuple(p1[1][i] if vc[i] else p2[1][i] for i in range(32)))
                                    else:
                                        ptrs[lhs] = (syms_u, "unknown")
                                v1, v2 = _eval_int_token(sparts[1]), _eval_int_token(sparts[2])
                                if isinstance(vc, tuple) and isinstance(v1, tuple) and isinstance(v2, tuple):
                                    lanes[lhs] = tuple(v1[i] if vc[i] else v2[i] for i in range(32))
                                elif "unknown" in (vc, v1, v2):
                                    lanes[lhs] = "unknown"
                            continue
                        bm = re.match(
                            r"^(add|sub|mul|shl|lshr|ashr|and|or|xor|udiv|sdiv|urem|srem)\b"
                            r"(?:\s+(?:nsw|nuw|exact|disjoint))*\s+i(\d+)\s+(.+)$",
                            rhs.split(", !")[0],
                        )
                        if bm:
                            op, bits_s, rest = bm.group(1), max(1, min(int(bm.group(2)), 64)), bm.group(3)
                            ops = _split_top_level_commas(rest)
                            if len(ops) == 2:
                                va, vb = _eval_int_token(ops[0]), _eval_int_token(ops[1])
                                ra, rb = _extract_reg(ops[0]), _extract_reg(ops[1])
                                a_dyn_u = bool(ra and ra in dyn_uniform)
                                b_dyn_u = bool(rb and rb in dyn_uniform)
                                a_var = isinstance(va, tuple) and len(set(va)) > 1
                                b_var = isinstance(vb, tuple) and len(set(vb)) > 1
                                stride_sensitive = op in ("mul", "shl", "lshr", "ashr", "udiv", "sdiv", "urem", "srem", "and")
                                if stride_sensitive and ((a_var and b_dyn_u) or (b_var and a_dyn_u)):
                                    lanes[lhs] = "unknown"
                                elif isinstance(va, tuple) and isinstance(vb, tuple):
                                    if (a_dyn_u or b_dyn_u) and not a_var and not b_var:
                                        dyn_uniform.add(lhs)
                                    mask = (1 << bits_s) - 1
                                    sign_b = 1 << (bits_s - 1)
                                    out_l: list[int] = []
                                    for i in range(32):
                                        ai, bi = va[i], vb[i]
                                        ua, ub = ai & mask, bi & mask
                                        sa = (ua - (1 << bits_s)) if (ua & sign_b) else ua
                                        sb = (ub - (1 << bits_s)) if (ub & sign_b) else ub
                                        if op == "add":
                                            ru = (ua + ub) & mask
                                            r = (ru - (1 << bits_s)) if (ru & sign_b) else ru
                                        elif op == "sub":
                                            ru = (ua - ub) & mask
                                            r = (ru - (1 << bits_s)) if (ru & sign_b) else ru
                                        elif op == "mul":
                                            ru = (ua * ub) & mask
                                            r = (ru - (1 << bits_s)) if (ru & sign_b) else ru
                                        elif op == "shl":
                                            if bi < 0 or ub >= bits_s:
                                                r = 0
                                            else:
                                                ru = (ua << ub) & mask
                                                r = (ru - (1 << bits_s)) if (ru & sign_b) else ru
                                        elif op == "lshr":
                                            r = 0 if (bi < 0 or ub >= bits_s) else (ua >> ub)
                                        elif op == "ashr":
                                            r = 0 if (bi < 0 or ub >= bits_s) else (sa >> ub)
                                        elif op == "and":
                                            ru = ua & ub
                                            r = (ru - (1 << bits_s)) if (ru & sign_b) else ru
                                        elif op == "or":
                                            ru = ua | ub
                                            r = (ru - (1 << bits_s)) if (ru & sign_b) else ru
                                        elif op == "xor":
                                            ru = ua ^ ub
                                            r = (ru - (1 << bits_s)) if (ru & sign_b) else ru
                                        elif op == "udiv":
                                            r = (ua // ub) if ub != 0 else 0
                                        elif op == "sdiv":
                                            if sb == 0:
                                                r = 0
                                            else:
                                                q = (abs(sa) // abs(sb)) * (-1 if (sa < 0) != (sb < 0) else 1)
                                                ru = q & mask
                                                r = (ru - (1 << bits_s)) if (ru & sign_b) else ru
                                        elif op == "urem":
                                            r = (ua % ub) if ub != 0 else 0
                                        else:  # srem
                                            if sb == 0:
                                                r = 0
                                            else:
                                                q = (abs(sa) // abs(sb)) * (-1 if (sa < 0) != (sb < 0) else 1)
                                                r = sa - q * sb
                                        out_l.append(r)
                                    lanes[lhs] = tuple(out_l)
                                elif va == "unknown" or vb == "unknown":
                                    lanes[lhs] = "unknown"
                            continue
                        if rhs.startswith(("atomicrmw ", "cmpxchg ")):
                            if pass_idx == 2:
                                ap_parts = _split_top_level_commas(rhs.split(", !")[0])
                                for ap in ap_parts:
                                    p_at = _resolve_ptr_expr(ap)
                                    if p_at is not None:
                                        _record_access(p_at[0], p_at[1], 4)
                            lanes[lhs] = "unknown"
                            continue
                        if rhs.startswith("load "):
                            l_clean = re.sub(r"^load\s+(?:atomic\s+|volatile\s+)*", "", rhs.split(", !")[0])
                            lparts = _split_top_level_commas(l_clean)
                            if len(lparts) >= 2:
                                ld_ty = lparts[0].strip()
                                ptr_part = lparts[1].strip()
                                as_m = re.search(r"addrspace\((\d+)\)", ptr_part)
                                ld_as = int(as_m.group(1)) if as_m else 0
                                if ld_as == 2:
                                    ptr_regs = re.findall(r"%[A-Za-z0-9_$.]+", ptr_part)
                                    if any(
                                        lanes.get(pr) == "unknown"
                                        or (isinstance(lanes.get(pr), tuple) and len(set(lanes[pr])) > 1)
                                        for pr in ptr_regs
                                    ):
                                        lanes[lhs] = "unknown"
                                    else:
                                        lanes[lhs] = _LANE_ZERO
                                        dyn_uniform.add(lhs)
                                else:
                                    p_ld = _resolve_ptr_expr(ptr_part)
                                    if p_ld is not None:
                                        if pass_idx == 2 and (ld_as == 3 or (p_ld[0] & cand_syms)):
                                            ab, _ = _ir_type_bytes(ld_ty)
                                            _record_access(p_ld[0], p_ld[1], ab)
                                        lanes[lhs] = _LANE_ONE if (isinstance(p_ld[1], tuple) and len(set(p_ld[1])) == 1) else "unknown"
                                    else:
                                        ptr_regs = re.findall(r"%[A-Za-z0-9_$.]+", ptr_part)
                                        if any(lanes.get(pr) == "unknown" or (isinstance(lanes.get(pr), tuple) and len(set(lanes[pr])) > 1) for pr in ptr_regs):
                                            lanes[lhs] = "unknown"
                                        else:
                                            lanes[lhs] = _LANE_ZERO
                                            dyn_uniform.add(lhs)
                            continue
                        if "call " in rhs:
                            cm = re.search(r'@("[^"]+"|[A-Za-z0-9_$.]+)\s*\(', rhs)
                            if cm:
                                callee = _unquote_ir_sym(cm.group(1))
                                open_c = rhs.find("(", cm.start())
                                cargs = _split_top_level_commas(_extract_paren_contents(rhs, open_c)) if open_c >= 0 else []
                                if callee.startswith(("air.get_thread_index_in_simdgroup", "air.get_thread_index_in_threadgroup")):
                                    lanes[lhs] = _LANE_IDENTITY
                                    continue
                                if callee.startswith("air.get_thread_index_in_quadgroup"):
                                    lanes[lhs] = _LANE_QUAD_THREAD
                                    continue
                                if callee.startswith("air.get_quadgroup_index_in_threadgroup"):
                                    lanes[lhs] = _LANE_QUAD_GROUP
                                    continue
                                if callee.startswith(("air.get_simdgroup_index_in_threadgroup", "air.get_threadgroup_position_in_grid")):
                                    ret_prefix = rhs[:cm.start()]
                                    vm_ret = _VEC_TYPE_RE.search(ret_prefix)
                                    if vm_ret:
                                        vecs[lhs] = (_LANE_ONE,) * max(1, int(vm_ret.group(1)))
                                    else:
                                        lanes[lhs] = _LANE_ONE
                                    continue
                                if callee.startswith(("air.get_thread_position_in_threadgroup", "air.get_thread_position_in_grid")):
                                    ret_prefix = rhs[:cm.start()]
                                    if _VEC_TYPE_RE.search(ret_prefix):
                                        vecs[lhs] = (_LANE_IDENTITY, _LANE_ZERO, _LANE_ZERO)
                                    elif cargs:
                                        dim_v = _eval_int_token(cargs[0])
                                        if isinstance(dim_v, tuple) and len(set(dim_v)) == 1:
                                            lanes[lhs] = _LANE_IDENTITY if dim_v[0] == 0 else _LANE_ZERO
                                        else:
                                            lanes[lhs] = "unknown"
                                    else:
                                        lanes[lhs] = _LANE_IDENTITY
                                    continue
                                if callee.startswith(("llvm.umin.", "llvm.umax.", "llvm.smin.", "llvm.smax.")) and len(cargs) == 2:
                                    va, vb = _eval_int_token(cargs[0]), _eval_int_token(cargs[1])
                                    if isinstance(va, tuple) and isinstance(vb, tuple):
                                        if ".umin." in callee or ".smin." in callee:
                                            lanes[lhs] = tuple(min(va[i], vb[i]) for i in range(32))
                                        else:
                                            lanes[lhs] = tuple(max(va[i], vb[i]) for i in range(32))
                                        continue
                                if callee in func_blocks or any(
                                    kw in callee
                                    for kw in (
                                        "atomic",
                                        "simd_shuffle",
                                        "simd_broadcast",
                                        "simd_prefix",
                                        "simd_sum",
                                        "simd_min",
                                        "simd_max",
                                        "simd_and",
                                        "simd_or",
                                        "simd_xor",
                                        "quad_shuffle",
                                        "quad_broadcast",
                                    )
                                ):
                                    lanes[lhs] = "unknown"
                                    continue
                                arg_vals = [_eval_int_token(a) for a in cargs]
                                if any(v == "unknown" or (isinstance(v, tuple) and len(set(v)) > 1) for v in arg_vals):
                                    lanes[lhs] = "unknown"
                                else:
                                    lanes[lhs] = _LANE_ONE

                    if pass_idx == 2:
                        if s.startswith("store "):
                            sparts = _split_top_level_commas(s[len("store "):].split(", !")[0])
                            if len(sparts) >= 2:
                                val_ty_m = re.match(r"^(?:atomic\s+|volatile\s+)*(<[^>]+>|\[.+\]|\S+)", sparts[0].strip())
                                st_ty = val_ty_m.group(1) if val_ty_m else "float"
                                p_st = _resolve_ptr_expr(sparts[1])
                                if p_st is not None:
                                    ab, _ = _ir_type_bytes(st_ty)
                                    _record_access(p_st[0], p_st[1], ab)
                        elif "call " in s:
                            cm = re.search(r'@("[^"]+"|[A-Za-z0-9_$.]+)\s*\(', s)
                            if cm:
                                callee = _unquote_ir_sym(cm.group(1))
                                open_c = s.find("(", cm.start())
                                cargs = _split_top_level_commas(_extract_paren_contents(s, open_c)) if open_c >= 0 else []
                                if callee in func_blocks and callee not in call_stack and call_depth < _MAX_HELPER_CALL_DEPTH:
                                    h_sig, h_body = func_blocks[callee]
                                    h_info = _analyze_ir_function(callee, h_sig, h_body, type_names)
                                    h_lanes: dict[str, _LaneVec | str] = {}
                                    h_vecs: dict[str, tuple[_LaneVec, ...]] = {}
                                    h_ptrs: dict[str, tuple[set[str], _LaneVec | str]] = {}
                                    h_dyn_u: set[str] = set()
                                    for h_param, carg in zip(h_info.ir_param_names, cargs):
                                        p_arg = _resolve_ptr_expr(carg)
                                        if p_arg is not None:
                                            h_ptrs[h_param] = p_arg
                                        vm_arg = re.search(r"(%[A-Za-z0-9_$.]+)\s*$", carg.strip())
                                        if vm_arg and vm_arg.group(1) in vecs:
                                            h_vecs[h_param] = vecs[vm_arg.group(1)]
                                        if vm_arg and vm_arg.group(1) in dyn_uniform:
                                            h_dyn_u.add(h_param)
                                        iv_arg = _eval_int_token(carg)
                                        if iv_arg is not None:
                                            h_lanes[h_param] = iv_arg
                                    _eval_fn(h_info, h_lanes, h_vecs, h_ptrs, h_dyn_u, call_depth + 1, call_stack | {callee})
                                else:
                                    # Builtin/atomic/mma intrinsic touching TG pointer directly
                                    for carg in cargs:
                                        p_arg = _resolve_ptr_expr(carg)
                                        if p_arg is not None and "simdgroup_load" not in callee and "simdgroup_store" not in callee:
                                            _record_access(p_arg[0], p_arg[1], 4)

    init_lanes: dict[str, _LaneVec | str] = {}
    init_vecs: dict[str, tuple[_LaneVec, ...]] = {}
    init_dyn_u: set[str] = set()
    for p_idx, p_decl in enumerate(_split_top_level_commas(kernel_info.sig_str)):
        if p_idx >= len(kernel_info.ir_param_names):
            continue
        p_reg = kernel_info.ir_param_names[p_idx]
        p_ty = p_decl[:p_decl.rfind(p_reg)].strip() if p_reg in p_decl else p_decl
        vm_param = _VEC_TYPE_RE.search(p_ty)
        attr = thread_attrs.get(p_reg)
        if attr in ("thread_index_in_simdgroup", "thread_index_in_threadgroup"):
            init_lanes[p_reg] = _LANE_IDENTITY
        elif attr in ("simdgroup_index_in_threadgroup", "threadgroup_position_in_grid"):
            if vm_param:
                init_vecs[p_reg] = (_LANE_ONE,) * max(1, int(vm_param.group(1)))
            else:
                init_lanes[p_reg] = _LANE_ONE
        elif attr == "thread_index_in_quadgroup":
            init_lanes[p_reg] = _LANE_QUAD_THREAD
        elif attr == "quadgroup_index_in_threadgroup":
            init_lanes[p_reg] = _LANE_QUAD_GROUP
        elif attr in ("thread_position_in_threadgroup", "thread_position_in_grid"):
            if p_reg in vec_thread_pos_regs or vm_param:
                init_vecs[p_reg] = (_LANE_IDENTITY, _LANE_ZERO, _LANE_ZERO)
            else:
                init_lanes[p_reg] = _LANE_IDENTITY
        else:
            if not _is_ir_pointer_type(p_ty):
                if not has_kernel_arg_md:
                    clean_p = p_reg.lstrip("%").lower()
                    if clean_p in ("n", "m", "k", "sg", "simd", "wg", "tg", "batch", "rows", "cols"):
                        if vm_param:
                            init_vecs[p_reg] = (_LANE_ONE,) * max(1, int(vm_param.group(1)))
                        else:
                            init_lanes[p_reg] = _LANE_ONE
                    elif vm_param:
                        init_vecs[p_reg] = (_LANE_IDENTITY, _LANE_ZERO, _LANE_ZERO)
                    else:
                        init_lanes[p_reg] = _LANE_IDENTITY
                else:
                    if vm_param:
                        init_vecs[p_reg] = (_LANE_ONE,) * max(1, int(vm_param.group(1)))
                    elif attr is not None:
                        init_lanes[p_reg] = _LANE_ONE
                    else:
                        init_lanes[p_reg] = _LANE_ZERO
                        init_dyn_u.add(p_reg)

    _eval_fn(kernel_info, init_lanes, init_vecs, {}, init_dyn_u, 0, frozenset({chosen_fn}))

    out_arrays: list[str] = []
    out_details: list[dict[str, Any]] = []
    for sym, meta in tg_meta_by_sym.items():
        if sym not in cand_syms:
            continue
        st = stats[sym]
        max_ways = int(st["max_ways"])
        n_distinct = int(st["max_distinct_addrs"])
        concrete = int(st["concrete_accesses"])
        dyn_lane = bool(st["has_dynamic_lane"])
        dims = list(meta["dims"])
        inner = int(meta["inner"])
        eb = int(meta["eb"])
        nbytes = int(meta["nbytes"])
        row_bytes = inner * eb
        is_2d_pow2 = len(dims) >= 2 and (
            (inner >= 32 and (inner & (inner - 1)) == 0)
            or (row_bytes >= 128 and (row_bytes & (row_bytes - 1)) == 0)
        )

        if max_ways >= 4:
            stride_verified = True
        elif dyn_lane and (is_2d_pow2 or (len(dims) == 1 and inner >= 32)):
            stride_verified = False
        elif concrete == 0 and is_2d_pow2:
            stride_verified = False
        elif max_ways == 2 and n_distinct > 8:
            stride_verified = False
        else:
            # Proven conflict-free across 32 simdgroup lanes (unit-stride, uniform/sub-simdgroup broadcast, or XOR-swizzled).
            continue

        arr_label = f"{meta['disp_name']}{dims}"
        pad_elems = max(1, 4 // max(1, eb))
        out_arrays.append(arr_label)
        out_details.append({
            "array": arr_label,
            "raw_name": str(meta["clean_name"]),
            "bytes": nbytes,
            "inner_dim": inner,
            "bank_stride_bytes": inner * eb,
            "stride_verified": stride_verified,
            "conflict_ways": max_ways,
            "suggestion": f"pad inner dim {inner} -> {inner + pad_elems} or apply XOR lane swizzle",
        })
    return out_arrays, out_details


def _fc_indices_from_defined_intrinsic(
    stmt: str,
    md_nodes: dict[str, str],
    fc_by_name: dict[str, int],
    fc_by_init: dict[str, int],
    fc_by_idx: dict[int, dict[str, Any]],
) -> set[int]:
    if "is_function_constant_defined" not in stmt:
        return set()
    found: set[int] = set()
    for g in _extract_ir_globals(stmt):
        if g in fc_by_init:
            found.add(fc_by_init[g])
    for s_tok in re.findall(r'!"([^"]+)"', stmt):
        if s_tok in fc_by_name:
            found.add(fc_by_name[s_tok])
    for mid in re.findall(r"!(\d+)", stmt):
        for s_tok in re.findall(r'!"([^"]+)"', md_nodes.get(mid, "")):
            if s_tok in fc_by_name:
                found.add(fc_by_name[s_tok])
    for idx_m in re.findall(r"\bi32\s+(\d+)\b", stmt):
        iv = int(idx_m)
        if iv in fc_by_idx and not found:
            found.add(iv)
    return found


def _extract_air_unresolved_function_constants(
    lines: list[str],
    md_nodes: dict[str, str],
    kernel_arg_mds: dict[str, list[str]],
    func_blocks: dict[str, tuple[str, list[str]]],
    chosen_fn: str,
    chosen_reachable_globals: set[str],
    original_msl: str = "",
    *,
    visited_fns: set[str] | None = None,
    compiler_provenance: dict[str, Any] | None = None,
    specialization_status: str = "unavailable",
) -> list[dict[str, Any]]:
    """Return sorted unresolved `[[function_constant(N)]]` descriptors actually used by `chosen_fn`."""
    from .msl_source import mask_noncode

    fc_md_ids: list[str] = []
    for line in lines:
        if line.startswith("!air.function_constants"):
            fc_md_ids.extend(re.findall(r"!(\d+)", line))

    fc_by_idx: dict[int, dict[str, Any]] = {}
    fc_by_init: dict[str, int] = {}
    fc_by_name: dict[str, int] = {}
    for mid in fc_md_ids:
        body = md_nodes.get(mid, "")
        sym_m = re.search(r'@("[^"]+"|[A-Za-z0-9_$.]+)', body)
        strs = re.findall(r'!"([^"]+)"', body)
        idx_matches = re.findall(r"\bi32\s+(\d+)\b", body)
        if sym_m and len(strs) >= 2 and idx_matches:
            init_sym = _unquote_ir_sym(sym_m.group(1))
            msl_type, fc_name = strs[0], strs[1]
            fc_idx = int(idx_matches[0])
            fc_by_idx[fc_idx] = {"index": fc_idx, "name": fc_name, "type": msl_type}
            fc_by_init[init_sym] = fc_idx
            fc_by_name[fc_name] = fc_idx

    if fc_by_idx:
        global_taint: dict[str, set[int]] = {sym: {idx} for sym, idx in fc_by_init.items()}
        label_re = re.compile(r'^("[^"]+"|[A-Za-z0-9_$.]+):\s*(?:;.*)?$')
        target_lbl_re = re.compile(r'label\s+%("[^"]+"|[A-Za-z0-9_$.]+)')
        init_fns = [
            fn_name for fn_name in func_blocks
            if fn_name.startswith(("_GLOBAL__sub_I", "__cxx_global_var_init")) or "air.static_init" in fn_name
        ]
        # Run two passes so `_GLOBAL__sub_I` calls to `__cxx_global_var_init*` see helper taint regardless of dict order.
        fn_taint: dict[str, set[int]] = {}
        for _ in range(2):
            for fn_name in init_fns:
                _, body_lines = func_blocks[fn_name]
                blocks: list[str] = ["entry"]
                bb_stmts: dict[str, list[str]] = {"entry": []}
                cur_bb = "entry"
                in_multiline_switch = False
                for bline in body_lines:
                    s = bline.strip()
                    if not s or s.startswith(";"):
                        continue
                    if in_multiline_switch:
                        bb_stmts[cur_bb][-1] += " " + s
                        if s.endswith("]") or "]" in s:
                            in_multiline_switch = False
                        continue
                    lm = label_re.match(s)
                    if lm:
                        cur_bb = _unquote_ir_sym(lm.group(1))
                        if cur_bb not in bb_stmts:
                            blocks.append(cur_bb)
                            bb_stmts[cur_bb] = []
                        continue
                    bb_stmts[cur_bb].append(s)
                    if s.startswith("switch ") and "[" in s and "]" not in s.split("[", 1)[1]:
                        in_multiline_switch = True

                succs: dict[str, list[str]] = {}
                for b in blocks:
                    stmts = bb_stmts[b]
                    term = stmts[-1] if stmts else ""
                    if term.startswith(("br ", "switch ")):
                        succs[b] = [_unquote_ir_sym(t) for t in target_lbl_re.findall(term) if _unquote_ir_sym(t) in bb_stmts]
                    else:
                        succs[b] = []

                exits = [b for b in blocks if not succs[b]] or [blocks[-1]]
                all_blocks = set(blocks)
                pdom: dict[str, set[str]] = {b: ({b} if b in exits else set(all_blocks)) for b in blocks}
                changed = True
                while changed:
                    changed = False
                    for b in reversed(blocks):
                        if b in exits:
                            continue
                        s_list = [x for x in succs[b] if x in pdom]
                        new_p = ({b} | set.intersection(*(pdom[x] for x in s_list))) if s_list else {b}
                        if new_p != pdom[b]:
                            pdom[b] = new_p
                            changed = True

                reg_taint: dict[str, set[int]] = {}
                ptr_globals: dict[str, set[str]] = {}
                block_ctrl_taint: dict[str, set[int]] = {b: set() for b in blocks}

                for _pass in range(2):
                    for b in blocks:
                        ctrl = set(block_ctrl_taint[b])
                        for s in bb_stmts[b]:
                            if s.startswith("store "):
                                st_parts = _split_top_level_commas(s[len("store "):])
                                val_part = st_parts[0] if st_parts else s
                                dst_part = st_parts[1] if len(st_parts) > 1 else ""
                                tainted = set(ctrl)
                                tainted |= _fc_indices_from_defined_intrinsic(val_part, md_nodes, fc_by_name, fc_by_init, fc_by_idx)
                                for g in _extract_ir_globals(val_part):
                                    tainted |= global_taint.get(g, set())
                                for reg in re.findall(r"%([A-Za-z0-9_$.]+)", val_part):
                                    tainted |= reg_taint.get(reg, set())
                                if tainted:
                                    dst_gs = set(_extract_ir_globals(dst_part))
                                    for reg in re.findall(r"%([A-Za-z0-9_$.]+)", dst_part):
                                        dst_gs |= ptr_globals.get(reg, set())
                                    for dst_g in dst_gs:
                                        global_taint.setdefault(dst_g, set()).update(tainted)
                                        fn_taint.setdefault(fn_name, set()).update(tainted)
                                continue

                            if s.startswith(("call ", "tail call ")):
                                for callee in _extract_ir_globals(s):
                                    if callee in fn_taint:
                                        fn_taint.setdefault(fn_name, set()).update(fn_taint[callee])
                                continue

                            if s.startswith(("br ", "switch ")) and len(set(succs[b])) > 1:
                                head = s.split(",", 1)[0]
                                cond_taint = set(ctrl)
                                for reg in re.findall(r"%([A-Za-z0-9_$.]+)", head):
                                    cond_taint |= reg_taint.get(reg, set())
                                if cond_taint:
                                    work = list(succs[b])
                                    seen_sub: set[str] = set()
                                    while work:
                                        nb = work.pop()
                                        if nb in seen_sub or nb in pdom.get(b, set()):
                                            continue
                                        seen_sub.add(nb)
                                        block_ctrl_taint[nb].update(cond_taint)
                                        work.extend(succs.get(nb, ()))
                                continue

                            def_m = re.match(r"^%([A-Za-z0-9_$.]+)\s*=\s*(.+)$", s)
                            if def_m:
                                lhs_reg, rhs = def_m.group(1), def_m.group(2)
                                if rhs.startswith(("getelementptr", "bitcast", "addrspacecast")):
                                    p_gs = set(_extract_ir_globals(rhs))
                                    for reg in re.findall(r"%([A-Za-z0-9_$.]+)", rhs):
                                        p_gs |= ptr_globals.get(reg, set())
                                    if p_gs:
                                        ptr_globals[lhs_reg] = p_gs
                                tainted = set(ctrl)
                                tainted |= _fc_indices_from_defined_intrinsic(rhs, md_nodes, fc_by_name, fc_by_init, fc_by_idx)
                                for g in _extract_ir_globals(rhs):
                                    tainted |= global_taint.get(g, set())
                                    tainted |= fn_taint.get(g, set())
                                for reg in re.findall(r"%([A-Za-z0-9_$.]+)", rhs):
                                    tainted |= reg_taint.get(reg, set())
                                if rhs.startswith("phi "):
                                    for pred_lbl in re.findall(r',\s*%("[^"]+"|[A-Za-z0-9_$.]+)\s*\]', rhs):
                                        tainted |= block_ctrl_taint.get(_unquote_ir_sym(pred_lbl), set())
                                if tainted:
                                    reg_taint.setdefault(lhs_reg, set()).update(tainted)

        used_indices: set[int] = set()
        for gsym in chosen_reachable_globals:
            if gsym in global_taint:
                used_indices |= global_taint[gsym]
            elif ".MTL_FC_INIT_" in gsym and gsym in fc_by_init:
                used_indices.add(fc_by_init[gsym])

        # Direct `is_function_constant_defined` calls inside `chosen_fn` or transitive helpers.
        for fn_name in (visited_fns or {chosen_fn}):
            if fn_name in func_blocks:
                for bline in func_blocks[fn_name][1]:
                    if "is_function_constant_defined" in bline:
                        used_indices |= _fc_indices_from_defined_intrinsic(
                            bline, md_nodes, fc_by_name, fc_by_init, fc_by_idx,
                        )

        # Conditional buffer/argument bindings: `[[buffer(N), function_constant(flag)]]`
        def _resolve_fc_token(tok: str) -> set[int]:
            found: set[int] = set()
            if tok in fc_by_name:
                found.add(fc_by_name[tok])
            if tok in global_taint:
                found |= global_taint[tok]
            for gsym_k, idx_set in global_taint.items():
                if gsym_k == tok or re.search(rf"(?:^|_){len(tok)}{re.escape(tok)}(?:$|[^A-Za-z0-9_])", gsym_k):
                    found |= idx_set
            return found

        for arg_md in kernel_arg_mds.get(chosen_fn, ()):
            if "air.function_constant" not in arg_md:
                continue
            before_arg = len(used_indices)
            for pred_id in re.findall(r'!"air\.function_constant"\s*,\s*!(\d+)', arg_md):
                pred_body = md_nodes.get(pred_id, "")
                for s_tok in re.findall(r'!"([^"]+)"', pred_body):
                    used_indices |= _resolve_fc_token(s_tok)
                for idx_tok in re.findall(r"\b(?:i32|i64)\s+(\d+)\b", pred_body):
                    if int(idx_tok) in fc_by_idx:
                        used_indices.add(int(idx_tok))
                for g_ref in _extract_ir_globals(pred_body):
                    used_indices |= _resolve_fc_token(g_ref)
                    if g_ref in fc_by_init:
                        used_indices.add(fc_by_init[g_ref])
            for s_inline in re.findall(r'!"air\.function_constant"\s*,\s*!"([^"]+)"', arg_md):
                used_indices |= _resolve_fc_token(s_inline)
            for idx_inline in re.findall(r'!"air\.function_constant"\s*,\s*(?:i32|i64)\s+(\d+)\b', arg_md):
                if int(idx_inline) in fc_by_idx:
                    used_indices.add(int(idx_inline))
            if len(used_indices) == before_arg and fc_by_idx:
                # Unknown AIR conditional-argument encoding: fail closed across module FCs.
                used_indices |= set(fc_by_idx.keys())
        return [fc_by_idx[i] for i in sorted(used_indices)]

    # Do not scan unpreprocessed source when compiler preprocessing already proved all active FCs are materialized or absent
    # (prevents inactive `#if 0` FC declarations from falsely tainting clean compiled AIR).
    if compiler_provenance and compiler_provenance.get("compile_succeeded") and specialization_status == "materialized_or_absent":
        return []

    # Fallback when synthetic/stripped IR omits `!air.function_constants`: inspect active masked MSL.
    if original_msl:
        decls = extract_function_constants(original_msl)
        if decls:
            _, chosen_body = func_blocks[chosen_fn]
            chosen_ir_text = "\n".join(chosen_body) + " " + " ".join(kernel_arg_mds.get(chosen_fn, ()))
            ir_globals_joined = " ".join(chosen_reachable_globals) + " " + chosen_ir_text
            matched = [
                d for d in decls
                if re.search(rf"\b{re.escape(d['name'])}\b", ir_globals_joined)
                or any(
                    g == d["name"] or re.search(rf"(?:^|_){len(d['name'])}{re.escape(d['name'])}(?:$|[^A-Za-z0-9_])", g)
                    for g in chosen_reachable_globals
                )
            ]
            if matched:
                return matched
            masked_msl = mask_noncode(original_msl)
            k_defs = list(re.finditer(r"(?:\b(?:kernel|__kernel)|\[\[\s*kernel\s*\]\])\s+void\s+([A-Za-z_]\w*)\s*\(", masked_msl))
            if len(k_defs) <= 1:
                body_only = _FC_DECL_RE.sub(" ", masked_msl)
                return [d for d in decls if re.search(rf"\b{re.escape(d['name'])}\b", body_only)]
            for idx_k, km in enumerate(k_defs):
                if km.group(1) == chosen_fn:
                    next_start = k_defs[idx_k + 1].start() if idx_k + 1 < len(k_defs) else len(masked_msl)
                    fn_slice = _FC_DECL_RE.sub(" ", masked_msl[km.start():next_start])
                    slice_matched = [d for d in decls if re.search(rf"\b{re.escape(d['name'])}\b", fn_slice)]
                    if slice_matched:
                        return slice_matched
    return []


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
        fn_m = re.search(r'@("[^"]+"|[A-Za-z0-9_$.]+)', body)
        refs = re.findall(r"!(\d+)", body)
        if fn_m and refs:
            fn = _unquote_ir_sym(fn_m.group(1))
            arg_list_body = md_nodes.get(refs[-1], "")
            arg_ids = re.findall(r"!(\d+)", arg_list_body)
            kernel_arg_mds[fn] = [md_nodes.get(aid, "") for aid in arg_ids]

    func_blocks: dict[str, tuple[str, list[str]]] = {}
    non_func_lines: list[str] = []
    idx = 0
    while idx < len(lines):
        dm = _DEFINE_RE.match(lines[idx])
        if dm:
            fn_name = _unquote_ir_sym(dm.group(1))
            sig_args = _extract_paren_contents(lines[idx], dm.end() - 1)
            body_lines: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].strip() != "}":
                body_lines.append(lines[idx])
                idx += 1
            func_blocks[fn_name] = (sig_args, body_lines)
        else:
            non_func_lines.append(lines[idx])
        idx += 1

    kernel_names = [name for name in kernel_arg_mds if name in func_blocks]
    display_avail = sorted(kernel_names) or sorted(
        n for n in func_blocks if not n.startswith(("_Z", "_GLOBAL__"))
    ) or sorted(func_blocks)

    requested_fn = _unquote_ir_sym(function_name) if function_name is not None else None
    chosen_fn: str | None = None
    if requested_fn is not None:
        if requested_fn in func_blocks:
            chosen_fn = requested_fn
        else:
            search_pool = kernel_names or [n for n in func_blocks if not n.startswith(("_Z", "_GLOBAL__"))] or list(func_blocks)
            if any(ch in requested_fn for ch in "*?["):
                matches = sorted(n for n in search_pool if fnmatch.fnmatchcase(n, requested_fn))
            else:
                matches = sorted(n for n in search_pool if n.startswith(requested_fn + "__"))
            if len(matches) == 1:
                chosen_fn = matches[0]
            elif len(matches) > 1:
                raise ValueError(
                    f"Requested function {function_name!r} matched multiple AIR kernels: {matches}"
                )
            else:
                raise ValueError(
                    f"Requested function {function_name!r} is absent from AIR; available kernels: {display_avail}"
                )
    if chosen_fn is None:
        choices = kernel_names or list(func_blocks)
        if len(choices) != 1:
            raise ValueError(f"Select an exact AIR function; available: {display_avail}")
        chosen_fn = choices[0]

    prof = AIRKernelProfile(
        function_name=chosen_fn or (function_name or "unknown"),
        compile_backend=str(backend_tag),
        metal_std=metal_std,
        uses_bf16=any(token in (func_blocks[chosen_fn][0] + "\n".join(func_blocks[chosen_fn][1]) + " ".join(kernel_arg_mds.get(chosen_fn, []))) for token in ("bfloat", "bf16")),
    )
    provenance = dict(getattr(backend_tag, "provenance", {}))
    if lines and lines[0].startswith(_PROVENANCE_PREFIX):
        provenance = json.loads(lines[0][len(_PROVENANCE_PREFIX):])
    prof.compile_provenance = provenance or {
        "origin": "supplied_air", "compiler_identity_available": False,
        "requested_metal_std": metal_std, "effective_metal_std": None,
    }
    if provenance.get("effective_metal_std"):
        prof.metal_std = provenance["effective_metal_std"]
    prof.available = True
    prof.eligible_for_ranking = bool(provenance.get("compile_succeeded"))
    prof.evidence_kind = "compiler_derived_static"
    prof.field_evidence = {
        name: "compiler_derived_static" for name in prof.__dataclass_fields__
        if name.startswith(("loop_", "outer_")) or name in {
            "buffers", "thread_attrs", "static_tg_bytes", "private_alloca_bytes",
            "num_basic_blocks", "num_loops", "max_loop_depth", "barriers_total",
            "barriers_in_loop", "device_barriers", "global_atomics", "tg_atomics",
            "simd_collectives", "mma_ops", "metal4_tensor_ops", "max_vec_load_bytes",
            "called_helpers_analyzed",
        }
    }
    prof.field_evidence.update({
        "est_live_regs_32b": "modeled_from_air_liveness_not_hardware_registers",
        "bank_conflict_arrays": "static_layout_hypothesis_not_measured_conflicts",
        "bank_conflict_details": "static_layout_hypothesis_not_measured_conflicts",
        "loop_load_details": "modeled_from_static_air_affine_accesses",
        "pso_max_threads_per_tg": "reflection_if_supplied_not_occupancy",
        "pso_static_tg_bytes": "reflection_if_supplied_not_runtime_usage",
        "uses_bf16": "selected_function_air_type_hint",
        "disjoint_tg_peak_bytes": "modeled_from_static_air_cfg_branch_exclusivity",
        "disjoint_tg_reclaimable_bytes": "modeled_from_static_air_cfg_branch_exclusivity",
        "disjoint_tg_alias_groups": "modeled_from_static_air_cfg_branch_exclusivity",
    })
    for name in prof.field_evidence:
        if "coalesced" in name or "gather" in name or "uniform" in name:
            prof.field_evidence[name] = "modeled_from_static_air_affine_accesses"
    specialization = provenance.get("specialization_evidence", {"status": "unavailable"})
    prof.specialization_identity = {
        "function_name": chosen_fn,
        "air_sha256": hashlib.sha256(("\n".join(lines[1:]) if lines and lines[0].startswith(_PROVENANCE_PREFIX) else ir_text.rstrip("\n")).encode("utf-8")).hexdigest(),
        "source_sha256": provenance.get("source_sha256") or (hashlib.sha256(original_msl.encode("utf-8")).hexdigest() if original_msl else None),
        "function_constants": specialization["status"],
        "preprocessed_sha256": specialization.get("preprocessed_sha256"),
    }
    prof.limitations = [
        "AIR is compiler-derived static evidence, not executed GPU machine code or timing.",
        "AIR liveness estimates are not allocated hardware registers; reflection caps do not measure occupancy.",
        "Static instruction counts do not establish dynamic execution frequency or causal stalls.",
    ]
    if not provenance:
        prof.limitations.append("Compiler, SDK and source-build correspondence are unavailable for supplied AIR.")
    source_hash = hashlib.sha256(original_msl.encode("utf-8")).hexdigest() if original_msl else None
    if source_hash and provenance.get("source_sha256") and source_hash != provenance["source_sha256"]:
        raise ValueError("Supplied MSL does not match the compiled AIR source identity")
    if specialization["status"] == "unavailable":
        prof.eligible_for_ranking = False
        prof.limitations.append(
            "Specialization evidence unavailable: "
            + str(specialization.get("error") or "successful compiler preprocessing is required")
        )

    # Collect globals reachable from `chosen_fn` (covers `[[host_name]]` template manglings
    # and transitively called helpers) plus module-level constant-initializer escapes.
    chosen_reachable_globals: set[str] = set()
    visit_fns = [chosen_fn]
    visited_fns = {chosen_fn}
    while visit_fns:
        cur_fn = visit_fns.pop()
        _, cur_body = func_blocks[cur_fn]
        refs = _extract_ir_globals("\n".join(cur_body))
        chosen_reachable_globals |= refs
        for r_sym in refs:
            if r_sym in func_blocks and r_sym not in visited_fns:
                visited_fns.add(r_sym)
                visit_fns.append(r_sym)

    module_const_refs: dict[str, set[str]] = {}
    module_escaped_syms: set[str] = set()
    for nf_line in non_func_lines:
        s_nf = nf_line.strip()
        if not s_nf or s_nf.startswith((";", "!", "target ", "source_filename", "attributes ", "declare ")):
            continue
        if _TG_GLOBAL_RE.match(s_nf):
            continue
        gm_other = re.match(r'^@("[^"]+"|[A-Za-z0-9_$.]+)\s*=\s*(.+)$', s_nf)
        if gm_other:
            lhs_sym = _unquote_ir_sym(gm_other.group(1))
            rhs_refs = _extract_ir_globals(gm_other.group(2)) - {lhs_sym}
            module_const_refs[lhs_sym] = rhs_refs
            module_escaped_syms |= rhs_refs
    # Transitively pull globals referenced through module-level constant tables used by `chosen_fn`.
    const_work = [s for s in chosen_reachable_globals if s in module_const_refs]
    seen_consts = set(const_work)
    while const_work:
        csym = const_work.pop()
        for t_ref in module_const_refs.get(csym, ()):
            chosen_reachable_globals.add(t_ref)
            if t_ref in module_const_refs and t_ref not in seen_consts:
                seen_consts.add(t_ref)
                const_work.append(t_ref)

    unresolved_fcs = _extract_air_unresolved_function_constants(
        lines, md_nodes, kernel_arg_mds, func_blocks, chosen_fn, chosen_reachable_globals, original_msl,
        visited_fns=visited_fns,
        compiler_provenance=provenance,
        specialization_status=str(specialization.get("status") or "unavailable"),
    )
    if unresolved_fcs:
        prof.unspecialized_fc = True
        prof.unresolved_function_constants = unresolved_fcs
        prof.eligible_for_ranking = False
        prof.specialization_identity["function_constants"] = "unresolved"
        fc_labels = ", ".join(f"fc{fc['index']}:{fc['name']}" for fc in unresolved_fcs[:8])
        fc_hint = " ".join(f"--fc {fc['index']}=<val>" for fc in unresolved_fcs[:8])
        prof.limitations.append(
            f"UNSPECIALIZED_FC: kernel references {len(unresolved_fcs)} unresolved [[function_constant]](s) "
            f"({fc_labels}); static_tg_bytes may union-sum mutually exclusive FC tiers and live_regs/alloca "
            f"may reflect unspecialized FC switches. Re-run with {fc_hint}."
        )
    elif specialization["status"] == "unresolved":
        sibling_owns_all_fcs = False
        entry_kernels = [fn for fn in func_blocks if fn in kernel_arg_mds]
        if len(entry_kernels) > 1 and chosen_fn in kernel_arg_mds:
            from .msl_source import mask_noncode

            sibling_indices: set[int] = set()
            for other_fn in entry_kernels:
                if other_fn == chosen_fn:
                    continue
                other_visited = {other_fn}
                other_queue = [other_fn]
                other_refs: set[str] = set()
                while other_queue:
                    cur_o = other_queue.pop()
                    _, cur_obody = func_blocks[cur_o]
                    orefs = _extract_ir_globals("\n".join(cur_obody))
                    other_refs |= orefs
                    for osym in orefs:
                        if osym in func_blocks and osym not in other_visited:
                            other_visited.add(osym)
                            other_queue.append(osym)
                c_work = [s for s in other_refs if s in module_const_refs]
                c_seen = set(c_work)
                while c_work:
                    cs = c_work.pop()
                    for tr in module_const_refs.get(cs, ()):
                        other_refs.add(tr)
                        if tr in module_const_refs and tr not in c_seen:
                            c_seen.add(tr)
                            c_work.append(tr)
                other_fcs = _extract_air_unresolved_function_constants(
                    lines, md_nodes, kernel_arg_mds, func_blocks, other_fn, other_refs, original_msl,
                    visited_fns=other_visited,
                    compiler_provenance=provenance,
                    specialization_status="unresolved",
                )
                for fc_item in other_fcs:
                    if isinstance(fc_item.get("index"), int):
                        sibling_indices.add(int(fc_item["index"]))
            if sibling_indices:
                masked_orig = mask_noncode(re.sub(r"\\\r?\n", "", original_msl or ""))
                declared_indices: set[int] = set()
                bad_fc_literal = False
                for m_fc in _FC_DECL_RE.finditer(masked_orig):
                    try:
                        declared_indices.add(_parse_fc_index_literal(m_fc.group("index")))
                    except ValueError:
                        bad_fc_literal = True
                air_md_indices: set[int] = set()
                for line_fc in lines:
                    if line_fc.startswith("!air.function_constants"):
                        for mid_fc in re.findall(r"!(\d+)", line_fc):
                            im_list = re.findall(r"\bi32\s+(\d+)\b", md_nodes.get(mid_fc, ""))
                            if im_list:
                                air_md_indices.add(int(im_list[0]))
                all_required_indices = declared_indices | air_md_indices
                has_unparsed_decl = bad_fc_literal or bool(not all_required_indices and re.search(r"\bfunction_constant\s*\(", masked_orig))
                if not has_unparsed_decl and all_required_indices.issubset(sibling_indices):
                    sibling_owns_all_fcs = True
        if sibling_owns_all_fcs:
            prof.specialization_identity["function_constants"] = "materialized_or_absent"
        else:
            prof.eligible_for_ranking = False
            prof.limitations.append("Unresolved function constants: specialize before ranking this pipeline.")

    tg_globals_owned: list[dict[str, Any]] = []
    tg_meta_by_sym: dict[str, dict[str, Any]] = {}
    seen_tg_clean_names: dict[str, int] = {}
    for line in lines:
        gm = _TG_GLOBAL_RE.match(line.strip())
        if gm:
            sym, ty_part = _unquote_ir_sym(gm.group(1)), gm.group(2)
            align_val = int(gm.group(3)) if gm.group(3) else 16
            if chosen_fn and len(func_blocks) > 1:
                belongs = (
                    sym in chosen_reachable_globals
                    or (sym.startswith("_ZZ") and _tg_global_belongs_to(sym, chosen_fn))
                )
                if not belongs:
                    continue
            ty_clean = re.sub(r"\s+(?:undef|zeroinitializer|poison)\s*$", "", ty_part.strip())
            dims, elem_ty, nbytes = _parse_tg_array_shape(ty_clean)
            clean_name = sym.split("E")[-1] if "E" in sym else sym
            base_disp = _demangle_tg_display_name(sym, clean_name)
            dup_idx = seen_tg_clean_names.get(base_disp, 0)
            seen_tg_clean_names[base_disp] = dup_idx + 1
            disp_name = base_disp if dup_idx == 0 else f"{base_disp}#{dup_idx + 1}"
            prof.static_tg_bytes += nbytes
            prof.tg_arrays.append({"name": clean_name, "dims": dims, "elem_type": elem_ty, "bytes": nbytes})
            tg_globals_owned.append({"sym": sym, "name": disp_name, "bytes": nbytes, "align": align_val})
            inner = dims[-1] if len(dims) >= 2 else (dims[0] if dims else 0)
            eb, _ = _ir_type_bytes(elem_ty)
            tg_meta_by_sym[sym] = {
                "sym": sym,
                "disp_name": disp_name,
                "clean_name": clean_name,
                "dims": dims,
                "elem_ty": elem_ty,
                "eb": eb,
                "nbytes": nbytes,
                "inner": inner,
            }
            continue
        cm_const = _CONST_GLOBAL_RE.match(line.strip())
        if cm_const:
            csym, cty_part = _unquote_ir_sym(cm_const.group(1)), cm_const.group(2)
            if chosen_fn:
                c_belongs = (
                    csym in chosen_reachable_globals
                    or (csym.startswith("_ZZ") and _tg_global_belongs_to(csym, chosen_fn))
                )
                if not c_belongs:
                    continue
            arr_ty = _extract_leading_ir_array_type(cty_part)
            if arr_ty:
                cdims, celem_ty, cnbytes = _parse_tg_array_shape(arr_ty)
                if cdims and cnbytes > 0:
                    cclean = csym.split("E")[-1] if "E" in csym else csym
                    prof.static_const_lut_bytes += cnbytes
                    prof.const_lut_arrays.append(
                        {"name": _demangle_tg_display_name(csym, cclean), "dims": cdims, "elem_type": celem_ty, "bytes": cnbytes}
                    )

    sig_str, body_lines = func_blocks[chosen_fn]
    type_names = frozenset(tm.group(1) for tm in map(_TYPE_DEF_RE.match, lines) if tm)
    kernel_info = _analyze_ir_function(chosen_fn, sig_str, body_lines, type_names)
    ir_param_names = kernel_info.ir_param_names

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
            al_arg_m = re.search(r'!"air\.arg_type_align_size",\s*i32\s+(\d+)', arg_md)
            access = "read_write" if '!"air.read_write"' in arg_md else ("write" if '!"air.write"' in arg_md else "read")
            addr_sp = int(as_m.group(1)) if as_m else 1
            eb_arg = int(sz_m.group(1)) if sz_m else 4
            ea_arg = int(al_arg_m.group(1)) if al_arg_m else eb_arg
            b_arg = AIRBufferArg(
                ir_arg=ir_reg,
                location_index=int(loc_m.group(1)) if loc_m else arg_i,
                name=arg_name,
                type_name=ty_name,
                addrspace=addr_sp,
                access=access,
                elem_bytes=eb_arg,
                elem_align_bytes=ea_arg,
            )
            prof.buffers.append(b_arg)
            if addr_sp in (1, 2):
                buffer_ssa_to_name[ir_reg] = arg_name
        else:
            for attr_key in (
                "thread_index_in_threadgroup",
                "thread_position_in_threadgroup",
                "thread_index_in_simdgroup",
                "simdgroup_index_in_threadgroup",
                "thread_index_in_quadgroup",
                "quadgroup_index_in_threadgroup",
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

    prof.num_basic_blocks = len(kernel_info.blocks)
    if not kernel_info.blocks:
        prof.disjoint_tg_peak_bytes = prof.static_tg_bytes
        return prof

    prof.bank_conflict_arrays, prof.bank_conflict_details = _analyze_tg_simdgroup_bank_conflicts(
        chosen_fn,
        kernel_info,
        func_blocks,
        tg_meta_by_sym,
        prof.thread_attrs,
        vec_thread_pos_regs,
        has_kernel_arg_md=(chosen_fn in kernel_arg_mds),
        type_names=type_names,
    )

    (
        prof.disjoint_tg_peak_bytes,
        prof.disjoint_tg_reclaimable_bytes,
        prof.disjoint_tg_alias_groups,
    ) = _analyze_disjoint_tg_aliasing(
        chosen_fn,
        kernel_info,
        func_blocks,
        tg_globals_owned,
        prof.thread_attrs,
        has_kernel_arg_md=(chosen_fn in kernel_arg_mds),
        module_escaped_syms=module_escaped_syms,
    )

    prof.num_loops = len(kernel_info.natural_loops)
    prof.max_loop_depth = kernel_info.max_loop_depth
    prof.private_alloca_bytes = kernel_info.private_alloca_bytes
    prof.est_live_regs_32b = kernel_info.est_live_regs_32b

    kernel_base_buffers = set(buffer_ssa_to_name)
    kernel_stride, kernel_ptr_origin = _compute_stride_state(
        kernel_info,
        stride_state,
        buffer_ssa_to_name,
        kernel_base_buffers,
        vec_thread_pos_regs,
        is_helper=False,
        prof=prof,
    )

    buf_by_name: dict[str, AIRBufferArg] = {b.name: b for b in prof.buffers}
    msl_tensor_type_re = re.compile(
        r"^(?:packed_)?(?:bool|char|uchar|short|ushort|int|uint|long|ulong|"
        r"half|bfloat|bfloat16_t|float|float16_t|double|u?int(?:8|16|32|64)_t)(?:2|3|4|8|16)?$"
    )
    overaligned_candidates: list[dict[str, Any]] = []
    nan_swallow_seen: set[str] = set()
    nan_intrinsic_re = re.compile(
        r"@(?:air\.(?:fast_)?(fmax|fmin|clamp|saturate)|llvm\.(maxnum|minnum))\."
    )
    # Standard IEEE `abs_bits > exp_mask` AND LLVM `-O2` `(bits << 1) > (exp_mask << 1)` thresholds:
    nan_bitmask_re = re.compile(
        r"\bicmp\s+(?:ugt|sgt|ult|slt|uge|sge|ule|sle|eq|ne)\b.*"
        r"(?<!\d)(?:2139095040|2139095041|31744|31745|32640|32641|"
        r"4278190080|4278190081|-16777216|-16777215|63488|63489|-2048|-2047|65280|65281|-256|-255)\b"
    )
    fp_bitcast_re = re.compile(
        r"^bitcast\s+(?:<\s*\d+\s*x\s*(?:float|half|bfloat|double)\s*>|float|half|bfloat|double)\s+"
        r"(%[A-Za-z0-9_$.]+)\s+to\s+(?:<\s*\d+\s*x\s*i\d+\s*>|i\d+)\b"
    )
    align_attr_re = re.compile(r",\s*align\s+(\d+)\b")

    def _compute_forensics_state(
        fn_info: _AnalyzedIRFunction,
        init_ptr_origins: dict[str, set[str]],
        init_int_ptr_origins: dict[str, set[str]],
        init_nan_checked: set[str],
    ) -> tuple[
        dict[str, set[str]],
        dict[str, set[str]],
        dict[str, dict[str, int]],
        set[str],
    ]:
        ptr_origins: dict[str, set[str]] = {k: set(v) for k, v in init_ptr_origins.items() if v}
        int_ptr_origins: dict[str, set[str]] = {k: set(v) for k, v in init_int_ptr_origins.items() if v}
        fp_roots: dict[str, set[str]] = {}
        fp_bitcast_origins: dict[str, set[str]] = {}
        nan_checked: set[str] = set(init_nan_checked)
        and_align_regs: dict[str, tuple[set[str], int]] = {}
        true_align_guards: dict[str, dict[str, int]] = {}
        false_align_guards: dict[str, dict[str, int]] = {}
        lbl_set = fn_info.label_set

        def _merge_al_max(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
            out = dict(a)
            for k_a, v_a in b.items():
                out[k_a] = max(out.get(k_a, 0), v_a)
            return out

        def _extract_reg(frag: str) -> str | None:
            m_er = re.search(r"(%[A-Za-z0-9_$.]+)\s*$", frag.strip())
            if not m_er:
                return None
            r_er = m_er.group(1)
            return None if (r_er[1:] in lbl_set or r_er in fn_info.type_names) else r_er

        def _is_nan_safe_air(r_chk: str) -> bool:
            if r_chk in nan_checked:
                return True
            roots = fp_roots.get(r_chk, set()) - {r_chk}
            return bool(roots) and all(rt in nan_checked for rt in roots)

        def _mark_nan_checked_air(r_chk: str) -> None:
            nan_checked.add(r_chk)
            roots = fp_roots.get(r_chk, set()) - {r_chk}
            if len(roots) == 1:
                nan_checked.update(roots)

        for _ in range(8):
            snap_b = (
                sum(len(v) for v in ptr_origins.values()),
                sum(len(v) for v in int_ptr_origins.values()),
                len(and_align_regs),
                sum(len(v) for v in true_align_guards.values()),
                sum(len(v) for v in false_align_guards.values()),
                len(nan_checked),
                sum(len(v) for v in fp_roots.values()),
                sum(len(v) for v in fp_bitcast_origins.values()),
            )
            for _, insns_f in fn_info.blocks:
                for ins_f in insns_f:
                    lm_f = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins_f)
                    lhs_f = lm_f.group(1) if lm_f else None
                    rhs_f = (lm_f.group(2) if lm_f else ins_f).split(", !", 1)[0].strip()
                    if rhs_f.startswith("phi "):
                        ops_f = re.findall(r"\[\s*(%[A-Za-z0-9_$.]+)\s*,", rhs_f)
                    else:
                        ops_f = [
                            r for r in _SSA_REG_RE.findall(rhs_f)
                            if r != lhs_f and r[1:] not in lbl_set and r not in fn_info.type_names
                        ]

                    if lhs_f:
                        if rhs_f.startswith("getelementptr"):
                            if ops_f and ops_f[0] in ptr_origins:
                                ptr_origins.setdefault(lhs_f, set()).update(ptr_origins[ops_f[0]])
                        elif rhs_f.startswith(("bitcast ", "addrspacecast ")):
                            to_m = re.search(r"\bto\s+(.+?)\s*$", rhs_f)
                            if ops_f and to_m and _is_ir_pointer_type(to_m.group(1)) and ops_f[0] in ptr_origins:
                                ptr_origins.setdefault(lhs_f, set()).update(ptr_origins[ops_f[0]])
                            bm_fp = fp_bitcast_re.match(rhs_f)
                            if bm_fp:
                                fp_src = bm_fp.group(1)
                                fp_bitcast_origins.setdefault(lhs_f, set()).update({fp_src} | fp_roots.get(fp_src, set()))
                        elif rhs_f.startswith("ptrtoint "):
                            if ops_f and ops_f[0] in ptr_origins:
                                int_ptr_origins.setdefault(lhs_f, set()).update(ptr_origins[ops_f[0]])
                        elif rhs_f.startswith("inttoptr "):
                            if ops_f and ops_f[0] in int_ptr_origins:
                                ptr_origins.setdefault(lhs_f, set()).update(int_ptr_origins[ops_f[0]])
                        elif rhs_f.startswith("phi "):
                            for r_p in ops_f:
                                if r_p in ptr_origins:
                                    ptr_origins.setdefault(lhs_f, set()).update(ptr_origins[r_p])
                                if r_p in int_ptr_origins:
                                    int_ptr_origins.setdefault(lhs_f, set()).update(int_ptr_origins[r_p])
                            if ops_f and all(_is_nan_safe_air(r_p) for r_p in ops_f):
                                nan_checked.add(lhs_f)
                        elif rhs_f.startswith("select "):
                            sel_parts_a = _split_top_level_commas(rhs_f)
                            cond_a = _extract_reg(sel_parts_a[0]) if len(sel_parts_a) >= 3 else (ops_f[0] if ops_f else None)
                            if len(sel_parts_a) >= 3 and re.match(r"^i1\b", sel_parts_a[1].strip()):
                                t_arm_a, f_arm_a = sel_parts_a[1].strip(), sel_parts_a[2].strip()
                                t_reg_a, f_reg_a = _extract_reg(t_arm_a), _extract_reg(f_arm_a)
                                c_t = true_align_guards.get(cond_a or "", {})
                                c_f = false_align_guards.get(cond_a or "", {})
                                if f_reg_a is None and re.search(r"\b(?:false|0)\s*$", f_arm_a) and t_reg_a:
                                    comb = _merge_al_max(c_t, true_align_guards.get(t_reg_a, {}))
                                    if comb:
                                        true_align_guards[lhs_f] = comb
                                elif t_reg_a is None and re.search(r"\b(?:true|1|-1)\s*$", t_arm_a) and f_reg_a:
                                    comb = _merge_al_max(c_f, false_align_guards.get(f_reg_a, {}))
                                    if comb:
                                        false_align_guards[lhs_f] = comb
                            if len(sel_parts_a) >= 3:
                                val_ops = [r_v for r_v in (_extract_reg(sel_parts_a[1]), _extract_reg(sel_parts_a[2])) if r_v]
                                has_nonreg = len(val_ops) < 2
                            else:
                                val_ops = ops_f[1:] if len(ops_f) >= 3 else ops_f
                                has_nonreg = False
                            for r_s in val_ops:
                                if r_s in ptr_origins:
                                    ptr_origins.setdefault(lhs_f, set()).update(ptr_origins[r_s])
                                if r_s in int_ptr_origins:
                                    int_ptr_origins.setdefault(lhs_f, set()).update(int_ptr_origins[r_s])
                            if val_ops and not has_nonreg and all(_is_nan_safe_air(r_s) for r_s in val_ops):
                                nan_checked.add(lhs_f)
                        elif rhs_f.startswith(("add ", "sub ", "or ", "and ", "shl ", "lshr ", "ashr ", "zext ", "sext ", "trunc ", "extractelement ", "insertelement ")):
                            for r_i in ops_f:
                                if r_i in int_ptr_origins:
                                    int_ptr_origins.setdefault(lhs_f, set()).update(int_ptr_origins[r_i])
                                if r_i in fp_bitcast_origins:
                                    fp_bitcast_origins.setdefault(lhs_f, set()).update(fp_bitcast_origins[r_i])
                            if rhs_f.startswith("and "):
                                if re.match(r"^and\s+i1\b", rhs_f) and len(ops_f) >= 2:
                                    comb = _merge_al_max(true_align_guards.get(ops_f[0], {}), true_align_guards.get(ops_f[1], {}))
                                    if comb:
                                        true_align_guards[lhs_f] = comb
                                elif ops_f and ops_f[0] in int_ptr_origins:
                                    mask_m = re.search(r",\s*(\d+)\s*$", rhs_f)
                                    if mask_m:
                                        mask_v = int(mask_m.group(1))
                                        align_v = mask_v + 1
                                        if mask_v > 0 and (align_v & mask_v) == 0:
                                            and_align_regs[lhs_f] = (set(int_ptr_origins[ops_f[0]]), align_v)
                            elif rhs_f.startswith("or ") and re.match(r"^or\s+i1\b", rhs_f) and len(ops_f) >= 2:
                                comb = _merge_al_max(false_align_guards.get(ops_f[0], {}), false_align_guards.get(ops_f[1], {}))
                                if comb:
                                    false_align_guards[lhs_f] = comb
                            elif rhs_f.startswith("shl ") and ops_f and ops_f[0] in int_ptr_origins:
                                sh_m = re.match(r"^shl\s+(?:nuw\s+|nsw\s+)*i(32|64)\s+%[A-Za-z0-9_$.]+,\s*(\d+)\s*$", rhs_f)
                                if sh_m:
                                    bw, sh_v = int(sh_m.group(1)), int(sh_m.group(2))
                                    if 0 < sh_v < bw:
                                        and_align_regs[lhs_f] = (set(int_ptr_origins[ops_f[0]]), 1 << (bw - sh_v))
                            elif rhs_f.startswith("extractelement ") and ops_f:
                                fp_roots.setdefault(lhs_f, {lhs_f}).update({ops_f[0]} | fp_roots.get(ops_f[0], set()))
                                if _is_nan_safe_air(ops_f[0]):
                                    nan_checked.add(lhs_f)
                            elif rhs_f.startswith("insertelement "):
                                ins_p = _split_top_level_commas(rhs_f)
                                vb_r = _extract_reg(ins_p[0]) if len(ins_p) >= 2 else None
                                sc_r = _extract_reg(ins_p[1]) if len(ins_p) >= 2 else None
                                for r_ie in (vb_r, sc_r):
                                    if r_ie:
                                        fp_roots.setdefault(lhs_f, {lhs_f}).update({r_ie} | fp_roots.get(r_ie, set()))
                                if ((vb_r is None) or _is_nan_safe_air(vb_r)) and ((sc_r is None) or _is_nan_safe_air(sc_r)) and (vb_r or sc_r):
                                    nan_checked.add(lhs_f)
                        elif rhs_f.startswith("shufflevector "):
                            sh_p = _split_top_level_commas(rhs_f)
                            v_rs = [r_sv for r_sv in (_extract_reg(sh_p[0]) if sh_p else None, _extract_reg(sh_p[1]) if len(sh_p) >= 2 else None) if r_sv]
                            for r_sv in v_rs:
                                fp_roots.setdefault(lhs_f, {lhs_f}).update({r_sv} | fp_roots.get(r_sv, set()))
                            if v_rs and all(_is_nan_safe_air(r_sv) for r_sv in v_rs):
                                nan_checked.add(lhs_f)
                        elif rhs_f.startswith(("fpext ", "fptrunc ", "fneg ")):
                            if ops_f:
                                fp_roots.setdefault(lhs_f, {lhs_f}).update({ops_f[0]} | fp_roots.get(ops_f[0], set()))
                                if _is_nan_safe_air(ops_f[0]):
                                    nan_checked.add(lhs_f)

                        if rhs_f.startswith("icmp "):
                            ic_zero = re.match(r"^icmp\s+(eq|ne)\s+i\d+\s+(%[A-Za-z0-9_$.]+),\s*0\b", rhs_f)
                            if ic_zero and ic_zero.group(2) in and_align_regs:
                                bufs_a, al_bytes = and_align_regs[ic_zero.group(2)]
                                gm_a = {b_a: al_bytes for b_a in bufs_a}
                                if ic_zero.group(1) == "eq":
                                    true_align_guards[lhs_f] = _merge_al_max(true_align_guards.get(lhs_f, {}), gm_a)
                                else:
                                    false_align_guards[lhs_f] = _merge_al_max(false_align_guards.get(lhs_f, {}), gm_a)
                            if nan_bitmask_re.search(rhs_f):
                                for r_ic in ops_f:
                                    if r_ic in fp_bitcast_origins:
                                        for fp_r in fp_bitcast_origins[r_ic]:
                                            _mark_nan_checked_air(fp_r)
                        elif rhs_f.startswith("fcmp "):
                            fc_m = re.match(r"^fcmp\s+((?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*)(uno|ord)\b", rhs_f)
                            if fc_m and not any(fl in fc_m.group(1).split() for fl in ("fast", "nnan")):
                                for r_fc in ops_f:
                                    _mark_nan_checked_air(r_fc)

                    if "@air.isnan" in rhs_f:
                        for r_nan in ops_f:
                            _mark_nan_checked_air(r_nan)
                    elif "@llvm.is.fpclass" in rhs_f:
                        fpc_m = re.search(r"@llvm\.is\.fpclass\.[^(]+\((.+),\s*i\d+\s+(-?\d+)\s*\)", rhs_f)
                        if fpc_m and (int(fpc_m.group(2)) & 3) != 0:
                            for r_nan in _SSA_REG_RE.findall(fpc_m.group(1)):
                                if r_nan[1:] not in lbl_set and r_nan not in fn_info.type_names:
                                    _mark_nan_checked_air(r_nan)
            snap_a = (
                sum(len(v) for v in ptr_origins.values()),
                sum(len(v) for v in int_ptr_origins.values()),
                len(and_align_regs),
                sum(len(v) for v in true_align_guards.values()),
                sum(len(v) for v in false_align_guards.values()),
                len(nan_checked),
                sum(len(v) for v in fp_roots.values()),
                sum(len(v) for v in fp_bitcast_origins.values()),
            )
            if snap_a == snap_b:
                break

        block_guarded: dict[str, dict[str, int]] = {lbl_b: {} for lbl_b in fn_info.block_labels}
        for lbl_br, insns_br in fn_info.blocks:
            if not insns_br:
                continue
            term_br = insns_br[-1].split(", !", 1)[0].strip()
            bm_br = re.match(
                r"^br\s+i1\s+(%[A-Za-z0-9_$.]+),\s*label\s+%([A-Za-z0-9_$.]+),\s*label\s+%([A-Za-z0-9_$.]+)",
                term_br,
            )
            if not bm_br:
                continue
            cond_r, t_lbl, f_lbl = bm_br.group(1), bm_br.group(2), bm_br.group(3)
            if t_lbl == f_lbl:
                continue
            for aligned_succ, g_dict in ((t_lbl, true_align_guards.get(cond_r, {})), (f_lbl, false_align_guards.get(cond_r, {}))):
                if not g_dict or aligned_succ not in lbl_set:
                    continue
                succ_preds = fn_info.preds.get(aligned_succ, set())
                if not succ_preds or not all(
                    p == lbl_br or aligned_succ in fn_info.dom.get(p, set()) for p in succ_preds
                ):
                    continue
                for blk_t in fn_info.block_labels:
                    if aligned_succ in fn_info.dom.get(blk_t, set()):
                        block_guarded[blk_t] = _merge_al_max(block_guarded[blk_t], g_dict)

        for r_fp in list(fp_roots):
            if _is_nan_safe_air(r_fp):
                nan_checked.add(r_fp)

        return ptr_origins, int_ptr_origins, block_guarded, nan_checked

    buf_loops_touched: dict[str, set[int]] = {b.name: set() for b in prof.buffers if b.addrspace == 1}
    loop_load_counts: dict[tuple[str, str, int, str], int] = {}
    helper_cache: dict[str, _AnalyzedIRFunction] = {}
    analyzed_helpers: set[str] = set()
    expansions_remaining = [_MAX_HELPER_CALL_EXPANSIONS]

    def _fold_function_metrics(
        fn_info: _AnalyzedIRFunction,
        fn_stride: dict[str, int],
        fn_ptr_origin: dict[str, str],
        fn_ptr_origins_multi: dict[str, set[str]],
        fn_int_ptr_origins: dict[str, set[str]],
        fn_block_guarded: dict[str, dict[str, int]],
        caller_guarded_align: dict[str, int],
        fn_nan_checked: set[str],
        fn_base_buffers: set[str],
        fn_vec_pos: set[str],
        caller_depth: int,
        caller_loop_ids: set[int],
        call_depth: int,
        call_stack: frozenset[str],
    ) -> None:
        for lbl, insns in fn_info.blocks:
            effective_depth = caller_depth + fn_info.block_loop_depth.get(lbl, 0)
            in_loop = effective_depth > 0
            if effective_depth > prof.max_loop_depth:
                prof.max_loop_depth = effective_depth
            loop_ids = (
                caller_loop_ids
                if call_depth > 0
                else {li for li, lp in enumerate(fn_info.natural_loops) if lbl in lp}
            )
            local_guarded = fn_block_guarded.get(lbl, {})

            for ins in insns:
                nm_intr = nan_intrinsic_re.search(ins)
                if nm_intr:
                    lhs_nm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
                    rhs_nm = lhs_nm.group(2) if lhs_nm else ins
                    open_p = rhs_nm.find("(", nm_intr.start())
                    arg_txt = _extract_paren_contents(rhs_nm, open_p) if open_p >= 0 else rhs_nm
                    arg_regs = [
                        r for r in _SSA_REG_RE.findall(arg_txt)
                        if r[1:] not in fn_info.label_set and r not in fn_info.type_names
                    ]
                    if not arg_regs or any(r not in fn_nan_checked for r in arg_regs):
                        nan_swallow_seen.add(nm_intr.group(1) or nm_intr.group(2))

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
                    lhs_load = re.match(r"^%[A-Za-z0-9_$.]+\s*=\s*(.+)$", ins)
                    rhs = lhs_load.group(1) if lhs_load else ins
                    lm = _LOAD_ADDRSPACE_RE.match(rhs)
                    if lm:
                        loaded_ty = lm.group(1).strip()
                        addr_sp = int(lm.group(2) or lm.group(3))
                        ptr_reg = lm.group(4)
                        nbytes, lanes = _ir_type_bytes(loaded_ty)
                        if addr_sp in (1, 2):
                            al_m = align_attr_re.search(rhs)
                            req_align = int(al_m.group(1)) if al_m is not None else _ir_type_alloc_bytes(loaded_ty)
                            cand_bufs = fn_ptr_origins_multi.get(ptr_reg) or (
                                {fn_ptr_origin[ptr_reg]} if ptr_reg in fn_ptr_origin else set()
                            )
                            for bname_any in sorted(cand_bufs):
                                b_meta = buf_by_name.get(bname_any)
                                if b_meta is None:
                                    continue
                                decl_align = b_meta.elem_align_bytes or b_meta.elem_bytes
                                if (
                                    decl_align < 16
                                    and msl_tensor_type_re.match(b_meta.type_name)
                                    and req_align > decl_align
                                    and (lanes >= 2 or nbytes > b_meta.elem_bytes)
                                ):
                                    eff_guard = max(
                                        caller_guarded_align.get(b_meta.name, 0),
                                        local_guarded.get(b_meta.name, 0),
                                    )
                                    if eff_guard < req_align:
                                        overaligned_candidates.append({
                                            "buffer": b_meta.name,
                                            "op": "load",
                                            "addrspace": addr_sp,
                                            "ir_type": loaded_ty,
                                            "required_align": req_align,
                                            "declared_elem_bytes": decl_align,
                                        })
                        if addr_sp == 1:
                            prof.max_vec_load_bytes = max(prof.max_vec_load_bytes, nbytes)
                            bname = fn_ptr_origin.get(ptr_reg)
                            if bname and loop_ids:
                                buf_loops_touched.setdefault(bname, set()).update(loop_ids)
                            if not in_loop:
                                prof.outer_global_loads += 1
                            else:
                                st = fn_stride.get(ptr_reg, 1)
                                buf_label = bname or "<unknown>"
                                if st == 0:
                                    prof.loop_uniform_loads += 1
                                    prof.loop_uniform_bytes_per_iter += nbytes
                                    load_kind = "uniform"
                                elif st >= 2 or (nbytes == 1 and lanes == 1):
                                    prof.loop_strided_or_gather_loads += 1
                                    prof.loop_gather_bytes_per_iter += nbytes
                                    load_kind = "strided_or_gather"
                                else:
                                    prof.loop_coalesced_bytes_per_iter += nbytes
                                    if lanes >= 2 or nbytes >= 8:
                                        prof.loop_vec_coalesced_loads += 1
                                        load_kind = "vec_coalesced"
                                    else:
                                        prof.loop_scalar_coalesced_loads += 1
                                        load_kind = "scalar_coalesced"
                                lk = (buf_label, load_kind, nbytes, loaded_ty)
                                loop_load_counts[lk] = loop_load_counts.get(lk, 0) + 1
                        elif addr_sp == 3 and in_loop:
                            prof.loop_tg_loads += 1
                    continue

                if ins.startswith("store "):
                    sm = _STORE_ADDRSPACE_RE.match(ins)
                    if sm:
                        stored_ty = sm.group(1).strip()
                        addr_sp = int(sm.group(2) or sm.group(3))
                        ptr_reg_st = sm.group(4)
                        nbytes, lanes_st = _ir_type_bytes(stored_ty)
                        if addr_sp == 1:
                            al_st = align_attr_re.search(ins)
                            req_align_st = int(al_st.group(1)) if al_st is not None else _ir_type_alloc_bytes(stored_ty)
                            cand_bufs_st = fn_ptr_origins_multi.get(ptr_reg_st) or (
                                {fn_ptr_origin[ptr_reg_st]} if ptr_reg_st in fn_ptr_origin else set()
                            )
                            for bname_st in sorted(cand_bufs_st):
                                b_meta_st = buf_by_name.get(bname_st)
                                if b_meta_st is None:
                                    continue
                                decl_align_st = b_meta_st.elem_align_bytes or b_meta_st.elem_bytes
                                if (
                                    decl_align_st < 16
                                    and msl_tensor_type_re.match(b_meta_st.type_name)
                                    and req_align_st > decl_align_st
                                    and (lanes_st >= 2 or nbytes > b_meta_st.elem_bytes)
                                ):
                                    eff_guard_st = max(
                                        caller_guarded_align.get(b_meta_st.name, 0),
                                        local_guarded.get(b_meta_st.name, 0),
                                    )
                                    if eff_guard_st < req_align_st:
                                        overaligned_candidates.append({
                                            "buffer": b_meta_st.name,
                                            "op": "store",
                                            "addrspace": 1,
                                            "ir_type": stored_ty,
                                            "required_align": req_align_st,
                                            "declared_elem_bytes": decl_align_st,
                                        })
                            if in_loop:
                                prof.loop_global_stores += 1
                                prof.loop_store_bytes_per_iter += nbytes
                            else:
                                prof.outer_global_stores += 1
                        elif addr_sp == 3 and in_loop:
                            prof.loop_tg_stores += 1
                    continue

                if in_loop:
                    weight = 2 if effective_depth >= 2 else 1
                    if any(op in ins for op in ("fpext ", "fptrunc ", "@air.convert.f.")):
                        prof.loop_dtype_conversions += weight
                    elif any(op in ins for op in ("fadd ", "fsub ", "fmul ", "@air.fma", "@air.dot")):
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

                lhs_call = re.match(r"^%[A-Za-z0-9_$.]+\s*=\s*(.+)$", ins)
                call_rhs = lhs_call.group(1) if lhs_call else ins
                cm = _CALL_RE.match(call_rhs)
                if not cm:
                    continue
                callee = _unquote_ir_sym(cm.group(1))
                if (
                    callee not in func_blocks
                    or callee == chosen_fn
                    or callee.startswith(("air.", "llvm."))
                    or call_depth >= _MAX_HELPER_CALL_DEPTH
                    or callee in call_stack
                    or expansions_remaining[0] <= 0
                ):
                    continue
                expansions_remaining[0] -= 1
                callee_info = helper_cache.get(callee)
                if callee_info is None:
                    h_sig, h_body = func_blocks[callee]
                    callee_info = _analyze_ir_function(callee, h_sig, h_body, type_names)
                    helper_cache[callee] = callee_info
                first_visit = callee not in analyzed_helpers
                analyzed_helpers.add(callee)
                if first_visit and callee_info.natural_loops:
                    prof.num_loops += len(callee_info.natural_loops)
                if callee_info.uses_bf16:
                    prof.uses_bf16 = True
                prof.est_live_regs_32b = max(prof.est_live_regs_32b, callee_info.est_live_regs_32b)
                prof.private_alloca_bytes = max(prof.private_alloca_bytes, callee_info.private_alloca_bytes)
                prof.max_loop_depth = max(prof.max_loop_depth, effective_depth + callee_info.max_loop_depth)

                call_args = _split_top_level_commas(_extract_paren_contents(call_rhs, cm.end() - 1))
                child_init_stride: dict[str, int] = {}
                child_ptr_origin: dict[str, str] = {}
                child_ptr_origins_multi: dict[str, set[str]] = {}
                child_int_ptr_origins: dict[str, set[str]] = {}
                child_nan_checked_init: set[str] = set()
                child_base_buffers: set[str] = set()
                child_vec_pos: set[str] = set()
                for arg_i, arg_s in enumerate(call_args):
                    if arg_i >= len(callee_info.ir_param_names):
                        break
                    param_name = callee_info.ir_param_names[arg_i]
                    am = re.search(r"(%[A-Za-z0-9_$.]+)\s*$", arg_s)
                    if not am:
                        continue
                    arg_reg = am.group(1)
                    if arg_reg in fn_stride:
                        child_init_stride[param_name] = fn_stride[arg_reg]
                    if arg_reg in fn_ptr_origin:
                        child_ptr_origin[param_name] = fn_ptr_origin[arg_reg]
                    if arg_reg in fn_ptr_origins_multi:
                        child_ptr_origins_multi[param_name] = set(fn_ptr_origins_multi[arg_reg])
                    elif arg_reg in fn_ptr_origin:
                        child_ptr_origins_multi[param_name] = {fn_ptr_origin[arg_reg]}
                    if arg_reg in fn_int_ptr_origins:
                        child_int_ptr_origins[param_name] = set(fn_int_ptr_origins[arg_reg])
                    if arg_reg in fn_nan_checked:
                        child_nan_checked_init.add(param_name)
                    if arg_reg in fn_base_buffers and fn_stride.get(arg_reg, 0) == 0:
                        child_base_buffers.add(param_name)
                    if arg_reg in fn_vec_pos:
                        child_vec_pos.add(param_name)

                merged_caller_guarded = dict(caller_guarded_align)
                for b_g, al_g in local_guarded.items():
                    merged_caller_guarded[b_g] = max(merged_caller_guarded.get(b_g, 0), al_g)

                child_stride, child_origin = _compute_stride_state(
                    callee_info,
                    child_init_stride,
                    child_ptr_origin,
                    child_base_buffers,
                    child_vec_pos,
                    is_helper=True,
                    prof=prof,
                    caller_depth=effective_depth,
                )
                (
                    child_origins_multi,
                    child_int_origins,
                    child_block_guarded,
                    child_nan_checked,
                ) = _compute_forensics_state(
                    callee_info,
                    child_ptr_origins_multi,
                    child_int_ptr_origins,
                    child_nan_checked_init,
                )
                _fold_function_metrics(
                    callee_info,
                    child_stride,
                    child_origin,
                    child_origins_multi,
                    child_int_origins,
                    child_block_guarded,
                    merged_caller_guarded,
                    child_nan_checked,
                    child_base_buffers,
                    child_vec_pos,
                    effective_depth,
                    loop_ids,
                    call_depth + 1,
                    call_stack | {callee},
                )

    (
        kernel_ptr_origins_multi,
        kernel_int_ptr_origins,
        kernel_block_guarded,
        kernel_nan_checked,
    ) = _compute_forensics_state(
        kernel_info,
        {reg: {bname} for reg, bname in buffer_ssa_to_name.items()},
        {},
        set(),
    )

    _fold_function_metrics(
        kernel_info,
        kernel_stride,
        kernel_ptr_origin,
        kernel_ptr_origins_multi,
        kernel_int_ptr_origins,
        kernel_block_guarded,
        {},
        kernel_nan_checked,
        kernel_base_buffers,
        vec_thread_pos_regs,
        0,
        set(),
        0,
        frozenset({chosen_fn}),
    )

    seen_oa: set[tuple[Any, ...]] = set()
    for oa in overaligned_candidates:
        key_oa = (oa["buffer"], oa["op"], oa["addrspace"], oa["ir_type"], oa["required_align"], oa["declared_elem_bytes"])
        if key_oa not in seen_oa:
            seen_oa.add(key_oa)
            prof.unaligned_vec_accesses.append(oa)
    if nan_swallow_seen:
        prof.nan_swallow_ops = sorted(nan_swallow_seen)
    prof.field_evidence["unaligned_vec_accesses"] = "air_llvm_ir"
    prof.field_evidence["nan_swallow_ops"] = "air_llvm_ir"

    prof.called_helpers_analyzed = sorted(analyzed_helpers)
    prof.multi_pass_buffers = sorted(b for b, lset in buf_loops_touched.items() if len(lset) >= 2)
    prof.loop_load_details = [
        {"buffer": buf, "kind": kind, "load_bytes": nbytes, "type": lty, "count": cnt}
        for (buf, kind, nbytes, lty), cnt in sorted(
            loop_load_counts.items(),
            key=lambda kv: (kv[0][1] == "vec_coalesced", kv[0][2], -kv[1], kv[0][0]),
        )
    ]
    return prof


_MSL_SCALAR_BYTES = {
    "bool": 1, "char": 1, "uchar": 1, "int8_t": 1, "uint8_t": 1,
    "short": 2, "ushort": 2, "int16_t": 2, "uint16_t": 2, "half": 2, "float16_t": 2, "bfloat": 2, "bfloat16_t": 2,
    "int": 4, "uint": 4, "int32_t": 4, "uint32_t": 4, "float": 4,
    "long": 8, "ulong": 8, "int64_t": 8, "uint64_t": 8, "size_t": 8, "ptrdiff_t": 8, "double": 8,
}


def _msl_type_bytes_fallback(type_tok: str) -> int:
    packed = type_tok.startswith("packed_")
    t = type_tok[len("packed_"):] if packed else type_tok
    if t in _MSL_SCALAR_BYTES:
        return _MSL_SCALAR_BYTES[t]
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*?)(2|3|4|8|16)$", t)
    if not m or m.group(1) not in _MSL_SCALAR_BYTES:
        return 4
    sb = _MSL_SCALAR_BYTES[m.group(1)]
    lanes = int(m.group(2))
    if lanes == 3 and not packed:
        return sb * 4  # Metal non-packed vec3 aligns to 4 elements
    return sb * lanes


def _count_barriers_in_loops_fallback(code: str) -> int:
    from .msl_source import mask_noncode

    # Mask comments/strings before tracking loop brace scopes
    clean = mask_noncode(code)
    tokens = re.findall(r"\b(?:for|while)\b|\bthreadgroup_barrier\s*\(|[{}]", clean)
    depth = 0
    loop_depths: list[int] = []
    pending_loop = False
    in_loop_barriers = 0
    for tok in tokens:
        if tok in ("for", "while"):
            pending_loop = True
        elif tok == "{":
            depth += 1
            if pending_loop:
                loop_depths.append(depth)
                pending_loop = False
        elif tok == "}":
            while loop_depths and loop_depths[-1] == depth:
                loop_depths.pop()
            depth = max(0, depth - 1)
            pending_loop = False
        elif tok.startswith("threadgroup_barrier"):
            if loop_depths or pending_loop:
                in_loop_barriers += 1
    return in_loop_barriers


def analyze_msl_source_fallback(
    code: str, function_name: str | None = None, *,
    backend_tag: str = "static_msl_fallback", metal_std: str | None = None,
    compile_error: str | None = None,
) -> AIRKernelProfile:
    """Source-text hints only: never eligible to rank an uncompiled kernel."""
    from .msl_source import mask_noncode

    functions = re.findall(
        r"(?:\b(?:kernel|__kernel)|\[\[\s*kernel\s*\]\])\s+void\s+([A-Za-z_]\w*)\s*\(",
        mask_noncode(code),
    )
    selected = function_name or (functions[0] if len(functions) == 1 else "unknown")
    provenance = dict(getattr(backend_tag, "provenance", {}))
    prof = AIRKernelProfile(
        function_name=selected,
        compile_backend=str(backend_tag),
        metal_std=_detect_metal_std(code, metal_std),
        uses_bf16=("bfloat" in code),
    )
    prof.evidence_kind = "source_fallback"
    prof.compile_provenance = provenance or {
        "source_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "requested_metal_std": metal_std, "effective_metal_std": None,
        "compile_succeeded": False,
    }
    prof.specialization_identity = {
        "function_name": selected,
        "source_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "function_constants": "unresolved_unless_materialized_in_source",
    }
    prof.limitations = [
        "Compilation unavailable or failed; source hints cannot establish supported code or a tuning winner.",
        "All counts and resource values are textual heuristics, not compiler or measured GPU evidence.",
    ]
    if compile_error or provenance.get("error"):
        prof.limitations.append(str(compile_error or provenance["error"]))
    prof.field_evidence = {name: "source_text_heuristic" for name in (
        "num_loops", "max_loop_depth", "loop_vec_coalesced_loads", "max_vec_load_bytes",
        "loop_coalesced_bytes_per_iter", "loop_scalar_coalesced_loads",
        "loop_strided_or_gather_loads", "loop_gather_bytes_per_iter", "simd_collectives",
        "mma_ops", "barriers_total", "barriers_in_loop", "static_tg_bytes", "bank_conflict_arrays",
    )}
    prof.field_evidence["est_live_regs_32b"] = "unavailable"
    if selected not in functions:
        prof.limitations.append(f"Requested function {selected!r} is absent or cannot be resolved from source.")
        return prof
    if len(functions) != 1:
        prof.limitations.append("Multi-function source cannot be isolated reliably without compilation.")
        return prof
    clean = mask_noncode(code)
    fallback_fcs = extract_function_constants(code)
    if fallback_fcs:
        prof.unspecialized_fc = True
        prof.unresolved_function_constants = fallback_fcs
        prof.specialization_identity["function_constants"] = "unresolved"
        fc_labels = ", ".join(f"fc{fc['index']}:{fc['name']}" for fc in fallback_fcs[:8])
        prof.limitations.append(
            f"UNSPECIALIZED_FC: source declares unresolved [[function_constant]](s) ({fc_labels}); re-run with --fc."
        )
    prof.num_loops = len(re.findall(r"\b(?:for|while)\s*\(", clean))
    prof.max_loop_depth = min(2, prof.num_loops)
    vec_hits = len(re.findall(r"\b(?:float|half|bfloat|uint|int)[48]\b|\b(?:uchar16|ushort8|ulong2|ulong4)\b", clean))
    prof.loop_vec_coalesced_loads = vec_hits
    prof.max_vec_load_bytes = 16 if vec_hits else 4
    prof.loop_coalesced_bytes_per_iter = 16 * max(1, min(vec_hits, 4)) if vec_hits else 4
    if vec_hits == 0 and prof.num_loops > 0:
        prof.loop_scalar_coalesced_loads = max(1, prof.num_loops)
    if re.search(r"\b(?:uchar|char)\s*\*", clean) and vec_hits == 0:
        prof.loop_strided_or_gather_loads += 2
        prof.loop_gather_bytes_per_iter += 4
    prof.simd_collectives = len(re.findall(r"\bsimd_(?:sum|max|min|shuffle|shuffle_down|shuffle_xor|broadcast|prefix)\w*\b", clean))
    prof.mma_ops = len(re.findall(r"\bsimdgroup_(?:multiply_accumulate|matrix)\w*\b|\bcooperative_tensor\b|\bmatmul2d\b", clean))
    prof.barriers_total = len(re.findall(r"\bthreadgroup_barrier\s*\(", clean))
    prof.barriers_in_loop = _count_barriers_in_loops_fallback(clean)
    prof.est_live_regs_32b = 0
    prof.field_evidence["unaligned_vec_accesses"] = "source_text_heuristic"
    prof.field_evidence["nan_swallow_ops"] = "source_text_heuristic"
    for pm_fb in re.finditer(
        r"\b(?:(const)\s+)?(device|constant)\s+(?:const\s+)?([A-Za-z0-9_]+)\s*(?:const\s+)?\*\s*(?:const\s+)?([A-Za-z_]\w*)\s*\[\[\s*buffer\s*\(\s*\d+\s*\)\s*\]\]",
        clean,
    ):
        addr_fb, bty_fb, bname_fb = pm_fb.group(2), pm_fb.group(3), pm_fb.group(4)
        eb_fb = _msl_type_bytes_fallback(bty_fb) if not bty_fb.startswith("packed_") else _MSL_SCALAR_BYTES.get(
            re.sub(r"(?:2|3|4|8|16)$", "", bty_fb[len("packed_"):]), 4
        )
        if eb_fb >= 16:
            continue
        if re.search(rf"\buintptr_t\b[^;{{\n]*\b{re.escape(bname_fb)}\b", clean):
            continue
        cast_m = re.search(
            rf"(?:reinterpret_cast\s*<[^>]*\b(?<!packed_)((?:float|float16_t|half|bfloat|bfloat16_t|uint|int|ushort|short|ulong)[2348])\s*(?:const\s+)?\*\s*>\s*\(\s*&?\s*{re.escape(bname_fb)}\b"
            rf"|\(\s*(?:const\s+)?(?:device|constant)\s+(?:const\s+)?(?<!packed_)((?:float|float16_t|half|bfloat|bfloat16_t|uint|int|ushort|short|ulong)[2348])\s*(?:const\s+)?\*\s*\)\s*\(?\s*&?\s*{re.escape(bname_fb)}\b)",
            clean,
        )
        if cast_m:
            vec_ty_fb = cast_m.group(1) or cast_m.group(2)
            req_al_fb = min(16, _msl_type_bytes_fallback(vec_ty_fb))
            if req_al_fb > eb_fb:
                prof.unaligned_vec_accesses.append({
                    "buffer": bname_fb,
                    "op": "cast",
                    "addrspace": 1 if addr_fb == "device" else 2,
                    "ir_type": vec_ty_fb,
                    "required_align": req_al_fb,
                    "declared_elem_bytes": eb_fb,
                })
    has_fp_tokens = bool(re.search(r"\b(?:float|half|bfloat|float16_t|bfloat16_t|float[2348]|half[2348]|bfloat[2348])\b", clean))
    if has_fp_tokens and not re.search(r"\bisnan\s*\(", clean):
        swallow_fb: set[str] = set()
        for fn_tok, canon_tok in (("fmax", "fmax"), ("max", "fmax"), ("fmin", "fmin"), ("min", "fmin"), ("clamp", "clamp"), ("saturate", "saturate")):
            if re.search(rf"\b(?:metal::)?{fn_tok}\s*\(", clean) and not re.search(rf"numeric_limits[^;]*::\s*{fn_tok}\s*\(", clean):
                swallow_fb.add(canon_tok)
        prof.nan_swallow_ops = sorted(swallow_fb)
    for m in re.finditer(r"\bthreadgroup\s+(?:alignas\s*\(\s*\d+\s*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)((?:\s*\[\s*\d+\s*\])+)", clean):
        eb = _msl_type_bytes_fallback(m.group(1))
        name = m.group(2)
        dims = [int(d) for d in re.findall(r"\[\s*(\d+)\s*\]", m.group(3))]
        total_elems = 1
        for d in dims:
            total_elems *= d
        arr_bytes = total_elems * eb
        prof.static_tg_bytes += arr_bytes
        if len(dims) >= 2 and dims[-1] >= 16 and (dims[-1] * eb) % 64 == 0:
            dim_str = ", ".join(str(d) for d in dims)
            prof.bank_conflict_arrays.append(f"{name}[{dim_str}]")
            prof.bank_conflict_details.append({
                "array": f"{name}[{dim_str}]",
                "raw_name": name,
                "bytes": arr_bytes,
                "inner_dim": dims[-1],
                "bank_stride_bytes": dims[-1] * eb,
                "suggestion": f"pad inner dim {dims[-1]} -> {dims[-1] + max(1, 4 // max(1, eb))} or apply XOR lane swizzle",
            })
    for mc in re.finditer(
        r"\bconstant\s+(?:alignas\s*\([^)]*\)\s*)?(?:constexpr\s+)?(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)((?:\s*\[\s*(?:0x[0-9A-Fa-f]+|\d+)[uUlL]*\s*\])+)",
        clean,
    ):
        cname = mc.group(2)
        if len(re.findall(rf"\b{re.escape(cname)}\b", clean)) < 2:
            continue
        ceb = _msl_type_bytes_fallback(mc.group(1))
        cdims = [int(d, 0) for d in re.findall(r"\[\s*(0x[0-9A-Fa-f]+|\d+)[uUlL]*\s*\]", mc.group(3))]
        ctotal = 1
        for d in cdims:
            ctotal *= d
        cbytes = ctotal * ceb
        prof.static_const_lut_bytes += cbytes
        prof.const_lut_arrays.append({"name": cname, "dims": cdims, "elem_type": mc.group(1), "bytes": cbytes})
    prof.field_evidence["static_const_lut_bytes"] = "source_heuristic"
    prof.field_evidence["const_lut_arrays"] = "source_heuristic"
    return prof
