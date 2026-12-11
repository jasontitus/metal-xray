"""Bounded, local backend captures; replay correctness is not served performance."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

from .autotuner import _ProbeFailure, _run_owned, acquire_local_gpu_lock_if_needed

NATIVE = Path(__file__).resolve().parent / "native"
BACKENDS = ("mlx", "sushi-cooler")
MATH_MODES = ("safe", "relaxed", "fast")
TOLERANCE_DTYPES = {"bf16": 2, "f16": 2, "f32": 4}
DEFAULT_BYTES = 64 * 1024 * 1024
MAX_BUNDLE_BYTES = 2 * 1024 * 1024 * 1024
MAX_REPLAY_BYTES = 2 * 1024 * 1024 * 1024
MAX_JSON_BYTES = 16 * 1024 * 1024
CONSTANT_BYTES = {
    base + lane: width * (1 if lane == 0 else 2 if lane == 1 else 4)
    for base, width in ((3, 4), (16, 2), (29, 4), (33, 4), (37, 2),
                        (41, 2), (45, 1), (49, 1), (53, 1), (81, 8), (85, 8))
    for lane in range(4)
}


def _owned(command, **kwargs):
    try:
        return _run_owned(command, **kwargs)
    except _ProbeFailure as exc:
        if exc.result.get("error_kind") == "interrupt":
            raise KeyboardInterrupt() from exc
        raise ValueError(str(exc)) from exc


_DEFAULT_CAPTURE_OWNED = _owned
_DEFAULT_CAPTURE_RUN_OWNED = _run_owned
# xcrun follows `xcode-select -s` through this link, which no environment variable reflects.
XCODE_SELECT_LINK = Path("/var/db/xcode_select_link")
_CAPTURE_TOOLCHAIN_CACHE: dict[tuple[str | None, ...], tuple[tuple, str, str, str]] = {}


def clear_capture_caches() -> None:
    """Clear in-process capture toolchain memoization cache."""
    _CAPTURE_TOOLCHAIN_CACHE.clear()


def _integer(value, name, low=0, high=2**63 - 1):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError(name + " must be nonempty text without NUL")
    return value


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(name + " must be an object")
    return value


def _array(value, name, maximum=32768):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(name + " must be a bounded array")
    return value


def _json(path):
    path = Path(path)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds capture metadata budget")
    return _parse_json(path.read_text(encoding="utf-8"))


def _parse_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("nonfinite JSON: " + value)

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):  # e.g. 1e999 overflows to inf
            nonfinite(value)
        return number
    return json.loads(text, object_pairs_hook=unique, parse_constant=nonfinite, parse_float=finite_float)


def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    Path(path).chmod(0o600)


def _sha(path, *, deadline=None):
    with Path(path).open("rb") as stream:
        return _sha_stream(stream, deadline=deadline)


def _sha_stream(stream, *, deadline=None):
    digest = hashlib.sha256()
    while True:
        if deadline is not None:
            _remaining(deadline)
        block = stream.read(1024 * 1024)
        if not block:
            break
        digest.update(block)
    if deadline is not None:
        _remaining(deadline)
    return digest.hexdigest()


def _contained(root, raw):
    name = Path(_text(raw, "artifact path"))
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError("artifact path must remain inside its bundle")
    path = root
    for part in name.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("artifact symlinks are unsupported")
    if not path.is_file():
        raise ValueError("artifact is not a regular file: " + raw)
    return path


def _hex(value, name, limit=4096):
    if not isinstance(value, str) or len(value) % 2 or len(value) > 2 * limit or not re.fullmatch(r"[0-9a-fA-F]*", value):
        raise ValueError(name + " must be bounded hexadecimal bytes")
    return len(value) // 2



def validate_math_mode(math_mode, capture=None):
    if math_mode is None:
        return None
    if type(math_mode) is not str or math_mode not in MATH_MODES:
        raise ValueError("math_mode must be one of 'safe', 'relaxed', 'fast'")
    if capture is not None:
        libraries = capture.get("libraries", [])
        if any(lib.get("kind") == "metallib" for lib in libraries):
            raise ValueError("compile_options math_mode override is unsupported for metallib captures")
        if not any(lib.get("kind") == "source" for lib in libraries):
            raise ValueError("compile_options math_mode override requires at least one source library")
    return math_mode


def math_mode_overridden(capture, math_mode) -> bool:
    if math_mode is None:
        return False
    return any(lib.get("math_mode") != math_mode for lib in capture.get("libraries", [])
               if lib.get("kind") == "source")


def verify_effective_compile_options(raw, requested_math_mode):
    eff = raw.get("effective_compile_options")
    if requested_math_mode is not None:
        if not isinstance(eff, dict) or eff.get("math_mode") != requested_math_mode:
            raise ValueError("native replay effective_compile_options math_mode mismatch")
        if "libraries" in eff:
            libs = eff["libraries"]
            if (not isinstance(libs, dict) or not libs or
                    any(not isinstance(row, dict) or row.get("math_mode") != requested_math_mode
                        for row in libs.values())):
                raise ValueError("native replay per-library effective_compile_options math_mode mismatch")
    return eff


def normalize_tolerance(tolerance, capture=None):
    if tolerance is None:
        return None
    tol = _object(tolerance, "tolerance")
    if set(tol) != {"buffers"}:
        raise ValueError("tolerance must contain only 'buffers'")
    raw_buffers = _object(tol["buffers"], "tolerance.buffers")
    if not raw_buffers:
        raise ValueError("tolerance.buffers must be non-empty")
    capture_buffers = {b["id"]: b for b in capture["buffers"]} if capture is not None else None
    normalized = {}
    for buf_id, raw_spec in raw_buffers.items():
        _text(buf_id, "tolerance buffer id")
        if capture_buffers is not None and buf_id not in capture_buffers:
            raise ValueError(f"tolerance buffer '{buf_id}' does not exist in capture")
        spec = _object(raw_spec, f"tolerance.buffers[{buf_id}]")
        if set(spec) - {"dtype", "atol", "rtol", "max_ulp"} or "dtype" not in spec:
            raise ValueError("invalid tolerance buffer spec fields")
        dtype = spec["dtype"]
        if type(dtype) is not str or dtype not in TOLERANCE_DTYPES:
            raise ValueError("tolerance dtype must be one of 'bf16', 'f16', 'f32'")
        elem_size = TOLERANCE_DTYPES[dtype]
        if capture_buffers is not None and capture_buffers[buf_id]["size_bytes"] % elem_size != 0:
            raise ValueError(f"tolerance buffer '{buf_id}' size is not divisible by {dtype} element size ({elem_size})")
        raw_atol = spec.get("atol", 0.0)
        if type(raw_atol) not in (int, float) or not math.isfinite(raw_atol) or not (0.0 <= float(raw_atol) <= 1.0):
            raise ValueError("tolerance atol must be a finite number in [0.0, 1.0]")
        atol = float(raw_atol)
        raw_rtol = spec.get("rtol", 0.0)
        if type(raw_rtol) not in (int, float) or not math.isfinite(raw_rtol) or not (0.0 <= float(raw_rtol) <= 1.0):
            raise ValueError("tolerance rtol must be a finite number in [0.0, 1.0]")
        rtol = float(raw_rtol)
        raw_ulp = spec.get("max_ulp")
        max_ulp = _integer(raw_ulp, "tolerance max_ulp", 0, 16) if raw_ulp is not None else None
        if not (atol > 0.0 or rtol > 0.0 or max_ulp is not None):
            raise ValueError("tolerance buffer spec must specify atol > 0, rtol > 0, or max_ulp")
        entry = {"dtype": dtype, "atol": atol, "rtol": rtol}
        if max_ulp is not None:
            entry["max_ulp"] = max_ulp
        normalized[buf_id] = entry
    return {"buffers": normalized}


def verify_tolerance_contract(raw, expected_tolerance):
    expected_mode = "typed_tolerance" if expected_tolerance is not None else "byte_exact"
    actual_mode = raw.get("correctness_mode")
    if actual_mode != expected_mode:
        raise ValueError(f"native replay correctness_mode mismatch: expected {expected_mode!r}, got {actual_mode!r}")
    actual_tol = raw.get("tolerance")
    if expected_tolerance is None:
        if actual_tol is not None:
            raise ValueError("native replay returned tolerance metadata for byte_exact request")
        return expected_mode, None
    if not isinstance(actual_tol, dict):
        raise ValueError("native replay missing tolerance metadata for typed_tolerance request")
    normalized_actual = normalize_tolerance(actual_tol)
    if normalized_actual != expected_tolerance:
        raise ValueError("native replay tolerance metadata mismatch")
    return expected_mode, normalized_actual


def validate_observed_error(value) -> dict:
    obj = _object(value, "observed_error")
    if set(obj) != {"max_abs_err", "max_rel_err", "max_ulp_err", "elements_differing"}:
        raise ValueError("invalid observed_error fields")
    for key in ("max_abs_err", "max_rel_err"):
        v = obj[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f"invalid observed_error.{key}")
    for key in ("max_ulp_err", "elements_differing"):
        _integer(obj[key], f"observed_error.{key}", 0, 2**64 - 1)
    return {
        "max_abs_err": float(obj["max_abs_err"]),
        "max_rel_err": float(obj["max_rel_err"]),
        "max_ulp_err": int(obj["max_ulp_err"]),
        "elements_differing": int(obj["elements_differing"]),
    }


def merge_observed_error(records) -> dict:
    merged = {"max_abs_err": 0.0, "max_rel_err": 0.0, "max_ulp_err": 0, "elements_differing": 0}
    for item in records:
        obs = validate_observed_error(item)
        if obs["max_abs_err"] > merged["max_abs_err"]:
            merged["max_abs_err"] = obs["max_abs_err"]
        if obs["max_rel_err"] > merged["max_rel_err"]:
            merged["max_rel_err"] = obs["max_rel_err"]
        if obs["max_ulp_err"] > merged["max_ulp_err"]:
            merged["max_ulp_err"] = obs["max_ulp_err"]
        merged["elements_differing"] += obs["elements_differing"]
    return merged

def validate_capture(bundle, *, max_bytes=MAX_BUNDLE_BYTES, deadline=None) -> dict:
    """Validate complete replay semantics and every immutable artifact before execution."""
    return _validate_capture(bundle, max_bytes=max_bytes, deadline=deadline)[0]


def _validate_capture(bundle, *, max_bytes=MAX_BUNDLE_BYTES, deadline=None) -> tuple[dict, Path, str]:
    """Return the capture, its resolved manifest path and the SHA-256 of the exact bytes validated."""
    if deadline is not None:
        _remaining(deadline)
    _integer(max_bytes, "max_bytes", 1, MAX_BUNDLE_BYTES)
    path = Path(bundle)
    if path.is_dir():
        path = path / "capture.json"
    if path.is_symlink():
        raise ValueError("capture manifest symlinks are unsupported")
    path = path.resolve(strict=True)
    root = path.parent
    with path.open("rb") as stream:
        data = stream.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds capture metadata budget")
    manifest_sha256 = hashlib.sha256(data).hexdigest()
    capture = _object(_parse_json(data.decode("utf-8")), "capture")
    if type(capture.get("version")) is not int or capture["version"] != 1 or capture.get("kind") != "metal_dispatch_capture":
        raise ValueError("unsupported capture format")
    if capture.get("complete") is not True or capture.get("backend") not in BACKENDS:
        raise ValueError("incomplete capture or unsupported backend")
    scope = _object(capture.get("scope"), "scope")
    if scope.get("instrumented") is not True or scope.get("scheduling") != "serialized_single_encoder":
        raise ValueError("unsupported capture scheduling contract")
    if "request" in scope:
        request = _object(scope["request"], "request attribution")
        if request.get("attribution") == "verified":
            _text(request.get("id"), "attributed request id")
        elif request.get("attribution") != "unattributed":
            raise ValueError("unknown request attribution")
    oracle = scope.get("oracle", "final-window")
    if oracle not in ("final-window", "per-step-known-allocations"):
        raise ValueError("unsupported capture oracle")
    device = _object(capture.get("device"), "device")
    _text(device.get("name"), "device name")
    _integer(device.get("registry_id"), "device registry identity", 1, 2**64 - 1)
    used_bytes = 0
    artifacts = {}

    def artifact(ref):
        nonlocal used_bytes
        ref = _object(ref, "artifact")
        file = _contained(root, ref.get("path"))
        size = _integer(ref.get("size_bytes"), "artifact size", 0, max_bytes)
        digest = ref.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid artifact hash")
        previous = artifacts.get(str(file))
        identity = (size, digest)
        if previous is not None and previous != identity:
            raise ValueError("conflicting artifact identities")
        used_bytes += size
        if used_bytes > max_bytes:
            raise ValueError("capture exceeds snapshot/provenance byte budget")
        if previous is None:
            if file.stat().st_size != size or _sha(file, deadline=deadline) != digest:
                raise ValueError("capture artifact changed: " + ref["path"])
            artifacts[str(file)] = identity
        return size

    def indexed(name, maximum):
        rows = _array(capture.get(name), name, maximum)
        result = {}
        for row in rows:
            row = _object(row, name + " entry")
            ident = _text(row.get("id"), name + " id")
            if ident in result:
                raise ValueError("duplicate " + name + " id")
            result[ident] = row
        if not result:
            raise ValueError("empty " + name)
        return result

    libraries = indexed("libraries", 1024)
    resident_bytes = 0
    for library in libraries.values():
        if library.get("kind") not in ("source", "metallib"):
            raise ValueError("unsupported library kind")
        library_bytes = artifact(library.get("artifact"))
        if not library_bytes:
            raise ValueError("empty executable artifact")
        resident_bytes += library_bytes
        if library["kind"] == "source":
            _integer(library.get("language_version"), "Metal language version", 1)
            if library.get("math_mode") not in ("safe", "relaxed", "fast"):
                raise ValueError("unknown Metal math mode")
    pipelines = indexed("pipelines", 1024)
    for pipeline in pipelines.values():
        library_id = _text(pipeline.get("library"), "pipeline library")
        if library_id not in libraries or pipeline.get("unsupported"):
            raise ValueError("unresolved or unsupported pipeline")
        _text(pipeline.get("function"), "pipeline function")
        seen = set()
        for constant in _array(pipeline.get("constants"), "function constants", 4096):
            constant = _object(constant, "function constant")
            index = _integer(constant.get("index"), "constant index", 0, 65535)
            if index in seen:
                raise ValueError("duplicate function constant")
            seen.add(index)
            kind = _integer(constant.get("type"), "Metal constant type", 1, 65535)
            size = _hex(constant.get("hex"), "function constant", 256)
            if kind not in CONSTANT_BYTES or size != CONSTANT_BYTES[kind]:
                raise ValueError("unsupported function constant type or byte width")
    buffers = indexed("buffers", 32768)
    for buffer in buffers.values():
        size = _integer(buffer.get("size_bytes"), "buffer size", 1, max_bytes)
        resident_bytes += 3 * size
        if resident_bytes > MAX_REPLAY_BYTES:
            raise ValueError("capture exceeds replay residency byte budget")
        if artifact(buffer.get("initial")) != size or artifact(buffer.get("expected")) != size:
            raise ValueError("allocation snapshot extent mismatch")
    steps = _array(capture.get("steps"), "steps", 1024)
    if not steps or _integer(scope.get("dispatches"), "dispatch count", 1, 1024) != len(steps):
        raise ValueError("incomplete dispatch window")
    for step in steps:
        step = _object(step, "step")
        if set(step) - {"pipeline", "kind", "grid", "threads", "bindings", "threadgroup_memory"}:
            raise ValueError("unrecognized dispatch semantics")
        pipeline_id = _text(step.get("pipeline"), "dispatch pipeline")
        if pipeline_id not in pipelines or step.get("kind") not in ("threads", "threadgroups"):
            raise ValueError("unsupported dispatch or unknown pipeline")
        for name in ("grid", "threads"):
            dimensions = _array(step.get(name), name, 3)
            if len(dimensions) != 3:
                raise ValueError(name + " requires three dimensions")
            for value in dimensions:
                _integer(value, name + " dimension", 1, 2**32 - 1)
        slots = set()
        for binding in _array(step.get("bindings"), "bindings", 31):
            binding = _object(binding, "binding")
            index = _integer(binding.get("index"), "binding index", 0, 30)
            if index in slots:
                raise ValueError("duplicate binding index")
            slots.add(index)
            if set(binding) == {"index", "buffer", "offset"}:
                buffer_id = _text(binding["buffer"], "backing allocation")
                if buffer_id not in buffers:
                    raise ValueError("unknown backing allocation")
                _integer(binding["offset"], "binding offset", 0, buffers[binding["buffer"]]["size_bytes"] - 1)
            elif set(binding) == {"index", "hex"}:
                if not _hex(binding["hex"], "inline bytes"):
                    raise ValueError("empty inline binding")
            else:
                raise ValueError("unsupported binding semantics")
        indices = set()
        for memory in _array(step.get("threadgroup_memory"), "threadgroup memory", 32):
            memory = _object(memory, "threadgroup memory")
            if set(memory) != {"index", "length"}:
                raise ValueError("unsupported threadgroup memory semantics")
            index = _integer(memory["index"], "threadgroup memory index", 0, 30)
            length = _integer(memory["length"], "threadgroup memory length", 0, 1024 * 1024)
            if length % 16:
                raise ValueError("threadgroup memory must be 16-byte aligned")
            if index in indices:
                raise ValueError("duplicate threadgroup memory index")
            indices.add(index)
    checkpoints = capture.get("checkpoints", [])
    if not isinstance(checkpoints, list):
        raise ValueError("checkpoints must be an array")
    if oracle == "final-window":
        if checkpoints:
            raise ValueError("final-window oracle cannot declare checkpoints")
    else:
        checkpoints = _array(checkpoints, "checkpoints", len(steps))
        if len(checkpoints) != len(steps):
            raise ValueError("per-step oracle requires every checkpoint")
        known = set()
        for index, (step, checkpoint) in enumerate(zip(steps, checkpoints)):
            known.update(binding["buffer"] for binding in step["bindings"] if "buffer" in binding)
            checkpoint = _object(checkpoint, "checkpoint")
            if type(checkpoint.get("step")) is not int or checkpoint["step"] != index:
                raise ValueError("checkpoints must follow dispatch order")
            seen = set()
            for row in _array(checkpoint.get("buffers"), "checkpoint buffers"):
                row = _object(row, "checkpoint buffer")
                ident = _text(row.get("buffer"), "checkpoint allocation")
                if ident not in known or ident in seen:
                    raise ValueError("unknown or duplicate checkpoint allocation")
                seen.add(ident)
                if index == len(steps) - 1:
                    if row.get("expected") != buffers[ident]["expected"]:
                        raise ValueError("final checkpoint must reference final oracle")
                else:
                    size = artifact(row.get("expected"))
                    if size != buffers[ident]["size_bytes"]:
                        raise ValueError("checkpoint extent mismatch")
                    resident_bytes += size
                    if resident_bytes > MAX_REPLAY_BYTES:
                        raise ValueError("checkpoints exceed replay residency byte budget")
            if seen != known:
                raise ValueError("incomplete checkpoint allocation coverage")
        if known != set(buffers):
            raise ValueError("final checkpoint must cover every declared allocation")
    for limitation in _array(capture.get("limitations"), "limitations", 1024):
        _text(limitation, "limitation")
    return capture, path, manifest_sha256


def _deadline(timeout):
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    return time.monotonic() + timeout


def _remaining(deadline, limit=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("capture operation exceeded its total deadline")
    return remaining if limit is None else min(remaining, limit)


def _stat_signature(path) -> tuple[int, int, int, int, int]:
    st = Path(path).stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _xcode_selection() -> str | None:
    # Absent on Linux and on Macs that never ran `xcode-select -s`. realpath also
    # follows a retargeted Xcode.app alias behind an unchanged selection link.
    return os.path.realpath(XCODE_SELECT_LINK) if os.path.lexists(XCODE_SELECT_LINK) else None


def _toolchain_signature(compiler, sdk):
    """Raises OSError when the compiler or SDK no longer exists."""
    return (_xcode_selection(), _stat_signature(compiler), _stat_signature(sdk))


def _resolve_capture_toolchain(deadline) -> tuple[str, str, str]:
    can_cache = _owned is _DEFAULT_CAPTURE_OWNED and _run_owned is _DEFAULT_CAPTURE_RUN_OWNED
    env_key = (
        os.environ.get("DEVELOPER_DIR"),
        os.environ.get("SDKROOT"),
        os.environ.get("TOOLCHAINS"),
        os.environ.get("PATH"),
    )
    if can_cache and env_key in _CAPTURE_TOOLCHAIN_CACHE:
        expected_sig, cached_comp, cached_sdk, cached_ver = _CAPTURE_TOOLCHAIN_CACHE[env_key]
        try:
            if _toolchain_signature(cached_comp, cached_sdk) == expected_sig:
                return cached_comp, cached_sdk, cached_ver
        except OSError:
            pass
        _CAPTURE_TOOLCHAIN_CACHE.pop(env_key, None)
    # Sample the selection before xcrun runs so a concurrent switch can only
    # cause a later miss, never pin a stale answer under the new selection.
    selection = _xcode_selection()
    compiler = _owned(["xcrun", "--find", "clang++"], timeout=_remaining(deadline, 5)).stdout.strip()
    sdk = _owned(["xcrun", "--sdk", "macosx", "--show-sdk-path"], timeout=_remaining(deadline, 5)).stdout.strip()
    version = _owned([compiler, "--version"], timeout=_remaining(deadline, 5)).stdout
    if can_cache:
        try:
            sig = (selection, _stat_signature(compiler), _stat_signature(sdk))
            _CAPTURE_TOOLCHAIN_CACHE[env_key] = (sig, compiler, sdk, version)
        except OSError:
            pass
    return compiler, sdk, version


def build_capture_tools(cache_dir=None, *, timeout=255) -> dict:
    """Build immutable source/compiler/SDK-keyed tools, verifying cached binaries."""
    deadline = _deadline(timeout)
    if sys.platform != "darwin":
        raise ValueError("Metal capture requires macOS")
    sources = {name: (NATIVE / name).read_bytes() for name in
               ("capture_runtime.mm", "capture_replay.mm", "capture_hook.h")}
    compiler, sdk, version = _resolve_capture_toolchain(deadline)
    flags = ["-std=c++17", "-O2", "-fobjc-arc", "-isysroot", sdk,
             "-framework", "Foundation", "-framework", "Metal"]
    identity = {"sources": {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()},
                "compiler": compiler, "compiler_version": version, "sdk": sdk, "flags": flags}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = Path(cache_dir) if cache_dir is not None else Path(os.environ.get(
        "METAL_XRAY_CACHE_DIR", str(Path.home() / ".cache" / "metal_xray"))) / "capture"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / key
    names = {"runtime": "libmetal_xray_capture.dylib", "replay": "metal_xray_capture_replay"}
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix="build-", dir=cache) as temporary:
            stage = Path(temporary) / "published"
            stage.mkdir(mode=0o700)
            for name, data in sources.items():
                (stage / name).write_bytes(data)
            for kind, source in (("runtime", "capture_runtime.mm"), ("replay", "capture_replay.mm")):
                command = [compiler, *flags, *(["-dynamiclib"] if kind == "runtime" else []),
                           str(stage / source), "-o", str(stage / names[kind])]
                _owned(command, timeout=_remaining(deadline, 120))
            receipt = {"identity": identity, "binaries": {name: _sha(stage / name, deadline=deadline) for name in names.values()}}
            _save(stage / "receipt.json", receipt)
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    receipt = _json(target / "receipt.json")
    if receipt.get("identity") != identity or any(
        _sha(target / name, deadline=deadline) != receipt.get("binaries", {}).get(name) for name in names.values()
    ):
        raise ValueError("capture tool cache integrity failure")
    _remaining(deadline)
    return {kind: target / name for kind, name in names.items()}


def prepare_capture(backend, source_root, output, *, engine=None) -> dict:
    """Produce a source overlay for an isolated diagnostic build; never edit the engine."""
    if backend not in BACKENDS:
        raise ValueError("unsupported capture backend")
    if engine is not None and (engine != "mlx-serve" or backend != "mlx"):
        raise ValueError("engine overlay supports only mlx-serve with the mlx backend")
    root = Path(source_root).resolve(strict=True)
    output = Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError("capture overlay must be outside the engine source tree")
    if output.exists():
        raise ValueError("capture overlay must be a new directory")
    producer = "mlx_serve" if engine == "mlx-serve" else "mlx" if backend == "mlx" else "cooler"
    module = importlib.import_module(".capture_" + producer, __package__)
    hook = output / "capture_hook.h"
    files = module.instrumentation(root, str(hook))
    if not isinstance(files, dict) or not files:
        raise ValueError("producer returned no instrumentation")
    originals = {}
    for name, text in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or not isinstance(text, str):
            raise ValueError("invalid producer overlay path/content")
        original = root / relative
        originals[name] = _sha(original) if original.is_file() else None
    output.mkdir(mode=0o700, parents=True)
    hook.write_bytes((NATIVE / "capture_hook.h").read_bytes())
    transformed = {}
    for name, text in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        transformed[name] = _sha(path)
    report = {"ok": True, "version": 1, "backend": backend, "source_root": str(root),
              "output": str(output), "originals": originals, "transformed": transformed,
              "hook_sha256": _sha(hook), "scope": "source overlay for an isolated instrumented build"}
    if engine is not None:
        report["engine"] = engine
    _save(output / "instrumentation.json", report)
    return report


def capture_environment(runtime, directory, *, backend, match="", dispatches=1,
                        max_bytes=DEFAULT_BYTES, arm_file=None, request_id=None,
                        checkpoints=False, phase=None) -> dict:
    if backend not in BACKENDS or not isinstance(match, str) or "\0" in match:
        raise ValueError("unsupported capture backend or pipeline selector")
    _integer(dispatches, "dispatches", 1, 1024)
    _integer(max_bytes, "max_bytes", 1, MAX_BUNDLE_BYTES)
    if type(checkpoints) is not bool:
        raise ValueError("checkpoints must be boolean")
    if phase is not None and phase not in ("prefill", "decode"):
        raise ValueError("capture phase must be prefill or decode")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("METAL_XRAY_CAPTURE_")}
    environment.update(METAL_XRAY_CAPTURE_LIBRARY=str(Path(runtime).resolve(strict=True)),
                       METAL_XRAY_CAPTURE_DIR=str(Path(directory).absolute()),
                       METAL_XRAY_CAPTURE_MATCH=match, METAL_XRAY_CAPTURE_DISPATCHES=str(dispatches),
                       METAL_XRAY_CAPTURE_MAX_BYTES=str(max_bytes))
    if arm_file is not None:
        environment["METAL_XRAY_CAPTURE_ARM_FILE"] = str(Path(arm_file).absolute())
    if request_id is not None:
        environment["METAL_XRAY_CAPTURE_REQUEST_ID"] = _text(request_id, "request id")
    if checkpoints:
        environment["METAL_XRAY_CAPTURE_CHECKPOINTS"] = "per-step"
    if phase is not None:
        environment["METAL_XRAY_CAPTURE_PHASE"] = phase
    return environment


def _command(argv, cwd=None, *, environment=None):
    if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or "\0" in arg for arg in argv):
        raise ValueError("workload command must be a nonempty argv array")
    directory = Path(cwd or Path.cwd()).resolve(strict=True)
    executable = Path(argv[0])
    if "/" in argv[0]:
        executable = Path(os.path.abspath(directory / executable))
    else:
        effective = os.environ if environment is None else environment
        search = os.pathsep.join(str(directory / component) for component in
                                 effective.get("PATH", os.defpath).split(os.pathsep))
        found = shutil.which(argv[0], path=search)
        if found is None:
            raise ValueError("workload executable not found")
        executable = Path(os.path.abspath(found))
    executable.resolve(strict=True)
    return [str(executable), *argv[1:]], directory, _sha(executable)


def capture_command(argv, output, *, backend, match="", dispatches=1,
                    max_bytes=DEFAULT_BYTES, timeout=30, cwd=None, checkpoints=False, phase=None) -> dict:
    """Run one owned finite diagnostic workload; zero captures and partial failures reject."""
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    command, directory, executable_hash = _command(argv, cwd)
    tools = build_capture_tools()
    output = Path(output).absolute()
    environment = capture_environment(tools["runtime"], output / "capture", backend=backend,
                                      match=match, dispatches=dispatches, max_bytes=max_bytes,
                                      checkpoints=checkpoints, phase=phase)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {"ok": False, "backend": backend, "command": command, "cwd": str(directory),
              "executable_sha256": executable_hash, "scope": "instrumented capture, not timing"}
    # Process ownership and cancellation are shared with the native runner, while
    # stdout/stderr go to files so an engine cannot exhaust the parent's memory.
    from .engine_adapter import owned_process, wait_process
    try:
        with owned_process(command, directory, environment, output) as process:
            wait_process(process, timeout)
            report["returncode"] = process.returncode
            if process.returncode:
                raise ValueError("capture workload failed; see stderr.log")
        if _sha(command[0]) != executable_hash:
            raise ValueError("workload executable changed during capture")
        capture = validate_capture(output / "capture", max_bytes=max_bytes)
        if capture["backend"] != backend:
            raise ValueError("actual capture backend differs from requested backend")
        attribution = capture["scope"].get("request", {})
        if phase is not None and (attribution.get("attribution") != "verified" or attribution.get("phase") != phase):
            raise ValueError("capture does not prove the requested inference phase")
        report.update(ok=True, bundle=str(output / "capture" / "capture.json"),
                      dispatches=len(capture["steps"]))
    except (OSError, ValueError, TimeoutError) as exc:
        report["error"] = str(exc)
    except KeyboardInterrupt:
        report["error"] = "capture interrupted"
        _save(output / "run.json", report)
        raise
    _save(output / "run.json", report)
    return report


def replay_capture(bundle, *, candidate_source=None, candidate_manifest=None, pipeline=None,
                   repeats=1, timeout=60, math_mode=None, tolerance=None) -> dict:
    deadline = _deadline(timeout)
    validate_math_mode(math_mode)
    normalize_tolerance(tolerance)
    capture, path, manifest_sha256 = _validate_capture(bundle)
    math_mode = validate_math_mode(math_mode, capture)
    normalized_tolerance = normalize_tolerance(tolerance, capture)
    _integer(repeats, "repeats", 1, 100)
    # The native runner refuses any manifest other than the bytes validated here.
    request = {"bundle": str(path), "bundle_sha256": manifest_sha256, "repeats": repeats}
    if math_mode is not None:
        request["compile_options"] = {"math_mode": math_mode}
    if normalized_tolerance is not None:
        request["tolerance"] = normalized_tolerance
    if candidate_source is not None and candidate_manifest is not None:
        raise ValueError("choose candidate source or prepared candidate manifest")
    has_candidate = candidate_source is not None or candidate_manifest is not None
    if has_candidate != (pipeline is not None):
        raise ValueError("candidate and pipeline must be specified together")
    if has_candidate:
        selected = next((p for p in capture["pipelines"] if p["id"] == pipeline), None)
        if selected is None:
            raise ValueError("unknown candidate pipeline")
        if not any(step["pipeline"] == pipeline for step in capture["steps"]):
            raise ValueError("candidate pipeline is not dispatched")
        library = next(l for l in capture["libraries"] if l["id"] == selected["library"])
        if candidate_manifest is not None:
            from .capture_provenance import verify_candidate
            candidate = verify_candidate(candidate_manifest, timeout=_remaining(deadline))
            metadata = candidate["metadata"]
            if (library["kind"] != "metallib" or metadata["baseline_sha256"] != library["artifact"]["sha256"]
                    or metadata["entrypoint"] != selected["function"]
                    or sorted(metadata["constants"], key=lambda c: c["index"]) != sorted(selected["constants"], key=lambda c: c["index"])):
                raise ValueError("candidate provenance does not match captured pipeline")
            request["candidate"] = {**candidate, "pipeline": pipeline}
        else:
            if library["kind"] != "source":
                raise ValueError("source replacement of a metallib pipeline requires explicit compilation provenance")
            source = Path(candidate_source).resolve(strict=True)
            request["candidate"] = {"pipeline": pipeline, "source": str(source), "sha256": _sha(source)}
    tools = build_capture_tools(timeout=_remaining(deadline))
    try:
        with acquire_local_gpu_lock_if_needed("capture-replay", max_min=2, deadline=deadline):
            result = _owned([str(tools["replay"])], input=json.dumps(request), timeout=_remaining(deadline))
            _remaining(deadline)
        report = json.loads(result.stdout)
        if not isinstance(report, dict):
            raise ValueError("invalid native replay report")
    except (ValueError, TimeoutError, _ProbeFailure) as exc:
        if isinstance(exc, _ProbeFailure) and exc.result.get("error_kind") == "interrupt":
            raise KeyboardInterrupt() from exc
        return {"ok": False, "correctness_eligible": False, "error": "native replay failed: " + str(exc)}
    if report.get("ok") is True or report.get("correctness_eligible") is True:
        verify_tolerance_contract(report, normalized_tolerance)
        verify_effective_compile_options(report, math_mode)
        if "observed_error" in report:
            report["observed_error"] = validate_observed_error(report["observed_error"])
    report["accepted_optimization"] = False
    limitations = report.get("limitations")
    if isinstance(limitations, list):
        limitations = list(limitations)
        if math_mode_overridden(capture, math_mode):
            limitations.append(
                f"Compile math_mode overridden to '{math_mode}' (differs from captured mode); applied symmetrically to baseline and candidate."
            )
        if normalized_tolerance is not None:
            limitations.append("Typed numeric tolerance applied to declared output buffers; not byte-exact.")
        report["limitations"] = limitations
    report["scope"] = (
        "isolated typed-tolerance replay correctness; not byte-exact or served performance"
        if normalized_tolerance is not None
        else "isolated exact replay correctness; not served performance"
    )
    return report
