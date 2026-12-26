"""Probe-and-pick: choose among bit-identical kernel variants on the machine that runs them.

A register-pressure or occupancy change is a 3x win on one Apple GPU generation and a 15-30%
loss on the next (see `docs/adapter-workflow.md` section 6.5), and the difference is a property
of the compiled register count, not of the source text. The decision therefore cannot live in
the kernel: build every variant, prove they agree bit for bit, time them on this device, cache
the winner, and let the engine read the cache at warmup.

A spec is a mapping (or a JSON file holding one):

    {
      "id": "sushi_hc_read_d8.rows8",
      "source": "d8.metal",                  # or "source_file": "d8.metal"
      "variants": [{"label": "unrolled", "function_name": "base"},
                   {"label": "no-unroll", "function_name": "opt"}],
      "grid": [1, 256, 1], "threads": [128, 1, 1],
      "buffers": [{"binding_index": 0, "size_bytes": 114688, "init": "bf16_rand", "writable": false}, ...],
      "check_buffer_index": 5, "check_elements": 2048, "check_dtype": "bf16",
      "atol": 0.0, "rtol": 0.0
    }

`pick` refuses a variant that is not bit-identical to the first one, so a pick can never trade
correctness for speed. `read_pick` is the engine-side half: it returns the cached winner or
`None` (never a guess), so an engine falls back to its shipped default until a pick is recorded.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
import statistics
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from . import autotuner as _autotuner
from .autotuner import (check_remote_worker_status, local_worker_hygiene, run_probe_local, run_probe_on_remote_mac,
                        settled_worker_status)

_ORIG_AUTOTUNER_PROBE_LOCAL = _autotuner.run_probe_local
_ORIG_AUTOTUNER_PROBE_REMOTE = _autotuner.run_probe_on_remote_mac

CACHE_ENV = "METAL_XRAY_PICK_CACHE"
DEFAULT_CACHE = "~/.metal-xray/pick.json"
FAMILIES = ("apple7", "apple8", "apple9", "apple10")
DEFAULT_METAL_STD = "metal3.2"

_DEFAULT_RUN_PROBE_LOCAL = run_probe_local
_DEFAULT_RUN_PROBE_REMOTE = run_probe_on_remote_mac
_PICK_CACHE_LOCK = threading.RLock()
_DEVICE_IDENTITY_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_PATH_LOCKS_GUARD = threading.Lock()
_PATH_THREAD_LOCKS: dict[Path, threading.Lock] = {}
_HELD_LOCKS_TLS = threading.local()


def clear_device_identity_cache() -> None:
    """Clear in-process device_identity memoization cache."""
    with _PICK_CACHE_LOCK:
        _DEVICE_IDENTITY_CACHE.clear()


def _copy_identity(ident: dict[str, Any]) -> dict[str, Any]:
    out = dict(ident)
    if isinstance(out.get("families"), list):
        out["families"] = list(out["families"])
    return out


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_spec(spec: Any) -> tuple[dict, Path]:
    """Return the spec and the directory its relative `source_file` resolves against."""
    if isinstance(spec, dict):
        return spec, Path.cwd()
    path = Path(spec).expanduser().resolve()
    return json.loads(path.read_text(encoding="utf-8")), path.parent


def _source(spec: dict, base: Path) -> str:
    has_inline = "source" in spec and spec.get("source") is not None
    has_file = "source_file" in spec and spec.get("source_file") is not None
    if has_inline and has_file:
        raise ValueError("spec cannot set both `source` and `source_file`")
    if has_inline:
        if not isinstance(spec.get("source"), str) or not spec["source"]:
            raise ValueError("spec `source` must be a nonempty string")
        if spec.get("zig_symbol") is not None or spec.get("cpp_symbol") is not None:
            raise ValueError("`zig_symbol` and `cpp_symbol` require `source_file`, not inline `source`")
        return spec["source"]
    name = spec.get("source_file")
    if not isinstance(name, str) or not name:
        raise ValueError("spec needs `source` or `source_file`")
    from .source_loader import load_metal_source
    try:
        return load_metal_source(base / name, zig_symbol=spec.get("zig_symbol"), cpp_symbol=spec.get("cpp_symbol"))
    except OSError as exc:
        raise ValueError("source_file unreadable: %s: %s" % (name, exc)) from exc


_ALLOWED_VARIANT_KEYS = frozenset({"label", "function_name", "constants", "grid", "threads"})


def _variants(spec: dict) -> list[dict]:
    variants = spec.get("variants")
    if not isinstance(variants, list) or len(variants) < 2 or not all(isinstance(v, dict) for v in variants):
        raise ValueError("spec needs at least two object `variants`")
    labels = [v.get("label") for v in variants]
    if any(not isinstance(v, str) or not v for v in labels) or len(set(labels)) != len(labels):
        raise ValueError("variant labels must be distinct nonempty strings")
    for variant in variants:
        lbl = variant.get("label")
        if "source" in variant or "source_file" in variant:
            raise ValueError(
                f"variant {lbl!r} cannot set per-variant `source`/`source_file`: all variants compile from one "
                "top-level `source`/`source_file` into a single Metal library under distinct `function_name`s or `constants`"
            )
        unknown = sorted(set(variant) - _ALLOWED_VARIANT_KEYS)
        if unknown:
            raise ValueError(f"variant {lbl!r} has unsupported keys: {', '.join(unknown)}")
        if not isinstance(variant.get("function_name"), str) or not variant["function_name"]:
            raise ValueError(f"variant {lbl!r} needs a function_name")
    return variants


def _probe_error(result: dict[str, Any]) -> str:
    reason = str(result.get("error") or result.get("compile_error") or result.get("error_kind") or "no results")
    return reason + (f" ({result['lock_status']})" if result.get("lock_status") else "")


def _raise_if_interrupted(result: Any) -> None:
    # The probe helpers turn Ctrl-C into a structured result; it must stay an interrupt,
    # not become an ordinary failure the caller moves past.
    if isinstance(result, dict) and result.get("error_kind") == "interrupt":
        raise KeyboardInterrupt(str(result.get("error") or "probe interrupted"))


def _contended(hygiene: dict[str, Any] | None) -> bool:
    if hygiene is None:
        return True
    lock_free = hygiene.get("lock_free", hygiene.get("lock_free_before", True))
    return bool(
        hygiene.get("quiet_marker") or hygiene.get("active_workloads")
        or hygiene.get("gpu_busy") or hygiene.get("cpu_busy")
        or (lock_free is False and hygiene.get("lock_script") is False)
    )


PICK_VERIFICATION_CONTRACT = "pick-verify-v2"


def _runner_source_sha256() -> str:
    runner_src = Path(__file__).resolve().parent / "native" / "metal_runner.mm"
    return hashlib.sha256(runner_src.read_bytes()).hexdigest()


def device_identity(host: str | None = None) -> dict:
    """What makes a pick valid only here: the device, its family, and the toolchain."""
    host = _normalize_host(host)
    cache_key_tuple: tuple[Any, ...] | None = None
    if (
        host is None
        and run_probe_local is _DEFAULT_RUN_PROBE_LOCAL
        and _autotuner._run_owned is _autotuner._DEFAULT_RUN_OWNED
    ):
        try:
            runner = _autotuner.build_local_runner_binary()
            receipt = _autotuner._verified_runner_receipt(runner)
            cache_key_tuple = (
                "local",
                id(run_probe_local),
                PICK_VERIFICATION_CONTRACT,
                receipt.get("runner_source_sha256") or _runner_source_sha256(),
                receipt.get("fingerprint"),
                receipt.get("compiler_sha256"),
                receipt.get("sdk_build"),
            )
            with _PICK_CACHE_LOCK:
                cached_ident = _DEVICE_IDENTITY_CACHE.get(cache_key_tuple)
                if cached_ident is not None:
                    return _copy_identity(cached_ident)
        except Exception:
            cache_key_tuple = None

    payload = {"mode": "device_info"}
    used_real_ident = (
        (host is None and run_probe_local is _ORIG_AUTOTUNER_PROBE_LOCAL and _autotuner._run_owned is _autotuner._DEFAULT_RUN_OWNED)
        or (host is not None and run_probe_on_remote_mac is _ORIG_AUTOTUNER_PROBE_REMOTE and _autotuner._run_owned is _autotuner._DEFAULT_RUN_OWNED)
    )
    result = run_probe_local(payload) if host is None else run_probe_on_remote_mac(
        host, payload, require_free_lock=False
    )
    _raise_if_interrupted(result)
    if not result.get("ok"):
        raise ValueError("device identity unavailable: " + str(result.get("error") or result.get("error_kind")))
    device = result.get("device") or {}
    provenance = result.get("provenance") or {}
    if used_real_ident:
        for req_pf in ("compiler_sha256", "sdk_build", "runner_source_sha256"):
            if not provenance.get(req_pf):
                raise ValueError(f"device identity missing runner provenance field {req_pf!r}")
    ident = {
        "name": device.get("name"),
        "registry_id": device.get("registry_id"),
        "families": [f for f in FAMILIES if device.get(f)],
        "max_threadgroup_memory_bytes": device.get("max_threadgroup_memory_bytes"),
        "compiler_sha256": provenance.get("compiler_sha256"),
        "sdk_build": provenance.get("sdk_build"),
        "runner_source_sha256": provenance.get("runner_source_sha256") if used_real_ident else (provenance.get("runner_source_sha256") or _runner_source_sha256()),
        "verification_contract": PICK_VERIFICATION_CONTRACT,
    }
    if cache_key_tuple is not None:
        with _PICK_CACHE_LOCK:
            _DEVICE_IDENTITY_CACHE[cache_key_tuple] = _copy_identity(ident)
    return ident


def _tolerance(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not 0 <= value < float("inf"):
        raise ValueError(f"spec `{name}` must be a finite nonnegative number")
    return float(value)


def _check_contract(spec: dict) -> Any:
    if "checks" in spec:
        checks = spec.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError("spec `checks` must be a nonempty list")
        if "check_buffer_index" in spec:
            raise ValueError("spec cannot set both `checks` and `check_buffer_index`")
        normalized = []
        seen: set[int] = set()
        for item in checks:
            if not isinstance(item, dict):
                raise ValueError("each entry in `checks` must be an object")
            idx = item.get("buffer_index")
            elems = item.get("elements")
            dtype = item.get("dtype", spec.get("check_dtype", "f32"))
            if dtype is None:
                dtype = "f32"
            if type(idx) is not int or idx < 0 or idx in seen:
                raise ValueError("each check requires a unique nonnegative integer `buffer_index`")
            if type(elems) is not int or elems < 1:
                raise ValueError("each check requires a positive integer `elements`")
            if not isinstance(dtype, str) or not dtype:
                raise ValueError("each check requires a nonempty `dtype`")
            seen.add(idx)
            normalized.append({
                "buffer_index": idx,
                "elements": elems,
                "dtype": dtype,
                "atol": _tolerance(item.get("atol", spec.get("atol", 0.0)), "atol"),
                "rtol": _tolerance(item.get("rtol", spec.get("rtol", 0.0)), "rtol"),
            })
        return normalized
    idx = spec.get("check_buffer_index")
    elems = spec.get("check_elements")
    dtype = spec.get("check_dtype")
    if idx is not None and (type(idx) is not int or idx < 0):
        raise ValueError("spec `check_buffer_index` must be a nonnegative integer")
    if elems is not None and (type(elems) is not int or elems <= 0):
        raise ValueError("spec `check_elements` must be a positive integer")
    if dtype is not None and (not isinstance(dtype, str) or not dtype):
        raise ValueError("spec `check_dtype` must be a nonempty string")
    # 0 and 0.0 are the same tolerance; key them alike (floats keep existing keys).
    return [idx, elems, dtype, _tolerance(spec.get("atol", 0.0), "atol"), _tolerance(spec.get("rtol", 0.0), "rtol")]


def cache_key(spec: dict, source: str, identity: dict, variants: list[dict]) -> str:
    document = {
        "id": spec.get("id"),
        "source": source,
        "variants": [{"label": v["label"], "function_name": v["function_name"],
                      "constants": v.get("constants"), "grid": v.get("grid"), "threads": v.get("threads")}
                     for v in variants],
        "grid": spec.get("grid"), "threads": spec.get("threads"),
        "buffers": spec.get("buffers"),
        "check": _check_contract(spec),
        "identity": identity,
    }
    # The Metal language standard changes the compiled kernel, so a pick made under one
    # standard is not evidence for another. The default standard (however it is spelled)
    # keeps the keys picks have always had.
    standard = _metal_std(spec)
    if standard != DEFAULT_METAL_STD:
        document["metal_std"] = standard
    reset = spec.get("reset", "before_sample")
    if reset != "before_sample":
        document["reset"] = reset
    # Only an idempotence that differs from the reset policy's default changes the run.
    if "idempotent" in spec and spec.get("idempotent") != (reset != "before_dispatch"):
        document["idempotent"] = spec.get("idempotent")
    if _allow_nonfinite(spec):
        document["allow_nonfinite"] = True
    return _digest(document)


def _allow_nonfinite(spec: dict) -> bool:
    allow_nf = spec.get("allow_nonfinite", False)
    if type(allow_nf) is not bool:
        raise ValueError("spec `allow_nonfinite` must be a boolean")
    return allow_nf


def _metal_std(spec: dict) -> str:
    standard = spec.get("metal_std", DEFAULT_METAL_STD)
    if not isinstance(standard, str) or not standard.strip():
        raise ValueError("spec `metal_std` must be a nonempty string")
    # The runner lower-cases the standard; so must the key.
    return standard.strip().lower()


@contextmanager
def _cache_lock(path: Path):
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    held: set[Path] = getattr(_HELD_LOCKS_TLS, "paths", None)
    if held is None:
        held = set()
        _HELD_LOCKS_TLS.paths = held
    if resolved in held:
        raise RuntimeError(f"Re-entrant pick cache lock on {resolved}")
    with _PATH_LOCKS_GUARD:
        tlock = _PATH_THREAD_LOCKS.setdefault(resolved, threading.Lock())
    lock_file = resolved.parent / f".{resolved.name}.lock"
    with tlock:
        held.add(resolved)
        try:
            with lock_file.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            held.discard(resolved)


def _load_cache(path: Path, *, strict: bool = False) -> dict:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"version": 1, "picks": {}}
    except OSError:
        if strict:
            raise
        return {"version": 1, "picks": {}}
    try:
        data = json.loads(raw)
    except ValueError as exc:
        if strict:
            raise ValueError(f"Corrupt pick cache at {path}: {exc}") from exc
        return {"version": 1, "picks": {}}
    if not isinstance(data, dict) or not isinstance(data.get("picks"), dict):
        if strict:
            raise ValueError(f"Invalid pick cache schema at {path}")
        return {"version": 1, "picks": {}}
    return data


def _cache_path(cache_path: Any) -> Path:
    # Resolve once: the lock, the load and the atomic replace must all name the real file,
    # or a symlinked cache is replaced by a plain file and the lock moves with it.
    return Path(cache_path or os.environ.get(CACHE_ENV, DEFAULT_CACHE)).expanduser().resolve()


def _store_cache(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=str(path.parent), prefix=".pick-", suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=1, sort_keys=True)
        os.replace(name, path)
    except BaseException:
        try:
            os.unlink(name)
        except OSError:
            pass
        raise


# Options of the native runner that a spec cannot set, with the values that every pick runs with.
_FIXED_RUNNER_OPTIONS = {"fast_math": True, "defines": [], "constants": {}, "reference_index": 0}


def _payload(spec: dict, source: str, variants: list[dict], rounds: int, repeats: int, warmup: int) -> dict:
    ignored = [name for name, fixed in _FIXED_RUNNER_OPTIONS.items()
               if spec.get(name) is not None and spec[name] != fixed and (spec[name] or fixed)]  # [] is {}: none
    if ignored:
        raise ValueError(f"spec has unsupported keys: {', '.join(ignored)} (write defines into the source; "
                         "constants belong to a variant)")
    reset = spec.get("reset", "before_sample")
    if reset not in ("before_sample", "before_dispatch"):
        raise ValueError("spec `reset` must be 'before_sample' or 'before_dispatch'")
    reset_between = reset == "before_dispatch"
    idempotent = spec.get("idempotent", not reset_between)
    if type(idempotent) is not bool:
        raise ValueError("spec `idempotent` must be a boolean")
    if int(repeats) > 1 and not idempotent and not reset_between:
        raise ValueError("non-idempotent repeated dispatches require reset='before_dispatch'")
    candidates = []
    for variant in variants:
        candidate = {
            "label": variant["label"],
            "function_name": variant["function_name"],
            "grid": variant.get("grid", spec.get("grid")),
            "threads": variant.get("threads", spec.get("threads")),
        }
        if variant.get("constants"):
            candidate["constants"] = variant["constants"]
        candidates.append(candidate)
    payload: dict[str, Any] = {
        "mode": "sweep", "source": source, "buffers": spec.get("buffers"),
        "candidates": candidates,
        "atol": _tolerance(spec.get("atol", 0.0), "atol"), "rtol": _tolerance(spec.get("rtol", 0.0), "rtol"),
        "bit_exact": True,
        "idempotent": idempotent,
        "reset_between_repetitions": reset_between,
        "warmup": max(0, int(warmup)),
    }
    if _allow_nonfinite(spec):
        payload["allow_nonfinite"] = True
    if "checks" in spec:
        payload["checks"] = _check_contract(spec)
    else:
        index, elements = spec.get("check_buffer_index"), spec.get("check_elements")
        if type(index) is not int or index < 0 or type(elements) is not int or elements < 1:
            raise ValueError("spec needs `checks` or an integer `check_buffer_index` and positive `check_elements`")
        payload["check_buffer_index"] = index
        payload["check_elements"] = elements
        _check_contract(spec)
        payload["check_dtype"] = spec.get("check_dtype") or "f32"
    payload["repeats_per_cb"] = max(1, int(repeats))
    if 2 <= len(candidates) <= 4:
        # Two to four variants: rotated palindromic ABBA rounds cancel position and clock-ramp bias.
        payload["abba_rounds"] = max(1, int(rounds))
    else:
        # Five or more variants: rotated alternating passes give two samples per round.
        payload["iters"] = 2 * max(1, int(rounds))
    return payload


def _paired_abba_summary(
    ordered_samples: Any,
    rounds: int,
    winner_idx: int,
    other_idx: int | None = None,
    num_candidates: int = 2,
) -> dict[str, Any] | None:
    if not isinstance(ordered_samples, list) or num_candidates < 2 or rounds < 1:
        return None
    per_round = 2 * num_candidates
    meas = [row for row in ordered_samples if isinstance(row, dict) and row.get("phase") == "measurement"]
    if len(meas) != per_round * rounds:
        return None
    eff_other = (1 - winner_idx) if other_idx is None else other_idx
    if winner_idx == eff_other or not (0 <= winner_idx < num_candidates) or not (0 <= eff_other < num_candidates):
        return None
    ratios: list[float] = []
    for r in range(rounds):
        bucket: dict[int, list[float]] = {ci: [] for ci in range(num_candidates)}
        for p in range(per_round):
            row = meas[per_round * r + p]
            ci = row.get("candidate_index")
            us = row.get("gpu_us")
            if (
                row.get("ok") is False
                or type(ci) is not int
                or ci not in bucket
                or type(us) is bool
                or not isinstance(us, (int, float))
                or not math.isfinite(us)
                or us <= 0
            ):
                return None
            bucket[ci].append(float(us))
        if any(len(samples) != 2 for samples in bucket.values()):
            return None
        ratios.append(round(statistics.mean(bucket[eff_other]) / statistics.mean(bucket[winner_idx]), 6))
    return {
        "winner_vs_other_round_ratios": ratios,
        "min_round_ratio": min(ratios),
        "max_round_ratio": max(ratios),
    }


def pick(spec: Any, *, cache_path: Any = None, force: bool = False, host: str | None = None,
         rounds: int = 5, repeats: int = 20, warmup: int = 6,
         lock_max_min: int = 2, timeout_s: int = 900,
         require_free_lock: bool = False, allow_contended: bool = False,
         probe=run_probe_local, remote_probe=run_probe_on_remote_mac) -> dict:
    """Time every variant on this device, refuse non-bit-identical ones, and cache the winner."""
    host = _normalize_host(host)
    document, base = load_spec(spec)
    variants = _variants(document)
    source = _source(document, base)
    # Validate the whole contract first: an invalid spec has no valid pick, cached or not.
    payload = _payload(document, source, variants, rounds, repeats, warmup)
    payload["metal_std"] = _metal_std(document)
    identity = device_identity(host)
    key = cache_key(document, source, identity, variants)
    path = _cache_path(cache_path)
    # A corrupt cache is never overwritten (see below), so refuse before spending a probe on it.
    cache = _load_cache(path, strict=True)
    cached_entry = cache["picks"].get(key)
    # A pick measured under contention is only reused by a caller that also accepts contention.
    if not force and isinstance(cached_entry, dict) and (allow_contended or not cached_entry.get("contended")):
        entry = dict(cache["picks"][key])
        entry.update(ok=True, cached=True, cache_key=key, identity=identity)
        return entry

    hygiene: dict[str, Any] | None = None
    if host is None and (probe is run_probe_local or probe is _DEFAULT_RUN_PROBE_LOCAL):
        hygiene = settled_worker_status(local_worker_hygiene)
    elif host is not None and (remote_probe is run_probe_on_remote_mac or remote_probe is _DEFAULT_RUN_PROBE_REMOTE):
        st = settled_worker_status(lambda: check_remote_worker_status(host), host)
        _raise_if_interrupted(st)
        if not st.get("reachable"):
            if not allow_contended:
                raise ValueError(
                    f"cannot inspect GPU contention on {host}: "
                    f"{st.get('error') or st.get('error_kind') or 'status unavailable'} "
                    "(pass --allow-contended to probe without the check)"
                )
        else:
            hygiene = {
                "lock_free_before": st.get("lock_free"),
                "lock_status": st.get("lock_status"),
                "lock_script": st.get("lock_script", True),
                "quiet_marker": st.get("quiet_marker"),
                "active_workloads": st.get("active_workloads") or [],
                "gpu_utilization_pct": st.get("gpu_utilization_pct"),
                "gpu_in_use_gib": st.get("gpu_in_use_gib"),
                "gpu_busy": bool(st.get("gpu_busy")),
                "load_1m": st.get("load_1m"),
                "ncpu": st.get("ncpu"),
                "cpu_busy": bool(st.get("cpu_busy")),
                "contended": bool(
                    st.get("quiet_marker") or st.get("active_workloads") or st.get("gpu_busy") or st.get("cpu_busy")
                ),
            }
    if hygiene is not None and not allow_contended:
        if hygiene.get("quiet_marker"):
            raise ValueError(
                f"GPU on {host or 'local'} has QUIET marker ({hygiene['quiet_marker']}); "
                "refusing to collide (pass --allow-contended to override)"
            )
        unlocked_jobs = hygiene.get("active_workloads") or []
        gpu_busy = bool(hygiene.get("gpu_busy"))
        cpu_busy = bool(hygiene.get("cpu_busy"))
        # If the lock is NOT held (`lock_free` / `lock_free_before` is True) yet GPU workloads, hardware
        # AGX activity, or heavy host CPU load are running, `gpu-lock.sh run` would enter immediately and collide.
        lock_is_free = hygiene.get("lock_free", hygiene.get("lock_free_before", True))
        # A held lock only means "we will queue behind it" when a lock script exists to queue on.
        if not lock_is_free and hygiene.get("lock_script") is False:
            raise ValueError(
                f"GPU on {host or 'local'} is locked ({hygiene.get('lock_status')}) but no gpu-lock.sh "
                "was found to queue on; refusing to collide (pass --allow-contended to override)"
            )
        if (unlocked_jobs or gpu_busy or cpu_busy) and lock_is_free:
            details: list[str] = []
            if hygiene.get("gpu_utilization_pct") is not None and (gpu_busy or unlocked_jobs):
                mem_part = f", {hygiene['gpu_in_use_gib']} GiB wired" if hygiene.get("gpu_in_use_gib") is not None else ""
                details.append(f"device utilization {hygiene['gpu_utilization_pct']}%{mem_part}")
            if cpu_busy and hygiene.get("load_1m") is not None:
                details.append(f"load_1m={hygiene['load_1m']} on {hygiene.get('ncpu') or '?'} cores")
            if unlocked_jobs:
                details.append(unlocked_jobs[0])
            reason = "; ".join(details) if details else "active GPU/CPU workload"
            raise ValueError(
                f"GPU on {host or 'local'} is busy with unlocked workload ({reason}); "
                "refusing to collide (wait for idle or pass --allow-contended)"
            )
    # A busy lock-aware box queues under its own GPU lock (FIFO, released on exit) unless require_free_lock=True.
    used_real_runner = False
    if host is None:
        if (probe is run_probe_local or probe is _DEFAULT_RUN_PROBE_LOCAL):
            used_real_runner = (run_probe_local is _ORIG_AUTOTUNER_PROBE_LOCAL and _autotuner._run_owned is _autotuner._DEFAULT_RUN_OWNED)
            result = run_probe_local(payload, require_free_lock=require_free_lock, max_lock_min=lock_max_min, timeout_s=timeout_s)
        else:
            result = probe(payload)
    else:
        eff_remote = run_probe_on_remote_mac if remote_probe is _DEFAULT_RUN_PROBE_REMOTE else remote_probe
        used_real_runner = (eff_remote is _ORIG_AUTOTUNER_PROBE_REMOTE and _autotuner._run_owned is _autotuner._DEFAULT_RUN_OWNED)
        result = eff_remote(
            host, payload, require_free_lock=require_free_lock, lock_max_min=lock_max_min, timeout_s=timeout_s
        )
    _raise_if_interrupted(result)
    if result.get("ok") is not True and not result.get("results"):
        # Before the identity checks: a probe that failed early reports no provenance or device either.
        raise ValueError("probe failed: " + _probe_error(result))
    returned_prov = result.get("provenance")
    if used_real_runner:
        if not isinstance(returned_prov, dict):
            raise ValueError("probe result is missing runner provenance; refusing to cache unverified pick")
        for pfield in ("compiler_sha256", "sdk_build", "runner_source_sha256"):
            if not identity.get(pfield) or not returned_prov.get(pfield) or returned_prov[pfield] != identity[pfield]:
                raise ValueError(
                    f"probe provenance mismatch on {pfield}: identity={identity.get(pfield)!r} vs probe={returned_prov.get(pfield)!r}"
                )
    elif isinstance(returned_prov, dict):
        for pfield in ("compiler_sha256", "sdk_build", "runner_source_sha256"):
            if identity.get(pfield) and pfield in returned_prov:
                if not returned_prov.get(pfield) or returned_prov[pfield] != identity[pfield]:
                    raise ValueError(
                        f"probe provenance mismatch on {pfield}: identity={identity[pfield]!r} vs probe={returned_prov.get(pfield)!r}"
                    )
    probe_dev = result.get("device")
    if used_real_runner:
        if not isinstance(probe_dev, dict) or probe_dev.get("registry_id") is None or identity.get("registry_id") is None:
            raise ValueError("probe result is missing device registry_id; refusing to cache unverified pick")
        if str(probe_dev["registry_id"]) != str(identity["registry_id"]):
            raise ValueError(
                f"probe device registry_id mismatch: identity={identity['registry_id']!r} vs probe={probe_dev['registry_id']!r}"
            )
    elif isinstance(probe_dev, dict) and identity.get("registry_id") is not None and "registry_id" in probe_dev:
        if probe_dev.get("registry_id") is None or str(probe_dev["registry_id"]) != str(identity["registry_id"]):
            raise ValueError(
                f"probe device registry_id mismatch: identity={identity['registry_id']!r} vs probe={probe_dev.get('registry_id')!r}"
            )
    rows = result.get("results") or []
    if len(rows) != len(variants):
        raise ValueError("probe failed: " + _probe_error(result))
    if [row.get("label") for row in rows] != [variant["label"] for variant in variants]:
        raise ValueError("probe results do not match the requested variants")

    # Execution and memory failures first: the runner also clears parity_ok for them (and
    # for every row when the reference fails), so checking parity first would misreport
    # an out-of-bounds write or a missing function as "not bit-identical".
    problems = []
    for row in rows:
        reasons = []
        # `ok` is false for a build failure or any failure while running; a plain value
        # mismatch leaves it true (the candidate is just never timed) and is reported below.
        if row.get("ok") is not True:
            reasons.append(str(row.get("timing_error") or row.get("error") or "failed"))
        if (row.get("oob_write_count") or 0) != 0:
            reasons.append("corrupted memory (%s guard bytes overwritten)" % row.get("oob_write_count"))
        if (row.get("input_mutated_bytes") or 0) != 0:
            reasons.append("corrupted memory (%s input bytes mutated)" % row.get("input_mutated_bytes"))
        if reasons:
            problems.append("%s: %s" % (row.get("label"), "; ".join(reasons)))
    if problems or result.get("ok") is not True:
        detail = ", ".join(problems) or str(result.get("error") or result.get("error_kind") or "failed")
        raise ValueError("probe did not complete cleanly: " + detail)
    reference = rows[0]
    mismatched = [
        # The runner's own reason (e.g. "reference correctness failed") beats a bare label.
        "%s (%s)" % (row.get("label"), row["error"]) if row.get("error") else str(row.get("label"))
        for row in rows
        if not row.get("parity_ok") or (row.get("max_abs_diff") or 0.0) != 0.0
    ]
    if mismatched:
        raise ValueError("variants are not bit-identical to %r: %s" % (reference.get("label"), ", ".join(mismatched)))
    untimed = [row for row in rows if row.get("timing_ok") is not True]
    if untimed or result.get("correctness_eligible") is not True:
        detail = ", ".join(
            "%s: %s" % (row.get("label"), row.get("timing_error") or row.get("error") or "not timed")
            for row in untimed
        ) or str(result.get("error") or result.get("error_kind") or "correctness not established")
        raise ValueError("probe did not complete cleanly: " + detail)
    empty = [row.get("label") for row in rows if not row.get("samples_us")]
    if empty:
        raise ValueError("no samples for: " + ", ".join(map(str, empty)))
    if 2 <= len(variants) <= 4 and isinstance(result.get("ordered_samples"), list):
        expected_n = 2 * max(1, int(rounds))
        short = [row.get("label") for row in rows if len(row["samples_us"]) < expected_n]
        if short:
            raise ValueError("incomplete ABBA samples for: " + ", ".join(map(str, short)))

    medians = {row["label"]: statistics.median(row["samples_us"]) for row in rows}
    ordered_labels = sorted(medians, key=lambda label: medians[label])
    winner = ordered_labels[0]
    runner_up = ordered_labels[1]
    evidence = [
        {"label": row["label"], "median_us": medians[row["label"]],
         "min_us": min(row["samples_us"]), "max_us": max(row["samples_us"]),
         "max_threads_per_tg": row.get("pso_max_threads_per_tg"),
         "static_tg_bytes": row.get("pso_static_tg_bytes")}
        for row in rows
    ]
    probe_meta: dict[str, Any] = {
        "rounds": rounds, "repeats": repeats, "warmup": warmup, "host": host or "local",
    }
    if 2 <= len(variants) <= 4:
        label_to_idx = {row["label"]: idx for idx, row in enumerate(rows)}
        abba = _paired_abba_summary(
            result.get("ordered_samples"),
            max(1, int(rounds)),
            label_to_idx[winner],
            other_idx=label_to_idx[runner_up],
            num_candidates=len(variants),
        )
        if abba is not None:
            probe_meta["abba"] = abba
    dev = result.get("device")
    if isinstance(dev, dict):
        probe_meta["device_state"] = {
            "os_version": dev.get("os_version"),
            "thermal_before": dev.get("thermal_state_before"),
            "thermal_after": dev.get("thermal_state_after"),
            "low_power_mode": dev.get("low_power_mode"),
        }
    if hygiene is not None:
        lock_free_before = hygiene.get("lock_free", hygiene.get("lock_free_before"))
        probe_meta["hygiene"] = {
            "lock_free_before": lock_free_before,
            "quiet_marker": hygiene.get("quiet_marker"),
            "active_workloads": hygiene.get("active_workloads") or [],
            "gpu_utilization_pct": hygiene.get("gpu_utilization_pct"),
            "gpu_busy": bool(hygiene.get("gpu_busy")),
            "load_1m": hygiene.get("load_1m"),
            "cpu_busy": bool(hygiene.get("cpu_busy")),
            "allow_contended": bool(allow_contended),
            "contended_unlocked_workloads": bool(
                hygiene.get("quiet_marker")
                or hygiene.get("active_workloads")
                or (lock_free_before is not False and (hygiene.get("gpu_busy") or hygiene.get("cpu_busy")))
            ),
        }
    entry = {
        "ok": True, "cached": False, "cache_key": key, "id": document.get("id"),
        "winner": winner, "runner_up": runner_up, "identity": identity, "variants": evidence,
        "baseline_label": reference.get("label"),
        "speedup_vs_baseline": round(medians[reference["label"]] / medians[winner], 6),
        "speedup_vs_runner_up": round(medians[runner_up] / medians[winner], 6),
        "recorded_at": int(time.time()),
        "probe": probe_meta,
    }
    if allow_contended and _contended(hygiene):
        entry["contended"] = True
    with _cache_lock(path):
        fresh_cache = _load_cache(path, strict=True)
        fresh_cache["picks"][key] = entry
        _store_cache(path, fresh_cache)
    return entry


def _normalize_host(host: str | None) -> str | None:
    if host is None:
        return None
    stripped = host.strip()
    if not stripped or stripped.lower() == "local":
        return None
    return stripped


def pick_across_hosts(
    specs: Any,
    hosts: list[str | None] | tuple[str | None, ...],
    *,
    cache_path: Any = None,
    force: bool = False,
    rounds: int = 5,
    repeats: int = 20,
    warmup: int = 6,
    probe: Any = run_probe_local,
    remote_probe: Any = run_probe_on_remote_mac,
    lock_max_min: int = 2,
    timeout_s: int = 900,
    require_free_lock: bool = False,
    allow_contended: bool = False,
    auto_route_metal4: bool = True,
) -> dict:
    """Run `pick` concurrently across distinct hosts, serializing multiple specs per host."""
    if not hosts:
        raise ValueError("pick_across_hosts requires at least one target host")
    spec_list = list(specs) if isinstance(specs, (list, tuple)) else [specs]
    if not spec_list:
        raise ValueError("pick_across_hosts requires at least one spec")

    distinct_hosts: list[str | None] = []
    seen_hosts: set[str | None] = set()
    for raw_host in hosts:
        norm = _normalize_host(raw_host)
        if norm not in seen_hosts:
            seen_hosts.add(norm)
            distinct_hosts.append(norm)

    skipped_hosts: list[dict[str, str]] = []
    if auto_route_metal4 and len(distinct_hosts) > 1:
        from .metal4_audit import filter_metal4_capable_hosts, requires_metal41_nax, requires_metal4_mpp
        all_need_m4 = True
        all_need_m41 = True
        for sp_chk in spec_list:
            try:
                doc_chk, base_chk = load_spec(sp_chk)
                src_chk = _source(doc_chk, base_chk)
                if not requires_metal4_mpp(src_chk, metal_std=doc_chk.get('metal_std')):
                    all_need_m4 = False
                    all_need_m41 = False
                    break
                if not requires_metal41_nax(src_chk, metal_std=doc_chk.get('metal_std')):
                    all_need_m41 = False
            except Exception:
                all_need_m4 = False
                all_need_m41 = False
                break
        if all_need_m4:
            routed, skipped_hosts = filter_metal4_capable_hosts(
                [h or 'local' for h in distinct_hosts],
                requires_m4=True,
                requires_m41_nax=all_need_m41,
                explicit_single_host=False,
            )
            if not routed:
                req_lbl = "Metal 4.1 NAX (Apple10)" if all_need_m41 else "Metal 4.0 MPP (Apple9/10)"
                raise ValueError(f"No configured worker host supports {req_lbl}: skipped={skipped_hosts}")
            distinct_hosts = [_normalize_host(h) for h in routed]

    cancelled = threading.Event()

    def _run_host(target_host: str | None) -> list[dict]:
        host_label = target_host or "local"
        entries: list[dict] = []
        for sp in spec_list:
            if cancelled.is_set():
                break
            try:
                res = pick(
                    sp,
                    cache_path=cache_path,
                    force=force,
                    host=target_host,
                    rounds=rounds,
                    repeats=repeats,
                    warmup=warmup,
                    probe=probe,
                    remote_probe=remote_probe,
                    lock_max_min=lock_max_min,
                    timeout_s=timeout_s,
                    require_free_lock=require_free_lock,
                    allow_contended=allow_contended,
                )
                entries.append({"host": host_label, **res})
            except Exception as exc:
                spec_id = sp.get("id") if isinstance(sp, dict) else str(sp)
                entries.append({
                    "ok": False,
                    "host": host_label,
                    "id": spec_id,
                    "error": str(exc),
                })
        return entries

    if len(distinct_hosts) > 1:
        pool = ThreadPoolExecutor(max_workers=len(distinct_hosts))
        try:
            futures = [pool.submit(_run_host, target) for target in distinct_hosts]
            per_host = [future.result() for future in futures]
        except KeyboardInterrupt:
            # SIGINT reaches only this thread, and probes run in their own sessions: stop the
            # workers from starting more specs and kill the probes they are waiting on.
            cancelled.set()
            _autotuner.terminate_owned_processes()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    else:
        per_host = [_run_host(distinct_hosts[0])]

    flat_results = [item for group in per_host for item in group]
    out_multi: dict[str, Any] = {
        "ok": all(bool(item.get("ok")) for item in flat_results),
        "hosts": [h or "local" for h in distinct_hosts],
        "results": flat_results,
    }
    if skipped_hosts:
        out_multi["skipped_incapable_hosts"] = skipped_hosts
    return out_multi


def read_pick(spec: Any, *, cache_path: Any = None, host: str | None = None) -> dict | None:
    """Engine-side half: the cached winner for this device, or None. Never guesses."""
    host = _normalize_host(host)
    document, base = load_spec(spec)
    variants = _variants(document)
    source = _source(document, base)
    try:
        # A spec whose check contract `pick` would refuse has no valid pick: no guess, no crash.
        # Timing parameters are the measuring caller's; validate only the contract.
        _payload(document, source, variants, 5, 1, 6)
        _metal_std(document)
    except ValueError:
        return None
    try:
        identity = device_identity(host)
    except ValueError:
        return None  # For example a Mac without developer tools: no identity, so no pick for it.
    key = cache_key(document, source, identity, variants)
    entry = _load_cache(_cache_path(cache_path))["picks"].get(key)
    # A contended measurement is not evidence an engine should act on.
    if not isinstance(entry, dict) or entry.get("contended"):
        return None
    return {**entry, "cached": True}


def format_pick_llm_feedback(
    report: dict[str, Any] | None,
    *,
    error_message: str | None = None,
    spec: Any = None,
    min_speedup: float = 1.15,
) -> str:
    """Format actionable Turn-2 LLM repair feedback from a `metal-xray pick` report or refusal error."""
    lines = ["### Metal-XRay `pick` Verification & PSO Feedback"]
    if error_message or not report or not report.get("ok"):
        err = error_message or (report or {}).get("error") or "probe refused"
        lines.append(f"- **Verdict**: `REFUSED` — {err}")
        if "not bit-identical" in err:
            lines.append("- **Cause**: `pick` enforces `0`-ULP bit-exact parity (`atol=0, rtol=0`) against variant 0 unless explicit tolerances are agreed.")
            lines.append("- **Fix**: Preserve the exact FP reduction tree order and rounding casts of the baseline, or run `metal-xray diff-test --llm-feedback` to inspect the first diverging index and canary shape.")
        elif "guard bytes overwritten" in err or "input bytes mutated" in err:
            lines.append("- **Cause**: Out-of-bounds device write or mutation of a `const` read-only input buffer.")
            lines.append("- **Fix**: Guard tail vector stores (`idx + 4 <= N`) and never cast away `const` on input bindings.")
        return "\n".join(lines)

    winner = report.get("winner")
    base_lbl = report.get("baseline_label")
    sp = float(report.get("speedup_vs_baseline") or 1.0)
    variants = report.get("variants") or []
    by_lbl = {v.get("label"): v for v in variants if isinstance(v, dict)}
    b_row = by_lbl.get(base_lbl, {})
    for v in variants:
        if not isinstance(v, dict) or v.get("label") == base_lbl:
            continue
        lbl = v.get("label")
        b_us = b_row.get("median_us")
        v_us = v.get("median_us")
        v_sp = (float(b_us) / float(v_us)) if (b_us and v_us and float(v_us) > 0) else 0.0
        status = "VERIFIED_FAST" if (lbl == winner and v_sp >= min_speedup) else ("FASTER_BELOW_TARGET" if v_sp > 1.0 else "CORRECT_BUT_SLOW")
        lines.append(
            f"- Variant `{lbl}`: `{status}` (`{v_sp:.3f}x` vs `{base_lbl}`, `{v_us}` us vs `{b_us}` us | "
            f"`max_threads_per_tg={v.get('max_threads_per_tg')}` vs `{b_row.get('max_threads_per_tg')}`, "
            f"`static_tg_bytes={v.get('static_tg_bytes')}` vs `{b_row.get('static_tg_bytes')}`)"
        )
        b_thr, c_thr = b_row.get("max_threads_per_tg"), v.get("max_threads_per_tg")
        b_tg, c_tg = b_row.get("static_tg_bytes"), v.get("static_tg_bytes")
        if type(b_thr) is int and type(c_thr) is int and c_thr < b_thr:
            lines.append(f"  - **Occupancy Cliff**: `maxTotalThreadsPerThreadgroup` fell `{b_thr} -> {c_thr}` (register spill; reduce live registers or unroll factor).")
        if type(b_tg) is int and type(c_tg) is int and c_tg > b_tg and c_tg > 8192:
            lines.append(f"  - **Threadgroup SRAM Growth**: `staticThreadgroupMemoryLength` rose `{b_tg} B -> {c_tg} B` (caps concurrent threadgroups/core on Apple7/8 and consumes Dynamic Caching SRAM on Apple9/10).")
    if winner == base_lbl or sp < min_speedup:
        lines.append(f"- **Next Action**: Re-tile to beat `{base_lbl}` by `>= {min_speedup:.2f}x` while preserving `0`-ULP bit-exactness.")
    return "\n".join(lines)
