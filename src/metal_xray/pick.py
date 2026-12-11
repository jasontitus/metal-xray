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

import hashlib
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from .autotuner import run_probe_local, run_probe_on_remote_mac

CACHE_ENV = "METAL_XRAY_PICK_CACHE"
DEFAULT_CACHE = "~/.metal-xray/pick.json"
FAMILIES = ("apple7", "apple8", "apple9", "apple10")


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
    if isinstance(spec.get("source"), str):
        return spec["source"]
    name = spec.get("source_file")
    if not isinstance(name, str) or not name:
        raise ValueError("spec needs `source` or `source_file`")
    try:
        return (base / name).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError("source_file unreadable: %s: %s" % (name, exc)) from exc


def _variants(spec: dict) -> list[dict]:
    variants = spec.get("variants")
    if not isinstance(variants, list) or len(variants) < 2:
        raise ValueError("spec needs at least two `variants`")
    labels = [v.get("label") for v in variants]
    if any(not isinstance(v, str) or not v for v in labels) or len(set(labels)) != len(labels):
        raise ValueError("variant labels must be distinct nonempty strings")
    for variant in variants:
        if not isinstance(variant.get("function_name"), str) or not variant["function_name"]:
            raise ValueError(f"variant {variant.get('label')!r} needs a function_name")
    return variants


def device_identity(host: str | None = None) -> dict:
    """What makes a pick valid only here: the device, its family, and the toolchain."""
    payload = {"mode": "device_info"}
    result = run_probe_local(payload) if host is None else run_probe_on_remote_mac(
        host, payload, require_free_lock=False
    )
    if not result.get("ok"):
        raise ValueError("device identity unavailable: " + str(result.get("error") or result.get("error_kind")))
    device = result.get("device") or {}
    provenance = result.get("provenance") or {}
    return {
        "name": device.get("name"),
        "registry_id": device.get("registry_id"),
        "families": [f for f in FAMILIES if device.get(f)],
        "max_threadgroup_memory_bytes": device.get("max_threadgroup_memory_bytes"),
        "compiler_sha256": provenance.get("compiler_sha256"),
        "sdk_build": provenance.get("sdk_build"),
    }


def cache_key(spec: dict, source: str, identity: dict, variants: list[dict]) -> str:
    return _digest({
        "id": spec.get("id"),
        "source": source,
        "variants": [{"label": v["label"], "function_name": v["function_name"],
                      "constants": v.get("constants"), "grid": v.get("grid"), "threads": v.get("threads")}
                     for v in variants],
        "grid": spec.get("grid"), "threads": spec.get("threads"),
        "buffers": spec.get("buffers"),
        "check": [spec.get("check_buffer_index"), spec.get("check_elements"), spec.get("check_dtype"),
                  spec.get("atol", 0.0), spec.get("rtol", 0.0)],
        "identity": identity,
    })


def _load_cache(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "picks": {}}
    if not isinstance(data, dict) or not isinstance(data.get("picks"), dict):
        return {"version": 1, "picks": {}}
    return data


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


def _payload(spec: dict, source: str, variants: list[dict], rounds: int, repeats: int, warmup: int) -> dict:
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
    payload = {
        "mode": "sweep", "source": source, "buffers": spec.get("buffers"),
        "candidates": candidates,
        "check_buffer_index": spec.get("check_buffer_index"),
        "check_elements": spec.get("check_elements"),
        "check_dtype": spec.get("check_dtype"),
        "atol": spec.get("atol", 0.0), "rtol": spec.get("rtol", 0.0),
        "idempotent": True, "warmup": max(0, int(warmup)),
        "reset": spec.get("reset", "before_sample"),
    }
    if len(candidates) == 2:
        # Two variants: paired ABBA rounds give the tighter statistic.
        payload["abba_rounds"] = max(1, int(rounds))
        payload["repeats_per_cb"] = max(1, int(repeats))
    else:
        payload["repeats"] = max(2, int(repeats))
    return payload


def pick(spec: Any, *, cache_path: Any = None, force: bool = False, host: str | None = None,
         rounds: int = 5, repeats: int = 20, warmup: int = 6,
         lock_max_min: int = 2, timeout_s: int = 900,
         probe=run_probe_local, remote_probe=run_probe_on_remote_mac) -> dict:
    """Time every variant on this device, refuse non-bit-identical ones, and cache the winner."""
    document, base = load_spec(spec)
    variants = _variants(document)
    source = _source(document, base)
    identity = device_identity(host)
    key = cache_key(document, source, identity, variants)
    path = Path(cache_path or os.environ.get(CACHE_ENV, DEFAULT_CACHE)).expanduser()
    cache = _load_cache(path)
    if not force and key in cache["picks"]:
        entry = dict(cache["picks"][key])
        entry.update(ok=True, cached=True, cache_key=key, identity=identity)
        return entry

    payload = _payload(document, source, variants, rounds, repeats, warmup)
    payload["metal_std"] = document.get("metal_std", "metal3.2")
    # A busy box queues under its own GPU lock (FIFO, released on exit) instead of skipping:
    # that is how a training or eval run and a timing probe share one machine.
    result = probe(payload) if host is None else remote_probe(
        host, payload, require_free_lock=False, lock_max_min=lock_max_min, timeout_s=timeout_s
    )
    rows = result.get("results") or []
    if len(rows) != len(variants):
        raise ValueError("probe failed: " + str(result.get("error") or result.get("error_kind") or "no results"))

    reference = rows[0]
    mismatched = [
        row.get("label") for row in rows
        if not row.get("parity_ok") or (row.get("max_abs_diff") or 0.0) != 0.0
    ]
    if mismatched:
        raise ValueError("variants are not bit-identical to %r: %s" % (reference.get("label"), ", ".join(map(str, mismatched))))
    empty = [row.get("label") for row in rows if not row.get("samples_us")]
    if empty:
        raise ValueError("no samples for: " + ", ".join(map(str, empty)))

    medians = {row["label"]: statistics.median(row["samples_us"]) for row in rows}
    winner = min(medians, key=lambda label: medians[label])
    evidence = [
        {"label": row["label"], "median_us": medians[row["label"]],
         "max_threads_per_tg": row.get("pso_max_threads_per_tg"),
         "static_tg_bytes": row.get("pso_static_tg_bytes")}
        for row in rows
    ]
    entry = {
        "ok": True, "cached": False, "cache_key": key, "id": document.get("id"),
        "winner": winner, "identity": identity, "variants": evidence,
        "baseline_label": reference.get("label"),
        "speedup_vs_baseline": round(medians[reference["label"]] / medians[winner], 6),
        "recorded_at": int(time.time()),
        "probe": {"rounds": rounds, "repeats": repeats, "warmup": warmup, "host": host or "local"},
    }
    cache["picks"][key] = entry
    _store_cache(path, cache)
    return entry


def read_pick(spec: Any, *, cache_path: Any = None, host: str | None = None) -> dict | None:
    """Engine-side half: the cached winner for this device, or None. Never guesses."""
    document, base = load_spec(spec)
    variants = _variants(document)
    source = _source(document, base)
    identity = device_identity(host)
    key = cache_key(document, source, identity, variants)
    path = Path(cache_path or os.environ.get(CACHE_ENV, DEFAULT_CACHE)).expanduser()
    entry = _load_cache(path)["picks"].get(key)
    return None if entry is None else {**entry, "cached": True}
