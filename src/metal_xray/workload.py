"""Import observed GPU workload telemetry, never infer distributions from source."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


def _object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _number(value: Any, label: str, positive: bool = False) -> float:
    if (type(value) not in (int, float) or not 0 <= value <= 1.7976931348623157e308
            or (positive and value == 0)):
        raise ValueError(f"{label} must be a finite {'positive' if positive else 'nonnegative'} number")
    return value


def _count(value: Any, label: str, positive: bool = False) -> int:
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{label} must be a {'positive' if positive else 'nonnegative'} integer")
    return value


def _pairs(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON number: {value}")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite JSON number")
    return result


def _load(path: Path) -> tuple[dict, dict]:
    raw = path.read_bytes()
    value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_invalid_constant,
                       parse_float=_finite_float)
    return _object(value, str(path)), {"path": str(path.resolve()),
                                     "sha256": hashlib.sha256(raw).hexdigest()}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reference(value: Any, base: Path) -> dict:
    value = _object(value, "artifact reference")
    path = (base / _text(value.get("path"), "reference.path")).resolve()
    expected = value.get("sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError("reference.sha256 must be a SHA-256 digest")
    if _digest(path) != expected.lower():
        raise ValueError(f"artifact digest mismatch: {path}")
    return {"path": str(path), "sha256": expected.lower()}


def _fingerprint(value: Any) -> dict:
    value = _object(value, "fingerprint")
    keys = {"device", "toolchain", "api", "workload"}
    if set(value) != keys:
        raise ValueError("fingerprint requires exactly device, toolchain, api and workload")
    return {key: _text(value[key], f"fingerprint.{key}") for key in sorted(keys)}


def _work(value: Any) -> dict:
    value = _object(value, "work")
    if value.get("fixed") is not True or set(value) - {"fixed", "operations", "bytes", "tokens"}:
        raise ValueError("work requires fixed=true and operations with optional bytes/tokens")
    result = {"fixed": True, "operations": _count(value.get("operations"), "work.operations", True)}
    for key in ("bytes", "tokens"):
        if key in value:
            result[key] = _count(value[key], f"work.{key}", True)
    return result


def normalize_gpu_time(gpu_us: float, work: dict) -> dict:
    """Normalize GPU timestamps by caller-declared total work, not source estimates."""
    elapsed = _number(gpu_us, "gpu_us")
    work = _work(work)
    return {f"gpu_us_per_{unit}": elapsed / work[key]
            for key, unit in (("operations", "operation"), ("bytes", "byte"), ("tokens", "token"))
            if key in work}


def analyze_workload(path: str | Path) -> dict:
    """Validate v1 instrumentation exports and rehash their three provenance files.

    Histogram values are numeric except ``shape`` (dimension arrays), ``dtype``
    and ``layout`` (observed labels). Counts always represent actual observations.
    Missing dimensions remain unavailable; no defaults are synthesized.
    """
    path = Path(path).resolve()
    data, identity = _load(path)
    if type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("telemetry version must be 1")
    supplied = _object(data.get("provenance"), "provenance")
    provenance = {key: _reference(supplied.get(key), path.parent)
                  for key in ("source", "workload", "artifact")}
    counters = {}
    for name, item in _object(data.get("counters", {}), "counters").items():
        _text(name, "counter name")
        item = _object(item, f"counter {name}")
        counters[name] = {"value": _number(item.get("value"), f"counter {name}.value"),
                          "unit": _text(item.get("unit"), f"counter {name}.unit")}
    histograms = {}
    for name, item in _object(data.get("histograms", {}), "histograms").items():
        _text(name, "histogram name")
        item = _object(item, f"histogram {name}")
        unit = _text(item.get("unit"), f"histogram {name}.unit")
        if not isinstance(item.get("bins"), list):
            raise ValueError(f"histogram {name}.bins must be an array")
        bins, seen, total = [], set(), 0
        for entry in item["bins"]:
            entry = _object(entry, "histogram bin")
            value = entry.get("value")
            if name in ("dtype", "layout"):
                _text(value, f"{name} bin value")
            elif name == "shape":
                if not isinstance(value, list):
                    raise ValueError("shape values must be dimension arrays")
                for dimension in value:
                    _count(dimension, "shape dimension")
            else:
                _number(value, f"{name} bin value")
                if name == "sparsity" and value > 1:
                    raise ValueError("sparsity is a fraction in [0, 1]")
            key = tuple(value) if isinstance(value, list) else value
            if key in seen:
                raise ValueError(f"duplicate {name} histogram value")
            seen.add(key)
            count = _count(entry.get("count"), "histogram count")
            total += count
            bins.append({"value": value, "count": count})
        if "total_count" in item and _count(item["total_count"], "total_count") != total:
            raise ValueError("histogram total_count disagrees with bin counts")
        histograms[name] = {"unit": unit, "bins": bins, "total_count": total}
    if not counters and not histograms:
        raise ValueError("telemetry requires counters or histograms")
    result = {"version": 1, "kind": "workload_telemetry", "mode": "instrumented_telemetry",
              "evidence_kind": "instrumented_runtime_diagnostic", "release_correspondence": False,
              "provenance": {**provenance, "import": identity,
                             "identity_status": "file_hashes_verified_runtime_association_producer_asserted"},
              "counters": counters, "histograms": histograms,
              "unavailable_distributions": [key for key in ("shape", "dtype", "layout", "sparsity",
                  "padding", "copy", "allocation", "launch") if key not in histograms],
              "limitations": ["Hashes verify retained bytes, not instrumentation semantics or runtime association.",
                              "Instrumented diagnosis is not release timing or proof of a causal bottleneck."]}
    if "fingerprint" in data:
        result["fingerprint"] = _fingerprint(data["fingerprint"])
    if "work" in data:
        result["work"] = _work(data["work"])
    return result
