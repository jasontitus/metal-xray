"""Version-1 frozen Metal experiment bundles.

Manifest paths are relative to the manifest. Baseline/candidates have ``id``,
``source`` (file path), ``function_name``, ``grid`` and ``threads`` (three
positive integers), optional native ``constants``/``steps``; candidates also
have a falsifiable ``hypothesis``. Cases explicitly supply ``id``, ``shape``,
``dtype``, ``layout``, ``device`` (exact Metal name), ``host`` or ``hosts``,
``buffers``, ``check_buffer_index``, ``check_elements``, ``check_dtype``,
``work:{fixed:true,operations,...}`` and ``execution:{idempotent,reset}``.
Case dispatch overrides use ``dispatch:{grid,threads,constants}``.
Case dispatch overrides cannot be combined with candidate ``steps``: step
dispatches must be fully specified in the candidate, not silently overridden.
A buffer ``data_file`` loads exact bytes instead of generated initialization.
``fingerprint`` contains nonempty device/toolchain/api/workload identities.
``rounds`` defaults to five. Only explicitly supplied cases are evaluated;
shape/layout metadata is an attestation, never an inferred coverage claim.
Sources must be self-contained except the toolchain's <metal_stdlib> include.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from typing import Any

from .measurement import controlled_compare, validate_request, validate_source
from .source_loader import load_metal_source


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _dispatch(spec: dict) -> None:
    for key in ("grid", "threads"):
        value = spec.get(key)
        if not isinstance(value, list) or len(value) != 3 or any(type(x) is not int or x < 1 for x in value):
            raise ValueError("dispatch %s requires three positive integers" % key)


class _SourceFiles(dict):
    """Track resolved dependencies without copying the shared byte snapshots."""

    def __init__(self, files: dict[str, bytes], expected: list[str] | None = None):
        self.files = files
        self.paths = []
        self.expected = expected

    def __contains__(self, path: str) -> bool:
        index = len(self.paths)
        if self.expected is not None and (index >= len(self.expected) or self.expected[index] != path):
            raise ValueError("original source dependency changed during experiment: " + path)
        self.paths.append(path)
        return path in self.files

    def __getitem__(self, path: str) -> bytes:
        return self.files[path]

    def __setitem__(self, path: str, data: bytes) -> None:
        self.files[path] = data


def load_manifest(manifest_path: Any) -> dict:
    """Load and validate a runnable v1 manifest; no native/GPU execution."""
    path = Path(manifest_path).resolve()
    manifest_bytes = path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("experiment manifest version must be 1")
    fingerprint = manifest.get("fingerprint", {})
    if not all(_nonempty(fingerprint.get(k)) for k in ("device", "toolchain", "api", "workload")):
        raise ValueError("fingerprint requires device/toolchain/api/workload identities")
    if not isinstance(manifest.get("candidates"), list) or not manifest["candidates"]:
        raise ValueError("at least one candidate is required")
    if not isinstance(manifest.get("cases"), list) or not manifest["cases"]:
        raise ValueError("explicit matrix cases are required")
    ids = set()
    for spec in [manifest.get("baseline", {})] + manifest["candidates"]:
        if not _nonempty(spec.get("id")) or spec["id"] in ids:
            raise ValueError("baseline/candidate ids must be nonempty and unique")
        ids.add(spec["id"])
        if not _nonempty(spec.get("source")) or not _nonempty(spec.get("function_name")):
            raise ValueError("candidate source file and function_name are required")
        _dispatch(spec)
        if spec is not manifest["baseline"] and not _nonempty(spec.get("hypothesis")):
            raise ValueError("each candidate requires a hypothesis")
        if "steps" in spec:
            if not isinstance(spec["steps"], list) or not spec["steps"]:
                raise ValueError("steps must be a nonempty native dispatch list")
            for step in spec["steps"]:
                if "source" in step:
                    raise ValueError("steps must use their frozen candidate source")
                _dispatch(step)
    case_ids = set()
    for case in manifest["cases"]:
        if not _nonempty(case.get("id")) or case["id"] in case_ids:
            raise ValueError("case ids must be nonempty and unique")
        case_ids.add(case["id"])
        shape = case.get("shape")
        if not isinstance(shape, list) or not shape or any(type(x) is not int or x < 0 for x in shape):
            raise ValueError("each case requires an explicit nonnegative shape")
        if not all(_nonempty(case.get(k)) for k in ("dtype", "layout", "device")):
            raise ValueError("each case requires explicit dtype/layout/device")
        if ("host" in case) == ("hosts" in case):
            raise ValueError("each case requires exactly host or hosts")
        hosts = case.get("hosts", [case.get("host")])
        if not isinstance(hosts, list) or not hosts or not all(_nonempty(h) for h in hosts) or len(set(hosts)) != len(hosts):
            raise ValueError("case hosts must be a nonempty unique list")
        if "dispatch" in case:
            if set(case["dispatch"]) - {"grid", "threads", "constants"}:
                raise ValueError("case dispatch overrides only grid/threads/constants")
            for spec in [manifest["baseline"]] + manifest["candidates"]:
                _dispatch(dict(spec, **case["dispatch"]))
    manifest["_base_dir"] = str(path.parent)
    # Read once; these in-memory snapshots feed every request and confirmation.
    files = {str(path): manifest_bytes}
    sources = {}
    source_paths = {}
    for spec in [manifest["baseline"]] + manifest["candidates"]:
        source_path = path.parent / spec["source"]
        snapshots = _SourceFiles(files)
        source = load_metal_source(
            source_path,
            zig_symbol=spec.get("zig_symbol"),
            cpp_symbol=spec.get("cpp_symbol"),
            files=snapshots,
        )
        validate_source(source)
        sources[spec["id"]] = source
        source_paths[spec["id"]] = snapshots.paths
    for case in manifest["cases"]:
        for buffer in case.get("buffers", []):
            if "data_file" in buffer:
                input_path = (path.parent / buffer["data_file"]).resolve()
                key = str(input_path)
                if key not in files:
                    files[key] = input_path.read_bytes()
                data = files[key]
                if len(data) != buffer.get("size_bytes"):
                    raise ValueError("data_file length must exactly match buffer size_bytes")
                if any(k in buffer for k in ("init", "hex", "values", "value")):
                    raise ValueError("data_file cannot override another initializer")
    manifest["_files"] = files
    manifest["_sources"] = sources
    manifest["_source_paths"] = source_paths
    for case in manifest["cases"]:
        for candidate in manifest["candidates"]:
            validate_request(build_request(manifest, manifest["baseline"], candidate, case), manifest.get("rounds", 5))
    return manifest


def build_request(manifest: dict, baseline: dict, candidate: dict, case: dict) -> dict:
    """Build same-buffer native requests from frozen manifest file snapshots."""
    base = Path(manifest["_base_dir"])
    files = manifest["_files"]
    candidates = []
    for spec in (baseline, candidate):
        if "dispatch" in case and "steps" in spec:
            raise ValueError("case dispatch overrides cannot be combined with candidate steps")
        native = {k: copy.deepcopy(spec[k]) for k in ("function_name", "constants", "grid", "threads", "steps") if k in spec}
        native.update(copy.deepcopy(case.get("dispatch", {})))
        native.update(label=spec["id"], source=manifest["_sources"][spec["id"]])
        candidates.append(native)
    buffers = copy.deepcopy(case["buffers"])
    for buffer in buffers:
        if "data_file" in buffer:
            data = files[str((base / buffer.pop("data_file")).resolve())]
            buffer.update(init="hex_bytes", hex=data.hex())
    request = {k: copy.deepcopy(case[k]) for k in ("check_buffer_index", "check_elements", "check_dtype", "work", "execution",
                                                    "repeats_per_cb", "atol", "rtol", "warmup", "poison_outputs") if k in case}
    request.update(candidates=candidates, source=candidates[0]["source"], buffers=buffers,
                   expected_device=case["device"], reference_index=0)
    return request


def validate_artifacts(report_path_or_bundle: Any) -> dict:
    """Verify the report checksum and every report-relative retained artifact.

    Checksums establish integrity relative to the retained index, not authorship
    or preregistration chronology; this is not a signed evidence format.
    """
    path = Path(report_path_or_bundle)
    if path.is_dir():
        path = path / "report.json"
    errors = []
    try:
        data = path.read_bytes()
        expected = path.with_suffix(".sha256").read_text().strip()
        if _sha(data) != expected:
            errors.append("report checksum mismatch")
        report = json.loads(data)
        refs = report.get("artifacts")
        if not isinstance(refs, list) or not refs:
            errors.append("artifact index unavailable")
        else:
            root = path.parent.resolve()
            for ref in refs:
                artifact = (root / ref["path"]).resolve()
                if root not in artifact.parents:
                    errors.append("artifact escapes bundle")
                elif _sha(artifact.read_bytes()) != ref["sha256"]:
                    errors.append("artifact checksum mismatch: " + ref["path"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    return {"ok": not errors, "errors": errors}


def summarize_matrix(candidate_id: str, rows: list) -> dict:
    """Equal-case geometric selection, not fastest-case or weighted cherry-picking."""
    valid = bool(rows) and all(row["result"].get("eligible") is True and
                              row["result"].get("uncertainty", {}).get("lower", 0) >= 0.98 for row in rows)
    gains = [row["result"].get("gpu_speedup") for row in rows]
    geomean = math.exp(sum(math.log(x) for x in gains) / len(gains)) if valid else None
    verified = any(row["result"].get("verdict") == "GPU_TIMESTAMP_VERIFIED_FASTER" for row in rows)
    return {"candidate_id": candidate_id, "cases": rows, "geomean": geomean,
            "verified_gain": verified, "eligible": bool(valid and geomean > 1 and verified)}


def _missing_evidence(report: dict) -> list[str]:
    """Reasons why cases have no valid measurement; a candidate with wrong output is a valid rejection."""
    errors = []
    phases = [("screening", item) for item in report["screening"]]
    if report["confirmation"]:
        phases.append(("confirmation", report["confirmation"]))
    for phase, summary in phases:
        for row in summary["cases"]:
            result = row["result"]
            outputs = (result.get("measurement") or {}).get("results") or []
            wrong_output = (len(outputs) == 2 and outputs[0].get("parity_ok") is True
                            and outputs[1].get("ok") is True and outputs[1].get("parity_ok") is False)
            if result.get("ok") is not True and not wrong_output:
                errors.append("%s of %s, case %s on %s: %s" % (
                    phase, summary["candidate_id"], row["case_id"], row["host"],
                    result.get("error") or "no valid measurement"))
        if summary.get("error"):
            errors.append("%s of %s: %s" % (phase, summary["candidate_id"], summary["error"]))
    return errors


def run_experiment(manifest_path: Any, output_dir: Any) -> dict:
    """Freeze, screen once, independently confirm once; never retry next winner."""
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"version": 1, "status": "initializing", "ok": False, "accepted_candidate": None,
              "selected_candidate": None, "fingerprint": None, "screening": [], "confirmation": None,
              "artifacts": [], "errors": [], "limitations": [
                  "Only the explicitly supplied shape/dtype/layout/device matrix is covered.",
                  "GPU timestamp acceptance is not CPU PMU or end-to-end application speedup.",
                  "Retained hashes establish integrity, not signed provenance or preregistration chronology."]}

    def retain(name: str, data: bytes) -> dict:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        ref = {"path": name, "sha256": _sha(data)}
        report["artifacts"].append(ref)
        return ref

    def checkpoint() -> None:
        data = _json_bytes(report)
        temporary = output / "report.json.tmp"
        temporary.write_bytes(data)
        os.replace(str(temporary), str(output / "report.json"))
        (output / "report.sha256").write_text(_sha(data) + "\n", encoding="utf-8")

    originals = {}

    def integrity() -> None:
        for name, digest in originals.items():
            if _sha(Path(name).read_bytes()) != digest:
                raise ValueError("original artifact changed during experiment: " + name)
        # Resolve the original selections again, but parse only frozen bytes.
        # Comparing each dependency also catches aliases retargeted to a file
        # already frozen for another candidate, even when its bytes are equal.
        for spec in [manifest["baseline"]] + manifest["candidates"]:
            snapshots = _SourceFiles(manifest["_files"], manifest["_source_paths"][spec["id"]])
            load_metal_source(Path(manifest["_base_dir"]) / spec["source"],
                              zig_symbol=spec.get("zig_symbol"),
                              cpp_symbol=spec.get("cpp_symbol"),
                              files=snapshots)
            if snapshots.paths != snapshots.expected:
                raise ValueError("original source dependencies changed during experiment: " + spec["id"])
        validation = validate_artifacts(output)
        if not validation["ok"]:
            raise ValueError("; ".join(validation["errors"]))

    try:
        # Even malformed manifests are retained rather than discarded.
        retain("manifest.json", Path(manifest_path).read_bytes())
        retain("environment.json", _json_bytes({"platform": platform.platform(), "python": sys.version,
                                                "machine": platform.machine(), "executable": sys.executable}))
        checkpoint()
        manifest = load_manifest(manifest_path)
        if manifest["_files"][str(Path(manifest_path).resolve())] != (output / "manifest.json").read_bytes():
            raise ValueError("manifest changed while freezing")
        report["fingerprint"] = manifest["fingerprint"]
        report["cases"] = [{k: v for k, v in case.items() if k != "buffers"} for case in manifest["cases"]]
        for index, (name, data) in enumerate(manifest["_files"].items()):
            ref = retain("frozen/%04d-%s" % (index, Path(name).name), data)
            ref["original_path"] = name
            originals[name] = ref["sha256"]
        report["status"] = "screening"
        checkpoint()
        integrity()
        serial = 0

        def measure(candidate: dict, phase: str) -> dict:
            nonlocal serial
            rows = []
            # Publish incomplete cases too if interrupted partway through a matrix.
            summary = {"candidate_id": candidate["id"], "cases": rows, "eligible": False, "geomean": None, "verified_gain": False}
            if phase == "screening":
                report["screening"].append(summary)
            else:
                report["confirmation"] = summary
            checkpoint()
            for case in manifest["cases"]:
                for host in case.get("hosts", [case.get("host")]):
                    integrity()
                    request = build_request(manifest, manifest["baseline"], candidate, case)
                    prefix = "%s/%04d" % (phase, serial)
                    serial += 1
                    request_ref = retain(prefix + "-request.json", _json_bytes(request))
                    checkpoint()
                    result = controlled_compare(request, host=host, rounds=manifest.get("rounds", 5))
                    result_ref = retain(prefix + "-result.json", _json_bytes(result))
                    row = {"case_id": case["id"], "host": host, "result": result,
                           "request_artifact": request_ref, "result_artifact": result_ref}
                    rows.append(row)
                    checkpoint()
                    integrity()
                    if result.get("verdict") == "INTERRUPTED":
                        raise KeyboardInterrupt
            summary.update(summarize_matrix(candidate["id"], rows))
            checkpoint()
            return summary

        for candidate in manifest["candidates"]:
            measure(candidate, "screening")
        eligible = [item for item in report["screening"] if item["eligible"]]
        if eligible:
            selected = max(eligible, key=lambda item: item["geomean"])
            report.update(selected_candidate=selected["candidate_id"], status="confirming")
            checkpoint()
            candidate = next(c for c in manifest["candidates"] if c["id"] == selected["candidate_id"])
            confirmation = measure(candidate, "confirmation")
            for initial, fresh in zip(selected["cases"], confirmation["cases"]):
                old = initial["result"].get("measurement") or {}
                new = fresh["result"].get("measurement") or {}
                if (old.get("device", {}).get("registry_id") != new.get("device", {}).get("registry_id") or
                        old.get("provenance") != new.get("provenance")):
                    confirmation["eligible"] = False
                    confirmation["error"] = "device or toolchain changed between screening and confirmation"
            if confirmation["eligible"]:
                integrity()
                report["accepted_candidate"] = candidate["id"]
        if report["accepted_candidate"] is None:
            report["errors"].extend(_missing_evidence(report))
        # Without valid evidence there is no verdict: "rejected" would read as "not faster".
        report.update(status="accepted" if report["accepted_candidate"] else
                      "failed" if report["errors"] else "rejected", ok=not report["errors"])
    except KeyboardInterrupt:
        report.update(status="interrupted", accepted_candidate=None)
        report["errors"].append("experiment interrupted; completed evidence retained")
    except Exception as exc:
        report.update(status="error", accepted_candidate=None)
        report["errors"].append("%s: %s" % (type(exc).__name__, exc))
    checkpoint()
    return report
