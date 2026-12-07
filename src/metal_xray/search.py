"""Preregistered GPU probes, fingerprint-scoped search memory and held-out scoring."""
from __future__ import annotations

import json
import hashlib
import math
import random
import statistics
from pathlib import Path
from typing import Any

from .workload import (_count, _digest, _fingerprint, _load, _number, _object,
                       _reference, _text, _work, analyze_workload)

FAMILIES = frozenset(("simd", "redundant_pass", "allocation", "copy", "layout", "algorithm",
                      "branch", "memory", "dependency", "launch", "fusion", "occupancy",
                      "threadgroup", "precision", "sparsity", "padding"))


def _version(spec: dict) -> None:
    if type(spec.get("version")) is not int or spec["version"] != 1:
        raise ValueError("manifest version must be 1")


def _hypothesis(value: Any) -> dict:
    value = _object(value, "hypothesis")
    for key in ("id", "statement"):
        _text(value.get(key), f"hypothesis.{key}")
    if value.get("family") not in FAMILIES:
        raise ValueError("unsupported hypothesis family")
    return value


def _save(path: Path, value: dict) -> None:
    # Replace reports atomically; a crash must not leave seemingly valid partial JSON.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_reference(value: Any, base: Path) -> tuple[dict, dict]:
    reference = _reference(value, base)
    data, identity = _load(Path(reference["path"]))
    if identity["sha256"] != reference["sha256"]:
        raise ValueError("referenced file changed during import")
    return data, identity


def _prediction(value: Any) -> dict:
    value = _object(value, "prediction")
    if value.get("metric") not in ("gpu_time", "relative_speedup") or value.get("direction") not in ("increase", "decrease"):
        raise ValueError("prediction requires gpu_time/relative_speedup and increase/decrease")
    threshold = _number(value.get("threshold"), "prediction.threshold", True)
    if value["direction"] == "decrease" and threshold >= 1:
        raise ValueError("predicted fractional decrease must be below one")
    return value


def _classify(result: Any, prediction: dict) -> str:
    if not isinstance(result, dict) or result.get("ok") is not True or result.get("eligible") is not True:
        return "inconclusive"
    interval = result.get("uncertainty")
    if not isinstance(interval, dict):
        return "inconclusive"
    try:
        lower = _number(interval.get("lower"), "uncertainty.lower", True)
        upper = _number(interval.get("upper"), "uncertainty.upper", True)
    except ValueError:
        return "inconclusive"
    if lower > upper or interval.get("confidence") != 0.95:
        return "inconclusive"
    if prediction["metric"] == "relative_speedup":
        threshold = 1 + prediction["threshold"] if prediction["direction"] == "increase" else 1 - prediction["threshold"]
        if prediction["direction"] == "increase":
            return "supported" if lower >= threshold else "refuted" if upper < threshold else "inconclusive"
        return "supported" if upper <= threshold else "refuted" if lower > threshold else "inconclusive"
    if prediction["direction"] == "decrease":
        threshold = 1 / (1 - prediction["threshold"])
        return "supported" if lower >= threshold else "refuted" if upper < threshold else "inconclusive"
    threshold = 1 / (1 + prediction["threshold"])
    return "supported" if upper <= threshold else "refuted" if lower > threshold else "inconclusive"


def _effective_candidate(payload: dict, candidate: Any, *, inherit_source: bool = True) -> dict:
    candidate = _object(candidate, "candidate")
    result = {key: value for key, value in candidate.items() if key != "label"}
    result.setdefault("source", payload.get("source", ""))
    if "steps" not in result:
        result.setdefault("function_name", payload.get("function_name", "kernel_main"))
    else:
        if not isinstance(result["steps"], list) or not result["steps"]:
            raise ValueError("candidate steps must be a nonempty array")
        result["steps"] = [dict(_object(step, "step")) for step in result["steps"]]
        for step in result["steps"]:
            if inherit_source:
                step.setdefault("source", result["source"])
            step.setdefault("function_name", payload.get("function_name", "kernel_main"))
    return result


def _pointer(value: Any, pointer: str) -> tuple[Any, Any, Any]:
    if not isinstance(pointer, str) or not pointer.startswith("/") or pointer == "/":
        raise ValueError("independent_variable.path must be a nonempty JSON pointer")
    parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]
    try:
        parent = value
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, list) else parent[part]
        key = int(parts[-1]) if isinstance(parent, list) else parts[-1]
        return parent, key, parent[key]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError("independent variable path is absent from effective candidate") from error


def _validate_intervention(spec: dict, payload: dict) -> None:
    variable = _object(spec.get("independent_variable"), "independent_variable")
    _text(variable.get("name"), "independent_variable.name")
    kind, pointer = variable.get("kind"), variable.get("path")
    if kind not in ("code", "setup", "input"):
        raise ValueError("independent_variable.kind must be code, setup or input")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 2:
        raise ValueError("probe requires exactly two native candidates")
    # A root source edit propagates to inheriting steps only after intervention;
    # materializing those sources first would turn derived changes into variables.
    baseline, intervention = [_effective_candidate(payload, item, inherit_source=pointer != "/source")
                              for item in candidates]
    # JSON clone makes replacing a nested value independent of the original request.
    baseline = json.loads(json.dumps(baseline, allow_nan=False))
    intervention = json.loads(json.dumps(intervention, allow_nan=False))
    parent, key, before = _pointer(baseline, pointer)
    _, _, after = _pointer(intervention, pointer)
    if "baseline" not in variable or "intervention" not in variable:
        raise ValueError("declare independent variable baseline and intervention levels")
    if before != variable["baseline"] or after != variable["intervention"] or before == after:
        raise ValueError("declared changed-variable identity disagrees with payload")
    fields = pointer.split("/")[1:]
    if (fields[0] != "steps" and fields[0] in ("threads", "grid", "constants", "function_name", "dynamic_tg_bytes")
            and any("steps" in candidate for candidate in candidates)):
        raise ValueError("multi-step interventions require an effective step-level pointer")
    field = fields[2] if len(fields) >= 3 and fields[0] == "steps" else fields[0]
    allowed = {"code": {"source", "function_name", "constants"},
               "setup": {"grid", "threads", "dynamic_tg_bytes"}, "input": {"buffers"}}
    if field not in allowed[kind]:
        raise ValueError("independent-variable path does not match declared kind")
    if kind == "input":
        raise ValueError("input probes require candidate-specific native input support; shared-buffer requests cannot isolate input")
    before_execution = _effective_candidate(payload, baseline)
    after_execution = _effective_candidate(payload, intervention)
    unchanged_steps = ("steps" in before_execution and before_execution["steps"] == after_execution.get("steps"))
    parent[key] = after
    if _effective_candidate(payload, baseline) != after_execution:
        raise ValueError("probe changed more than its declared independent variable")
    if unchanged_steps:
        raise ValueError("declared independent variable does not change effective execution")
    if _work(spec.get("work")) != _work(spec.get("intervention_work")):
        raise ValueError("probe requires equal declared work")
    if _work(payload.get("work")) != _work(spec["work"]):
        raise ValueError("payload work disagrees with preregistered work")
    if spec["prediction"]["metric"] != "gpu_time":
        raise ValueError("code/setup probes require the gpu_time prediction metric")


def _validate_input_conditions(spec: dict, payloads: list, inputs: list) -> None:
    variable = _object(spec.get("independent_variable"), "independent_variable")
    _text(variable.get("name"), "independent_variable.name")
    if variable.get("kind") != "input" or spec["prediction"]["metric"] != "relative_speedup":
        raise ValueError("input conditions require relative_speedup, not direct cross-input gpu_time")
    pointer = variable.get("path")
    parts = pointer.split("/") if isinstance(pointer, str) else []
    if len(parts) != 4 or parts[1] != "buffers" or not parts[2].isdigit() or parts[3] != "hex":
        raise ValueError("input path must select /buffers/INDEX/hex")
    work = _work(spec.get("work"))
    if work != _work(spec.get("intervention_work")):
        raise ValueError("input conditions require equal declared work")
    for payload, data in zip(payloads, inputs):
        if _work(payload.get("work")) != work:
            raise ValueError("input payload work differs from preregistration")
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 2:
            raise ValueError("input conditions require two candidates in each request")
        parent, _, value = _pointer(payload, pointer)
        if parent.get("init") != "hex_bytes" or parent.get("writable") is not False:
            raise ValueError("input intervention requires a read-only hex_bytes buffer")
        if not isinstance(value, str) or bytes.fromhex(value) != data or parent.get("size_bytes") != len(data):
            raise ValueError("payload input bytes differ from declared input artifact")
        if any(key in parent for key in ("values", "value", "data_file")):
            raise ValueError("input buffer contains competing initializers")
    if inputs[0] == inputs[1] or len(inputs[0]) != len(inputs[1]):
        raise ValueError("input intervention requires distinct equal-sized input artifacts")
    before = json.loads(json.dumps(payloads[0], allow_nan=False))
    parent, key, _ = _pointer(before, pointer)
    _, _, replacement = _pointer(payloads[1], pointer)
    parent[key] = replacement
    if before != payloads[1]:
        raise ValueError("input conditions changed code, setup or undeclared inputs")


def _relative_measurement(results: list, rounds: int) -> dict:
    combined = {"ok": False, "eligible": False, "uncertainty": None, "relative_speedup": None}
    if any(result.get("ok") is not True or result.get("eligible") is not True for result in results):
        return combined
    logs = []
    for result in results:
        ratios = result.get("paired_ratios")
        if not isinstance(ratios, list) or len(ratios) != rounds:
            return combined
        try:
            logs.append([math.log(_number(value, "paired ratio", True)) for value in ratios])
        except ValueError:
            return combined
    raw = [result.get("measurement", {}) for result in results]
    identities = [(item.get("device", {}).get("registry_id"), item.get("provenance")) for item in raw]
    if not identities[0][0] or not identities[0][1] or identities[0] != identities[1]:
        return combined
    # Each input condition has independent A/A-controlled ABBA rounds. Resample
    # independently: pairing same-numbered rounds would fabricate covariance.
    rng = random.Random(0)
    samples = sorted(math.exp(statistics.mean(rng.choices(logs[1], k=rounds))
                              - statistics.mean(rng.choices(logs[0], k=rounds)))
                     for _ in range(2000))
    estimate = math.exp(statistics.mean(logs[1]) - statistics.mean(logs[0]))
    interval = {"lower": samples[49], "upper": samples[1949], "confidence": 0.95,
                "estimate": estimate, "method": "independent_condition_round_log_bootstrap"}
    return {"ok": True, "eligible": True, "uncertainty": interval, "relative_speedup": estimate}


def run_probe(manifest_path: str | Path, output_dir: str | Path) -> dict:
    """Freeze a native request and preregistration before a controlled comparison."""
    from .measurement import controlled_compare, validate_request

    path = Path(manifest_path).resolve()
    spec, manifest_identity = _load(path)
    _version(spec)
    fingerprint = _fingerprint(spec.get("fingerprint"))
    _hypothesis(spec.get("hypothesis"))
    prediction = _prediction(spec.get("prediction"))
    rounds = _count(spec.get("rounds", 5), "rounds", True)
    if rounds < 5:
        raise ValueError("probe requires at least five rounds")
    host = _text(spec.get("host", "local"), "host")
    input_probe = spec.get("independent_variable", {}).get("kind") == "input"
    payloads, payload_identities, inputs, input_identities = [], [], [], []
    if input_probe:
        references = _object(spec.get("input_payloads"), "input_payloads")
        for condition in ("baseline", "intervention"):
            payload, payload_identity = _load_reference(references.get(condition), path.parent)
            reference = _reference(spec["independent_variable"].get(condition), path.parent)
            data = Path(reference["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != reference["sha256"]:
                raise ValueError("input changed during import")
            payloads.append(payload)
            payload_identities.append(payload_identity)
            inputs.append(data)
            input_identities.append(reference)
        _validate_input_conditions(spec, payloads, inputs)
    else:
        payload, payload_identity = _load_reference(spec.get("payload"), path.parent)
        _validate_intervention(spec, payload)
        payloads, payload_identities = [payload], [payload_identity]
    for payload in payloads:
        validate_request(payload, rounds)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    _save(root / "manifest.json", spec)
    names = ["manifest.json"]
    for index, payload in enumerate(payloads):
        name = "payload-%d.json" % index
        _save(root / name, payload)
        names.append(name)
    for index, data in enumerate(inputs):
        name = "input-%d.bin" % index
        (root / name).write_bytes(data)
        names.append(name)
    artifacts = [{"path": name, "sha256": _digest(root / name)} for name in names]
    report = {"version": 1, "kind": "diagnostic_probe", "status": "running", "ok": False, "fingerprint": fingerprint,
              "manifest": spec, "provenance": {"manifest": manifest_identity, "payloads": payload_identities,
                                             "inputs": input_identities},
              "artifacts": artifacts, "outcome": "inconclusive", "accepted_candidate": None,
              "integrity_verified": False, "measurement": None,
              "limitations": ["Probe support is not production acceptance or proof of a unique causal mechanism.",
                              "Fixed work and API/device/toolchain association are caller-attested.",
                              "Preregistration is frozen before this run; external chronology is not verified.",
                              "GPU timestamps are not CPU PMU or end-to-end application speedups."]}
    if input_probe:
        report["limitations"].append("Input-conditioned relative speedup is effect modification, not direct cross-input latency or a unique causal explanation.")
    _save(root / "results.json", report)
    try:
        measurements = []
        for payload in payloads:
            for reference in artifacts:
                _reference(reference, root)
            # Execute the already validated snapshot, never newly loaded bytes
            # that could differ from the preregistered input between checks.
            measurements.append(controlled_compare(payload, host=host, rounds=rounds))
            report["conditions"] = measurements
            _save(root / "results.json", report)
            for reference in artifacts:
                _reference(reference, root)
            if measurements[-1].get("verdict") == "INTERRUPTED" or measurements[-1].get("ok") is not True:
                break
        interrupted = any(result.get("verdict") == "INTERRUPTED" for result in measurements)
        report["measurement"] = (_relative_measurement(measurements, rounds)
                                 if input_probe and len(measurements) == 2 else measurements[-1])
        valid = not interrupted and len(measurements) == len(payloads) and report["measurement"].get("ok") is True
        report.update(status="interrupted" if interrupted else "completed" if valid else "failed",
                      ok=valid, integrity_verified=True,
                      outcome=_classify(report["measurement"], prediction) if valid else "inconclusive")
    except KeyboardInterrupt:
        report.update(status="interrupted", ok=False, error="probe interrupted")
    except (OSError, ValueError, RuntimeError) as error:
        report.update(status="failed", error=str(error))
        _save(root / "results.json", report)
        raise
    _save(root / "results.json", report)
    return report


def _probe(reference: dict, base: Path, fingerprint: dict) -> tuple[dict, dict]:
    report, identity = _load_reference(reference, base)
    if (report.get("kind") != "diagnostic_probe" or report.get("status") != "completed"
            or report.get("fingerprint") != fingerprint or report.get("integrity_verified") is not True):
        raise ValueError("probe provenance, completion or fingerprint mismatch")
    root = Path(identity["path"]).parent
    manifest, _ = _load(root / "manifest.json")
    input_probe = manifest.get("independent_variable", {}).get("kind") == "input"
    expected = {"manifest.json", "payload-0.json"}
    if input_probe:
        expected.update(("payload-1.json", "input-0.bin", "input-1.bin"))
    files = report.get("artifacts")
    if not isinstance(files, list) or {item.get("path") for item in files} != expected or len(files) != len(expected):
        raise ValueError("probe is missing frozen artifacts")
    for item in files:
        _reference(item, root)
    payload, _ = _load(root / "payload-0.json")
    if manifest != report.get("manifest") or _fingerprint(manifest.get("fingerprint")) != fingerprint:
        raise ValueError("probe manifest identity mismatch")
    _version(manifest)
    _hypothesis(manifest.get("hypothesis"))
    _prediction(manifest.get("prediction"))
    if input_probe:
        other, _ = _load(root / "payload-1.json")
        inputs = [(root / ("input-%d.bin" % index)).read_bytes() for index in range(2)]
        for condition, data in zip(("baseline", "intervention"), inputs):
            if hashlib.sha256(data).hexdigest() != manifest["independent_variable"][condition]["sha256"].lower():
                raise ValueError("retained input identity mismatch")
        _validate_input_conditions(manifest, [payload, other], inputs)
        conditions = report.get("conditions")
        if not isinstance(conditions, list) or len(conditions) != 2:
            raise ValueError("input probe is missing condition measurements")
        report["measurement"] = _relative_measurement(conditions, manifest.get("rounds", 5))
    else:
        _validate_intervention(manifest, payload)
    if _count(manifest.get("rounds", 5), "rounds") < 5:
        raise ValueError("probe has insufficient rounds")
    report["outcome"] = _classify(report.get("measurement"), manifest["prediction"])
    identity["execution_sha256"] = _canonical_digest({
        "kind": "diagnostic_probe", "fingerprint": fingerprint,
        "payloads": [payload, other] if input_probe else [payload],
        "measurements": report["conditions"] if input_probe else report.get("measurement"),
    })
    return report, identity


def _experiment(reference: dict, base: Path, fingerprint: dict) -> tuple[dict, dict]:
    from .experiments import validate_artifacts

    report, identity = _load_reference(reference, base)
    _version(report)
    if report.get("fingerprint") != fingerprint:
        raise ValueError("experiment fingerprint mismatch")
    validation = validate_artifacts(identity["path"])
    if not isinstance(validation, dict) or validation.get("ok") is not True:
        raise ValueError("experiment artifact provenance failed validation")
    screening = report.get("screening")
    if not isinstance(screening, list):
        raise ValueError("experiment is missing attempted candidates")
    root = Path(identity["path"]).parent
    manifest_refs = [ref for ref in report["artifacts"] if ref["path"] == "manifest.json"]
    if len(manifest_refs) != 1:
        raise ValueError("experiment is missing retained manifest")
    manifest, _ = _load_reference(manifest_refs[0], root)
    if _fingerprint(manifest.get("fingerprint")) != fingerprint:
        raise ValueError("retained experiment manifest fingerprint mismatch")
    report["manifest"] = manifest
    indexed = {(ref["path"], ref["sha256"]) for ref in report["artifacts"]}
    matrices = screening + ([report["confirmation"]] if report.get("confirmation") else [])
    for matrix in matrices:
        for case in matrix.get("cases", []):
            reference = case.get("result_artifact", {})
            if (reference.get("path"), reference.get("sha256")) not in indexed:
                raise ValueError("case result is not a retained experiment artifact")
            result, _ = _load_reference(reference, root)
            if result != case.get("result"):
                raise ValueError("case result disagrees with retained measurement")
    identity["execution_sha256"] = _execution_identity(report)
    return report, identity


def _canonical_digest(value: Any) -> str:
    """Hash semantic JSON values rather than a file's spelling or location."""
    def normalize(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: normalize(value) for key, value in item.items()}
        if isinstance(item, list):
            return [normalize(value) for value in item]
        if isinstance(item, float) and item.is_integer():
            return int(item)
        return item

    return hashlib.sha256(json.dumps(normalize(value), sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _execution_identity(report: dict) -> str:
    """Identify retained executions independently of report formatting/location."""
    manifest_hashes = {ref["sha256"] for ref in report["artifacts"] if ref["path"] == "manifest.json"}
    source_hashes = sorted({ref["sha256"] for ref in report["artifacts"]
                            if ref["path"].startswith("frozen/") and ref["sha256"] not in manifest_hashes})

    def matrix(value: dict) -> dict:
        cases = [{"case_id": row["case_id"], "host": row["host"], "result": row["result"]}
                 for row in value.get("cases", [])]
        cases.sort(key=lambda row: (row["case_id"], row["host"]))
        return {"candidate_id": value["candidate_id"], "cases": cases}

    execution = {"fingerprint": report["fingerprint"], "source_hashes": source_hashes,
                 "screening": sorted((matrix(row) for row in report["screening"]), key=lambda row: row["candidate_id"]),
                 "confirmation": matrix(report["confirmation"]) if report.get("confirmation") else None}
    return _canonical_digest(execution)


def _history_candidate(report: dict, candidate_id: str) -> dict:
    from .experiments import summarize_matrix

    candidates = [row for row in report["screening"] if row.get("candidate_id") == candidate_id]
    if len(candidates) != 1 or not candidates[0].get("cases"):
        raise ValueError("candidate is absent, duplicated or was not attempted")
    if candidate_id not in {item["id"] for item in report["manifest"]["candidates"]}:
        raise ValueError("candidate is absent from retained manifest")
    row = candidates[0]
    expected = {(case["id"], host) for case in report["manifest"]["cases"]
                for host in case.get("hosts", [case.get("host")])}

    def complete(matrix: dict) -> bool:
        cases = matrix.get("cases", [])
        return (len(cases) == len(expected) and {(case["case_id"], case["host"]) for case in cases} == expected
                and all(case.get("result", {}).get("ok") is True for case in cases))

    confirmation = report.get("confirmation")
    screening_summary = summarize_matrix(candidate_id, row["cases"])
    confirmed_summary = (summarize_matrix(candidate_id, confirmation["cases"])
                         if isinstance(confirmation, dict) and complete(confirmation) else {})
    confirmed = (report.get("ok") is True and report.get("status") == "accepted"
                 and report.get("accepted_candidate") == candidate_id
                 and complete(row) and screening_summary["eligible"]
                 and isinstance(confirmation, dict) and confirmation.get("candidate_id") == candidate_id
                 and confirmed_summary.get("eligible") is True)
    regressed = any(isinstance(case.get("result"), dict)
                    and case["result"].get("verdict") == "REGRESSION" for case in row["cases"])
    return {"candidate_id": candidate_id, "confirmed_win": confirmed,
            "outcome": "confirmed_win" if confirmed else "measured_regression" if regressed else "not_confirmed",
            "geomean": confirmed_summary.get("geomean") if confirmed else screening_summary.get("geomean")}


def _array(value: Any, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def rank_hypotheses(manifest_path: str | Path) -> dict:
    """Prioritize explicit evidence references; never infer causality from opcodes."""
    path = Path(manifest_path).resolve()
    spec, identity = _load(path)
    _version(spec)
    fingerprint = _fingerprint(spec.get("fingerprint"))
    records, rejected = {}, []
    for source, plural in (("telemetry", "telemetry"), ("probe", "probes"), ("history", "history")):
        for reference in _array(spec.get(plural, []), plural):
            reference = _object(reference, "evidence reference")
            key = (source, _text(reference.get("id"), "evidence.id"))
            if key in records:
                raise ValueError("duplicate evidence IDs")
            # Invalid evidence remains explicit and cannot increase confidence.
            try:
                if source == "telemetry":
                    verified = _reference(reference, path.parent)
                    record = analyze_workload(verified["path"])
                    provenance = record["provenance"]["import"]
                    if provenance["sha256"] != verified["sha256"] or record.get("fingerprint") != fingerprint:
                        raise ValueError("telemetry identity or fingerprint mismatch")
                    histograms = {name: {**item, "bins": sorted(item["bins"], key=_canonical_digest)}
                                  for name, item in record["histograms"].items()}
                    provenance["execution_sha256"] = _canonical_digest({
                        "kind": "workload_telemetry", "fingerprint": fingerprint,
                        "artifacts": {name: record["provenance"][name]["sha256"]
                                      for name in ("source", "workload", "artifact")},
                        "counters": record["counters"], "histograms": histograms,
                        "work": record.get("work"),
                    })
                elif source == "probe":
                    record, provenance = _probe(reference, path.parent, fingerprint)
                else:
                    record, provenance = _experiment(reference, path.parent, fingerprint)
                records[key] = (record, provenance)
            except (OSError, ValueError, KeyError, TypeError) as error:
                records[key] = None
                rejected.append({"source": source, "id": key[1], "reason": str(error)})
    rows, seen = [], set()
    for hypothesis in _array(spec.get("hypotheses"), "hypotheses"):
        hypothesis = _hypothesis(hypothesis)
        if hypothesis["id"] in seen:
            raise ValueError("duplicate hypothesis IDs")
        seen.add(hypothesis["id"])
        score, used, unusable, counted = 0, [], [], set()
        for reference in _array(hypothesis.get("evidence", []), "hypothesis.evidence"):
            reference = _object(reference, "hypothesis evidence")
            key = (reference.get("source"), reference.get("id"))
            record = records.get(key)
            if not record or not isinstance(reference.get("reason"), str) or not reference["reason"].strip():
                unusable.append(reference)
                continue
            record, provenance = record
            weight, finding = 0, None
            if key[0] == "telemetry":
                metric = reference.get("metric")
                try:
                    if not isinstance(metric, str) or not metric.startswith(("counters.", "histograms.")):
                        raise ValueError("telemetry requires an explicit counter/histogram metric")
                    value = record
                    for part in metric.split("."):
                        value = value.get(part) if isinstance(value, dict) else None
                    minimum = _number(reference.get("minimum", 1), "minimum", True)
                    if _number(value, "telemetry value") >= minimum:
                        weight, finding = 1, {"metric": metric, "value": value, "minimum": minimum}
                except ValueError:
                    pass
            elif key[0] == "probe":
                bound = record["manifest"]["hypothesis"]
                if all(bound.get(field) == hypothesis.get(field) for field in ("id", "family", "statement")):
                    finding = record["outcome"]
                    weight = {"supported": 2, "refuted": -2}.get(finding, 0)
            else:
                candidate_id = reference.get("candidate_id", hypothesis["id"])
                manifest = record.get("manifest", {})
                candidates = manifest.get("candidates", [])
                candidate = next((item for item in candidates if item.get("id") == candidate_id), None)
                bound = candidate.get("hypothesis") if candidate else None
                if (bound == hypothesis["statement"] and candidate.get("family", hypothesis["family"]) == hypothesis["family"]):
                    try:
                        finding = _history_candidate(record, candidate_id)
                        weight = {"confirmed_win": 1, "measured_regression": -1}.get(finding["outcome"], 0)
                    except ValueError:
                        pass
            evidence_identity = provenance.get("execution_sha256", provenance["sha256"])
            if finding is None:
                unusable.append(reference)
            elif evidence_identity not in counted:
                counted.add(evidence_identity)
                score += weight
                used.append({**reference, "weight": weight, "finding": finding, "provenance": provenance})
        rows.append({"id": hypothesis["id"], "family": hypothesis["family"], "statement": hypothesis["statement"],
                     "score": score, "status": "worth_probing" if score > 0 else "contradicted" if score < 0 else "unsupported",
                     "evidence": used, "unusable_evidence": unusable})
    rows.sort(key=lambda row: (-row["score"], row["id"]))
    return {"version": 1, "kind": "hypothesis_ranking", "fingerprint": fingerprint, "provenance": identity,
            "ranked": rows, "rejected_evidence": rejected,
            "limitations": ["Scores prioritize probes; they are not probabilities or causal confidence.",
                            "Opcode presence alone supplies no evidence; scope is caller-attested.",
                            "Rejected experiments remain scoped evidence, never a global blacklist."]}


def _leakage_keys(report: dict, identity: dict) -> set:
    keys = {("execution", identity["execution_sha256"]), ("workload", report["fingerprint"]["workload"])}
    for reference in report.get("artifacts", []):
        # Host environment metadata is shared infrastructure, not held-out input.
        if reference["path"].startswith("frozen/") or reference["path"].endswith("-request.json"):
            keys.add(("artifact", reference["sha256"]))
    return keys


def evaluate_search(manifest_path: str | Path) -> dict:
    """Score declared held-out labels without re-running GPUs or changing acceptance."""
    path = Path(manifest_path).resolve()
    spec, identity = _load(path)
    _version(spec)
    fingerprint = _fingerprint(spec.get("fingerprint"))
    limit = _count(_object(spec.get("search_budget"), "search_budget").get("max_candidates"),
                   "search_budget.max_candidates", True)
    training_keys, provenance = set(), []
    for reference in _array(spec.get("ranking_history", []), "ranking_history"):
        # Workload differs across holdout/training, but device/toolchain/API must match.
        raw, ref_identity = _load_reference(reference, path.parent)
        scope = _fingerprint(raw.get("fingerprint"))
        if any(scope[key] != fingerprint[key] for key in ("device", "toolchain", "api")):
            raise ValueError("ranking history device/toolchain/API fingerprint mismatch")
        report, ref_identity = _experiment(reference, path.parent, scope)
        training_keys.update(_leakage_keys(report, ref_identity))
        provenance.append(ref_identity)
    rows, ids, attempts, reports = [], set(), set(), {}
    holdout = _array(spec.get("holdout"), "holdout")
    if not holdout:
        raise ValueError("evaluation requires nonempty held-out known fixes/regressions")
    for case in holdout:
        case = _object(case, "holdout case")
        name = _text(case.get("id"), "holdout.id")
        if name in ids or case.get("label") not in ("fix", "regression"):
            raise ValueError("holdout IDs must be unique with labels fix/regression")
        ids.add(name)
        report, ref_identity = _experiment(case.get("result"), path.parent, fingerprint)
        if training_keys & _leakage_keys(report, ref_identity):
            raise ValueError("ranking history overlaps held-out workload or artifacts")
        candidate_id = _text(case.get("candidate_id"), "candidate_id")
        attempt = (ref_identity["execution_sha256"], candidate_id)
        if attempt in attempts:
            raise ValueError("duplicate held-out candidate attempt")
        attempts.add(attempt)
        reports[ref_identity["execution_sha256"]] = report
        evidence = _history_candidate(report, candidate_id)
        rows.append({"id": name, "label": case["label"], **evidence, "provenance": ref_identity})
    all_attempts = {(digest, candidate["candidate_id"]) for digest, report in reports.items()
                    for candidate in report["screening"] if candidate.get("cases")}
    if all_attempts != attempts:
        raise ValueError("holdout must label every attempted candidate, including rejected candidates")
    recommendations = _array(spec.get("recommendations", []), "recommendations")
    if (any(not isinstance(item, str) for item in recommendations)
            or len(set(recommendations)) != len(recommendations) or not set(recommendations) <= ids):
        raise ValueError("recommendations must be unique held-out IDs")
    wins = [row for row in rows if row["confirmed_win"] and row["label"] == "fix"]
    false = [row["id"] for row in rows if row["id"] in recommendations
             and (row["label"] != "fix" or not row["confirmed_win"])]
    escaped = [row["id"] for row in rows if row["label"] == "regression" and row["confirmed_win"]]
    return {"version": 1, "kind": "held_out_evaluation", "fingerprint": fingerprint, "provenance": identity,
            "ranking_history": provenance, "attempted_candidates": len(rows), "confirmed_wins": len(wins),
            "confirmed_wins_per_attempt": len(wins) / len(rows), "false_recommendations": false,
            "escaped_regressions": escaped, "false_recommendation_count": len(false),
            "escaped_regression_count": len(escaped),
            "search_budget": {"max_candidates": limit, "used_candidates": len(rows), "exceeded": len(rows) > limit},
            "results": rows, "measured_gains": [{"id": row["id"], "geomean": row["geomean"]} for row in wins],
            "limitations": ["Known labels and predeclaration are caller-asserted; chronology is not verified.",
                            "Evaluation does not change experiment acceptance or train on holdout labels."]}
