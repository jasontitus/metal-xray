"""A/A-controlled GPU timestamps, not CPU PMU or end-to-end wall timing.

``work`` attests equal fixed operations (optional bytes/tokens) per dispatch.
``execution`` declares idempotence and reset: before_sample or before_dispatch.
Controls and acceptance never request instrumented counter dispatches.
"""
from __future__ import annotations

import copy
import math
import random
import re
import statistics
from typing import Any

from .msl_source import mask_comments, mask_noncode


DTYPE_BYTES = {"f16": 2, "bf16": 2, "f32": 4, "i8": 1, "u8": 1,
               "i16": 2, "u16": 2, "i32": 4, "u32": 4, "i64": 8, "u64": 8}


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


_STANDARD_METAL_HEADERS = frozenset({
    "metal_stdlib", "metal_math", "metal_simdgroup", "metal_simdgroup_matrix",
    "metal_integer", "metal_compute", "metal_atomic", "metal_pack", "metal_common",
    "metal_relational", "metal_types", "metal_numeric", "metal_packed_numeric",
    "metal_packed_vector", "metal_type_traits", "metal_utility", "metal_uniform",
    "metal_quadgroup", "metal_matrix", "metal_geometric", "metal_limits",
    "metal_logging", "metal_tensor", "metal_cooperative_tensor", "metal_array",
    "metal_assert", "metal_config", "metal_extended_vector", "metal_functional",
    "metal_initializer_list", "metal_new", "metal_texture", "metal_tuple",
    "metal_visible_function_table", "metal_command_buffer",
    "MetalPerformancePrimitives/MetalPerformancePrimitives.h",
})

def validate_source(text: str) -> None:
    """Require self-contained MSL except identified Apple standard Metal headers."""
    if not isinstance(text, str):
        raise ValueError("Metal source must be text")
    # Inspect inactive branches too: later specialization must not unfreeze a
    # dependency. Preserve comment newlines so directives cannot disappear.
    plain = text.replace("??=", "#").replace("??/", "\\")
    plain = re.sub(r"\\\r?\n", "", plain)
    code = mask_noncode(plain)
    plain = mask_comments(plain)
    marker = r"(?:#|%:)"
    directive = r"\s*" + marker + r"\s*(include|include_next|import|embed)\b"
    standard = re.compile(r"\s*" + marker + r"\s*include\s*<([A-Za-z0-9_./]+)>\s*")
    for line, code_line in zip(plain.splitlines(), code.splitlines()):
        if re.match(directive, line) and re.match(directive, code_line):
            match = standard.fullmatch(line)
            if match is None or match.group(1) not in _STANDARD_METAL_HEADERS:
                raise ValueError("mutable or unresolved source include dependency; provide self-contained MSL")
    if re.search(r"\b__has_include(?:_next)?\b", code):
        raise ValueError("conditional/external include dependencies are unsupported")

def validate_request(payload: dict, rounds: int) -> None:
    """Reject requests that cannot establish same-input, fixed-work parity."""
    if not isinstance(payload, dict):
        raise ValueError("request must be an object")
    if type(rounds) is not int or rounds < 5:
        raise ValueError("at least five complete rounds are required")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 2:
        raise ValueError("exactly baseline and candidate are required")
    if "source" in payload:
        validate_source(payload["source"])
    for candidate in candidates:
        if not isinstance(candidate, dict) or any(k in candidate for k in ("buffers", "work", "execution", "repeats_per_cb")):
            raise ValueError("candidates must share buffers, fixed work and repetition semantics")
        if "source" in candidate:
            validate_source(candidate["source"])
        steps = candidate.get("steps", [])
        if not isinstance(steps, list) or any(not isinstance(step, dict) for step in steps):
            raise ValueError("candidate steps must be a list of dispatch objects")
        for step in steps:
            if "source" in step:
                validate_source(step["source"])
    work = payload.get("work", {})
    if work.get("fixed") is not True or not _positive(work.get("operations")):
        raise ValueError("work requires fixed:true and positive operations per dispatch")
    for key in ("bytes", "tokens"):
        if key in work and not _positive(work[key]):
            raise ValueError("work.%s must be positive" % key)
    execution = payload.get("execution", {})
    if type(execution.get("idempotent")) is not bool or execution.get("reset") not in ("before_sample", "before_dispatch"):
        raise ValueError("execution requires idempotent:boolean and reset:before_sample|before_dispatch")
    repeats = payload.get("repeats_per_cb", 1)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats_per_cb must be a positive integer")
    if repeats > 1 and not execution["idempotent"] and execution["reset"] != "before_dispatch":
        raise ValueError("non-idempotent repeated dispatches require before_dispatch reset")
    count, slot = payload.get("check_elements"), payload.get("check_buffer_index")
    if type(count) is not int or count < 1 or type(slot) is not int or slot < 0:
        raise ValueError("explicit positive check_elements and output binding slot are required")
    width = DTYPE_BYTES.get(payload.get("check_dtype"))
    if width is None:
        raise ValueError("unsupported or missing check_dtype")
    buffers = payload.get("buffers", [])
    slots = [b.get("binding_index", i) for i, b in enumerate(buffers)]
    if any(type(s) is not int or s < 0 for s in slots) or len(set(slots)) != len(slots) or slot not in slots:
        raise ValueError("buffer binding slots must be unique and contain the checked output")
    output = buffers[slots.index(slot)]
    if output.get("writable", True) is not True or output.get("size_bytes", 0) < count * width:
        raise ValueError("correctness extent exceeds writable output buffer")
    if payload.get("reference_index", 0) != 0:
        raise ValueError("baseline must be reference_index zero")


def _execute(payload: dict, host: str) -> dict:
    # Lazy import: autotuning callers may themselves import this module.
    from .autotuner import run_probe_local, run_probe_on_remote_mac
    return run_probe_local(payload) if host == "local" else run_probe_on_remote_mac(host, payload)


def paired_uncertainty(ratios: list, *, robust: bool = False) -> dict:
    """Deterministic percentile bootstrap of complete round log ratios.

    ``robust`` bootstraps the median instead of the mean; with at least seven
    rounds one cold-start outlier no longer widens the control interval.
    """
    if len(ratios) < 5 or not all(_positive(x) for x in ratios):
        raise ValueError("five positive paired round ratios are required")
    logs = [math.log(x) for x in ratios]
    rng = random.Random(0)
    n = len(logs)
    center = statistics.median if robust else statistics.mean
    samples = sorted(math.exp(center([logs[rng.randrange(n)] for _ in range(n)]))
                     for _ in range(4096))
    return {"lower": samples[102], "upper": samples[3993], "confidence": 0.95,
            "method": "paired_round_log_median_bootstrap" if robust else "paired_round_log_bootstrap",
            "rounds": n, "estimate": math.exp(center(logs))}


def _inspect(raw: dict, rounds: int, check_elements: int, max_cv: float) -> dict:
    if raw.get("ok") is not True:
        raise ValueError("native execution failed: %s" % raw.get("error", "unavailable"))
    provenance = raw.get("provenance", {})
    for key in ("runner_sha256", "runner_source_sha256"):
        digest = provenance.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("runner provenance hash unavailable: " + key)
    if not provenance.get("compiler") or not provenance.get("sdk"):
        raise ValueError("compiler/SDK provenance unavailable")
    results = raw.get("results", [])
    if len(results) != 2 or any(r.get("ok") is not True or r.get("timing_ok") is not True or
                               r.get("parity_ok") is not True or r.get("total_checked_elems", 0) < check_elements or
                               r.get("oob_write_count", 0) != 0 or r.get("guard_corrupted_bytes", 0) != 0
                               for r in results):
        raise ValueError("correctness or execution status failed")
    device = raw.get("device", {})
    if not device.get("registry_id") or not device.get("name"):
        raise ValueError("device identity unavailable")
    if any(device.get(k) != "nominal" for k in ("thermal_state_before", "thermal_state_after")):
        raise ValueError("thermal state unavailable or non-nominal")
    if device.get("low_power_mode") is not False:
        raise ValueError("low-power state unavailable or enabled")
    ordered = raw.get("ordered_samples", [])
    if any(row.get("phase") not in ("measurement", "warmup") or row.get("ok") is not True or
           row.get("error") is not None or not _positive(row.get("gpu_us")) for row in ordered):
        raise ValueError("failed or malformed ordered sample")
    if any(any(type(row.get(key)) is not int for key in ("round", "position", "candidate_index")) for row in ordered):
        raise ValueError("ordered sample coordinates must be integers")
    rows = [row for row in ordered if row["phase"] == "measurement"]
    if len(rows) != 4 * rounds:
        raise ValueError("incomplete paired measurement rounds")
    ratios, values = [], [[], []]
    for r in range(rounds):
        order = (0, 1, 1, 0) if r % 2 == 0 else (1, 0, 0, 1)
        pair = [[], []]
        for position, candidate in enumerate(order):
            row = rows[4 * r + position]
            if (row.get("round"), row.get("position"), row.get("candidate_index")) != (r, position, candidate):
                raise ValueError("raw sample order is not complete ABBA/BAAB")
            pair[candidate].append(row["gpu_us"])
            values[candidate].append(row["gpu_us"])
        ratios.append(statistics.mean(pair[0]) / statistics.mean(pair[1]))
    for i, result in enumerate(results):
        if result.get("samples_us") != values[i]:
            raise ValueError("per-result samples disagree with ordered raw samples")
    cvs = [statistics.pstdev(v) / statistics.mean(v) for v in values]
    if max(cvs) > max_cv:
        raise ValueError("GPU timestamp variability exceeds noise gate")
    return {"uncertainty": paired_uncertainty(ratios), "paired_ratios": ratios,
            "noise_cv": cvs, "median_gpu_us": [statistics.median(v) for v in values],
            "device_identity": [device["name"], device["registry_id"]], "provenance": provenance}


def controlled_compare(payload: dict, *, host: str = "local", rounds: int = 5) -> dict:
    """Compare exactly two candidates with fresh baseline A/A before and after.

    ``eligible`` means all evidence/control gates passed, not necessarily a win.
    ``gpu_speedup`` is the paired GPU-duration ratio;
    no process wall-clock or hardware counter speedup is asserted.
    """
    report = {"ok": False, "eligible": False, "verdict": "INVALID_REQUEST", "gpu_speedup": None,
              "uncertainty": None, "controls": {}, "measurement": None, "host": host,
              "evidence_kind": "gpu_command_buffer_timestamps", "limitations": [
                  "GPU timestamps only; not CPU PMU, GPU counters, or end-to-end wall time.",
                  "A/A and thermal gates constrain observed noise, not proof of exclusive GPU access.",
                  "Bootstrap intervals do not remove systematic bias or multiple-selection bias.",
                  "Work equivalence and input association are caller attestations; parity checks the declared extent."]}
    try:
        validate_request(payload, rounds)
    except (ValueError, TypeError, AttributeError) as exc:
        report["error"] = str(exc)
        return report
    request = copy.deepcopy(payload)
    request.update(mode="sweep", abba_rounds=rounds, reference_index=0,
                   repeats_per_cb=payload.get("repeats_per_cb", 1),
                   idempotent=payload["execution"]["idempotent"],
                   reset_between_repetitions=payload["execution"]["reset"] == "before_dispatch")
    for key in ("diagnostic_counters", "counter_set", "counters"):
        request.pop(key, None)
    report["diagnostics"] = {"counter_collection": "not_requested_in_acceptance"}
    report["request"] = request
    aa = copy.deepcopy(request)
    aa["candidates"] = [copy.deepcopy(request["candidates"][0]), copy.deepcopy(request["candidates"][0])]
    inspected = {}
    try:
        for phase, native_request in (("before", aa), ("measurement", request), ("after", aa)):
            raw = _execute(copy.deepcopy(native_request), host)
            if phase == "measurement":
                report["measurement"] = raw
            else:
                report["controls"][phase] = {"raw": raw}
            if raw.get("error_kind") == "interrupt":
                raise KeyboardInterrupt
            info = _inspect(raw, rounds, request["check_elements"], 0.08 if phase == "measurement" else 0.05)
            inspected[phase] = info
            if phase != "measurement":
                report["controls"][phase].update(info)
                if info["uncertainty"]["lower"] < 0.98 or info["uncertainty"]["upper"] > 1.02:
                    raise ValueError("A/A control ratio outside [0.98,1.02]")
        identities = [x["device_identity"] for x in inspected.values()]
        if any(identity != identities[0] for identity in identities[1:]):
            raise ValueError("device identity changed between controls and measurement")
        if any(info["provenance"] != inspected["before"]["provenance"] for info in inspected.values()):
            raise ValueError("runner/compiler provenance changed between controls and measurement")
        expected = payload.get("expected_device")
        if expected and expected != identities[0][0]:
            raise ValueError("actual device does not match declared matrix device")
        before = statistics.mean(inspected["before"]["median_gpu_us"])
        after = statistics.mean(inspected["after"]["median_gpu_us"])
        if not 0.95 <= before / after <= 1.05:
            raise ValueError("baseline temporal drift exceeds five percent")
        info = inspected["measurement"]
        uncertainty = info["uncertainty"]
        floor = max(1.0, *(inspected[p]["uncertainty"]["upper"] for p in ("before", "after")),
                    *(1 / inspected[p]["uncertainty"]["lower"] for p in ("before", "after")))
        verdict = "GPU_TIMESTAMP_VERIFIED_FASTER" if uncertainty["lower"] > floor else (
            "REGRESSION" if uncertainty["upper"] < 1 / floor else "INCONCLUSIVE")
        work = payload["work"]
        normalized = []
        for us in info["median_gpu_us"]:
            row = {"gpu_us_per_operation": us / work["operations"]}
            for unit in ("bytes", "tokens"):
                if unit in work:
                    row[unit + "_per_second"] = work[unit] * 1e6 / us
            normalized.append(row)
        report.update(ok=True, eligible=True, verdict=verdict, gpu_speedup=uncertainty["estimate"],
                      uncertainty=uncertainty, paired_ratios=info["paired_ratios"],
                      control_noise_floor=floor, normalized=normalized, work=work)
    except KeyboardInterrupt:
        report.update(verdict="INTERRUPTED", error="measurement interrupted")
    except Exception as exc:
        # Native subprocess/JSON failures are evidence failures, never replacement samples.
        report.update(verdict="EVIDENCE_FAILED", error="%s: %s" % (type(exc).__name__, exc))
    return report
