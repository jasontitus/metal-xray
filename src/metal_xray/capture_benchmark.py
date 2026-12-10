"""Controlled frozen-capture GPU replay; never a served-performance claim."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import tempfile

from . import capture as capture_api
from .measurement import _inspect


def _evaluate(raw, *, rounds, coverage, provenance, candidate_supplied,
              expected_tolerance=None, expected_math_mode=None, math_mode_override_note=False):
    expected_mode = "typed_tolerance" if expected_tolerance is not None else "byte_exact"
    limitations = [
        "Isolated replay, not served latency, throughput, or production scheduling.",
        ("Typed numeric tolerance applied to declared output buffers; not byte-exact."
         if expected_tolerance is not None
         else "Exact allocation bytes include padding; no tensor semantics are inferred."),
        "Per-step checkpoints split replay command buffers and change scheduling.",
        "A/A and thermal gates do not establish exclusive GPU access.",
        "Bootstrap intervals do not remove systematic or selection bias.",
    ]
    if math_mode_override_note and expected_math_mode is not None:
        limitations.append(
            f"Compile math_mode overridden to '{expected_math_mode}' (differs from captured mode); applied symmetrically to baseline and candidate."
        )
    report = {"ok": False, "eligible": False, "verdict": "EVIDENCE_FAILED",
              "gpu_speedup": None, "uncertainty": None, "controls": {},
              "measurement": None, "raw": raw,
              "correctness_mode": expected_mode, "tolerance": expected_tolerance,
              "observed_error": None, "effective_compile_options": None,
              "evidence_kind": "captured_window_gpu_command_buffer_timestamps",
              "limitations": limitations}
    try:
        if raw.get("ok") is not True or raw.get("correctness_eligible") is not True:
            raise ValueError(raw.get("error", "native replay correctness failed"))
        mode, tol = capture_api.verify_tolerance_contract(raw, expected_tolerance)
        eff_opts = capture_api.verify_effective_compile_options(raw, expected_math_mode)
        obs_err = capture_api.validate_observed_error(raw["observed_error"])
        report["correctness_mode"] = mode
        report["tolerance"] = tol
        report["observed_error"] = obs_err
        report["effective_compile_options"] = eff_opts
        benchmark = raw["benchmark"]
        if benchmark.get("rounds") != rounds or benchmark.get("candidate_supplied") is not candidate_supplied:
            raise ValueError("native benchmark request identity mismatch")
        extent = sum(coverage.values())
        inspected = {}
        for phase in ("before", "measurement", "after"):
            native = benchmark["phases"][phase]
            rows = native["ordered_samples"]
            for row in rows:
                if (row.get("correctness_eligible") is not True or row.get("timing_ok") is not True
                        or row.get("mismatch_count") != 0 or row.get("bytes_checked") != extent):
                    raise ValueError("sample correctness coverage or GPU timing failed")
                if any(row.get(key) != "nominal" for key in ("thermal_state_before", "thermal_state_after")):
                    raise ValueError("sample thermal state unavailable or non-nominal")
                checks = row.get("step_results", [])
                if len(checks) != len(coverage) or any(
                    type(check.get("step")) is not int or check.get("ok") is not True
                    or check.get("mismatch_count") != 0
                    or check.get("bytes_checked") != coverage.get(check["step"])
                    for check in checks
                ) or len({check["step"] for check in checks}) != len(coverage):
                    raise ValueError("sample step oracle coverage mismatch")
            # Reuse the timestamp order, noise, device and paired uncertainty gates.
            # The adapter's extent unit is bytes, not tensor elements.
            adapted = {"ok": True, "device": native["device"], "provenance": provenance,
                       "ordered_samples": rows, "results": [
                           {"ok": True, "timing_ok": True, "parity_ok": True,
                            "total_checked_elems": extent,
                            "samples_us": [row["gpu_us"] for row in rows
                                           if row["candidate_index"] == index and row["phase"] == "measurement"]}
                           for index in range(2)]}
            info = _inspect(adapted, rounds, extent, 0.08 if phase == "measurement" else 0.05)
            inspected[phase] = info
            if phase == "measurement":
                report["measurement"] = {"raw": native, **info}
            else:
                report["controls"][phase] = {"raw": native, **info}
                interval = info["uncertainty"]
                if interval["lower"] < 0.98 or interval["upper"] > 1.02:
                    raise ValueError("A/A control ratio outside [0.98,1.02]")
        if any(info["device_identity"] != inspected["before"]["device_identity"] for info in inspected.values()):
            raise ValueError("device identity changed between controls and measurement")
        before = statistics.mean(inspected["before"]["median_gpu_us"])
        after = statistics.mean(inspected["after"]["median_gpu_us"])
        if not 0.95 <= before / after <= 1.05:
            raise ValueError("baseline temporal drift exceeds five percent")
        uncertainty = inspected["measurement"]["uncertainty"]
        floor = max(1.0, *(inspected[p]["uncertainty"]["upper"] for p in ("before", "after")),
                    *(1 / inspected[p]["uncertainty"]["lower"] for p in ("before", "after")))
        verdict = "CONTROL_ONLY" if not candidate_supplied else (
            "GPU_TIMESTAMP_VERIFIED_FASTER" if uncertainty["lower"] > floor else
            "REGRESSION" if uncertainty["upper"] < 1 / floor else "INCONCLUSIVE")
        report.update(ok=True, eligible=True, verdict=verdict, gpu_speedup=uncertainty["estimate"],
                      uncertainty=uncertainty, control_noise_floor=floor,
                      paired_ratios=inspected["measurement"]["paired_ratios"])
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, AttributeError) as exc:
        report["error"] = str(exc)
    return report


def controlled_compare_capture(bundle, candidate_source=None, pipeline=None, rounds=5, *,
                               provenance_manifest=None, candidate_output=None,
                               candidate_manifest=None, timeout=120,
                               math_mode=None, tolerance=None):
    """Fresh controlled comparison; public callers always independently verify proofs."""
    return _controlled_compare_capture(
        bundle, candidate_source, pipeline, rounds, provenance_manifest=provenance_manifest,
        candidate_output=candidate_output, candidate_manifest=candidate_manifest, timeout=timeout,
        math_mode=math_mode, tolerance=tolerance)


def _controlled_compare_capture(bundle, candidate_source=None, pipeline=None, rounds=5, *,
                                provenance_manifest=None, candidate_output=None,
                                candidate_manifest=None, timeout=120,
                                math_mode=None, tolerance=None, _candidate_verifier=None):
    """Reset each sample; benchmark baseline A/A, candidate ABBA, baseline A/A.

    Source-backed metallib replacements require ``provenance_manifest`` and a
    fresh ``candidate_output`` directory. Source captures retain exact recorded
    compilation options unless ``math_mode`` is explicitly overridden. Without
    a candidate this is a control-only experiment.
    """
    capture_api._integer(rounds, "rounds", 5, 100)
    capture_api._integer(timeout, "timeout", 1, 600)
    capture_api.validate_math_mode(math_mode)
    capture_api.normalize_tolerance(tolerance)
    deadline = capture_api._deadline(timeout)
    captured = capture_api.validate_capture(bundle, deadline=deadline)
    math_mode = capture_api.validate_math_mode(math_mode, captured)
    normalized_tolerance = capture_api.normalize_tolerance(tolerance, captured)
    capture_api._remaining(deadline)
    path = Path(bundle)
    if path.is_dir():
        path /= "capture.json"
    path = path.resolve(strict=True)
    request = {"bundle": str(path), "bundle_sha256": capture_api._sha(path, deadline=deadline), "benchmark": {"rounds": rounds}}
    if math_mode is not None:
        request["compile_options"] = {"math_mode": math_mode}
    if normalized_tolerance is not None:
        request["tolerance"] = normalized_tolerance
    supplied = candidate_source is not None or candidate_manifest is not None
    if candidate_source is not None and candidate_manifest is not None:
        raise ValueError("candidate source and prepared manifest are mutually exclusive")
    if supplied != (pipeline is not None):
        raise ValueError("candidate and pipeline must be specified together")
    if candidate_source is None and (provenance_manifest is not None or candidate_output is not None):
        raise ValueError("candidate build provenance requires candidate source")
    if supplied:
        selected = next((row for row in captured["pipelines"] if row["id"] == pipeline), None)
        if selected is None or not any(step["pipeline"] == pipeline for step in captured["steps"]):
            raise ValueError("candidate pipeline must be captured and dispatched")
        library = next(row for row in captured["libraries"] if row["id"] == selected["library"])
        if library["kind"] == "metallib":
            from .capture_provenance import prepare_candidate, verify_candidate
            if candidate_manifest is not None:
                verifier = verify_candidate if _candidate_verifier is None else _candidate_verifier
                candidate = verifier(candidate_manifest, timeout=capture_api._remaining(deadline))
            else:
                if provenance_manifest is None or candidate_output is None:
                    raise ValueError("metallib candidate requires sealed provenance and candidate output")
                prepared = prepare_candidate(provenance_manifest, candidate_source, candidate_output,
                                             timeout=capture_api._remaining(deadline))
                candidate = verify_candidate(prepared, timeout=capture_api._remaining(deadline))
            metadata = candidate["metadata"]
            if (metadata["baseline_sha256"] != library["artifact"]["sha256"]
                    or metadata["entrypoint"] != selected["function"]
                    or sorted(metadata["constants"], key=lambda row: row["index"]) !=
                       sorted(selected["constants"], key=lambda row: row["index"])):
                raise ValueError("candidate provenance does not match captured pipeline")
            request["candidate"] = {**candidate, "pipeline": pipeline}
        elif provenance_manifest is not None or candidate_output is not None or candidate_manifest is not None:
            raise ValueError("metallib provenance options cannot replace a source capture")
    tools = capture_api.build_capture_tools(timeout=capture_api._remaining(deadline))
    receipt = capture_api._json(tools["replay"].parent / "receipt.json")
    identity = receipt["identity"]
    provenance = {"runner_sha256": capture_api._sha(tools["replay"], deadline=deadline),
                  "runner_source_sha256": identity["sources"]["capture_replay.mm"],
                  "compiler": identity["compiler_version"], "sdk": identity["sdk"]}
    coverage = {row["step"]: sum(image["expected"]["size_bytes"] for image in row["buffers"])
                for row in captured.get("checkpoints", [])}
    if not coverage:
        coverage = {len(captured["steps"]) - 1: sum(row["size_bytes"] for row in captured["buffers"])}
    # Freeze a source candidate before native invocation, never compile a mutable path.
    with tempfile.TemporaryDirectory(prefix="metal-xray-capture-candidate-") as temporary:
        capture_api._remaining(deadline)
        if candidate_source is not None and "candidate" not in request:
            source = Path(candidate_source).resolve(strict=True)
            if source.stat().st_size > capture_api.MAX_BUNDLE_BYTES:
                raise ValueError("candidate source exceeds byte budget")
            frozen = Path(temporary) / "candidate.metal"
            with source.open("rb") as incoming, frozen.open("xb") as outgoing:
                copied = 0
                buffer = bytearray(1 << 20)
                view = memoryview(buffer)
                while size := incoming.readinto(buffer):
                    capture_api._remaining(deadline)
                    copied += size
                    if copied > capture_api.MAX_BUNDLE_BYTES:
                        raise ValueError("candidate source exceeds byte budget")
                    outgoing.write(view[:size])
            frozen.chmod(0o600)
            request["candidate"] = {"pipeline": pipeline, "source": str(frozen), "sha256": capture_api._sha(frozen, deadline=deadline)}
        try:
            with capture_api.acquire_local_gpu_lock_if_needed("capture-benchmark", max_min=2, deadline=deadline):
                process = capture_api._owned([str(tools["replay"])], input=json.dumps(request),
                                             timeout=capture_api._remaining(deadline))
            raw = json.loads(process.stdout)
            capture_api._remaining(deadline)
        except (ValueError, OSError, capture_api._ProbeFailure) as exc:
            if isinstance(exc, capture_api._ProbeFailure) and exc.result.get("error_kind") == "interrupt":
                raise KeyboardInterrupt from exc
            raw = {"ok": False, "error": "native replay failed: " + str(exc)}
    report = _evaluate(raw, rounds=rounds, coverage=coverage, provenance=provenance,
                       candidate_supplied=supplied, expected_tolerance=normalized_tolerance,
                       expected_math_mode=math_mode,
                       math_mode_override_note=capture_api.math_mode_overridden(captured, math_mode))
    report["bundle_sha256"] = request["bundle_sha256"]
    report["provenance"] = provenance
    report["timing_scope"] = raw.get("timing_scope") if isinstance(raw, dict) else None
    if "candidate" in request:
        report["candidate"] = request["candidate"]
    try:
        capture_api._remaining(deadline)
    except TimeoutError as exc:
        report.update(ok=False, eligible=False, verdict="EVIDENCE_FAILED",
                      gpu_speedup=None, uncertainty=None, error=str(exc))
    return report
