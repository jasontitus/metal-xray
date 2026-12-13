"""Offline, advisory comparison of a proposed engine change with recorded work."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .stream_xray import _SSD_WAIT_EVENTS, _interval_total, _merge_intervals, parse_timeline_jsonl
from .workload import _count, _load, _number, _object, _text


def plan_template() -> dict:
    return {"version": 1, "workload": "", "served_metric": "", "hypothesis": "",
            "experiment": "", "prediction": "", "falsifier": ""}


def _read_plan(path: Path) -> tuple[dict, str]:
    plan, identity = _load(path)
    if (type(plan.get("version")) is not int or plan["version"] != 1
            or set(plan) - {"watch_kernel"} != set(plan_template())):
        raise ValueError("expected a version 1 engine exploration plan matching --template")
    for key in plan:
        if key != "version":
            _text(plan[key], f"plan.{key}")
    return plan, identity["sha256"]


def _leaders(rows: list[dict], field: str) -> list[dict]:
    peak = max((row[field] for row in rows if row[field] is not None), default=None)
    if peak is None:
        return []
    return sorted((row for row in rows if row[field] == peak), key=lambda row: row["name"])


def _phase_work(phase, dispatches, watch_kernel) -> dict:
    # Compare work by full name before any specialization or duration cut.
    # Never interpret a missing timestamp as a free operation.
    named = {}
    unnamed = untimed = 0
    for event in dispatches:
        duration = event["dur_ns"]
        untimed += int(duration == 0)
        name = event["meta"].get("kernel")
        if not isinstance(name, str) or not name.strip():
            unnamed += 1
            continue
        name = name.strip()
        row = named.setdefault(name, {"name": name, "calls": 0, "timed_calls": 0, "summed_ns": 0})
        row["calls"] += 1
        if duration:
            row["timed_calls"] += 1
            row["summed_ns"] += duration
    rows = list(named.values())
    for row in rows:
        if not row["timed_calls"]:
            row["summed_ns"] = None
    result = {"phase": phase, "calls": len(dispatches), "unnamed_calls": unnamed, "untimed_calls": untimed,
              "most_calls": _leaders(rows, "calls"), "most_summed_time": _leaders(rows, "summed_ns")}
    if watch_kernel is not None:
        result["watched"] = named.get(watch_kernel)
    return result


def _timeline(path: Path, start_after, end_before, watch_kernel) -> dict:
    raw = path.read_bytes()
    # Supply inline JSONL even for a single line. Hash the exact bytes parsed.
    try:
        events = parse_timeline_jsonl(raw.decode("utf-8") + "\n", start_after=start_after, end_before=end_before)
    except OverflowError as exc:
        raise ValueError("timeline value or time window is out of range") from exc
    if not events:
        raise ValueError("no recognized timeline events in window")
    spans = defaultdict(list)
    phases = defaultdict(list)
    for event in events:
        if event["v"] != 1:
            raise ValueError("expected sushi.timeline.v1")
        name, lane = event["event"], event["lane"]
        if name in ("gpu.dispatch", "gpu.pass"):
            if lane != "gpu":
                raise ValueError(f"{name} must be on the GPU lane")
            if name == "gpu.dispatch":
                phase = event["meta"].get("phase")
                phases[phase if type(phase) is int else None].append(event)
            kind = name
        elif name in _SSD_WAIT_EVENTS:
            kind = "ssd_wait"
        elif lane == "ssd":
            kind = "ssd_activity"
        elif lane == "cpu" and name != "cpu.idle" and not name.startswith("cpu.gpu_wait"):
            kind = "cpu_activity"
        else:
            continue
        if event["dur_ns"]:
            start = event["ts_ns"]
            spans[kind].append((start, start + event["dur_ns"]))

    # These unions can overlap one another. Never subtract them from wall time.
    observed = {kind: _interval_total(_merge_intervals(rows)) for kind, rows in sorted(spans.items())}
    work = [_phase_work(p, phases[p], watch_kernel) for p in sorted(phases, key=lambda p: (p is None, p or 0))]
    if not observed and not work:
        raise ValueError("timeline contains no dispatches or usable activity spans")
    return {"source": "timeline", "sha256": hashlib.sha256(raw).hexdigest(),
            "window_ns": events.window_bounds_ns, "observed_union_ns": observed, "phase_work": work}


def _profile(path: Path) -> dict:
    # Take only request-scoped fields. Do not echo command lines, prompts or logs.
    data, identity = _load(path)
    if (type(data.get("version")) is not int or data["version"] != 1 or data.get("ok") is not True
            or data.get("accepted_optimization") is not False):
        raise ValueError("expected a successful version 1 engine-profile profile.json")
    window = _object(data.get("request_window"), "request_window")
    work = _object(data.get("work"), "work")
    gpu = _object(data.get("gpu"), "gpu")
    result = {"source": "engine-profile", "sha256": identity["sha256"],
              "engine": _text(data.get("engine"), "engine"),
              "latency_seconds": _number(window.get("latency_seconds"), "latency_seconds", positive=True),
              "committed_tokens": _count(work.get("committed_tokens"), "committed_tokens"),
              "coverage": "unavailable"}
    temporal = _object(gpu.get("request_window_analysis", {}), "request_window_analysis")
    if temporal.get("status") == "available":
        coverage = temporal.get("coverage")
        if coverage not in ("complete_window", "partial_window") or temporal.get("request_attribution") != "temporal_only":
            raise ValueError("invalid request window coverage or attribution")
        result["coverage"] = coverage
        for key in ("gpu_active_union_seconds", "encoding_union_seconds"):
            result[key] = _number(temporal.get(key), key)
            # The native request correlator permits 1 ms wall/monotonic disagreement.
            if result[key] > result["latency_seconds"] + 0.001:
                raise ValueError(f"{key} exceeds the request window")
    return result


def _challenges(evidence: dict, watch_kernel) -> list[str]:
    if evidence["source"] == "engine-profile":
        questions = ["Sampling can perturb latency. Repeat on clean builds with the same cache state and committed work."]
        if evidence["coverage"] != "complete_window":
            questions.append("Native coverage is partial or unavailable. Capture the whole request before comparing stages.")
        if evidence.get("encoding_union_seconds"):
            questions.append("Encoding can overlap execution. Trace submission dependencies before moving preparation earlier.")
        return questions

    spans, work = evidence["observed_union_ns"], evidence["phase_work"]
    questions = []
    if watch_kernel is not None and not any(p["watched"] for p in work):
        questions.append("The watched name was not observed. Verify naming, path engagement and coverage before assuming the work is absent.")
    if not ("gpu.pass" in spans or "gpu.dispatch" in spans):
        questions.append("GPU timing is missing. Capture GPU intervals before inferring any idle time.")
    if "ssd_wait" in spans:
        questions.append("Trace the consumer of the explicit wait. Test earlier prefetch at fixed cache capacity.")
    elif "ssd_activity" in spans:
        questions.append("SSD activity may be hidden. Capture explicit waits before attributing a delay to storage.")
    if "cpu_activity" in spans:
        questions.append("Check whether the next submission actually waits for CPU preparation or an independent dependency.")
    if any(row["calls"] > 1 for p in work for row in p["most_calls"]):
        questions.append("Repeated calls may serve different layers, shapes or states. Check all consumers before testing reuse.")
    if any(p["phase"] is None or p["unnamed_calls"] or p["untimed_calls"] for p in work):
        questions.append("Resolve missing phase, identity or timing information before comparing dispatch groups.")
    return questions


def explore(plan_path: Path, *, timeline: Path | None = None, profile: Path | None = None,
            start_after=None, end_before=None) -> dict:
    if (timeline is None) == (profile is None):
        raise ValueError("provide exactly one of --timeline or --profile")
    if timeline is None and (start_after is not None or end_before is not None):
        raise ValueError("window options require --timeline")
    plan, digest = _read_plan(plan_path)
    watch_kernel = plan.get("watch_kernel")
    if timeline is not None:
        evidence = _timeline(timeline, start_after, end_before, watch_kernel)
    else:
        if watch_kernel is not None:
            raise ValueError("watch_kernel requires a dispatch timeline")
        evidence = _profile(profile)
    timed = any(p["phase"] is not None and p["most_summed_time"] for p in evidence.get("phase_work", []))
    local = (
        "Confirm the target phase and use analyze-trace to identify how much each specialization contributes. "
        "Test a shader-only variant with pick or capture replay and verify that the served build dispatches it."
        if timed else
        "Collect phase-specific shader timings or a request-correlated CPU profile before choosing a local target."
    )
    return {
        "version": 1, "kind": "engine_exploration", "ok": True, "advisory_only": True,
        "accepted_optimization": False, "accepted_engine_improvement": False, "predicted_speedup": None,
        "architect": {"plan": plan, "sha256": digest},
        "profiler": evidence, "local_experiment": local,
        "critic": _challenges(evidence, watch_kernel) + [
            "Check that the evidence matches the declared workload. Hashes identify inputs only.",
            "Verify output and state parity across steps, including cache reuse. Check memory and latency regressions.",
            "Compare the architecture and local changes separately against the unchanged build with paired served runs "
            "and a held-out workload. Check A/A noise, engagement and uncertainty.",
            "If replay improves but serving stays flat, revisit the request path. If controls are noisy, remeasure. "
            "Keep the baseline when neither alternative demonstrates a served win.",
        ],
        "limitations": (
            "Counts include calls touching the window and combine specializations by full name. "
            "Times are clipped and can overlap. Missing phases remain unknown. Missing activity cannot establish idle time."
            if timeline is not None else
            "Request times are sampled. Native intervals show temporal coincidence only. No dispatch ranking is available."
        ),
    }


def format_markdown(report: dict) -> str:
    # Indent untrusted plan text and kernel names as data, outside instructions.
    lines = ["# Engine exploration", "", "Advisory only. No accepted improvement or speedup estimate.",
             "", "## Architecture proposal (caller supplied)", ""]
    for key, value in report["architect"]["plan"].items():
        if key != "version":
            lines.append(f"    {key} = {json.dumps(value)}")
    lines += ["", "## Recorded observations", ""]
    evidence = report["profiler"]
    for key, value in evidence.items():
        if key not in ("phase_work", "sha256"):
            lines.append(f"    {key} = {json.dumps(value)}")
    for p in evidence.get("phase_work", []):
        phase = p["phase"] if p["phase"] is not None else "unknown"
        lines += ["", f"### Phase {phase}", "",
                  f"{p['calls']} dispatches, {p['unnamed_calls']} unnamed, {p['untimed_calls']} without positive time.", ""]
        groups = [("Most calls", p["most_calls"]), ("Most summed time", p["most_summed_time"])]
        if "watched" in p:
            groups.insert(0, ("Watched", [p["watched"]] if p["watched"] else []))
        for label, rows in groups:
            if not rows:
                lines.append(f"    {label}    unavailable")
            for row in rows:
                time = f"{row['summed_ns']} ns summed" if row["timed_calls"] else "time unavailable"
                lines.append(f"    {label}    {json.dumps(row['name'])}    {row['calls']} calls, "
                             f"{row['timed_calls']} timed, {time}")
    lines += ["", report["limitations"], "", "## Local comparison", "", report["local_experiment"],
              "", "## Critic", "", *(f"- {q}" for q in report["critic"]), "",
              f"Plan SHA-256 `{report['architect']['sha256']}`  ", f"Evidence SHA-256 `{evidence['sha256']}`"]
    return "\n".join(lines)
