"""External sampling of owned, uninstrumented HTTP engines (never capture timing).

Run: python -m metal_xray.engine_profile manifest.json --output new-directory
The manifest is the engine_adapter version-1 manifest; capture options are rejected.
Optional native Metal traces are retained/exported, never guessed into GPU timings.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import ctypes
from dataclasses import asdict, dataclass
import hashlib
import http.client
from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import select
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from . import engine_adapter as engine
from .capture import _save, _sha
from .native_cpu_profile import _xml_reference_resolver, parse_cpu_samples


@dataclass(frozen=True)
class ProfileConfig:
    seconds: int = 2
    interval_ms: int = 1
    native_metal: bool = False

    def __post_init__(self):
        if type(self.seconds) is not int or not 1 <= self.seconds <= 30:
            raise ValueError("profile seconds must be an integer in [1, 30]")
        if type(self.interval_ms) is not int or not 1 <= self.interval_ms <= 100:
            raise ValueError("sample interval must be an integer in [1, 100] ms")
        if type(self.native_metal) is not bool:
            raise ValueError("native_metal must be boolean")


@contextmanager
def _trace_start_notification():
    """Receive xctrace's documented start event, not its startup log message."""
    if sys.platform != "darwin":
        raise ValueError("Darwin tracing-start notification is unavailable")
    library = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    register = library.notify_register_file_descriptor
    register.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                         ctypes.POINTER(ctypes.c_int)]
    register.restype = ctypes.c_uint32
    library.notify_cancel.argtypes = [ctypes.c_int]
    library.notify_cancel.restype = ctypes.c_uint32
    name = "org.metal-xray.tracing-started." + secrets.token_hex(16)
    descriptor, token = ctypes.c_int(-1), ctypes.c_int(-1)
    status = register(name.encode(), ctypes.byref(descriptor), 0, ctypes.byref(token))
    if status:
        raise ValueError("cannot register tracing-start notification: " + str(status))
    try:
        yield name, descriptor.value
    finally:
        # notify_cancel owns and closes this registration's descriptor.
        library.notify_cancel(token.value)


def _wait_trace_started(process, descriptor, timeout=10):
    deadline = time.monotonic() + timeout
    while True:
        if process.poll() is not None:
            raise ValueError("native recorder exited before tracing started; see native/stderr.log")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("native recorder did not signal tracing started before its deadline")
        readable, _, _ = select.select([descriptor], [], [], min(0.05, remaining))
        if readable:
            # A dedicated descriptor receives one four-byte notification token.
            # Do not use notify_check: its initial check is true without a post.
            if len(os.read(descriptor, ctypes.sizeof(ctypes.c_int))) != ctypes.sizeof(ctypes.c_int):
                raise ValueError("invalid tracing-start notification")
            if process.poll() is not None:
                raise ValueError("native recorder exited at tracing start")
            return {"status": "tracing_started", "evidence": "Darwin --notify-tracing-started event",
                    "observed_monotonic_ns": time.monotonic_ns(), "observed_unix_ns": time.time_ns()}


def _wait_sample_started(process, directory, pid, timeout=10):
    """Bound sample startup; its progress announcement is not a per-stack clock."""
    deadline = time.monotonic() + timeout
    pattern = re.compile(rb"(?m)^Sampling process " + str(pid).encode() + rb" for [^\n]+\n")
    pending = b""
    with (Path(directory) / "stderr.log").open("rb") as log:
        while True:
            if process.poll() is not None:
                raise ValueError("CPU sampler exited before request; see cpu/stderr.log")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("CPU sampler did not announce sampling before its deadline")
            pending = (pending + log.read(4096))[-8192:]
            if pattern.search(pending):
                return {"status": "sampling_announced", "evidence": "sample progress message",
                        "observed_monotonic_ns": time.monotonic_ns(),
                        "first_stack_time_verified": False,
                        "limitation": "sample has no start notification API; report timestamps check nominal request overlap"}
            time.sleep(min(0.01, remaining))


def _identity(pid, group):
    """Resolve the running executable, not a launcher's argv or redacted sample path."""
    if sys.platform != "darwin":
        raise ValueError("native process identity and sample require macOS")
    if os.getpgid(pid) != group:
        raise ValueError("profile target is outside the owned process group")
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    library.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    library.proc_pidpath.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(4096)
    if library.proc_pidpath(pid, buffer, len(buffer)) <= 0:
        raise OSError(ctypes.get_errno(), "cannot identify owned executable")
    binary = Path(os.fsdecode(buffer.value)).resolve(strict=True)
    result = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "lstart="],
                            capture_output=True, text=True, timeout=3)
    if result.returncode or not result.stdout.strip():
        raise ValueError("cannot identify owned process start time")
    return {"pid": pid, "process_group": group, "start_time": result.stdout.strip(),
            "executable": str(binary), "executable_sha256": _sha(binary)}


def _listener_pid(endpoint, process):
    if not engine._owned_listener(endpoint, process):
        raise ValueError("HTTP listener is not owned by this profile session")
    result = subprocess.run(["lsof", "-nP", "-a", "-iTCP:" + str(endpoint.port),
                             "-sTCP:LISTEN", "-t"], capture_output=True, text=True, timeout=3)
    pids = set(result.stdout.split())
    if result.returncode or len(pids) != 1:
        raise ValueError("profile requires one unambiguous owned HTTP listener")
    pid = int(next(iter(pids)))
    if os.getpgid(pid) != process.pid:
        raise ValueError("listener ownership changed during identification")
    return pid


def parse_sample(text, expected_pid=None):
    """Parse sample's native call graph, counting exclusive thread-stack weights.

    Counts include blocked threads; they are neither CPU time nor request spans.
    The collapsed top-of-stack section is intentionally not used: it drops rare
    frames and therefore cannot supply a complete denominator.
    """
    process = re.search(r"^Process:\s+.*\[(\d+)\]\s*$", text, re.M)
    if not process or (expected_pid is not None and int(process[1]) != expected_pid):
        raise ValueError("sample report has missing or mismatched process identity")
    if "Call graph:\n" not in text:
        raise ValueError("sample report lacks a native call graph")
    graph = text.split("Call graph:\n", 1)[1].split("\nTotal number in stack", 1)[0]
    graph = graph.split("\nSort by top of stack", 1)[0].split("\nBinary Images:", 1)[0]
    stack = []
    weights = Counter()
    total = 0
    threads = 0

    def finish():
        node = stack.pop()
        residual = node[1] - node[3]
        if residual < 0:
            raise ValueError("sample call graph children exceed parent weight")
        if not node[4] and residual:
            weights[node[2]] += residual
        elif node[4] and residual:
            weights["<unresolved thread stack>"] += residual

    for line in graph.splitlines():
        if not line.strip():
            continue
        match = re.match(r"^([ |+!:]*)\b(\d+) (.+)$", line)
        if not match:
            raise ValueError("unsupported native sample call graph row")
        depth, count, frame = len(match[1]), int(match[2]), match[3]
        thread = frame.startswith("Thread_")
        while stack and stack[-1][0] >= depth:
            finish()
        if thread:
            if stack:
                raise ValueError("nested thread in sample call graph")
            total += count
            threads += 1
        elif not stack:
            raise ValueError("sample frame lacks a thread root")
        if stack:
            stack[-1][3] += count
        # Strip addresses/offsets only, preserving exact symbol and image identity.
        symbol = re.sub(r"\s+\+ [0-9,\.]+\s+\[.*\]$", "", frame)
        symbol = re.sub(r"\s+\[0x[0-9a-fA-F,\.]+\]$", "", symbol)
        stack.append([depth, count, symbol, 0, thread])
    while stack:
        finish()
    if not threads or total <= 0:
        raise ValueError("sample report contains no thread-stack observations")
    timestamp = re.search(r"^Date/Time:\s+(.+)$", text, re.M)
    started = None
    if timestamp:
        try:
            stamp = datetime.strptime(timestamp[1].strip(), "%Y-%m-%d %H:%M:%S.%f %z")
            started = int(stamp.timestamp()) * 1000000000 + stamp.microsecond * 1000
        except ValueError:
            pass
    return {"pid": int(process[1]), "thread_count": threads,
            "thread_stack_observations": total,
            "sample_start_unix_ns": started,
            "leaf_observations": [{"frame": frame, "count": count,
                                   "thread_stack_fraction": count / total}
                                  for frame, count in sorted(weights.items(), key=lambda row: (-row[1], row[0]))],
            "scope": "all sampled threads, including blocked stacks; not CPU time",
            "individual_timestamps_available": False}


def summarize_spans(spans, window, gpu_coverage_complete=False):
    """Summarize directly measured spans in one supplied monotonic clock domain.

    Optional adapters must supply exact kinds, never derive them from symbols.
    Union time is wall coverage, NOT a reconstructed dependency critical path.
    GPU idle is available only with complete GPU queue coverage for the window.
    """
    start, end = window
    if type(gpu_coverage_complete) is not bool:
        raise ValueError("GPU coverage completeness must be boolean")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for x in window) or end <= start:
        raise ValueError("invalid span window")
    kinds = {"launch", "cpu_wait", "setup", "scheduling", "encoding", "gpu_busy"}
    grouped = {kind: [] for kind in kinds}
    all_spans = []
    for span in spans:
        kind = span.get("kind")
        if kind not in kinds or not span.get("evidence"):
            raise ValueError("span needs an exact supported kind and direct evidence")
        a, b = span["start"], span["end"]
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in (a, b)) or b < a:
            raise ValueError("invalid measured span")
        a, b = max(a, start), min(b, end)
        if b > a:
            grouped[kind].append((a, b))
            all_spans.append((a, b))

    def union(rows):
        total = 0.0
        previous = start
        for a, b in sorted(rows):
            total += max(0, b - max(a, previous))
            previous = max(previous, b)
        return total

    measured = {kind: union(rows) if rows else None for kind, rows in grouped.items()}
    busy = union(grouped["gpu_busy"])
    if gpu_coverage_complete:
        measured["gpu_busy"] = busy
    return {"wall_coverage_seconds": union(all_spans), "by_kind_seconds": measured,
            "gpu_idle_seconds": end - start - busy if gpu_coverage_complete else None,
            "critical_path_seconds": None,
            "limitation": "Category unions overlap; do not add them. Dependencies are unavailable."}


def rank_hypotheses(sample):
    """Rank investigation targets, not causal bottlenecks or predicted speedups."""
    return [{"rank": index + 1, "hypothesis": "Inspect the observed native stack site",
             "frame": row["frame"], "evidence": {"exclusive_thread_stack_observations": row["count"],
                                                     "thread_stack_fraction": row["thread_stack_fraction"]},
             "next_experiment": "Determine running versus blocked state and correlate with request spans before changing code.",
             "causal_status": "unproven", "predicted_speedup": None}
            for index, row in enumerate(sample["leaf_observations"][:10])]




def _decimal_nanoseconds(text):
    try:
        value = Decimal(text or "") * 1000000000
    except InvalidOperation as exc:
        raise ValueError("invalid native clock seconds") from exc
    if not value.is_finite() or value < 0 or value > 2 ** 63 - 1 or value != value.to_integral_value():
        raise ValueError("native clock seconds must resolve to nonnegative integral nanoseconds")
    return int(value)


def parse_time_info(text):
    """Read xctrace's explicit Unix epoch, retaining decimal nanosecond precision."""
    root = ET.fromstring(text)
    nodes = root.findall("node")
    if root.tag != "trace-query-result" or len(nodes) != 1:
        raise ValueError("time-info export must contain one native schema node")
    node = nodes[0]
    schema = node.find("schema")
    if schema is None or schema.get("name") != "time-info":
        raise ValueError("unsupported native clock schema")
    columns = [(c.findtext("mnemonic"), c.findtext("engineering-type")) for c in schema.findall("col")]
    types = dict(columns)
    if len(types) != len(columns) or types.get("trace-start-time") != "time-since-epoch" or types.get("update-time") != "sample-time":
        raise ValueError("time-info lacks unique typed epoch/update columns")
    resolve = _xml_reference_resolver(root)
    epochs = set()
    updates = []
    for row in node.findall("row"):
        if len(row) != len(columns):
            raise ValueError("time-info row does not match its schema")
        values = {}
        for (name, kind), cell in zip(columns, row):
            if cell.tag not in (kind, "sentinel"):
                raise ValueError("time-info cell type does not match schema")
            values[name] = resolve(cell)
        for name in ("trace-start-time", "update-time"):
            if values[name].tag == "sentinel":
                raise ValueError("time-info lacks required " + name)
        epoch = _decimal_nanoseconds(values["trace-start-time"].text)
        update = int(values["update-time"].text or "")
        if not epoch or update < 0:
            raise ValueError("invalid native clock epoch/update")
        epochs.add(epoch)
        updates.append(update)
    if len(epochs) != 1 or not updates or min(updates) != 0:
        raise ValueError("time-info lacks a consistent initial trace epoch")
    return {"status": "available", "trace_start_unix_ns": next(iter(epochs)),
            "update_count": len(updates), "basis": "native time-info trace-start-time, Unix seconds",
            "limitation": "Epoch correlation is temporal; it does not establish request ownership."}


def correlate_request_window(intervals, anchor, request_window, expected_pid, schemas, trace_duration_ns):
    """Correlate exported observations with a bounded, clock-consistent request.

    Missing activity is never GPU idle. The wall/monotonic check bounds endpoint
    disagreement, not undetected wall-clock steps before the request or offset
    calibration between Instruments and the observer.
    """
    result = {"status": "unavailable", "request_attribution": "unavailable",
              "gpu_active_union_seconds": None, "encoding_union_seconds": None,
              "encoding_gpu_overlap_seconds": None, "observed_activity_union_seconds": None,
              "unobserved_gpu_activity_seconds": None, "gpu_idle_seconds": None,
              "critical_path_seconds": None, "largest_observed_gpu_activity_gaps": [],
              "clock_consistency_tolerance_ns": 1000000,
              "limitations": ["Target-PID temporal coincidence does not prove causal request ownership.",
                             "Missing exported activity is not proof of GPU idle or complete queue coverage.",
                             "Encoding is a native wall span, not CPU execution time or launch overhead.",
                             "The endpoint clock check cannot detect compensating or pre-request wall-clock steps."]}
    try:
        if request_window is None:
            raise ValueError("no request window supplied")
        if anchor.get("status") != "available":
            raise ValueError("native trace epoch unavailable: " + anchor.get("reason", "no valid time-info"))
        required = {"metal-gpu-intervals", "metal-application-intervals"}
        if not required.issubset(schemas):
            raise ValueError("native GPU/Encoding schemas are incomplete")
        if type(expected_pid) is not int or expected_pid <= 0:
            raise ValueError("temporal correlation requires an explicit positive target PID")
        epoch = anchor.get("trace_start_unix_ns")
        if type(epoch) is not int or epoch <= 0 or type(trace_duration_ns) is not int or trace_duration_ns <= 0:
            raise ValueError("native trace epoch/duration is unavailable")
        keys = ("start_unix_ns", "end_unix_ns", "start_monotonic_ns", "end_monotonic_ns")
        if any(type(request_window.get(key)) is not int or request_window[key] < 0 for key in keys):
            raise ValueError("request window lacks integer wall and monotonic endpoints")
        wall = request_window["end_unix_ns"] - request_window["start_unix_ns"]
        monotonic = request_window["end_monotonic_ns"] - request_window["start_monotonic_ns"]
        disagreement = wall - monotonic
        result["wall_monotonic_duration_difference_ns"] = disagreement
        if wall <= 0 or monotonic <= 0 or abs(disagreement) > result["clock_consistency_tolerance_ns"]:
            raise ValueError("request wall/monotonic clocks are inconsistent")
        requested_start = request_window["start_unix_ns"] - epoch
        requested_end = request_window["end_unix_ns"] - epoch
        start, end = max(0, requested_start), min(trace_duration_ns, requested_end)
        if end <= start:
            raise ValueError("request does not overlap the recorded trace window")
        spans = []
        gpu = []
        counts = {"gpu_active": 0, "encoding": 0}
        excluded = 0
        for row in intervals:
            if row.get("pid") != expected_pid:
                excluded += 1
                continue
            a, b = row.get("start_ns"), row.get("end_ns")
            if type(a) is not int or type(b) is not int or a < 0 or b < a:
                raise ValueError("invalid native interval endpoints")
            a, b = max(start, a), min(end, b)
            if b <= a:
                continue
            if row.get("schema") == "metal-gpu-intervals" and row.get("state") == "Active":
                kind = "gpu_busy"
                gpu.append((a, b))
                counts["gpu_active"] += 1
            elif row.get("schema") == "metal-application-intervals" and row.get("event_type") == "Encoding":
                kind = "encoding"
                counts["encoding"] += 1
            else:
                continue
            spans.append({"kind": kind, "start": a / 1e9, "end": b / 1e9,
                          "evidence": row["schema"] + " target PID " + str(expected_pid)})
        summary = summarize_spans(spans, (start / 1e9, end / 1e9))
        # Zero means no matching exported observations, not verified GPU inactivity.
        gpu_seconds = summary["by_kind_seconds"]["gpu_busy"] or 0.0
        encoding_seconds = summary["by_kind_seconds"]["encoding"] or 0.0
        combined_seconds = summary["wall_coverage_seconds"]
        gaps = []
        previous = start
        for a, b in sorted(gpu):
            if a > previous:
                gaps.append((previous, a))
            previous = max(previous, b)
        if previous < end:
            gaps.append((previous, end))
        largest = []
        for a, b in sorted(gaps, key=lambda pair: (-(pair[1] - pair[0]), pair[0]))[:5]:
            coverage = summarize_spans(spans, (a / 1e9, b / 1e9))
            largest.append({"start_trace_ns": a, "end_trace_ns": b, "seconds": (b - a) / 1e9,
                            "encoding_overlap_seconds": coverage["by_kind_seconds"]["encoding"] or 0.0,
                            "scope": "gap in exported target-PID Active intervals; not GPU idle"})
        result.update(status="available", request_attribution="temporal_only", clock_basis=anchor["basis"], trace_start_unix_ns=epoch,
                      request_trace_window_ns=[requested_start, requested_end],
                      covered_trace_window_ns=[start, end], coverage="complete_window" if (start, end) == (requested_start, requested_end) else "partial_window",
                      window_coverage_fraction=(end - start) / wall, interval_counts=counts,
                      other_process_intervals_excluded=excluded, gpu_active_union_seconds=gpu_seconds,
                      encoding_union_seconds=encoding_seconds,
                      encoding_gpu_overlap_seconds=max(0.0, gpu_seconds + encoding_seconds - combined_seconds),
                      observed_activity_union_seconds=combined_seconds,
                      unobserved_gpu_activity_seconds=sum(b - a for a, b in gaps) / 1e9,
                      observed_gpu_activity_gap_count=len(gaps), largest_observed_gpu_activity_gaps=largest,
                      reason="Epoch-aligned exported target-process observations; no causal ownership or complete GPU coverage claim")
    except (KeyError, TypeError, ValueError) as exc:
        result["reason"] = str(exc)
    return result


def parse_metal_intervals(text, expected_pid):
    """Import actual xctrace interval XML, resolving typed ID references.

    No label is interpreted as a kernel identity or CPU activity category.
    GPU Active is the native state value, not inferred from a method name.
    """
    root = ET.fromstring(text)
    resolve = _xml_reference_resolver(root)

    intervals = []
    ignored = 0
    for node in root.findall("node"):
        schema = node.find("schema")
        if schema is None or schema.get("name") not in ("metal-gpu-intervals", "metal-application-intervals"):
            raise ValueError("unsupported native interval schema")
        columns = [(col.findtext("mnemonic"), col.findtext("engineering-type")) for col in schema.findall("col")]
        types = dict(columns)
        if any(types.get(name) != kind for name, kind in
               (("start", "start-time"), ("duration", "duration"), ("process", "process"))):
            raise ValueError("native interval schema lacks typed time/process columns")
        for row in node.findall("row"):
            if len(row) != len(columns):
                raise ValueError("native interval row does not match schema")
            values = {}
            for (name, kind), cell in zip(columns, row):
                if cell.tag not in (kind, "sentinel"):
                    raise ValueError("native interval cell type does not match schema")
                value = resolve(cell)
                if value.tag == "sentinel":
                    if name in ("start", "duration", "process"):
                        raise ValueError("native interval lacks required " + name)
                    values[name] = None
                else:
                    values[name] = value
            pid_node = values["process"].find("pid")
            if pid_node is None:
                raise ValueError("native interval lacks process PID")
            pid = int(resolve(pid_node).text or "")
            if pid != expected_pid:
                ignored += 1
                continue
            start = int(values["start"].text or "")
            duration = int(values["duration"].text or "")
            if start < 0 or duration < 0:
                raise ValueError("negative native interval time")
            state = values.get("state")
            state_text = state.text if state is not None else None
            intervals.append({"start_ns": start, "end_ns": start + duration,
                              "pid": pid, "schema": schema.get("name"),
                              "state": state_text,
                              "gpu_active": schema.get("name") == "metal-gpu-intervals" and state_text == "Active",
                              "event_type": values["event-type"].text if values.get("event-type") is not None else None,
                              "label": values["event-label"].get("fmt") if values.get("event-label") is not None else None,
                              "channel": values["channel-name"].text if values.get("channel-name") is not None else None,
                              "missing_optional_columns": [name for name, value in values.items() if value is None]})
    if not root.findall("node"):
        raise ValueError("native export contains no schema node")
    return {"intervals": intervals, "other_process_rows_excluded": ignored,
            "clock": "trace-relative nanoseconds", "request_attribution": "unavailable"}


def import_metal_trace(trace, output, expected_pid=None, request_window=None):
    """Preserve/export native Metal traces; optionally correlate a request window."""
    return _import_metal_trace(trace, output, expected_pid, copy_trace=True, request_window=request_window)


def _import_metal_trace(trace, output, expected_pid, copy_trace, request_window=None):
    """Preserve/export native Metal traces; never equate a trace with a request."""
    trace = Path(trace).resolve(strict=True)
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    destination = output / "metal.trace" if copy_trace else trace
    if copy_trace:
        if trace.is_dir():
            shutil.copytree(trace, destination, symlinks=False)
        else:
            shutil.copyfile(trace, destination)
    report = {"status": "unavailable", "trace": str(destination), "gpu_busy_seconds": None,
              "gpu_idle_seconds": None, "request_attribution": "unavailable",
              "privacy": "Native traces and TOC may contain environment values and other-process metadata."}
    anchor = {"status": "unavailable", "reason": "native time-info schema is absent"}
    report["clock_anchor"] = anchor
    try:
        if sys.platform != "darwin" or not shutil.which("xcrun"):
            raise ValueError("native trace export requires macOS and Xcode xctrace")
        toc = output / "toc.xml"
        result = subprocess.run(["xcrun", "xctrace", "export", "--input", str(destination),
                                 "--toc", "--output", str(toc)], capture_output=True, text=True, timeout=15)
        (output / "export.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise ValueError("xctrace could not export this trace; see export.log")
        root = ET.parse(toc).getroot()
        runs = root.findall("run")
        if len(runs) != 1:
            raise ValueError("native import requires exactly one trace run")
        report["schemas"] = sorted({node.get("schema") for node in root.iter("table") if node.get("schema")})
        if expected_pid is None:
            raise ValueError("native import needs an explicit target PID; no process is inferred from labels")
        target = runs[0].find("info/target/process")
        if target is None or target.get("pid") != str(expected_pid):
            raise ValueError("native trace target PID differs from the owned process")
        intervals = []
        excluded = 0
        cpu_exports = {}
        for schema in ("metal-gpu-intervals", "metal-application-intervals", "time-info", "time-sample", "time-profile"):
            if schema not in report["schemas"]:
                continue
            xml_path = output / (schema + ".xml")
            xpath = '/trace-toc/run[@number="' + runs[0].get("number", "") + '"]/data/table[@schema="' + schema + '"]'
            result = subprocess.run(["xcrun", "xctrace", "export", "--input", str(destination),
                                     "--xpath", xpath, "--output", str(xml_path)],
                                    capture_output=True, text=True, timeout=15)
            (output / (schema + ".log")).write_text(result.stdout + result.stderr)
            if result.returncode:
                if schema in ("time-sample", "time-profile"):
                    continue
                if schema == "time-info":
                    anchor = {"status": "unavailable", "reason": "native clock export failed; see time-info.log"}
                    continue
                raise ValueError("native interval export failed; see " + schema + ".log")
            if schema in ("time-sample", "time-profile"):
                cpu_exports[schema] = xml_path
                continue
            if schema == "time-info":
                try:
                    anchor = parse_time_info(xml_path.read_text())
                except (ValueError, ET.ParseError) as exc:
                    anchor = {"status": "unavailable", "reason": str(exc)}
                continue
            parsed = parse_metal_intervals(xml_path.read_text(), expected_pid)
            intervals.extend(parsed["intervals"])
            excluded += parsed["other_process_rows_excluded"]
        report.update(intervals=intervals, other_process_rows_excluded=excluded,
                      clock="trace-relative nanoseconds", status="imported_trace_intervals",
                      reason="Target-process intervals imported. Request clock alignment and complete GPU queue coverage are unavailable.")
        active = [{"kind": "gpu_busy", "start": row["start_ns"] / 1e9, "end": row["end_ns"] / 1e9,
                   "evidence": "native metal-gpu-intervals state=Active"}
                  for row in intervals if row["gpu_active"] and row["end_ns"] > row["start_ns"]]
        if active:
            bounds = (min(row["start"] for row in active), max(row["end"] for row in active))
            report["trace_gpu_active_union_seconds"] = summarize_spans(active, bounds)["by_kind_seconds"]["gpu_busy"]
        else:
            report["trace_gpu_active_union_seconds"] = None
        report["clock_anchor"] = anchor
        try:
            duration_ns = _decimal_nanoseconds(runs[0].findtext("info/summary/duration"))
        except ValueError:
            duration_ns = None
        report["request_window_analysis"] = correlate_request_window(
            intervals, anchor, request_window, expected_pid, report["schemas"], duration_ns)
        if report["request_window_analysis"]["status"] == "available":
            report["reason"] = "Target-process intervals temporally correlated with the request; causal ownership and GPU idle remain unavailable."
        temporal = report["request_window_analysis"]
        report["cpu_request_samples"] = {"status": "unavailable",
                                         "reason": "raw native CPU samples or valid request clock/window unavailable"}
        if temporal["status"] == "available" and "time-sample" in cpu_exports:
            try:
                profile_xml = cpu_exports["time-profile"].read_text() if "time-profile" in cpu_exports else None
                report["cpu_request_samples"] = parse_cpu_samples(
                    cpu_exports["time-sample"].read_text(), profile_xml, expected_pid,
                    temporal["covered_trace_window_ns"])
            except (OSError, ValueError, ET.ParseError) as exc:
                report["cpu_request_samples"]["reason"] = str(exc)
    except (OSError, ValueError, subprocess.TimeoutExpired, ET.ParseError) as exc:
        report["reason"] = str(exc)
    report["artifacts"] = _artifacts(output)
    _save(output / "import.json", report)
    return report


def _artifacts(output):
    return [{"path": str(path.relative_to(output)), "sha256": _sha(path), "bytes": path.stat().st_size}
            for path in sorted(output.rglob("*")) if path.is_file() and path.name != "profile.json"]




_FORBIDDEN_PROFILE_ENV = ("DYLD_INSERT_LIBRARIES", "LD_PRELOAD", "METAL_CAPTURE_ENABLED")


def _check_clean_environment(environment, label):
    forbidden = [key for key in environment
                 if key.startswith("METAL_XRAY_CAPTURE_") or key in _FORBIDDEN_PROFILE_ENV]
    if forbidden:
        raise ValueError(f"{label} refuses instrumentation environment: " + ", ".join(sorted(forbidden)))


def _write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text)


def _terminate_process_group(process, grace=5.0):
    deadline = time.monotonic() + grace
    try:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        while time.monotonic() < deadline:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:  # macOS: only processes that exited but are not collected yet
                pass
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()

def _parse_positive_pid(value, label="shader profile process"):
    if type(value) is bool:
        raise ValueError(f"{label} must be a positive integer pid")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{label} must be a positive integer pid")
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isascii() and text.isdigit() and int(text) > 0:
            return int(text)
    raise ValueError(f"{label} must be a positive integer pid")


def _process_pid(node, resolve):
    """Exact pid from a <process> cell; <pid> element is authoritative over fmt."""
    if node is None or node.tag == "sentinel":
        return None
    child = node.find("pid")
    if child is not None:
        resolved = resolve(child)
        if resolved is None or resolved.tag == "sentinel":
            return None
        text = (resolved.text or "").strip()
        return int(text) if text.isascii() and text.isdigit() and int(text) > 0 else None
    label = node.get("fmt") or node.text or ""
    match = re.search(r"\(\s*(?:pid:\s*)?(\d+)\s*\)\s*$", label)
    if not match:
        return None
    digits = match.group(1)
    return int(digits) if digits.isascii() and digits.isdigit() and int(digits) > 0 else None


_LOAD_STARTUP_HINTS = ("ops_red_", "affine_quantize", "quantize_fc", "copy_contiguous")


def suggest_steady_state_start(buckets):
    """Advisory trace timestamp (seconds) after startup/load buckets end, or None if unclear."""
    if not buckets or len(buckets) < 2:
        return None
    last_load_idx = -1
    for i, b in enumerate(buckets):
        top = b.get("top_kernels") or []
        if not top:
            continue
        top_name = str(top[0].get("name", "")).lower()
        if any(tok in top_name for tok in _LOAD_STARTUP_HINTS):
            last_load_idx = i
    if last_load_idx >= 0 and last_load_idx + 1 < len(buckets):
        return float(buckets[last_load_idx + 1]["start_s"])
    return None


def parse_sushi_engine_log(text):
    """Extract GPU busy %, MTP trace timings, spec-stats, and bench tok/s from a Sushi log."""
    out = {}
    busy_matches = re.findall(
        r"\[engine\]\s+GPU busy\s+(\d+)\s+ms,\s+idle between passes\s+(\d+)\s+ms\s+\((\d+)%\s+busy\)",
        text,
    )
    if busy_matches:
        b_ms, i_ms, pct = busy_matches[-1]
        out["gpu_busy_ms"] = int(b_ms)
        out["gpu_idle_ms"] = int(i_ms)
        out["gpu_busy_pct"] = int(pct)
    mtp_matches = re.findall(
        r"\[mtp-trace\][^\n]*?total=(\d+(?:\.\d+)?)[^\n]*?build=(\d+(?:\.\d+)?)\s+ple=(\d+(?:\.\d+)?)\s+ple_sync=(\d+(?:\.\d+)?)\s+dispatch=(\d+(?:\.\d+)?)\s+wait=(\d+(?:\.\d+)?)",
        text,
    )
    if mtp_matches:
        tot, bld, ple, ple_sync, disp, wt = mtp_matches[-1]
        out["mtp_trace"] = {
            "total_ms": float(tot),
            "build_ms": float(bld),
            "ple_ms": float(ple),
            "ple_sync_ms": float(ple_sync),
            "dispatch_ms": float(disp),
            "wait_ms": float(wt),
        }
    spec_matches = re.findall(
        r"\[spec-stats\]\s+mode=(\S+)[^\n]*?avg_per_round=(\d+(?:\.\d+)?)\s+per_draft_pct=(\d+(?:\.\d+)?)%",
        text,
    )
    if spec_matches:
        mode, avg_r, pct = spec_matches[-1]
        out["spec_stats"] = {
            "mode": mode,
            "avg_per_round": float(avg_r),
            "per_draft_pct": float(pct),
        }
    bench_matches = re.findall(
        r"\[bench\][^\n]*?prefill\s+(\d+(?:\.\d+)?)\s+tok/s[^\n]*?decode\s+(\d+(?:\.\d+)?)\s+tok/s",
        text,
    )
    if bench_matches:
        pref, dec = bench_matches[-1]
        out["prefill_tok_s"] = float(pref)
        out["decode_tok_s"] = float(dec)
    return out


def _parse_nonneg_seconds(value, label, *, allow_zero=True):
    if value is None:
        return None
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    val = float(value)
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{label} must be finite and {bound}")
    return val


def parse_shader_intervals(text, pid=None, *, start_after=None, end_before=None, bucket_seconds=None):
    """Aggregate sampled kernels filtered to the exact launched process pid and optional time window."""
    start_after_s = _parse_nonneg_seconds(start_after, "start_after", allow_zero=True)
    end_before_s = _parse_nonneg_seconds(end_before, "end_before", allow_zero=False)
    bucket_s = _parse_nonneg_seconds(bucket_seconds, "bucket_seconds", allow_zero=False)
    if start_after_s is not None and end_before_s is not None and end_before_s <= start_after_s:
        raise ValueError("end_before must be greater than start_after")
    start_after_ns = None if start_after_s is None else int(round(start_after_s * 1e9))
    end_before_ns = None if end_before_s is None else int(round(end_before_s * 1e9))
    bucket_ns = None if bucket_s is None else max(1, int(round(bucket_s * 1e9)))
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("invalid shader interval XML") from exc
    resolve = _xml_reference_resolver(root)
    schemas = root.findall(".//schema")
    if len(schemas) != 1:
        raise ValueError("shader interval table must contain exactly one schema")
    schema = schemas[0]
    schema_name = schema.get("name")
    if schema_name is not None:
        if schema_name != "metal-shader-profiler-intervals":
            raise ValueError("unexpected shader interval schema: " + schema_name)
    else:
        table = root.find(".//table")
        if table is None or table.get("schema") != "metal-shader-profiler-intervals":
            raise ValueError("unexpected shader interval table schema")
    columns = [column.findtext("mnemonic") for column in schema.findall("col")]
    if len(set(columns)) != len(columns):
        raise ValueError("shader interval schema has duplicate columns")
    required = {"name", "start", "duration", "process"}
    if not required <= set(columns):
        raise ValueError("shader interval table lacks required columns")
    expected_pid = None if pid is None else _parse_positive_pid(pid)
    aggregate = {}
    bucket_totals = {}
    bucket_samples = {}
    matched = excluded = window_excluded = 0
    for row in root.iter("row"):
        cells = list(row)
        if len(cells) != len(columns):
            raise ValueError("shader interval row does not match schema columns")
        values = {}
        for name, cell in zip(columns, cells):
            resolved = resolve(cell)
            values[name] = None if (resolved is None or resolved.tag == "sentinel") else resolved
        if expected_pid is not None and _process_pid(values.get("process"), resolve) != expected_pid:
            excluded += 1
            continue
        name_node = values.get("name")
        if name_node is None:
            continue
        name = (name_node.get("fmt") or name_node.text or "?").strip()
        name = re.sub(r" \(\d+\)$", "", name)
        try:
            start = int(values["start"].text)
            duration = int(values["duration"].text)
        except (AttributeError, KeyError, TypeError, ValueError):
            raise ValueError("shader interval lacks numeric start or duration") from None
        if start < 0 or duration < 0:
            raise ValueError("shader interval has negative start or duration")
        if ((start_after_ns is not None and start < start_after_ns)
                or (end_before_ns is not None and start >= end_before_ns)):
            window_excluded += 1
            continue
        aggregate.setdefault(name, [0, 0])
        aggregate[name][0] += 1
        aggregate[name][1] += duration
        if bucket_ns is not None:
            bidx = start // bucket_ns
            bmap = bucket_totals.setdefault(bidx, {})
            bmap[name] = bmap.get(name, 0) + duration
            bucket_samples[bidx] = bucket_samples.get(bidx, 0) + 1
        matched += 1
    total = sum(value[1] for value in aggregate.values())
    kernels = [{
        "name": name,
        "samples": samples,
        "seconds": duration / 1e9,
        "avg_us": (duration / samples) / 1e3 if samples else 0.0,
        "share": duration / total if total else 0.0,
    } for name, (samples, duration) in aggregate.items()]
    kernels.sort(key=lambda item: (-item["seconds"], item["name"]))
    result = {
        "total_seconds": total / 1e9,
        "kernels": kernels,
        "matched_rows": matched,
        "excluded_rows": excluded,
        "window_excluded_rows": window_excluded,
    }
    if bucket_ns is not None:
        buckets = []
        for bidx in sorted(bucket_totals):
            bmap = bucket_totals[bidx]
            btot = sum(bmap.values())
            top = sorted(bmap.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            buckets.append({
                "start_s": round(bidx * bucket_s, 3),
                "end_s": round((bidx + 1) * bucket_s, 3),
                "total_ms": round(btot / 1e6, 3),
                "samples": bucket_samples[bidx],
                "top_kernels": [
                    {"name": kname, "share": round(kdur / btot, 4) if btot else 0.0}
                    for kname, kdur in top
                ],
            })
        result["buckets"] = buckets
        suggested = suggest_steady_state_start(buckets)
        if suggested is not None:
            result["suggested_steady_state_start_s"] = suggested
    return result


def _xctrace_env_args(launch_env):
    """Build explicit `--env KEY=VALUE` flags so `xctrace record --launch` forwards child env vars."""
    if not launch_env:
        return []
    args = []
    for key in sorted(launch_env):
        value = launch_env[key]
        if (not isinstance(key, str) or not key or "=" in key or "\x00" in key
                or not isinstance(value, str) or "\x00" in value):
            raise ValueError(f"invalid xctrace launch env entry for {key!r}")
        args.extend(("--env", f"{key}={value}"))
    return args


def _sushi_bench_argv(command, max_tokens=128, *, bench_output=None):
    """Turn a sushi `serve` or `bench` adapter launch into an in-process `sushi bench` command."""
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("shader profile max_tokens must be an integer in [1, 4096]")
    if not command:
        raise ValueError("shader profile requires a launch command")
    strip_value_flags = (
        "--host", "--port", "--max-concurrent", "--shutdown-persist-secs",
        "--log-file", "--api-key", "--api-key-env", "--admin-key", "--admin-key-env",
        "--mcp-port", "--parent-pid", "--prompt", "--max-tokens",
        "--tokens", "--out", "--rungs",
    )
    strip_bool_flags = (
        "--serve", "--api-key-strict", "--no-update-check",
        "--code-only", "--prose-only",
    )
    argv = [command[0], "bench"]
    index = 1
    if index < len(command) and command[index] in ("serve", "bench"):
        index += 1
    has_model = False
    while index < len(command):
        argument = command[index]
        if argument in strip_bool_flags:
            index += 1
            continue
        if argument in strip_value_flags:
            if index + 1 >= len(command) or command[index + 1].startswith("-"):
                raise ValueError("missing value for " + argument)
            index += 2
            continue
        if any(argument.startswith(flag + "=") for flag in strip_value_flags):
            index += 1
            continue
        if argument == "--model":
            if index + 1 >= len(command) or command[index + 1].startswith("-"):
                raise ValueError("missing value for --model")
            has_model = True
            argv.extend((argument, command[index + 1]))
            index += 2
            continue
        if argument.startswith("--model=") and len(argument) > len("--model="):
            has_model = True
        argv.append(argument)
        index += 1
    if not has_model:
        raise ValueError("sushi shader profile requires --model <pack> in launch command")
    argv.extend(("--rungs", "4k", "--tokens", str(max_tokens), "--code-only"))
    if bench_output is not None:
        argv.extend(("--out", str(bench_output)))
    return argv


def _prompt_argv(command, prompt=None, max_tokens=128, *, engine_name="mlx-serve", bench_output=None):
    """Turn an mlx-serve or sushi adapter launch into a one-shot offline command for shader tracing."""
    if engine_name == "sushi":
        return _sushi_bench_argv(command, max_tokens=max_tokens, bench_output=bench_output)
    if engine_name != "mlx-serve":
        raise ValueError("shader profile prompt mode currently supports only mlx-serve and sushi")
    if not isinstance(prompt, str) or not prompt or "\x00" in prompt:
        raise ValueError("shader profile requires a nonempty prompt without NUL")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("shader profile max_tokens must be an integer in [1, 4096]")
    if not command:
        raise ValueError("shader profile requires a launch command")
    strip_value_flags = ("--host", "--port", "--max-concurrent",
                         "--shutdown-persist-secs", "--log-file", "--max-tokens")
    argv = [command[0]]
    index = 1
    while index < len(command):
        argument = command[index]
        if argument == "--serve":
            index += 1
            continue
        if argument == "--prompt":
            if index + 1 >= len(command):
                raise ValueError("missing value for --prompt")
            index += 2
            continue
        if argument.startswith("--prompt="):
            index += 1
            continue
        if argument in strip_value_flags:
            if index + 1 >= len(command) or command[index + 1].startswith("-"):
                raise ValueError("missing value for " + argument)
            index += 2
            continue
        if any(argument.startswith(flag + "=") for flag in strip_value_flags):
            index += 1
            continue
        argv.append(argument)
        index += 1
    argv.extend(("--prompt", prompt, "--max-tokens", str(max_tokens)))
    return argv


def _launched_process(trace, output=None):
    """Launched target identity and exit from the single-run TOC; never a display label."""
    try:
        export = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc"],
                                capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as exc:
        if output is not None:
            _write_private(Path(output) / "export.log", "xctrace TOC export timed out\n")
        raise ValueError("trace target export timed out; see export.log") from exc
    if output is not None:
        _write_private(Path(output) / "toc.xml", export.stdout or "")
        if export.returncode:
            _write_private(Path(output) / "export.log", export.stderr or "")
    if export.returncode:
        raise ValueError("trace target export failed; see export.log")
    try:
        root = ET.fromstring(export.stdout)
    except ET.ParseError as exc:
        raise ValueError("invalid trace TOC XML") from exc
    runs = root.findall("run")
    if len(runs) != 1:
        raise ValueError("trace TOC must contain exactly one run")
    node = runs[0].find("info/target/process[@type='launched']")
    if node is None:
        raise ValueError("trace lacks a launched target process")
    pid = _parse_positive_pid(node.get("pid"), "launched target")
    end_reason = runs[0].findtext("info/summary/end-reason")
    dur_txt = runs[0].findtext("info/summary/duration")
    duration_ns: int | None = None
    if dur_txt:
        try:
            dur_f = float(dur_txt.strip())
            if math.isfinite(dur_f) and dur_f > 0:
                duration_ns = int(round(dur_f * 1e9))
        except ValueError:
            pass
    return {"pid": pid, "exit_status": node.get("return-exit-status"),
            "termination_reason": node.get("termination-reason"), "name": node.get("name"),
            "end_reason": end_reason, "duration_ns": duration_ns}


def _stopped_at_time_limit(target):
    """The recorder ended the run at --time-limit; a target that failed by itself does not count."""
    # xctrace of Xcode 16.4 kills the target then, and the trace says so.
    killed = (target["exit_status"], (target.get("termination_reason") or "").strip()) == ("9", "SIGKILL")
    return ((killed or target["exit_status"] in (None, "0"))
            and bool(target.get("end_reason") and "time limit" in target["end_reason"].lower()))


def shader_profile(
    manifest_path,
    output,
    prompt=None,
    seconds=10,
    max_tokens=128,
    *,
    start_after=None,
    end_before=None,
    bucket_seconds=None,
    metal3_counters=False,
    thermal_gate_c=None,
):
    """Rank Metal kernels by sampled GPU time from a prompt-mode or sushi bench trace."""
    if sys.platform != "darwin" or not shutil.which("xcrun"):
        raise ValueError("shader profiling requires macOS and Xcode xctrace")
    if type(seconds) is not int or not 1 <= seconds <= 120:
        raise ValueError("shader profile seconds must be an integer in [1, 120]")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("shader profile max_tokens must be an integer in [1, 4096]")
    start_after_s = _parse_nonneg_seconds(start_after, "start_after", allow_zero=True)
    end_before_s = _parse_nonneg_seconds(end_before, "end_before", allow_zero=False)
    bucket_s = _parse_nonneg_seconds(bucket_seconds, "bucket_seconds", allow_zero=False)
    if start_after_s is not None and end_before_s is not None and end_before_s <= start_after_s:
        raise ValueError("end_before must be greater than start_after")
    if thermal_gate_c is not None:
        from .thermal_guard import validate_thermal_gate_c
        validate_thermal_gate_c(thermal_gate_c)
    manifest, command, cwd, executable_hash, endpoint, frozen = engine._manifest(Path(manifest_path))
    if manifest.get("capture"):
        raise ValueError("shader profile cannot use capture options")
    engine_name = manifest.get("engine")
    launch_env = dict(manifest["launch"].get("env", {}))
    prev_m4 = launch_env.get("SUSHI_METAL4", os.environ.get("SUSHI_METAL4"))
    forced_m3 = bool(metal3_counters and engine_name == "sushi" and str(prev_m4) != "0")
    if metal3_counters and engine_name == "sushi":
        launch_env["SUSHI_METAL4"] = "0"
    environment = {**os.environ, **launch_env}
    _check_clean_environment(environment, "shader profile")
    xctrace_env = _xctrace_env_args(launch_env)
    output = Path(output).absolute()
    bench_output = (output / "sushi-bench") if engine_name == "sushi" else None
    argv = _prompt_argv(command, prompt, max_tokens=max_tokens, engine_name=engine_name,
                        bench_output=bench_output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    _save(output / "manifest.json", manifest)
    trace = output / "metal.trace"
    record = ["xcrun", "xctrace", "record", "--template", "Metal System Trace",
              "--instrument", "Metal GPU Counters", "--time-limit", str(seconds) + "s",
              "--no-prompt", *xctrace_env, "--output", str(trace), "--launch", "--", *argv]
    _save(output / "record-command.json", {"argv": record, "cwd": str(cwd),
                                           "executable_sha256": executable_hash})
    record_log = output / "record.log"
    gate_info = None
    recorder = None
    telemetry = None
    if thermal_gate_c is not None:
        from .thermal_guard import ClockThermalRecorder, wait_thermal_gate
        gate_info = wait_thermal_gate(thermal_gate_c)
        recorder = ClockThermalRecorder()
    fd = os.open(record_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "wb") as log_stream:
        try:
            if recorder is not None:
                recorder.start()
            process = subprocess.Popen(record, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=log_stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.wait(timeout=seconds + 180)
            except BaseException as exc:
                _terminate_process_group(process)
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise ValueError("xctrace record timed out; see record.log") from None
                raise
        finally:
            if recorder is not None:
                telemetry = recorder.stop()
    # xctrace can save a usable trace and still exit non-zero, for example when it
    # stops the target at --time-limit; the trace then says what happened.
    record_failed = f"xctrace record failed (exit status {process.returncode}); see record.log"
    if process.returncode and not trace.exists():
        raise ValueError(record_failed)
    if _sha(command[0]) != executable_hash:
        raise ValueError("launch executable changed during shader profile")
    for original, resolved, digest in frozen:
        if original.resolve(strict=True) != resolved or _sha(resolved) != digest:
            raise ValueError("declared artifact changed during shader profile")
    try:
        target = _launched_process(trace, output)
    except ValueError as exc:
        if process.returncode:
            raise ValueError(f"{record_failed} ({exc})") from exc
        raise
    clean_exit = (target["exit_status"] == "0"
                  and (target["termination_reason"] or "").strip() == "exit(0)")
    time_limited = _stopped_at_time_limit(target)
    if process.returncode and clean_exit and not time_limited:
        raise ValueError(record_failed)
    scope = "sampled Metal shader profiler intervals from one offline run; not an acceptance benchmark"
    limitations = [
        "Shader profiler intervals are statistical GPU samples, not exact total kernel runtime or served throughput.",
        "Prompt-mode offline execution omits HTTP serving, scheduling, and concurrency overhead.",
        "Native traces may contain environment metadata and must remain private.",
    ]
    if forced_m3:
        limitations.append(
            "Forced SUSHI_METAL4=0 (--metal3-counters) because Apple xctrace Metal GPU shader-profiler intervals "
            "do not fire on Metal 4 command buffers; relative kernel shares reflect Metal 3 execution and can "
            "slightly under- or over-weight Metal 4 NAX / cooperative_tensor kernels compared to production Metal 4 runs. "
            "Use stream-profile (SUSHI_METAL4=1) for Metal 4 GPU busy/idle and confirm speedups under native Metal 4."
        )
    if start_after_s is not None or end_before_s is not None:
        limitations.append(f"Filtered shader samples to trace window [{start_after_s or 0.0}s, {end_before_s if end_before_s is not None else 'end'}s).")
    if time_limited:
        limitations.append("Recording stopped at --time-limit before prompt completion; kernel shares reflect the sampled window only.")
    if process.returncode:
        limitations.append(f"xctrace exited with status {process.returncode} after saving the trace; see record.log.")
    if not (clean_exit or time_limited):
        report = {"version": 1, "kind": "shader_profile", "ok": False, "prompt": prompt,
                  "max_tokens": max_tokens, "executable_sha256": executable_hash,
                  "metal3_counters_forced": forced_m3,
                  "process": target, "reason": "launched target did not exit cleanly",
                  "record": record, "scope": scope, "limitations": limitations,
                  "total_seconds": 0.0, "kernels": [], "matched_rows": 0, "excluded_rows": 0,
                  "window_excluded_rows": 0}
        _save(output / "shader-profile.json", report)
        return report
    xpath = '/trace-toc/run[1]/data/table[@schema="metal-shader-profiler-intervals"]'
    try:
        export = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", xpath],
                                capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as exc:
        _write_private(output / "export.log", "shader interval export timed out\n")
        raise ValueError("shader interval export timed out; see export.log") from exc
    _write_private(output / "shader-intervals.xml", export.stdout or "")
    _write_private(output / "export.log", export.stderr or "")
    if export.returncode:
        raise ValueError("shader interval export failed; see export.log")
    intervals = parse_shader_intervals(
        export.stdout,
        target["pid"],
        start_after=start_after_s,
        end_before=end_before_s,
        bucket_seconds=bucket_s,
    )
    report = {"version": 1, "kind": "shader_profile", "prompt": prompt,
              "max_tokens": max_tokens, "executable_sha256": executable_hash,
              "metal3_counters_forced": forced_m3,
              "process": target, "record": record, "scope": scope, "limitations": limitations,
              **intervals}
    if gate_info is not None:
        report["thermal_gate"] = gate_info
    if telemetry is not None:
        report["telemetry"] = telemetry
    if bench_output is not None:
        bench_log = Path(bench_output) / "server.log"
        if bench_log.is_file():
            try:
                eng_tel = parse_sushi_engine_log(bench_log.read_text(encoding="utf-8", errors="replace"))
                if eng_tel:
                    report["engine_telemetry"] = eng_tel
            except OSError:
                pass
    if not intervals["kernels"] or not intervals["matched_rows"]:
        if intervals.get("window_excluded_rows", 0) > 0:
            reason = "no shader samples fell inside the requested time window"
        elif engine_name == "sushi" and str(environment.get("SUSHI_METAL4", "")) != "0":
            reason = ("no shader samples matched the launched process "
                      "(Metal 4 command buffers do not emit xctrace shader-profiler intervals; "
                      "retry with --metal3-counters or SUSHI_METAL4=0 in launch.env)")
        else:
            reason = "no shader samples matched the launched process"
        report.update(ok=False, reason=reason)
    else:
        report["ok"] = True
    _save(output / "shader-profile.json", report)
    return report


def profile_engine(manifest_path, output, config=None):
    """Profile a fresh owned engine without capture injection; preserve failures."""
    config = ProfileConfig() if config is None else config
    if not isinstance(config, ProfileConfig):
        raise ValueError("config must be ProfileConfig")
    manifest, command, cwd, executable_hash, endpoint, frozen = engine._manifest(manifest_path)
    if manifest.get("capture"):
        raise ValueError("production profile cannot use capture options")
    environment = {**os.environ, **manifest["launch"].get("env", {})}
    _check_clean_environment(environment, "production profile")
    engine._port_free(endpoint)
    output = Path(output).absolute()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    _save(output / "manifest.json", manifest)
    _save(output / "profile-config.json", asdict(config))
    report = {"version": 1, "ok": False, "accepted_optimization": False,
              "engine": manifest["engine"], "backend": manifest["backend"],
              "command": command, "executable_sha256": executable_hash,
              "scope": "owned uninstrumented engine, externally sampled request; not an acceptance benchmark",
              "gpu": {"status": "unavailable", "reason": "No verified native GPU interval/clock adapter",
                      "busy_seconds": None, "idle_seconds": None},
              "hypotheses": [], "limitations": [
                  "External sampling can perturb latency; no speedup or GPU causality is inferred.",
                  "Sample includes all target threads and blocked states, not CPU-work fractions.",
                  "Aggregate sample has no per-stack timestamps; pre/post-request stacks cannot be removed.",
                  "Listener process only; separate worker processes and GPU work are outside CPU coverage.",
                  "Committed token counts are terminal engine-reported usage, not independent tokenizer verification.",
                  "Declared artifacts and executable hash do not prove complete loaded-model provenance."]}
    try:
        if sys.platform != "darwin" or not Path("/usr/bin/sample").is_file():
            raise ValueError("CPU profiling unavailable: macOS /usr/bin/sample is required")
        with engine.owned_process(command, cwd, environment, output) as process:
            launch_start = time.monotonic_ns()
            engine.ready_engine(process, endpoint, manifest, output)
            report["startup_through_warmup_seconds"] = (time.monotonic_ns() - launch_start) / 1e9
            timeout = manifest.get("timeouts", {}).get("request", 60)
            pid = _listener_pid(endpoint, process)
            identity = _identity(pid, process.pid)
            report["process"] = identity
            request = dict(manifest["request"], stream=False)
            _save(output / "request.json", request)
            sample_dir = output / "cpu"
            sample_dir.mkdir(mode=0o700)
            sample_path = sample_dir / "sample.txt"
            sample_command = ["/usr/bin/sample", str(pid), str(config.seconds), str(config.interval_ms),
                              "-file", str(sample_path)]
            report["sampler"] = {"command": sample_command, "executable_sha256": _sha("/usr/bin/sample")}
            with ExitStack() as stack:
                native = None
                if config.native_metal:
                    native_dir = output / "native"
                    native_dir.mkdir(mode=0o700)
                    notification, descriptor = stack.enter_context(_trace_start_notification())
                    native_command = ["xcrun", "xctrace", "record", "--template", "Metal System Trace",
                                      "--attach", str(pid), "--time-limit", str(config.seconds) + "s",
                                      "--no-prompt", "--notify-tracing-started", notification,
                                      "--output", str(native_dir / "metal.trace")]
                    native = stack.enter_context(engine.owned_process(native_command, cwd, os.environ.copy(), native_dir))
                    report["native_command"] = native_command
                    report["native_readiness"] = _wait_trace_started(native, descriptor)
                # Native initialization can take longer than the entire CPU
                # sampling window. Start sample only after recording is active.
                sampler_start = time.monotonic_ns()
                sampler = stack.enter_context(engine.owned_process(sample_command, cwd, os.environ.copy(), sample_dir))
                report["sampler"]["readiness"] = _wait_sample_started(sampler, sample_dir, pid)
                if native is not None:
                    elapsed = (time.monotonic_ns() - report["native_readiness"]["observed_monotonic_ns"]) / 1e9
                    if native.poll() is not None or elapsed >= config.seconds:
                        raise ValueError("native recording window expired during CPU sampler startup; request not sent")
                begin_wall, begin = time.time_ns(), time.monotonic_ns()
                report["request_window"] = {"start_unix_ns": begin_wall, "start_monotonic_ns": begin}
                try:
                    response = engine._http(endpoint, "POST", "/chat/completions", request, timeout)
                finally:
                    end = time.monotonic_ns()
                    report["request_window"].update(end_monotonic_ns=end, end_unix_ns=time.time_ns(),
                                                    latency_seconds=(end - begin) / 1e9)
                _save(output / "response.json", response)
                usage = engine._completion(response, manifest["model"])
                if "expected_cached_tokens" in manifest:
                    actual = engine._object(usage.get("prompt_tokens_details"), "prompt token details").get("cached_tokens")
                    if type(actual) is not int or actual != manifest["expected_cached_tokens"]:
                        raise ValueError("actual cache state differs from expected cached tokens")
                report["work"] = {"usage": usage, "committed_tokens": usage["completion_tokens"],
                                  "committed_tokens_per_second": usage["completion_tokens"] / ((end - begin) / 1e9)}
                sampler.wait(timeout=config.seconds + 10)
                report["sampler"].update(start_monotonic_ns=sampler_start, end_monotonic_ns=time.monotonic_ns(),
                                          returncode=sampler.returncode)
                if sampler.returncode or not sample_path.is_file():
                    raise ValueError("native CPU sampler failed; see cpu/stderr.log")
                sample = parse_sample(sample_path.read_text(errors="replace"), pid)
                report["cpu"] = sample
                report["hypotheses"] = rank_hypotheses(sample)
                started = sample["sample_start_unix_ns"]
                if started is not None:
                    nominal_end = started + config.seconds * 1000000000
                    request_end = report["request_window"]["end_unix_ns"]
                    overlap = max(0, min(nominal_end, request_end) - max(started, begin_wall)) / 1e9
                    sample["nominal_request_overlap_seconds"] = overlap
                    sample["window_coverage"] = "nominal; aggregate report cannot filter boundary samples"
                    if not overlap:
                        report["hypotheses"] = []
                        sample["request_scope"] = "unavailable: sampling missed the request"
                else:
                    report["hypotheses"] = []
                    sample["request_scope"] = "unavailable: native report timestamp could not be parsed"
                if native is not None:
                    try:
                        native.wait(timeout=config.seconds + 10)
                        report["native_returncode"] = native.returncode
                        if native.returncode == 0 and (native_dir / "metal.trace").exists():
                            report["gpu"] = _import_metal_trace(native_dir / "metal.trace", output / "native-import",
                                                                pid, copy_trace=False, request_window=report["request_window"])
                            native_cpu = report["gpu"].get("cpu_request_samples", {})
                            if native_cpu.get("status") == "available":
                                report["hypotheses"] = [
                                    {"rank": index + 1, "hypothesis": "Investigate a timestamp-filtered running CPU PC",
                                     "evidence": row, "scope": "target PID, native Running/Timer Fired samples in the request window",
                                     "symbolization_status": "unavailable: verify captured image against executable before resolving code",
                                     "next_experiment": "Resolve this raw PC against matching release UUID/architecture/debug information before changing code.",
                                     "causal_status": "unproven", "predicted_speedup": None}
                                    for index, row in enumerate(native_cpu["pc_hotspots"][:10])]
                        else:
                            report["gpu"]["reason"] = "Metal System Trace recording failed; see native/stderr.log"
                    except subprocess.TimeoutExpired:
                        report["gpu"]["reason"] = "Metal System Trace recording exceeded its finite deadline"
            if _listener_pid(endpoint, process) != pid or _identity(pid, process.pid) != identity:
                raise ValueError("sampled process identity changed during request")
        if _sha(command[0]) != executable_hash:
            raise ValueError("launch executable changed during profile")
        for original, resolved, digest in frozen:
            if original.resolve(strict=True) != resolved or _sha(resolved) != digest:
                raise ValueError("declared artifact changed during profile")
        report["ok"] = True
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError, http.client.HTTPException) as exc:
        report["error"] = str(exc)
        if isinstance(exc, engine._HTTPStatusError):
            _save(output / "http-error.json", {
                "status": exc.status, "body": exc.content.decode("utf-8", errors="replace"),
            })
    except KeyboardInterrupt:
        report["error"] = "profile interrupted; owned processes cleaned up"
        raise
    finally:
        report["artifacts"] = _artifacts(output)
        canonical = json.dumps(report["artifacts"], sort_keys=True, separators=(",", ":")).encode()
        report["artifact_set_sha256"] = hashlib.sha256(canonical).hexdigest()
        _save(output / "profile.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seconds", type=int, default=2)
    parser.add_argument("--interval-ms", type=int, default=1)
    parser.add_argument("--native-metal", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = profile_engine(args.manifest, args.output,
                                ProfileConfig(args.seconds, args.interval_ms, args.native_metal))
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
