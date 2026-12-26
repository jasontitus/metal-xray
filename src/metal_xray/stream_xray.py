"""Cross-boundary CPU / GPU / SSD streaming profiler, critical-path analyzer, and Perfetto exporter.

Unifies two capture tiers onto one event schema (`sushi.timeline.v1`):
- Tier 1 (zero instrumentation): macOS `xctrace` (`Metal System Trace` + `System Call Trace`) + `macmon`.
- Tier 2 (exact Metal 4 causality): Sushi's opt-in `SUSHI_TIMELINE_TRACE=<path.jsonl>` hook.

Produces:
- Exact 3-lane critical-path decomposition (GPU compute, SSD-stalled GPU idle, CPU-stalled GPU idle,
  and hidden/overlapped SSD & CPU work).
- SSD boundary forensics (active NVMe GB/s vs ceiling, read-size histogram, p50/p95/p99 latency,
  direct-I/O ratio, expert cache hit rate).
- CPU boundary forensics (`verify_build`, `ple_sync`, `engram_wait`, `bounce_copy`, `lock_wait`).
- Per-layer stall hotspot table + actionable bottleneck prescriptions.
- Chrome / Perfetto Trace Event JSON (`.pftrace.json`) for `https://ui.perfetto.dev`.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any
import xml.etree.ElementTree as ET

from . import engine_adapter as engine
from .engine_profile import (
    _check_clean_environment,
    _launched_process,
    _parse_nonneg_seconds,
    _process_pid,
    _stopped_at_time_limit,
    _prompt_argv,
    _save,
    _sha,
    _terminate_process_group,
    _write_private,
    _xctrace_env_args,
    _xml_reference_resolver,
    parse_metal_intervals,
    parse_sushi_engine_log,
)
from .thermal_guard import ClockThermalRecorder, validate_thermal_gate_c, wait_thermal_gate

VALID_LANES = frozenset({"gpu", "cpu", "ssd", "mem"})
_SSD_WAIT_EVENTS = frozenset({"gpu.wait_slab", "gpu.wait_kvp", "ssd.wait_slab", "ssd.wait_kvp"})
_CPU_BLOCKING_EVENTS = frozenset({
    "cpu.verify_build",
    "cpu.draft",
    "cpu.ple_sync",
    "cpu.engram_wait",
    "cpu.route",
    "cpu.bounce_copy",
    "cpu.lock_wait",
    "cpu.prepare",
})
_SSD_READ_EVENTS = frozenset({"ssd.pread", "ssd.fill_pread", "ssd.kvp_read", "ssd.prefix_read", "ssd.read"})
_SSD_WRITE_EVENTS = frozenset({"ssd.pwrite", "ssd.kvp_write", "ssd.prefix_write", "ssd.write"})
_LANE_PID = {"gpu": 1, "cpu": 2, "ssd": 3, "mem": 4}


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _as_nonneg_int(value: Any, label: str) -> int:
    v = _as_int(value, label)
    if v < 0:
        raise ValueError(f"{label} must be non-negative")
    return v


def _validate_nvme_ceiling(nvme_ceiling_gbs: float) -> float:
    if (
        isinstance(nvme_ceiling_gbs, bool)
        or not isinstance(nvme_ceiling_gbs, (int, float))
        or not math.isfinite(float(nvme_ceiling_gbs))
        or float(nvme_ceiling_gbs) <= 0
    ):
        raise ValueError("nvme_ceiling_gbs must be a finite positive number")
    return float(nvme_ceiling_gbs)


def _merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = sorted((a, b) for a, b in spans if b > a)
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for a, b in valid[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            if b > pb:
                merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    return merged


def _interval_total(spans: list[tuple[int, int]]) -> int:
    return sum(b - a for a, b in spans)


def _intersect_intervals(a_list: list[tuple[int, int]], b_list: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a_list) and j < len(b_list):
        lo = max(a_list[i][0], b_list[j][0])
        hi = min(a_list[i][1], b_list[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a_list[i][1] < b_list[j][1]:
            i += 1
        else:
            j += 1
    return out


def _subtract_intervals(base: list[tuple[int, int]], cut: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not base or not cut:
        return list(base)
    out: list[tuple[int, int]] = []
    j = 0
    for a, b in base:
        cur = a
        while j < len(cut) and cut[j][1] <= cur:
            j += 1
        k = j
        while k < len(cut) and cut[k][0] < b:
            if cut[k][0] > cur:
                out.append((cur, cut[k][0]))
            cur = max(cur, cut[k][1])
            if cur >= b:
                break
            k += 1
        if cur < b:
            out.append((cur, b))
    return out


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _size_bucket(nbytes: int) -> str:
    if nbytes < 16 * 1024:
        return "<16KiB"
    if nbytes < 64 * 1024:
        return "16-64KiB"
    if nbytes < 256 * 1024:
        return "64-256KiB"
    if nbytes < 1024 * 1024:
        return "256KiB-1MiB"
    return ">=1MiB"


class _WindowedTimeline(list):
    """Event list carrying requested (trace-clipped) `[start_ns, end_ns]` window boundaries."""

    def __init__(
        self,
        iterable=(),
        *,
        window_bounds_ns: tuple[int, int] | None = None,
        window_requested: bool = False,
    ) -> None:
        super().__init__(iterable)
        self.window_bounds_ns = window_bounds_ns
        self.window_requested = window_requested


def _window_normalize_events(
    raw_events: list[dict[str, Any]],
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    origin_ns: int | None = None,
    trace_end_ns: int | None = None,
) -> list[dict[str, Any]]:
    window_requested = start_s is not None or end_s is not None
    if not raw_events and (trace_end_ns is None or trace_end_ns <= 0):
        return _WindowedTimeline(window_requested=window_requested)
    origin = origin_ns if origin_ns is not None else min(ev["ts_ns"] for ev in raw_events)
    obs_max_end = max(((ev["ts_ns"] - origin) + ev["dur_ns"] for ev in raw_events), default=0)
    raw_max_end = max(obs_max_end, (trace_end_ns - origin) if trace_end_ns is not None else 0)
    start_ns = None if start_s is None else int(round(start_s * 1e9))
    end_ns = None if end_s is None else int(round(end_s * 1e9))
    if window_requested:
        if start_ns is not None and start_ns > raw_max_end:
            return _WindowedTimeline([], window_bounds_ns=None, window_requested=True)
        if end_ns is not None and start_ns is not None and end_ns <= start_ns:
            return _WindowedTimeline([], window_bounds_ns=None, window_requested=True)
        if end_ns is not None and end_ns <= 0:
            return _WindowedTimeline([], window_bounds_ns=None, window_requested=True)
    win_lo = min(max(0, start_ns), raw_max_end) if start_ns is not None else 0
    win_hi = min(end_ns, raw_max_end) if end_ns is not None else raw_max_end
    upper_exclusive = bool(end_ns is not None and end_ns <= raw_max_end)
    has_explicit_envelope = window_requested or trace_end_ns is not None
    if window_requested and upper_exclusive and win_hi <= win_lo:
        return _WindowedTimeline([], window_bounds_ns=None, window_requested=True)
    bounds = (win_lo, win_hi) if (has_explicit_envelope and win_hi > win_lo) else None

    normalized: list[dict[str, Any]] = []
    for ev in raw_events:
        rel = ev["ts_ns"] - origin
        dur = ev["dur_ns"]
        if dur == 0:
            if start_ns is not None and rel < start_ns:
                continue
            if end_ns is not None and rel >= end_ns:
                continue
            lo, new_dur = rel, 0
        else:
            end_rel = rel + dur
            lo = max(rel, start_ns) if start_ns is not None else rel
            hi = min(end_rel, end_ns) if end_ns is not None else end_rel
            if hi <= lo:
                continue
            new_dur = hi - lo
        ev_copy = dict(ev)
        ev_copy["ts_ns"] = lo
        ev_copy["dur_ns"] = new_dur
        if new_dur != dur and dur > 0 and ev_copy.get("bytes", 0) > 0:
            ev_copy["bytes"] = int(round(ev_copy["bytes"] * (new_dur / dur)))
        normalized.append(ev_copy)
    normalized.sort(key=lambda e: (e["ts_ns"], e["lane"], e["event"]))
    wt = _WindowedTimeline(normalized, window_bounds_ns=bounds, window_requested=window_requested)
    wt.window_upper_exclusive = upper_exclusive  # type: ignore[attr-defined]
    return wt


def parse_timeline_jsonl(
    source: str | Path,
    *,
    start_after: float | None = None,
    end_before: float | None = None,
) -> list[dict[str, Any]]:
    """Load `sushi.timeline.v1` JSONL events, normalizing timestamps relative to trace start."""
    start_s = _parse_nonneg_seconds(start_after, "start_after", allow_zero=True)
    end_s = _parse_nonneg_seconds(end_before, "end_before", allow_zero=False)
    if start_s is not None and end_s is not None and end_s <= start_s:
        raise ValueError("end_before must be greater than start_after")

    if isinstance(source, Path):
        text = source.expanduser().read_text(encoding="utf-8", errors="replace")
    elif isinstance(source, str):
        stripped = source.lstrip()
        if "\n" in source or stripped.startswith(("{", "#")) or stripped == "":
            text = source
        else:
            text = Path(source).expanduser().read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError("timeline source must be a file path or JSONL text")

    raw_events: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        def _parse_finite_float(num_s: str) -> float:
            val = float(num_s)
            if not math.isfinite(val):
                raise ValueError(f"non-finite float literal {num_s!r}")
            return val

        try:
            obj = json.loads(
                s,
                parse_float=_parse_finite_float,
                parse_constant=lambda c: (_ for _ in ()).throw(
                    ValueError(f"non-finite JSON constant {c!r}")
                ),
            )
        except ValueError as exc:
            raise ValueError(f"invalid timeline JSON on line {lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            continue
        lane = str(obj.get("lane", "")).lower()
        event = str(obj.get("event", "")).strip()
        if lane not in VALID_LANES or not event:
            continue
        if "ts_ns" not in obj:
            raise ValueError(f"timeline line {lineno} lacks integer ts_ns/dur_ns")
        ts_ns = _as_nonneg_int(obj["ts_ns"], f"timeline line {lineno} ts_ns")
        dur_ns = _as_nonneg_int(obj.get("dur_ns", 0), f"timeline line {lineno} dur_ns")
        ver = _as_int(obj.get("v", 1), f"timeline line {lineno} v")
        layer = _as_int(obj["layer"], f"timeline line {lineno} layer") if obj.get("layer") is not None else -1
        nbytes = _as_nonneg_int(obj["bytes"], f"timeline line {lineno} bytes") if obj.get("bytes") is not None else 0
        meta_raw = obj.get("meta")
        if meta_raw is not None and not isinstance(meta_raw, dict):
            raise ValueError(f"timeline line {lineno} meta must be a JSON object")
        meta = dict(meta_raw) if isinstance(meta_raw, dict) else {}
        if "hits" in meta:
            meta["hits"] = _as_nonneg_int(meta["hits"], f"timeline line {lineno} meta.hits")
        if "misses" in meta:
            meta["misses"] = _as_nonneg_int(meta["misses"], f"timeline line {lineno} meta.misses")
        raw_events.append({
            "v": ver,
            "ts_ns": ts_ns,
            "dur_ns": dur_ns,
            "lane": lane,
            "event": event,
            "tid": str(obj.get("tid") or lane),
            "layer": layer,
            "bytes": nbytes,
            "meta": meta,
        })

    return _window_normalize_events(raw_events, start_s=start_s, end_s=end_s)


# read, pread, readv, pread_nocancel, BSC_write, guarded_pwrite_np, "File Read"; the table has every
# call of the process, so not `bsdthread_create`, `readlink` or `mach_vm_read_overwrite`.
_FILE_IO_CALL_RE = re.compile(r"(?<![a-z])(?<!vm_)(p|file )?(read|write)v?(?![a-z])")


def parse_xctrace_file_activity(xml_text: str, *, pid: int | None = None) -> list[dict[str, Any]]:
    """Parse the `syscall` table of an `xctrace` System Call Trace into `sushi.timeline.v1` SSD events.

    Only calls that must be on a file: with a path, or with an offset (`pread`),
    which a pipe or a socket refuses.
    """
    return _parse_transfer_calls(xml_text, pid)[0]


def _parse_transfer_calls(xml_text: str, pid: int | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The reads and writes that are on a file, and those that can be on a pipe, a socket or a terminal as well."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError("invalid xctrace file-activity XML") from exc
    resolve = _xml_reference_resolver(root)
    events: list[dict[str, Any]] = []
    unproven: list[dict[str, Any]] = []
    for node in root.findall(".//node"):
        schema = node.find("schema")
        if schema is None:
            continue
        cols = [c.findtext("mnemonic") or "" for c in schema.findall("col")]
        if not cols:
            continue
        for row in node.findall("row"):
            cells = list(row)
            if len(cells) != len(cols):
                continue
            vals: dict[str, Any] = {}
            for col, cell in zip(cols, cells):
                rc = resolve(cell)
                vals[col] = None if (rc is None or rc.tag == "sentinel") else rc
            if pid is not None and _process_pid(vals.get("process"), resolve) != pid:
                continue

            def _first(*keys: str) -> Any:
                for k in keys:
                    if vals.get(k) is not None:
                        return vals[k]
                return None

            st_node = _first("start", "time")
            dur_node = _first("duration")
            if st_node is None or dur_node is None:
                continue
            try:
                ts_ns = int((st_node.text or "").strip())
                dur_ns = int((dur_node.text or "").strip())
            except ValueError:
                continue
            if ts_ns < 0 or dur_ns < 0:
                continue
            op_node = _first("call", "operation", "syscall", "name")  # xctrace of Xcode 16.4: "call"
            op = ((op_node.get("fmt") or op_node.text or "") if op_node is not None else "").lower()
            size_node = _first("bytes", "size", "byte-count")
            errno_node = vals.get("errno")
            if size_node is None and errno_node is not None and (errno_node.text or "").strip() == "0":
                size_node = vals.get("return")  # what the call really read or wrote
            nbytes = 0
            if size_node is not None:
                txt = (size_node.text or "").strip()
                if txt.isascii() and txt.isdigit():
                    nbytes = int(txt)
            path_node = _first("path", "file-path")
            fpath = ((path_node.get("fmt") or path_node.text or "") if path_node is not None else "").strip()
            call = _FILE_IO_CALL_RE.search(op)
            if call is None:
                continue
            if call.group(2) == "write":
                ev_name = "ssd.kvp_write" if fpath.endswith(".kvp") else "ssd.pwrite"
            else:
                ev_name = "ssd.kvp_read" if fpath.endswith(".kvp") else "ssd.pread"
            (events if call.group(1) or fpath else unproven).append({
                "v": 1,
                "ts_ns": ts_ns,
                "dur_ns": dur_ns,
                "lane": "ssd",
                "event": ev_name,
                "tid": "xctrace-io",
                "layer": -1,
                "bytes": nbytes,
                "meta": {"path": fpath, "op": op} if fpath else {"op": op},
            })
    return events, unproven


def _without_cut_line(text: str) -> str:
    """The timeline without a last line that ends inside its JSON object, as a killed writer leaves it."""
    start = text.rfind("\n") + 1
    if text[start:].lstrip().startswith("{"):
        try:
            json.JSONDecoder().raw_decode(text[start:].lstrip())
        except ValueError:
            return text[:start]
    return text


def _withhold_ssd_figures(report: dict[str, Any]) -> None:
    """Nothing was measured, so no figure may read as zero."""
    if "ssd" not in report:  # a report without events
        return
    report["ssd"] = {key: value if key == "nvme_ceiling_gbs" else None for key, value in report["ssd"].items()}
    for key in ("stalled_on_ssd_ms", "stalled_on_ssd_pct", "ssd_overlapped_ms", "ssd_overlap_pct"):
        report["critical_path"][key] = None
    report["io_paging_clamped"] = None


def _validate_window_bounds_ns(
    window_bounds_ns: Any, events: Any
) -> tuple[tuple[int, int] | None, bool]:
    if window_bounds_ns is not None:
        if (
            not isinstance(window_bounds_ns, (tuple, list))
            or len(window_bounds_ns) != 2
            or type(window_bounds_ns[0]) is not int
            or type(window_bounds_ns[1]) is not int
            or window_bounds_ns[0] < 0
            or window_bounds_ns[1] <= window_bounds_ns[0]
        ):
            raise ValueError(
                "window_bounds_ns must be a 2-int (start_ns, end_ns) pair with 0 <= start_ns < end_ns"
            )
        return (window_bounds_ns[0], window_bounds_ns[1]), True
    bounds = getattr(events, "window_bounds_ns", None)
    if (
        isinstance(bounds, tuple)
        and len(bounds) == 2
        and type(bounds[0]) is int
        and type(bounds[1]) is int
        and 0 <= bounds[0] < bounds[1]
    ):
        return bounds, bool(getattr(events, "window_upper_exclusive", True))
    return None, True


def _extract_dispatch_fc(meta: dict[str, Any]) -> dict[int, bool | int | float]:
    fc: dict[int, bool | int | float] = {}
    raw_flags = meta.get("fc_flags")
    if raw_flags is not None:
        if not isinstance(raw_flags, dict):
            raise ValueError("gpu.dispatch meta.fc_flags must be an object")
        for k, v in raw_flags.items():
            if not (isinstance(k, str) and k.strip().isascii() and k.strip().isdigit()) or not isinstance(v, bool):
                raise ValueError(f"invalid gpu.dispatch fc_flags entry {k!r}: {v!r}")
            fc[int(k.strip())] = v
    raw_ints = meta.get("fc_ints")
    if raw_ints is not None:
        if not isinstance(raw_ints, dict):
            raise ValueError("gpu.dispatch meta.fc_ints must be an object")
        for k, v in raw_ints.items():
            if not (isinstance(k, str) and k.strip().isascii() and k.strip().isdigit()) or type(v) is not int:
                raise ValueError(f"invalid gpu.dispatch fc_ints entry {k!r}: {v!r}")
            fc[int(k.strip())] = v
    raw_floats = meta.get("fc_floats")
    if raw_floats is not None:
        if not isinstance(raw_floats, dict):
            raise ValueError("gpu.dispatch meta.fc_floats must be an object")
        for k, v in raw_floats.items():
            if (
                not (isinstance(k, str) and k.strip().isascii() and k.strip().isdigit())
                or isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
            ):
                raise ValueError(f"invalid gpu.dispatch fc_floats entry {k!r}: {v!r}")
            fc[int(k.strip())] = float(v)
    return fc


def summarize_metal4_dispatches(
    events: list[dict[str, Any]],
    *,
    phase: int | None = None,
    top: int = 32,
    window_bounds_ns: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Aggregate `gpu.dispatch` events from `sushi.timeline.v1` into ranked Metal 4 kernel hotspots + live FCs."""
    import struct as _struct

    if phase is not None and type(phase) is not int:
        raise ValueError("phase must be an integer")
    bounds, upper_excl = _validate_window_bounds_ns(window_bounds_ns, events)

    buckets: dict[tuple[str, tuple[tuple[int, type, Any], ...]], dict[str, Any]] = {}
    total_ns = 0
    dispatch_count = 0
    for ev in events:
        if ev.get("event") != "gpu.dispatch":
            continue
        meta = ev.get("meta") or {}
        if not isinstance(meta, dict):
            continue
        ev_phase = meta.get("phase")
        if phase is not None and (type(ev_phase) is not int or ev_phase != phase):
            continue
        raw_kernel = meta.get("kernel")
        if not isinstance(raw_kernel, str) or not raw_kernel.strip():
            continue
        kernel = raw_kernel.strip()
        ts_ns = _as_nonneg_int(ev.get("ts_ns", 0), "gpu.dispatch.ts_ns")
        dur_ns = _as_nonneg_int(ev.get("dur_ns", 0), "gpu.dispatch.dur_ns")
        if bounds is not None:
            b_lo, b_hi = bounds
            a, b_end = ts_ns, ts_ns + dur_ns
            if dur_ns == 0:
                if ts_ns < b_lo or (ts_ns >= b_hi if upper_excl else ts_ns > b_hi):
                    continue
            else:
                if b_end <= b_lo or a >= b_hi:
                    continue
                dur_ns = max(0, min(b_end, b_hi) - max(a, b_lo))
        fc = _extract_dispatch_fc(meta)
        fc_sig = tuple(
            (idx, type(val), _struct.pack("<d", val) if isinstance(val, float) else val)
            for idx, val in sorted(fc.items())
        )
        key = (kernel, fc_sig)
        grid, tg = meta.get("grid"), meta.get("tg")
        if meta.get("groups") is False and isinstance(grid, list) and isinstance(tg, list):
            if len(grid) != len(tg) or any(type(x) is not int or x <= 0 for x in grid + tg):
                raise ValueError("invalid thread dispatch dimensions")
            grid = [(n + t - 1) // t for n, t in zip(grid, tg)]
        raw_pso_thr = meta.get("pso_max_threads")
        raw_pso_tg = meta.get("pso_tg_bytes")
        raw_dev_fam = meta.get("device_family") or meta.get("gpu_family")
        pso = (raw_pso_thr if type(raw_pso_thr) is int and raw_pso_thr > 0 else None,
               raw_pso_tg if type(raw_pso_tg) is int and raw_pso_tg >= 0 else None,
               raw_dev_fam.strip().lower() if isinstance(raw_dev_fam, str) and raw_dev_fam.strip() else None)
        b = buckets.get(key)
        if b is None:
            b = {
                "name": kernel,
                "dur_ns": 0,
                "samples": 0,
                "fc_values": fc,
                "pso": pso,
                "grid": grid if isinstance(grid, list) else None,
                "tg": tg if isinstance(tg, list) else None,
                "phases": defaultdict(int),
            }
            buckets[key] = b
        else:
            if (grid, tg) != (b["grid"], b["tg"]):
                b["mixed_geometry"] = True
            if pso != b["pso"]:
                b["mixed_pso"] = True
        b["dur_ns"] += dur_ns
        b["samples"] += 1
        if type(ev_phase) is int:
            b["phases"][ev_phase] += 1
        total_ns += dur_ns
        dispatch_count += 1

    ranked = sorted(buckets.values(), key=lambda x: (-x["dur_ns"], -x["samples"], x["name"]))[:top]
    kernels: list[dict[str, Any]] = []
    for b in ranked:
        secs = b["dur_ns"] / 1e9
        share = (b["dur_ns"] / total_ns) if total_ns > 0 else 0.0
        avg_us = (b["dur_ns"] / 1e3 / b["samples"]) if b["samples"] > 0 else 0.0
        entry: dict[str, Any] = {
            "name": b["name"],
            "share": round(share, 6),
            "seconds": round(secs, 6),
            "samples": b["samples"],
            "avg_us": round(avg_us, 2),
            "fc_values": b["fc_values"],
        }
        if b.get("mixed_pso"):
            entry["mixed_pso"] = True
        else:
            for field, value in zip(("pso_max_threads_per_tg", "pso_static_tg_bytes", "device_family"), b["pso"]):
                if value is not None:
                    entry[field] = value
        if b.get("mixed_geometry"):
            entry["mixed_geometry"] = True
        else:
            for field in ("grid", "tg"):
                if b[field] is not None:
                    entry[field] = b[field]
        if b["phases"]:
            entry["phases"] = dict(sorted(b["phases"].items()))
        kernels.append(entry)

    return {
        "total_seconds": round(total_ns / 1e9, 6),
        "dispatch_count": dispatch_count,
        "kernels": kernels,
    }


def analyze_stream_timeline(
    events: list[dict[str, Any]],
    *,
    nvme_ceiling_gbs: float = 6.5,
    window_bounds_ns: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute 3-lane CPU/GPU/SSD critical-path decomposition, forensics, and actionable findings."""
    ceiling_gbs = _validate_nvme_ceiling(nvme_ceiling_gbs)
    bounds, upper_excl = _validate_window_bounds_ns(window_bounds_ns, events)
    if not events and bounds is None:
        return {
            "ok": False,
            "kind": "stream_xray",
            "reason": "no timeline events in window",
            "event_count": 0,
        }

    gpu_pass_spans: list[tuple[int, int]] = []
    gpu_dispatch_spans: list[tuple[int, int]] = []
    saw_gpu_dispatch = False
    ssd_wait_spans: list[tuple[int, int]] = []
    ssd_all_spans: list[tuple[int, int]] = []
    ssd_read_spans: list[tuple[int, int]] = []
    cpu_block_spans: list[tuple[int, int]] = []

    read_lat_us: list[float] = []
    write_lat_us: list[float] = []
    read_size_hist: dict[str, int] = {
        "<16KiB": 0, "16-64KiB": 0, "64-256KiB": 0, "256KiB-1MiB": 0, ">=1MiB": 0,
    }
    total_read_bytes = 0
    total_write_bytes = 0
    reads_total = 0
    reads_direct = 0
    writes_total = 0
    cache_hits = 0
    cache_misses = 0

    cpu_by_event: dict[str, list[float]] = defaultdict(list)
    gpu_by_event: dict[str, list[float]] = defaultdict(list)
    layer_stats: dict[int, dict[str, Any]] = defaultdict(lambda: {
        "wait_ns": 0, "ssd_ns": 0, "engram_ns": 0,
        "read_bytes": 0, "write_bytes": 0, "reads": 0,
        "hits": 0, "misses": 0,
    })
    ssd_workers: set[str] = set()
    all_spans: list[tuple[int, int]] = []

    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            raise ValueError(f"event[{idx}] must be a dict")
        raw_a = _as_nonneg_int(ev.get("ts_ns"), f"event[{idx}].ts_ns")
        raw_d = _as_nonneg_int(ev.get("dur_ns", 0), f"event[{idx}].dur_ns")
        raw_b = raw_a + raw_d
        raw_nbytes = _as_nonneg_int(ev.get("bytes", 0), f"event[{idx}].bytes") if ev.get("bytes") is not None else 0
        if bounds is not None:
            if raw_d == 0:
                if raw_a < bounds[0] or (raw_a >= bounds[1] if upper_excl else raw_a > bounds[1]):
                    continue
                a, b, d, nbytes = raw_a, raw_a, 0, raw_nbytes
            else:
                a = max(raw_a, bounds[0])
                b = min(raw_b, bounds[1])
                if b <= a:
                    continue
                d = b - a
                nbytes = int(round(raw_nbytes * (d / raw_d))) if (d != raw_d and raw_nbytes > 0) else raw_nbytes
        else:
            a, b, d, nbytes = raw_a, raw_b, raw_d, raw_nbytes
        all_spans.append((a, b))
        lane = str(ev.get("lane", "")).lower()
        name = str(ev.get("event", "")).strip()
        layer = _as_int(ev.get("layer", -1), f"event[{idx}].layer") if ev.get("layer") is not None else -1
        meta = ev.get("meta") or {}
        if not isinstance(meta, dict):
            raise ValueError(f"event[{idx}].meta must be a dict")

        if meta.get("hits") is not None:
            hits_v = _as_nonneg_int(meta["hits"], f"event[{idx}].meta.hits")
            cache_hits += hits_v
            if layer >= 0:
                layer_stats[layer]["hits"] += hits_v
        if meta.get("misses") is not None:
            misses_v = _as_nonneg_int(meta["misses"], f"event[{idx}].meta.misses")
            cache_misses += misses_v
            if layer >= 0:
                layer_stats[layer]["misses"] += misses_v

        if name in _SSD_WAIT_EVENTS:
            ssd_wait_spans.append((a, b))
            if layer >= 0:
                layer_stats[layer]["wait_ns"] += d
        elif name == "gpu.dispatch":
            saw_gpu_dispatch = True
            if d > 0:
                gpu_dispatch_spans.append((a, b))
        elif name == "gpu.pass" or (
            lane == "gpu" and not name.startswith("gpu.wait") and name != "gpu.idle"
        ):
            if d > 0:
                gpu_pass_spans.append((a, b))
            if name == "gpu.pass" or d > 0:
                g_label = str(meta.get("kernel") or meta.get("pass") or name).strip() or "gpu.pass"
                gpu_by_event[g_label].append(d / 1e3)

        if lane == "ssd" and name not in _SSD_WAIT_EVENTS:
            ssd_all_spans.append((a, b))
            ssd_workers.add(str(ev.get("tid") or "ssd"))
            if name in _SSD_READ_EVENTS or ("read" in name and "write" not in name):
                ssd_read_spans.append((a, b))
                reads_total += 1
                total_read_bytes += nbytes
                read_lat_us.append(d / 1e3)
                if nbytes > 0:
                    read_size_hist[_size_bucket(nbytes)] += 1
                if meta.get("direct"):
                    reads_direct += 1
                if layer >= 0:
                    layer_stats[layer]["ssd_ns"] += d
                    layer_stats[layer]["read_bytes"] += nbytes
                    layer_stats[layer]["reads"] += 1
            elif name in _SSD_WRITE_EVENTS or "write" in name:
                writes_total += 1
                total_write_bytes += nbytes
                write_lat_us.append(d / 1e3)
                if layer >= 0:
                    layer_stats[layer]["ssd_ns"] += d
                    layer_stats[layer]["write_bytes"] += nbytes

        if lane == "cpu":
            cpu_by_event[name].append(d / 1e3)
            if name in _CPU_BLOCKING_EVENTS or (not name.startswith("cpu.gpu_wait") and name != "cpu.idle"):
                cpu_block_spans.append((a, b))
            if name == "cpu.engram_wait" and layer >= 0:
                layer_stats[layer]["engram_ns"] += d

    obs_start = min((a for a, _ in all_spans), default=bounds[0] if bounds is not None else 0)
    obs_end = max((b for _, b in all_spans), default=bounds[1] if bounds is not None else 0)
    if bounds is not None:
        win_start, win_end = bounds[0], bounds[1]
        is_req = window_bounds_ns is not None or bool(getattr(events, "window_requested", True))
        window_scope = "requested_clipped_to_trace" if is_req else "full_trace"
        edge_unobserved_ns = max(0, (obs_start - win_start)) + max(0, (win_end - obs_end)) if all_spans else (win_end - win_start)
    else:
        win_start = obs_start
        win_end = obs_end
        window_scope = "observed_event_span"
        edge_unobserved_ns = 0
    window_ns = max(1, win_end - win_start)

    gpu_busy = _merge_intervals(gpu_pass_spans) or _merge_intervals(gpu_dispatch_spans)
    gpu_idle = _subtract_intervals([(win_start, win_end)], gpu_busy) if gpu_busy else [(win_start, win_end)]
    ssd_active = _merge_intervals(ssd_all_spans)
    ssd_reads_merged = _merge_intervals(ssd_read_spans)
    cpu_block = _merge_intervals(cpu_block_spans)

    # Causal attribution of GPU idle gaps:
    # 1) Explicit wait_slab/wait_kvp spans overlapping GPU idle (or temporal SSD overlap if no explicit waits)
    if ssd_wait_spans:
        explicit_ssd_wait = _merge_intervals(ssd_wait_spans)
        ssd_stalled = _intersect_intervals(gpu_idle, explicit_ssd_wait)
        attribution_mode = "explicit_causal"
    else:
        ssd_stalled = _intersect_intervals(gpu_idle, ssd_active)
        attribution_mode = "temporal_overlap"

    remaining_idle = _subtract_intervals(gpu_idle, ssd_stalled)
    cpu_stalled = _intersect_intervals(remaining_idle, cpu_block)
    unattributed_idle = _subtract_intervals(remaining_idle, cpu_stalled)

    # Hidden / overlapped work (masked behind GPU compute)
    ssd_overlapped = _intersect_intervals(ssd_active, gpu_busy)
    cpu_overlapped = _intersect_intervals(cpu_block, gpu_busy)

    gpu_busy_ns = _interval_total(gpu_busy)
    gpu_idle_ns = _interval_total(gpu_idle)
    ssd_stalled_ns = _interval_total(ssd_stalled)
    cpu_stalled_ns = _interval_total(cpu_stalled)
    unattrib_ns = _interval_total(unattributed_idle)
    ssd_active_ns = _interval_total(ssd_active)
    ssd_reads_ns = _interval_total(ssd_reads_merged)
    ssd_overlapped_ns = _interval_total(ssd_overlapped)
    cpu_overlapped_ns = _interval_total(cpu_overlapped)

    ssd_active_gbs = (total_read_bytes / ssd_reads_ns) if ssd_reads_ns > 0 else 0.0
    ssd_wall_gbs = (total_read_bytes / window_ns) if window_ns > 0 else 0.0
    small_reads = read_size_hist["<16KiB"] + read_size_hist["16-64KiB"]
    sized_reads = sum(read_size_hist.values())
    small_read_frac = (small_reads / sized_reads) if sized_reads > 0 else 0.0
    total_lookups = cache_hits + cache_misses
    hit_rate = (cache_hits / total_lookups) if total_lookups > 0 else None

    critical_path = {
        "attribution_mode": attribution_mode,
        "window_scope": window_scope,
        "window_ms": round(window_ns / 1e6, 3),
        "observed_event_span_ms": round(max(0, obs_end - obs_start) / 1e6, 3) if all_spans else 0.0,
        "unobserved_edge_ms": round(edge_unobserved_ns / 1e6, 3),
        "gpu_busy_ms": round(gpu_busy_ns / 1e6, 3),
        "gpu_busy_pct": round(100.0 * gpu_busy_ns / window_ns, 2),
        "gpu_idle_ms": round(gpu_idle_ns / 1e6, 3),
        "stalled_on_ssd_ms": round(ssd_stalled_ns / 1e6, 3),
        "stalled_on_ssd_pct": round(100.0 * ssd_stalled_ns / window_ns, 2),
        "stalled_on_cpu_ms": round(cpu_stalled_ns / 1e6, 3),
        "stalled_on_cpu_pct": round(100.0 * cpu_stalled_ns / window_ns, 2),
        "unattributed_idle_ms": round(unattrib_ns / 1e6, 3),
        "unattributed_idle_pct": round(100.0 * unattrib_ns / window_ns, 2),
        "ssd_overlapped_ms": round(ssd_overlapped_ns / 1e6, 3),
        "ssd_overlap_pct": round(100.0 * ssd_overlapped_ns / ssd_active_ns, 1) if ssd_active_ns else 0.0,
        "cpu_overlapped_ms": round(cpu_overlapped_ns / 1e6, 3),
    }

    ssd_forensics = {
        "workers_observed": len(ssd_workers),
        "reads": reads_total,
        "reads_direct": reads_direct,
        "writes": writes_total,
        "read_mb": round(total_read_bytes / (1024 * 1024), 2),
        "write_mb": round(total_write_bytes / (1024 * 1024), 2),
        "active_read_gbs": round(ssd_active_gbs, 2),
        "wall_read_gbs": round(ssd_wall_gbs, 2),
        "nvme_ceiling_gbs": ceiling_gbs,
        "read_lat_p50_us": round(_percentile(read_lat_us, 50), 1),
        "read_lat_p95_us": round(_percentile(read_lat_us, 95), 1),
        "read_lat_p99_us": round(_percentile(read_lat_us, 99), 1),
        "write_lat_p50_us": round(_percentile(write_lat_us, 50), 1),
        "read_size_histogram": read_size_hist,
        "small_read_pct": round(small_read_frac * 100.0, 1),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_hit_pct": round(hit_rate * 100.0, 1) if hit_rate is not None else None,
    }

    cpu_forensics = {
        ev_name: {
            "count": len(lats),
            "total_ms": round(sum(lats) / 1e3, 3),
            "p50_us": round(_percentile(lats, 50), 1),
            "p95_us": round(_percentile(lats, 95), 1),
        }
        for ev_name, lats in sorted(cpu_by_event.items(), key=lambda kv: -sum(kv[1]))
    }

    gpu_busy_ms_denom = max(gpu_busy_ns / 1e6, 1e-9)
    gpu_forensics = {
        ev_name: {
            "count": len(lats),
            "total_ms": round(sum(lats) / 1e3, 3),
            "share_of_gpu_busy_pct": round(min(100.0, 100.0 * (sum(lats) / 1e3) / gpu_busy_ms_denom), 1) if gpu_busy_ns > 0 else 0.0,
            "p50_us": round(_percentile(lats, 50), 1),
            "p95_us": round(_percentile(lats, 95), 1),
        }
        for ev_name, lats in sorted(gpu_by_event.items(), key=lambda kv: -sum(kv[1]))
    }

    layer_hotspots = []
    for layer_id, st in layer_stats.items():
        l_tot = st["hits"] + st["misses"]
        layer_hotspots.append({
            "layer": layer_id,
            "wait_ms": round(st["wait_ns"] / 1e6, 3),
            "ssd_ms": round(st["ssd_ns"] / 1e6, 3),
            "engram_ms": round(st["engram_ns"] / 1e6, 3),
            "read_mb": round(st["read_bytes"] / (1024 * 1024), 2),
            "reads": st["reads"],
            "hit_pct": round(100.0 * st["hits"] / l_tot, 1) if l_tot > 0 else None,
        })
    layer_hotspots.sort(key=lambda r: (-r["wait_ms"], -r["ssd_ms"], -r["engram_ms"], r["layer"]))

    # Actionable bottleneck classification & prescriptions
    findings: list[dict[str, str]] = []
    if critical_path["stalled_on_ssd_pct"] >= 10.0:
        top_l = ", ".join(f"L{r['layer']}({r['wait_ms']:.1f}ms)" for r in layer_hotspots[:3] if r["wait_ms"] > 0)
        suffix = f" [top: {top_l}]" if top_l else ""
        findings.append({
            "severity": "high",
            "category": "ssd_stall",
            "message": (
                f"SSD-bound: {critical_path['stalled_on_ssd_pct']:.1f}% of wall time "
                f"({critical_path['stalled_on_ssd_ms']:.1f} ms) stalled waiting on SSD I/O; "
                f"only {critical_path['ssd_overlap_pct']:.0f}% of SSD I/O was hidden behind GPU{suffix}."
            ),
        })
    if sized_reads >= 8 and small_read_frac >= 0.40 and ssd_active_gbs < ceiling_gbs * 0.65:
        findings.append({
            "severity": "medium",
            "category": "ssd_fragmentation",
            "message": (
                f"Small-read fragmentation: {ssd_forensics['small_read_pct']:.0f}% of SSD reads are <64 KiB "
                f"({ssd_active_gbs:.2f} GB/s active vs ~{ceiling_gbs:.1f} GB/s NVMe ceiling); "
                "coalesce adjacent expert/page reads to >=256 KiB."
            ),
        })
    if hit_rate is not None and hit_rate < 0.50 and total_lookups >= 10:
        findings.append({
            "severity": "medium",
            "category": "cache_thrash",
            "message": (
                f"Low streamed expert cache hit rate ({ssd_forensics['cache_hit_pct']:.1f}% across {total_lookups} lookups); "
                "check LRU residency budget or prefetch over-eviction."
            ),
        })
    if critical_path["stalled_on_cpu_pct"] >= 8.0:
        # Only what the stall was counted from: waiting for the GPU and idle time are not CPU work.
        top_cpu = next(((name, row) for name, row in cpu_forensics.items()
                        if not name.startswith("cpu.gpu_wait") and name != "cpu.idle"), None)
        detail = f" (top: {top_cpu[0]} {top_cpu[1]['total_ms']:.1f} ms, p95 {top_cpu[1]['p95_us']:.0f} µs)" if top_cpu else ""
        findings.append({
            "severity": "high" if critical_path["stalled_on_cpu_pct"] >= 15.0 else "medium",
            "category": "cpu_stall",
            "message": (
                f"CPU-side GPU bubble: {critical_path['stalled_on_cpu_pct']:.1f}% of wall time "
                f"({critical_path['stalled_on_cpu_ms']:.1f} ms) GPU idle overlapped CPU work{detail}."
            ),
        })
    if not findings and critical_path["gpu_busy_pct"] >= 85.0:
        if window_scope == "observed_event_span":
            findings.append({
                "severity": "info",
                "category": "occupied_span_gpu_active",
                "message": (
                    f"GPU active across {critical_path['gpu_busy_pct']:.1f}% of observed event span "
                    f"({critical_path['observed_event_span_ms']:.1f} ms denominator; leading/trailing idle outside "
                    "recorded events is unobserved, so whole-slice GPU-bound utilization is not established)."
                ),
            })
        else:
            findings.append({
                "severity": "info",
                "category": "gpu_bound",
                "message": (
                    f"GPU-bound ({critical_path['gpu_busy_pct']:.1f}% busy across {window_scope}); "
                    "CPU/SSD overlap is healthy — optimize GPU kernels via `metal-xray shader-profile` / `analyze-trace`."
                ),
            })

    io_clamped = bool(
        critical_path["stalled_on_ssd_pct"] >= 15.0
        or (critical_path["stalled_on_ssd_pct"] >= 8.0 and ssd_forensics["wall_read_gbs"] >= 0.50)
        or (hit_rate is not None and hit_rate < 0.50 and total_lookups >= 10 and critical_path["stalled_on_ssd_pct"] >= 5.0)
    )
    io_clamp_diag = None
    if io_clamped:
        io_clamp_diag = (
            f"IO_PAGING_CLAMPED: {critical_path['stalled_on_ssd_pct']:.1f}% of wall time stalled on SSD "
            f"(wall_read_gbs={ssd_forensics['wall_read_gbs']:.2f} GB/s, cache_hit_pct={ssd_forensics['cache_hit_pct']}); "
            "isolated GPU micro-kernel optimizations will wash out end-to-end until residency/prefetch is resolved."
        )
    out_report: dict[str, Any] = {
        "ok": True,
        "kind": "stream_xray",
        "io_paging_clamped": io_clamped,
        "io_clamp_diagnosis": io_clamp_diag,
        "event_count": len(all_spans),
        "critical_path": critical_path,
        "ssd": ssd_forensics,
        "cpu": cpu_forensics,
        "gpu": gpu_forensics,
        "layer_hotspots": layer_hotspots[:20],
        "findings": findings,
    }
    if saw_gpu_dispatch:
        m4_summary = summarize_metal4_dispatches(events, top=15, window_bounds_ns=window_bounds_ns)
        if m4_summary["kernels"]:
            out_report["metal4_kernels"] = m4_summary["kernels"]
            out_report["metal4_dispatch_count"] = m4_summary["dispatch_count"]
    return out_report


def export_perfetto_trace(events: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Export normalized `sushi.timeline.v1` events as Chrome/Perfetto Trace Event JSON (`.pftrace.json`)."""
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    trace_events: list[dict[str, Any]] = [
        {"ph": "M", "pid": 1, "tid": 0, "name": "process_name", "args": {"name": "GPU"}},
        {"ph": "M", "pid": 2, "tid": 0, "name": "process_name", "args": {"name": "CPU"}},
        {"ph": "M", "pid": 3, "tid": 0, "name": "process_name", "args": {"name": "SSD / NVMe"}},
        {"ph": "M", "pid": 4, "tid": 0, "name": "process_name", "args": {"name": "Memory"}},
    ]
    tid_map: dict[tuple[int, str], int] = {}
    next_tid: dict[int, int] = defaultdict(lambda: 1)

    for ev in events:
        pid = _LANE_PID.get(ev["lane"], 2)
        tlabel = str(ev.get("tid") or ev["lane"])
        if ev.get("event") == "gpu.dispatch":
            tlabel = f"{tlabel}-dispatches"
        key = (pid, tlabel)
        if key not in tid_map:
            tid_num = next_tid[pid]
            next_tid[pid] += 1
            tid_map[key] = tid_num
            trace_events.append({
                "ph": "M", "pid": pid, "tid": tid_num,
                "name": "thread_name", "args": {"name": tlabel},
            })
        tid_num = tid_map[key]
        args: dict[str, Any] = dict(ev.get("meta") or {})
        layer_v = _as_int(ev.get("layer", -1), "event.layer") if ev.get("layer") is not None else -1
        bytes_v = _as_nonneg_int(ev.get("bytes", 0), "event.bytes") if ev.get("bytes") is not None else 0
        dur_v = _as_nonneg_int(ev.get("dur_ns", 0), "event.dur_ns")
        ts_v = _as_nonneg_int(ev["ts_ns"], "event.ts_ns")
        if layer_v >= 0:
            args["layer"] = layer_v
        if bytes_v > 0:
            args["bytes"] = bytes_v
            if dur_v > 0:
                args["gbps"] = round(bytes_v / dur_v, 2)
        label = ev["event"]
        if ev.get("event") == "gpu.dispatch" and args.get("kernel"):
            label = str(args["kernel"])
        elif layer_v >= 0:
            label = f"{label} L{layer_v}"
        trace_events.append({
            "ph": "X",
            "pid": pid,
            "tid": tid_num,
            "cat": ev["lane"],
            "name": label,
            "ts": round(ts_v / 1e3, 3),
            "dur": round(dur_v / 1e3, 3),
            "args": args,
        })

    out.write_text(json.dumps({"traceEvents": trace_events}, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return out


def stream_profile(
    manifest_path: str | Path,
    output: str | Path,
    *,
    prompt: str | None = None,
    seconds: int = 35,
    max_tokens: int = 256,
    start_after: float | None = None,
    end_before: float | None = None,
    thermal_gate_c: float | None = None,
    use_xctrace: bool = False,
    dispatch_mode: str | None = None,
    nvme_ceiling_gbs: float = 6.5,
    perfetto_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run an owned engine under Tier 2 (`SUSHI_TIMELINE_TRACE`) and/or Tier 1 (`xctrace`), then analyze."""
    if type(seconds) is not int or not (1 <= seconds <= 600):
        raise ValueError("seconds must be an integer in [1, 600]")
    if dispatch_mode not in (None, "precise", "relaxed"):
        raise ValueError("dispatch_mode must be None, 'precise', or 'relaxed'")
    start_s = _parse_nonneg_seconds(start_after, "start_after", allow_zero=True)
    end_s = _parse_nonneg_seconds(end_before, "end_before", allow_zero=False)
    if start_s is not None and end_s is not None and end_s <= start_s:
        raise ValueError("end_before must be greater than start_after")
    ceiling_gbs = _validate_nvme_ceiling(nvme_ceiling_gbs)
    if thermal_gate_c is not None:
        validate_thermal_gate_c(thermal_gate_c)
    if use_xctrace and (sys.platform != "darwin" or not shutil.which("xcrun")):
        raise ValueError("xctrace stream profiling requires macOS and Xcode xctrace")

    manifest, command, cwd, executable_hash, _, frozen = engine._manifest(Path(manifest_path))
    if manifest.get("capture"):
        raise ValueError("stream profile cannot use capture options")
    out = Path(output).expanduser().absolute()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")

    engine_name = manifest.get("engine")
    bench_output = (out / "sushi-bench") if engine_name == "sushi" else None
    argv = _prompt_argv(command, prompt, max_tokens=max_tokens, engine_name=engine_name, bench_output=bench_output)

    launch_env = dict(manifest["launch"].get("env", {}))
    timeline_file = out / "timeline.jsonl"
    environment = dict(os.environ)
    if engine_name == "sushi":
        launch_env["SUSHI_TIMELINE_TRACE"] = str(timeline_file)
        if dispatch_mode is not None:
            launch_env["SUSHI_TIMELINE_DISPATCH"] = str(dispatch_mode)
        elif "SUSHI_TIMELINE_DISPATCH" not in launch_env:
            environment.pop("SUSHI_TIMELINE_DISPATCH", None)
    environment.update(launch_env)
    _check_clean_environment(environment, "stream profile")
    xctrace_env = _xctrace_env_args(launch_env) if use_xctrace else []

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    _save(out / "manifest.json", manifest)

    gate_info = wait_thermal_gate(thermal_gate_c) if thermal_gate_c is not None else None
    recorder = ClockThermalRecorder() if thermal_gate_c is not None else None

    trace_path = out / "stream.trace"
    if use_xctrace:
        run_cmd = [
            "xcrun", "xctrace", "record",
            "--template", "Metal System Trace",
            # An instrument, not the "File Activity" template; fills the "syscall" table read below.
            "--instrument", "System Call Trace",
            "--time-limit", f"{seconds}s",
            "--no-prompt", *xctrace_env,
            "--output", str(trace_path),
            "--launch", "--", *argv,
        ]
    else:
        run_cmd = argv

    log_path = out / "run.log"
    telemetry = None
    try:
        if recorder is not None:
            recorder.start()
        with log_path.open("wb") as log_stream:
            proc = subprocess.Popen(
                run_cmd, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                stdout=log_stream, stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                proc.wait(timeout=seconds + 180)
            except BaseException as exc:
                _terminate_process_group(proc)
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise ValueError("stream profile timed out; see run.log") from None
                raise
    finally:
        if recorder is not None:
            telemetry = recorder.stop()

    failed = f"stream profile command failed (rc={proc.returncode}); see run.log"
    if proc.returncode and not (use_xctrace and trace_path.exists()):
        raise ValueError(failed)
    if _sha(command[0]) != executable_hash:
        raise ValueError("launch executable changed during stream profile")
    for original, resolved, digest in frozen:
        if original.resolve(strict=True) != resolved or _sha(resolved) != digest:
            raise ValueError("declared artifact changed during stream profile")

    target: dict[str, Any] = {}
    time_limited = False
    if use_xctrace and trace_path.exists():
        # The trace says how the target ended; the exit status of xctrace alone does not. Version 16.4 saves a usable
        # trace and exits with 54 both when it stops the target at --time-limit and when the target fails.
        try:
            target = _launched_process(trace_path, out)
        except ValueError as exc:
            if proc.returncode:
                raise ValueError(f"{failed} ({exc})") from exc
            raise
        time_limited = _stopped_at_time_limit(target)
        reason = (target["termination_reason"] or "").strip()
        if not time_limited and (target["exit_status"] != "0" or reason != "exit(0)"):
            raise ValueError(f"stream profile command failed (rc={proc.returncode}): target did not exit cleanly "
                             f"({reason or target['exit_status']}); see run.log")
        if not time_limited and proc.returncode:
            raise ValueError(failed)

    events: list[dict[str, Any]] = []
    ssd_unavailable = False
    left_out: list[dict[str, Any]] = []
    timeline_cut = False
    xctrace_duration_ms: float | None = None
    if timeline_file.is_file() and timeline_file.stat().st_size > 0:
        source: str | Path = timeline_file
        if time_limited:
            text = timeline_file.read_text(encoding="utf-8", errors="replace")
            timeline_cut = _without_cut_line(text) != text
            source = _without_cut_line(text) if timeline_cut else timeline_file
        events = parse_timeline_jsonl(source, start_after=start_after, end_before=end_before)
        if target.get("duration_ns"):
            xctrace_duration_ms = round(int(target["duration_ns"]) / 1e6, 3)
    elif target:
        raw_xc_events: list[dict[str, Any]] = []
        max_xc_end_ns = int(target.get("duration_ns") or 0)
        for schema, fname, kind in (
            ("metal-gpu-intervals", "gpu-intervals.xml", "gpu"),
            ("syscall", "file-activity.xml", "ssd"),
        ):
            xp = f'/trace-toc/run[1]/data/table[@schema="{schema}"]'
            exp = subprocess.run(
                ["xcrun", "xctrace", "export", "--input", str(trace_path), "--xpath", xp],
                capture_output=True, text=True, timeout=60,
            )
            if exp.returncode or "<schema" not in exp.stdout:
                # No table is not the same as an empty one: nothing was measured.
                log_name = Path(fname).stem + "-export.log"
                _write_private(out / log_name, exp.stderr or exp.stdout or "")
                if kind == "gpu":
                    raise ValueError(f"xctrace export gave no {schema} table (rc={exp.returncode}); see {log_name}")
                ssd_unavailable = True
            else:
                _write_private(out / fname, exp.stdout)
                if kind == "gpu":
                    parsed_gpu = parse_metal_intervals(exp.stdout, target["pid"])
                    for row in parsed_gpu.get("intervals", []):
                        max_xc_end_ns = max(max_xc_end_ns, int(row.get("end_ns") or 0))
                        if row.get("gpu_active") and row["end_ns"] > row["start_ns"]:
                            raw_xc_events.append({
                                "v": 1, "ts_ns": row["start_ns"], "dur_ns": row["end_ns"] - row["start_ns"],
                                "lane": "gpu", "event": "gpu.pass", "tid": "gpu0", "layer": -1, "bytes": 0, "meta": {},
                            })
                else:
                    file_evs, left_out = _parse_transfer_calls(exp.stdout, target["pid"])
                    for fe in file_evs + left_out:
                        max_xc_end_ns = max(max_xc_end_ns, int(fe["ts_ns"]) + int(fe["dur_ns"]))
                    raw_xc_events.extend(file_evs)
        events, left_out = (_window_normalize_events(
            rows, start_s=start_s, end_s=end_s,
            origin_ns=0, trace_end_ns=max_xc_end_ns if max_xc_end_ns > 0 else None,
        ) for rows in (raw_xc_events, left_out))

    report = analyze_stream_timeline(events, nvme_ceiling_gbs=ceiling_gbs)
    report["output_dir"] = str(out)
    if timeline_cut:
        report.setdefault("findings", []).append({
            "severity": "low",
            "category": "timeline_cut",
            "message": "The stop at --time-limit cut off the last line of timeline.jsonl. That event is not in this "
                       "report, and the engine may have had others that it had not written yet.",
        })
    if left_out or ssd_unavailable:
        for finding in report.get("findings", []):
            finding["message"] = finding["message"].replace("CPU/SSD overlap is healthy — ", "")
    if left_out:
        proven = any(ev["lane"] == "ssd" for ev in events)
        if not proven:
            _withhold_ssd_figures(report)
        elif "ssd" in report:
            report["ssd"]["lower_bound"] = True
        report.setdefault("findings", []).append({
            "severity": "medium",
            "category": "ssd_calls_left_out",
            "message": (
                f"{len(left_out)} read or write calls ({sum(ev['dur_ns'] for ev in left_out) / 1e6:.1f} ms in total, "
                f"{sum(ev['bytes'] for ev in left_out) / (1024 * 1024):.2f} MiB) are not in the SSD figures: the trace "
                "does not say whether they were on a file, a pipe, a socket or a terminal. "
                + ("The SSD figures come from calls with an offset, such as pread, and are a lower bound."
                   if proven else "So SSD activity was not measured, which is not the same as none.")),
        })
    if ssd_unavailable:
        _withhold_ssd_figures(report)
        report.setdefault("findings", []).insert(0, {  # a report without events has none
            "severity": "medium",
            "category": "ssd_unavailable",
            "message": "SSD activity was not measured: xctrace export gave no syscall table (see "
                       "file-activity-export.log). The SSD figures of this report are missing data, not zero activity.",
        })
    if time_limited:
        report["recording_note"] = (f"xctrace stopped the target at --time-limit and exited with status "
                                    f"{proc.returncode}; the timeline covers only the recorded part.")
    if xctrace_duration_ms is not None:
        report["xctrace_duration_ms"] = xctrace_duration_ms
    if timeline_file.is_file():
        report["timeline_path"] = str(timeline_file)
    if gate_info is not None:
        report["thermal_gate"] = gate_info
    if telemetry is not None:
        report["telemetry"] = telemetry
    if bench_output is not None:
        bench_log = bench_output / "server.log"
        if bench_log.is_file():
            eng = parse_sushi_engine_log(bench_log.read_text(encoding="utf-8", errors="replace"))
            if eng:
                report["engine_telemetry"] = eng

    pf_target = Path(perfetto_path) if perfetto_path is not None else (out / "stream.pftrace.json")
    if events:
        export_perfetto_trace(events, pf_target)
        report["perfetto_path"] = str(pf_target)

    _save(out / "stream-report.json", report)
    return report
