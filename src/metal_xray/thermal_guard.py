"""Opt-in macOS thermal gating and GPU clock-drift telemetry via `macmon`.

Designed for laptop Apple Silicon chassis (e.g. M5 Max) where back-to-back
benchmark arms or shader traces can thermally soak and droop GPU clock unless
gated below a target die temperature and checked for median MHz drift.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import IO, Any


@contextmanager
def suppress_macos_app_nap():
    """Hold a lightweight `caffeinate -i -w <pid>` assertion on macOS to prevent App Nap / E-core timer coalescing."""
    if sys.platform != "darwin" or os.environ.get("XRAY_DISABLE_CAFFEINATE") == "1":
        yield
        return
    caff = shutil.which("caffeinate") or ("/usr/bin/caffeinate" if os.path.isfile("/usr/bin/caffeinate") else None)
    if not caff:
        yield
        return
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            [caff, "-i", "-w", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        proc = None
    try:
        yield
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except BaseException:
                try:
                    proc.kill()
                    proc.wait(timeout=1)
                except BaseException:
                    pass
                raise


def validate_thermal_gate_c(max_temp_c: float) -> float:
    if (
        isinstance(max_temp_c, bool)
        or not isinstance(max_temp_c, (int, float))
        or not math.isfinite(float(max_temp_c))
        or float(max_temp_c) <= 0
    ):
        raise ValueError("thermal_gate_c must be a finite positive number")
    return float(max_temp_c)


def validate_max_clock_drift_mhz(max_drift_mhz: float) -> float:
    if (
        isinstance(max_drift_mhz, bool)
        or not isinstance(max_drift_mhz, (int, float))
        or not math.isfinite(float(max_drift_mhz))
        or float(max_drift_mhz) <= 0
    ):
        raise ValueError("max_drift_mhz must be a finite positive number")
    return float(max_drift_mhz)


def _find_macmon(macmon_bin: str | None = None) -> str | None:
    if macmon_bin:
        return macmon_bin
    for candidate in ("macmon", "/opt/homebrew/bin/macmon", "/usr/local/bin/macmon"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def parse_macmon_json_line(line: str) -> dict[str, float] | None:
    """Parse one JSON object emitted by `macmon pipe` into normalized telemetry."""
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        raw = json.loads(text)
    except ValueError:
        return None
    if not isinstance(raw, dict):
        return None
    raw_temp = raw.get("temp")
    temp = raw_temp if isinstance(raw_temp, dict) else {}
    gpu_usage = raw.get("gpu_usage")
    raw_mem = raw.get("memory")
    memory = raw_mem if isinstance(raw_mem, dict) else {}
    gpu_mhz = None
    gpu_active_ratio = None
    if isinstance(gpu_usage, list) and gpu_usage:
        if gpu_usage[0] is not None and not isinstance(gpu_usage[0], bool):
            try:
                cand_mhz = float(gpu_usage[0])
                if math.isfinite(cand_mhz) and cand_mhz > 0.0:
                    gpu_mhz = cand_mhz
            except (TypeError, ValueError):
                gpu_mhz = None
        if len(gpu_usage) >= 2 and gpu_usage[1] is not None and not isinstance(gpu_usage[1], bool):
            try:
                raw_ratio = float(gpu_usage[1])
                if math.isfinite(raw_ratio) and raw_ratio >= 0.0:
                    if raw_ratio <= 1.5:
                        gpu_active_ratio = min(1.0, raw_ratio)
                    else:
                        gpu_active_ratio = min(1.0, raw_ratio / 100.0)
            except (TypeError, ValueError):
                gpu_active_ratio = None
    if gpu_mhz is None and raw.get("gpu_freq_mhz") is not None and not isinstance(raw.get("gpu_freq_mhz"), bool):
        try:
            cand_mhz = float(raw["gpu_freq_mhz"])
            if math.isfinite(cand_mhz) and cand_mhz > 0.0:
                gpu_mhz = cand_mhz
        except (TypeError, ValueError):
            gpu_mhz = None
    if gpu_active_ratio is None:
        for active_key, is_pct in (
            ("gpu_active_ratio", False),
            ("gpu_utilization", False),
            ("gpu_active_pct", True),
        ):
            val = raw.get(active_key)
            if val is not None and not isinstance(val, bool):
                try:
                    rv = float(val)
                    if math.isfinite(rv) and rv >= 0.0:
                        if is_pct:
                            gpu_active_ratio = min(1.0, rv / 100.0)
                        elif rv <= 1.5:
                            gpu_active_ratio = min(1.0, rv)
                        else:
                            gpu_active_ratio = min(1.0, rv / 100.0)
                        break
                except (TypeError, ValueError):
                    pass

    def _flt(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            v = float(value)
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    swap_bytes = _flt(memory.get("swap_usage"))
    return {
        k: v for k, v in (
            ("gpu_temp_c", _flt(temp.get("gpu_temp_avg"))),
            ("cpu_temp_c", _flt(temp.get("cpu_temp_avg"))),
            ("gpu_mhz", gpu_mhz if (gpu_mhz is not None and math.isfinite(gpu_mhz) and gpu_mhz > 0.0) else None),
            ("gpu_active_ratio", gpu_active_ratio),
            ("gpu_power_w", _flt(raw.get("gpu_power"))),
            ("cpu_power_w", _flt(raw.get("cpu_power"))),
            ("swap_gb", (swap_bytes / (1024.0 ** 3)) if swap_bytes is not None else None),
        ) if v is not None
    }


def read_macmon_sample(
    macmon_bin: str | None = None,
    *,
    interval_ms: int = 250,
    timeout_s: float = 5.0,
) -> dict[str, float] | None:
    """Capture a single telemetry sample via `macmon pipe -s 1`, or None if unavailable."""
    exe = _find_macmon(macmon_bin)
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "pipe", "-s", "1", "-i", str(int(interval_ms))],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        parsed = parse_macmon_json_line(line)
        if parsed:
            return parsed
    return None


def wait_thermal_gate(
    max_temp_c: float,
    *,
    timeout_s: float = 180.0,
    poll_s: float = 2.0,
    macmon_bin: str | None = None,
) -> dict[str, Any]:
    """Wait until both GPU and CPU die temps drop below `max_temp_c`."""
    target = validate_thermal_gate_c(max_temp_c)
    t0 = time.monotonic()
    while True:
        sample = read_macmon_sample(macmon_bin=macmon_bin)
        if sample is None:
            return {
                "available": False,
                "passed": False,
                "target_c": target,
                "reason": "macmon unavailable",
                "waited_s": round(time.monotonic() - t0, 2),
            }
        gt = sample.get("gpu_temp_c")
        ct = sample.get("cpu_temp_c")
        if gt is None or ct is None:
            return {
                "available": False,
                "passed": False,
                "target_c": target,
                "reason": "die temperature sensors unavailable",
                "waited_s": round(time.monotonic() - t0, 2),
            }
        if gt < target and ct < target:
            return {
                "available": True,
                "passed": True,
                "timed_out": False,
                "target_c": target,
                "gpu_temp_c": round(gt, 1),
                "cpu_temp_c": round(ct, 1),
                "waited_s": round(time.monotonic() - t0, 2),
            }
        if time.monotonic() - t0 >= timeout_s:
            return {
                "available": True,
                "passed": False,
                "timed_out": True,
                "target_c": target,
                "gpu_temp_c": round(gt, 1),
                "cpu_temp_c": round(ct, 1),
                "waited_s": round(time.monotonic() - t0, 2),
            }
        time.sleep(poll_s)


def summarize_telemetry_samples(
    samples: list[dict[str, float]],
    *,
    min_active_ratio: float = 0.15,
    min_active_power_w: float = 8.0,
) -> dict[str, Any]:
    """Reduce raw `macmon` telemetry samples into active-filtered clock/thermal/power statistics.

    Idle and SSD weight-loading intervals on Apple Silicon drop GPU frequency to ~396-444 MHz with
    low active residency (`gpu_usage[1] < 0.15`) and low GPU power. Averaging those samples with
    active compute (~1398-1620 MHz) corrupts clock-drift checks, so `gpu_mhz_median` and
    `gpu_mhz_active_*` filter out idle samples whenever active compute samples are present while
    preserving `gpu_mhz_all_samples_*` and `idle_samples_excluded` for auditability.
    """
    if not samples:
        return {"available": False, "samples": 0}
    mhz_samples = [s for s in samples if "gpu_mhz" in s]
    mhz = [s["gpu_mhz"] for s in mhz_samples]
    max_mhz = max(mhz) if mhz else 0.0
    has_ratio = any("gpu_active_ratio" in s for s in mhz_samples)

    active_samples_list: list[dict[str, float]] = []
    for s in mhz_samples:
        if "gpu_active_ratio" in s:
            if s["gpu_active_ratio"] >= min_active_ratio:
                active_samples_list.append(s)
        elif not has_ratio:
            # Fallback when active residency is absent: exclude deep-idle floor (<55% of observed peak MHz
            # and low GPU power) when the trace also observed active boost clocks (>=700 MHz).
            is_deep_idle = (
                max_mhz >= 700.0
                and s["gpu_mhz"] < 0.55 * max_mhz
                and s.get("gpu_power_w", 0.0) < min_active_power_w
            )
            if not is_deep_idle:
                active_samples_list.append(s)

    active_filter_applied = bool(active_samples_list) and len(active_samples_list) < len(mhz_samples)
    eff_mhz_samples = active_samples_list if active_samples_list else mhz_samples
    active_mhz = [s["gpu_mhz"] for s in eff_mhz_samples]
    active_gw = [s["gpu_power_w"] for s in eff_mhz_samples if "gpu_power_w" in s]

    gt = [s["gpu_temp_c"] for s in samples if "gpu_temp_c" in s]
    ct = [s["cpu_temp_c"] for s in samples if "cpu_temp_c" in s]
    gw = [s["gpu_power_w"] for s in samples if "gpu_power_w" in s]
    cw = [s["cpu_power_w"] for s in samples if "cpu_power_w" in s]
    swap = [s["swap_gb"] for s in samples if "swap_gb" in s]
    return {
        "available": True,
        "samples": len(samples),
        "active_samples": len(active_samples_list),
        "idle_samples_excluded": (len(mhz_samples) - len(active_samples_list)) if active_samples_list else 0,
        "active_filter_applied": active_filter_applied,
        "gpu_mhz_median": round(statistics.median(active_mhz), 1) if active_mhz else None,
        "gpu_mhz_active_mean": round(statistics.mean(active_mhz), 1) if active_mhz else None,
        "gpu_mhz_active_min": round(min(active_mhz), 1) if active_mhz else None,
        "gpu_mhz_min": round(min(active_mhz), 1) if active_mhz else None,
        "gpu_mhz_max": round(max(mhz), 1) if mhz else None,
        "gpu_mhz_all_samples_median": round(statistics.median(mhz), 1) if mhz else None,
        "gpu_mhz_all_samples_mean": round(statistics.mean(mhz), 1) if mhz else None,
        "gpu_mhz_all_samples_min": round(min(mhz), 1) if mhz else None,
        "gpu_temp_start_c": round(gt[0], 1) if gt else None,
        "gpu_temp_peak_c": round(max(gt), 1) if gt else None,
        "cpu_temp_peak_c": round(max(ct), 1) if ct else None,
        "gpu_power_active_mean_w": round(statistics.mean(active_gw), 1) if active_gw else None,
        "gpu_power_mean_w": round(statistics.mean(gw), 1) if gw else None,
        "cpu_power_mean_w": round(statistics.mean(cw), 1) if cw else None,
        "swap_peak_gb": round(max(swap), 2) if swap else None,
    }




def parse_vm_stat_output(text: str) -> dict[str, int] | None:
    """Parse macOS `vm_stat` output into exact integer byte/page counters."""
    if not text or "Mach Virtual Memory Statistics" not in text:
        return None
    import re
    m_ps = re.search(r"page size of\s+(\d+)\s+bytes", text)
    page_bytes = int(m_ps.group(1)) if m_ps else 16384
    out: dict[str, int] = {"page_size_bytes": page_bytes}
    key_map = {
        "pageins": "pageins",
        "pageouts": "pageouts",
        "swapins": "swapins",
        "swapouts": "swapouts",
        "pages wired down": "pages_wired",
        "file-backed pages": "pages_file_backed",
        "pages compressed": "pages_compressed",
    }
    for line in text.splitlines():
        if ":" not in line:
            continue
        k_raw, v_raw = line.split(":", 1)
        k_norm = k_raw.strip().lower().strip('"')
        if k_norm not in key_map:
            continue
        digits = v_raw.strip().rstrip(".")
        try:
            out[key_map[k_norm]] = int(digits)
        except ValueError:
            continue
    return out if "pageins" in out else None


def read_vm_stat_snapshot(timeout_s: float = 3.0) -> dict[str, int] | None:
    """Capture an unprivileged macOS `vm_stat` snapshot (< 3 ms), or None off Darwin."""
    vm_bin = shutil.which("vm_stat") or ("/usr/bin/vm_stat" if shutil.which("/usr/bin/vm_stat") else None)
    if not vm_bin:
        return None
    try:
        proc = subprocess.run(
            [vm_bin],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return parse_vm_stat_output(proc.stdout)


def summarize_vm_paging_delta(
    before: dict[str, int] | None,
    after: dict[str, int] | None,
    elapsed_s: float,
    *,
    clamp_mb_per_s: float = 128.0,
    clamp_swapins_pages: int = 64,
) -> dict[str, Any]:
    """Compute active-window VM demand-paging / swap churn and flag `IO_PAGING_CLAMPED`."""
    if not before or not after or elapsed_s <= 0.0:
        return {"available": False, "io_paging_clamped": False}
    page_bytes = int(after.get("page_size_bytes") or before.get("page_size_bytes") or 16384)
    pageins_d = max(0, int(after.get("pageins", 0)) - int(before.get("pageins", 0)))
    pageouts_d = max(0, int(after.get("pageouts", 0)) - int(before.get("pageouts", 0)))
    swapins_d = max(0, int(after.get("swapins", 0)) - int(before.get("swapins", 0)))
    swapouts_d = max(0, int(after.get("swapouts", 0)) - int(before.get("swapouts", 0)))
    pagein_mb = (pageins_d * page_bytes) / (1024.0 * 1024.0)
    swap_mb = ((swapins_d + swapouts_d) * page_bytes) / (1024.0 * 1024.0)
    mb_per_s = pagein_mb / max(elapsed_s, 1e-3)
    clamped = (swapins_d >= clamp_swapins_pages) or (mb_per_s >= clamp_mb_per_s and pagein_mb >= 64.0)
    reasons: list[str] = []
    if swapins_d >= clamp_swapins_pages:
        reasons.append(f"swapins={swapins_d} pages ({swap_mb:.1f} MiB swap I/O)")
    if mb_per_s >= clamp_mb_per_s and pagein_mb >= 64.0:
        reasons.append(f"demand page-ins={mb_per_s:.1f} MiB/s ({pagein_mb:.1f} MiB total)")
    out: dict[str, Any] = {
        "available": True,
        "elapsed_s": round(elapsed_s, 3),
        "page_size_bytes": page_bytes,
        "pageins_delta": pageins_d,
        "pageouts_delta": pageouts_d,
        "swapins_delta": swapins_d,
        "swapouts_delta": swapouts_d,
        "paging_in_mb": round(pagein_mb, 2),
        "paging_in_mb_per_s": round(mb_per_s, 2),
        "swap_io_mb": round(swap_mb, 2),
        "io_paging_clamped": clamped,
    }
    if clamped:
        out["warning"] = (
            "IO_PAGING_CLAMPED: sustained VM demand-paging/swap churn during active measurement "
            f"({'; '.join(reasons)}); end-to-end latency is clamped by SSD/DRAM paging rather than pure GPU compute."
        )
    return out


class ClockThermalRecorder:
    """Background `macmon pipe` sampler capturing GPU clock and die temperatures during a run."""

    def __init__(self, *, macmon_bin: str | None = None, interval_ms: int = 250) -> None:
        self._exe = _find_macmon(macmon_bin)
        self._interval_ms = int(interval_ms)
        self._samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._t0_mono: float | None = None
        self._vm_before: dict[str, int] | None = None

    @property
    def available(self) -> bool:
        return self._exe is not None

    def start(self) -> bool:
        self._t0_mono = time.monotonic()
        self._vm_before = read_vm_stat_snapshot()
        if not self._exe:
            return False
        try:
            proc = subprocess.Popen(
                [self._exe, "pipe", "-i", str(self._interval_ms)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                errors="replace",
                start_new_session=True,
            )
        except OSError:
            self._proc = None
            return False
        self._proc = proc
        assert proc.stdout is not None
        self._thread = threading.Thread(target=self._reader, args=(proc.stdout,), daemon=True)
        self._thread.start()
        return True

    def _reader(self, stream: IO[str]) -> None:
        try:
            for line in stream:
                if self._stop.is_set():
                    break
                parsed = parse_macmon_json_line(line)
                if parsed:
                    self._samples.append(parsed)
        except (OSError, ValueError):
            pass

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        summary = summarize_telemetry_samples(self._samples)
        if self._t0_mono is not None:
            vm_delta = summarize_vm_paging_delta(self._vm_before, read_vm_stat_snapshot(), time.monotonic() - self._t0_mono)
            if vm_delta.get('available'):
                summary['vm_paging'] = vm_delta
                summary['io_paging_clamped'] = bool(vm_delta.get('io_paging_clamped'))
                if vm_delta.get('warning'):
                    summary['io_paging_warning'] = vm_delta['warning']
        return summary


def evaluate_clock_drift(
    baseline_medians: list[float],
    candidate_medians: list[float],
    *,
    max_drift_mhz: float = 25.0,
) -> dict[str, Any]:
    """Compare baseline vs candidate median GPU MHz and flag clock-droop invalidation."""
    limit = validate_max_clock_drift_mhz(max_drift_mhz)
    if not baseline_medians or not candidate_medians:
        return {
            "available": False,
            "clock_valid": None,
            "max_drift_mhz": limit,
            "baseline_median_mhz": None,
            "candidate_median_mhz": None,
            "delta_mhz": None,
        }
    b_med = statistics.median(baseline_medians)
    c_med = statistics.median(candidate_medians)
    delta = abs(c_med - b_med)
    valid = delta <= limit
    out: dict[str, Any] = {
        "available": True,
        "clock_valid": valid,
        "max_drift_mhz": limit,
        "baseline_median_mhz": round(b_med, 1),
        "candidate_median_mhz": round(c_med, 1),
        "delta_mhz": round(delta, 1),
    }
    if not valid:
        out["warning"] = (
            f"Median GPU clock drifted by {delta:.1f} MHz "
            f"(baseline {b_med:.1f} MHz vs candidate {c_med:.1f} MHz, limit {limit:.1f} MHz); "
            "re-run after cooling."
        )
    return out
