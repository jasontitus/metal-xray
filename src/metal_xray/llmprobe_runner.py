"""Engine-agnostic external HTTP benchmarking via `npx llmprobe --bench-only`.

Probes any OpenAI-compatible engine (`sushi`, `mlx-serve`, `omlx`, `llama-server`,
`LM Studio`, etc.) identically from the outside using `llmprobe --bench-only`:
- Single live endpoint mode (`--url`): probes an already-running server without
  stopping or adopting it.
- Owned A/B (`ABBA`) mode (`--baseline-cmd` + `--candidate-cmd`): boots one owned
  server process group at a time under an isolated `HOME` (so saved per-user
  `model-settings.json` files cannot override CLI flags), coordinates with
  `gpu-lock.sh` and idle-GPU hygiene checks, waits for HTTP readiness, runs
  `npx -y llmprobe@latest <host:port> --bench-only --no-save --save pass.json`,
  terminates only its owned process group, settles between boots, and summarizes
  symmetric ABBA/BAAB decode, prefill, TTFT, speculative `tokensPerStep`, and
  context-scaling rungs.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request

from .autotuner import _resolve_default_lock_sh, local_worker_hygiene
from .thermal_guard import ClockThermalRecorder, evaluate_clock_drift, wait_thermal_gate


_SPEC_MODE_RE = re.compile(r"\[spec-stats\]\s+mode=(\w+)")


def _default_npx_env() -> dict[str, str]:
    env = dict(os.environ)
    path_parts = env.get("PATH", "").split(":") if env.get("PATH") else []
    for extra in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"):
        if extra not in path_parts:
            path_parts.insert(0, extra)
    env["PATH"] = ":".join(p for p in path_parts if p)
    return env


def _resolve_npx_command(llmprobe_cmd: str | None = None) -> list[str]:
    if llmprobe_cmd:
        parts = shlex.split(llmprobe_cmd)
        if not parts:
            raise ValueError("llmprobe_cmd must not be empty")
        return parts
    env = _default_npx_env()
    npx = shutil.which("npx", path=env.get("PATH"))
    if not npx:
        raise ValueError("`npx` not found on PATH; install Node.js 18+ to run `npx llmprobe --bench-only`")
    return [npx, "-y", "llmprobe@latest"]


def _assert_port_free(host: str, port: int) -> None:
    if not (1 <= int(port) <= 65535):
        raise ValueError(f"port must be in 1..65535, got {port}")
    addr = "127.0.0.1" if host in ("localhost", "127.0.0.1") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((addr, int(port)))
        except OSError as exc:
            raise ValueError(f"Port {addr}:{port} is already occupied; refusing to adopt or stop an existing server") from exc


def _wait_port_closed(port: int, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["lsof", "-nP", "-a", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if not res.stdout.strip():
            return
        time.sleep(0.25)


def _listener_owned_by_pgid(port: int, pgid: int) -> bool:
    res = subprocess.run(
        ["lsof", "-nP", "-a", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    pids = res.stdout.split()
    if not pids:
        return False
    try:
        return all(os.getpgid(int(pid)) == pgid for pid in pids)
    except (ValueError, ProcessLookupError):
        return False


def _wait_http_ready(
    host: str,
    port: int,
    proc: subprocess.Popen[bytes],
    log_path: Path,
    timeout_s: float,
) -> str | None:
    """Wait until `/health` or `/v1/models` responds 200 and verify listener ownership.

    Returns the first model ID from `/v1/models` when available.
    """
    deadline = time.monotonic() + timeout_s
    base = f"http://{host}:{port}"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.is_file() else ""
            raise ValueError(f"Engine exited during startup (rc={proc.returncode}):\n{tail}")
        ready = False
        for route in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(base + route, timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
        if ready:
            if not _listener_owned_by_pgid(port, proc.pid):
                raise ValueError(f"Port {port} listener does not belong to owned process group {proc.pid}")
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=5.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    rows = payload.get("data") or []
                    if rows and isinstance(rows[0], dict) and rows[0].get("id"):
                        return str(rows[0]["id"])
            except Exception:
                pass
            return None
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.is_file() else ""
    raise ValueError(f"Engine timed out after {timeout_s}s waiting for HTTP readiness on {base}:\n{tail}")


@contextmanager
def _gpu_lock_context(owner: str, lock_max_min: int = 15, enabled: bool = True):
    """Acquire local `gpu-lock.sh` if present and `enabled` is True, releasing on exit."""
    lock_path = _resolve_default_lock_sh() if enabled else None
    lock_sh = str(lock_path) if (lock_path and lock_path.is_file()) else None
    if not lock_sh:
        yield None
        return
    help_res = subprocess.run(["/bin/bash", lock_sh], capture_output=True, text=True, timeout=5)
    usage_txt = (help_res.stdout or "") + (help_res.stderr or "")
    env = dict(os.environ)
    env.setdefault("GPU_LOCK_SETTLE_MAX_S", "0")
    env.setdefault("GPU_LOCK_POLL_S", "1")
    if "acquire" in usage_txt and " run " not in usage_txt:
        acq = subprocess.run(["/bin/bash", lock_sh, "acquire", owner], capture_output=True, text=True, env=env, timeout=600)
        if acq.returncode != 0:
            raise ValueError(f"gpu-lock.sh acquire failed: {acq.stderr or acq.stdout}")
        try:
            yield lock_sh
        finally:
            subprocess.run(["/bin/bash", lock_sh, "release", owner], capture_output=True, text=True, env=env, timeout=15)
        return

    # Modern `gpu-lock.sh` supports `acquire <owner> --max-min N` or `run <owner> --max-min N -- ...`.
    # Check whether `acquire` accepts `--max-min`; otherwise hold a lightweight sleep child under `run`.
    holder = subprocess.Popen(
        ["/bin/bash", lock_sh, "run", owner, "--max-min", str(max(1, int(lock_max_min))), "--", "/bin/sleep", str(max(60, int(lock_max_min) * 60))],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        # Wait until `gpu-lock.sh status` shows our owner (or holder exits on error)
        deadline = time.monotonic() + 600.0
        acquired = False
        while time.monotonic() < deadline:
            if holder.poll() is not None:
                out, err = holder.communicate(timeout=2)
                raise ValueError(f"gpu-lock.sh run failed ({holder.returncode}): {err or out}")
            st = subprocess.run(["/bin/bash", lock_sh, "status"], capture_output=True, text=True, timeout=5)
            if owner in (st.stdout or ""):
                acquired = True
                break
            time.sleep(0.25)
        if not acquired:
            raise ValueError(f"Timed out waiting to acquire gpu-lock.sh for {owner}")
        yield lock_sh
    finally:
        try:
            os.killpg(holder.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            holder.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(holder.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            holder.wait()


def extract_llmprobe_metrics(report: dict[str, Any], server_log_text: str = "") -> dict[str, Any]:
    """Normalize `llmprobe --bench-only --save` JSON metrics into a flat dict."""
    bench = report.get("bench") or {}
    if not isinstance(bench, dict):
        bench = {}
    rungs_raw = bench.get("contextScaling") or []
    if not isinstance(rungs_raw, list):
        rungs_raw = []

    def _stat(key: str) -> dict[str, float | None]:
        blk = bench.get(key)
        if isinstance(blk, dict) and blk.get("median") is not None:
            return {
                "median": float(blk["median"]),
                "min": float(blk["min"]) if blk.get("min") is not None else float(blk["median"]),
                "max": float(blk["max"]) if blk.get("max") is not None else float(blk["median"]),
            }
        return {"median": None, "min": None, "max": None}

    decode = _stat("decodeTokPerSec")
    prefill = _stat("prefillTokPerSec")
    prefill_unseen = _stat("prefillUnseenTokPerSec")
    ttft = _stat("ttftMs")

    # Match mlx-serve `bench.sh` fallback when top-level prefill/decode block is null
    if decode["median"] is None and rungs_raw and isinstance(rungs_raw[0], dict) and rungs_raw[0].get("decodeTokPerSec") is not None:
        v = float(rungs_raw[0]["decodeTokPerSec"])
        decode = {"median": v, "min": v, "max": v}
    if prefill["median"] is None and rungs_raw and isinstance(rungs_raw[0], dict) and rungs_raw[0].get("prefillTokPerSec") is not None:
        v = float(rungs_raw[0]["prefillTokPerSec"])
        prefill = {"median": v, "min": v, "max": v}
    if ttft["median"] is None and rungs_raw and isinstance(rungs_raw[0], dict) and rungs_raw[0].get("ttftMs") is not None:
        v = float(rungs_raw[0]["ttftMs"])
        ttft = {"median": v, "min": v, "max": v}

    spec = bench.get("speculative") if isinstance(bench.get("speculative"), dict) else {}
    r0_spec = (rungs_raw[0].get("speculative") if rungs_raw and isinstance(rungs_raw[0], dict) and isinstance(rungs_raw[0].get("speculative"), dict) else {})
    tps_raw = spec.get("tokensPerStep") if spec.get("tokensPerStep") is not None else r0_spec.get("tokensPerStep")
    tokens_per_step = float(tps_raw) if tps_raw is not None else None

    modes = _SPEC_MODE_RE.findall(server_log_text) if server_log_text else []
    engaged_mode: str | None = None
    if modes and (tokens_per_step is None or tokens_per_step > 1.05):
        engaged_mode = max(set(modes), key=modes.count)

    rungs: list[dict[str, Any]] = []
    for pt in rungs_raw:
        if not isinstance(pt, dict):
            continue
        pt_spec = pt.get("speculative") if isinstance(pt.get("speculative"), dict) else {}
        label = pt.get("label") or pt.get("sizeLabel") or (str(pt.get("tokens")) if pt.get("tokens") is not None else "unknown")
        rungs.append({
            "label": str(label),
            "tokens": int(pt["tokens"]) if isinstance(pt.get("tokens"), int) else None,
            "decode_tok_per_sec": float(pt["decodeTokPerSec"]) if pt.get("decodeTokPerSec") is not None else None,
            "prefill_tok_per_sec": float(pt["prefillTokPerSec"]) if pt.get("prefillTokPerSec") is not None else None,
            "ttft_ms": float(pt["ttftMs"]) if pt.get("ttftMs") is not None else None,
            "tokens_per_step": float(pt_spec["tokensPerStep"]) if pt_spec.get("tokensPerStep") is not None else None,
        })

    return {
        "decode_tok_per_sec": decode,
        "prefill_tok_per_sec": prefill,
        "prefill_unseen_tok_per_sec": prefill_unseen,
        "ttft_ms": ttft,
        "tokens_per_step": tokens_per_step,
        "engaged_spec_mode": engaged_mode,
        "context_scaling": rungs,
    }


def _run_llmprobe_cli(
    url: str,
    save_path: Path,
    *,
    model: str | None = None,
    rungs: str | None = None,
    runs: int | None = None,
    full: bool = False,
    label: str | None = None,
    llmprobe_cmd: str | None = None,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    cmd = [*_resolve_npx_command(llmprobe_cmd), url, "--bench-only", "--no-save", "--no-color", "--save", str(save_path)]
    if model:
        cmd.extend(["-m", model])
    if full:
        cmd.append("--full")
    if rungs:
        cmd.extend(["--rungs", rungs])
    if runs is not None:
        if int(runs) < 1:
            raise ValueError("--runs must be >= 1")
        cmd.extend(["--runs", str(int(runs))])
    if label:
        cmd.extend(["--label", label])

    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=_default_npx_env(), capture_output=True, text=True, timeout=timeout_s)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or not save_path.is_file():
        raise ValueError(
            f"llmprobe failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    report = json.loads(save_path.read_text(encoding="utf-8"))
    return {
        "command": cmd,
        "elapsed_seconds": round(elapsed, 3),
        "report_path": str(save_path),
        "stdout_tail": proc.stdout[-1500:],
        "report": report,
    }


def probe_live_endpoint(
    url: str,
    output_dir: str | Path,
    *,
    model: str | None = None,
    rungs: str | None = None,
    runs: int | None = None,
    full: bool = False,
    label: str | None = None,
    llmprobe_cmd: str | None = None,
    timeout_s: float = 1800.0,
    thermal_gate_c: float | None = None,
) -> dict[str, Any]:
    out = Path(output_dir).expanduser().absolute()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)
    save_path = out / "llmprobe.json"
    gate_info = wait_thermal_gate(thermal_gate_c) if thermal_gate_c is not None else None
    recorder = ClockThermalRecorder() if thermal_gate_c is not None else None
    if recorder is not None:
        recorder.start()
    try:
        res = _run_llmprobe_cli(
            url,
            save_path,
            model=model,
            rungs=rungs,
            runs=runs,
            full=full,
            label=label,
            llmprobe_cmd=llmprobe_cmd,
            timeout_s=timeout_s,
        )
    finally:
        telemetry = recorder.stop() if recorder is not None else None
    metrics = extract_llmprobe_metrics(res["report"])
    summary: dict[str, Any] = {
        "ok": True,
        "mode": "endpoint",
        "url": url,
        "model": model,
        "elapsed_seconds": res["elapsed_seconds"],
        "report_path": res["report_path"],
        "metrics": metrics,
    }
    if gate_info is not None:
        summary["thermal_gate"] = gate_info
    if telemetry is not None:
        summary["telemetry"] = telemetry
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_abba_schedule(rounds: int) -> list[tuple[str, int]]:
    """Generate symmetric ABBA / BAAB pass schedule (`4 * rounds` passes)."""
    if type(rounds) is not int or rounds < 1 or rounds > 16:
        raise ValueError("rounds must be an integer in 1..16")
    schedule: list[tuple[str, int]] = []
    b_idx = 0
    c_idx = 0
    for r in range(rounds):
        order = ("baseline", "candidate", "candidate", "baseline") if r % 2 == 0 else ("candidate", "baseline", "baseline", "candidate")
        for arm in order:
            if arm == "baseline":
                schedule.append((arm, b_idx))
                b_idx += 1
            else:
                schedule.append((arm, c_idx))
                c_idx += 1
    return schedule


def _summarize_metric_pair(
    b_vals: list[float],
    c_vals: list[float],
    *,
    lower_is_better: bool = False,
) -> dict[str, Any]:
    if not b_vals or not c_vals:
        return {
            "baseline_samples": b_vals,
            "candidate_samples": c_vals,
            "baseline_median": None,
            "candidate_median": None,
            "speedup_x": None,
            "pct_gain": None,
        }
    b_med = statistics.median(b_vals)
    c_med = statistics.median(c_vals)
    if lower_is_better:
        ratio = (b_med / c_med) if c_med > 0 else None
    else:
        ratio = (c_med / b_med) if b_med > 0 else None
    return {
        "baseline_samples": [round(v, 3) for v in b_vals],
        "candidate_samples": [round(v, 3) for v in c_vals],
        "baseline_median": round(b_med, 3),
        "baseline_min": round(min(b_vals), 3),
        "baseline_max": round(max(b_vals), 3),
        "candidate_median": round(c_med, 3),
        "candidate_min": round(min(c_vals), 3),
        "candidate_max": round(max(c_vals), 3),
        "speedup_x": round(ratio, 4) if ratio is not None else None,
        "pct_gain": round((ratio - 1.0) * 100.0, 2) if ratio is not None else None,
    }


def summarize_abba_passes(passes: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}
    for p in passes:
        by_arm[p["arm"]].append(p["metrics"])

    def _collect(key: str) -> tuple[list[float], list[float]]:
        bv = [m[key]["median"] for m in by_arm["baseline"] if m.get(key, {}).get("median") is not None]
        cv = [m[key]["median"] for m in by_arm["candidate"] if m.get(key, {}).get("median") is not None]
        return bv, cv

    b_tps = [m["tokens_per_step"] for m in by_arm["baseline"] if m.get("tokens_per_step") is not None]
    c_tps = [m["tokens_per_step"] for m in by_arm["candidate"] if m.get("tokens_per_step") is not None]

    # Per-rung aggregation across passes
    rung_order: list[str] = []
    rung_vals: dict[str, dict[str, dict[str, list[float]]]] = {}
    for arm in ("baseline", "candidate"):
        for m in by_arm[arm]:
            for r in m.get("context_scaling") or []:
                lbl = r["label"]
                if lbl not in rung_vals:
                    rung_order.append(lbl)
                    rung_vals[lbl] = {
                        "decode_tok_per_sec": {"baseline": [], "candidate": []},
                        "prefill_tok_per_sec": {"baseline": [], "candidate": []},
                        "ttft_ms": {"baseline": [], "candidate": []},
                    }
                for mk in ("decode_tok_per_sec", "prefill_tok_per_sec", "ttft_ms"):
                    if r.get(mk) is not None:
                        rung_vals[lbl][mk][arm].append(float(r[mk]))

    rungs_summary = {}
    for lbl in rung_order:
        rungs_summary[lbl] = {
            "decode_tok_per_sec": _summarize_metric_pair(
                rung_vals[lbl]["decode_tok_per_sec"]["baseline"],
                rung_vals[lbl]["decode_tok_per_sec"]["candidate"],
            ),
            "prefill_tok_per_sec": _summarize_metric_pair(
                rung_vals[lbl]["prefill_tok_per_sec"]["baseline"],
                rung_vals[lbl]["prefill_tok_per_sec"]["candidate"],
            ),
            "ttft_ms": _summarize_metric_pair(
                rung_vals[lbl]["ttft_ms"]["baseline"],
                rung_vals[lbl]["ttft_ms"]["candidate"],
                lower_is_better=True,
            ),
        }

    return {
        "decode_tok_per_sec": _summarize_metric_pair(*_collect("decode_tok_per_sec")),
        "prefill_tok_per_sec": _summarize_metric_pair(*_collect("prefill_tok_per_sec")),
        "prefill_unseen_tok_per_sec": _summarize_metric_pair(*_collect("prefill_unseen_tok_per_sec")),
        "ttft_ms": _summarize_metric_pair(*_collect("ttft_ms"), lower_is_better=True),
        "tokens_per_step": _summarize_metric_pair(b_tps, c_tps),
        "baseline_spec_modes": sorted({m["engaged_spec_mode"] for m in by_arm["baseline"] if m.get("engaged_spec_mode")}),
        "candidate_spec_modes": sorted({m["engaged_spec_mode"] for m in by_arm["candidate"] if m.get("engaged_spec_mode")}),
        "context_scaling": rungs_summary,
    }


def _expand_server_cmd(cmd_template: str, host: str, port: int) -> list[str]:
    expanded = cmd_template.replace("{port}", str(port)).replace("{host}", host)
    argv = shlex.split(expanded)
    if not argv:
        raise ValueError("Server launch command must not be empty")
    return argv


def run_llmprobe_abba(
    baseline_cmd: str,
    candidate_cmd: str,
    output_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 18250,
    model: str | None = None,
    rungs: str | None = None,
    runs: int | None = None,
    full: bool = False,
    rounds: int = 1,
    settle_seconds: float = 5.0,
    ready_timeout_s: float = 240.0,
    probe_timeout_s: float = 1800.0,
    llmprobe_cmd: str | None = None,
    allow_contended: bool = False,
    lock_max_min: int = 15,
    thermal_gate_c: float | None = None,
    max_clock_drift_mhz: float = 25.0,
) -> dict[str, Any]:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Owned ABBA server launches must bind loopback (127.0.0.1 or localhost)")
    if settle_seconds < 0 or settle_seconds > 120:
        raise ValueError("settle_seconds must be in [0, 120]")
    out = Path(output_dir).expanduser().absolute()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    _ = _resolve_npx_command(llmprobe_cmd)
    schedule = build_abba_schedule(rounds)
    out.mkdir(parents=True, exist_ok=False)
    passes_root = out / "passes"
    passes_root.mkdir()

    arm_cmds = {"baseline": baseline_cmd, "candidate": candidate_cmd}
    recorded_passes: list[dict[str, Any]] = []

    for step_idx, (arm, arm_pass) in enumerate(schedule):
        if not allow_contended:
            hyg = local_worker_hygiene()
            if hyg.get("quiet_marker"):
                raise ValueError(f"Refusing benchmark while QUIET marker is present: {hyg['quiet_marker']}")
            if hyg.get("active_workloads"):
                raise ValueError(f"Refusing benchmark while competing GPU workload is active: {hyg['active_workloads']}")

        pass_id = f"{step_idx:02d}_{arm}_p{arm_pass}"
        pass_dir = passes_root / pass_id
        pass_dir.mkdir()
        scratch_home = pass_dir / "home"
        scratch_home.mkdir()
        server_log = pass_dir / "server.log"
        report_json = pass_dir / "llmprobe.json"

        argv = _expand_server_cmd(arm_cmds[arm], host, port)
        srv_env = _default_npx_env()
        srv_env["HOME"] = str(scratch_home)

        gate_info = wait_thermal_gate(thermal_gate_c) if thermal_gate_c is not None else None
        telemetry: dict[str, Any] | None = None
        with _gpu_lock_context(f"metal-xray-llmprobe-{arm}-p{arm_pass}", lock_max_min=lock_max_min, enabled=True):
            _assert_port_free(host, port)
            with server_log.open("wb") as log_stream:
                proc = subprocess.Popen(
                    argv,
                    env=srv_env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                recorder = ClockThermalRecorder() if thermal_gate_c is not None else None
                try:
                    discovered_model = _wait_http_ready(host, port, proc, server_log, ready_timeout_s)
                    target_model = model or discovered_model
                    if recorder is not None:
                        recorder.start()
                    probe_res = _run_llmprobe_cli(
                        f"{host}:{port}",
                        report_json,
                        model=target_model,
                        rungs=rungs,
                        runs=runs,
                        full=full,
                        label=f"{arm}_p{arm_pass}",
                        llmprobe_cmd=llmprobe_cmd,
                        timeout_s=probe_timeout_s,
                    )
                finally:
                    if recorder is not None:
                        telemetry = recorder.stop()
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()
            _wait_port_closed(port, timeout_s=20.0)

        log_txt = server_log.read_text(encoding="utf-8", errors="replace")
        metrics = extract_llmprobe_metrics(probe_res["report"], server_log_text=log_txt)
        pass_entry: dict[str, Any] = {
            "step": step_idx,
            "pass_id": pass_id,
            "arm": arm,
            "arm_pass": arm_pass,
            "model": target_model,
            "elapsed_seconds": probe_res["elapsed_seconds"],
            "report_path": str(report_json),
            "server_log": str(server_log),
            "metrics": metrics,
        }
        if gate_info is not None:
            pass_entry["thermal_gate"] = gate_info
        if telemetry is not None:
            pass_entry["telemetry"] = telemetry
        recorded_passes.append(pass_entry)
        if step_idx + 1 < len(schedule) and settle_seconds > 0:
            time.sleep(settle_seconds)

    comparison = summarize_abba_passes(recorded_passes)
    summary: dict[str, Any] = {
        "ok": True,
        "mode": "abba",
        "rounds": rounds,
        "total_passes": len(recorded_passes),
        "rungs": rungs,
        "runs_per_scenario": runs,
        "baseline_cmd": baseline_cmd,
        "candidate_cmd": candidate_cmd,
        "comparison": comparison,
        "passes": recorded_passes,
    }
    if thermal_gate_c is not None:
        base_mhz = [
            p["telemetry"]["gpu_mhz_median"]
            for p in recorded_passes
            if p["arm"] == "baseline" and p.get("telemetry", {}).get("gpu_mhz_median") is not None
        ]
        cand_mhz = [
            p["telemetry"]["gpu_mhz_median"]
            for p in recorded_passes
            if p["arm"] == "candidate" and p.get("telemetry", {}).get("gpu_mhz_median") is not None
        ]
        summary["clock_check"] = evaluate_clock_drift(base_mhz, cand_mhz, max_drift_mhz=max_clock_drift_mhz)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
