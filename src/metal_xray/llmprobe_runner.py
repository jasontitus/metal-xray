"""Engine-agnostic external HTTP benchmarking via `npx llmprobe --bench-only`.

Probes any OpenAI-compatible engine (`sushi`, `mlx-serve`, `omlx`, `llama-server`,
`LM Studio`, etc.) identically from the outside using `llmprobe --bench-only`:
- Single live endpoint mode (`--url`): probes an already-running server without
  stopping or adopting it.
- Owned A/B (`ABBA`) mode (`--baseline-cmd` + `--candidate-cmd`): boots one owned
  server process group at a time under an isolated `HOME` (while preserving real
  `~` path expansion, `METAL_XRAY_PICK_CACHE`, and `HF_HOME`), coordinates safely
  with `gpu-lock.sh` and idle-GPU hygiene checks, verifies dual-stack port freedom
  and listener ownership, runs `npx -y llmprobe@latest ... --bench-only --no-save`,
  reaps the entire process group, settles between boots, and summarizes symmetric
  ABBA/BAAB metrics.
"""
from __future__ import annotations

from contextlib import contextmanager
import http.client
import json
import math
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
import uuid

from .autotuner import _resolve_default_lock_sh, local_worker_hygiene
from .thermal_guard import (
    ClockThermalRecorder,
    evaluate_clock_drift,
    read_vm_stat_snapshot,
    summarize_vm_paging_delta,
    suppress_macos_app_nap,
    wait_thermal_gate,
)


_SPEC_MODE_RE = re.compile(r"\[spec-stats\]\s+mode=(\w+)")
_DISABLED_SPEC_MODES = {"none", "off", "disabled", "false"}


def _validate_finite_seconds(value: float | int, name: str, *, lo: float = 0.0, hi: float = 7200.0, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    fval = float(value)
    if allow_zero:
        if not (lo <= fval <= hi):
            raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
    else:
        if not (lo < fval <= hi):
            raise ValueError(f"{name} must be in ({lo}, {hi}], got {value}")
    return fval


def _finite_pos_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        return None
    return fval


def _parse_int_tokens(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if type(value) is int:
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value >= 0 and value.is_integer():
        return int(value)
    return None


def _default_npx_env() -> dict[str, str]:
    env = dict(os.environ)
    path_parts = env.get("PATH", "").split(":") if env.get("PATH") else []
    for extra in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"):
        if extra not in path_parts:
            path_parts.insert(0, extra)
    env["PATH"] = ":".join(p for p in path_parts if p)
    return env


def _resolve_npx_command(llmprobe_cmd: str | None = None) -> list[str]:
    if llmprobe_cmd is not None:
        parts = shlex.split(llmprobe_cmd)
        if not parts:
            raise ValueError("llmprobe_cmd must not be empty")
        return parts
    env = _default_npx_env()
    npx = shutil.which("npx", path=env.get("PATH"))
    if not npx:
        raise ValueError("`npx` not found on PATH; install Node.js 18+ to run `npx llmprobe --bench-only`")
    return [npx, "-y", "llmprobe@latest"]


def _run_lsof_listeners(port: int) -> list[int]:
    try:
        res = subprocess.run(
            ["lsof", "-nP", "-a", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Port listener check (lsof) failed on port {port}: {exc}") from exc
    if res.returncode not in (0, 1):
        raise ValueError(f"Port listener check (lsof) exited {res.returncode}: {res.stderr.strip()}")
    pids: list[int] = []
    for tok in res.stdout.split():
        try:
            pids.append(int(tok))
        except ValueError as exc:
            raise ValueError(f"Unexpected lsof PID output {tok!r}") from exc
    return pids


def _assert_port_free(port: int) -> None:
    """Verify no IPv4 (loopback or wildcard) or IPv6 listener occupies `port` (ignoring dead TIME_WAIT PCBs)."""
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"port must be an integer in 1..65535, got {port!r}")
    if _run_lsof_listeners(port):
        raise ValueError(f"Port {port} is already occupied; refusing to adopt or stop an existing server")
    for addr in ("127.0.0.1", "0.0.0.0"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((addr, port))
            except OSError as exc:
                raise ValueError(f"IPv4 {addr}:{port} is already occupied; refusing to adopt or stop an existing server") from exc
    if socket.has_ipv6:
        for addr6 in ("::1", "::"):
            try:
                s6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            except OSError:
                break
            with s6:
                s6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    s6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                except OSError:
                    pass
                try:
                    s6.bind((addr6, port))
                except OSError as exc:
                    raise ValueError(f"IPv6 [{addr6}]:{port} is already occupied; refusing to adopt or stop an existing server") from exc


def _wait_port_closed(port: int, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _run_lsof_listeners(port):
            try:
                _assert_port_free(port)
                return
            except ValueError:
                pass
        time.sleep(0.25)
    raise ValueError(f"Timed out after {timeout_s}s waiting for TCP port {port} to close")


def _listener_owned_by_pgid(port: int, pgid: int) -> bool:
    pids = _run_lsof_listeners(port)
    if not pids:
        return False
    try:
        return all(os.getpgid(pid) == pgid for pid in pids)
    except ProcessLookupError:
        return False


def _http_get_loopback(host: str, port: int, path: str, timeout: float = 2.0) -> tuple[int, bytes]:
    """Direct loopback HTTP GET bypassing `HTTP_PROXY` / `http_proxy` environment variables."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read(4 * 1024 * 1024)
        return resp.status, body
    finally:
        conn.close()


def _wait_http_ready(
    host: str,
    port: int,
    proc: subprocess.Popen[bytes],
    log_path: Path,
    timeout_s: float,
) -> str | None:
    """Wait until `/health` or `/v1/models` responds 200 and verify listener ownership."""
    connect_host = "127.0.0.1" if host in ("127.0.0.1", "localhost") else host
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.is_file() else ""
            raise ValueError(f"Engine exited during startup (rc={proc.returncode}):\n{tail}")
        ready = False
        for route in ("/health", "/v1/models"):
            try:
                status, _ = _http_get_loopback(connect_host, port, route, timeout=2.0)
                if status == 200:
                    ready = True
                    break
            except Exception:
                pass
        if ready:
            if not _listener_owned_by_pgid(port, proc.pid):
                raise ValueError(f"Port {port} listener does not belong to owned process group {proc.pid}")
            try:
                status, raw = _http_get_loopback(connect_host, port, "/v1/models", timeout=5.0)
                if status == 200:
                    payload = json.loads(raw.decode("utf-8"))
                    rows = payload.get("data") if isinstance(payload, dict) else None
                    if isinstance(rows, list) and rows and isinstance(rows[0], dict) and rows[0].get("id"):
                        return str(rows[0]["id"])
            except Exception:
                pass
            return None
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.is_file() else ""
    raise ValueError(f"Engine timed out after {timeout_s}s waiting for HTTP readiness on http://{connect_host}:{port}:\n{tail}")


def _terminate_process_group(proc: subprocess.Popen[Any], grace_s: float = 5.0) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # Always send final SIGKILL to the process group so orphaned grandchildren never survive,
        # even if an asynchronous signal interrupts the SIGTERM grace wait.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()


@contextmanager
def _gpu_lock_context(base_owner: str, *, lock_max_min: int = 15, min_hold_seconds: float = 900.0, enabled: bool = True):
    """Acquire local `gpu-lock.sh` safely (checking active holder line 1, never queued waiter lines)."""
    if not enabled or os.environ.get("INKLING_GPU_LOCK_HELD"):
        yield None
        return
    lock_path = _resolve_default_lock_sh()
    lock_sh = str(lock_path) if (lock_path and lock_path.is_file()) else None
    if not lock_sh:
        yield None
        return

    owner = f"{base_owner}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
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

    hold_secs = max(60, int(lock_max_min) * 60, int(math.ceil(min_hold_seconds)) + 120)
    eff_max_min = max(1, int(lock_max_min), int(math.ceil(hold_secs / 60.0)))
    holder = subprocess.Popen(
        ["/bin/bash", lock_sh, "run", owner, "--max-min", str(eff_max_min), "--", "/bin/sleep", str(hold_secs)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 600.0
        acquired = False
        while time.monotonic() < deadline:
            if holder.poll() is not None:
                out, err = holder.communicate(timeout=2)
                raise ValueError(f"gpu-lock.sh run failed ({holder.returncode}): {err or out}")
            st = subprocess.run(["/bin/bash", lock_sh, "status"], capture_output=True, text=True, timeout=5)
            lines = (st.stdout or "").splitlines()
            first_tokens = lines[0].split() if lines else []
            # Only line 1 token 0 names the active lock holder; lines 2..N list queued waiters!
            if first_tokens and first_tokens[0] == owner:
                acquired = True
                break
            time.sleep(0.25)
        if not acquired:
            raise ValueError(f"Timed out waiting to acquire gpu-lock.sh for {owner}")
        yield lock_sh
    finally:
        _terminate_process_group(holder, grace_s=3.0)
        if holder.stdout:
            holder.stdout.close()
        if holder.stderr:
            holder.stderr.close()


def extract_llmprobe_metrics(report: dict[str, Any], server_log_text: str = "") -> dict[str, Any]:
    """Normalize `llmprobe --bench-only --save` JSON metrics with strict finite-number checks."""
    if not isinstance(report, dict):
        raise ValueError("llmprobe report must be a JSON object")
    bench = report.get("bench")
    if not isinstance(bench, dict):
        bench = {}
    rungs_raw = bench.get("contextScaling")
    if not isinstance(rungs_raw, list):
        rungs_raw = []

    def _stat(key: str) -> dict[str, float | None]:
        for container in (bench, report):
            if not isinstance(container, dict) or key not in container:
                continue
            blk = container.get(key)
            if isinstance(blk, dict):
                med = _finite_pos_float(blk.get("median"))
                if med is not None:
                    mn = _finite_pos_float(blk.get("min"))
                    mx = _finite_pos_float(blk.get("max"))
                    return {
                        "median": med,
                        "min": mn if mn is not None else med,
                        "max": mx if mx is not None else med,
                    }
            else:
                scalar_med = _finite_pos_float(blk)
                if scalar_med is not None:
                    return {"median": scalar_med, "min": scalar_med, "max": scalar_med}
        return {"median": None, "min": None, "max": None}

    def _scalar_or_stat_median(val: Any) -> float | None:
        if isinstance(val, dict):
            return _finite_pos_float(val.get("median"))
        return _finite_pos_float(val)

    decode = _stat("decodeTokPerSec")
    prefill = _stat("prefillTokPerSec")
    prefill_unseen = _stat("prefillUnseenTokPerSec")
    ttft = _stat("ttftMs")
    has_top_level_decode = decode["median"] is not None
    has_top_level_prefill = prefill["median"] is not None
    has_top_level_ttft = ttft["median"] is not None

    def _rung_sort_key(pt: dict[str, Any]) -> tuple[int, int, str, str]:
        tok = _parse_int_tokens(
            pt.get("tokens") if pt.get("tokens") is not None
            else (pt.get("targetTokens") if pt.get("targetTokens") is not None else pt.get("inputTokens"))
        )
        scen = str(pt.get("scenario") or "").strip().lower()
        lbl = str(pt.get("label") or pt.get("sizeLabel") or pt.get("rung") or "").strip()
        return (0 if tok is not None else 1, tok if tok is not None else 0, scen, lbl)

    dict_rungs = [pt for pt in rungs_raw if isinstance(pt, dict)]
    ordered_rungs = sorted(dict_rungs, key=_rung_sort_key) if dict_rungs else []
    if ordered_rungs:
        # Order-invariant deterministic rung fallback (sorted by token budget, scenario, label — never JSON array order).
        # `has_top_level_*` flags stay False when populated via fallback so multi-rung ABBA never reports a single rung as headline speedup.
        if decode["median"] is None:
            for r_cand in ordered_rungs:
                v = _scalar_or_stat_median(r_cand.get("decodeTokPerSec"))
                if v is not None:
                    decode = {"median": v, "min": v, "max": v}
                    break
        if prefill["median"] is None:
            for r_cand in ordered_rungs:
                v = _scalar_or_stat_median(r_cand.get("prefillTokPerSec"))
                if v is not None:
                    prefill = {"median": v, "min": v, "max": v}
                    break
        if ttft["median"] is None:
            for r_cand in ordered_rungs:
                v = _scalar_or_stat_median(r_cand.get("ttftMs"))
                if v is not None:
                    ttft = {"median": v, "min": v, "max": v}
                    break

    spec = bench.get("speculative") if isinstance(bench.get("speculative"), dict) else {}
    top_tps = _finite_pos_float(
        spec.get("tokensPerStep")
        if spec.get("tokensPerStep") is not None
        else (bench.get("tokensPerStep") if bench.get("tokensPerStep") is not None else report.get("tokensPerStep"))
    )
    has_top_level_tokens_per_step = top_tps is not None
    fallback_tps: float | None = None
    if top_tps is None:
        for r_cand in ordered_rungs:
            r_spec = r_cand.get("speculative") if isinstance(r_cand.get("speculative"), dict) else {}
            cand_tps = _finite_pos_float(
                r_spec.get("tokensPerStep") if r_spec.get("tokensPerStep") is not None else r_cand.get("tokensPerStep")
            )
            if cand_tps is not None:
                fallback_tps = cand_tps
                break
    tokens_per_step = top_tps if top_tps is not None else fallback_tps

    raw_modes = [
        m for m in (_SPEC_MODE_RE.findall(server_log_text) if server_log_text else [])
        if m.lower() not in _DISABLED_SPEC_MODES
    ]
    engaged_mode: str | None = None
    if raw_modes and (tokens_per_step is None or tokens_per_step > 1.05):
        engaged_mode = max(sorted(set(raw_modes)), key=lambda m: (raw_modes.count(m), m))

    rungs: list[dict[str, Any]] = []
    for pt in rungs_raw:
        if not isinstance(pt, dict):
            continue
        pt_spec = pt.get("speculative") if isinstance(pt.get("speculative"), dict) else {}
        tok_int = _parse_int_tokens(
            pt.get("tokens") if pt.get("tokens") is not None
            else (pt.get("targetTokens") if pt.get("targetTokens") is not None else pt.get("inputTokens"))
        )
        default_lbl = (
            f"{tok_int // 1024}k"
            if (tok_int is not None and tok_int >= 1024 and tok_int % 1024 == 0)
            else (str(tok_int) if tok_int is not None else "unknown")
        )
        raw_lbl = pt.get("label") or pt.get("sizeLabel") or pt.get("rung")
        has_explicit_label = isinstance(raw_lbl, str) and bool(raw_lbl.strip())
        label = raw_lbl.strip() if has_explicit_label else default_lbl
        scenario_raw = pt.get("scenario")
        scenario = str(scenario_raw).strip() if isinstance(scenario_raw, str) and scenario_raw.strip() else None
        rungs.append({
            "label": str(label),
            "explicit_label": has_explicit_label,
            "scenario": scenario,
            "tokens": tok_int,
            "input_tokens": _parse_int_tokens(pt.get("inputTokens")),
            "decode_tok_per_sec": _scalar_or_stat_median(pt.get("decodeTokPerSec")),
            "predictable_tok_per_sec": _finite_pos_float(pt_spec.get("predictableTokPerSec")),
            "prefill_tok_per_sec": _scalar_or_stat_median(pt.get("prefillTokPerSec")),
            "ttft_ms": _scalar_or_stat_median(pt.get("ttftMs")),
            "tokens_per_step": _finite_pos_float(
                pt_spec.get("tokensPerStep") if pt_spec.get("tokensPerStep") is not None else pt.get("tokensPerStep")
            ),
        })

    batching = bench.get("batching") if isinstance(bench.get("batching"), dict) else {}
    raw_model = (
        report.get("model")
        or (report.get("target") if isinstance(report.get("target"), dict) else {}).get("model")
        or bench.get("model")
    )
    model_id = str(raw_model).strip() if isinstance(raw_model, str) and raw_model.strip() else None
    return {
        "model": model_id,
        "has_top_level_decode": has_top_level_decode,
        "has_top_level_prefill": has_top_level_prefill,
        "has_top_level_ttft": has_top_level_ttft,
        "has_top_level_tokens_per_step": has_top_level_tokens_per_step,
        "decode_tok_per_sec": decode,
        "predictable_tok_per_sec": _finite_pos_float(spec.get("predictableTokPerSec")),
        "novel_tok_per_sec": _finite_pos_float(spec.get("novelTokPerSec")),
        "batching_decode_sum_tok_per_sec": _finite_pos_float(batching.get("decodeSumTokPerSec")),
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
        cmd.extend(["--runs", str(runs)])
    if label:
        cmd.extend(["--label", label])

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        env=_default_npx_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        _terminate_process_group(proc, grace_s=2.0)
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise ValueError(f"llmprobe timed out after {timeout_s}s against {url}") from exc
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or not save_path.is_file():
        raise ValueError(
            f"llmprobe failed (rc={proc.returncode}):\nSTDOUT:\n{(stdout or '')[-2000:]}\nSTDERR:\n{(stderr or '')[-2000:]}"
        )
    report = json.loads(save_path.read_text(encoding="utf-8"))
    return {
        "command": cmd,
        "elapsed_seconds": round(elapsed, 3),
        "report_path": str(save_path),
        "stdout_tail": (stdout or "")[-1500:],
        "report": report,
    }


def _validate_probe_inputs(
    *,
    runs: int | None,
    timeout_s: float,
    llmprobe_cmd: str | None,
    url: str | None = None,
) -> None:
    _validate_finite_seconds(timeout_s, "timeout_s", lo=0.0, hi=7200.0)
    if runs is not None:
        if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1 or runs > 100:
            raise ValueError("--runs must be an integer in 1..100")
    if url is not None:
        u = url.strip()
        if not u or u.startswith("-"):
            raise ValueError(f"Invalid endpoint URL {url!r}")
    _ = _resolve_npx_command(llmprobe_cmd)


def _has_any_decode_measurement(metrics: dict[str, Any]) -> bool:
    if (metrics.get("decode_tok_per_sec") or {}).get("median") is not None:
        return True
    return any(
        isinstance(r, dict) and r.get("decode_tok_per_sec") is not None
        for r in (metrics.get("context_scaling") or [])
    )


def _require_thermal_gate(max_temp_c: float) -> dict[str, Any]:
    """Wait for the requested temperature; never time prompts on a machine that did not reach it."""
    gate = wait_thermal_gate(max_temp_c)
    if gate.get("passed") is not True:
        reason = gate.get("reason") or (f"GPU {gate.get('gpu_temp_c')} C, CPU {gate.get('cpu_temp_c')} C "
                                        f"after {gate.get('waited_s')} s")
        raise ValueError(f"Thermal gate of {max_temp_c:g} C not reached: {reason}. "
                         "Stopped before the timed prompts; let the machine cool, raise --thermal-gate or omit it.")
    return gate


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
    _validate_probe_inputs(runs=runs, timeout_s=timeout_s, llmprobe_cmd=llmprobe_cmd, url=url)
    if thermal_gate_c is not None:
        from .thermal_guard import validate_thermal_gate_c
        validate_thermal_gate_c(thermal_gate_c)
    out.mkdir(parents=True, exist_ok=False)
    save_path = out / "llmprobe.json"
    gate_info = _require_thermal_gate(thermal_gate_c) if thermal_gate_c is not None else None
    recorder = ClockThermalRecorder() if thermal_gate_c is not None else None
    vm_t0 = time.monotonic()
    vm_before = read_vm_stat_snapshot()
    try:
        if recorder is not None:
            recorder.start()
        res = _run_llmprobe_cli(
            url.strip(),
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
    if not _has_any_decode_measurement(metrics):
        raise ValueError("llmprobe completed without any valid decodeTokPerSec benchmark measurement")
    summary: dict[str, Any] = {
        "ok": True,
        "mode": "endpoint",
        "url": url.strip(),
        "model": model,
        "elapsed_seconds": res["elapsed_seconds"],
        "report_path": res["report_path"],
        "metrics": metrics,
    }
    if gate_info is not None:
        summary["thermal_gate"] = gate_info
    vm_paging = summarize_vm_paging_delta(vm_before, read_vm_stat_snapshot(), time.monotonic() - vm_t0)
    if vm_paging.get("available"):
        summary["vm_paging"] = vm_paging
    summary["io_paging_clamped"] = bool((telemetry or {}).get("io_paging_clamped") or vm_paging.get("io_paging_clamped"))
    if telemetry is not None:
        summary["telemetry"] = telemetry
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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
    if not (math.isfinite(b_med) and math.isfinite(c_med) and b_med > 0.0 and c_med > 0.0):
        ratio = None
    elif lower_is_better:
        ratio = b_med / c_med
    else:
        ratio = c_med / b_med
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


def summarize_abba_passes(passes: list[dict[str, Any]], *, expected_per_arm: int | None = None) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}
    arm_models: dict[str, set[str | None]] = {"baseline": set(), "candidate": set()}
    for p in passes:
        arm = p["arm"]
        m = p["metrics"]
        by_arm[arm].append(m)
        p_mod = p.get("model")
        m_mod = m.get("model")
        p_mod_s = p_mod.strip() if isinstance(p_mod, str) and p_mod.strip() else None
        m_mod_s = m_mod.strip() if isinstance(m_mod, str) and m_mod.strip() else None
        if p_mod_s and m_mod_s and p_mod_s != m_mod_s:
            raise ValueError(f"ABBA {arm} pass model {p_mod_s!r} disagrees with report model {m_mod_s!r}")
        mod = m_mod_s or p_mod_s
        arm_models[arm].add(mod)

    for arm in ("baseline", "candidate"):
        if len(arm_models[arm]) > 1:
            raise ValueError(
                f"ABBA {arm} passes measured inconsistent models: {sorted(str(x) for x in arm_models[arm])}"
            )
    if (None in arm_models["baseline"]) != (None in arm_models["candidate"]):
        raise ValueError(
            "ABBA model identity is missing on one arm: "
            f"baseline={sorted(str(x) for x in arm_models['baseline'])}, "
            f"candidate={sorted(str(x) for x in arm_models['candidate'])}"
        )
    if arm_models["baseline"] != arm_models["candidate"]:
        raise ValueError(
            "ABBA baseline and candidate measured different models: "
            f"baseline={sorted(str(x) for x in arm_models['baseline'])}, "
            f"candidate={sorted(str(x) for x in arm_models['candidate'])}"
        )

    def _collect(key: str) -> tuple[list[float], list[float]]:
        bv = [m[key]["median"] for m in by_arm["baseline"] if m.get(key, {}).get("median") is not None]
        cv = [m[key]["median"] for m in by_arm["candidate"] if m.get(key, {}).get("median") is not None]
        return bv, cv

    if not by_arm["baseline"] or not by_arm["candidate"]:
        raise ValueError("ABBA run is missing baseline or candidate passes")
    if any(not _has_any_decode_measurement(m) for m in (*by_arm["baseline"], *by_arm["candidate"])):
        raise ValueError("ABBA run is missing valid decodeTokPerSec measurements")
    if expected_per_arm is not None and (
        len(by_arm["baseline"]) != expected_per_arm or len(by_arm["candidate"]) != expected_per_arm
    ):
        raise ValueError(
            f"Incomplete ABBA decode measurements: expected {expected_per_arm} per arm, "
            f"got baseline={len(by_arm['baseline'])}, candidate={len(by_arm['candidate'])}"
        )
    b_dec, c_dec = _collect("decode_tok_per_sec")

    b_tps = [m["tokens_per_step"] for m in by_arm["baseline"] if m.get("tokens_per_step") is not None]
    c_tps = [m["tokens_per_step"] for m in by_arm["candidate"] if m.get("tokens_per_step") is not None]
    b_pred = [m["predictable_tok_per_sec"] for m in by_arm["baseline"] if m.get("predictable_tok_per_sec") is not None]
    c_pred = [m["predictable_tok_per_sec"] for m in by_arm["candidate"] if m.get("predictable_tok_per_sec") is not None]
    b_bsum = [m["batching_decode_sum_tok_per_sec"] for m in by_arm["baseline"] if m.get("batching_decode_sum_tok_per_sec") is not None]
    c_bsum = [m["batching_decode_sum_tok_per_sec"] for m in by_arm["candidate"] if m.get("batching_decode_sum_tok_per_sec") is not None]

    # Pair contextScaling rungs by canonical (scenario, token_count, label), independent of rung array order.
    rung_key_order: list[tuple[str, int | None, str]] = []
    rung_label_by_key: dict[tuple[str, int | None, str], str] = {}
    rung_vals: dict[tuple[str, int | None, str], dict[str, dict[str, list[float]]]] = {}
    for arm in ("baseline", "candidate"):
        for m in by_arm[arm]:
            seen_in_pass: set[tuple[str, int | None, str]] = set()
            for r in m.get("context_scaling") or []:
                scen_k = str(r.get("scenario") or "").strip()
                tok_k = r.get("tokens") if type(r.get("tokens")) is int else None
                default_tok_lbl = f"{tok_k // 1024}k" if (tok_k is not None and tok_k >= 1024 and tok_k % 1024 == 0) else (str(tok_k) if tok_k is not None else "unknown")
                raw_r_lbl = r.get("label")
                lbl_k = str(raw_r_lbl if raw_r_lbl else default_tok_lbl)
                is_custom_lbl = bool(r.get("explicit_label")) or (raw_r_lbl is not None and str(raw_r_lbl) != default_tok_lbl)
                out_lbl = f"{scen_k}:{lbl_k}" if scen_k and not lbl_k.startswith(f"{scen_k}:") else lbl_k
                rkey = (scen_k, tok_k, lbl_k if (tok_k is None or is_custom_lbl) else "")
                if rkey in seen_in_pass:
                    raise ValueError(f"Duplicate contextScaling rung {out_lbl!r} (tokens={tok_k}) within one llmprobe pass")
                seen_in_pass.add(rkey)
                if rkey not in rung_vals:
                    rung_key_order.append(rkey)
                    rung_label_by_key[rkey] = out_lbl
                    rung_vals[rkey] = {
                        "decode_tok_per_sec": {"baseline": [], "candidate": []},
                        "predictable_tok_per_sec": {"baseline": [], "candidate": []},
                        "prefill_tok_per_sec": {"baseline": [], "candidate": []},
                        "ttft_ms": {"baseline": [], "candidate": []},
                        "tokens_per_step": {"baseline": [], "candidate": []},
                    }
                for mk in ("decode_tok_per_sec", "predictable_tok_per_sec", "prefill_tok_per_sec", "ttft_ms", "tokens_per_step"):
                    if r.get(mk) is not None:
                        rung_vals[rkey][mk][arm].append(float(r[mk]))

    sorted_rung_keys = sorted(
        rung_key_order,
        key=lambda k: (k[0], 0, k[1], k[2]) if k[1] is not None else (k[0], 1, 0, k[2]),
    )
    req_b = expected_per_arm if expected_per_arm is not None else len(by_arm["baseline"])
    req_c = expected_per_arm if expected_per_arm is not None else len(by_arm["candidate"])

    def _summarize_rung_metric(bv: list[float], cv: list[float], *, lower_is_better: bool = False) -> dict[str, Any]:
        missing_b = max(0, req_b - len(bv))
        missing_c = max(0, req_c - len(cv))
        pair = _summarize_metric_pair(bv, cv, lower_is_better=lower_is_better)
        pair["missing_baseline_samples"] = missing_b
        pair["missing_candidate_samples"] = missing_c
        if missing_b > 0 or missing_c > 0 or len(bv) != len(cv):
            pair["speedup_x"] = None
            pair["pct_gain"] = None
            pair["incomplete"] = True
        return pair

    rungs_summary: dict[str, dict[str, Any]] = {}
    used_labels: set[str] = set()
    key_to_out_label: dict[tuple[str, int | None, str], str] = {}
    for rkey in sorted_rung_keys:
        lbl = rung_label_by_key[rkey]
        if lbl in used_labels and rkey[1] is not None:
            lbl = f"{lbl}({rkey[1]})"
        if lbl in used_labels:
            dup_i = 2
            while f"{lbl}#{dup_i}" in used_labels:
                dup_i += 1
            lbl = f"{lbl}#{dup_i}"
        used_labels.add(lbl)
        key_to_out_label[rkey] = lbl
        rungs_summary[lbl] = {
            "tokens": rkey[1],
            "scenario": rkey[0] or None,
            "decode_tok_per_sec": _summarize_rung_metric(
                rung_vals[rkey]["decode_tok_per_sec"]["baseline"],
                rung_vals[rkey]["decode_tok_per_sec"]["candidate"],
            ),
            "predictable_tok_per_sec": _summarize_rung_metric(
                rung_vals[rkey]["predictable_tok_per_sec"]["baseline"],
                rung_vals[rkey]["predictable_tok_per_sec"]["candidate"],
            ),
            "prefill_tok_per_sec": _summarize_rung_metric(
                rung_vals[rkey]["prefill_tok_per_sec"]["baseline"],
                rung_vals[rkey]["prefill_tok_per_sec"]["candidate"],
            ),
            "ttft_ms": _summarize_rung_metric(
                rung_vals[rkey]["ttft_ms"]["baseline"],
                rung_vals[rkey]["ttft_ms"]["candidate"],
                lower_is_better=True,
            ),
            "tokens_per_step": _summarize_rung_metric(
                rung_vals[rkey]["tokens_per_step"]["baseline"],
                rung_vals[rkey]["tokens_per_step"]["candidate"],
            ),
        }

    arms_equal_len = len(by_arm["baseline"]) == len(by_arm["candidate"])

    def _headline(
        metric_key: str,
        top_flag: str,
        bv: list[float],
        cv: list[float],
        *,
        lower_is_better: bool = False,
    ) -> dict[str, Any]:
        all_have_top = all(
            (m.get(top_flag) is True) or (top_flag not in m and len(m.get("context_scaling") or []) == 0 and m.get(metric_key, {}).get("median") is not None)
            for m in (*by_arm["baseline"], *by_arm["candidate"])
        ) if metric_key != "tokens_per_step" else all(
            (m.get(top_flag) is True) or (top_flag not in m and len(m.get("context_scaling") or []) == 0 and m.get("tokens_per_step") is not None)
            for m in (*by_arm["baseline"], *by_arm["candidate"])
        )
        if all_have_top:
            req_top = expected_per_arm if expected_per_arm is not None else len(by_arm["baseline"])
            if not arms_equal_len or (bv or cv) and (len(bv) != req_top or len(cv) != req_top):
                pair = _summarize_metric_pair(bv, cv, lower_is_better=lower_is_better)
                pair["speedup_x"] = None
                pair["pct_gain"] = None
                pair["omitted_reason"] = "incomplete or unbalanced top-level arm samples"
                return pair
            return _summarize_metric_pair(bv, cv, lower_is_better=lower_is_better)
        # Never synthesize a headline from order-dependent contextScaling[0]!
        complete_matched = [
            rkey for rkey in sorted_rung_keys
            if arms_equal_len
            and req_b == req_c > 0
            and len(rung_vals[rkey][metric_key]["baseline"]) == req_b
            and len(rung_vals[rkey][metric_key]["candidate"]) == req_c
        ]
        if len(complete_matched) == 1 and len(sorted_rung_keys) == 1:
            only_key = complete_matched[0]
            return _summarize_metric_pair(
                rung_vals[only_key][metric_key]["baseline"],
                rung_vals[only_key][metric_key]["candidate"],
                lower_is_better=lower_is_better,
            )
        return {
            "baseline_samples": [],
            "candidate_samples": [],
            "baseline_median": None,
            "baseline_min": None,
            "baseline_max": None,
            "candidate_median": None,
            "candidate_min": None,
            "candidate_max": None,
            "speedup_x": None,
            "pct_gain": None,
            "omitted_reason": (
                "no top-level benchmark aggregate across multiple or unmatched contextScaling rungs; "
                "use matched context_scaling entries"
            ),
        }

    b_pu, c_pu = _collect("prefill_unseen_tok_per_sec")
    pu_complete = len(b_pu) == len(c_pu) and (expected_per_arm is None or not (b_pu or c_pu) or len(b_pu) == expected_per_arm)
    pred_complete = len(b_pred) == len(c_pred) and (expected_per_arm is None or not (b_pred or c_pred) or len(b_pred) == expected_per_arm)
    bsum_complete = len(b_bsum) == len(c_bsum) and (expected_per_arm is None or not (b_bsum or c_bsum) or len(b_bsum) == expected_per_arm)

    return {
        "model": next(iter(arm_models["baseline"] or arm_models["candidate"]), None),
        "decode_tok_per_sec": _headline("decode_tok_per_sec", "has_top_level_decode", b_dec, c_dec),
        "predictable_tok_per_sec": _summarize_metric_pair(b_pred, c_pred) if pred_complete else {
            **_summarize_metric_pair(b_pred, c_pred), "speedup_x": None, "pct_gain": None
        },
        "batching_decode_sum_tok_per_sec": _summarize_metric_pair(b_bsum, c_bsum) if bsum_complete else {
            **_summarize_metric_pair(b_bsum, c_bsum), "speedup_x": None, "pct_gain": None
        },
        "prefill_tok_per_sec": _headline("prefill_tok_per_sec", "has_top_level_prefill", *_collect("prefill_tok_per_sec")),
        "prefill_unseen_tok_per_sec": _summarize_metric_pair(b_pu, c_pu) if pu_complete else {
            **_summarize_metric_pair(b_pu, c_pu), "speedup_x": None, "pct_gain": None
        },
        "ttft_ms": _headline("ttft_ms", "has_top_level_ttft", *_collect("ttft_ms"), lower_is_better=True),
        "tokens_per_step": _headline("tokens_per_step", "has_top_level_tokens_per_step", b_tps, c_tps),
        "baseline_spec_modes": sorted({m["engaged_spec_mode"] for m in by_arm["baseline"] if m.get("engaged_spec_mode")}),
        "candidate_spec_modes": sorted({m["engaged_spec_mode"] for m in by_arm["candidate"] if m.get("engaged_spec_mode")}),
        "context_scaling": rungs_summary,
    }


def _expand_user_token(tok: str, real_home: str) -> str:
    if tok == "~":
        return real_home
    if tok.startswith("~/"):
        return real_home + tok[1:]
    if "=" in tok:
        k, v = tok.split("=", 1)
        if v == "~":
            return f"{k}={real_home}"
        if v.startswith("~/"):
            return f"{k}={real_home}{v[1:]}"
    return tok


def _expand_server_cmd(cmd_template: str, host: str, port: int, *, real_home: str | None = None) -> list[str]:
    expanded = cmd_template.replace("{port}", str(port)).replace("{host}", host)
    argv = shlex.split(expanded)
    if not argv:
        raise ValueError("Server launch command must not be empty")
    home_str = real_home if real_home is not None else str(Path.home())
    return [_expand_user_token(tok, home_str) for tok in argv]


def _check_uncontended_local_gpu() -> None:
    hyg = local_worker_hygiene()
    if hyg.get("quiet_marker"):
        raise ValueError(f"Refusing benchmark while QUIET marker is present: {hyg['quiet_marker']}")
    if hyg.get("active_workloads"):
        raise ValueError(f"Refusing benchmark while competing GPU workload is active: {hyg['active_workloads']}")
    if hyg.get("gpu_busy"):
        raise ValueError(f"Refusing benchmark while local GPU utilization is busy ({hyg.get('gpu_utilization_pct')}%)")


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
    isolate_home: bool = True,
    thermal_gate_c: float | None = None,
    max_clock_drift_mhz: float = 25.0,
) -> dict[str, Any]:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Owned ABBA server launches must bind loopback (127.0.0.1 or localhost)")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"port must be an integer in 1..65535, got {port!r}")
    if isinstance(lock_max_min, bool) or not isinstance(lock_max_min, int) or not (1 <= lock_max_min <= 240):
        raise ValueError("lock_max_min must be an integer in 1..240")
    _validate_finite_seconds(settle_seconds, "settle_seconds", lo=0.0, hi=120.0, allow_zero=True)
    _validate_finite_seconds(ready_timeout_s, "ready_timeout_s", lo=0.0, hi=1800.0)
    if thermal_gate_c is not None:
        from .thermal_guard import validate_max_clock_drift_mhz, validate_thermal_gate_c
        validate_thermal_gate_c(thermal_gate_c)
        validate_max_clock_drift_mhz(max_clock_drift_mhz)
    _validate_probe_inputs(runs=runs, timeout_s=probe_timeout_s, llmprobe_cmd=llmprobe_cmd)
    # Validate command syntax before touching filesystem
    real_home = str(Path.home())
    probe_host = "127.0.0.1"  # Always connect via explicit IPv4 loopback to avoid Node IPv6 ::1 hijacking
    _ = _expand_server_cmd(baseline_cmd, probe_host, port, real_home=real_home)
    _ = _expand_server_cmd(candidate_cmd, probe_host, port, real_home=real_home)
    schedule = build_abba_schedule(rounds)

    out = Path(output_dir).expanduser().absolute()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)
    passes_root = out / "passes"
    passes_root.mkdir()

    arm_cmds = {"baseline": baseline_cmd, "candidate": candidate_cmd}
    recorded_passes: list[dict[str, Any]] = []
    min_hold = float(ready_timeout_s) + float(probe_timeout_s) + (180.0 if thermal_gate_c is not None else 0.0)

    for step_idx, (arm, arm_pass) in enumerate(schedule):
        if not allow_contended:
            # Fast-fail on an explicit QUIET marker before waiting on the queue
            pre_hyg = local_worker_hygiene()
            if pre_hyg.get("quiet_marker"):
                raise ValueError(f"Refusing benchmark while QUIET marker is present: {pre_hyg['quiet_marker']}")

        pass_id = f"{step_idx:02d}_{arm}_p{arm_pass}"
        pass_dir = passes_root / pass_id
        pass_dir.mkdir()
        scratch_home = pass_dir / "home"
        scratch_home.mkdir()
        server_log = pass_dir / "server.log"
        report_json = pass_dir / "llmprobe.json"

        argv = _expand_server_cmd(arm_cmds[arm], probe_host, port, real_home=real_home)
        srv_env = _default_npx_env()
        srv_env.setdefault("NSAppSleepDisabled", "1")
        srv_env.setdefault("METAL_XRAY_PICK_CACHE", str(Path(real_home) / ".metal-xray" / "pick.json"))
        srv_env.setdefault("HF_HOME", str(Path(real_home) / ".cache" / "huggingface"))
        if isolate_home:
            srv_env["HOME"] = str(scratch_home)

        gate_info = _require_thermal_gate(thermal_gate_c) if thermal_gate_c is not None else None
        pre_prompt_gate_info: dict[str, Any] | None = None
        telemetry: dict[str, Any] | None = None
        with suppress_macos_app_nap(), _gpu_lock_context(
            f"metal-xray-llmprobe-{arm}-p{arm_pass}",
            lock_max_min=lock_max_min,
            min_hold_seconds=min_hold,
            enabled=True,
        ):
            if not allow_contended:
                _check_uncontended_local_gpu()
            _assert_port_free(port)
            primary_exc: BaseException | None = None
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
                    discovered_model = _wait_http_ready(probe_host, port, proc, server_log, ready_timeout_s)
                    target_model = model or discovered_model
                    # Re-gate die temperature AFTER weight load / warmup right before timed prompts begin,
                    # and start macmon recording only for the active benchmark phase (excluding boot/load idle).
                    if thermal_gate_c is not None:
                        pre_prompt_gate_info = _require_thermal_gate(thermal_gate_c)
                    if recorder is not None:
                        recorder.start()
                    vm_t0 = time.monotonic()
                    vm_before = read_vm_stat_snapshot()
                    probe_res = _run_llmprobe_cli(
                        f"{probe_host}:{port}",
                        report_json,
                        model=target_model,
                        rungs=rungs,
                        runs=runs,
                        full=full,
                        label=f"{arm}_p{arm_pass}",
                        llmprobe_cmd=llmprobe_cmd,
                        timeout_s=probe_timeout_s,
                    )
                except BaseException as exc:
                    primary_exc = exc
                    raise
                finally:
                    vm_after = read_vm_stat_snapshot()
                    vm_elapsed = (time.monotonic() - vm_t0) if 'vm_t0' in locals() else 0.0
                    vm_paging = summarize_vm_paging_delta(locals().get('vm_before'), vm_after, vm_elapsed)
                    if recorder is not None:
                        telemetry = recorder.stop()
                    _terminate_process_group(proc, grace_s=5.0)
                    try:
                        _wait_port_closed(port, timeout_s=20.0)
                    except ValueError:
                        if primary_exc is None:
                            raise

        log_txt = server_log.read_text(encoding="utf-8", errors="replace")
        metrics = extract_llmprobe_metrics(probe_res["report"], server_log_text=log_txt)
        if not _has_any_decode_measurement(metrics):
            raise ValueError(f"Pass {pass_id} completed without a valid decodeTokPerSec measurement")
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
        if pre_prompt_gate_info is not None:
            pass_entry["pre_prompt_thermal_gate"] = pre_prompt_gate_info
        if vm_paging.get("available"):
            pass_entry["vm_paging"] = vm_paging
        pass_entry["io_paging_clamped"] = bool((telemetry or {}).get("io_paging_clamped") or vm_paging.get("io_paging_clamped"))
        if telemetry is not None:
            pass_entry["telemetry"] = telemetry
        recorded_passes.append(pass_entry)
        if step_idx + 1 < len(schedule) and settle_seconds > 0:
            time.sleep(settle_seconds)

    comparison = summarize_abba_passes(recorded_passes, expected_per_arm=2 * rounds)
    summary: dict[str, Any] = {
        "ok": True,
        "mode": "abba",
        "rounds": rounds,
        "total_passes": len(recorded_passes),
        "rungs": rungs,
        "runs_per_scenario": runs,
        "baseline_cmd": baseline_cmd,
        "candidate_cmd": candidate_cmd,
        "io_paging_clamped": any(bool(p.get("io_paging_clamped")) for p in recorded_passes),
        "io_paging_warnings": [
            f"{p['pass_id']}: {p['vm_paging']['warning']}"
            for p in recorded_passes
            if isinstance(p.get("vm_paging"), dict) and p["vm_paging"].get("warning")
        ],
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
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
