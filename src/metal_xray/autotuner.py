"""Lock-aware Multi-Host Metal Probe, PSO Reflector, and Function-Constant Specialization Autotuner.

Supports:
  1. CPU-only `reflect_pso_local(...)` on any Mac with ZERO GPU queue execution,
     extracting exact AGX backend register-limited `maxTotalThreadsPerThreadgroup`,
     `staticThreadgroupMemoryLength`, and `MTLCounterSet` names.
  2. Lock-aware live ABBA GPU benchmarking across ALL Apple Silicon hosts:
       - `local` (acquiring `gpu-lock.sh` when free)
       - any SSH-reachable Mac (acquiring its remote `gpu-lock.sh` when free); configure
         worker hosts with `METAL_XRAY_WORKER_HOSTS` (see `metal_xray.hosts`)
  3. Analytical per-chip specialization ranking with proper `[[function_constant]]` +
     `is_function_constant_defined` folding and hardware thread/SMEM legality checks.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
import base64
import hashlib
import math
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import signal
import tempfile
import threading
import time
from typing import Any
import uuid

from . import air_analyzer
from .air_analyzer import compile_msl_batch_to_air, parse_air_llvm_ir
from .chip_profiles import ChipProfile, resolve_chip_profile
from .cost_model import eval_grid_dim_strict, evaluate_kernel_cost
from .msl_source import mask_noncode

HERE = Path(__file__).resolve().parent
RUNNER_SRC = HERE / "native" / "metal_runner.mm"


def _get_local_bin_cache() -> Path:
    base = os.environ.get("METAL_XRAY_CACHE_DIR")
    root = Path(base) if base else (Path.home() / ".cache" / "metal_xray")
    return root / "bin" / "metal_runner"


def _resolve_default_lock_sh() -> Path:
    env_p = os.environ.get("METAL_XRAY_LOCK_SH")
    if env_p:
        return Path(env_p)
    home_exp = Path.home() / "experiments"
    primary = home_exp / "sushi" / "scripts" / "gpu-lock.sh"
    try:
        if primary.is_file():
            return primary
        for pattern in ("sushi-*/scripts/gpu-lock.sh", "*/scripts/gpu-lock.sh"):
            for cand in sorted(home_exp.glob(pattern)):
                if cand.is_file():
                    return cand
    except OSError:
        pass
    return primary


DEFAULT_LOCK_SH = _resolve_default_lock_sh()


class _ProbeFailure(RuntimeError):
    def __init__(self, kind: str, message: str, **details: Any):
        super().__init__(message)
        self.result = {"ok": False, "error_kind": kind, "error": message, **details}


_HOST_ERROR_KINDS = frozenset({
    "interrupt", "lock", "unavailable", "setup", "spawn", "cache_integrity", "validation", "cleanup",
})


def host_failure(response: Any) -> str | None:
    """Why a probe response says nothing about its kernels (busy, unreachable or broken worker), or None."""
    if not isinstance(response, dict):
        return "no probe response"
    kind = response.get("error_kind")
    if kind in _HOST_ERROR_KINDS or response.get("skipped_busy_lock") or response.get("reachable") is False \
            or response.get("runner_started") is False or response.get("returncode") == 255:  # 255: ssh itself failed
        detail = response.get("error") or response.get("lock_status") or response.get("quiet_marker")
        return f"{kind or 'unreachable'}: {detail or 'worker busy'}"
    return None


def _sanitized_lock_int_env(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is not None:
        stripped = raw.strip()
        if stripped.isdigit():
            return stripped
    return default


def _gpu_lock_env() -> dict[str, str]:
    """Micro-probes allocate MBs, not 100+ GB LLMs; skip gpu-lock.sh's 2s vm_stat RAM-settle sleep unless requested."""
    env = dict(os.environ)
    env["GPU_LOCK_SETTLE_MAX_S"] = _sanitized_lock_int_env("GPU_LOCK_SETTLE_MAX_S", "0")
    env["GPU_LOCK_POLL_S"] = _sanitized_lock_int_env("GPU_LOCK_POLL_S", "1")
    return env


_LIVE_OWNED: set[subprocess.Popen] = set()
_LIVE_OWNED_LOCK = threading.Lock()


def terminate_owned_processes() -> int:
    """SIGTERM every live owned process group (e.g. probes in worker threads on Ctrl-C)."""
    with _LIVE_OWNED_LOCK:
        live = list(_LIVE_OWNED)
    for proc in live:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    return len(live)


def _run_owned(
    command: list[str],
    *,
    input: str | None = None,
    timeout: float = 60,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """Run only our process group; cancellation never targets another worker."""
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=True,
                                env=env)
    except OSError as exc:
        raise _ProbeFailure("spawn", str(exc)) from exc
    with _LIVE_OWNED_LOCK:
        _LIVE_OWNED.add(proc)
    try:
        return _communicate_owned(proc, command, input, timeout)
    finally:
        with _LIVE_OWNED_LOCK:
            _LIVE_OWNED.discard(proc)


def _communicate_owned(proc: subprocess.Popen, command: list[str], input: str | None,
                       timeout: float) -> subprocess.CompletedProcess:
    try:
        stdout, stderr = proc.communicate(input, timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.communicate(timeout=1)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass
        # The leader can exit before its children.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.communicate()
        kind = "interrupt" if isinstance(exc, KeyboardInterrupt) else "timeout"
        raise _ProbeFailure(kind, f"Owned command {kind}", timeout_s=timeout) from exc
    if proc.returncode:
        raise _ProbeFailure("exit", (stderr or stdout or "Command failed").strip(),
                            returncode=proc.returncode)
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


_DEFAULT_RUN_OWNED = _run_owned
_LOCAL_CLANG_TOOLCHAIN_CACHE: dict[tuple[str | None, ...], tuple[tuple[int, int, int, int, int], dict[str, str]]] = {}
_LOCK_SUPPORTS_RUN_CACHE: dict[str, tuple[tuple[int, int, int, int, int], bool]] = {}


def _path_stat_sig(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def clear_runner_caches() -> None:
    """Clear in-process clang toolchain and lock-capability memoization caches."""
    _LOCAL_CLANG_TOOLCHAIN_CACHE.clear()
    _LOCK_SUPPORTS_RUN_CACHE.clear()


def _decode_probe(proc: subprocess.CompletedProcess) -> dict[str, Any]:
    try:
        result = json.loads(proc.stdout)
        if not isinstance(result, dict):
            raise ValueError("runner response must be an object")
        return result
    except (ValueError, TypeError) as exc:
        return {"ok": False, "error_kind": "parse", "error": str(exc),
                "stderr": proc.stderr[:1000]}


_COMPILE_FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter",
                  "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation"]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_runner_receipt(runner: Path, expected: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reject changed executables or receipts instead of relabelling cache hits."""
    try:
        receipt = json.loads(runner.with_suffix(".json").read_text(encoding="utf-8"))
        identity = {key: value for key, value in receipt.items() if key not in ("fingerprint", "runner_sha256")}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if (receipt.get("fingerprint") != fingerprint or
                not runner.parent.name.endswith("-" + fingerprint) or
                (expected is not None and identity != expected) or
                receipt.get("runner_source_sha256") != _file_sha256(RUNNER_SRC) or
                receipt.get("runner_sha256") != _file_sha256(runner)):
            raise ValueError("Runner cache receipt or executable does not match its compilation identity")
        return receipt
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise _ProbeFailure("cache_integrity", str(exc)) from exc


def _validate_ssh_target(target: str) -> None:
    if not isinstance(target, str) or not target or target.startswith("-") or any(char.isspace() or ord(char) < 32 for char in target):
        raise _ProbeFailure("validation", "SSH target must be a nonempty host, not an option")


def _resolve_local_clang_toolchain() -> tuple[str, str, str, str, str, str]:
    can_cache = _run_owned is _DEFAULT_RUN_OWNED
    env_key = (
        os.environ.get("DEVELOPER_DIR"),
        os.environ.get("SDKROOT"),
        os.environ.get("TOOLCHAINS"),
        os.environ.get("PATH"),
    )
    if can_cache and env_key in _LOCAL_CLANG_TOOLCHAIN_CACHE:
        expected_sig, cached = _LOCAL_CLANG_TOOLCHAIN_CACHE[env_key]
        if _path_stat_sig(Path(cached["compiler"])) == expected_sig:
            return (
                cached["compiler"],
                cached["sdk"],
                cached["version"],
                cached["sdk_version"],
                cached["sdk_build"],
                cached["compiler_sha256"],
            )
    compiler = _run_owned(["/usr/bin/xcrun", "--find", "clang++"], timeout=10).stdout.strip()
    sdk = _run_owned(["/usr/bin/xcrun", "--show-sdk-path"], timeout=10).stdout.strip()
    version = _run_owned([compiler, "--version"], timeout=10).stdout
    sdk_version = _run_owned(["/usr/bin/xcrun", "--show-sdk-version"], timeout=10).stdout
    sdk_build = _run_owned(["/usr/bin/xcrun", "--show-sdk-build-version"], timeout=10).stdout.strip()
    if not sdk_build:
        raise _ProbeFailure("setup", "SDK build identity unavailable")
    comp_path = Path(compiler)
    compiler_sha256 = _file_sha256(comp_path)
    comp_sig = _path_stat_sig(comp_path)
    if can_cache and comp_sig is not None:
        _LOCAL_CLANG_TOOLCHAIN_CACHE[env_key] = (
            comp_sig,
            {
                "compiler": compiler,
                "sdk": sdk,
                "version": version,
                "sdk_version": sdk_version,
                "sdk_build": sdk_build,
                "compiler_sha256": compiler_sha256,
            },
        )
    return compiler, sdk, version, sdk_version, sdk_build, compiler_sha256


def build_local_runner_binary(out_bin: Path | None = None) -> Path:
    """Publish an immutable source/compiler/SDK-addressed runner atomically."""
    source = RUNNER_SRC.read_bytes()
    compiler, sdk, version, sdk_version, sdk_build, compiler_sha256 = _resolve_local_clang_toolchain()
    provenance = {"compiler": compiler + "\n" + version, "sdk": sdk + "\n" + sdk_version,
                  "compiler_sha256": compiler_sha256, "sdk_build": sdk_build,
                  "flags": _COMPILE_FLAGS, "runner_source_sha256": hashlib.sha256(source).hexdigest()}
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    base = Path(out_bin) if out_bin is not None else _get_local_bin_cache()
    directory = base.parent / (base.name + "-" + fingerprint)
    target = directory / "metal_runner"
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        _verified_runner_receipt(target, provenance)
        return target
    with tempfile.TemporaryDirectory(prefix=".metal-build-", dir=directory.parent) as stage:
        publication = Path(stage) / "publication"
        publication.mkdir()
        src = Path(stage) / "metal_runner.mm"
        binary = publication / "metal_runner"
        src.write_bytes(source)
        _run_owned([compiler, *_COMPILE_FLAGS, "-isysroot", sdk, str(src), "-o", str(binary)], timeout=45)
        receipt = {**provenance, "fingerprint": fingerprint, "runner_sha256": _file_sha256(binary)}
        (publication / "metal_runner.json").write_text(json.dumps(receipt), encoding="utf-8")
        try:
            os.rename(publication, directory)
        except OSError:
            if not target.is_file():
                raise
        _verified_runner_receipt(target, provenance)
    return target


def _local_result(runner: Path, payload: dict[str, Any], timeout: float,
                  *, command_prefix: list[str] | None = None,
                  env: dict[str, str] | None = None) -> dict[str, Any]:
    receipt = _verified_runner_receipt(runner)
    cmd = [*(command_prefix or []), str(runner)]
    extra_kwargs = {"env": env} if env is not None else {}
    result = _decode_probe(_run_owned(cmd, input=json.dumps(payload), timeout=timeout, **extra_kwargs))
    if _verified_runner_receipt(runner) != receipt:
        raise _ProbeFailure("cache_integrity", "Runner receipt changed during execution")
    result["provenance"] = receipt
    return result


def _encode_single_line(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _decode_single_line(text: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


GPU_BUSY_UTIL_PCT = 15
CPU_BUSY_LOAD_MIN = 6.0
CPU_BUSY_PER_CORE = 0.5

_GPU_IOREG_SH = (
    'if [ -x /usr/sbin/ioreg ]; then '
    'gmax=0; ginuse=0; gfound=0; '
    'for _gs in 1 2; do '
    'glines=$(/usr/sbin/ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | /usr/bin/grep \'"PerformanceStatistics"\' || true); '
    'if [ -n "$glines" ]; then '
    'while IFS= read -r gline; do '
    '[ -z "$gline" ] && continue; '
    'for _gk in "Device Utilization %" "Renderer Utilization %" "Tiler Utilization %"; do '
    '_gv=$(printf "%s\\n" "$gline" | /usr/bin/sed -n "s/.*\\"$_gk\\"=\\([0-9][0-9]*\\).*/\\1/p"); '
    'if [ -n "$_gv" ]; then gfound=1; if [ "$_gv" -gt "$gmax" ] 2>/dev/null; then gmax=$_gv; fi; fi; '
    'done; '
    '_gi=$(printf "%s\\n" "$gline" | /usr/bin/sed -n \'s/.*"In use system memory"=\\([0-9][0-9]*\\).*/\\1/p\'); '
    'if [ -n "$_gi" ]; then gfound=1; if [ "$_gi" -gt "$ginuse" ] 2>/dev/null; then ginuse=$_gi; fi; fi; '
    'done <<< "$glines"; '
    'fi; '
    '[ "$_gs" = 1 ] && /bin/sleep 0.1; '
    'done; '
    'if [ "$gfound" = 1 ]; then printf "GPU_UTIL=%s\\nGPU_IN_USE=%s\\n" "$gmax" "$ginuse"; fi; '
    'fi; '
)

_WORKLOAD_INSPECT_SH = (
    'QUIET_FILE="$HOME/.sushi/runs/QUIET"; '
    'if [ -f "$QUIET_FILE" ]; then '
    'qtxt=$(head -c 200 "$QUIET_FILE" 2>/dev/null | tr "\\r\\n" "  "); '
    'printf "QUIET=%s\\n" "${qtxt:-present}"; '
    'fi; '
    + _GPU_IOREG_SH +
    'ncpu=$(/usr/sbin/sysctl -n hw.ncpu 2>/dev/null || true); '
    '[ -n "$ncpu" ] && printf "NCPU=%s\\n" "$ncpu"; '
    'lavg=$(/usr/sbin/sysctl -n vm.loadavg 2>/dev/null | LC_ALL=C /usr/bin/awk \'{print $2}\' || true); '
    '[ -n "$lavg" ] && printf "LOAD1=%s\\n" "$lavg"; '
    'self_pid=$$; '
    'busy=$(LC_ALL=C ps axww -o pid=,pcpu=,command= 2>/dev/null | LC_ALL=C /usr/bin/awk -v sp="$self_pid" \''
    '$1 == sp { next } '
    # Our own status/probe shells (and their command-substitution subshells) carry this marker.
    '/METAL_XRAY_OWNED/ { next } '
    '$3 ~ /(^|\\/)g?awk$/ || ($3 ~ /(^|\\/)ps$/ && $4 ~ /^-?ax/) { next } '
    '$3 ~ /(^|\\/)(tail|head|cat|less|more|grep|egrep|fgrep|rg)$/ { next } '
    '/(^|\\/| )gpu-lock\\.sh[[:space:]]+(run|acquire|release|status|break|rule)([[:space:]]|$)/ { next } '
    '/(train_.*mlx|varloop|eval_kbench|kbench\\.py|llmprobe|sushi-ubench|metal_runner|llama-(bench|cli|batched-bench|perplexity)|mlx_lm\\.(benchmark|generate|lora|evaluate|chat)|zig[[:space:]]+build)/ && ($2 + 0 >= 0.5) { print; next } '
    '/(^|\\/| )sushi(-[A-Za-z0-9_.-]+)?[[:space:]]+(bench|eval|kld)([[:space:]]|$)/ && ($2 + 0 >= 0.5) { print; next } '
    '/(mlx-serve|mlx_lm\\.server|llama-server|ollama[[:space:]]+(runner|serve))/ && ($2 + 0 >= 2.0) { print; next } '
    '/(^|\\/| )sushi(-[A-Za-z0-9_.-]+)?[[:space:]]+(--)?serve([[:space:]]|$)/ && ($2 + 0 >= 2.0) { print }\' | head -n 5); '
    'if [ -n "$busy" ]; then '
    'busy_enc=${busy//\\\\/\\\\\\\\}; busy_enc=${busy_enc//$\'\\n\'/\\\\n}; '
    'printf "WORKLOADS=%s\\n" "$busy_enc"; '
    'fi'
)


# Marks metal-xray's own status and probe shells (local ssh argv, remote bash -c).
OWNED_PROCESS_MARKER = "METAL_XRAY_OWNED"
# A name match alone (a pager on a training log, an editor on metal_runner.mm) is not a
# running job: GPU-job names must also be using some CPU.
GPU_JOB_MIN_PCPU = 0.5
_LOCAL_SKIP_WORKLOAD_RE = re.compile(
    r"^\s*\d+\s+[0-9.,]+\s+(?:(?:/[^\s]*/)?(?:g?awk|ps)\s+-?ax|"
    r"(?:/[^\s]*/)?(?:tail|head|cat|less|more|grep|egrep|fgrep|rg)(?:\s|$)|"
    r"(?:/bin/bash\s+)?(?:/[^\s]*/)?gpu-lock\.sh\s+(?:run|acquire|release|status|break|rule)(?:\s|$))"
)
_LOCAL_GPU_JOB_RE = re.compile(
    r"(train_.*mlx|varloop|eval_kbench|kbench\.py|llmprobe|sushi-ubench|metal_runner|"
    r"llama-(?:bench|cli|batched-bench|perplexity)|"
    r"mlx_lm\.(?:benchmark|generate|lora|evaluate|chat)|zig\s+build|"
    r"(?:^|/|\s)sushi(?:-[A-Za-z0-9_.-]+)?\s+(?:bench|eval|kld)(?:\s|$))"
)
_LOCAL_SERVE_JOB_RE = re.compile(
    r"(mlx-serve|mlx_lm\.server|llama-server|ollama\s+(?:runner|serve)|"
    r"(?:^|/|\s)sushi(?:-[A-Za-z0-9_.-]+)?\s+(?:--)?serve(?:\s|$))"
)
_IOREG_UTIL_RE = re.compile(r'"(?:Device|Renderer|Tiler) Utilization %"\s*=\s*(\d+)')
_IOREG_IN_USE_RE = re.compile(r'"In use system memory"\s*=\s*(\d+)')


def _parse_ioreg_gpu_stats(text: str) -> tuple[int | None, int | None]:
    utils: list[int] = []
    in_use: list[int] = []
    for line in text.splitlines():
        if '"PerformanceStatistics"' not in line:
            continue
        for m in _IOREG_UTIL_RE.finditer(line):
            utils.append(int(m.group(1)))
        m_mem = _IOREG_IN_USE_RE.search(line)
        if m_mem:
            in_use.append(int(m_mem.group(1)))
    if not utils and not in_use:
        return None, None
    return (max(utils) if utils else 0), (max(in_use) if in_use else 0)


def _sample_local_gpu_stats() -> tuple[int | None, int | None]:
    ioreg = Path("/usr/sbin/ioreg")
    if _run_owned is not _DEFAULT_RUN_OWNED or not ioreg.is_file():
        return None, None
    best_util: int | None = None
    best_mem: int | None = None
    for idx in range(2):
        try:
            p = _run_owned([str(ioreg), "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], timeout=2)
            u, m = _parse_ioreg_gpu_stats(p.stdout)
            if u is not None:
                best_util = u if best_util is None else max(best_util, u)
            if m is not None:
                best_mem = m if best_mem is None else max(best_mem, m)
        except (OSError, _ProbeFailure) as exc:
            if isinstance(exc, _ProbeFailure) and exc.result.get("error_kind") == "interrupt":
                raise KeyboardInterrupt from exc
            break
        if idx == 0:
            time.sleep(0.1)
    return best_util, best_mem


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def local_worker_hygiene(lock_sh: Path | None = None) -> dict[str, Any]:
    """Inspect local GPU lock, QUIET marker, hardware AGX GPU utilization, and unlocked GPU/build workloads."""
    eff_lock_sh = _resolve_default_lock_sh() if lock_sh is None else lock_sh
    free, lock_status = local_gpu_lock_is_free(lock_sh)
    quiet_marker: str | None = None
    workloads: list[str] = []
    total_pcpu = 0.0
    self_pid = os.getpid()
    try:
        quiet_file = Path.home() / ".sushi" / "runs" / "QUIET"
        if quiet_file.is_file():
            raw_q = quiet_file.read_bytes()[:200].decode("utf-8", errors="replace")
            quiet_marker = raw_q.replace("\r", " ").replace("\n", " ").strip() or "present"
    except OSError:
        pass
    try:
        ps_env = {**os.environ, "LC_ALL": "C"} if _run_owned is _DEFAULT_RUN_OWNED else None
        ps_bin = shutil.which("ps") or "/bin/ps"
        p = _run_owned([ps_bin, "axww", "-o", "pid=,pcpu=,command="], timeout=4, env=ps_env)
        for line in p.stdout.splitlines():
            stripped = line.strip()
            if not stripped or _LOCAL_SKIP_WORKLOAD_RE.search(stripped) or OWNED_PROCESS_MARKER in stripped:
                continue
            parts = stripped.split(None, 2)
            if len(parts) >= 2:
                try:
                    if int(parts[0]) == self_pid:
                        continue
                except ValueError:
                    pass
                try:
                    pcpu_val = float(parts[1].replace(",", "."))
                    total_pcpu += pcpu_val
                except ValueError:
                    pcpu_val = 0.0
            else:
                pcpu_val = 0.0
            if _LOCAL_GPU_JOB_RE.search(stripped) and pcpu_val >= GPU_JOB_MIN_PCPU and len(workloads) < 5:
                workloads.append(stripped)
            elif _LOCAL_SERVE_JOB_RE.search(stripped) and pcpu_val >= 2.0 and len(workloads) < 5:
                workloads.append(stripped)
    except (OSError, _ProbeFailure) as exc:
        if isinstance(exc, _ProbeFailure) and exc.result.get("error_kind") == "interrupt":
            raise KeyboardInterrupt from exc
    gpu_util, gpu_in_use = _sample_local_gpu_stats()
    gpu_busy = gpu_util is not None and gpu_util >= GPU_BUSY_UTIL_PCT
    load_1m: float | None = None
    ncpu: int | None = os.cpu_count()
    try:
        load_1m = round(os.getloadavg()[0], 2)
    except OSError:
        pass
    # Pair 60s exponential `load_1m` with live aggregate `ps` %CPU (when available) so a just-finished
    # compilation does not trigger false contention for 45s while the machine is actually idle.
    live_cpu_active = (total_pcpu == 0.0) or (total_pcpu >= 150.0)
    cpu_busy = (
        load_1m is not None
        and load_1m >= max(CPU_BUSY_LOAD_MIN, CPU_BUSY_PER_CORE * (ncpu or 8))
        and live_cpu_active
    )
    return {
        "lock_free": free,
        # Without a lock script there is nothing to queue on: a held lock directory then
        # means a collision, not a wait.
        "lock_script": _is_file(eff_lock_sh),
        "lock_status": lock_status,
        "quiet_marker": quiet_marker,
        "active_workloads": workloads,
        "gpu_utilization_pct": gpu_util,
        "gpu_in_use_gib": round(gpu_in_use / (1024**3), 2) if gpu_in_use is not None else None,
        "gpu_busy": gpu_busy,
        "ncpu": ncpu,
        "load_1m": load_1m,
        "cpu_busy": cpu_busy,
        "contended": (not free) or bool(quiet_marker) or bool(workloads) or gpu_busy or cpu_busy,
    }


def local_gpu_lock_is_free(lock_sh: Path | None = None) -> tuple[bool, str]:
    """Do not treat a broken lock script or an active /tmp/sushi-gpu.lock.d directory as an available GPU."""
    eff_lock_sh = _resolve_default_lock_sh() if lock_sh is None else lock_sh
    try:
        if not eff_lock_sh.is_file():
            raw_lock_dir = Path(os.environ.get("GPU_LOCK_DIR", "/tmp/sushi-gpu.lock.d"))
            # The default lock (however it resolved: at import or now) also guards the raw
            # lock directory; an explicitly chosen script does not.
            is_default = lock_sh is None or lock_sh in (DEFAULT_LOCK_SH, _resolve_default_lock_sh())
            if is_default and raw_lock_dir.is_dir():
                return False, f"held ({raw_lock_dir})"
            return True, "no_lock_script"
        p = _run_owned(["/bin/bash", str(eff_lock_sh), "status"], timeout=5)
        full = p.stdout.strip()
        lines = full.splitlines()
        return bool(lines and lines[0].strip().lower() == "free"), full if lines else "empty_lock_status"
    except (OSError, _ProbeFailure) as exc:
        if isinstance(exc, _ProbeFailure) and exc.result.get("error_kind") == "interrupt":
            raise KeyboardInterrupt from exc
        return False, str(exc)


@contextmanager
def acquire_local_gpu_lock_if_needed(label: str = "xray", max_min: int = 5,
                                    lock_sh: Path = DEFAULT_LOCK_SH, *,
                                    deadline: float | None = None,
                                    acquire_timeout_s: float = 30):
    """Release only an acquired lock; preserve an execution failure."""
    def remaining(limit):
        if deadline is None:
            return limit
        seconds = deadline - time.monotonic()
        if not math.isfinite(seconds) or seconds <= 0:
            raise TimeoutError("GPU lock operation deadline exceeded")
        return min(limit, seconds)

    remaining(30)
    if os.environ.get("INKLING_GPU_LOCK_HELD"):
        yield
        remaining(30)
        return
    try:
        has_lock = lock_sh.is_file()
    except OSError as exc:
        raise _ProbeFailure("lock", str(exc)) from exc
    if not has_lock:
        yield
        remaining(30)
        return
    owner = f"metal-xray-{label}-{uuid.uuid4().hex}"
    text = lock_sh.read_text(encoding="utf-8")
    cmd = ["/bin/bash", str(lock_sh), "acquire", owner]
    if "--pid" in text and "--max-min" in text:
        cmd.extend(["--pid", str(os.getpid()), "--max-min", str(max_min)])
    lock_kwargs = {"env": _gpu_lock_env()} if _run_owned is _DEFAULT_RUN_OWNED else {}
    try:
        _run_owned(cmd, timeout=remaining(max(1.0, float(acquire_timeout_s))), **lock_kwargs)
    except _ProbeFailure as exc:
        exc.result["stage"] = "lock_acquire"
        raise
    failed = False
    try:
        remaining(30)
        yield
        remaining(30)
    except BaseException:
        failed = True
        raise
    finally:
        try:
            _run_owned(["/bin/bash", str(lock_sh), "release", owner], timeout=15, **lock_kwargs)
        except _ProbeFailure:
            if not failed:
                raise
    remaining(30)


def reflect_pso_local(
    source: str,
    candidates: list[dict[str, Any]],
    *,
    function_name: str = "kernel_main",
    metal_std: str | None = None,
    fast_math: bool = True,
    defines: Sequence[str] | tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Run CPU-only pipeline reflection with explicit language standard and compile options."""
    payload: dict[str, Any] = {
        "mode": "reflect",
        "source": source,
        "function_name": function_name,
        "candidates": candidates,
        "fast_math": bool(fast_math),
    }
    if metal_std:
        payload["metal_std"] = str(metal_std).strip().lower()
    if defines:
        payload["defines"] = list(defines)
    return run_probe_local(payload)


def apply_verified_pso_reflection(
    air: Any,
    pso: dict[str, Any] | None,
    *,
    expected_metal_std: str | None = None,
    expected_fast_math: bool = True,
    expected_defines: Sequence[str] | tuple[str, ...] | list[str] = (),
    target_chip_family: str | None = None,
) -> str | None:
    """Validate PSO reflection options and device identity before merging with AIR static metrics."""
    if not isinstance(pso, dict):
        air.eligible_for_ranking = False
        air.limitations.append("PSO_REFLECTION_FAILED: reflection returned no response; mixed estimates withheld.")
        return "REFLECTION_FAILED"

    dev = pso.get("device") if isinstance(pso.get("device"), dict) else None
    actual_family: str | None = None
    if dev is not None:
        for fam in ("apple10", "apple9", "apple8", "apple7"):
            if dev.get(fam) is True:
                actual_family = fam
                break
        dev_name = str(dev.get("name") or "unknown")
        air.pso_reflection_device = f"{dev_name} ({actual_family})" if actual_family else dev_name

    rows = pso.get("results") or []
    if not pso.get("ok") or not isinstance(rows, list) or not rows or not isinstance(rows[0], dict) or not rows[0].get("ok"):
        err = (
            (rows[0].get("error") if isinstance(rows, list) and rows and isinstance(rows[0], dict) else None)
            or pso.get("compile_error")
            or pso.get("error")
            or "reflection failed"
        )
        air.eligible_for_ranking = False
        air.limitations.append(f"PSO_REFLECTION_FAILED: {err}; mixed static/reflected estimates withheld.")
        return f"REFLECTION_FAILED({err})"

    row0 = rows[0]
    ev_list = row0.get("evidence")
    if not isinstance(ev_list, list) or not ev_list or not isinstance(ev_list[0], dict):
        air.eligible_for_ranking = False
        air.limitations.append("PSO_REFLECTION_UNVERIFIED: reflection response omitted compile_options evidence; mixed estimates withheld.")
        return "REFLECTION_MISSING_COMPILE_OPTIONS"
    co = ev_list[0].get("compile_options")
    if not isinstance(co, dict):
        air.eligible_for_ranking = False
        air.limitations.append("PSO_REFLECTION_UNVERIFIED: reflection response omitted compile_options dict; mixed estimates withheld.")
        return "REFLECTION_MISSING_COMPILE_OPTIONS"

    ret_fast = co.get("fast_math")
    ret_std = co.get("metal_std")
    if not isinstance(ret_std, str) and type(co.get("language_version")) is int and co["language_version"] > 0:
        lv = int(co["language_version"])
        ret_std = f"metal{lv >> 16}.{lv & 0xFFFF}"
    ret_std_norm = ret_std.strip().lower() if isinstance(ret_std, str) and ret_std.strip() else None
    exp_std = expected_metal_std.strip().lower() if isinstance(expected_metal_std, str) and expected_metal_std.strip() else None
    has_defines = isinstance(co.get("defines"), list)
    ret_defs = [str(d) for d in co["defines"]] if has_defines else []
    if (
        type(ret_fast) is not bool
        or ret_fast != bool(expected_fast_math)
        or exp_std is None
        or ret_std_norm != exp_std
        or not has_defines
        or ret_defs != list(expected_defines)
    ):
        air.eligible_for_ranking = False
        air.limitations.append(
            f"PSO_COMPILE_OPTIONS_MISMATCH: reflected with std={ret_std_norm!r}, fast_math={ret_fast!r}, "
            f"defines={ret_defs if has_defines else None!r} vs AIR std={exp_std!r}, fast_math={bool(expected_fast_math)!r}, "
            f"defines={list(expected_defines)!r}; mixed estimates withheld."
        )
        return "COMPILE_OPTIONS_MISMATCH"

    if isinstance(target_chip_family, str) and target_chip_family.strip():
        req_fam = target_chip_family.strip().lower()
        if actual_family is None:
            air.eligible_for_ranking = False
            air.limitations.append(
                f"PSO_DEVICE_UNKNOWN: reflection device family unavailable for target family {req_fam}; mixed estimates withheld."
            )
            return "DEVICE_UNKNOWN"
        if actual_family.lower() != req_fam:
            air.eligible_for_ranking = False
            air.limitations.append(
                f"PSO_DEVICE_MISMATCH: reflected locally on {air.pso_reflection_device} vs requested target family "
                f"{target_chip_family}; mixed static/reflected estimates withheld."
            )
            return f"DEVICE_MISMATCH({actual_family}!={req_fam})"

    raw_max_t = row0.get("pso_max_threads_per_tg", row0.get("max_total_threads_per_threadgroup"))
    raw_tg_b = row0.get("pso_static_tg_bytes", row0.get("static_threadgroup_memory_length"))
    if type(raw_max_t) is not int or raw_max_t <= 0 or type(raw_tg_b) is not int or raw_tg_b < 0:
        air.eligible_for_ranking = False
        air.limitations.append("PSO_REFLECTION_FAILED: reflection response missing valid integer threadgroup limits; mixed estimates withheld.")
        return "REFLECTION_INCOMPLETE"
    air.pso_max_threads_per_tg = raw_max_t
    air.pso_static_tg_bytes = raw_tg_b
    return None


def _local_lock_supports_run(lock_sh: Path = DEFAULT_LOCK_SH) -> bool:
    if os.environ.get("INKLING_GPU_LOCK_HELD"):
        return False
    try:
        if not lock_sh.is_file():
            return False
        key = str(lock_sh)
        sig = _path_stat_sig(lock_sh)
        if sig is not None and key in _LOCK_SUPPORTS_RUN_CACHE:
            cached_sig, supports = _LOCK_SUPPORTS_RUN_CACHE[key]
            if cached_sig == sig:
                return supports
        text = lock_sh.read_text(encoding="utf-8")
        supports = "run)" in text and "--max-min" in text
        if sig is not None:
            _LOCK_SUPPORTS_RUN_CACHE[key] = (sig, supports)
        return supports
    except OSError:
        return False


_DEFAULT_LOCAL_GPU_LOCK_IS_FREE = local_gpu_lock_is_free


_LAST_OWNED_GPU_PROBE_END: dict[str | None, float] = {}  # By host; None is this Mac.


def settled_worker_status(inspect: Callable[[], dict[str, Any]], host: str | None = None) -> dict[str, Any]:
    """Inspect a worker, and wait up to 3 s for the GPU load that our own last probe left in the reading."""
    status = inspect()
    if time.monotonic() - _LAST_OWNED_GPU_PROBE_END.get(host, -math.inf) >= 3.0:
        return status
    for _ in range(8):
        if (not status.get("gpu_busy") or not status.get("lock_free")
                or status.get("quiet_marker") or status.get("active_workloads")):
            break
        time.sleep(0.35)
        status = inspect()
    return status


def run_probe_local(
    payload: dict[str, Any],
    *,
    require_free_lock: bool = True,
    max_lock_min: int = 5,
    timeout_s: float = 60,
    lock_sh: Path | None = None,
) -> dict[str, Any]:
    """Execute a probe with structured failures, FIFO lock `run`, and owned-process cancellation."""
    eff_lock_sh = _resolve_default_lock_sh() if lock_sh is None else lock_sh
    try:
        try:
            runner = build_local_runner_binary()
        except _ProbeFailure as exc:
            exc.result["runner_started"] = False
            raise
        if payload.get("mode") in ("reflect", "device_info"):
            return _local_result(runner, payload, 20)
        if require_free_lock and not os.environ.get("INKLING_GPU_LOCK_HELD"):
            if (
                local_gpu_lock_is_free is _DEFAULT_LOCAL_GPU_LOCK_IS_FREE
                and _run_owned is _DEFAULT_RUN_OWNED
            ):
                hyg = settled_worker_status(lambda: local_worker_hygiene(eff_lock_sh))
                if not hyg["lock_free"] or hyg["quiet_marker"] or hyg["active_workloads"] or hyg["gpu_busy"]:
                    return {
                        "ok": False,
                        "error_kind": "lock",
                        "skipped_busy_lock": True,
                        "lock_status": hyg["lock_status"],
                        "gpu_utilization_pct": hyg["gpu_utilization_pct"],
                        "active_workloads": hyg["active_workloads"],
                        "quiet_marker": hyg["quiet_marker"],
                    }
            else:
                is_free, status = local_gpu_lock_is_free(eff_lock_sh)
                if not is_free:
                    return {"ok": False, "error_kind": "lock", "skipped_busy_lock": True, "lock_status": status}
        eff_timeout = max(1.0, float(timeout_s))
        if _local_lock_supports_run(eff_lock_sh):
            owner = f"metal-xray-probe-{uuid.uuid4().hex}"
            prefix = ["/bin/bash", str(eff_lock_sh), "run", owner, "--max-min", str(int(max_lock_min)), "--"]
            lock_env = _gpu_lock_env() if _run_owned is _DEFAULT_RUN_OWNED else None
            try:
                result = _local_result(runner, payload, eff_timeout, command_prefix=prefix, env=lock_env)
            finally:
                _LAST_OWNED_GPU_PROBE_END[None] = time.monotonic()
            if not result.get("ok"):
                failure = _ProbeFailure(result.get("error_kind", "runner"), str(result.get("error", "Runner failed")))
                failure.result = result
                raise failure
            return result
        acq_timeout = 30.0 if require_free_lock else max(30.0, eff_timeout)
        with acquire_local_gpu_lock_if_needed("probe", max_min=max_lock_min, lock_sh=eff_lock_sh, acquire_timeout_s=acq_timeout):
            try:
                result = _local_result(runner, payload, eff_timeout)
            finally:
                _LAST_OWNED_GPU_PROBE_END[None] = time.monotonic()
            if not result.get("ok"):
                failure = _ProbeFailure(result.get("error_kind", "runner"), str(result.get("error", "Runner failed")))
                failure.result = result
                raise failure
            return result
    except _ProbeFailure as exc:
        return exc.result
    except KeyboardInterrupt:
        return {"ok": False, "error_kind": "interrupt", "error": "Probe interrupted"}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error_kind": "setup", "error": str(exc)}


def check_remote_worker_status(ssh_target: str, timeout_s: int = 4) -> dict[str, Any]:
    """Report reachability, full multi-line lock state, QUIET markers, hardware AGX GPU utilization, and unlocked GPU workloads."""
    # The remote login shell is zsh on current macOS, where `status` is a read-only
    # special parameter: `status=$(...)` aborts the whole probe with
    # "zsh:1: read-only variable: status". Run under bash and use a name no shell reserves.
    command = "/bin/bash -c " + shlex.quote(
        'echo CHIP=$(sysctl -n machdep.cpu.brand_string); echo MEM=$(sysctl -n hw.memsize); '
        'LOCK_SH="$HOME/experiments/sushi/scripts/gpu-lock.sh"; '
        'if [ ! -f "$LOCK_SH" ]; then '
        'for _cand in "$HOME"/experiments/sushi-*/scripts/gpu-lock.sh "$HOME"/experiments/*/scripts/gpu-lock.sh; do '
        'if [ -f "$_cand" ]; then LOCK_SH="$_cand"; break; fi; '
        'done; '
        'fi; '
        'if [ -f "$LOCK_SH" ]; then echo LOCK_SCRIPT=1; lock_state=$(/bin/bash "$LOCK_SH" status) || exit $?; '
        'lock_enc=${lock_state//\\\\/\\\\\\\\}; lock_enc=${lock_enc//$\'\\n\'/\\\\n}; '
        'printf "LOCK=%s\\n" "$lock_enc"; '
        'elif [ -d /tmp/sushi-gpu.lock.d ]; then echo "LOCK=held (/tmp/sushi-gpu.lock.d)"; '
        'else echo LOCK=no_lock_script; fi; '
        + _WORKLOAD_INSPECT_SH
    )
    try:
        _validate_ssh_target(ssh_target)
        p = _run_owned(["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout_s}",
                        ssh_target, command], timeout=timeout_s + 4)
        kv = dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line)
        lock = _decode_single_line(kv.get("LOCK", "unknown")).strip() or "unknown"
        first_line = lock.splitlines()[0].strip().lower()
        lock_free = first_line in ("free", "no_lock_script")
        quiet_marker = (kv["QUIET"].strip() or "present") if "QUIET" in kv else None
        workloads = (
            [ln.strip() for ln in _decode_single_line(kv["WORKLOADS"]).splitlines() if ln.strip()]
            if "WORKLOADS" in kv and kv["WORKLOADS"].strip() else []
        )
        gpu_util: int | None = None
        if "GPU_UTIL" in kv and kv["GPU_UTIL"].strip().isdigit():
            gpu_util = int(kv["GPU_UTIL"].strip())
        gpu_in_use_gib: float | None = None
        if "GPU_IN_USE" in kv and kv["GPU_IN_USE"].strip().isdigit():
            gpu_in_use_gib = round(int(kv["GPU_IN_USE"].strip()) / (1024**3), 2)
        gpu_busy = gpu_util is not None and gpu_util >= GPU_BUSY_UTIL_PCT
        load_1m: float | None = None
        if "LOAD1" in kv:
            try:
                load_1m = round(float(kv["LOAD1"].strip()), 2)
            except ValueError:
                pass
        ncpu: int | None = int(kv["NCPU"].strip()) if "NCPU" in kv and kv["NCPU"].strip().isdigit() else None
        cpu_busy = (
            load_1m is not None
            and load_1m >= max(CPU_BUSY_LOAD_MIN, CPU_BUSY_PER_CORE * (ncpu or 8))
        )
        return {
            "host": ssh_target,
            "reachable": True,
            "chip": kv.get("CHIP", "unknown"),
            "mem_gib": round(int(kv.get("MEM", "0")) / (1024**3), 1),
            "ncpu": ncpu,
            "load_1m": load_1m,
            "cpu_busy": cpu_busy,
            "lock_status": lock,
            "lock_free": lock_free,
            "lock_script": kv.get("LOCK_SCRIPT", "").strip() == "1",
            "quiet_marker": quiet_marker,
            "active_workloads": workloads,
            "gpu_utilization_pct": gpu_util,
            "gpu_in_use_gib": gpu_in_use_gib,
            "gpu_busy": gpu_busy,
            "contended": (not lock_free) or bool(quiet_marker) or bool(workloads) or gpu_busy or cpu_busy,
        }
    except (_ProbeFailure, ValueError) as exc:
        result = exc.result if isinstance(exc, _ProbeFailure) else {"error": str(exc)}
        return {**result, "host": ssh_target, "reachable": False, "lock_free": False}


_REMOTE_CLEANUP = r"""
cleanup() {
    rc=$?
    trap - EXIT HUP INT TERM
    if [ -n "$child" ]; then kill -TERM -- "-$child" 2>/dev/null || true; kill -KILL -- "-$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi
    if [ -n "$watchdog" ]; then
        kill -TERM -- "-$watchdog" 2>/dev/null || true
        kill -TERM "$watchdog" 2>/dev/null || true
        wait "$watchdog" 2>/dev/null || true
    fi
    if [ "$owned" = 1 ]; then
        /usr/bin/perl -MPOSIX -e 'setsid() >= 0 or die $!; alarm 5; exec @ARGV' /bin/bash "$LOCK_SH" release "$owner" >/dev/null 2>&1 &
        release=$!
        if wait "$release" 2>/dev/null; then release_rc=0; else release_rc=$?; fi
        kill -KILL -- "-$release" 2>/dev/null || true
        if [ "$release_rc" != 0 ]; then
            echo "Remote owned lock release failed (exit $release_rc)" >&2
            if [ "$rc" = 0 ]; then rc=123; fi
        fi
    fi
    if [ -n "$stage" ]; then rm -rf -- "$stage"; fi
    exit "$rc"
}
"""


_REMOTE_VERIFY_CACHE = r"""
if [ ! -f "$cache/runner.sha256" ] || [ ! -x "$cache/metal_runner" ] || ! cmp -s "$cache/provenance" "$stage/provenance"; then
    echo 'Runner cache compilation receipt mismatch' >&2; exit 126
fi
expected_hash=$(cat "$cache/runner.sha256")
cp "$cache/metal_runner" "$stage/run"
runner_hash=$(/usr/bin/shasum -a 256 "$stage/run"); runner_hash=${runner_hash%% *}
if [ "$runner_hash" != "$expected_hash" ]; then echo 'Runner cache executable hash mismatch' >&2; exit 126; fi
binary="$stage/run"
"""


def run_probe_on_remote_mac(
    ssh_target: str,
    payload: dict[str, Any],
    *,
    require_free_lock: bool = True,
    remote_dir: str = "/tmp/metal_xray_worker",
    lock_max_min: int = 2,
    timeout_s: int = 75,
) -> dict[str, Any]:
    """Use private staging, atomic cache publication, and a remote deadline.

    A GPU probe runs under the box's own `gpu-lock.sh run`, so a training or eval job
    queues ahead of it (FIFO), the lock is released on any exit, and the holder is
    recorded for the coordinator. Compile-only modes never take the lock: builds,
    conversions and tests are explicitly allowed beside it.
    """
    try:
        _validate_ssh_target(ssh_target)
    except _ProbeFailure as exc:
        return exc.result
    gpu = payload.get("mode", "sweep") not in ("reflect", "device_info")
    if gpu and require_free_lock:
        status = settled_worker_status(lambda: check_remote_worker_status(ssh_target), ssh_target)
        if not status.get("reachable"):
            return {"ok": False, **status}
        if not status.get("lock_free") or status.get("contended"):
            return {"ok": False, "error_kind": "lock", "skipped_busy_lock": True,
                    "lock_status": status.get("lock_status"),
                    "gpu_utilization_pct": status.get("gpu_utilization_pct"),
                    "active_workloads": status.get("active_workloads"),
                    "quiet_marker": status.get("quiet_marker")}
    try:
        source_bytes = RUNNER_SRC.read_bytes()
        source = base64.b64encode(source_bytes).decode("ascii")
        owner = "metal-xray-" + uuid.uuid4().hex
        watchdog = max(10, int(timeout_s) - 5)
        run_lock = (
            '/usr/bin/perl -MPOSIX -e \'setsid() >= 0 or die $!; exec @ARGV\' /bin/bash "$LOCK_SH" run "$owner"'
            + (f" --max-min {int(lock_max_min)}" if lock_max_min else "")
            + ' -- "$binary" <&3'
        )
        settle_def = _sanitized_lock_int_env("GPU_LOCK_SETTLE_MAX_S", "0")
        poll_def = _sanitized_lock_int_env("GPU_LOCK_POLL_S", "1")
        script = f"""
# {OWNED_PROCESS_MARKER}
set -eu
umask 077
stage=''
child=''
watchdog=''
owned=0
owner={shlex.quote(owner)}
export GPU_LOCK_SETTLE_MAX_S="${{GPU_LOCK_SETTLE_MAX_S:-{settle_def}}}" GPU_LOCK_POLL_S="${{GPU_LOCK_POLL_S:-{poll_def}}}"
LOCK_SH="$HOME/experiments/sushi/scripts/gpu-lock.sh"
if [ ! -f "$LOCK_SH" ]; then
    for _cand in "$HOME"/experiments/sushi-*/scripts/gpu-lock.sh "$HOME"/experiments/*/scripts/gpu-lock.sh; do
        if [ -f "$_cand" ]; then LOCK_SH="$_cand"; break; fi
    done
fi
{_REMOTE_CLEANUP}
trap cleanup EXIT
trap 'exit 124' HUP INT TERM
/usr/bin/perl -MPOSIX -e 'setsid() >= 0 or die $!; exec @ARGV' /bin/bash -c 'sleep {watchdog}; kill -TERM "$1"' watchdog $$ &
watchdog=$!
WORK_DIR={shlex.quote(remote_dir)}
if [ -L "$WORK_DIR" ] || {{ [ -e "$WORK_DIR" ] && [ ! -O "$WORK_DIR" ]; }}; then
    WORK_DIR="${{WORK_DIR}}_$(id -u)"
fi
mkdir -p "$WORK_DIR"
# The fallback name is predictable too: only a real directory this user owns may hold
# cached runner binaries, and nobody else may write into it.
if [ -L "$WORK_DIR" ] || [ ! -d "$WORK_DIR" ] || [ ! -O "$WORK_DIR" ]; then
    echo "metal-xray: refusing unsafe work directory $WORK_DIR" >&2
    exit 1
fi
chmod 700 "$WORK_DIR"
stage=$(mktemp -d "$WORK_DIR/.stage.XXXXXXXX")
printf %s {shlex.quote(source)} | /usr/bin/base64 -D > "$stage/metal_runner.mm"
runner_src_hash=$(/usr/bin/shasum -a 256 "$stage/metal_runner.mm"); runner_src_hash=${{runner_src_hash%% *}}
compiler=$(/usr/bin/xcrun --find clang++)
sdk=$(/usr/bin/xcrun --show-sdk-path)
compiler_stat=$(/usr/bin/stat -f '%d:%i:%z:%m:%c' "$compiler" 2>/dev/null || true)
compiler_hash=''
compiler_cache_file="$WORK_DIR/.compiler_sha256"
if [ -n "$compiler_stat" ] && [ -f "$compiler_cache_file" ]; then
    cached_line=$(cat "$compiler_cache_file" 2>/dev/null || true)
    if [ "${{cached_line%% *}}" = "$compiler_stat" ]; then
        compiler_hash=${{cached_line#* }}
    fi
fi
if [ -z "$compiler_hash" ]; then
    compiler_hash=$(/usr/bin/shasum -a 256 "$compiler"); compiler_hash=${{compiler_hash%% *}}
    if [ -n "$compiler_stat" ] && [ -n "$compiler_hash" ]; then
        printf '%s %s\\n' "$compiler_stat" "$compiler_hash" > "$stage/compiler_sha256"
        mv -f "$stage/compiler_sha256" "$compiler_cache_file" 2>/dev/null || true
    fi
fi
sdk_build=$(/usr/bin/xcrun --show-sdk-build-version)
[ -n "$sdk_build" ] || {{ echo 'SDK build identity unavailable' >&2; exit 125; }}
compiler_ver=$("$compiler" --version)
sdk_ver=$(/usr/bin/xcrun --show-sdk-version)
{{ cat "$stage/metal_runner.mm"; printf '\\0%s\\0' "$compiler" "$compiler_hash" "$sdk" "$sdk_build" {shlex.quote(' '.join(_COMPILE_FLAGS))}; printf '%s\\n' "$compiler_ver"; printf '%s\\n' "$sdk_ver"; }} > "$stage/provenance"
fingerprint=$(/usr/bin/shasum -a 256 "$stage/provenance")
fingerprint=${{fingerprint%% *}}
cache="$WORK_DIR/metal_runner-$fingerprint"
if [ ! -e "$cache" ]; then
    mkdir "$stage/publication"
    /usr/bin/perl -MPOSIX -e 'setsid() >= 0 or die $!; exec @ARGV' "$compiler" {shlex.join(_COMPILE_FLAGS)} -isysroot "$sdk" "$stage/metal_runner.mm" -o "$stage/publication/metal_runner" &
    child=$!; wait "$child"; child=''
    runner_hash=$(/usr/bin/shasum -a 256 "$stage/publication/metal_runner"); runner_hash=${{runner_hash%% *}}
    printf '%s\\n' "$runner_hash" > "$stage/publication/runner.sha256"
    cp "$stage/provenance" "$stage/publication/provenance"
    /usr/bin/perl -e 'rename($ARGV[0], $ARGV[1]) or exit 1' "$stage/publication" "$cache" || [ -d "$cache" ]
fi
{_REMOTE_VERIFY_CACHE}
printf 'XRAY_FINGERPRINT=%s\\n' "$fingerprint" >&2
printf 'XRAY_RUNNER=%s\\n' "$runner_hash" >&2
printf 'XRAY_RUNNER_SOURCE_SHA256=%s\\n' "$runner_src_hash" >&2
printf 'XRAY_COMPILER=%s\\n' "$compiler" >&2
printf 'XRAY_COMPILER_SHA256=%s\\n' "$compiler_hash" >&2
printf '%s\\n' "$compiler_ver" | /usr/bin/sed 's/^/XRAY_COMPILER_VERSION=/' >&2
printf 'XRAY_SDK=%s\\n' "$sdk" >&2
printf 'XRAY_SDK_BUILD=%s\\n' "$sdk_build" >&2
printf '%s\\n' "$sdk_ver" | /usr/bin/sed 's/^/XRAY_SDK_VERSION=/' >&2
if [ {1 if gpu else 0} = 1 ] && [ -f "$LOCK_SH" ] && grep -q -- '--max-min' "$LOCK_SH" && grep -q 'run)' "$LOCK_SH"; then
    exec 3<&0
    {run_lock} &
    child=$!; wait "$child"; child=''
else
if [ {1 if gpu else 0} = 1 ] && [ -f "$LOCK_SH" ]; then
    if grep -q -- '--max-min' "$LOCK_SH" && grep -q -- '--pid' "$LOCK_SH"; then
        /usr/bin/perl -MPOSIX -e 'setsid() >= 0 or die $!; exec @ARGV' /bin/bash "$LOCK_SH" acquire "$owner" --pid $$ --max-min 2 >&2 &
    else
        /usr/bin/perl -MPOSIX -e 'setsid() >= 0 or die $!; exec @ARGV' /bin/bash "$LOCK_SH" acquire "$owner" >&2 &
    fi
    child=$!; wait "$child" || exit $?; child=''
    owned=1
fi
exec 3<&0
/usr/bin/perl -MPOSIX -e 'setsid() >= 0 or die $!; exec @ARGV' "$binary" <&3 &
child=$!; wait "$child"; child=''
fi
"""
        command = ["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
                   ssh_target, "/bin/bash -c " + shlex.quote(script)]
        try:
            proc = _run_owned(command, input=json.dumps(payload), timeout=timeout_s)
        finally:
            if gpu:
                _LAST_OWNED_GPU_PROBE_END[ssh_target] = time.monotonic()
        result = _decode_probe(proc)
        fields = {}
        for line in proc.stderr.splitlines():
            if line.startswith("XRAY_") and "=" in line:
                key, value = line.split("=", 1)
                fields[key] = fields.get(key, "") + value + "\n"
        remote_runner_sha = fields.get("XRAY_RUNNER", "").split(" ", 1)[0].strip()
        remote_src_sha = fields.get("XRAY_RUNNER_SOURCE_SHA256", "").strip()
        result["provenance"] = {
            "runner_sha256": remote_runner_sha,
            "runner_source_sha256": remote_src_sha,
            "compiler": fields.get("XRAY_COMPILER", "") + fields.get("XRAY_COMPILER_VERSION", ""),
            "sdk": fields.get("XRAY_SDK", "") + fields.get("XRAY_SDK_VERSION", ""),
            "compiler_sha256": fields.get("XRAY_COMPILER_SHA256", "").strip(),
            "sdk_build": fields.get("XRAY_SDK_BUILD", "").strip(),
            "fingerprint": fields.get("XRAY_FINGERPRINT", "").strip(),
        }
        return result
    except _ProbeFailure as exc:
        if exc.result.get("returncode") == 124:
            exc.result["error_kind"] = "timeout"
        elif exc.result.get("returncode") == 126:
            exc.result["error_kind"] = "cache_integrity"
        elif exc.result.get("returncode") == 123:
            exc.result["error_kind"] = "cleanup"
        if exc.result["error_kind"] == "exit" and "XRAY_RUNNER=" not in exc.result["error"]:
            exc.result["runner_started"] = False  # the script ended before that line
        return exc.result
    except KeyboardInterrupt:
        return {"ok": False, "error_kind": "interrupt", "error": "Probe interrupted"}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error_kind": "setup", "error": str(exc)}


def _needs_specialization_preprocessing(source: str) -> bool:
    # Translation-phase splicing can change both comments and directive tokens.
    return bool(re.search(r"\\\r?\n|\?\?[=/]", source) or re.search(
        r"(?m)^\s*(?:#|%:)", mask_noncode(source),
    ))


def _prepare_specialization_source(source: str, metal_std: str | None) -> str:
    if not _needs_specialization_preprocessing(source):
        return source
    standard = air_analyzer._detect_metal_std(source, metal_std)
    preprocessed, error = air_analyzer._run_single_local_preprocess(source, standard)
    if preprocessed is None or error:
        raise ValueError(
            "Conditional/macro function constant specialization requires a matching local Metal "
            f"preprocessor/toolchain ({standard}): {error or 'no compiler output'}"
        )
    if re.search(r"(?m)^\s*(?:#|%:|\?\?=)\s*(?!pragma\b)[A-Za-z_]", mask_noncode(preprocessed)):
        raise ValueError("Function constant preprocessing left unexpanded directives")
    return preprocessed


def specialize_msl_function_constants(
    source_template: str, constants: list[dict[str, Any]], *, metal_std: str | None = None,
) -> str:
    """Specialize active scalar declarations, preprocessing macros with Metal."""
    return _specialize_active_constants(_prepare_specialization_source(source_template, metal_std), constants)


def _specialize_active_constants(source: str, constants: list[dict[str, Any]]) -> str:
    pattern = re.compile(
        r"\b(?:static\s+)?constant\s+(?:const\s+)?"
        r"((?:(?:unsigned|signed|short|long)\s+)*[A-Za-z_][A-Za-z0-9_:<>]*)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*"
        r"\[\[\s*function_constant\s*\(\s*\(*\s*(0[xX][0-9a-fA-F]+|\d+)[uUlL]*\s*\)*\s*\)\s*\]\]\s*(?:=[^;]*)?;"
    )
    tokens = mask_noncode(source)
    declarations = {}
    for match in pattern.finditer(tokens):
        dtype, name, raw_index = match.groups()
        idx_val = air_analyzer._parse_fc_index_literal(raw_index)
        if idx_val in declarations or any(m.group(2) == name for m in declarations.values()):
            raise ValueError("Duplicate function constant declaration")
        declarations[idx_val] = match
    replacements = {}
    names = set()
    for constant in constants:
        index = constant.get("index")
        if type(index) is not int or index not in declarations or index in replacements:
            raise ValueError("Unknown or duplicate function constant index")
        declaration = declarations[index]
        raw_dtype, name = declaration.group(1, 2)
        dtype = " ".join(raw_dtype.split())
        if dtype.startswith("metal::"):
            dtype_lookup = dtype[len("metal::"):]
        else:
            dtype_lookup = dtype
        req_type = constant.get("type")
        req_type_norm = " ".join(req_type.split()) if isinstance(req_type, str) else None
        if constant.get("name") != name or req_type_norm != dtype or "value" not in constant:
            raise ValueError(f"Function constant {index} name/type/value does not match declaration")
        value = constant["value"]
        if dtype_lookup == "bool":
            if type(value) is not bool:
                raise ValueError(f"{name} requires a boolean")
            literal = "true" if value else "false"
        elif dtype_lookup in air_analyzer._FC_INT_LIMITS:
            lo, hi, suffix = air_analyzer._FC_INT_LIMITS[dtype_lookup]
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{name} is outside {dtype} range")
            literal = str(value) + suffix
        elif dtype_lookup in ("float", "half", "bfloat"):
            if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > (65504 if dtype_lookup == "half" else 3.4028234663852886e38):
                raise ValueError(f"{name} requires a finite representable {dtype}")
            literal = repr(float(value)) + "f"
        else:
            raise ValueError(f"Unsupported function constant type: {dtype}")
        replacements[index] = f"constant constexpr {dtype} {name} = {literal};"
        names.add(name)
    edits = [(match.start(), match.end(), replacements[index])
             for index, match in declarations.items() if index in replacements]
    declared_names = {m.group(2) for m in declarations.values()}
    for match in re.finditer(r"\bis_function_constant_defined\s*\(\s*(\w+)\s*\)", tokens):
        name = match.group(1)
        if name not in declared_names:
            raise ValueError(f"Unknown function constant in defined check: {name}")
        edits.append((match.start(), match.end(), "true" if name in names else "false"))
    # Offset-preserving lexical masks let us edit code without touching literals
    # or comments, including declarations/checks quoted inside raw strings.
    pieces = []
    end = 0
    for start, stop, replacement in sorted(edits):
        if start < end:
            continue  # A replaced declaration already contains this check.
        pieces.extend((source[end:start], replacement))
        end = stop
    pieces.append(source[end:])
    return "".join(pieces)


def _strict_dispatch(dispatch: dict[str, Any], env: dict[str, Any]) -> tuple[list[int], list[int]]:
    if set(dispatch) - {"threads", "grid"}:
        raise ValueError("Unsupported dispatch metadata")
    result = []
    for field in ("threads", "grid"):
        dimensions = dispatch.get(field)
        if not isinstance(dimensions, (list, tuple)) or not 1 <= len(dimensions) <= 3:
            raise ValueError(f"{field} must contain one to three dimensions")
        values = [eval_grid_dim_strict(value, env, allow_zero=field == "grid") for value in dimensions]
        result.append(values + [1] * (3 - len(values)))
    return result[0], result[1]


def rank_specializations_analytical(
    source_template: str,
    candidates: list[dict[str, Any]],
    workloads: list[dict[str, int]],
    target_chips: list[str | ChipProfile],
    *,
    family: str = "",
    function_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Rank compiler-backed legal specializations; never rank source fallback."""
    chips = [resolve_chip_profile(c) if isinstance(c, str) else c for c in target_chips]
    prepared = {}
    winners = {}
    for chip in chips:
        if chip.metal_std not in prepared:
            toolchain = None
            sources = []
            errors = []
            try:
                if _needs_specialization_preprocessing(source_template):
                    # Preprocessing below runs the live compiler; compare against the live identity.
                    toolchain = air_analyzer._toolchain_identity(refresh=True)
                active_source = _prepare_specialization_source(source_template, chip.metal_std)
            except ValueError as exc:
                sources = [""] * len(candidates)
                errors = [str(exc)] * len(candidates)
            else:
                for candidate in candidates:
                    try:
                        sources.append(_specialize_active_constants(active_source, candidate.get("constants", [])))
                        errors.append(None)
                    except ValueError as exc:
                        sources.append("")
                        errors.append(str(exc))
            prepared[chip.metal_std] = sources, errors, toolchain
        sources, errors, toolchain = prepared[chip.metal_std]
        valid_sources = [src for src, error in zip(sources, errors) if error is None]
        # A preexpanded SDK/header body cannot be moved to another toolchain.
        compiled = iter(compile_msl_batch_to_air(
            [(src, chip.metal_std) for src in valid_sources], allow_remote=toolchain is None,
        ))
        scored = []
        rejected = []
        for candidate, source, error in zip(candidates, sources, errors):
            label = candidate.get("label")
            if error:
                rejected.append({"label": label, "reason": error})
                continue
            ir, backend, compiler_error = next(compiled)
            if not ir or "fallback" in backend.lower() or compiler_error:
                rejected.append({"label": label, "reason": compiler_error or "Compiler-backed AIR unavailable"})
                continue
            if toolchain is not None:
                provenance = getattr(backend, "provenance", {})
                if (not toolchain.get("compiler_path") or not toolchain.get("compiler_version")
                        or provenance.get("host") != "local" or provenance.get("toolchain") != toolchain
                        or provenance.get("effective_metal_std") != chip.metal_std):
                    rejected.append({"label": label, "reason": "Specialization preprocessing and AIR toolchain mismatch"})
                    continue
            try:
                if not workloads:
                    raise ValueError("Explicit workloads required")
                dispatch = {"threads": candidate.get("threads"), "grid": candidate.get("grid")}
                for workload in workloads:
                    threads, grid = _strict_dispatch(dispatch, workload)
                    if math.prod(threads) > chip.max_threads_per_tg or not all(grid):
                        raise ValueError("Unsupported or illegal dispatch")
                air = parse_air_llvm_ir(ir, function_name=candidate.get("function_name") or function_name,
                                       backend_tag=backend, metal_std=chip.metal_std, original_msl=source)
                if air.static_tg_bytes > int(chip.max_tg_mem_kb * 1024):
                    raise ValueError("Static threadgroup memory exceeds device limit")
                estimate = evaluate_kernel_cost(air, dispatch, workloads, chip, family=family)
                if not estimate.eligible_for_ranking:
                    raise ValueError("Analytical estimate is not eligible for ranking")
            except ValueError as exc:
                rejected.append({"label": label, "reason": str(exc)})
                continue
            scored.append({"label": label, "constants": candidate.get("constants", []),
                           "threads": candidate["threads"], "grid": candidate["grid"],
                           "geomean_est_us": estimate.geomean_est_us,
                           "primary_bottleneck": estimate.primary_bottleneck,
                           "static_tg_bytes": air.static_tg_bytes,
                           "est_live_regs_32b": air.est_live_regs_32b, "flags": estimate.bottleneck_flags})
        scored.sort(key=lambda row: row["geomean_est_us"])
        winners[chip.chip_id] = {
            "chip": chip.display_name, "best": scored[0] if scored else None,
            "worst": scored[-1] if scored else None,
            "predicted_gain_over_worst": round(scored[-1]["geomean_est_us"] / max(1e-3, scored[0]["geomean_est_us"]), 3) if len(scored) >= 2 else None,
            "ranked": scored, "rejected": rejected,
        }
    return winners
