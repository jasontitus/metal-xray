"""Lock-aware Multi-Host Metal Probe, PSO Reflector, and Function-Constant Specialization Autotuner.

Supports:
  1. CPU-only `reflect_pso_local(...)` on any Mac with ZERO GPU queue execution,
     extracting exact AGX backend register-limited `maxTotalThreadsPerThreadgroup`,
     `staticThreadgroupMemoryLength`, and `MTLCounterSet` names.
  2. Lock-aware live ABBA GPU benchmarking across ALL Apple Silicon hosts:
       - `local` (acquiring `gpu-lock.sh` when free)
       - `m4-mini.local` (M4 Pro 24 GB, acquiring remote `gpu-lock.sh` when free)
       - `mac-studio.local` (M1 Ultra 128 GB, acquiring remote `gpu-lock.sh` when free)
       - `m1-mini.local` (M1 Mini 8 GB contention-free `Apple7` worker)
  3. Analytical per-chip specialization ranking with proper `[[function_constant]]` +
     `is_function_constant_defined` folding and hardware thread/SMEM legality checks.
"""
from __future__ import annotations

from contextlib import contextmanager
import base64
import hashlib
import math
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import signal
import tempfile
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
    cand = Path.home() / "experiments" / "sushi" / "scripts" / "gpu-lock.sh"
    try:
        if cand.is_file():
            return cand
    except OSError:
        pass
    return cand


DEFAULT_LOCK_SH = _resolve_default_lock_sh()


class _ProbeFailure(RuntimeError):
    def __init__(self, kind: str, message: str, **details: Any):
        super().__init__(message)
        self.result = {"ok": False, "error_kind": kind, "error": message, **details}


def _run_owned(command: list[str], *, input: str | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    """Run only our process group; cancellation never targets another worker."""
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=True)
    except OSError as exc:
        raise _ProbeFailure("spawn", str(exc)) from exc
    try:
        stdout, stderr = proc.communicate(input, timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.communicate(timeout=1)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass
        # The leader can exit before its children.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        kind = "interrupt" if isinstance(exc, KeyboardInterrupt) else "timeout"
        raise _ProbeFailure(kind, f"Owned command {kind}", timeout_s=timeout) from exc
    if proc.returncode:
        raise _ProbeFailure("exit", (stderr or stdout or "Command failed").strip(),
                            returncode=proc.returncode)
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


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


def build_local_runner_binary(out_bin: Path | None = None) -> Path:
    """Publish an immutable source/compiler/SDK-addressed runner atomically."""
    source = RUNNER_SRC.read_bytes()
    compiler = _run_owned(["/usr/bin/xcrun", "--find", "clang++"], timeout=10).stdout.strip()
    sdk = _run_owned(["/usr/bin/xcrun", "--show-sdk-path"], timeout=10).stdout.strip()
    version = _run_owned([compiler, "--version"], timeout=10).stdout
    sdk_version = _run_owned(["/usr/bin/xcrun", "--show-sdk-version"], timeout=10).stdout
    sdk_build = _run_owned(["/usr/bin/xcrun", "--show-sdk-build-version"], timeout=10).stdout.strip()
    if not sdk_build:
        raise _ProbeFailure("setup", "SDK build identity unavailable")
    provenance = {"compiler": compiler + "\n" + version, "sdk": sdk + "\n" + sdk_version,
                  "compiler_sha256": _file_sha256(Path(compiler)), "sdk_build": sdk_build,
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


def _local_result(runner: Path, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    receipt = _verified_runner_receipt(runner)
    result = _decode_probe(_run_owned([str(runner)], input=json.dumps(payload), timeout=timeout))
    if _verified_runner_receipt(runner) != receipt:
        raise _ProbeFailure("cache_integrity", "Runner receipt changed during execution")
    result["provenance"] = receipt
    return result


def local_gpu_lock_is_free(lock_sh: Path = DEFAULT_LOCK_SH) -> tuple[bool, str]:
    """Do not treat a broken lock script as an available GPU."""
    try:
        if not lock_sh.is_file():
            return True, "no_lock_script"
        p = _run_owned(["/bin/bash", str(lock_sh), "status"], timeout=5)
        status = p.stdout.strip().splitlines()
        return bool(status and status[0].lower() == "free"), status[0] if status else "empty_lock_status"
    except (OSError, _ProbeFailure) as exc:
        if isinstance(exc, _ProbeFailure) and exc.result.get("error_kind") == "interrupt":
            raise KeyboardInterrupt from exc
        return False, str(exc)


@contextmanager
def acquire_local_gpu_lock_if_needed(label: str = "xray", max_min: int = 5,
                                    lock_sh: Path = DEFAULT_LOCK_SH, *, deadline: float | None = None):
    """Release only an acquired lock; preserve an execution failure."""
    def remaining(limit):
        if deadline is None:
            return limit
        seconds = deadline - time.monotonic()
        if not math.isfinite(seconds) or seconds <= 0:
            raise TimeoutError("GPU lock operation deadline exceeded")
        return min(limit, seconds)

    remaining(30)
    try:
        has_lock = lock_sh.is_file()
    except OSError as exc:
        raise _ProbeFailure("lock", str(exc)) from exc
    if os.environ.get("INKLING_GPU_LOCK_HELD") or not has_lock:
        yield
        remaining(30)
        return
    owner = f"metal-xray-{label}-{uuid.uuid4().hex}"
    text = lock_sh.read_text(encoding="utf-8")
    cmd = ["/bin/bash", str(lock_sh), "acquire", owner]
    if "--pid" in text and "--max-min" in text:
        cmd.extend(["--pid", str(os.getpid()), "--max-min", str(max_min)])
    try:
        _run_owned(cmd, timeout=remaining(30))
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
            _run_owned(["/bin/bash", str(lock_sh), "release", owner], timeout=15)
        except _ProbeFailure:
            if not failed:
                raise
    remaining(30)


def reflect_pso_local(
    source: str,
    candidates: list[dict[str, Any]],
    *,
    function_name: str = "kernel_main",
) -> dict[str, Any]:
    """Run CPU-only pipeline reflection through the structured runner path."""
    return run_probe_local({"mode": "reflect", "source": source,
                            "function_name": function_name, "candidates": candidates})


def run_probe_local(
    payload: dict[str, Any],
    *,
    require_free_lock: bool = True,
    max_lock_min: int = 5,
) -> dict[str, Any]:
    """Execute a probe with structured failures and owned-process cancellation."""
    try:
        runner = build_local_runner_binary()
        if payload.get("mode") in ("reflect", "device_info"):
            return _local_result(runner, payload, 20)
        if require_free_lock and not os.environ.get("INKLING_GPU_LOCK_HELD"):
            is_free, status = local_gpu_lock_is_free()
            if not is_free:
                return {"ok": False, "error_kind": "lock", "skipped_busy_lock": True, "lock_status": status}
        with acquire_local_gpu_lock_if_needed("probe", max_min=max_lock_min):
            result = _local_result(runner, payload, 60)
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
    """Report reachability and lock failures without interpreting silence as free."""
    # The remote login shell is zsh on current macOS, where `status` is a read-only
    # special parameter: `status=$(...)` aborts the whole probe with
    # "zsh:1: read-only variable: status". Run under bash and use a name no shell reserves.
    command = "/bin/bash -c " + shlex.quote(
        'echo CHIP=$(sysctl -n machdep.cpu.brand_string); echo MEM=$(sysctl -n hw.memsize); '
        'LOCK_SH="$HOME/experiments/sushi/scripts/gpu-lock.sh"; '
        'if [ -f "$LOCK_SH" ]; then lock_state=$(/bin/bash "$LOCK_SH" status) || exit $?; '
        'echo "LOCK=$lock_state"; else echo LOCK=no_lock_script; fi'
    )
    try:
        _validate_ssh_target(ssh_target)
        p = _run_owned(["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout_s}",
                        ssh_target, command], timeout=timeout_s + 3)
        kv = dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line)
        lock = kv.get("LOCK", "unknown")
        return {"host": ssh_target, "reachable": True, "chip": kv.get("CHIP", "unknown"),
                "mem_gib": round(int(kv.get("MEM", "0")) / (1024**3), 1),
                "lock_status": lock, "lock_free": lock.lower() in ("free", "no_lock_script")}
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
        status = check_remote_worker_status(ssh_target)
        if not status.get("reachable"):
            return {"ok": False, **status}
        if not status.get("lock_free"):
            return {"ok": False, "error_kind": "lock", "skipped_busy_lock": True,
                    "lock_status": status.get("lock_status")}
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
        script = f"""
set -eu
umask 077
stage=''
child=''
watchdog=''
owned=0
owner={shlex.quote(owner)}
LOCK_SH="$HOME/experiments/sushi/scripts/gpu-lock.sh"
{_REMOTE_CLEANUP}
trap cleanup EXIT
trap 'exit 124' HUP INT TERM
/usr/bin/perl -MPOSIX -e 'setsid() >= 0 or die $!; exec @ARGV' /bin/bash -c 'sleep {watchdog}; kill -TERM "$1"' watchdog $$ &
watchdog=$!
mkdir -p {shlex.quote(remote_dir)}
stage=$(mktemp -d {shlex.quote(remote_dir + '/.stage.XXXXXXXX')})
printf %s {shlex.quote(source)} | /usr/bin/base64 -D > "$stage/metal_runner.mm"
compiler=$(/usr/bin/xcrun --find clang++)
sdk=$(/usr/bin/xcrun --show-sdk-path)
compiler_hash=$(/usr/bin/shasum -a 256 "$compiler"); compiler_hash=${{compiler_hash%% *}}
sdk_build=$(/usr/bin/xcrun --show-sdk-build-version)
[ -n "$sdk_build" ] || {{ echo 'SDK build identity unavailable' >&2; exit 125; }}
{{ cat "$stage/metal_runner.mm"; printf '\\0%s\\0' "$compiler" "$compiler_hash" "$sdk" "$sdk_build" {shlex.quote(' '.join(_COMPILE_FLAGS))}; "$compiler" --version; /usr/bin/xcrun --show-sdk-version; }} > "$stage/provenance"
fingerprint=$(/usr/bin/shasum -a 256 "$stage/provenance")
fingerprint=${{fingerprint%% *}}
cache={shlex.quote(remote_dir)}/metal_runner-$fingerprint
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
printf 'XRAY_COMPILER=%s\\n' "$compiler" >&2
printf 'XRAY_COMPILER_SHA256=%s\\n' "$compiler_hash" >&2
"$compiler" --version | /usr/bin/sed 's/^/XRAY_COMPILER_VERSION=/' >&2
printf 'XRAY_SDK=%s\\n' "$sdk" >&2
printf 'XRAY_SDK_BUILD=%s\\n' "$sdk_build" >&2
/usr/bin/xcrun --show-sdk-version | /usr/bin/sed 's/^/XRAY_SDK_VERSION=/' >&2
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
        proc = _run_owned(command, input=json.dumps(payload), timeout=timeout_s)
        result = _decode_probe(proc)
        fields = {}
        for line in proc.stderr.splitlines():
            if line.startswith("XRAY_") and "=" in line:
                key, value = line.split("=", 1)
                fields[key] = fields.get(key, "") + value + "\n"
        result["provenance"] = {
            "runner_sha256": fields.get("XRAY_RUNNER", "").split(" ", 1)[0].strip(),
            "runner_source_sha256": hashlib.sha256(source_bytes).hexdigest(),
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
    pattern = re.compile(r"\bconstant\s+(\w+)\s+(\w+)\s*\[\[\s*function_constant\s*\(\s*(\d+)\s*\)\s*\]\]\s*(?:=[^;]*)?;")
    tokens = mask_noncode(source)
    declarations = {}
    for match in pattern.finditer(tokens):
        dtype, name, index = match.groups()
        if int(index) in declarations or any(m.group(2) == name for m in declarations.values()):
            raise ValueError("Duplicate function constant declaration")
        declarations[int(index)] = match
    replacements = {}
    names = set()
    limits = {"char": (-128, 127), "uchar": (0, 255), "short": (-32768, 32767),
              "ushort": (0, 65535), "int": (-(2**31), 2**31-1), "uint": (0, 2**32-1),
              "long": (-(2**63), 2**63-1), "ulong": (0, 2**64-1)}
    for constant in constants:
        index = constant.get("index")
        if type(index) is not int or index not in declarations or index in replacements:
            raise ValueError("Unknown or duplicate function constant index")
        declaration = declarations[index]
        dtype, name = declaration.group(1, 2)
        if constant.get("name") != name or constant.get("type") != dtype or "value" not in constant:
            raise ValueError(f"Function constant {index} name/type/value does not match declaration")
        value = constant["value"]
        if dtype == "bool":
            if type(value) is not bool:
                raise ValueError(f"{name} requires a boolean")
            literal = "true" if value else "false"
        elif dtype in limits:
            lo, hi = limits[dtype]
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{name} is outside {dtype} range")
            suffix = {"uint": "u", "ulong": "ul", "long": "l"}.get(dtype, "")
            literal = str(value) + suffix
        elif dtype in ("float", "half"):
            if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > (65504 if dtype == "half" else 3.4028234663852886e38):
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
                    toolchain = air_analyzer._toolchain_identity()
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
