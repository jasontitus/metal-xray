"""Owned local HTTP engine sessions with explicit backend capture capabilities.

The OpenAI transport is shared; it is not proof of scheduling, cache, or
speculative-token semantics. These runs collect diagnostic captures, not wins.
"""
from __future__ import annotations

from contextlib import contextmanager
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import time
import threading
from urllib.parse import urlsplit

from .capture import (
    DEFAULT_BYTES, MAX_BUNDLE_BYTES, _command, _integer, _json, _object,
    _save, _sha, _text, build_capture_tools, capture_environment, validate_capture,
)

ENGINE_BACKENDS = {
    "mlx-serve": ("mlx",),
    "sushi": ("mlx", "sushi-cooler"),
    "omlx": ("mlx",),
    "mtpmlx": ("mlx",),
}
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def _seconds(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 3600:
        raise ValueError(name + " must be positive finite seconds, at most 3600")
    return value


@contextmanager
def owned_process(command, cwd, environment, output):
    """Reap only this session's process group, including on interrupt/timeout."""
    with (Path(output) / "stdout.log").open("xb") as stdout, (Path(output) / "stderr.log").open("xb") as stderr:
        os.chmod(stdout.name, 0o600)
        os.chmod(stderr.name, 0o600)
        process = subprocess.Popen(command, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            yield process
        finally:
            # A launcher may have exited while its children still own the socket.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            process.wait()


def wait_process(process, timeout):
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("owned capture workload exceeded its deadline") from exc


def _endpoint(raw):
    parsed = urlsplit(_text(raw, "base_url"))
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.port is None):
        raise ValueError("capture endpoint must be an explicit loopback HTTP port without credentials/query")
    _integer(parsed.port, "endpoint port", 1, 65535)
    prefix = parsed.path.rstrip("/")
    if prefix not in ("", "/v1"):
        raise ValueError("capture endpoint path must be empty or /v1")
    return parsed


def _port_free(endpoint):
    family = socket.AF_INET6 if endpoint.hostname == "::1" else socket.AF_INET
    address = "::1" if family == socket.AF_INET6 else "127.0.0.1"
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((address, endpoint.port))
        except OSError as exc:
            raise ValueError("capture endpoint is already occupied; existing servers are never adopted") from exc


def _owned_listener(endpoint, process):
    """Check the actual listener, not just that a health URL answers."""
    try:
        result = subprocess.run(["lsof", "-nP", "-a", "-iTCP:" + str(endpoint.port),
                                 "-sTCP:LISTEN", "-t"], capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("port listener probe timed out; refusing to infer ownership") from exc
    except OSError as exc:
        raise ValueError("port listener probe unavailable: " + str(exc)) from exc
    pids = result.stdout.split()
    if result.returncode not in (0, 1) or not pids:
        return False
    try:
        return all(os.getpgid(int(pid)) == process.pid for pid in pids)
    except (ValueError, ProcessLookupError):
        return False


class _HTTPStatusError(ValueError):
    def __init__(self, status, content):
        self.status = status
        self.content = content
        super().__init__("engine HTTP request failed with status " + str(status))


@contextmanager
def http_transport(endpoint, timeout):
    """Share one absolute socket deadline across JSON and streaming responses."""
    deadline = time.monotonic() + timeout
    connection = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=timeout)
    expired = threading.Event()
    watchdog = None
    try:
        connection.connect()
        transport = connection.sock

        def abort():
            expired.set()
            try:
                transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        watchdog = threading.Timer(max(0, deadline - time.monotonic()), abort)
        watchdog.daemon = True
        watchdog.start()
        yield connection
        if expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError("engine HTTP request exceeded its absolute deadline")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        if expired.is_set():
            raise TimeoutError("engine HTTP request exceeded its absolute deadline") from exc
        raise
    finally:
        if watchdog is not None:
            watchdog.cancel()
            watchdog.join()
        connection.close()


def _http(endpoint, method, suffix, body, timeout):
    with http_transport(endpoint, timeout) as connection:
        payload = None if body is None else json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        connection.request(method, (endpoint.path.rstrip("/") or "/v1") + suffix,
                           body=payload, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        content = response.read(MAX_RESPONSE_BYTES + 1)
        if len(content) > MAX_RESPONSE_BYTES:
            raise ValueError("engine response exceeds capture response budget")
        if response.status != 200:
            raise _HTTPStatusError(response.status, content)
        return _object(json.loads(content), "engine response")


def _completion(response, model):
    if response.get("model") != model:
        raise ValueError("response model differs from the declared model")
    usage = _object(response.get("usage"), "terminal usage")
    _integer(usage.get("prompt_tokens"), "prompt tokens", 0)
    _integer(usage.get("completion_tokens"), "committed completion tokens", 1)
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("capture requires one completed response choice")
    if choices[0].get("finish_reason") not in ("stop", "length", "tool_calls"):
        raise ValueError("missing or unsupported terminal finish reason")
    _object(choices[0].get("message"), "completed message")
    return usage


def _manifest(path):
    path = Path(path).resolve(strict=True)
    manifest = _object(_json(path), "engine capture manifest")
    if set(manifest) - {"version", "engine", "backend", "launch", "base_url", "model", "request", "warmup", "warmup_request", "expected_cached_tokens", "capture", "timeouts", "artifacts"}:
        raise ValueError("unknown engine capture manifest field")
    if type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("unsupported engine capture manifest version")
    engine = _text(manifest.get("engine"), "engine")
    backend = _text(manifest.get("backend"), "backend")
    if engine not in ENGINE_BACKENDS or backend not in ENGINE_BACKENDS[engine]:
        raise ValueError("unsupported engine/backend combination; Sushi Cooler is not MLX")
    launch = _object(manifest.get("launch"), "launch")
    if set(launch) - {"argv", "cwd", "env"}:
        raise ValueError("unknown launch field")
    cwd = path.parent / _text(launch.get("cwd", "."), "launch cwd")
    environment = _object(launch.get("env", {}), "launch environment")
    for key, value in environment.items():
        if (not isinstance(key, str) or not key or "=" in key or "\0" in key
                or key.startswith("METAL_XRAY_CAPTURE_") or not isinstance(value, str) or "\0" in value):
            raise ValueError("invalid or reserved launch environment entry")
    command, cwd, executable_hash = _command(launch.get("argv"), cwd,
                                            environment={**os.environ, **environment})
    endpoint = _endpoint(manifest.get("base_url"))
    model = _text(manifest.get("model"), "model")
    request = _object(manifest.get("request"), "request")
    if request.get("model") != model or request.get("stream", False) is not False:
        raise ValueError("capture requests must name the model and use non-streaming completion")
    if request.get("n", 1) != 1 or type(request.get("n", 1)) is not int:
        raise ValueError("capture requests require exactly one completion")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("capture request needs messages")
    _integer(request.get("max_tokens"), "max_tokens", 1, 4096)
    if "metal_xray_request_id" in request:
        raise ValueError("request identity is assigned by the coordinator")
    if "warmup_request" in manifest:
        warm = _object(manifest["warmup_request"], "warmup request")
        if warm.get("model") != model or warm.get("stream", False) is not False:
            raise ValueError("warmup request must use the same model without streaming")
        if type(warm.get("n", 1)) is not int or warm.get("n", 1) != 1:
            raise ValueError("warmup requests require exactly one completion")
        if not isinstance(warm.get("messages"), list) or not warm["messages"]:
            raise ValueError("warmup request needs messages")
        if "metal_xray_request_id" in warm:
            raise ValueError("warmup cannot carry a capture request identity")
    if "expected_cached_tokens" in manifest:
        _integer(manifest["expected_cached_tokens"], "expected cached tokens", 0)
    if manifest.get("warmup", True) not in (True, False) or type(manifest.get("warmup", True)) is not bool:
        raise ValueError("warmup must be boolean")
    capture = _object(manifest.get("capture", {}), "capture options")
    if set(capture) - {"match", "dispatches", "max_bytes", "checkpoints", "phase"}:
        raise ValueError("unknown capture option")
    _integer(capture.get("dispatches", 1), "dispatches", 1, 1024)
    _integer(capture.get("max_bytes", DEFAULT_BYTES), "max_bytes", 1, MAX_BUNDLE_BYTES)
    if not isinstance(capture.get("match", ""), str) or "\0" in capture.get("match", ""):
        raise ValueError("invalid capture match")
    if type(capture.get("checkpoints", False)) is not bool:
        raise ValueError("checkpoints must be boolean")
    if "phase" in capture and capture["phase"] not in ("prefill", "decode"):
        raise ValueError("capture phase must be prefill or decode")
    timeouts = _object(manifest.get("timeouts", {}), "timeouts")
    if set(timeouts) - {"ready", "request", "capture"}:
        raise ValueError("unknown timeout field")
    for key, default in (("ready", 120), ("request", 60), ("capture", 10)):
        _seconds(timeouts.get(key, default), key)
    artifacts = manifest.get("artifacts", [])
    if not isinstance(artifacts, list):
        raise ValueError("artifacts must be an array")
    frozen = []
    for artifact in artifacts:
        artifact = _object(artifact, "engine artifact")
        original = path.parent / _text(artifact.get("path"), "engine artifact path")
        resolved = original.resolve(strict=True)
        digest = _sha(resolved)
        if digest != artifact.get("sha256"):
            raise ValueError("declared engine artifact hash mismatch")
        frozen.append((original, resolved, digest))
    return manifest, command, cwd, executable_hash, endpoint, frozen


def ready_engine(process, endpoint, manifest, output):
    """Wait for the owned model and optional distinct warmup; never retry measured work."""
    timeouts = manifest.get("timeouts", {})
    deadline = time.monotonic() + timeouts.get("ready", 120)
    while True:
        if process.poll() is not None:
            raise ValueError("owned engine exited before readiness; see stderr.log")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("owned engine did not become ready")
        if _owned_listener(endpoint, process):
            try:
                models = _http(endpoint, "GET", "/models", None,
                               min(2, max(0.001, deadline - time.monotonic())))
                data = models.get("data", [])
                if isinstance(data, list) and any(isinstance(row, dict) and row.get("id") == manifest["model"] for row in data):
                    if manifest.get("warmup", True):
                        warm = dict(manifest.get("warmup_request", {
                            **manifest["request"],
                            "messages": [{"role": "user", "content": "Warmup only. Reply with one word."}],
                        }), max_tokens=1, stream=False)
                        _save(Path(output) / "warmup-request.json", warm)
                        response = _http(endpoint, "POST", "/chat/completions", warm,
                                         min(timeouts.get("request", 60), max(0.001, deadline - time.monotonic())))
                        _save(Path(output) / "warmup.json", response)
                        _completion(response, manifest["model"])
                    return
            except _HTTPStatusError as exc:
                if exc.status != 503:
                    raise
            except (OSError, http.client.HTTPException):
                pass
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))


def capture_engine(manifest_path, output) -> dict:
    """Capture one request in a new owned instrumented engine; never attach/adopt."""
    manifest, command, cwd, executable_hash, endpoint, frozen = _manifest(manifest_path)
    _port_free(endpoint)
    tools = build_capture_tools()
    output = Path(output).absolute()
    options = manifest.get("capture", {})
    arm = output / "armed"
    request_id = secrets.token_hex(16)
    environment = capture_environment(tools["runtime"], output / "capture", backend=manifest["backend"],
                                      arm_file=arm, request_id=request_id, **options)
    environment.update(manifest["launch"].get("env", {}))
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    _save(output / "manifest.json", manifest)
    report = {"ok": False, "engine": manifest["engine"], "backend": manifest["backend"],
              "command": command, "executable_sha256": executable_hash,
              "scope": "owned engine request capture; not served acceptance or a throughput benchmark",
              "accepted_optimization": False,
              "request_id": request_id,
              "limitations": ["Capture serializes the selected encoder and copies allocations.",
                              "A pipeline selector does not independently establish prefill/decode phase.",
                              "Declared artifacts do not prove a complete loaded-model fingerprint.",
                              "OpenAI usage is engine-reported committed output, not draft/verify accounting."]}
    timeouts = manifest.get("timeouts", {})
    try:
        with owned_process(command, cwd, environment, output) as process:
            ready_engine(process, endpoint, manifest, output)
            if not _owned_listener(endpoint, process):
                raise ValueError("endpoint ownership changed before capture request")
            arm.touch(mode=0o600, exist_ok=False)
            request = dict(manifest["request"], stream=False, metal_xray_request_id=request_id)
            _save(output / "request.json", request)
            response = _http(endpoint, "POST", "/chat/completions", request, timeouts.get("request", 60))
            _save(output / "response.json", response)
            usage = _completion(response, manifest["model"])
            if "expected_cached_tokens" in manifest:
                cached = _object(usage.get("prompt_tokens_details"), "prompt token details").get("cached_tokens")
                if type(cached) is not int or cached != manifest["expected_cached_tokens"]:
                    raise ValueError("actual cache state differs from expected cached tokens")
            deadline = time.monotonic() + timeouts.get("capture", 10)
            while not (output / "capture" / "capture.json").is_file():
                failure = output / "capture" / "failure.json"
                if failure.is_file():
                    raise ValueError("backend capture failed: " + str(_json(failure).get("error", "unsupported capture")))
                if process.poll() is not None:
                    raise ValueError("owned engine exited before publishing its capture")
                if time.monotonic() >= deadline:
                    raise TimeoutError("no complete capture; backend uninstrumented, selector unmatched, or window incomplete")
                time.sleep(0.02)
            capture = validate_capture(output / "capture", max_bytes=options.get("max_bytes", DEFAULT_BYTES))
            if capture["backend"] != manifest["backend"]:
                raise ValueError("actual backend differs from selected engine adapter")
            attribution = capture["scope"].get("request", {})
            if attribution.get("id") != request_id or attribution.get("attribution") != "verified":
                raise ValueError("capture does not prove ownership by the requested inference")
            if options.get("phase") is not None and attribution.get("phase") != options["phase"]:
                raise ValueError("capture does not prove the requested inference phase")
            if not _owned_listener(endpoint, process):
                raise ValueError("endpoint ownership changed during capture")
            report.update(bundle=str(output / "capture" / "capture.json"), usage=usage,
                          dispatches=len(capture["steps"]), model=manifest["model"],
                          attribution=attribution)
        if _sha(command[0]) != executable_hash:
            raise ValueError("engine executable changed during capture")
        for original, resolved, digest in frozen:
            if original.resolve(strict=True) != resolved or _sha(resolved) != digest:
                raise ValueError("declared engine artifact changed during capture")
        report["ok"] = True
    except (OSError, ValueError, TimeoutError, http.client.HTTPException, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
        if isinstance(exc, _HTTPStatusError):
            _save(output / "http-error.json", {
                "status": exc.status, "body": exc.content.decode("utf-8", errors="replace"),
            })
            report["http_status"] = exc.status
    except KeyboardInterrupt:
        report["error"] = "engine capture interrupted"
        _save(output / "engine.json", report)
        raise
    _save(output / "engine.json", report)
    return report
