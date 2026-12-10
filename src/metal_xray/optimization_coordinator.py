"""Local, owned-model proposal rounds followed by independent replay/served gates.

The manifest is trusted configuration, not a sandbox. Model output is only a
complete fenced Metal function; it never supplies commands, paths, or launch geometry.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
from urllib.parse import urlsplit, urlunsplit

from . import capture_search, capture_provenance as provenance, engine_adapter as adapter
from . import engine_build, engine_benchmark, engine_diagnostics
from .function_proposals import apply_function, strip_comments, target_function
from .optimization_prompts import compact_feedback, fit_messages, hypothesis_for

_ERRORS = (ValueError, OSError, TimeoutError, http.client.HTTPException)
_RESERVE = 1024 * 1024
_MAX_EXTERNAL_ARTIFACT_BYTES = 128 * 1024**3


class _InputIdentities:
    """Run-private digests pinned to open files and their original path bindings."""

    def __init__(self):
        self.files = {}
        self.aliases = {}
        self.deadline = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for stream, _, _ in self.files.values():
            stream.close()

    @staticmethod
    def _signature(info):
        return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def _check_file(self, path, stream, signature):
        if (self._signature(os.fstat(stream.fileno())) != signature
                or self._signature(path.stat()) != signature):
            raise ValueError("reference identity drift: " + str(path))

    def check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("input identity verification exceeded optimization deadline")
        for alias, resolved in self.aliases.items():
            if alias.resolve(strict=True) != resolved:
                raise ValueError("reference path binding drift: " + str(alias))
        for path, (stream, signature, _) in self.files.items():
            self._check_file(path, stream, signature)

    def digest(self, path):
        alias = Path(path).absolute()
        resolved = alias.resolve(strict=True)
        previous = self.aliases.setdefault(alias, resolved)
        if previous != resolved:
            raise ValueError("reference path binding drift: " + str(alias))
        if resolved not in self.files:
            stream = resolved.open("rb")
            try:
                signature = self._signature(os.fstat(stream.fileno()))
                digest = hashlib.sha256()
                while True:
                    if self.deadline is not None and time.monotonic() >= self.deadline:
                        raise TimeoutError("input identity verification exceeded optimization deadline")
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
                self._check_file(resolved, stream, signature)
                if alias.resolve(strict=True) != resolved:
                    raise ValueError("reference path binding drift while hashing")
                self.files[resolved] = (stream, signature, digest.hexdigest())
            except BaseException:
                stream.close()
                raise
        stream, signature, digest = self.files[resolved]
        self._check_file(resolved, stream, signature)
        return digest


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON field: " + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError("nonfinite JSON number: " + value)

    value = json.loads(data, object_pairs_hook=pairs, parse_constant=constant)
    _bytes(value)  # Reject overflowed floats as well as named nonfinite values.
    return value


def _fields(value, required, optional=(), name="object"):
    if not isinstance(value, dict):
        raise ValueError("invalid " + name + " fields")
    missing = sorted(set(required) - value.keys())
    unexpected = sorted(value.keys() - set(required) - set(optional))
    if missing or unexpected:
        raise ValueError("invalid " + name + " fields: missing " + repr(missing) +
                         ", unexpected " + repr(unexpected))
    return value


def _integer(value, name, minimum=1, maximum=2**40):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("invalid " + name)
    return value


def _text(value, name):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("invalid " + name)
    return value


def _reference(base, ref, maximum, identity_cache=None):
    _fields(ref, ("path", "sha256"), name="reference")
    if not isinstance(ref["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]):
        raise ValueError("invalid reference digest")
    original = base / _text(ref["path"], "reference path")
    path = original.resolve(strict=True)
    if not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("reference exceeds byte budget")
    digest = identity_cache.digest(original) if identity_cache is not None else provenance._sha256(path)
    if digest != ref["sha256"]:
        raise ValueError("reference identity drift: " + str(path))
    return {"path": str(path), "sha256": ref["sha256"]}


def _load(path, identity_cache=None, *, elapsed=0, started=None):
    if started is None:
        started = time.monotonic()
    if identity_cache is None:
        with _InputIdentities() as identity_cache:
            return _load(path, identity_cache, elapsed=elapsed, started=started)
    path = Path(path).resolve(strict=True)
    if path.stat().st_size > _RESERVE:
        raise ValueError("optimization manifest exceeds 1 MiB")
    raw = path.read_bytes()
    value = _fields(_json(raw), ("version", "proposer", "target", "scope", "cases", "held_out_cases", "budgets", "context"),
                    ("iterations", "candidates_per_iteration", "search", "finalization", "diagnostics"), "optimization manifest")
    if type(value["version"]) is not int or value["version"] != 2:
        raise ValueError("unsupported optimization version")
    value["iterations"] = _integer(value.get("iterations", 10), "iterations", maximum=100)
    value["candidates_per_iteration"] = _integer(value.get("candidates_per_iteration", 4), "candidates_per_iteration", maximum=32)
    if not isinstance(value["context"], str) or len(value["context"]) > 65536:
        raise ValueError("context must be at most 65536 characters")
    if not any(line.strip() for line in value["context"].splitlines()):
        raise ValueError("context requires a concrete target diagnostic")
    limits = _fields(value["budgets"], ("generation_seconds", "iteration_seconds", "total_seconds",
                                            "generation_bytes", "iteration_bytes", "total_bytes"), name="budgets")
    for key in limits:
        _integer(limits[key], key, maximum=86400 if key.endswith("seconds") else 128 * 1024**3)
    if not limits["generation_seconds"] <= limits["iteration_seconds"] <= limits["total_seconds"]:
        raise ValueError("generation/iteration/total deadlines must be nested")
    if not 2 * _RESERVE <= limits["generation_bytes"] <= limits["iteration_bytes"] <= limits["total_bytes"]:
        raise ValueError("byte budgets must be nested and reserve terminal evidence")
    identity_cache.deadline = started + limits["total_seconds"] - elapsed
    identity_cache.check()
    proposer = _fields(value["proposer"], ("base_url", "model", "launch", "request", "tokenizer"),
                       ("concurrency", "artifacts", "max_prompt_tokens"), "proposer")
    proposer["concurrency"] = _integer(proposer.get("concurrency", 4), "proposer concurrency", maximum=16)
    proposer["tokenizer"] = str((path.parent / _text(proposer["tokenizer"], "tokenizer directory")).resolve(strict=True))
    pack = Path(proposer["tokenizer"])
    if not pack.is_dir():
        raise ValueError("tokenizer must be a local directory")
    config = _json((pack / "config.json").read_bytes())
    passes = config.get("text_config", {}).get("loop_config", {}).get("num_passes")
    maximum_prompt = 4400 if passes == 6 else 3500
    proposer["max_prompt_tokens"] = _integer(proposer.get("max_prompt_tokens", maximum_prompt),
                                             "max prompt tokens", minimum=128, maximum=maximum_prompt)
    if config.get("model_type") == "inkling2_loop":
        if type(passes) is not int or passes < 1:
            raise ValueError("loop pack has no valid num_passes")
        if not (pack / "model-loop-override.safetensors").is_file():
            raise ValueError("loop pack is missing model-loop-override.safetensors")
    # Load the exact local chat template now: a tokenizer failure must not wait
    # until an owned model server has already been launched and warmed.
    counter = _token_counter(proposer)
    counter([{"role": "user", "content": "kernel"}])
    counter([{"role": "user", "content": "kernel"}, {"role": "assistant", "content": "```metal\n"}],
            reasoning_effort="none", continue_final_message=True)
    artifacts = proposer.get("artifacts", [])
    if not isinstance(artifacts, list) or len(artifacts) > 256:
        raise ValueError("proposer artifacts must be a bounded identity array")
    proposer["artifacts"] = [_reference(path.parent, ref, _MAX_EXTERNAL_ARTIFACT_BYTES, identity_cache) for ref in artifacts]
    adapter._endpoint(proposer["base_url"])
    _text(proposer["model"], "model")
    launch = _fields(proposer["launch"], ("argv", "cwd", "environment"), name="launch")
    if not isinstance(launch["argv"], list) or not launch["argv"]:
        raise ValueError("launch requires an argv array")
    for arg in launch["argv"]:
        _text(arg, "launch argument")
    launch["cwd"] = str((path.parent / _text(launch["cwd"], "launch cwd")).resolve(strict=True))
    if not Path(launch["cwd"]).is_dir():
        raise ValueError("launch cwd must be a directory")
    # No PATH search: the explicitly declared launcher is part of run identity.
    launch["argv"][0] = str((path.parent / launch["argv"][0]).absolute())
    if not Path(launch["argv"][0]).is_file():
        raise ValueError("launch executable must be an explicit file")
    launch["environment"] = provenance._environment(launch["environment"])
    request = _fields(proposer["request"], (), ("max_tokens", "temperature", "top_p", "top_k", "min_p",
                                               "seed", "repetition_penalty", "reasoning_effort"), "generation request")
    proposer["request"] = request = {"max_tokens": 9216, "temperature": 0.45, "top_p": 0.95,
                                     "reasoning_effort": "low", "seed": 0, **request}
    _integer(request["max_tokens"], "max_tokens", maximum=32768)
    _integer(request["seed"], "seed", minimum=0,
             maximum=2**31 - 1 - 2 * value["iterations"] * value["candidates_per_iteration"])
    for key, number in request.items():
        if key == "reasoning_effort":
            if number not in ("none", "low", "medium", "high"):
                raise ValueError("invalid reasoning_effort")
        elif type(number) not in (int, float) or not math.isfinite(number):
            raise ValueError("invalid generation parameter: " + key)
    target = _fields(value["target"], ("source",), ("provenance",), "target")
    for key in target:
        target[key] = _reference(path.parent, target[key], _MAX_EXTERNAL_ARTIFACT_BYTES, identity_cache)
    scope = _fields(value["scope"], ("spans", "max_source_bytes"), name="source scope")
    _integer(scope["max_source_bytes"], "max_source_bytes", maximum=limits["generation_bytes"] // 2)
    if not isinstance(scope["spans"], list) or len(scope["spans"]) != 1:
        raise ValueError("scope needs exactly one complete function body")
    if Path(target["source"]["path"]).stat().st_size > scope["max_source_bytes"]:
        raise ValueError("baseline exceeds source budget")
    source = Path(target["source"]["path"]).read_bytes().decode("utf-8")
    if _sha(source.encode()) != target["source"]["sha256"]:
        raise ValueError("target source changed while reading")
    if len(source.encode()) > scope["max_source_bytes"]:
        raise ValueError("baseline exceeds source budget")
    diagnostics = value.get("diagnostics")
    if diagnostics is not None:
        diagnostics = _fields(diagnostics, ("include_dirs", "function", "metal_std"), name="diagnostics")
        roots = diagnostics["include_dirs"]
        if not isinstance(roots, list) or not 1 <= len(roots) <= 16:
            raise ValueError("diagnostics.include_dirs must contain 1..16 directories")
        resolved = []
        for root in roots:
            try:
                directory = Path(_text(root, "diagnostics include directory")).resolve(strict=True)
            except OSError as exc:
                raise ValueError("diagnostics include directory is unavailable: " + str(exc)) from exc
            if not directory.is_dir():
                raise ValueError("diagnostics include path must be a directory")
            resolved.append(str(directory))
        _text(diagnostics["function"], "diagnostics function")
        if not re.fullmatch(r"metal[0-9]+\.[0-9]+", _text(diagnostics["metal_std"], "diagnostics metal_std")):
            raise ValueError("invalid diagnostics metal_std")
        diagnostics["include_dirs"] = resolved
        value["diagnostics"] = diagnostics
    target_function(source, scope)
    search = _fields(value.get("search", {}), (), ("screen_rounds", "confirm_rounds"), "search controls")
    value["search"] = {"screen_rounds": _integer(search.get("screen_rounds", 2), "screen rounds", maximum=5),
                       "confirm_rounds": _integer(search.get("confirm_rounds", 5), "confirmation rounds", minimum=5, maximum=100)}
    case_identities = []
    for name in ("cases", "held_out_cases"):
        cases = value[name]
        if not isinstance(cases, list) or not 1 <= len(cases) <= 16:
            raise ValueError(name + " must contain 1..16 cases")
        ids = set()
        identities = set()
        for case in cases:
            _fields(case, ("id", "capture", "pipeline"), name="capture case")
            if not isinstance(case["id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", case["id"]) or case["id"] in ids:
                raise ValueError("invalid or duplicate case id")
            ids.add(case["id"])
            _text(case["pipeline"], "pipeline")
            case["capture"] = _reference(path.parent, case["capture"], _MAX_EXTERNAL_ARTIFACT_BYTES, identity_cache)
            try:
                identity = capture_search._fingerprints(_json(Path(case["capture"]["path"]).read_bytes()))
            except (KeyError, TypeError, IndexError) as exc:
                raise ValueError("capture is missing workload identity fields") from exc
            if identity in identities:
                raise ValueError("duplicate capture case")
            identities.add(identity)
        case_identities.append(identities)
    if case_identities[0] & case_identities[1]:
        raise ValueError("held-out input/workload identities must be distinct from training captures")
    if "finalization" in value:
        final = _fields(value["finalization"], ("recipe", "overlay_target", "preimage_sha256", "benchmark", "candidate_manifest"), name="finalization")
        for key in ("recipe", "benchmark", "candidate_manifest"):
            final[key] = _reference(path.parent, final[key], _MAX_EXTERNAL_ARTIFACT_BYTES, identity_cache)
        provenance._relative(final["overlay_target"])
        if final["preimage_sha256"] != target["source"]["sha256"]:
            raise ValueError("engine overlay preimage must equal the frozen target source")
    return value, raw, source


def _prune_replay(directory):
    """Drop regenerable replay payloads; keep the attempt's search receipt."""
    search = Path(directory) / "search"
    if search.is_symlink():
        raise ValueError("unexpected replay search symlink")
    freed = 0
    for attempt in sorted(search.glob("attempt-*")):
        if attempt.is_symlink() or not attempt.is_dir():
            raise ValueError("unexpected replay attempt entry")
        replay = attempt / "replay"
        if replay.is_symlink():
            raise ValueError("unexpected replay directory symlink")
        if not replay.is_dir():
            continue
        for entry in sorted(replay.iterdir()):
            if entry.is_symlink():
                raise ValueError("unexpected replay payload symlink")
            if entry.is_file() and (entry.name in ("search.json", "confirmation.json")
                                    or (entry.name.endswith(".json")
                                        and entry.stat().st_size <= 512 * 1024)):
                continue
            freed += _size(entry) if entry.is_dir() else entry.stat().st_size
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    return freed


def _inventory(root, skip=()):
    root = Path(root)
    skip = {Path(item) for item in skip}
    result = {}
    for directory, dirnames, filenames in os.walk(root):
        base = Path(directory)
        kept = []
        for name in dirnames:
            path = base / name
            if path in skip:
                continue
            if path.is_symlink():
                raise ValueError("symlinks are not permitted in coordinator evidence")
            kept.append(name)
        dirnames[:] = kept
        for name in filenames:
            path = base / name
            if path.is_symlink():
                raise ValueError("symlinks are not permitted in coordinator evidence")
            if path.is_file():
                result[str(path.relative_to(root))] = provenance._sha256(path)
    return result


def _size(root):
    total = 0
    for directory, _, files in os.walk(root):
        for name in files:
            try:
                total += (Path(directory) / name).lstat().st_size
            except OSError:
                continue
    return total


def _atomic(path, value):
    data = value if isinstance(value, bytes) else _bytes(value)
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("xb") as stream:
        os.chmod(temporary, 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        temporary.unlink()
        raise ValueError("immutable receipt already exists: " + str(path))
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _active_elapsed(root, identity, started, resume):
    """Checkpoint active invocation time, never the wall time between invocations."""
    pending = root / "active-elapsed.json"
    checkpoints = sorted(root.glob("elapsed-*.json"))
    if pending.exists():
        if not resume:
            raise ValueError("unfinished elapsed accounting cannot be resumed")
        record = _fields(_json(pending.read_bytes()), ("identity",), name="active elapsed")
        if record["identity"] != identity:
            raise ValueError("elapsed accounting drift")
        # The interrupted invocation's exact active span is unrecoverable; charge
        # the marker's age as a conservative lower bound and close the marker so
        # resume proceeds without silently resetting the budget.
        previous = _json(checkpoints[-1].read_bytes())["elapsed_seconds"] if checkpoints else 0.0
        interrupted = max(0.0, time.time() - pending.stat().st_mtime)
        _atomic(root / f"elapsed-{len(checkpoints):03d}.json",
                {"identity": identity, "elapsed_seconds": previous + interrupted,
                 "completed_rounds": len(list(root.glob("round-*.json")))})
        pending.unlink()
        checkpoints = sorted(root.glob("elapsed-*.json"))
    elapsed = 0
    completed = 0
    for index, path in enumerate(checkpoints):
        record = _fields(_json(path.read_bytes()), ("identity", "elapsed_seconds", "completed_rounds"),
                         name="elapsed accounting")
        seconds = record["elapsed_seconds"]
        count = record["completed_rounds"]
        if (path.name != f"elapsed-{index:03d}.json" or record["identity"] != identity
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < elapsed
                or type(count) is not int or count < completed):
            raise ValueError("elapsed accounting drift")
        elapsed, completed = seconds, count
    if resume and not checkpoints:
        raise ValueError("partial optimization lacks cumulative elapsed accounting")
    if completed != len(list(root.glob("round-*.json"))):
        raise ValueError("round receipts lack completed elapsed accounting")
    _atomic(pending, {"identity": identity})
    try:
        yield elapsed
    finally:
        # This runs even if receipt publication succeeded and its caller was
        # interrupted before registering the round in memory. A killed process
        # or failed checkpoint leaves the pending marker and fails closed.
        _atomic(root / f"elapsed-{len(checkpoints):03d}.json",
                {"identity": identity, "elapsed_seconds": elapsed + time.monotonic() - started,
                 "completed_rounds": len(list(root.glob("round-*.json")))})
        pending.unlink()
        descriptor = os.open(root, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class _Budget:
    def __init__(self, root, limits, elapsed=0):
        self.root, self.limits = root, limits
        self.deadline = time.monotonic() + max(0, limits["total_seconds"] - elapsed)
        self.lock = threading.Lock()

    def check(self, directory=None, deadline=None, maximum=None):
        if time.monotonic() >= min(self.deadline, deadline or self.deadline):
            raise TimeoutError("optimization time budget exhausted")
        if _size(self.root) > self.limits["total_bytes"] - _RESERVE:
            raise ValueError("optimization total byte budget exhausted")
        if directory is not None and _size(directory) > maximum - _RESERVE:
            raise ValueError("optimization phase byte budget exhausted")

    def save(self, path, data):
        if not isinstance(data, bytes):
            data = _bytes(data)
        with self.lock:
            self.check()
            if _size(self.root) + len(data) > self.limits["total_bytes"] - _RESERVE:
                raise ValueError("optimization artifact exceeds total byte budget")
            with path.open("xb") as stream:
                os.chmod(path, 0o600)
                stream.write(data)

    @contextmanager
    def guard(self, directory, deadline, maximum):
        # POSIX main-thread alarms interrupt blocking native/build APIs. Their
        # owned-process finally blocks run before the exception reaches us.
        if threading.current_thread() is not threading.main_thread():
            raise ValueError("optimization must run on the main thread")
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            raise ValueError("optimization cannot replace an active process alarm")
        previous = signal.getsignal(signal.SIGALRM)

        def alarm(signum, frame):
            # A filesystem scan can exceed the tick interval as evidence grows.
            # Rearm only after it returns: periodic alarms can recursively enter
            # this handler until Python's stack is exhausted.
            signal.setitimer(signal.ITIMER_REAL, 0)
            self.check(directory, deadline, maximum)
            signal.setitimer(signal.ITIMER_REAL, 0.05)

        self.check(directory, deadline, maximum)
        signal.signal(signal.SIGALRM, alarm)
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        try:
            yield
            signal.setitimer(signal.ITIMER_REAL, 0)
            self.check(directory, deadline, maximum)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def _inputs(manifest, identity_cache=None):
    if identity_cache is None:
        with _InputIdentities() as identity_cache:
            return _inputs(manifest, identity_cache)
    identity_cache.check()
    refs = [manifest["target"]["source"], *[case["capture"] for case in manifest["cases"] + manifest["held_out_cases"]]]
    if "provenance" in manifest["target"]:
        refs.append(manifest["target"]["provenance"])
    refs.extend(manifest.get("finalization", {}).get(key) for key in ("recipe", "benchmark", "candidate_manifest") if key in manifest.get("finalization", {}))
    records = {}

    def visit(ref, base, maximum):
        checked = _reference(base, {"path": ref["path"], "sha256": ref["sha256"]}, maximum, identity_cache)
        path = Path(checked["path"])
        if str(path) in records:
            return
        records[str(path)] = checked["sha256"]
        if path.suffix == ".json":
            def walk(item):
                if isinstance(item, dict):
                    if "path" in item and "sha256" in item:
                        visit(item, path.parent, maximum)
                    else:
                        for child in item.values():
                            walk(child)
                elif isinstance(item, list):
                    for child in item:
                        walk(child)
            walk(_json(path.read_bytes()))

    for ref in refs:
        visit(ref, Path("/"), _MAX_EXTERNAL_ARTIFACT_BYTES)
    pack = Path(manifest["proposer"]["tokenizer"])
    names = ("config.json", "tokenizer_config.json", "tokenizer.json", "tokenizer.model",
             "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
             "chat_template.jinja", "chat_template.json")
    files = [pack / name for name in names if (pack / name).is_file()]
    for directory in ("chat_templates", "additional_chat_templates"):
        if (pack / directory).is_dir():
            files.extend(sorted(path for path in (pack / directory).iterdir() if path.is_file()))
    if len(files) > 64:
        raise ValueError("tokenizer identity has too many files")
    for path in files:
        if path.stat().st_size > _MAX_EXTERNAL_ARTIFACT_BYTES:
            raise ValueError("tokenizer identity file exceeds size budget")
        records[str(path)] = identity_cache.digest(path)
    if (pack / "model-loop-override.safetensors").is_file():
        records[str(pack / "model-loop-override.safetensors")] = identity_cache.digest(pack / "model-loop-override.safetensors")
    for ref in manifest["proposer"]["artifacts"]:
        visit(ref, Path("/"), _MAX_EXTERNAL_ARTIFACT_BYTES)
    launcher = manifest["proposer"]["launch"]["argv"][0]
    records[launcher] = identity_cache.digest(launcher)
    identity_cache.check()
    return records


def _http(endpoint, method, suffix, body, deadline, maximum, destination=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("generation deadline exhausted")
    with adapter.http_transport(endpoint, remaining) as connection:
        connection.request(method, (endpoint.path.rstrip("/") or "/v1") + suffix,
                           body=None if body is None else _bytes(body), headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read(maximum + 1)
        if destination is not None:
            # Retain even malformed/error bodies, bounded to the declared cap.
            with destination.open("xb") as stream:
                os.chmod(destination, 0o600)
                stream.write(data[:maximum])
        if len(data) > maximum:
            raise ValueError("generation response byte budget exceeded (retained prefix)")
        if response.status != 200:
            raise adapter._HTTPStatusError(response.status, data)
        return _json(data)


@contextmanager
def _defer_cancellation():
    # Python handlers only: blocked signal masks would be inherited by children.
    signals = (signal.SIGINT, signal.SIGALRM)
    previous = {signum: signal.getsignal(signum) for signum in signals}
    pending = set()

    def defer(signum, frame):
        pending.add(signum)

    try:
        for signum, handler in previous.items():
            if handler != signal.SIG_IGN:
                signal.signal(signum, defer)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        # Cancellation also takes precedence over a failing spawn. Prefer the
        # user's interrupt if both it and a watchdog expired in the critical section.
        for signum in signals:
            if signum in pending:
                signal.raise_signal(signum)


class _OwnedServer:
    def __init__(self, proposer, directory):
        self.proposer, self.directory = proposer, directory
        self.endpoint = adapter._endpoint(proposer["base_url"])
        self.process = None
        self.stopped = False
        self.timings = {}

    def __enter__(self):
        adapter._port_free(self.endpoint)
        launch = self.proposer["launch"]
        try:
            with (self.directory / "server.log").open("xb") as log:
                os.chmod(log.name, 0o600)
                with _defer_cancellation():
                    self.process = subprocess.Popen(launch["argv"], cwd=launch["cwd"], env=launch["environment"],
                                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                                    start_new_session=True)
            self.started = time.monotonic()
            return self
        except BaseException:
            if self.process is not None:
                self.__exit__(None, None, None)
            raise

    def ready(self, deadline, maximum):
        warmup_index = 0
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ValueError("owned proposer exited before model readiness")
            if adapter._owned_listener(self.endpoint, self.process):
                try:
                    models = _http(self.endpoint, "GET", "/models", None, min(deadline, time.monotonic() + 2), maximum)
                    if not isinstance(models, dict) or not isinstance(models.get("data"), list):
                        raise ValueError("invalid model readiness response")
                    rows = models["data"]
                    if any(isinstance(row, dict) and row.get("id") == self.proposer["model"] for row in rows):
                        request = {"model": self.proposer["model"], "messages": [{"role": "user", "content": "Reply with one word."}], "max_tokens": 1, "stream": False}
                        prefix = "warmup-%03d" % warmup_index
                        warmup_index += 1
                        with (self.directory / (prefix + "-request.json")).open("xb") as stream:
                            os.chmod(stream.name, 0o600)
                            stream.write(_bytes(request))
                        response = _http(self.endpoint, "POST", "/chat/completions", request, deadline, maximum,
                                         self.directory / (prefix + "-response.json"))
                        if not isinstance(response, dict):
                            raise ValueError("warmup response must be an object")
                        adapter._completion(response, self.proposer["model"])
                        self.timings["startup_seconds"] = time.monotonic() - self.started
                        return
                except adapter._HTTPStatusError as exc:
                    if exc.status != 503:
                        raise
                except (OSError, http.client.HTTPException):
                    pass
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        raise TimeoutError("owned proposer did not become model-ready")


    def __exit__(self, kind, value, traceback):
        # Neither Ctrl-C nor the phase watchdog may skip owned kill/reap.
        with _defer_cancellation():
            shutdown_started = time.monotonic()
            timer = signal.setitimer(signal.ITIMER_REAL, 0)
            try:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=2)
                end = time.monotonic() + 2
                while True:
                    try:
                        os.killpg(self.process.pid, 0)
                    except ProcessLookupError:
                        # Refuse an external listener that appeared during shutdown;
                        # never signal or adopt it.
                        adapter._port_free(self.endpoint)
                        self.stopped = True
                        self.timings["shutdown_seconds"] = time.monotonic() - shutdown_started
                        break
                    if time.monotonic() >= end:
                        raise RuntimeError("owned proposer process group did not exit; GPU work prohibited")
                    time.sleep(0.01)
            finally:
                if timer[0]:
                    signal.setitimer(signal.ITIMER_REAL, *timer)


def _token_counter(proposer):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ValueError("proposal generation requires metal-xray[proposals] for local token counting") from exc
    try:
        tokenizer = AutoTokenizer.from_pretrained(proposer["tokenizer"], local_files_only=True, trust_remote_code=False)
    except Exception as exc:
        raise ValueError("proposer tokenizer could not be loaded locally: %s" % str(exc)[:512]) from exc
    if not tokenizer.chat_template:
        raise ValueError("proposer tokenizer has no chat template")

    def count(messages, *, reasoning_effort="low", continue_final_message=False):
        # mlx-serve renders with add_generation_prompt always on, then appends
        # the trimmed trailing-assistant prefill for a continuation. Count the
        # same shape so the budget check cannot undercount either mode.
        prefill = None
        rendered = messages
        if continue_final_message:
            if not messages or messages[-1].get("role") != "assistant" or not isinstance(messages[-1].get("content"), str):
                raise ValueError("continuation requires a trailing assistant message")
            prefill = messages[-1]["content"].rstrip(" \t\r\n")
            if not prefill:
                raise ValueError("continuation prefill must not be empty")
            rendered = messages[:-1]
        try:
            tokens = tokenizer.apply_chat_template(
                rendered, tokenize=True, return_dict=False,
                add_generation_prompt=True, reasoning_effort=reasoning_effort)
            if prefill is not None:
                tokens = list(tokens) + list(tokenizer.encode(prefill, add_special_tokens=False))
        except Exception as exc:
            raise ValueError("proposer chat template rejected the request: %s" % str(exc)[:512]) from exc
        if not isinstance(tokens, list) or not tokens or any(type(token) is not int for token in tokens):
            raise ValueError("tokenizer must return one nonempty flat token-ID sequence")
        return len(tokens)

    return count


def _generation_text(response, proposer):
    if not isinstance(response, dict):
        raise ValueError("generation response must be an object")
    usage = adapter._completion(response, proposer["model"])
    if usage["prompt_tokens"] > proposer["max_prompt_tokens"]:
        raise ValueError("server prompt token count exceeds the calibrated limit")
    choice = response["choices"][0]
    if choice["finish_reason"] not in ("stop", "length"):
        raise ValueError("proposal did not terminate with text")
    message = choice["message"]
    if message.get("tool_calls") or message.get("function_call"):
        raise ValueError("model tool calls are forbidden")
    text = message.get("content") or ""
    if not isinstance(text, str):
        raise ValueError("model content must be text")
    return usage, text, choice["finish_reason"]


def _best_function(source, scope, rounds):
    chosen = _selected(rounds)
    if chosen is None or chosen.get("screening_speedup", 0) <= 1:
        return strip_comments(target_function(source, scope))
    reference = chosen["candidate"]["source"]
    candidate = Path(reference["path"]).read_bytes()
    if _sha(candidate) != reference["sha256"]:
        raise ValueError("best training candidate source identity drift")
    candidate = candidate.decode("utf-8")
    span = scope["spans"][0]
    current_scope = {**scope, "spans": [{"start": span["start"], "end": span["end"] + len(candidate) - len(source)}]}
    function = target_function(candidate, current_scope)
    apply_function("```metal\n" + function + "\n```", source, scope)
    return strip_comments(function)



def _best_source(manifest, rounds):
    """Frozen source file whose function the next prompt actually contains."""
    chosen = _selected(rounds)
    if chosen is None or chosen.get("screening_speedup", 0) <= 1:
        return Path(manifest["target"]["source"]["path"])
    return Path(chosen["candidate"]["source"]["path"])


def _generate(manifest, source, history, iteration, directory, budget, deadline):
    proposer = manifest["proposer"]
    count = manifest["candidates_per_iteration"]
    maximum = manifest["budgets"]["generation_bytes"]
    response_maximum = min(2 * 1024**2, max(64 * 1024, (maximum - _RESERVE) // (4 * count + 4)))
    attempts = [{"id": f"r{iteration:03d}-c{index:02d}", "status": "generation_failed", "errors": []}
                for index in range(count)]
    requests = []
    server = _OwnedServer(proposer, directory)
    started = time.monotonic()
    failure = None
    counter = _token_counter(proposer)
    function = _best_function(source, manifest["scope"], history)
    digest = manifest["context"]
    facts = None
    if "diagnostics" in manifest:
        evidence_path = _best_source(manifest, history)
        evidence = engine_diagnostics.air_evidence(evidence_path, **manifest["diagnostics"])
        facts = engine_diagnostics.air_facts(evidence)
        lines = engine_diagnostics.digest_lines(evidence)
        first = next((line.strip() for line in digest.splitlines() if line.strip()), "")
        digest = "\n".join([first, *lines])
        budget.save(directory.parent / "air-evidence.json", json.dumps({
            "source": str(evidence_path), "sha256": _sha(evidence_path.read_bytes()),
            "ok": evidence.get("ok") is True, "lines": lines,
            "error": evidence.get("error")}, sort_keys=True).encode())
    tried = compact_feedback(history)
    # Reserve engine-added generation markers; verify actual reported usage too.
    prompt_limit = proposer["max_prompt_tokens"] - 32

    def generate(index):
        attempt = attempts[index]
        try:
            if requests[index] is None:
                return None
            response = _http(server.endpoint, "POST", "/chat/completions", requests[index], deadline, response_maximum,
                             directory / (attempt["id"] + "-response.json"))
            usage, text, finish = _generation_text(response, proposer)
            attempt["usage"] = usage
            attempt["status"] = "rejected"
            try:
                candidate = apply_function(text, source, manifest["scope"])
            except ValueError as exc:
                if finish != "length":
                    raise
                attempt["primary_rejection"] = str(exc)[:4096]
                rescue = {**requests[index], "reasoning_effort": "none", "temperature": 0.2,
                          "max_tokens": 3072, "continue_final_message": True,
                          "seed": requests[index]["seed"] + manifest["iterations"] * count,
                          "messages": requests[index]["messages"] + [{"role": "assistant", "content": "```metal\n"}]}
                rescue_tokens = counter(rescue["messages"], reasoning_effort="none", continue_final_message=True)
                if rescue_tokens > prompt_limit:
                    raise ValueError("rescue prompt exceeds calibrated token budget")
                attempt["rescue_prompt_tokens"] = rescue_tokens
                budget.save(directory / (attempt["id"] + "-rescue-request.json"), rescue)
                response = _http(server.endpoint, "POST", "/chat/completions", rescue, deadline, response_maximum,
                                 directory / (attempt["id"] + "-rescue-response.json"))
                rescue_usage, text, _ = _generation_text(response, proposer)
                attempt["rescue_usage"] = rescue_usage
                if not text.lstrip().startswith("```metal"):
                    text = "```metal\n" + text
                candidate = apply_function(text, source, manifest["scope"])
                attempt["rescued"] = True
            attempt.update(status="proposed", source_sha256=_sha(candidate.encode()))
            return candidate
        except _ERRORS as exc:
            attempt["errors"].append(str(exc)[:4096])
            return None

    candidates = [None] * count
    try:
        with budget.guard(directory, deadline, maximum):
            for index, attempt in enumerate(attempts):
                try:
                    hypothesis = hypothesis_for(iteration, index, facts)
                    messages, tokens = fit_messages(
                        function, digest, tried, hypothesis,
                        lambda messages: counter(messages, reasoning_effort=proposer["request"]["reasoning_effort"]),
                        prompt_limit)
                    seed = proposer["request"]["seed"] + iteration * count + index
                    request = {**proposer["request"], "model": proposer["model"], "stream": False,
                               "seed": seed, "messages": messages}
                    attempt.update(hypothesis=hypothesis, seed=seed, prompt_tokens=tokens)
                    budget.save(directory / (attempt["id"] + "-request.json"), request)
                    requests.append(request)
                except ValueError as exc:
                    attempt["errors"].append(str(exc)[:4096])
                    attempt["status"] = "generation_failed"
                    requests.append(None)
            with ThreadPoolExecutor(max_workers=proposer["concurrency"]) as pool:
                with server:
                    server.ready(deadline, response_maximum)
                    requests_started = time.monotonic()
                    futures = [pool.submit(generate, index) for index in range(count)]
                    candidates = [future.result() for future in futures]
                    server.timings["requests_seconds"] = time.monotonic() - requests_started
    except _ERRORS as exc:
        failure = str(exc)[:4096]
        for attempt in attempts:
            attempt["errors"].append(str(exc)[:4096])
            attempt["status"] = "generation_failed"
        candidates = [None] * count
    if server.process is not None and not server.stopped:
        raise RuntimeError("proposer exit not proven; GPU work prohibited")
    failures = [failure] if failure else [
        "generation request failed: " + attempt["id"] + ": " + "; ".join(attempt["errors"])
        for attempt in attempts if attempt["status"] == "generation_failed"]
    return attempts, candidates, {"owned_process_started": server.process is not None,
                                  "owned_process_exited": server.stopped, **server.timings,
                                  "generation_seconds": time.monotonic() - started,
                                  "errors": failures}



def _await_nominal(directory, budget, deadline):
    """Do not benchmark a chip still warm from local proposal generation."""
    started = time.monotonic()
    evidence = {"ready": False, "initial": None, "last": None}
    try:
        while True:
            budget.check()
            remaining = min(deadline, budget.deadline) - time.monotonic()
            if remaining <= 1:
                raise TimeoutError("thermal readiness exhausted search deadline")
            state = engine_benchmark.host_state()
            if evidence["initial"] is None:
                evidence["initial"] = state
            evidence["last"] = state
            if state == {"thermal": "nominal", "low_power": False}:
                evidence["ready"] = True
                return
            if state.get("low_power") is not False or state.get("thermal") not in ("fair", "serious", "critical"):
                raise ValueError("thermal/power state unavailable or unsuitable for replay")
            time.sleep(min(1.0, remaining - 1))
    finally:
        evidence["elapsed_seconds"] = time.monotonic() - started
        budget.save(directory / "thermal-readiness.json", evidence)


def _thermal_retryable(result):
    if not _authoritative(result) or result.get("errors"):
        return False
    failures = [row for candidate in result.get("candidates", [])
                for row in candidate.get("cases", []) if row.get("ok") is not True]
    failures.extend(row for row in result.get("confirmation", []) if row.get("ok") is not True)
    return bool(failures) and all(row.get("retryable_thermal") is True for row in failures)


def _search_result(directory):
    root = directory / "search"
    path = root / "search.json"
    if not path.is_file():
        return None
    result = _json(path.read_bytes())
    request = _json((directory / "search-manifest.json").read_bytes())
    attempts = sorted(root.glob("attempt-*"))
    if attempts:
        if len(attempts) > 3:
            raise ValueError("thermal retry count drift")
        for index, attempt in enumerate(attempts):
            if attempt.name != f"attempt-{index:03d}":
                raise ValueError("thermal retry sequence drift")
            observed = _json((attempt / "replay" / "search.json").read_bytes())
            attempted_request = _json((attempt / "search-manifest.json").read_bytes())
            if ({key: value for key, value in attempted_request.items() if key != "budgets"}
                    != {key: value for key, value in request.items() if key != "budgets"}):
                raise ValueError("thermal retry changed the frozen search request")
            if index < len(attempts) - 1:
                if not _thermal_retryable(observed):
                    raise ValueError("non-thermal measurement was retried")
            elif observed != result or _thermal_retryable(result):
                raise ValueError("selected thermal retry receipt drift")
    return result


def _run_search(manifest, candidates, cases, directory, budget, deadline, maximum):
    search = directory / "search"
    search.mkdir(mode=0o700)
    for index in range(3):
        budget.check()
        attempt = search / f"attempt-{index:03d}"
        attempt.mkdir(mode=0o700)
        _await_nominal(attempt, budget, deadline)
        remaining = int(min(deadline, budget.deadline) - time.monotonic())
        if remaining < 1:
            raise TimeoutError("insufficient search deadline")
        available = min(maximum - _size(directory) - _RESERVE - 256 * 1024,
                        budget.limits["total_bytes"] - _size(budget.root) - _RESERVE)
        if available <= 0:
            raise ValueError("insufficient retained-evidence byte budget for replay")
        request = {"version": 1, "cases": cases, "candidates": candidates, **manifest["search"],
                   "budgets": {"max_seconds": min(3600, remaining), "max_bytes": min(16 * 1024**3, available)}}
        path = attempt / "search-manifest.json"
        budget.save(path, request)
        with budget.guard(directory, deadline, maximum):
            result = capture_search.run_capture_search(path, attempt / "replay")
        receipt = attempt / "replay" / "search.json"
        if not receipt.is_file() or _json(receipt.read_bytes()) != result:
            raise ValueError("capture search did not publish its actual result")
        # Discard the entire thermal-invalid attempt, never cherry-pick its
        # favorable samples or retry a valid-but-slow measurement.
        if _thermal_retryable(result):
            continue
        budget.save(directory / "search-manifest.json", request)
        budget.save(search / "search.json", result)
        return result
    raise ValueError("thermal-invalid replay exhausted three measurement attempts")


def _authoritative(result):
    return (result.get("kind") == "capture_candidate_search" and result.get("ok") is True
            and result.get("publication_complete") is True
            and result.get("database_authority") == "evidence_only")


def _noise_limited(result):
    """A completed held-out search whose only failure is timestamp variability."""
    if not isinstance(result, dict) or result.get("ok") is not True or result.get("errors"):
        return False
    candidates = result.get("candidates")
    rows = result.get("confirmation")
    if not isinstance(candidates, list) or not candidates or not isinstance(rows, list) or not rows:
        return False
    if any(candidate.get("ok") is not True for candidate in candidates):
        return False
    return all(row.get("ok") is False
               and str(row.get("error", "")).strip() == "GPU timestamp variability exceeds noise gate"
               for row in rows)


def _evidence(attempts, result, runtime_seen):
    by_id = {row["id"]: row for row in result.get("candidates", [])} if result else {}
    ranking = {row["id"]: row["screening_speedup"] for row in result.get("ranking", [])} if result else {}
    for attempt in attempts:
        observed = by_id.get(attempt["id"])
        if observed is not None:
            attempt["evidence"] = {"ok": observed.get("ok") is True, "errors": observed.get("errors", []),
                                   "cases": [{key: row[key] for key in ("case_id", "ok", "errors", "screening_speedup") if key in row}
                                             for row in observed.get("cases", [])]}
            artifact = observed.get("artifact_sha256")
            if artifact:
                attempt["artifact_sha256"] = artifact
                if artifact in runtime_seen:
                    attempt["repeated_runtime_identity"] = True
                    attempt["errors"].append("runtime identity was already evaluated; this timing is not an independent ranking draw")
                runtime_seen.add(artifact)
            if observed.get("alias_of"):
                attempt["evidence"]["alias_of"] = observed["alias_of"]
            if (result and _authoritative(result) and observed.get("ok") is True and not observed.get("control_only")
                    and not attempt.get("repeated_runtime_identity") and not observed.get("alias_of") and attempt["id"] in ranking):
                attempt["screening_speedup"] = ranking[attempt["id"]]




def _rebind_argv(argv, flag, value):
    """Rewrite a flag and its value to the canonical separate spelling."""
    result = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == flag and index + 1 < len(argv):
            if argv[index + 1].startswith("-"):
                raise ValueError(flag + " requires an explicit value")
            result.extend((flag, value))
            index += 2
            continue
        if argument.startswith(flag + "="):
            result.extend((flag, value))
            index += 1
            continue
        result.append(argument)
        index += 1
    argv[:] = result


def _free_port(exclude):
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port != exclude:
            return port
    raise ValueError("could not allocate a distinct baseline port")


def _finalize(manifest, finalist, directory, budget):
    config = manifest["finalization"]
    directory.mkdir(mode=0o700)
    recipe_path = Path(config["recipe"]["path"])
    raw_recipe = provenance._read_json(recipe_path)
    model = {"id": manifest["proposer"]["model"], "path": str(Path(manifest["proposer"]["tokenizer"]))}
    raw_recipe["model"] = model
    invocation = raw_recipe.get("invocation")
    if invocation is not None and not isinstance(invocation, dict):
        raise ValueError("engine recipe invocation must be an object")
    if isinstance(invocation, dict) and isinstance(invocation.get("argv"), list):
        _rebind_argv(invocation["argv"], "--model", model["path"])
    recipe = engine_build._resolve_recipe(raw_recipe, recipe_path.parent)

    def invocation_port(argv):
        for index, argument in enumerate(argv):
            if argument == "--port" and index + 1 < len(argv):
                return int(argv[index + 1])
            if argument.startswith("--port="):
                return int(argument.split("=", 1)[1])
        return None

    def set_port(argv, port):
        _rebind_argv(argv, "--port", str(port))

    candidate_port = invocation_port(recipe.get("invocation", {}).get("argv", []))
    if candidate_port is not None and not 1 <= candidate_port <= 65535:
        raise ValueError("candidate port is outside 1..65535")
    if candidate_port is not None:
        set_port(recipe["invocation"]["argv"], candidate_port)
    baseline_port = _free_port(candidate_port) if candidate_port is not None else None
    baseline_recipe = deepcopy(recipe)
    if baseline_port is not None:
        set_port(baseline_recipe["invocation"]["argv"], baseline_port)
    overlay = recipe.setdefault("overlay", {})
    target = config["overlay_target"]
    if target in overlay or recipe.get("generated_overlay"):
        raise ValueError("candidate overlay conflicts with configured build overlays")
    original = provenance._inside(Path(recipe["source_root"]), target)
    if provenance._sha256(original) != config["preimage_sha256"]:
        raise ValueError("engine source overlay preimage drift")
    overlay[target] = {"source": finalist["source"]["path"], "before_sha256": config["preimage_sha256"]}
    candidate_recipe = directory / "candidate-recipe.json"
    budget.save(candidate_recipe, recipe)
    baseline_recipe_path = directory / "baseline-recipe.json"
    budget.save(baseline_recipe_path, baseline_recipe)
    template_path = Path(config["candidate_manifest"]["path"])
    template = provenance._read_json(template_path)
    launch = template.get("launch")
    if not isinstance(launch, dict) or not isinstance(launch.get("argv"), list):
        raise ValueError("candidate adapter requires a launch argv array")
    template_port = invocation_port(launch["argv"])
    if candidate_port is not None and template_port != candidate_port:
        raise ValueError("candidate adapter port differs from the engine recipe")
    if candidate_port is None and template_port is not None:
        raise ValueError("candidate adapter declares a port without an engine recipe port")
    if baseline_port is not None:
        base_url = template.get("base_url")
        if not isinstance(base_url, str) or urlsplit(base_url).port is None:
            raise ValueError("candidate adapter base_url needs an explicit port")
    build = (directory / "build").resolve()
    with budget.guard(directory, budget.deadline, manifest["budgets"]["total_bytes"]):
        engine_build.run_recipe(candidate_recipe, build)
        baseline_build = (directory / "baseline-build").resolve()
        engine_build.run_recipe(baseline_recipe_path, baseline_build)

        def expand(item, build_root):
            if isinstance(item, str):
                return item.replace("{build}", str(build_root))
            if isinstance(item, list):
                return [expand(child, build_root) for child in item]
            if isinstance(item, dict):
                return {key: expand(child, build_root) for key, child in item.items()}
            return item

        # Adapter templates must use absolute paths (or {build}); changing their
        # base directory must not silently change executable/workload identities.
        def bind_model(adapter, adapter_path):
            adapter["model"] = model["id"]
            request = adapter.get("request")
            if isinstance(request, dict):
                request["model"] = model["id"]
                request["stream"] = False
            warmup = adapter.get("warmup_request")
            if isinstance(warmup, dict):
                warmup["model"] = model["id"]
                warmup["stream"] = False
            argv = adapter["launch"]["argv"]
            _rebind_argv(argv, "--model", model["path"])
            launch = adapter["launch"]
            launch["cwd"] = str((adapter_path.parent / launch.get("cwd", ".")).resolve())
            for artifact in adapter.get("artifacts", []):
                artifact["path"] = str((adapter_path.parent / artifact["path"]).resolve(strict=True))
            return adapter

        candidate_adapter = bind_model(expand(template, build), template_path)
        if candidate_port is not None:
            set_port(candidate_adapter["launch"]["argv"], candidate_port)
        candidate_manifest = directory / "candidate-engine.json"
        budget.save(candidate_manifest, candidate_adapter)
        benchmark_path = Path(config["benchmark"]["path"])
        benchmark = provenance._read_json(benchmark_path)
        baseline_adapter = bind_model(expand(template, baseline_build), template_path)
        if baseline_port is not None:
            set_port(baseline_adapter["launch"]["argv"], baseline_port)
            if baseline_adapter.get("base_url"):
                parts = urlsplit(baseline_adapter["base_url"])
                host = parts.hostname or "127.0.0.1"
                if ":" in host:
                    host = "[%s]" % host
                baseline_adapter["base_url"] = urlunsplit(parts._replace(
                    netloc="%s:%d" % (host, baseline_port)))
            cases = benchmark.get("cases")
            if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
                raise ValueError("served benchmark cases must be an array of objects")
            arm_supported = (engine_benchmark._cache_disabled(launch["argv"])
                             and all(case.get("cache_policy") == "cold" for case in cases))
            if "server_policy" not in benchmark:
                if arm_supported:
                    benchmark["server_policy"] = "arm"
            elif benchmark["server_policy"] == "arm" and not arm_supported:
                raise ValueError("explicit arm server policy requires cold cases and disabled prefix cache")
        baseline_manifest = directory / "baseline-engine.json"
        budget.save(baseline_manifest, baseline_adapter)
        baseline_receipt = provenance._read_json(baseline_build / "build-receipt.json")
        benchmark["baseline"] = {"manifest": str(baseline_manifest),
                                 "build_receipt": str(baseline_build / "build-receipt.json")}
        benchmark["model_artifacts"] = [
            {"path": str(Path(model["path"]) / relative), "sha256": record["sha256"]}
            for relative, record in baseline_receipt["model"]["files"].items()]
        benchmark["candidate"] = {"manifest": str(candidate_manifest), "build_receipt": str(build / "build-receipt.json")}
        comparison = directory / "served-manifest.json"
        budget.save(comparison, benchmark)
        result = engine_benchmark.run_served_experiment(comparison, directory / "served")
        if _json((directory / "served" / "result.json").read_bytes()) != result:
            raise ValueError("served benchmark receipt differs from actual result")
    if result.get("ok") is not True:
        raise ValueError("served benchmark failed: " + str(result.get("error", result.get("verdict", "missing result"))))
    return {"accepted_engine_improvement": _served_gate(result),
            "verdict": result.get("verdict"), "receipt": str(directory / "served" / "result.json")}


def _served_gate(result):
    return (result.get("ok") is True and result.get("accepted_optimization") is True
            and result.get("verdict") == "SERVED_VERIFIED_FASTER"
            and result.get("evidence_kind") == "owned_uninstrumented_http")


def _inconclusive_served(exc):
    """A measured served run whose control/noise gate cannot resolve any effect."""
    text = str(exc)
    prefix = "served benchmark failed: "
    if not text.startswith(prefix):
        return False
    return text[len(prefix):] in ("served A/A interval is outside [0.98,1.02]",
                                  "served variability exceeds noise gate",
                                  "served thermal or power state is unavailable or unsuitable")


def _selected(rounds):
    if any(receipt["errors"] for receipt in rounds):
        return None
    valid = [attempt for receipt in rounds for attempt in receipt["attempts"]
             if "candidate" in attempt and type(attempt.get("screening_speedup")) in (int, float)
             and math.isfinite(attempt["screening_speedup"]) and attempt["screening_speedup"] > 1]
    return min(valid, key=lambda attempt: (-attempt["screening_speedup"], attempt["id"]), default=None)


def _verify_receipt(receipt, directory, manifest, runtime_seen):
    if receipt.get("accepted_optimization") is not False:
        raise ValueError("exploratory acceptance decision drift")
    if _inventory(directory) != receipt["artifacts"]:
        raise ValueError("completed optimization evidence content drift")
    request_path = directory / "search-manifest.json"
    result = _search_result(directory)
    candidates = [attempt["candidate"] for attempt in receipt["attempts"] if "candidate" in attempt]
    if request_path.is_file():
        request = _json(request_path.read_bytes())
        if request["candidates"] != candidates or request["cases"] != manifest["cases"]:
            raise ValueError("round candidate/case decision drift")
    elif result is not None:
        raise ValueError("search receipt has no retained request")
    for attempt in receipt["attempts"]:
        if "candidate" in attempt and attempt.get("source_sha256") != attempt["candidate"]["source"]["sha256"]:
            raise ValueError("round candidate source identity drift")
    derived = ("evidence", "artifact_sha256", "repeated_runtime_identity", "screening_speedup")
    expected = _json(_bytes(receipt["attempts"]))
    for attempt in expected:
        for key in derived:
            attempt.pop(key, None)
    _evidence(expected, result, runtime_seen)
    for stored, actual in zip(receipt["attempts"], expected):
        if any(stored.get(key) != actual.get(key) for key in derived):
            raise ValueError("round ranking/evidence decision drift")
    if result is not None:
        summary = receipt.get("search", {})
        if (summary.get("ok") != (result.get("ok") is True)
                or summary.get("exploratory_confirmed_candidate") != result.get("confirmed_kernel_candidate")
                or (not _authoritative(result) and not receipt["errors"])):
            raise ValueError("round search status decision drift")


def _verify_terminal(report, rounds, manifest, root):
    """Receipt metadata cannot promote evidence or choose a different finalist."""
    chosen = _selected(rounds)
    ident = chosen["id"] if chosen else None
    selected = report.get("selected_finalist")
    if selected is not None and selected != ident:
        raise ValueError("terminal finalist decision drift")
    search_path = root / "final" / "search" / "search.json"
    held = _search_result(root / "final")
    if held is not None:
        request = _json((root / "final" / "search-manifest.json").read_bytes())
        if (chosen is None or request["candidates"] != [chosen["candidate"]]
                or request["cases"] != manifest["held_out_cases"] or selected != ident):
            raise ValueError("terminal held-out selection drift")
    replay = held is not None and _authoritative(held) and held.get("confirmed_kernel_candidate") == ident
    noise_limited = held is not None and not replay and _noise_limited(held)
    measured = replay or noise_limited
    served_path = root / "final" / "engine" / "served" / "result.json"
    served = _json(served_path.read_bytes()) if served_path.is_file() else None
    inconclusive = report.get("served_inconclusive") is True
    if "engine" in report:
        if inconclusive:
            expected_engine = ({"accepted_engine_improvement": False, "verdict": "SERVED_INCONCLUSIVE",
                                "receipt": str(served_path),
                                "error": ("served benchmark failed: " +
                                          str(served.get("error") or served.get("verdict")))[:4096]}
                               if served is not None else None)
        else:
            expected_engine = ({"accepted_engine_improvement": report.get("ok") is True and _served_gate(served),
                                "verdict": served.get("verdict"), "receipt": str(served_path)}
                               if served is not None else None)
        if report["engine"] != expected_engine:
            raise ValueError("terminal engine decision drift")
    if "held_out" in report:
        expected_held = ({"receipt": str(search_path), "ok": held.get("ok") is True}
                         if held is not None else None)
        if noise_limited:
            expected_held["noise_limited"] = True
        if report["held_out"] != expected_held:
            raise ValueError("terminal held-out status decision drift")
    if report.get("ok") is True:
        if (len(rounds) != manifest["iterations"] or any(receipt["errors"] for receipt in rounds)
                or report["errors"] or (ident is not None and held is None)
                or (held is not None and not _authoritative(held))
                or (measured and "finalization" in manifest and served is None)
                or (served is not None and served.get("ok") is not True and not inconclusive)):
            raise ValueError("terminal operational status decision drift")
        confirmed = ident if replay else None
        accepted = bool(measured and served is not None and not inconclusive and _served_gate(served))
        verdict = ("SERVED_INCONCLUSIVE" if inconclusive else
                   served.get("verdict") if measured and served is not None
                   else ("HELD_OUT_REPLAY_CONFIRMED" if replay else "NO_VERIFIED_GAIN"))
    else:
        confirmed, accepted, verdict = None, False, "EVIDENCE_FAILED"
    if (report.get("confirmed_kernel_candidate") != confirmed
            or report.get("accepted_optimization") is not accepted
            or report.get("accepted_engine_improvement") is not accepted
            or report.get("verdict") != verdict):
        raise ValueError("terminal acceptance decision drift")



class _ProgressCallbackError(Exception):
    """A broken observer must not be converted into failed GPU evidence."""


class _Progress:
    def __init__(self, callback):
        self.callback = callback

    def __call__(self, event):
        if self.callback is None:
            return
        try:
            self.callback(deepcopy(event))
        except (*_ERRORS, RuntimeError) as exc:
            raise _ProgressCallbackError("progress callback failed") from exc


def _round_progress(receipt, *, restored=False):
    return {"event": "batch_completed", "batch": receipt["iteration"] + 1,
            "restored": restored, "counts": dict(receipt["counts"]),
            "seconds": receipt["elapsed_seconds"], "errors": list(receipt["errors"]),
            "screening_speedups": [
                {"id": attempt["id"], "speedup": attempt["screening_speedup"]}
                for attempt in receipt["attempts"] if "screening_speedup" in attempt],
            "accepted_engine_improvement": False}


def run_optimization(manifest_path, output, *, resume=False, on_progress=None):
    """Run bounded local optimization with fresh, run-private input identities."""
    with _InputIdentities() as identity_cache:
        return _run_optimization(manifest_path, output, resume=resume, identity_cache=identity_cache,
                                 on_progress=_Progress(on_progress) if on_progress else None)


def _run_optimization(manifest_path, output, *, resume, identity_cache, on_progress=None):
    """Run trusted local proposals; return a private, JSON-safe terminal report.

    Syntax/identity failures raise ValueError. Operational failures are recorded.
    Completed round receipts are never regenerated or re-evaluated on resume.
    An interrupted, unreceipted round is refused rather than silently retimed.
    """
    started = time.monotonic()
    root = Path(output).absolute()
    if root.is_symlink():
        raise ValueError("output must not be a symlink")
    if not resume:
        manifest, raw, source = _load(manifest_path, identity_cache, started=started)
        inputs = _inputs(manifest, identity_cache)
        identity = {"manifest_sha256": _sha(raw), "source_sha256": manifest["target"]["source"]["sha256"], "inputs": inputs}
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
    elif not root.is_dir():
        raise ValueError("resume requires an existing output directory")
    root.chmod(0o700)
    with (root / "coordinator.lock").open("a+b") as lock, ExitStack() as accounting:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("optimization output is already in use") from exc
        state_path = root / "identity.json"
        if resume:
            identity = _json(state_path.read_bytes())
        elapsed = (0 if (root / "optimization.json").exists() else
                   accounting.enter_context(_active_elapsed(root, identity["manifest_sha256"], started, resume)))
        if resume:
            manifest, raw, source = _load(manifest_path, identity_cache, elapsed=elapsed, started=started)
            inputs = _inputs(manifest, identity_cache)
            identity = {"manifest_sha256": _sha(raw), "source_sha256": manifest["target"]["source"]["sha256"], "inputs": inputs}
            if _json(state_path.read_bytes()) != identity:
                raise ValueError("optimization manifest/source/input identity drift")
            if (root / "manifest.json").read_bytes() != raw or (root / "baseline.metal").read_bytes() != source.encode():
                raise ValueError("frozen optimization input content drift")
        else:
            _atomic(state_path, identity)
            for name, data in (("manifest.json", raw), ("baseline.metal", source.encode())):
                with (root / name).open("xb") as stream:
                    os.chmod(stream.name, 0o600)
                    stream.write(data)
        rounds = []
        resume_runtime = set()
        for index in range(manifest["iterations"]):
            receipt_path = root / f"round-{index:03d}.json"
            directory = root / f"round-{index:03d}"
            if receipt_path.exists():
                receipt = _json(receipt_path.read_bytes())
                if receipt["iteration"] != index or receipt["identity"] != identity["manifest_sha256"]:
                    raise ValueError("round receipt identity drift")
                _verify_receipt(receipt, directory, manifest, resume_runtime)
                rounds.append(receipt)
                if on_progress:
                    on_progress(_round_progress(receipt, restored=True))
            elif directory.exists():
                raise ValueError("unfinished round cannot be resumed without repeating work")
            else:
                break
        final_path = root / "optimization.json"
        if final_path.exists():
            report = _json(final_path.read_bytes())
            if report["identity"] != identity or report["rounds"] != rounds:
                raise ValueError("terminal receipt identity drift")
            if report.get("final_artifacts") != _inventory(
                    root / "final", skip={root / "final" / "engine" / "build"}):
                raise ValueError("final evidence content drift")
            _verify_terminal(report, rounds, manifest, root)
            return report
        if (root / "final").exists():
            raise ValueError("unfinished final confirmation cannot be resumed or retimed")
        budget = _Budget(root, manifest["budgets"], elapsed + time.monotonic() - started)
        report = {"version": 2, "kind": "local_optimization_coordinator", "ok": False, "identity": identity,
                  "accepted_optimization": False, "accepted_engine_improvement": False,
                  "confirmed_kernel_candidate": None, "selected_finalist": None, "rounds": rounds,
                  "errors": [], "verdict": "NO_VERIFIED_GAIN", "limitations": [
                      "Exploratory round confirmations are not aggregate acceptance evidence.",
                      "Held-out confirmation concerns captured GPU replay, never served performance.",
                      "Trusted launch/build recipes are not sandboxed; model output never supplies commands."]}
        seen = {identity["source_sha256"]}
        runtime_seen = set()
        for receipt in rounds:
            seen.update(attempt["source_sha256"] for attempt in receipt["attempts"] if "source_sha256" in attempt)
            runtime_seen.update(attempt["artifact_sha256"] for attempt in receipt["attempts"] if "artifact_sha256" in attempt)
        try:
            for index in range(len(rounds), manifest["iterations"]):
                budget.check()
                if on_progress:
                    on_progress({"event": "batch_started", "batch": index + 1,
                                 "candidates": manifest["candidates_per_iteration"]})
                if _inputs(manifest, identity_cache) != inputs:
                    raise ValueError("input identity drift before round")
                directory = root / f"round-{index:03d}"
                directory.mkdir(mode=0o700)
                round_started = time.monotonic()
                deadline = min(budget.deadline, round_started + manifest["budgets"]["iteration_seconds"])
                receipt = {"iteration": index, "identity": identity["manifest_sha256"], "attempts": [],
                           "accepted_optimization": False, "errors": []}
                result = None
                try:
                    generation = directory / "generation"
                    generation.mkdir(mode=0o700)
                    attempts, candidates, lifecycle = _generate(manifest, source, rounds, index, generation, budget,
                        min(deadline, time.monotonic() + manifest["budgets"]["generation_seconds"]))
                    receipt.update(attempts=attempts, generation=lifecycle)
                    if not any(candidate is not None for candidate in candidates):
                        receipt["errors"].extend(lifecycle["errors"])
                    admitted = []
                    for attempt, candidate in zip(attempts, candidates):
                        if candidate is None:
                            continue
                        digest = attempt["source_sha256"]
                        if digest in seen:
                            attempt.update(status="duplicate", errors=attempt["errors"] + ["source identity already attempted; no repeat timing"])
                            continue
                        seen.add(digest)
                        path = directory / (attempt["id"] + ".metal")
                        budget.save(path, candidate.encode())
                        spec = {"id": attempt["id"], "hypothesis": attempt["hypothesis"], "source": {"path": str(path), "sha256": digest}}
                        if "provenance" in manifest["target"]:
                            spec["provenance"] = manifest["target"]["provenance"]
                        attempt.update(status="evaluated", candidate=spec)
                        admitted.append(spec)
                    if admitted:
                        search_started = time.monotonic()
                        result = _run_search(manifest, admitted, manifest["cases"], directory, budget, deadline, manifest["budgets"]["iteration_bytes"])
                        receipt["search"] = {"ok": result.get("ok") is True, "receipt": str(directory / "search" / "search.json"),
                                             "exploratory_confirmed_candidate": result.get("confirmed_kernel_candidate")}
                        _evidence(attempts, result, runtime_seen)
                        receipt["search"]["pruned_replay_bytes"] = _prune_replay(directory)
                        receipt["search"]["wall_seconds"] = time.monotonic() - search_started
                        receipt["search"]["resources"] = result.get("resources", {})
                        if not _authoritative(result):
                            receipt["errors"].append("training capture search failed: " + str(result.get("errors", []))[:4096])
                except _ERRORS as exc:
                    receipt["errors"].append(str(exc)[:4096])
                    if not receipt["attempts"]:
                        receipt["attempts"] = [{"id": f"r{index:03d}-c{number:02d}", "status": "generation_failed", "errors": [str(exc)[:4096]]}
                                               for number in range(manifest["candidates_per_iteration"])]
                # Oversized uncommitted output cannot consume the terminal reserve.
                if (_size(generation) > manifest["budgets"]["generation_bytes"] - _RESERVE
                        or _size(directory) > manifest["budgets"]["iteration_bytes"] - _RESERVE
                        or _size(root) > manifest["budgets"]["total_bytes"] - _RESERVE):
                    if _prune_replay(directory):
                        receipt["errors"].append("pruned replay artifacts to enforce byte budget")
                if (_size(generation) > manifest["budgets"]["generation_bytes"] - _RESERVE
                        or _size(directory) > manifest["budgets"]["iteration_bytes"] - _RESERVE
                        or _size(root) > manifest["budgets"]["total_bytes"] - _RESERVE):
                    shutil.rmtree(directory)
                    directory.mkdir(mode=0o700)
                    receipt["errors"].append("uncommitted oversized artifacts removed to enforce byte budget")
                    receipt.pop("search", None)
                    for attempt in receipt["attempts"]:
                        for key in ("evidence", "artifact_sha256", "repeated_runtime_identity", "screening_speedup", "candidate"):
                            attempt.pop(key, None)
                    runtime_seen = {attempt["artifact_sha256"] for retained in rounds
                                    for attempt in retained["attempts"] if "artifact_sha256" in attempt}
                attempts = receipt["attempts"]
                receipt["counts"] = {
                    "proposed": sum("source_sha256" in attempt for attempt in attempts),
                    "valid": sum("source_sha256" in attempt for attempt in attempts),
                    "unique_source": sum("candidate" in attempt for attempt in attempts),
                    "compiled": sum("artifact_sha256" in attempt for attempt in attempts),
                    "unique_runtime": sum("artifact_sha256" in attempt and not attempt.get("repeated_runtime_identity") for attempt in attempts),
                    "ranked": sum("screening_speedup" in attempt for attempt in attempts),
                    "attempted": len(attempts),
                }
                receipt["elapsed_seconds"] = time.monotonic() - round_started
                receipt["artifacts"] = _inventory(directory)
                if len(_bytes(receipt)) > _RESERVE // 2:
                    raise ValueError("round receipt exceeds reserved byte budget")
                _atomic(root / f"round-{index:03d}.json", receipt)
                rounds.append(receipt)
                if on_progress:
                    on_progress(_round_progress(receipt))
            budget.check()
            chosen = _selected(rounds)
            if chosen is not None:
                finalist = chosen["candidate"]
                report["selected_finalist"] = finalist["id"]
                final = root / "final"
                final.mkdir(mode=0o700)
                confirmation = _run_search(manifest, [finalist], manifest["held_out_cases"], final, budget,
                    min(budget.deadline, time.monotonic() + manifest["budgets"]["iteration_seconds"]), manifest["budgets"]["iteration_bytes"])
                report["held_out"] = {"receipt": str(final / "search" / "search.json"), "ok": confirmation.get("ok") is True}
                if not _authoritative(confirmation):
                    raise ValueError("held-out capture search failed: " + str(confirmation.get("errors", []))[:4096])
                confirmed = confirmation.get("confirmed_kernel_candidate") == finalist["id"]
                noise_limited = not confirmed and _noise_limited(confirmation)
                if confirmed:
                    report["confirmed_kernel_candidate"] = finalist["id"]
                    report["verdict"] = "HELD_OUT_REPLAY_CONFIRMED"
                elif noise_limited:
                    report["held_out"]["noise_limited"] = True
                if (confirmed or noise_limited) and "finalization" in manifest:
                    try:
                        served = _finalize(manifest, finalist, final / "engine", budget)
                    except ValueError as exc:
                        served_receipt = final / "engine" / "served" / "result.json"
                        if not _inconclusive_served(exc) or not served_receipt.is_file():
                            raise
                        report["engine"] = {
                            "accepted_engine_improvement": False,
                            "verdict": "SERVED_INCONCLUSIVE",
                            "receipt": str(final / "engine" / "served" / "result.json"),
                            "error": str(exc)[:4096]}
                        report["served_inconclusive"] = True
                        report["verdict"] = "SERVED_INCONCLUSIVE"
                    else:
                        report["engine"] = served
                        report["accepted_engine_improvement"] = served["accepted_engine_improvement"]
                        report["accepted_optimization"] = served["accepted_engine_improvement"]
                        report["verdict"] = served["verdict"]
            budget.check()
            if _inputs(manifest, identity_cache) != inputs:
                raise ValueError("input identity drift before publication")
            report["ok"] = all(not receipt["errors"] for receipt in rounds)
            if not report["ok"]:
                report.update(confirmed_kernel_candidate=None, accepted_engine_improvement=False,
                              accepted_optimization=False, verdict="EVIDENCE_FAILED")
                report["errors"].append("one or more optimization rounds failed operationally")
        except (*_ERRORS, RuntimeError) as exc:
            report.update(ok=False, confirmed_kernel_candidate=None, accepted_engine_improvement=False,
                          accepted_optimization=False, verdict="EVIDENCE_FAILED")
            report["errors"].append(str(exc)[:4096])
        final = root / "final"
        if final.exists() and _size(root) > manifest["budgets"]["total_bytes"] - _RESERVE:
            shutil.rmtree(final)
            report.update(ok=False, confirmed_kernel_candidate=None, accepted_engine_improvement=False,
                          accepted_optimization=False, verdict="EVIDENCE_FAILED")
            report.pop("held_out", None)
            report.pop("engine", None)
            report["errors"].append("uncommitted final artifacts removed to enforce total byte budget")
        try:
            # Hash and assemble only within the remaining run budget. If interrupted
            # mid-inventory, discard uncommitted final evidence rather than rehashing it.
            with budget.guard(root, budget.deadline, manifest["budgets"]["total_bytes"]):
                report["final_artifacts"] = _inventory(
                    final, skip={final / "engine" / "build"})
                budget.check()
                report["retained_bytes_before_report"] = _size(root)
                report["elapsed_seconds"] = elapsed + time.monotonic() - started
                terminal = _bytes(report)
                if report["retained_bytes_before_report"] + len(terminal) > manifest["budgets"]["total_bytes"]:
                    raise ValueError("terminal report exceeds total byte budget; no acceptance published")
            budget.check()
        except (*_ERRORS, RuntimeError) as exc:
            report.update(ok=False, confirmed_kernel_candidate=None, accepted_engine_improvement=False,
                          accepted_optimization=False, verdict="EVIDENCE_FAILED")
            report["errors"].append(str(exc)[:4096])
            if "final_artifacts" not in report:
                if final.exists():
                    shutil.rmtree(final)
                report.pop("held_out", None)
                report.pop("engine", None)
                report["final_artifacts"] = {}
            report["retained_bytes_before_report"] = _size(root)
            report["elapsed_seconds"] = elapsed + time.monotonic() - started
        if not report["ok"]:
            if "engine" in report:
                report["engine"]["accepted_engine_improvement"] = False
            terminal = _bytes(report)
            if report["retained_bytes_before_report"] + len(terminal) > manifest["budgets"]["total_bytes"]:
                raise ValueError("terminal report exceeds total byte budget; no acceptance published")
        _atomic(final_path, terminal)
        return report
