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

from . import capture as capture_api, capture_search, capture_provenance as provenance, engine_adapter as adapter
from . import engine_build, engine_benchmark, engine_diagnostics
from .function_proposals import (
    _tokens as _proposal_tokens,
    apply_function,
    apply_functions,
    extract_applied_bodies,
    strip_comments,
    target_function,
    target_functions,
)
from .optimization_prompts import compact_feedback, fit_messages, fit_multi_messages, hypothesis_for

# subprocess.TimeoutExpired/CalledProcessError (build steps, ps, xcrun) are not
# OSError/TimeoutError; they are operational failures that still need a receipt.
_ERRORS = (ValueError, OSError, TimeoutError, http.client.HTTPException, subprocess.SubprocessError)
_RESERVE = 1024 * 1024
_MAX_EXTERNAL_ARTIFACT_BYTES = 128 * 1024**3


class _RoundAborted(ValueError):
    """Stop the run without a receipt, so the round can still be resumed."""


class _ResumeIntegrityError(_RoundAborted):
    """Tampered or incompatible mid-round resume state; must abort cleanly."""


class _EndpointOccupied(_RoundAborted):
    """Another process holds the proposer port; no proposal was attempted."""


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
    target = _fields(value["target"], ("source",), ("provenance", "replay_source", "replay_scope"), "target")
    if ("replay_source" in target) != ("replay_scope" in target):
        raise ValueError("target replay_source and replay_scope must be specified together")
    if "replay_source" in target and "provenance" in target:
        raise ValueError("target replay_source is mutually exclusive with metallib provenance")
    for key in ("source", "provenance", "replay_source"):
        if key in target:
            target[key] = _reference(path.parent, target[key], _MAX_EXTERNAL_ARTIFACT_BYTES, identity_cache)
    scope = _fields(value["scope"], ("spans", "max_source_bytes"), name="source scope")
    _integer(scope["max_source_bytes"], "max_source_bytes", maximum=limits["generation_bytes"] // 2)
    if not isinstance(scope["spans"], list) or not 1 <= len(scope["spans"]) <= 4:
        raise ValueError("scope needs 1..4 complete function bodies")
    if Path(target["source"]["path"]).stat().st_size > scope["max_source_bytes"]:
        raise ValueError("baseline exceeds source budget")
    source = Path(target["source"]["path"]).read_bytes().decode("utf-8")
    if _sha(source.encode()) != target["source"]["sha256"]:
        raise ValueError("target source changed while reading")
    if len(source.encode()) > scope["max_source_bytes"]:
        raise ValueError("baseline exceeds source budget")
    target_fns = target_functions(source, scope)
    if "replay_source" in target:
        replay_scope = _fields(target["replay_scope"], ("spans", "max_source_bytes"), name="replay scope")
        _integer(replay_scope["max_source_bytes"], "max_source_bytes", maximum=limits["generation_bytes"] // 2)
        if not isinstance(replay_scope["spans"], list) or len(replay_scope["spans"]) != len(scope["spans"]):
            raise ValueError("replay scope must match target scope span count")
        if Path(target["replay_source"]["path"]).stat().st_size > replay_scope["max_source_bytes"]:
            raise ValueError("replay baseline exceeds source budget")
        replay_source = Path(target["replay_source"]["path"]).read_bytes().decode("utf-8")
        if _sha(replay_source.encode()) != target["replay_source"]["sha256"]:
            raise ValueError("replay source changed while reading")
        if len(replay_source.encode()) > replay_scope["max_source_bytes"]:
            raise ValueError("replay baseline exceeds source budget")
        replay_fns = target_functions(replay_source, replay_scope)
        target_map = {_header_key(fn): strip_comments(fn).split() for fn in target_fns}
        replay_map = {_header_key(fn): strip_comments(fn).split() for fn in replay_fns}
        if target_map != replay_map:
            raise ValueError("replay_source target function differs from target.source")
    diagnostics = value.get("diagnostics")
    if diagnostics is not None:
        diagnostics = _fields(diagnostics, ("include_dirs", "function", "metal_std"),
                              ("translation_unit", "target_file", "defines", "fast_math", "discover_helpers"),
                              name="diagnostics")
        roots = diagnostics["include_dirs"]
        if not isinstance(roots, list) or not 1 <= len(roots) <= 16:
            raise ValueError("diagnostics.include_dirs must contain 1..16 directories")
        resolved = []
        for root in roots:
            try:
                directory = (path.parent / _text(root, "diagnostics include directory")).resolve(strict=True)
            except OSError as exc:
                raise ValueError("diagnostics include directory is unavailable: " + str(exc)) from exc
            if not directory.is_dir():
                raise ValueError("diagnostics include path must be a directory")
            resolved.append(str(directory))
        _text(diagnostics["function"], "diagnostics function")
        if not re.fullmatch(r"metal[0-9]+\.[0-9]+", _text(diagnostics["metal_std"], "diagnostics metal_std")):
            raise ValueError("invalid diagnostics metal_std")
        diagnostics["include_dirs"] = resolved
        if "translation_unit" in diagnostics:
            diagnostics["translation_unit"] = _reference(
                path.parent, diagnostics["translation_unit"], _MAX_EXTERNAL_ARTIFACT_BYTES, identity_cache)
        if "target_file" in diagnostics:
            if "translation_unit" not in diagnostics:
                raise ValueError("diagnostics target_file requires translation_unit")
            engine_diagnostics._validate_target_file(diagnostics["target_file"])
        if "defines" in diagnostics:
            engine_diagnostics._validate_defines(diagnostics["defines"])
        for bool_key in ("fast_math", "discover_helpers"):
            if bool_key in diagnostics and type(diagnostics[bool_key]) is not bool:
                raise ValueError(f"diagnostics.{bool_key} must be a boolean")
        value["diagnostics"] = diagnostics
    search = _fields(value.get("search", {}), (), ("screen_rounds", "confirm_rounds", "math_mode", "tolerance"), "search controls")
    normalized_search = {"screen_rounds": _integer(search.get("screen_rounds", 2), "screen rounds", maximum=5),
                         "confirm_rounds": _integer(search.get("confirm_rounds", 5), "confirmation rounds", minimum=5, maximum=100)}
    if "math_mode" in search and search["math_mode"] is not None:
        normalized_search["math_mode"] = capture_api.validate_math_mode(search["math_mode"])
    if "tolerance" in search and search["tolerance"] is not None:
        normalized_search["tolerance"] = capture_api.normalize_tolerance(search["tolerance"])
    value["search"] = normalized_search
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


def _final_inventory(final, recorded=None):
    """Evidence under final/, without the two isolated engine build trees.

    Both trees come from the same recipe, which may create symlinks, and each has
    its own build receipt. Terminal receipts written before the baseline tree was
    skipped too list its files; those are still checked in full.
    """
    engine = Path(final) / "engine"
    skip = {engine / "build", engine / "baseline-build"}
    if isinstance(recorded, dict) and any(name.startswith("engine/baseline-build/") for name in recorded):
        skip.remove(engine / "baseline-build")
    return _inventory(final, skip=skip)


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


def _fsync_dir(directory):
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _heartbeat_elapsed(root, identity, started, lock):
    """Atomically refresh active_seconds in active-elapsed.json during long phases."""
    temp = root / "active-elapsed.json.hb"
    target = root / "active-elapsed.json"
    with lock:
        if temp.is_symlink() or target.is_symlink():
            raise ValueError("elapsed accounting drift")
        payload = _bytes({"identity": identity, "active_seconds": max(0.0, time.monotonic() - started)})
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except BaseException:
            os.close(fd)
            raise
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)
        _fsync_dir(root)

@contextmanager
def _active_elapsed(root, identity, started, resume):
    """Checkpoint active invocation time, never the wall time between invocations."""
    pending = root / "active-elapsed.json"
    if pending.is_symlink() or (pending.exists() and not pending.is_file()):
        raise ValueError("elapsed accounting drift")
    stale_temps = [root / "active-elapsed.json.pending", root / "active-elapsed.json.hb",
                   *root.glob("elapsed-*.json.pending")]
    for temp in stale_temps:
        if temp.is_symlink():
            raise ValueError("elapsed accounting drift")
        if temp.exists():
            if not resume:
                raise ValueError("unfinished elapsed accounting cannot be resumed")
            temp.unlink()
            _fsync_dir(root)
    checkpoints = sorted(root.glob("elapsed-*.json"))
    elapsed = 0.0
    completed = 0
    for index, path in enumerate(checkpoints):
        if path.is_symlink() or not path.is_file():
            raise ValueError("elapsed accounting drift")
        record = _fields(_json(path.read_bytes()), ("identity", "elapsed_seconds", "completed_rounds"),
                         name="elapsed accounting")
        seconds = record["elapsed_seconds"]
        count = record["completed_rounds"]
        if (path.name != f"elapsed-{index:03d}.json" or record["identity"] != identity
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < elapsed
                or type(count) is not int or count < completed):
            raise ValueError("elapsed accounting drift")
        elapsed, completed = seconds, count
    round_paths = sorted(root.glob("round-*.json"))
    for index, path in enumerate(round_paths):
        if path.is_symlink() or not path.is_file() or path.name != f"round-{index:03d}.json":
            raise ValueError("elapsed accounting drift")
    if len(round_paths) < completed:
        raise ValueError("elapsed accounting drift")
    if pending.exists():
        if not resume:
            raise ValueError("unfinished elapsed accounting cannot be resumed")
        record = _fields(_json(pending.read_bytes()), ("identity",), ("active_seconds", "started_unix"),
                         name="active elapsed")
        if record["identity"] != identity:
            raise ValueError("elapsed accounting drift")
        completed_floor = 0.0
        for path in round_paths[completed:]:
            receipt = _json(path.read_bytes())
            secs = receipt.get("elapsed_seconds", 0.0)
            if type(secs) in (int, float) and math.isfinite(secs) and secs > 0:
                completed_floor += secs
        if "active_seconds" in record:
            heartbeat = record["active_seconds"]
            if type(heartbeat) not in (int, float) or not math.isfinite(heartbeat) or heartbeat < 0:
                raise ValueError("elapsed accounting drift")
            recovered = max(float(heartbeat), completed_floor)
        else:
            wall_now = getattr(time, "time", None)
            wall_age = max(0.0, wall_now() - pending.stat().st_mtime) if wall_now is not None else 0.0
            recovered = max(completed_floor, wall_age)
        _atomic(root / f"elapsed-{len(checkpoints):03d}.json",
                {"identity": identity, "elapsed_seconds": elapsed + recovered,
                 "completed_rounds": len(round_paths)})
        pending.unlink()
        _fsync_dir(root)
        elapsed = elapsed + recovered
        completed = len(round_paths)
        checkpoints = sorted(root.glob("elapsed-*.json"))
    if resume and not checkpoints:
        raise ValueError("partial optimization lacks cumulative elapsed accounting")
    if completed != len(round_paths):
        raise ValueError("round receipts lack completed elapsed accounting")
    _atomic(pending, {"identity": identity, "active_seconds": 0.0})
    try:
        yield elapsed
    finally:
        # This runs even if receipt publication succeeded and its caller was
        # interrupted before registering the round in memory. A killed process
        # leaves active-elapsed.json with its latest monotonic heartbeat.
        _atomic(root / f"elapsed-{len(checkpoints):03d}.json",
                {"identity": identity, "elapsed_seconds": elapsed + max(0.0, time.monotonic() - started),
                 "completed_rounds": len(list(root.glob("round-*.json")))})
        if pending.exists():
            pending.unlink()
        hb = root / "active-elapsed.json.hb"
        if hb.exists() and not hb.is_symlink():
            hb.unlink()
        _fsync_dir(root)

class _Budget:
    def __init__(self, root, limits, elapsed=0):
        self.root, self.limits = root, limits
        self.deadline = time.monotonic() + max(0, limits["total_seconds"] - elapsed)
        self.lock = threading.Lock()

    def _remaining(self, deadline=None):
        remaining = min(self.deadline, deadline or self.deadline) - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("optimization time budget exhausted")
        return remaining

    def check(self, directory=None, deadline=None, maximum=None):
        self._remaining(deadline)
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
    def guard(self, directory, deadline, maximum, *, timed_work=False):
        """Enforce the budgets while the body runs.

        With timed_work the only interruption is one alarm at the deadline, and the
        byte budgets are checked before and after the body: the handler runs on the
        thread that takes the timestamps, so a scan of the output tree would be
        measured as latency.
        """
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
            if not timed_work:
                self.check(directory, deadline, maximum)
            remaining = self._remaining(deadline)
            signal.setitimer(signal.ITIMER_REAL, remaining if timed_work else 0.05)

        self.check(directory, deadline, maximum)
        remaining = self._remaining(deadline)
        signal.signal(signal.SIGALRM, alarm)
        signal.setitimer(signal.ITIMER_REAL, remaining if timed_work else 0.05)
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
    for key in ("provenance", "replay_source"):
        if key in manifest["target"]:
            refs.append(manifest["target"][key])
    if "diagnostics" in manifest and "translation_unit" in manifest["diagnostics"]:
        refs.append(manifest["diagnostics"]["translation_unit"])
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
            # Retain even malformed/error bodies atomically, bounded to the declared cap.
            part = destination.with_name(destination.name + ".part")
            with part.open("xb") as stream:
                os.chmod(part, 0o600)
                stream.write(data[:maximum])
                stream.flush()
                os.fsync(stream.fileno())
            if destination.exists():
                part.unlink()
                raise ValueError("immutable response already exists: " + str(destination))
            os.replace(part, destination)
            _fsync_dir(destination.parent)
        if len(data) > maximum:
            raise ValueError("generation response byte budget exceeded (retained prefix)")
        if response.status != 200:
            raise adapter._HTTPStatusError(response.status, data)
        return _json(data)


@contextmanager
def _defer_cancellation():
    # Python handlers only: blocked signal masks would be inherited by children.
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM)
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
        self.resume = False
        self.heartbeat = None

    def _next_log_path(self):
        base = self.directory / "server.log"
        if base.is_symlink():
            raise _ResumeIntegrityError("unfinished generation server log symlink")
        if not self.resume or not base.exists():
            return base
        index = 0
        while True:
            candidate = self.directory / f"server-resume-{index:03d}.log"
            if candidate.is_symlink():
                raise _ResumeIntegrityError("unfinished generation server log symlink")
            if not candidate.exists():
                return candidate
            index += 1

    def __enter__(self):
        try:
            adapter._port_free(self.endpoint)
        except ValueError as exc:
            raise _EndpointOccupied(
                str(exc) + ". If an earlier run was killed, its proposer may still be running: stop the process on port "
                + str(self.endpoint.port) + ", then run the same command with --resume") from exc
        launch = self.proposer["launch"]
        log_path = self._next_log_path()
        try:
            with log_path.open("xb") as log:
                os.fchmod(log.fileno(), 0o600)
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
        if self.resume:
            while True:
                prefix = "warmup-%03d" % warmup_index
                req_p = self.directory / (prefix + "-request.json")
                resp_p = self.directory / (prefix + "-response.json")
                if req_p.is_symlink() or resp_p.is_symlink():
                    raise _ResumeIntegrityError("unfinished generation warmup symlink")
                if not req_p.exists() and not resp_p.exists():
                    break
                warmup_index += 1
        last_heartbeat = time.monotonic()
        while time.monotonic() < deadline:
            if self.heartbeat is not None and time.monotonic() - last_heartbeat >= 5.0:
                self.heartbeat()
                last_heartbeat = time.monotonic()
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
                            os.fchmod(stream.fileno(), 0o600)
                            stream.write(_bytes(request))
                        response = _http(self.endpoint, "POST", "/chat/completions", request, deadline, maximum,
                                         self.directory / (prefix + "-response.json"))
                        if not isinstance(response, dict):
                            raise ValueError("warmup response must be an object")
                        adapter._completion(response, self.proposer["model"])
                        self.timings["startup_seconds"] = time.monotonic() - self.started
                        if self.heartbeat is not None:
                            self.heartbeat()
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
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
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
                    except PermissionError:  # macOS: only processes that exited but are not collected yet
                        pass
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
    compiled_backend = None
    try:
        probe_text = "int main() { return 0; }\n"
        ref_probe = list(tokenizer.encode(probe_text, add_special_tokens=False))
        backend_tok = getattr(tokenizer, "backend_tokenizer", None)
        if backend_tok is not None and callable(getattr(backend_tok, "compile", None)):
            if callable(getattr(backend_tok, "no_truncation", None)):
                backend_tok.no_truncation()
            elif getattr(backend_tok, "truncation", None) is not None:
                backend_tok.truncation = None
            if callable(getattr(backend_tok, "no_padding", None)):
                backend_tok.no_padding()
            elif getattr(backend_tok, "padding", None) is not None:
                backend_tok.padding = None
            cand = backend_tok.compile()
            if hasattr(cand, "encode") and list(cand.encode(probe_text, add_special_tokens=False).ids) == ref_probe:
                compiled_backend = cand
    except Exception:
        compiled_backend = None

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
                if compiled_backend is not None and hasattr(compiled_backend, "encode"):
                    prefill_ids = compiled_backend.encode(prefill, add_special_tokens=False).ids
                else:
                    prefill_ids = tokenizer.encode(prefill, add_special_tokens=False)
                tokens = list(tokens) + list(prefill_ids)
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


def _header_key(function_source):
    clean = strip_comments(function_source)
    tokens = _proposal_tokens(clean)
    opening = next((i for i, token in enumerate(tokens) if token.value == "{" and not token.literal), None)
    if opening is None:
        raise ValueError("missing function body")
    return tuple((token.value, token.literal) for token in tokens[:opening])


def _current_state(source, scope, rounds, *, replay_source=None, replay_scope=None):
    chosen = _selected(rounds)
    if chosen is None or chosen.get("screening_speedup", 0) <= 1:
        return source, scope, replay_source, replay_scope
    reference = chosen.get("overlay_source", chosen["candidate"]["source"])
    ref_path = Path(reference["path"])
    if ref_path.is_symlink() or not ref_path.is_file():
        raise ValueError("best training candidate source identity drift")
    candidate_bytes = ref_path.read_bytes()
    if _sha(candidate_bytes) != reference["sha256"]:
        raise ValueError("best training candidate source identity drift")
    if len(candidate_bytes) > scope["max_source_bytes"]:
        raise ValueError("best training candidate exceeds source budget")
    current_source = candidate_bytes.decode("utf-8")
    _, current_scope = extract_applied_bodies(source, scope, current_source)
    current_replay_source = replay_source
    current_replay_scope = replay_scope
    if replay_source is not None:
        replay_ref = chosen["candidate"]["source"]
        replay_path = Path(replay_ref["path"])
        if replay_path.is_symlink() or not replay_path.is_file():
            raise ValueError("best training replay candidate source identity drift")
        replay_bytes = replay_path.read_bytes()
        if _sha(replay_bytes) != replay_ref["sha256"]:
            raise ValueError("best training replay candidate source identity drift")
        if len(replay_bytes) > replay_scope["max_source_bytes"]:
            raise ValueError("best training replay candidate exceeds source budget")
        current_replay_source = replay_bytes.decode("utf-8")
        _, current_replay_scope = extract_applied_bodies(replay_source, replay_scope, current_replay_source)
    return current_source, current_scope, current_replay_source, current_replay_scope


def _validated_best_functions(source, scope, current_source, current_scope):
    if current_source is source and current_scope is scope:
        return [strip_comments(fn) for fn in target_functions(source, scope)]
    functions = target_functions(current_source, current_scope)
    baseline_functions = target_functions(source, scope)
    modified = [cand_fn for cand_fn, base_fn in zip(functions, baseline_functions) if cand_fn != base_fn]
    if modified:
        fenced = "\n\n".join("```metal\n" + fn + "\n```" for fn in modified)
        apply_functions(fenced, source, scope)
    return [strip_comments(fn) for fn in functions]


def _best_functions(source, scope, rounds):
    current_source, current_scope, _, _ = _current_state(source, scope, rounds)
    return _validated_best_functions(source, scope, current_source, current_scope)


def _best_function(source, scope, rounds):
    return _best_functions(source, scope, rounds)[0]
def _best_source(manifest, rounds):
    """Frozen source file whose function the next prompt actually contains."""
    chosen = _selected(rounds)
    use_overlay = ("diagnostics" in manifest and "translation_unit" in manifest["diagnostics"])
    if chosen is None or chosen.get("screening_speedup", 0) <= 1:
        if not use_overlay and "replay_source" in manifest["target"]:
            return Path(manifest["target"]["replay_source"]["path"])
        return Path(manifest["target"]["source"]["path"])
    if use_overlay and "overlay_source" in chosen:
        return Path(chosen["overlay_source"]["path"])
    return Path(chosen["candidate"]["source"]["path"])


def _generate(manifest, source, history, iteration, directory, budget, deadline,
              *, replay_source=None, resume_generation=False, heartbeat=None):
    proposer = manifest["proposer"]
    count = manifest["candidates_per_iteration"]
    maximum = manifest["budgets"]["generation_bytes"]
    response_maximum = min(2 * 1024**2, max(64 * 1024, (maximum - _RESERVE) // (4 * count + 4)))
    attempts = [{"id": f"r{iteration:03d}-c{index:02d}", "status": "generation_failed", "errors": []}
                for index in range(count)]
    requests = []
    server = _OwnedServer(proposer, directory)
    server.resume = resume_generation
    server.heartbeat = heartbeat
    started = time.monotonic()
    failure = None
    counter = _token_counter(proposer)
    replay_scope = manifest["target"].get("replay_scope")
    current_source, current_scope, current_replay_source, current_replay_scope = _current_state(
        source, manifest["scope"], history, replay_source=replay_source, replay_scope=replay_scope)
    functions = _validated_best_functions(source, manifest["scope"], current_source, current_scope)
    digest = manifest["context"]
    facts = None
    if "diagnostics" in manifest:
        evidence_path = _best_source(manifest, history)
        diag_args = dict(manifest["diagnostics"])
        if "translation_unit" in diag_args:
            diag_args["translation_unit"] = diag_args["translation_unit"]["path"]
        evidence = engine_diagnostics.air_evidence(evidence_path, **diag_args)
        if heartbeat is not None:
            heartbeat()
        facts = engine_diagnostics.air_facts(evidence)
        lines = engine_diagnostics.digest_lines(evidence)
        first = next((line.strip() for line in digest.splitlines() if line.strip()), "")
        digest = "\n".join([first, *lines])
        air_payload = json.dumps({
            "source": str(evidence_path), "sha256": _sha(evidence_path.read_bytes()),
            "ok": evidence.get("ok") is True, "lines": lines,
            "error": evidence.get("error")}, sort_keys=True).encode()
        air_path = directory.parent / "air-evidence.json"
        if resume_generation and air_path.exists():
            if air_path.is_symlink() or air_path.read_bytes() != air_payload:
                raise _ResumeIntegrityError("unfinished generation air-evidence drift")
        else:
            budget.save(air_path, air_payload)
    tried = compact_feedback(history)
    # Reserve engine-added generation markers; verify actual reported usage too.
    prompt_limit = proposer["max_prompt_tokens"] - 32
    def _apply_both(text):
        candidate = apply_functions(text, current_source, current_scope)
        replay_candidate = (apply_functions(text, current_replay_source, current_replay_scope)
                            if current_replay_source is not None else None)
        return candidate, replay_candidate

    def generate(index):
        attempt = attempts[index]
        try:
            if requests[index] is None:
                return None
            resp_path = directory / (attempt["id"] + "-response.json")
            if resume_generation and resp_path.exists():
                if resp_path.is_symlink() or not resp_path.is_file():
                    raise _ResumeIntegrityError("unfinished generation response drift")
                try:
                    response = _json(resp_path.read_bytes())
                except (ValueError, OSError) as exc:
                    raise _ResumeIntegrityError("unfinished generation response drift") from exc
                attempt["reused_generation"] = True
            else:
                response = _http(server.endpoint, "POST", "/chat/completions", requests[index], deadline,
                                 response_maximum, resp_path)
                if heartbeat is not None:
                    heartbeat()
            usage, text, finish = _generation_text(response, proposer)
            attempt["usage"] = usage
            attempt["status"] = "rejected"
            try:
                candidate, replay_candidate = _apply_both(text)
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
                rescue_req_path = directory / (attempt["id"] + "-rescue-request.json")
                rescue_resp_path = directory / (attempt["id"] + "-rescue-response.json")
                if resume_generation and rescue_req_path.exists():
                    if rescue_req_path.is_symlink() or _json(rescue_req_path.read_bytes()) != rescue:
                        raise _ResumeIntegrityError("unfinished generation rescue request drift")
                else:
                    budget.save(rescue_req_path, rescue)
                if resume_generation and rescue_resp_path.exists():
                    if rescue_resp_path.is_symlink() or not rescue_resp_path.is_file():
                        raise _ResumeIntegrityError("unfinished generation rescue response drift")
                    try:
                        response = _json(rescue_resp_path.read_bytes())
                    except (ValueError, OSError) as exc:
                        raise _ResumeIntegrityError("unfinished generation rescue response drift") from exc
                else:
                    response = _http(server.endpoint, "POST", "/chat/completions", rescue, deadline,
                                     response_maximum, rescue_resp_path)
                    if heartbeat is not None:
                        heartbeat()
                rescue_usage, text, _ = _generation_text(response, proposer)
                attempt["rescue_usage"] = rescue_usage
                if not text.lstrip().startswith("```metal"):
                    text = "```metal\n" + text
                candidate, replay_candidate = _apply_both(text)
                attempt["rescued"] = True
            digest_source = replay_candidate if replay_candidate is not None else candidate
            attempt.update(status="proposed", source_sha256=_sha(digest_source.encode()))
            return (candidate, replay_candidate)
        except _RoundAborted:
            raise
        except _ERRORS as exc:
            attempt["errors"].append(str(exc)[:4096])
            return None

    candidates = [None] * count
    try:
        with budget.guard(directory, deadline, maximum):
            for index, attempt in enumerate(attempts):
                try:
                    hypothesis = hypothesis_for(iteration, index, facts)
                    if len(functions) == 1:
                        messages, tokens = fit_messages(
                            functions[0], digest, tried, hypothesis,
                            lambda messages: counter(messages, reasoning_effort=proposer["request"]["reasoning_effort"]),
                            prompt_limit)
                    else:
                        messages, tokens = fit_multi_messages(
                            functions, digest, tried, hypothesis,
                            lambda messages: counter(messages, reasoning_effort=proposer["request"]["reasoning_effort"]),
                            prompt_limit)
                    seed = proposer["request"]["seed"] + iteration * count + index
                    request = {**proposer["request"], "model": proposer["model"], "stream": False,
                               "seed": seed, "messages": messages}
                    attempt.update(hypothesis=hypothesis, seed=seed, prompt_tokens=tokens)
                    req_path = directory / (attempt["id"] + "-request.json")
                    if resume_generation and req_path.exists():
                        if req_path.is_symlink() or _json(req_path.read_bytes()) != request:
                            raise _ResumeIntegrityError("unfinished generation request identity drift")
                    else:
                        budget.save(req_path, request)
                    requests.append(request)
                except _RoundAborted:
                    raise
                except ValueError as exc:
                    attempt["errors"].append(str(exc)[:4096])
                    attempt["status"] = "generation_failed"
                    requests.append(None)
            needs_server = False
            for index in range(count):
                if requests[index] is None:
                    continue
                resp_path = directory / (attempts[index]["id"] + "-response.json")
                if resume_generation and resp_path.exists():
                    if resp_path.is_symlink() or not resp_path.is_file():
                        raise _ResumeIntegrityError("unfinished generation response drift")
                    try:
                        cached_resp = _json(resp_path.read_bytes())
                    except (ValueError, OSError) as exc:
                        raise _ResumeIntegrityError("unfinished generation response drift") from exc
                    try:
                        _, cached_text, cached_finish = _generation_text(cached_resp, proposer)
                    except ValueError:
                        continue
                    if cached_finish == "length":
                        try:
                            _apply_both(cached_text)
                        except ValueError:
                            rescue_resp = directory / (attempts[index]["id"] + "-rescue-response.json")
                            if rescue_resp.is_symlink():
                                raise _ResumeIntegrityError("unfinished generation rescue response drift")
                            if not rescue_resp.is_file():
                                needs_server = True
                                break
                else:
                    needs_server = True
                    break
            with ThreadPoolExecutor(max_workers=proposer["concurrency"]) as pool:
                if needs_server:
                    with server:
                        server.ready(deadline, response_maximum)
                        requests_started = time.monotonic()
                        futures = [pool.submit(generate, index) for index in range(count)]
                        candidates = [future.result() for future in futures]
                        server.timings["requests_seconds"] = time.monotonic() - requests_started
                else:
                    requests_started = time.monotonic()
                    futures = [pool.submit(generate, index) for index in range(count)]
                    candidates = [future.result() for future in futures]
                    server.timings["requests_seconds"] = time.monotonic() - requests_started
    except _RoundAborted:
        raise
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


def _thermal_retryable(result, *, last=False):
    """Whether heat alone kept some candidate from a result, so that another attempt can help it.

    A candidate that also failed for another reason stays failed: heat must not buy it a second
    chance. The last attempt is kept if anything else failed too; its remaining rows are valid.
    """
    if not _authoritative(result) or result.get("errors"):
        return False
    groups = [candidate.get("cases", []) for candidate in result.get("candidates", [])]
    groups.append(result.get("confirmation", []))  # All rows of the one finalist.
    thermal = [[row.get("retryable_thermal") is True for row in rows if row.get("ok") is not True] for rows in groups]
    hot = [all(failures) for failures in thermal if failures]
    return bool(hot) and (all(hot) if last else any(hot))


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
            elif observed != result or _thermal_retryable(result, last=True):
                raise ValueError("selected thermal retry receipt drift")
    return result


def _run_search(manifest, candidates, cases, directory, budget, deadline, maximum, *, screen_only=False):
    search = directory / "search"
    search.mkdir(mode=0o700)
    for index in range(3):
        budget.check()
        started = time.monotonic()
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
        if screen_only:
            request["screen_only"] = True
        path = attempt / "search-manifest.json"
        budget.save(path, request)
        with budget.guard(directory, deadline, maximum):
            result = capture_search.run_capture_search(path, attempt / "replay")
        receipt = attempt / "replay" / "search.json"
        if not receipt.is_file() or _json(receipt.read_bytes()) != result:
            raise ValueError("capture search did not publish its actual result")
        if (result.get("screen_only", False) is not screen_only
                or (screen_only and (result.get("confirmation") or result.get("confirmed_kernel_candidate")))):
            raise ValueError("capture search mode mismatch")
        # Discard the entire thermal-invalid attempt, never cherry-pick its
        # favorable samples or retry a valid-but-slow measurement.
        # Without time for another attempt, keep a batch that has valid rows.
        now = time.monotonic()
        last = index == 2 or min(deadline, budget.deadline) - now < now - started
        if _thermal_retryable(result, last=last):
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


def _finalize(manifest, finalist, directory, budget, *, overlay_source=None):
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
    overlay_ref = overlay_source or finalist["source"]
    overlay_path = Path(overlay_ref["path"])
    if overlay_path.is_symlink() or not overlay_path.is_file() or _sha(overlay_path.read_bytes()) != overlay_ref["sha256"]:
        raise ValueError("finalist overlay source identity drift")
    overlay[target] = {"source": str(overlay_path), "before_sha256": config["preimage_sha256"]}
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
    with budget.guard(directory, budget.deadline, manifest["budgets"]["total_bytes"], timed_work=True):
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
                                  "served temporal drift exceeds five percent",
                                  "served thermal or power state is unavailable or unsuitable")


def _published_search_failure(result):
    """A rejected training search must still have a complete, authoritative receipt."""
    return (result.get("kind") == "capture_candidate_search" and result.get("ok") is False
            and result.get("screen_only") is True and result.get("publication_complete") is True
            and result.get("database_authority") == "evidence_only" and bool(result.get("errors")))


def _training_complete(rounds):
    """Allow a failed proposal batch or failed search alongside usable training.

    Budget, artifact and integrity errors still invalidate the run. A failed
    batch never contributes a candidate, even if it retained partial results.
    """
    if any(r["errors"] for r in rounds) and _selected(rounds) is None:
        # An incomplete campaign cannot establish that there was no gain.
        return False
    for receipt in rounds:
        errors = receipt["errors"]
        if not errors:
            continue
        generation = receipt.get("generation", {})
        if (errors == generation.get("errors") and not receipt.get("search")
                and not any("candidate" in a for a in receipt["attempts"])
                and (not generation.get("owned_process_started") or generation.get("owned_process_exited"))):
            continue
        if (len(errors) == 1 and errors[0].startswith("training capture search failed: ")
                and receipt.get("search", {}).get("published_failure") is True):
            continue
        return False
    return True


def _selected(rounds):
    valid = [attempt for receipt in rounds if not receipt["errors"] for attempt in receipt["attempts"]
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
        if (result is not None and request.get("screen_only", False) is not result.get("screen_only", False)):
            raise ValueError("round search mode drift")
        if (request["candidates"] != candidates or request["cases"] != manifest["cases"]
                or request.get("math_mode") != manifest["search"].get("math_mode")
                or request.get("tolerance") != manifest["search"].get("tolerance")):
            raise ValueError("round candidate/case decision drift")
    elif result is not None:
        raise ValueError("search receipt has no retained request")
    has_replay = "replay_source" in manifest["target"]
    if has_replay:
        base_overlay = Path(manifest["target"]["source"]["path"]).read_bytes().decode("utf-8")
        base_replay = Path(manifest["target"]["replay_source"]["path"]).read_bytes().decode("utf-8")
        o_headers = [_header_key(fn) for fn in target_functions(base_overlay, manifest["scope"])]
        r_headers = [_header_key(fn) for fn in target_functions(base_replay, manifest["target"]["replay_scope"])]
        base_o_bodies, _ = extract_applied_bodies(base_overlay, manifest["scope"], base_overlay)
        base_r_bodies, _ = extract_applied_bodies(base_replay, manifest["target"]["replay_scope"], base_replay)
        base_o_map = dict(zip(o_headers, base_o_bodies))
        base_r_map = dict(zip(r_headers, base_r_bodies))
    dir_root = directory.resolve(strict=True)
    for attempt in receipt["attempts"]:
        if "candidate" in attempt:
            if attempt.get("source_sha256") != attempt["candidate"]["source"]["sha256"]:
                raise ValueError("round candidate source identity drift")
            if has_replay:
                overlay_ref = attempt.get("overlay_source")
                if not isinstance(overlay_ref, dict) or set(overlay_ref) != {"path", "sha256"}:
                    raise ValueError("round candidate missing overlay_source")
                overlay_path = Path(overlay_ref["path"])
                if overlay_path.is_symlink() or not overlay_path.is_file() or dir_root not in overlay_path.resolve(strict=True).parents:
                    raise ValueError("round candidate overlay source escapes round directory")
                overlay_bytes = overlay_path.read_bytes()
                if _sha(overlay_bytes) != overlay_ref["sha256"]:
                    raise ValueError("round candidate overlay source identity drift")
                cand_path = Path(attempt["candidate"]["source"]["path"])
                if cand_path.is_symlink() or not cand_path.is_file() or dir_root not in cand_path.resolve(strict=True).parents:
                    raise ValueError("round candidate source escapes round directory")
                cand_bytes = cand_path.read_bytes()
                if _sha(cand_bytes) != attempt["candidate"]["source"]["sha256"]:
                    raise ValueError("round candidate source identity drift")
                o_text, c_text = overlay_bytes.decode("utf-8"), cand_bytes.decode("utf-8")
                try:
                    o_bodies, _ = extract_applied_bodies(base_overlay, manifest["scope"], o_text)
                    r_bodies, _ = extract_applied_bodies(base_replay, manifest["target"]["replay_scope"], c_text)
                except ValueError as exc:
                    raise ValueError("round candidate overlay/replay span drift") from exc
                o_map = dict(zip(o_headers, o_bodies))
                r_map = dict(zip(r_headers, r_bodies))
                if set(o_map) != set(r_map):
                    raise ValueError("round candidate overlay/replay function body mismatch")
                for h in o_map:
                    if o_map[h] != r_map[h] and not (o_map[h] == base_o_map[h] and r_map[h] == base_r_map[h]):
                        raise ValueError("round candidate overlay/replay function body mismatch")
            elif "overlay_source" in attempt:
                raise ValueError("unexpected overlay_source without replay_source")
        elif "overlay_source" in attempt:
            raise ValueError("unexpected overlay_source without candidate")
    derived = ("evidence", "artifact_sha256", "repeated_runtime_identity", "screening_speedup")
    expected = _json(_bytes(receipt["attempts"]))
    for attempt in expected:
        for key in derived:
            attempt.pop(key, None)
    _evidence(expected, result, runtime_seen)
    for stored, actual in zip(receipt["attempts"], expected):
        if any(stored.get(key) != actual.get(key) for key in derived):
            raise ValueError("round ranking/evidence decision drift")
    if result is None and receipt.get("search"):
        raise ValueError("missing round search evidence")
    if result is not None:
        summary = receipt.get("search", {})
        if (summary.get("published_failure", False) is not _published_search_failure(result)
                or summary.get("ok") != (result.get("ok") is True)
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
        if (request.get("screen_only", False) is not False or held.get("screen_only", False) is not False
                or chosen is None or request["candidates"] != [chosen["candidate"]]
                or request["cases"] != manifest["held_out_cases"] or selected != ident
                or request.get("math_mode") != manifest["search"].get("math_mode")
                or request.get("tolerance") != manifest["search"].get("tolerance")):
            raise ValueError("terminal held-out selection drift")
    replay = held is not None and _authoritative(held) and held.get("confirmed_kernel_candidate") == ident
    noise_limited = held is not None and not replay and _noise_limited(held)
    measured = replay or noise_limited
    served_path = root / "final" / "engine" / "served" / "result.json"
    served = _json(served_path.read_bytes()) if served_path.is_file() else None
    if served is not None and chosen is not None and "finalization" in manifest:
        recipe_path = root / "final" / "engine" / "candidate-recipe.json"
        if recipe_path.is_symlink() or not recipe_path.is_file():
            raise ValueError("terminal finalization candidate recipe missing")
        candidate_recipe = _json(recipe_path.read_bytes())
        expected_ref = chosen.get("overlay_source") or chosen["candidate"]["source"]
        target_key = manifest["finalization"]["overlay_target"]
        overlay_entry = (candidate_recipe.get("overlay") or {}).get(target_key)
        if (not isinstance(overlay_entry, dict)
                or overlay_entry.get("source") != expected_ref["path"]
                or overlay_entry.get("before_sha256") != manifest["finalization"]["preimage_sha256"]
                or _sha(Path(overlay_entry["source"]).read_bytes()) != expected_ref["sha256"]):
            raise ValueError("terminal finalization overlay source drift")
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
        if (len(rounds) != manifest["iterations"] or not _training_complete(rounds)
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
    expected_mode = "typed_tolerance" if "tolerance" in manifest["search"] else "byte_exact"
    if report.get("correctness_mode") is not None and report.get("correctness_mode") != expected_mode:
        raise ValueError("terminal correctness mode drift")
    if "tolerance" in manifest["search"] and report.get("correctness_mode") != "typed_tolerance":
        raise ValueError("terminal correctness mode drift")
    if report.get("tolerance") != manifest["search"].get("tolerance"):
        raise ValueError("terminal tolerance drift")
    if report.get("math_mode") != manifest["search"].get("math_mode"):
        raise ValueError("terminal math_mode drift")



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
            if state_path.is_symlink() or not state_path.is_file():
                raise ValueError("optimization identity receipt is missing or invalid")
            identity = _json(state_path.read_bytes())
            raw_probe = Path(manifest_path).resolve(strict=True)
            if not raw_probe.is_file() or raw_probe.stat().st_size > 16 * 1024 * 1024 or _sha(raw_probe.read_bytes()) != identity.get("manifest_sha256"):
                raise ValueError("optimization manifest/source/input identity drift")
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
        resumable_round = None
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
                later = any((root / f"round-{j:03d}.json").exists() or (root / f"round-{j:03d}").exists()
                            for j in range(index + 1, manifest["iterations"]))
                generation_dir = directory / "generation"
                if (not resume or later or directory.is_symlink() or not directory.is_dir()
                        or (directory / "search").exists()
                        or generation_dir.is_symlink() or not generation_dir.is_dir()):
                    raise ValueError("unfinished round cannot be resumed without repeating work")
                resumable_round = index
                break
            else:
                break
        final_path = root / "optimization.json"
        if final_path.exists():
            report = _json(final_path.read_bytes())
            if report["identity"] != identity or report["rounds"] != rounds:
                raise ValueError("terminal receipt identity drift")
            if report.get("final_artifacts") != _final_inventory(root / "final", report.get("final_artifacts")):
                raise ValueError("final evidence content drift")
            _verify_terminal(report, rounds, manifest, root)
            return report
        if (root / "final").exists():
            raise ValueError("unfinished final confirmation cannot be resumed or retimed")
        budget = _Budget(root, manifest["budgets"], elapsed + time.monotonic() - started)
        report = {"version": 2, "kind": "local_optimization_coordinator", "ok": False, "identity": identity,
                  "accepted_optimization": False, "accepted_engine_improvement": False,
                  "confirmed_kernel_candidate": None, "selected_finalist": None, "rounds": rounds,
                  "correctness_mode": "typed_tolerance" if "tolerance" in manifest["search"] else "byte_exact",
                  "errors": [], "verdict": "NO_VERIFIED_GAIN", "limitations": [
                      "Training rounds screen only. Failed batches are excluded from finalist selection.",
                      "Held-out confirmation concerns captured GPU replay, never served performance.",
                      "Trusted launch/build recipes are not sandboxed; model output never supplies commands."]}
        if "tolerance" in manifest["search"]:
            report["tolerance"] = manifest["search"]["tolerance"]
            report["limitations"].append("Typed numeric tolerance applied to declared capture output buffers; not byte-exact.")
        if "math_mode" in manifest["search"]:
            report["math_mode"] = manifest["search"]["math_mode"]
        seen = {identity["source_sha256"]}
        replay_source = None
        if "replay_source" in manifest["target"]:
            replay_source = Path(manifest["target"]["replay_source"]["path"]).read_bytes().decode("utf-8")
            seen.add(manifest["target"]["replay_source"]["sha256"])
        runtime_seen = set()
        for receipt in rounds:
            seen.update(attempt["source_sha256"] for attempt in receipt["attempts"] if "source_sha256" in attempt)
            runtime_seen.update(attempt["artifact_sha256"] for attempt in receipt["attempts"] if "artifact_sha256" in attempt)
        heartbeat_lock = threading.Lock()
        def heartbeat():
            _heartbeat_elapsed(root, identity["manifest_sha256"], started, heartbeat_lock)
        try:
            for index in range(len(rounds), manifest["iterations"]):
                budget.check()
                if on_progress:
                    on_progress({"event": "batch_started", "batch": index + 1,
                                 "candidates": manifest["candidates_per_iteration"]})
                if _inputs(manifest, identity_cache) != inputs:
                    raise ValueError("input identity drift before round")
                directory = root / f"round-{index:03d}"
                resuming_round = (index == resumable_round)
                if not resuming_round:
                    directory.mkdir(mode=0o700)
                round_started = time.monotonic()
                deadline = min(budget.deadline, round_started + manifest["budgets"]["iteration_seconds"])
                receipt = {"iteration": index, "identity": identity["manifest_sha256"], "attempts": [],
                           "accepted_optimization": False, "errors": []}
                result = None
                try:
                    generation = directory / "generation"
                    if resuming_round:
                        for stale_part in generation.glob("*.part"):
                            if stale_part.is_symlink():
                                raise _ResumeIntegrityError("unfinished generation artifact symlink")
                            stale_part.unlink()
                    else:
                        generation.mkdir(mode=0o700)
                    attempts, candidates, lifecycle = _generate(
                        manifest, source, rounds, index, generation, budget,
                        min(deadline, time.monotonic() + manifest["budgets"]["generation_seconds"]),
                        replay_source=replay_source, resume_generation=resuming_round, heartbeat=heartbeat)
                    heartbeat()
                    receipt.update(attempts=attempts, generation=lifecycle)
                    if not any(candidate is not None for candidate in candidates):
                        receipt["errors"].extend(lifecycle["errors"])
                    admitted = []
                    for attempt, candidate_pair in zip(attempts, candidates):
                        if candidate_pair is None:
                            continue
                        candidate, replay_candidate = candidate_pair
                        digest = attempt["source_sha256"]
                        if digest in seen:
                            attempt.update(status="duplicate", errors=attempt["errors"] + ["source identity already attempted; no repeat timing"])
                            continue
                        seen.add(digest)
                        overlay_path = directory / (attempt["id"] + ".metal")
                        overlay_bytes = candidate.encode()
                        if resuming_round and overlay_path.exists():
                            if overlay_path.is_symlink() or overlay_path.read_bytes() != overlay_bytes:
                                raise _ResumeIntegrityError("unfinished round candidate content drift")
                        else:
                            budget.save(overlay_path, overlay_bytes)
                        if replay_candidate is not None:
                            replay_path = directory / (attempt["id"] + "-replay.metal")
                            replay_bytes = replay_candidate.encode()
                            if resuming_round and replay_path.exists():
                                if replay_path.is_symlink() or replay_path.read_bytes() != replay_bytes:
                                    raise _ResumeIntegrityError("unfinished round replay candidate content drift")
                            else:
                                budget.save(replay_path, replay_bytes)
                            spec = {"id": attempt["id"], "hypothesis": attempt["hypothesis"],
                                    "source": {"path": str(replay_path), "sha256": digest}}
                            attempt["overlay_source"] = {"path": str(overlay_path), "sha256": _sha(overlay_bytes)}
                        else:
                            spec = {"id": attempt["id"], "hypothesis": attempt["hypothesis"],
                                    "source": {"path": str(overlay_path), "sha256": digest}}
                        if "provenance" in manifest["target"]:
                            spec["provenance"] = manifest["target"]["provenance"]
                        attempt.update(status="evaluated", candidate=spec)
                        admitted.append(spec)
                    if admitted:
                        search_started = time.monotonic()
                        result = _run_search(manifest, admitted, manifest["cases"], directory, budget,
                                             deadline, manifest["budgets"]["iteration_bytes"], screen_only=True)
                        heartbeat()
                        receipt["search"] = {"ok": result.get("ok") is True, "receipt": str(directory / "search" / "search.json"),
                                             "exploratory_confirmed_candidate": result.get("confirmed_kernel_candidate")}
                        _evidence(attempts, result, runtime_seen)
                        receipt["search"]["pruned_replay_bytes"] = _prune_replay(directory)
                        receipt["search"]["wall_seconds"] = time.monotonic() - search_started
                        receipt["search"]["resources"] = result.get("resources", {})
                        if not _authoritative(result):
                            receipt["search"]["published_failure"] = _published_search_failure(result)
                            receipt["errors"].append("training capture search failed: " + str(result.get("errors", []))[:4096])
                except _RoundAborted:
                    raise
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
            if not _training_complete(rounds):
                raise ValueError("one or more optimization rounds failed operationally")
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
                        finalize_kwargs = {"overlay_source": chosen["overlay_source"]} if "overlay_source" in chosen else {}
                        served = _finalize(manifest, finalist, final / "engine", budget, **finalize_kwargs)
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
            report["ok"] = True
        except _RoundAborted:
            raise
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
                report["final_artifacts"] = _final_inventory(final)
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
