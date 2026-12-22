"""Bounded candidate exploration; only fresh controlled replay can confirm a kernel."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import os
import re
import sqlite3
import stat
import statistics
import time
import uuid

from . import capture as api
from . import capture_provenance as provenance
from .capture_benchmark import (_controlled_compare_capture as controlled_compare_capture,
                                _evaluate as _evaluate_benchmark)
from .capture_corpus import (_Retention, _encoded, _finite, _fingerprint, _fingerprints,
                             _reference, _retain_candidate, _retain_capture)
from .engine_benchmark import _aggregate_uncertainty
from .measurement import _positive, validate_source

_ERRORS = (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError)



class _SearchRetention(_Retention):
    """Retain one private inode per content identity under a shared deadline."""
    def __init__(self, maximum, reserve, deadline=float("inf")):
        super().__init__(maximum, reserve)
        self.deadline = deadline
        self.content = {}
        self.copy_hits = 0
        self.accounted = set()
        self.integrity_hashes = 0
        self.integrity_hash_cache_hits = 0
        self.integrity_bytes_hashed = 0

    def digest(self, path):
        return api._sha(path, deadline=self.deadline)

    def incremental_bytes(self, sources):
        identities = set()
        for path, digest in sources.items():
            api._remaining(self.deadline)
            identity = (Path(path).stat().st_size, digest)
            if identity not in self.content:
                identities.add(identity)
        return sum(size for size, _ in identities)

    def copy(self, source, destination):
        source = Path(source)
        digest = self.digest(source)
        size = source.stat().st_size
        previous = self.content.get((size, digest))
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if previous is None:
            if size > self.maximum - self.used:
                raise ValueError("artifact exceeds remaining search byte budget")
            copied = 0
            actual = hashlib.sha256()
            try:
                with source.open("rb") as incoming, destination.open("xb") as outgoing:
                    destination.chmod(0o600)
                    while True:
                        api._remaining(self.deadline)
                        block = incoming.read(min(1024 * 1024, self.maximum - self.used + 1))
                        if not block:
                            break
                        if len(block) > self.maximum - self.used:
                            raise ValueError("search exceeds retained evidence byte budget")
                        outgoing.write(block)
                        actual.update(block)
                        self.used += len(block)
                        copied += len(block)
                if copied != size or actual.hexdigest() != digest or self.digest(source) != digest:
                    raise ValueError("artifact changed while retaining evidence")
            except BaseException:
                destination.unlink(missing_ok=True)
                self.used -= copied
                raise
            self.content[(size, digest)] = destination
        else:
            if self.digest(previous) != digest:
                raise ValueError("retained content cache changed")
            os.link(previous, destination)
            if self.digest(source) != digest:
                destination.unlink()
                raise ValueError("artifact changed while retaining cached evidence")
            self.copy_hits += 1
        prior = self.originals.get(source)
        if prior is not None and prior != digest:
            raise ValueError("artifact identity changed between cases")
        self.originals[source] = digest
        self.originals[destination.resolve()] = digest
        self.accounted.add(destination.resolve())
        return digest

    def unchanged(self):
        def signature(info):
            return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode)

        def tools_unchanged():
            for path, identity in self.tools.items():
                api._remaining(self.deadline)
                current = (str(path.resolve(strict=True)), str(path.readlink()) if path.is_symlink() else None)
                if current != identity:
                    raise ValueError("tool invocation alias changed: " + str(path))

        api._remaining(self.deadline)
        tools_unchanged()
        # Descriptors pin cached inodes. Eviction drops both descriptor and cache
        # entry; this bounds descriptors without ever reusing an unpinned inode.
        cache, paths = OrderedDict(), []
        try:
            for path, expected in self.originals.items():
                api._remaining(self.deadline)
                link = signature(path.lstat())
                if stat.S_ISLNK(link[-1]) and path not in self.tools:
                    raise ValueError("artifact path changed to a symlink: " + str(path))
                stream = os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb")
                retained = False
                try:
                    identity = signature(os.fstat(stream.fileno()))
                    if not stat.S_ISREG(identity[-1]) or signature(path.stat()) != identity:
                        raise ValueError("artifact path identity changed: " + str(path))
                    inode = identity[:2]
                    entry = cache.get(inode)
                    if entry is None:
                        digest = api._sha_stream(stream, deadline=self.deadline)
                        self.integrity_hashes += 1
                        self.integrity_bytes_hashed += identity[2]
                        if len(cache) == 64:
                            _, evicted = cache.popitem(last=False)
                            evicted[2].close()
                        cache[inode] = (identity, digest, stream)
                        retained = True
                    else:
                        if entry[0] != identity:
                            raise ValueError("artifact changed within integrity pass: " + str(path))
                        digest = entry[1]
                        cache.move_to_end(inode)
                        self.integrity_hash_cache_hits += 1
                    if (digest != expected or signature(os.fstat(stream.fileno())) != identity
                            or signature(path.stat()) != identity or signature(path.lstat()) != link):
                        raise ValueError("artifact changed during search: " + str(path))
                    paths.append((path, link, identity))
                finally:
                    if not retained:
                        stream.close()
            for path, link, identity in paths:
                api._remaining(self.deadline)
                if signature(path.lstat()) != link or signature(path.stat()) != identity:
                    raise ValueError("artifact path changed during integrity pass: " + str(path))
            tools_unchanged()
        finally:
            for _, _, stream in cache.values():
                stream.close()

    def save(self, path, value, *, deadline=None):
        super().save(path, value, deadline=self.deadline if deadline is None else deadline)
        self.accounted.add(Path(path).resolve())


class _GenerationBudget:
    """Bound workspace copies and monitor only owned compiler output trees."""
    def __init__(self, retention, root):
        self.retention = retention
        self.roots = {Path(root)}

    def add(self, root):
        root = Path(root)
        if not any(root.is_relative_to(existing) for existing in self.roots):
            self.roots.add(root)
        self.check()

    def pending(self):
        for root in self.roots:
            for path in root.rglob("*"):
                if path.is_file() and path.resolve() not in self.retention.accounted:
                    yield path

    def cleanup(self):
        # No hashing on terminal cleanup: unlink every unaccounted generated file.
        for path in self.pending():
            path.unlink(missing_ok=True)

    def check(self, extra=0):
        api._remaining(self.retention.deadline)
        used = extra
        if used > self.retention.maximum - self.retention.used:
            raise ValueError("generated evidence exceeds byte budget")
        for path in self.pending():
            api._remaining(self.retention.deadline)
            if path.is_symlink():
                raise ValueError("symlink in generated search evidence")
            used += path.stat().st_size
            if used > self.retention.maximum - self.retention.used:
                raise ValueError("generated evidence exceeds byte budget")
        return used

    def copy(self, source, destination):
        source, destination = Path(source), Path(destination)
        previous = destination.stat().st_size if destination.exists() else 0
        self.check(source.stat().st_size - previous)
        with source.open("rb") as incoming, destination.open("wb") as outgoing:
            destination.chmod(0o600)
            while True:
                api._remaining(self.retention.deadline)
                block = incoming.read(1024 * 1024)
                if not block:
                    break
                outgoing.write(block)
                self.check()

def _fields(value, allowed, required, name):
    api._object(value, name)
    if set(value) - set(allowed) or set(required) - set(value):
        raise ValueError("invalid " + name + " fields")
    return value


def _manifest(path):
    value = api._json(path)
    _finite(value)
    _fields(value, ("version", "cases", "candidates", "screen_rounds", "confirm_rounds", "screen_only", "budgets", "math_mode", "tolerance"),
            ("version", "cases", "candidates"), "search manifest")
    if type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("unsupported search manifest version")
    for name, maximum in (("cases", 16), ("candidates", 64)):
        rows = value[name]
        if not isinstance(rows, list) or not 1 <= len(rows) <= maximum:
            raise ValueError(name + " must be a nonempty bounded array")
        ids = set()
        for row in rows:
            api._object(row, name + " entry")
            ident = row.get("id")
            if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ident) or ident in ids:
                raise ValueError("invalid or duplicate " + name + " id")
            ids.add(ident)
            if name == "cases":
                _fields(row, ("id", "capture", "pipeline", "tolerance"), ("id", "capture", "pipeline"), "case")
                api._text(row["pipeline"], "pipeline")
                if "tolerance" in row and row["tolerance"] is not None:
                    row["tolerance"] = api.normalize_tolerance(row["tolerance"])
            else:
                _fields(row, ("id", "hypothesis", "source", "provenance", "prepared"),
                        ("id", "hypothesis"), "candidate")
                if ("source" in row) == ("prepared" in row) or ("prepared" in row and "provenance" in row):
                    raise ValueError("candidate requires source or prepared, exclusively")
                if len(api._text(row["hypothesis"], "hypothesis")) > 4096:
                    raise ValueError("hypothesis exceeds text budget")
            for key in ("capture", "source", "provenance", "prepared"):
                if key in row:
                    ref = _fields(row[key], ("path", "sha256"), ("path", "sha256"), key + " identity")
                    api._text(ref["path"], "artifact path")
                    if not isinstance(ref["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", ref["sha256"]):
                        raise ValueError("invalid artifact SHA-256")
    value = dict(value)
    if type(value.get("screen_only", False)) is not bool:
        raise ValueError("screen_only must be a boolean")
    value["screen_rounds"] = api._integer(value.get("screen_rounds", 2), "screen_rounds", 1, 5)
    value["confirm_rounds"] = api._integer(value.get("confirm_rounds", 5), "confirm_rounds", 5, 100)
    budgets = _fields(value.get("budgets", {}), ("max_seconds", "max_bytes"), (), "budgets")
    value["budgets"] = {"max_seconds": api._integer(budgets.get("max_seconds", 600), "max_seconds", 1, 3600),
                        "max_bytes": api._integer(budgets.get("max_bytes", 2 * 1024**3), "max_bytes", 1, 16 * 1024**3)}
    value["math_mode"] = api.validate_math_mode(value.get("math_mode"))
    value["tolerance"] = api.normalize_tolerance(value.get("tolerance"))
    return value


def _coverage(capture):
    rows = capture.get("checkpoints", [])
    if capture["scope"].get("oracle") != "per-step-known-allocations" or len(rows) != len(capture["steps"]):
        raise ValueError("every required case needs an intermediate checkpoint for every step")
    return {row["step"]: sum(image["expected"]["size_bytes"] for image in row["buffers"]) for row in rows}


class _ThermalStateError(ValueError):
    """Otherwise valid timing sampled outside a known nominal thermal state."""

    def __init__(self, previous):
        super().__init__("non-nominal GPU thermal state")
        self.previous = previous


def _sample(row, coverage, previous=0.0, *, timed=True):
    if (row.get("ok") is not True or row.get("correctness_eligible") is not True
            or row.get("reset_before_execute") is not True or row.get("mismatch_count") != 0
            or row.get("bytes_checked") != sum(coverage.values())):
        raise ValueError("execution reset or exact correctness coverage failed")
    checks = row.get("step_results", [])
    if (len(checks) != len(coverage) or any(type(check.get("step")) is not int
            or check.get("ok") is not True or check.get("mismatch_count") != 0
            or check.get("bytes_checked") != coverage.get(check["step"]) for check in checks)
            or len({check["step"] for check in checks}) != len(coverage)):
        raise ValueError("step oracle coverage mismatch")
    if not timed:
        return previous
    if row.get("timing_ok") is not True or not _positive(row.get("gpu_us")):
        raise ValueError("invalid GPU timing")
    commands = row.get("command_times", [])
    if len(commands) != len(coverage):
        raise ValueError("missing command timestamps")
    duration = 0.0
    for step, command in zip(sorted(coverage), commands):
        start, end = command.get("gpu_start_time"), command.get("gpu_end_time")
        if (type(command.get("step")) is not int or command["step"] != step
                or not _positive(start) or not _positive(end) or end <= start or start < previous):
            raise ValueError("invalid or overlapping command timestamps")
        duration += (end - start) * 1e6
        previous = end
    if not math.isclose(duration, row["gpu_us"], rel_tol=1e-5, abs_tol=0.01):
        raise ValueError("GPU duration contradicts command timestamps")
    states = [row.get(key) for key in ("thermal_state_before", "thermal_state_after")]
    if any(state not in ("nominal", "fair", "serious", "critical") for state in states):
        raise ValueError("unavailable GPU thermal state")
    if any(state != "nominal" for state in states):
        raise _ThermalStateError(previous)
    return previous


def _screen(row, rounds, coverage):
    if row.get("ok") is not True:
        raise ValueError(str(row.get("error", "native candidate failed")))
    _sample(row["correctness"], coverage, timed=False)
    obs_records = []
    if "observed_error" in row["correctness"]:
        obs_records.append(row["correctness"]["observed_error"])
    rows = row["ordered_samples"]
    if len(rows) != rounds * 4:
        raise ValueError("incomplete screening rounds")
    ratios, previous = [], 0.0
    thermal_error = None
    for r in range(rounds):
        pair = [[], []]
        for position, index in enumerate((0, 1, 1, 0) if r % 2 == 0 else (1, 0, 0, 1)):
            sample = rows[4 * r + position]
            if (any(type(sample.get(k)) is not int for k in ("round", "position", "candidate_index"))
                    or (sample.get("round"), sample.get("position"), sample.get("candidate_index"), sample.get("phase"))
                    != (r, position, index, "measurement")):
                raise ValueError("screening sample order is not complete ABBA/BAAB")
            try:
                previous = _sample(sample, coverage, previous)
            except _ThermalStateError as exc:
                thermal_error, previous = exc, exc.previous
            if "observed_error" in sample:
                obs_records.append(sample["observed_error"])
            pair[index].append(sample["gpu_us"])
        ratios.append(statistics.mean(pair[0]) / statistics.mean(pair[1]))
    if thermal_error is not None:
        raise thermal_error
    result = {"paired_ratios": ratios, "screening_speedup": math.exp(statistics.mean(map(math.log, ratios)))}
    if obs_records:
        result["observed_error"] = api.merge_observed_error(obs_records)
    return result

def _thermal_confirmation_only(result, rounds, coverage, *, expected_tolerance=None, expected_math_mode=None):
    """Revalidate all nonthermal gates; normalized copies never authorize a win."""
    if result.get("eligible") is not True and result.get("error") not in (
            "sample thermal state unavailable or non-nominal", "thermal state unavailable or non-nominal"):
        return False
    raw = result["raw"]
    benchmark = raw["benchmark"]
    phases, warm = {}, False
    for phase in ("before", "measurement", "after"):
        native = benchmark["phases"][phase]
        records = [native["device"], *native["ordered_samples"]]
        copies = []
        for record in records:
            states = [record.get(key) for key in ("thermal_state_before", "thermal_state_after")]
            if any(state not in ("nominal", "fair", "serious", "critical") for state in states):
                return False
            warm |= any(state != "nominal" for state in states)
            copies.append({**record, "thermal_state_before": "nominal", "thermal_state_after": "nominal"})
        phases[phase] = {**native, "device": copies[0], "ordered_samples": copies[1:]}
    if not warm:
        return False
    checked = _evaluate_benchmark(
        {**raw, "benchmark": {**benchmark, "phases": phases}}, rounds=rounds, coverage=coverage,
        provenance=result["provenance"], candidate_supplied=True,
        expected_tolerance=expected_tolerance, expected_math_mode=expected_math_mode)
    return checked["eligible"] is True


def _invoke(tools, request, deadline):
    try:
        with api.acquire_local_gpu_lock_if_needed("capture-search", max_min=2, deadline=deadline):
            process = api._owned([str(tools["replay"])], input=json.dumps(request), timeout=api._remaining(deadline))
    except api._ProbeFailure as exc:
        # GPU-lock acquire/release failures are operational: record them like
        # runner failures so the run still publishes its receipt and history row.
        if exc.result.get("error_kind") == "interrupt":
            raise KeyboardInterrupt() from exc
        raise ValueError("native replay failed: " + str(exc)) from exc
    raw = json.loads(process.stdout)
    _finite(raw)
    api._remaining(deadline)
    return raw


class _VerifiedCandidates:
    """Only this run's independent rebuilds authorize proof reuse, never public seals."""
    def __init__(self, retention, deadline, counters, budget=None, compilation_cache=None):
        self.retention, self.deadline, self.counters = retention, deadline, counters
        self.entries = {}
        self.sealed = False
        self.budget = budget
        self.compilation_cache = compilation_cache

    def verify(self, candidate, *, timeout=None):
        self.retention.unchanged()
        api._remaining(self.deadline)
        value = api._json(candidate) if isinstance(candidate, (str, Path)) else candidate
        key = _fingerprint(value)
        if key not in self.entries:
            if self.sealed:
                raise ValueError("candidate was not independently verified before screening")
            self.counters["verification_cache_misses"] += 1
            if self.compilation_cache is not None:
                verified = self.compilation_cache.verify(value, timeout=api._remaining(self.deadline, 3600))
            elif self.budget is None:
                verified = provenance.verify_candidate(value, timeout=api._remaining(self.deadline, 3600))
            else:
                verified = provenance._verify_candidate(value, timeout=api._remaining(self.deadline, 3600),
                                                        budget=self.budget)
            # Cache a detached identity, not a mutable caller dictionary.
            self.entries[key] = json.loads(json.dumps(verified))
        else:
            self.counters["verification_cache_hits"] += 1
        self.retention.unchanged()
        return json.loads(json.dumps(self.entries[key]))


def _bind(candidate, case):
    selected, library = case["selected"], case["library"]
    if "source" in candidate:
        if library["kind"] != "source":
            raise ValueError("metallib capture requires sealed candidate provenance")
    else:
        metadata = candidate["metadata"]
        if (library["kind"] != "metallib" or metadata["baseline_sha256"] != library["artifact"]["sha256"]
                or metadata["entrypoint"] != selected["function"]
                or sorted(metadata["constants"], key=lambda row: row["index"])
                != sorted(selected["constants"], key=lambda row: row["index"])):
            raise ValueError("candidate provenance does not match required captured pipeline")
    return {**candidate, "pipeline": selected["id"]}


def _canonical_candidates(candidates, cases, outcomes):
    """Give each independently admitted runtime artifact exactly one screening draw."""
    by_id = {row["id"]: row for row in outcomes}
    identities, canonical = {}, {}
    bindings = [{"case_id": case["id"], "pipeline": case["selected"]["id"]} for case in cases]
    for ident, candidate in candidates.items():
        # Every declaration has already passed independent proof preparation and
        # binding. Receipt paths and hypotheses cannot distinguish executable work.
        key = _fingerprint({"kind": "source" if "source" in candidate else candidate["library_kind"],
                            "sha256": candidate["sha256"], "bindings": bindings})
        by_id[ident]["runtime_identity"] = key
        if key in identities:
            by_id[ident]["alias_of"] = identities[key]
        else:
            identities[key] = ident
            canonical[ident] = candidate
    return canonical


def _generated(root, retention, budget=None):
    """Account new generated files; failures remove all unaccounted output."""
    budget = _GenerationBudget(retention, root) if budget is None else budget
    try:
        budget.check()
        retention.unchanged()
        for path in root.rglob("*"):
            api._remaining(retention.deadline)
            if path.is_symlink():
                raise ValueError("symlink in generated search evidence")
            path.chmod(0o700 if path.is_dir() else 0o600)
            if path.is_file() and path.resolve() not in retention.accounted:
                size = path.stat().st_size
                digest = retention.digest(path)
                retention.used += size
                retention.originals[path.resolve()] = digest
                retention.accounted.add(path.resolve())
    except BaseException:
        budget.cleanup()
        raise


def _secure_database(database):
    for path in (database, *(Path(str(database) + suffix) for suffix in ("-wal", "-shm", "-journal"))):
        if path.is_symlink():
            raise ValueError("search database and sidecar symlinks are unsupported")
        if path.exists():
            if not path.is_file():
                raise ValueError("search database and sidecars must be regular files")
            path.chmod(0o600)


def _archive_report(report, *, receipt=False):
    # SQLite is append-only evidence, never an authorization to promote a kernel.
    # A receipt consumer must independently load and hash the private JSON file.
    archived = {**report, "ok": False, "confirmed_kernel_candidate": None,
                "publication_complete": False, "database_authority": "evidence_only",
                "archive_scope": "candidate_outcomes_and_case_evidence", "non_authoritative": True,
                "status_semantics": "Archive status fields never authorize success. Load and hash the referenced JSON receipt to determine the run verdict."}
    if receipt:
        archived["receipt"] = {"path": report["receipt_path"],
                               "sha256": hashlib.sha256(_encoded(report)).hexdigest()}
    return archived


def _append(database, report, deadline, max_growth):
    database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _secure_database(database)
    fresh = not database.exists()
    if fresh:
        with database.open("xb"):
            pass
    database.chmod(0o600)
    connection = sqlite3.connect(str(database), timeout=min(2.0, max(0.01, deadline - time.monotonic())))
    try:
        with connection:
            publication_deadline = max(deadline, time.monotonic() + 2)
            connection.set_progress_handler(lambda: int(time.monotonic() >= publication_deadline), 1000)
            page_size = connection.execute("PRAGMA page_size").fetchone()[0]
            pages = connection.execute("PRAGMA page_count").fetchone()[0]
            connection.execute("PRAGMA max_page_count=%d" % (pages + max_growth // page_size))
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("CREATE TABLE IF NOT EXISTS capture_search_runs (run_id TEXT PRIMARY KEY, manifest_sha256 TEXT NOT NULL, report_json TEXT NOT NULL)")
            connection.execute("CREATE TABLE IF NOT EXISTS capture_search_outcomes (run_id TEXT NOT NULL, candidate_id TEXT NOT NULL, outcome_json TEXT NOT NULL, PRIMARY KEY(run_id,candidate_id))")
            pending = _archive_report(report)
            connection.execute("INSERT INTO capture_search_runs VALUES (?,?,?)", (report["run_id"], report["manifest_sha256"], json.dumps(pending, allow_nan=False)))
            connection.executemany("INSERT INTO capture_search_outcomes VALUES (?,?,?)", [(report["run_id"], row["id"], json.dumps(row, allow_nan=False)) for row in report["candidates"]])
    finally:
        connection.close()

def _publication_status(report, started, deadline):
    now = time.monotonic()
    report["resources"]["elapsed_seconds"] = now - started
    if now >= deadline:
        report.update(ok=False, confirmed_kernel_candidate=None)
        message = "search deadline exceeded during evidence publication"
        if message not in report["errors"]:
            report["errors"].append(message)


def _complete_row(database, report, started, deadline):
    # Store evidence plus a proposed receipt identity, never an archived success.
    _secure_database(database)
    connection = sqlite3.connect(str(database), timeout=2)
    try:
        with connection:
            terminal_deadline = time.monotonic() + 2
            connection.set_progress_handler(lambda: int(time.monotonic() >= terminal_deadline), 1000)
            _publication_status(report, started, deadline)
            report["publication_complete"] = True
            connection.execute("UPDATE capture_search_runs SET report_json=? WHERE run_id=?",
                               (json.dumps(_archive_report(report, receipt=True), allow_nan=False), report["run_id"]))
    finally:
        connection.close()

def _publish_json(path, report, maximum):
    data = _encoded(report)
    if len(data) > maximum:
        raise ValueError("terminal search report exceeds byte budget")
    with path.open("wb") as stream:
        path.chmod(0o600)
        stream.write(data)


def run_capture_search(manifest_path, output, *, database=None):
    """Freeze every case, screen all candidates, then confirm at most one finalist.

    Invalid manifest syntax raises ValueError before creating output. Operational
    failures return ok=False with private search.json and append-only SQLite rows.
    Correctly rejected candidates do not invalidate an otherwise complete run.
    """
    started = time.monotonic()
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = _manifest(manifest_path)
    budgets = manifest["budgets"]
    deadline = started + budgets["max_seconds"]
    # Reserve terminal JSON and SQLite pages before retaining user artifacts.
    reserve = 262144 + 32768 * len(manifest["candidates"]) + 8192 * len(manifest["candidates"]) * len(manifest["cases"])
    if budgets["max_bytes"] < reserve:
        raise ValueError("byte budget cannot reserve terminal outcomes and database")
    output = Path(output).absolute()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    output.chmod(0o700)
    database = Path(database).absolute() if database is not None else output / "search.sqlite"
    retention = _SearchRetention(budgets["max_bytes"], reserve, deadline)
    generation = _GenerationBudget(retention, output)
    resources = {"preparation_cache_hits": 0, "preparation_cache_misses": 0,
                 "verification_cache_hits": 0, "verification_cache_misses": 0,
                 "native_batches": 0, "native": []}
    compilation = provenance._RunCompilationCache(output / "compilation-cache", deadline, budget=generation)
    resources["compilation"] = compilation.counters
    any_tolerant_manifest = (manifest["tolerance"] is not None or
                             any(row.get("tolerance") is not None for row in manifest["cases"]))
    limitations = [
        "Exploratory rankings are not statistical acceptance evidence.",
        "Confirmation concerns isolated captured GPU replay, never served performance.",
        ("Typed numeric tolerance applied to declared output buffers; not byte-exact."
         if any_tolerant_manifest
         else "Only recorded allocation bytes and dispatches are covered."),
        "Verification caching is private to this run; no persistent compilation trust.",
        "Sealed toolchains are caller-supplied, not publisher-authenticated.",
    ]
    report = {"version": 1, "kind": "capture_candidate_search", "ok": False,
              "run_id": uuid.uuid4().hex, "database": str(database), "manifest_sha256": api._sha(manifest_path),
              "screen_only": manifest.get("screen_only", False),
              "budgets": budgets, "screen_rounds": manifest["screen_rounds"], "confirm_rounds": manifest["confirm_rounds"],
              "correctness_mode": "typed_tolerance" if any_tolerant_manifest else "byte_exact",
              "tolerance": manifest["tolerance"], "math_mode": manifest["math_mode"],
              "accepted_optimization": False, "confirmed_kernel_candidate": None,
              "selected_finalist": None, "ranking": [], "confirmation": [], "controls": [],
              "cases": [{"id": row["id"], "ok": False, "errors": []} for row in manifest["cases"]],
              "candidates": [{"id": row["id"], "hypothesis": row["hypothesis"], "identity": _fingerprint(row),
                              "ok": False, "control_only": False, "cases": [], "errors": []} for row in manifest["candidates"]],
              "resources": resources, "errors": [],
              "limitations": limitations}
    cases, candidates = [], {}
    cache = _VerifiedCandidates(retention, deadline, resources, generation, compilation)
    try:
        if retention.copy(manifest_path, output / "manifest.json") != report["manifest_sha256"]:
            raise ValueError("manifest changed while freezing")
        if _manifest(output / "manifest.json") != manifest:
            raise ValueError("manifest changed while parsing")
        pairs = set()
        for spec, row in zip(manifest["cases"], report["cases"]):
            try:
                api._remaining(deadline)
                path = _reference(manifest_path.parent, spec["capture"], retention.maximum, deadline=deadline)
                frozen, capture = _retain_capture(path, output / ("case-" + spec["id"]), retention)
                if retention.digest(frozen) != spec["capture"]["sha256"]:
                    raise ValueError("capture identity changed while freezing")
                coverage = _coverage(capture)
                selected = next((p for p in capture["pipelines"] if p["id"] == spec["pipeline"]), None)
                if selected is None or not any(s["pipeline"] == selected["id"] for s in capture["steps"]):
                    raise ValueError("case pipeline must be captured and dispatched")
                library = next(lib for lib in capture["libraries"] if lib["id"] == selected["library"])
                pair = _fingerprints(capture)
                if pair in pairs:
                    raise ValueError("duplicate input/workload cases do not establish required breadth")
                pairs.add(pair)
                case_tolerance = spec.get("tolerance") if spec.get("tolerance") is not None else manifest["tolerance"]
                case_tolerance = api.normalize_tolerance(case_tolerance, capture)
                api.validate_math_mode(manifest["math_mode"], capture)
                row.update(capture={"path": str(frozen.relative_to(output)), "sha256": retention.digest(frozen)},
                           input_identity=pair[0], workload_identity=pair[1],
                           correctness_mode="typed_tolerance" if case_tolerance is not None else "byte_exact",
                           tolerance=case_tolerance)
                cases.append({"id": spec["id"], "path": frozen, "capture": capture, "coverage": coverage,
                              "selected": selected, "library": library, "row": row, "tolerance": case_tolerance})
            except _ERRORS as exc:
                row["errors"].append(str(exc))
        if len(cases) != len(manifest["cases"]):
            raise ValueError("required case preparation failed")
        if any(api.math_mode_overridden(case["capture"], manifest["math_mode"]) for case in cases):
            report["limitations"].append(
                f"Compile math_mode overridden to '{manifest['math_mode']}' (differs from captured mode); applied symmetrically to baseline and candidates."
            )
        prepared_cache = {}
        for spec, row in zip(manifest["candidates"], report["candidates"]):
            try:
                api._remaining(deadline)
                retention.unchanged()
                directory = output / ("candidate-" + spec["id"])
                directory.mkdir(mode=0o700)
                references = {}
                for kind in ("source", "provenance", "prepared"):
                    if kind in spec:
                        path = _reference(manifest_path.parent, spec[kind], retention.maximum, deadline=deadline)
                        retention.originals[path] = spec[kind]["sha256"]
                        references[kind] = path
                key = _fingerprint({kind: spec[kind]["sha256"] for kind in references})
                if key in prepared_cache:
                    resources["preparation_cache_hits"] += 1
                    candidate = prepared_cache[key]
                else:
                    resources["preparation_cache_misses"] += 1
                    if "prepared" in spec:
                        path = references["prepared"]
                        retained = _retain_candidate(path, directory / "proof", retention)
                        candidate = cache.verify(retained)
                    else:
                        path = references["source"]
                        source = directory / "candidate.metal"
                        if retention.copy(path, source) != spec["source"]["sha256"]:
                            raise ValueError("source changed while freezing")
                        if "provenance" in spec:
                            proof = references["provenance"]
                            sealed = directory / "compilation.json"
                            retention.copy(proof, sealed)
                            candidate = compilation.prepare(sealed, source, output / ("build-" + spec["id"]))
                            # The complete proof graph is archived and checked before GPU work.
                            receipt = output / ("build-" + spec["id"]) / "candidate.json"
                            _retain_candidate(receipt, directory / "proof", retention)
                            candidate = cache.verify(candidate)
                        else:
                            validate_source(source.read_text(encoding="utf-8"))
                            candidate = {"source": str(source), "sha256": retention.digest(source)}
                    prepared_cache[key] = candidate
                for case in cases:
                    _bind(candidate, case)
                row["artifact_sha256"] = candidate["sha256"]
                row["control_only"] = any(candidate["sha256"] == case["library"]["artifact"]["sha256"] for case in cases)
                if row["control_only"]:
                    report["controls"].append(row["id"])
                candidates[row["id"]] = candidate
            except _ERRORS as exc:
                row["errors"].append(str(exc))
            finally:
                try:
                    generation.check()
                except _ERRORS:
                    generation.cleanup()
                    raise
        candidates = _canonical_candidates(candidates, cases, report["candidates"])
        resources["unique_native_candidates"] = len(candidates)
        resources["aliased_candidates"] = sum("alias_of" in row for row in report["candidates"])
        _generated(output, retention, generation)
        cache.sealed = True
        retention.unchanged()
        api._remaining(deadline)
        tools = api.build_capture_tools(timeout=api._remaining(deadline)) if candidates else None
        if tools:
            for tool in tools.values():
                retention.originals[Path(tool).resolve()] = retention.digest(tool)
            receipt = tools["replay"].parent / "receipt.json"
            retention.copy(receipt, output / "runner-receipt.json")
        resources["preparation_seconds"] = time.monotonic() - started
        for case in cases:
            row = case["row"]
            screening_started = time.monotonic()
            try:
                retention.unchanged()
                api._remaining(deadline)
                if not candidates:
                    row["ok"] = True
                    row["screening_skipped"] = "no prepared candidates"
                    continue
                request = {"bundle": str(case["path"]), "bundle_sha256": api._sha(case["path"]),
                           "search": {"rounds": manifest["screen_rounds"], "candidates": [
                               {"id": ident, "candidate": _bind(candidate, case)} for ident, candidate in candidates.items()]}}
                if manifest["math_mode"] is not None:
                    request["compile_options"] = {"math_mode": manifest["math_mode"]}
                if case["tolerance"] is not None:
                    request["tolerance"] = case["tolerance"]
                raw = _invoke(tools, request, deadline)
                resources["native_batches"] += 1
                retention.save(case["path"].parent / "screening.json", raw, deadline=deadline)
                retention.unchanged()
                if raw.get("ok") is not True:
                    raise ValueError(str(raw.get("error", "native baseline/session failure")))
                mode, tol = api.verify_tolerance_contract(raw, case["tolerance"])
                eff_opts = api.verify_effective_compile_options(raw, manifest["math_mode"])
                obs_err = api.validate_observed_error(raw["observed_error"])
                row.update(correctness_mode=mode, tolerance=tol, observed_error=obs_err,
                           effective_compile_options=eff_opts)
                search = raw["search"]
                if type(search.get("rounds")) is not int or search["rounds"] != manifest["screen_rounds"]:
                    raise ValueError("native search round identity mismatch")
                _sample(search["baseline_correctness"], case["coverage"], timed=False)
                device = raw["device"]
                if (device.get("name") != case["capture"]["device"]["name"]
                        or device.get("registry_id") != case["capture"]["device"]["registry_id"]
                        or device.get("low_power_mode") is not False):
                    raise ValueError("native device identity or power state mismatch")
                native_rows = search["candidates"]
                if [r.get("id") for r in native_rows] != list(candidates):
                    raise ValueError("native candidate coverage/order mismatch")
                counters = search["resources"]
                if counters.get("capture_loads") != 1 or any(type(counters.get(k)) is not int or counters[k] < 0 for k in
                        ("capture_loads", "buffer_allocations", "baseline_pipeline_compilations", "candidate_pipeline_compilations", "candidate_cache_hits")):
                    raise ValueError("invalid native resource counters")
                resources["native"].append({"case_id": case["id"], **counters})
                for native in native_rows:
                    outcome = next(c for c in report["candidates"] if c["id"] == native["id"])
                    evidence = {"case_id": case["id"], "ok": False, "errors": []}
                    outcome["cases"].append(evidence)
                    try:
                        evidence.update(_screen(native, manifest["screen_rounds"], case["coverage"]), ok=True)
                    except _ERRORS as exc:
                        evidence["errors"].append(str(exc))
                        if isinstance(exc, _ThermalStateError):
                            evidence["retryable_thermal"] = True
                row["ok"] = True
            except _ERRORS as exc:
                row["errors"].append(str(exc))
            finally:
                row["screening_wall_seconds"] = time.monotonic() - screening_started
        for candidate in report["candidates"]:
            if "alias_of" in candidate:
                continue
            observed = {row["case_id"] for row in candidate["cases"]}
            for case in cases:
                if case["id"] not in observed:
                    candidate["cases"].append({"case_id": case["id"], "ok": False, "errors": ["required case has no candidate evidence"]})
            candidate["ok"] = not candidate["errors"] and all(row["ok"] for row in candidate["cases"])
            if candidate["ok"] and not candidate["control_only"]:
                score = math.exp(statistics.mean(math.log(row["screening_speedup"]) for row in candidate["cases"]))
                report["ranking"].append({"id": candidate["id"], "screening_speedup": score})
        outcomes = {row["id"]: row for row in report["candidates"]}
        for candidate in report["candidates"]:
            if "alias_of" in candidate:
                canonical = outcomes[candidate["alias_of"]]
                candidate["ok"] = canonical["ok"]
                candidate["cases"] = [
                    {**evidence, "evidence_candidate_id": canonical["id"]}
                    for evidence in canonical["cases"]]
        report["ranking"].sort(key=lambda row: (-row["screening_speedup"], row["id"]))
        if not all(row["ok"] for row in report["cases"]):
            raise ValueError("required case screening failed")
        retention.unchanged()
        if not report["screen_only"] and report["ranking"] and report["ranking"][0]["screening_speedup"] > 1:
            finalist = report["ranking"][0]["id"]
            report["selected_finalist"] = finalist
            candidate = candidates[finalist]
            for case in cases:
                confirmation = {"case_id": case["id"], "ok": False}
                report["confirmation"].append(confirmation)
                confirmation_started = time.monotonic()
                try:
                    retention.unchanged()
                    remaining = int(api._remaining(deadline, 600))
                    if remaining < 1:
                        raise TimeoutError("insufficient confirmation deadline")
                    options = ({"candidate_source": candidate["source"]} if "source" in candidate else
                               {"candidate_manifest": candidate, "_candidate_verifier": cache.verify})
                    if manifest["math_mode"] is not None:
                        options["math_mode"] = manifest["math_mode"]
                    if case["tolerance"] is not None:
                        options["tolerance"] = case["tolerance"]
                    result = controlled_compare_capture(case["path"], pipeline=case["selected"]["id"],
                                                        rounds=manifest["confirm_rounds"], timeout=remaining, **options)
                    retention.save(case["path"].parent / "confirmation.json", result, deadline=deadline)
                    retention.unchanged()
                    api._remaining(deadline)
                    expected_mode = "typed_tolerance" if case["tolerance"] is not None else "byte_exact"
                    raw_confirm = result.get("raw")
                    if (not isinstance(raw_confirm, dict)
                            or raw_confirm.get("ok") is not True
                            or raw_confirm.get("correctness_eligible") is not True):
                        raise ValueError(str(
                            result.get("error")
                            or (raw_confirm.get("error") if isinstance(raw_confirm, dict) else None)
                            or "fresh controlled confirmation failed"
                        ))
                    confirm_mode, confirm_tol = api.verify_tolerance_contract(raw_confirm, case["tolerance"])
                    api.verify_effective_compile_options(raw_confirm, manifest["math_mode"])
                    confirm_obs = api.validate_observed_error(raw_confirm["observed_error"])
                    if result.get("correctness_mode") != expected_mode or result.get("tolerance") != case["tolerance"]:
                        raise ValueError("confirmation report correctness_mode or tolerance mismatch")
                    previous = 0.0
                    thermal_error = None
                    for phase in ("before", "measurement", "after"):
                        native = raw_confirm["benchmark"]["phases"][phase]
                        for sample in native["ordered_samples"]:
                            try:
                                previous = _sample(sample, case["coverage"], previous)
                            except _ThermalStateError as exc:
                                thermal_error, previous = exc, exc.previous
                    if thermal_error is not None or result.get("eligible") is not True or result.get("ok") is not True:
                        if _thermal_confirmation_only(result, manifest["confirm_rounds"], case["coverage"],
                                                      expected_tolerance=case["tolerance"],
                                                      expected_math_mode=manifest["math_mode"]):
                            raise _ThermalStateError(previous)
                        raise ValueError(str(result.get("error", "fresh controlled confirmation failed")))
                    confirmation.update(ok=True, verdict=result["verdict"], uncertainty=result["uncertainty"],
                                        paired_ratios=result["paired_ratios"],
                                        correctness_mode=confirm_mode, tolerance=confirm_tol,
                                        observed_error=confirm_obs,
                                        controls={phase: {key: value for key, value in control.items() if key != "raw"}
                                                  for phase, control in result["controls"].items()})
                except _ERRORS as exc:
                    confirmation["error"] = str(exc)
                    if isinstance(exc, _ThermalStateError):
                        confirmation["retryable_thermal"] = True
                finally:
                    confirmation["confirmation_seconds"] = time.monotonic() - confirmation_started
            if all(row["ok"] for row in report["confirmation"]):
                aggregate = _aggregate_uncertainty([{"summaries": {"comparison": row}} for row in report["confirmation"]])
                report["confirmation_uncertainty"] = aggregate
                if (aggregate["lower"] > 1 and all(row["uncertainty"]["lower"] >= 0.98 for row in report["confirmation"])
                        and any(row["verdict"] == "GPU_TIMESTAMP_VERIFIED_FASTER" for row in report["confirmation"])):
                    report["confirmed_kernel_candidate"] = finalist
        retention.unchanged()
        api._remaining(deadline)
        report["ok"] = True
    except _ERRORS as exc:
        report["errors"].append(str(exc))
        report["confirmed_kernel_candidate"] = None
    # Terminal evidence remains available even when preparation or GPU time expires.
    try:
        _generated(output, retention, generation)
        api._remaining(deadline)
    except _ERRORS as exc:
        report.update(ok=False, confirmed_kernel_candidate=None)
        report["errors"].append(str(exc))
    for candidate in report["candidates"]:
        observed = {row["case_id"] for row in candidate["cases"]}
        for case in manifest["cases"]:
            if case["id"] not in observed:
                candidate["cases"].append({"case_id": case["id"], "ok": False,
                                           "errors": ["required case was not screened"]})
    resources.setdefault("preparation_seconds", time.monotonic() - started)
    resources["screening_seconds"] = sum(row.get("screening_wall_seconds", 0) for row in report["cases"])
    resources["confirmation_seconds"] = sum(row.get("confirmation_seconds", 0) for row in report["confirmation"])
    resources["retention_cache_hits"] = retention.copy_hits
    resources["integrity_hashes"] = retention.integrity_hashes
    resources["integrity_hash_cache_hits"] = retention.integrity_hash_cache_hits
    resources["integrity_bytes_hashed"] = retention.integrity_bytes_hashed
    report["resources"]["retained_bytes_before_report"] = retention.used
    report["resources"]["elapsed_seconds"] = time.monotonic() - started
    report["database_authority"] = "evidence_only"
    report["receipt_path"] = str(output / "search.json")
    report["publication_complete"] = False
    # Raw proofs/samples are separate; the database records all decisions, not copied buffers.
    data = _encoded(report)
    if len(data) * 4 + 65536 > reserve:
        for row in report["confirmation"]:
            row.pop("controls", None)
        data = _encoded(report)
    try:
        _append(database, report, deadline, budgets["max_bytes"] - retention.used - len(data))
        _publication_status(report, started, deadline)
        _publish_json(output / "search.json", report, budgets["max_bytes"] - retention.used)
        _complete_row(database, report, started, deadline)
        # A late commit cannot leave an archived success: SQLite always says
        # evidence-only. Downgrading JSON invalidates any stale receipt hash.
        if time.monotonic() >= deadline:
            _publication_status(report, started, deadline)
    except (sqlite3.Error, *_ERRORS) as exc:
        report.update(ok=False, confirmed_kernel_candidate=None)
        report["errors"].append("database publication failed: " + str(exc))
        _publication_status(report, started, deadline)
        report["publication_complete"] = False
    _publish_json(output / "search.json", report, budgets["max_bytes"] - retention.used)
    if report["ok"] and time.monotonic() >= deadline:
        _publication_status(report, started, deadline)
        _publish_json(output / "search.json", report, budgets["max_bytes"] - retention.used)
    return report
