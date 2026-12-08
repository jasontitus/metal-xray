"""Private, bounded correctness corpora; repeated replay is never performance evidence."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time

from .capture import (_contained, _integer, _json, _object, _sha, _text,
                      MAX_BUNDLE_BYTES, replay_capture, validate_capture)
from .capture_provenance import verify_compilation
from .engine_adapter import capture_engine

_METADATA = {"context_length", "shape", "tails", "cache_policy", "batching", "speculation"}
MAX_CORPUS_BYTES = 16 * 1024 * 1024 * 1024
_DEFAULTS = {"max_cases": 32, "max_bytes": 512 * 1024 * 1024,
             "max_replays": 64, "max_seconds": 600}
_LIMITS = {"max_cases": 256, "max_bytes": MAX_CORPUS_BYTES,
           "max_replays": 512, "max_seconds": 3600}


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite evidence value")
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)


def _fingerprint(value):
    _finite(value)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _reference(base, ref, max_bytes=MAX_BUNDLE_BYTES, *, tool_alias=False, deadline=None):
    ref = _object(ref, "file identity")
    raw = _text(ref.get("path"), "file path")
    path = base / raw
    if path.is_symlink() and not tool_alias:
        raise ValueError("evidence symlinks are unsupported")
    path = path.parent.resolve(strict=True) / path.name if tool_alias else path.resolve(strict=True)
    if not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError("artifact exceeds remaining corpus byte budget")
    digest = ref.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("file identity requires a SHA-256 hash")
    if not path.is_file() or _sha(path, deadline=deadline) != digest:
        raise ValueError("stale artifact identity: " + raw)
    return path


def _encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _brief_errors(errors):
    message = "\n".join(errors)
    escaped = json.dumps(message, ensure_ascii=True)[1:-1]
    if len(escaped) > 256:
        message = escaped[:256] + " [details truncated; sha256=" + _fingerprint(errors) + "]"
    return [message] if message else []


def _terminal_report(report):
    """Keep every outcome when the remaining budget cannot retain detailed JSON."""
    return {"version": 1, "kind": "capture_correctness_corpus", "ok": False,
            "correctness_eligible": False, "accepted_optimization": False,
            "performance_eligible": False, "detail_budget_exhausted": True,
            "manifest_sha256": report["manifest_sha256"], "replays": report.get("replays", 0),
            "retained_bytes": MAX_CORPUS_BYTES,
            "errors": _brief_errors(["corpus evidence byte budget exhausted; detailed report not retained",
                                     *report["errors"]]),
            "cases": [{"id": row["id"], "index": row["index"], "ok": row["ok"],
                       "errors": _brief_errors(row["errors"])} for row in report["cases"]]}


def _finish_report(path, report, retention, deadline):
    def encode_total(value):
        value["retained_bytes"] = retention.used
        while True:
            data = _encoded(value)
            total = retention.used + len(data)
            if total == value["retained_bytes"]:
                return data
            value["retained_bytes"] = total

    while True:
        if report["ok"] and time.monotonic() > deadline:
            report["ok"] = False
            report["correctness_eligible"] = False
            report["errors"].append("corpus time budget exceeded while retaining final report")
        data = encode_total(report)
        if retention.used + len(data) > retention.total_maximum:
            report = _terminal_report(report)
            data = encode_total(report)
        if retention.used + len(data) > retention.total_maximum:
            raise ValueError("terminal corpus report exceeds reserved evidence budget")
        with path.open("xb") as stream:
            path.chmod(0o600)
            stream.write(data)
        if not report["ok"] or time.monotonic() <= deadline:
            break
        path.unlink()
    retention.used += len(data)
    return report


class _Retention:
    def __init__(self, maximum, reserve=0):
        self.total_maximum = maximum
        self.maximum = maximum - reserve
        self.used = 0
        self.originals = {}
        self.tools = {}
        self.candidates = {}

    def copy(self, source, destination):
        source = Path(source)
        size = source.stat().st_size
        if self.used + size > self.maximum:
            raise ValueError("corpus exceeds retained evidence byte budget")
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with source.open("rb") as incoming, destination.open("xb") as outgoing:
            destination.chmod(0o600)
            copied = 0
            while True:
                block = incoming.read(min(1024 * 1024, self.maximum - self.used + 1))
                if not block:
                    break
                if self.used + len(block) > self.maximum:
                    raise ValueError("corpus exceeds retained evidence byte budget")
                self.used += len(block)
                copied += len(block)
                digest.update(block)
                outgoing.write(block)
        identity = digest.hexdigest()
        if copied != size or _sha(source) != identity:
            raise ValueError("artifact changed while retaining evidence")
        prior = self.originals.get(source)
        if prior is not None and prior != identity:
            raise ValueError("artifact identity changed between cases")
        self.originals[source] = identity
        self.originals[destination.resolve()] = identity
        return identity

    def save(self, path, value, *, deadline=None):
        data = _encoded(value)
        if deadline is not None and time.monotonic() > deadline:
            raise ValueError("corpus time budget exceeded while encoding case report")
        if self.used + len(data) > self.maximum:
            raise ValueError("generated JSON exceeds corpus evidence byte budget")
        with path.open("xb") as stream:
            path.chmod(0o600)
            stream.write(data)
        if deadline is not None and time.monotonic() > deadline:
            path.unlink()
            raise ValueError("corpus time budget exceeded while retaining case report")
        self.used += len(data)
        self.originals[path.resolve()] = hashlib.sha256(data).hexdigest()

    def track_tool(self, path):
        identity = (str(path.resolve(strict=True)), str(path.readlink()) if path.is_symlink() else None)
        previous = self.tools.get(path)
        if previous is not None and previous != identity:
            raise ValueError("tool invocation alias changed: " + str(path))
        self.tools[path] = identity

    def unchanged(self):
        for path, identity in self.tools.items():
            current = (str(path.resolve(strict=True)), str(path.readlink()) if path.is_symlink() else None)
            if current != identity:
                raise ValueError("tool invocation alias changed: " + str(path))
        for path, digest in self.originals.items():
            if not path.is_file() or _sha(path) != digest:
                raise ValueError("artifact changed during corpus: " + str(path))


def _retain_candidate(path, destination, retention):
    """Archive absolute-path receipts unchanged, plus all inputs and a location index."""
    deadline = getattr(retention, "deadline", None)
    incremental_bytes = getattr(retention, "incremental_bytes", None)
    # Search retention deduplicates by independently checked content identity.
    # Ordinary corpus retention retains its existing gross-byte admission rule.
    reference_limit = retention.maximum if incremental_bytes is not None else retention.maximum - retention.used
    candidate = _object(_json(path), "candidate receipt")
    metadata = _object(candidate.get("metadata"), "candidate metadata")
    proof_path = _reference(path.parent, {
        "path": metadata.get("provenance_manifest"), "sha256": metadata.get("provenance_sha256")},
        reference_limit, deadline=deadline)
    proof = _object(_json(proof_path), "candidate proof")
    compilation_path = _reference(proof_path.parent, proof.get("compilation_manifest"),
                                  reference_limit, deadline=deadline)
    compilation = _object(_json(compilation_path), "compilation receipt")
    files = _object(compilation.get("files"), "compilation files")
    sdk = _object(compilation.get("sdk"), "compilation SDK")
    for key in ("library_inputs", "system_dependencies"):
        if not isinstance(compilation.get(key), list):
            raise ValueError("compilation " + key + " must be an array")
    records = [proof["compilation_manifest"], proof["baseline_rebuild"], proof["candidate_source"],
               proof["artifact"], compilation["compiler"], compilation["linker"],
               sdk["settings"], compilation["captured_library"], compilation["baseline"],
               *files.values(), *compilation["library_inputs"],
               *compilation["system_dependencies"]]
    sources = {path: _sha(path, deadline=deadline), proof_path: metadata["provenance_sha256"]}
    tools = (compilation["compiler"], compilation["linker"])
    for record in records:
        is_tool = any(record is tool for tool in tools)
        source = _reference(path.parent, record, reference_limit,
                            tool_alias=is_tool, deadline=deadline)
        if is_tool:
            retention.track_tool(source)
        if source in sources and sources[source] != record["sha256"]:
            raise ValueError("conflicting candidate provenance identities")
        sources[source] = record["sha256"]
    required_bytes = (incremental_bytes(sources) if incremental_bytes is not None else
                      sum(source.stat().st_size for source in sources))
    if required_bytes > retention.maximum - retention.used:
        raise ValueError("candidate provenance exceeds remaining corpus byte budget")
    if proof.get("seal_sha256") != _fingerprint({key: value for key, value in proof.items()
                                              if key != "seal_sha256"}):
        raise ValueError("candidate proof seal mismatch")
    verify_compilation(compilation_path, deadline=deadline)
    destination.mkdir(mode=0o700)
    index = []
    for number, (source, digest) in enumerate(sources.items()):
        target = destination / ("receipt.json" if source == path else "input-%04d" % number)
        if retention.copy(source, target) != digest:
            raise ValueError("candidate provenance changed while retaining")
        entry = {"original": str(source), "path": target.name, "sha256": digest}
        if source in retention.tools:
            resolved, link = retention.tools[source]
            entry["tool_invocation"] = {"path": str(source), "resolved_path": resolved,
                                        "symlink_target": link}
        index.append(entry)
    retention.save(destination / "archive-index.json", index)
    return destination / "receipt.json"


def _artifacts(value):
    if isinstance(value, dict):
        if {"path", "sha256", "size_bytes"} <= set(value):
            yield value
        else:
            for item in value.values():
                yield from _artifacts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _artifacts(item)


def _retain_capture(path, destination, retention):
    deadline = getattr(retention, "deadline", None)
    capture = validate_capture(path, max_bytes=min(MAX_BUNDLE_BYTES, retention.maximum), deadline=deadline)
    _finite(capture)
    destination.mkdir(mode=0o700)
    retention.copy(path, destination / "capture.json")
    seen = set()
    for ref in _artifacts(capture):
        source = _contained(path.parent, ref["path"])
        if source not in seen:
            retention.copy(source, destination / ref["path"])
            seen.add(source)
    validate_capture(destination, deadline=deadline)
    return destination / "capture.json", capture


def _fingerprints(capture):
    buffers = {row["id"]: row for row in capture["buffers"]}
    pipelines = {row["id"]: row for row in capture["pipelines"]}
    inputs = sorted((row["size_bytes"], row["initial"]["sha256"]) for row in buffers.values())
    dispatches = []
    inline = []
    for step in capture["steps"]:
        pipeline = pipelines[step["pipeline"]]
        bindings = []
        for binding in sorted(step["bindings"], key=lambda row: row["index"]):
            if "buffer" in binding:
                buffer = buffers[binding["buffer"]]
                bindings.append({"index": binding["index"], "size_bytes": buffer["size_bytes"],
                                 "offset": binding["offset"]})
                inline.append([binding["index"], buffer["initial"]["sha256"], binding["offset"]])
            else:
                bindings.append(binding)
                inline.append(binding)
        dispatches.append({"function": pipeline["function"], "constants": pipeline["constants"],
                           "kind": step["kind"], "grid": step["grid"], "threads": step["threads"],
                           "bindings": bindings, "threadgroup_memory": step["threadgroup_memory"]})
    return _fingerprint([inputs, inline]), _fingerprint(dispatches)


def _pointer(document, pointer):
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("evidence pointer must be a nonempty JSON pointer")
    value = document
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not part.isdigit():
                raise ValueError("invalid evidence array index")
            value = value[int(part)]
        elif isinstance(value, dict):
            value = value[part]
        else:
            raise ValueError("evidence pointer crosses a scalar")
    return value


def _metadata(raw, documents, verified):
    raw = _object(raw, "case metadata")
    if set(raw) - _METADATA:
        raise ValueError("unknown workload metadata field")
    result = {}
    for name in sorted(_METADATA):
        entry = raw.get(name)
        if entry is None:
            result[name] = {"value": None, "attribution": "unknown"}
            continue
        if not isinstance(entry, dict) or "value" not in entry:
            result[name] = {"value": entry, "attribution": "caller-attested"}
            continue
        if set(entry) - {"value", "evidence"}:
            raise ValueError("unknown metadata assertion field")
        value = entry["value"]
        bound = entry.get("evidence")
        attribution = "caller-attested"
        if bound is not None:
            bound = _object(bound, "metadata evidence binding")
            source = bound.get("source")
            if source not in documents:
                raise ValueError("metadata names missing evidence")
            pointer = bound.get("pointer")
            actual = _pointer(documents[source], pointer)
            if _fingerprint(value) != _fingerprint(actual):
                raise ValueError("metadata disagrees with retained evidence: " + name)
            attribution = "evidence-bound"
            if verified and source == "capture" and pointer.startswith("/scope/request/"):
                attribution = "engine-verified-request"
        result[name] = {"value": value, "attribution": attribution}
        if bound is not None:
            result[name]["evidence"] = bound
    return result


def _private_tree(root, retention):
    rejected = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in generated engine evidence")
        path.chmod(0o700 if path.is_dir() else 0o600)
        if path.is_file():
            size = path.stat().st_size
            if retention.used + size > retention.maximum:
                path.unlink()
                rejected += 1
                continue
            retention.used += size
            retention.originals[path] = _sha(path)
    if rejected:
        raise ValueError("generated engine evidence exceeds corpus byte budget; "
                         + str(rejected) + " over-budget files not retained")


def run_corpus(manifest_path, output):
    """Replay every declared case once per arm and retain failures without cherry-picking.

    Version 1 cases require an id, a hash-bound capture (or capture_engine manifest),
    and a candidate {kind: source|manifest, path, sha256, pipeline}. Relative paths
    resolve against the corpus manifest. Metadata is caller-attested unless its
    {value, evidence: {source, pointer}} matches retained JSON. Sources are capture,
    engine-manifest, engine-report, or evidence:N. Unknown dimensions stay unknown.
    Prepared-candidate archives preserve sealed absolute paths; replay additionally
    requires their original toolchain/provenance locations to remain unchanged.
    Per-kernel mode requires per-step checkpoints, including fresh-engine requests.
    """
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = _object(_json(manifest_path), "corpus manifest")
    _finite(manifest)
    if set(manifest) - {"version", "correctness_mode", "cases", "budgets", "required_case_ids"}:
        raise ValueError("unknown corpus manifest field")
    if type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("unsupported corpus manifest version")
    mode = manifest.get("correctness_mode", "final-window")
    if mode not in ("final-window", "per-kernel"):
        raise ValueError("unsupported corpus correctness mode")
    budgets = _object(manifest.get("budgets", {}), "corpus budgets")
    if set(budgets) - set(_DEFAULTS):
        raise ValueError("unknown corpus budget")
    budgets = {key: _integer(budgets.get(key, value), key, 1, _LIMITS[key])
               for key, value in _DEFAULTS.items()}
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases or len(cases) > budgets["max_cases"]:
        raise ValueError("corpus requires nonempty cases within the case budget")
    ids = [case.get("id") if isinstance(case, dict) else None for case in cases]
    counts = Counter(value for value in ids if isinstance(value, str))
    required = manifest.get("required_case_ids", [])
    if (not isinstance(required, list) or any(not isinstance(value, str) or not value for value in required)
            or len(set(required)) != len(required)):
        raise ValueError("required_case_ids must be distinct nonempty strings")
    manifest_hash = _sha(manifest_path)
    terminal_template = {
        "manifest_sha256": manifest_hash, "replays": budgets["max_replays"], "errors": ["\\" * 257],
        "cases": [{"id": ident, "index": index, "ok": False, "errors": ["\\" * 257]}
                  for index, ident in enumerate(ids)]}
    reserve = len(_encoded(_terminal_report(terminal_template))) + 32
    if budgets["max_bytes"] < reserve:
        raise ValueError("corpus byte budget cannot reserve a terminal report for every case")
    output = Path(output).absolute()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    output.chmod(0o700)
    retention = _Retention(budgets["max_bytes"], reserve)
    report = {"version": 1, "kind": "capture_correctness_corpus", "ok": False,
              "manifest_sha256": manifest_hash, "correctness_mode": mode, "budgets": budgets,
              "accepted_optimization": False, "performance_eligible": False,
              "scope": "captured allocation correctness, not inference quality or served performance",
              "cases": [], "errors": [],
              "limitations": ["Caller labels do not establish engine semantics or phase coverage.",
                              "Repeated identical inputs do not increase correctness breadth.",
                              "Capture coverage is limited to recorded allocations and dispatches."]}
    manifest_retained = False
    try:
        if retention.copy(manifest_path, output / "manifest.json") != manifest_hash:
            raise ValueError("corpus manifest changed while retaining")
        if _fingerprint(_json(output / "manifest.json")) != _fingerprint(manifest):
            raise ValueError("corpus manifest changed while retaining")
        manifest_retained = True
    except (OSError, ValueError) as exc:
        report["errors"].append(str(exc))
    missing = sorted(set(required) - set(counts))
    if missing:
        report["errors"].append("missing required cases: " + ", ".join(missing))
    started = time.monotonic()
    replays = 0
    fingerprints = []
    for index, case in enumerate(cases):
        row = {"id": ids[index], "index": index, "ok": False, "errors": []}
        report["cases"].append(row)
        directory = output / ("case-%04d" % index)
        directory.mkdir(mode=0o700)
        try:
            if not manifest_retained:
                raise ValueError("corpus manifest could not be retained within the evidence budget")
            case = _object(case, "corpus case")
            ident = _text(case.get("id"), "case id")
            if counts[ident] != 1:
                raise ValueError("duplicate case id: " + ident)
            if set(case) - {"id", "capture", "capture_engine", "candidate", "metadata", "evidence"}:
                raise ValueError("unknown corpus case field")
            if ("capture" in case) == ("capture_engine" in case):
                raise ValueError("case requires exactly one capture or capture_engine")
            if replays + 2 > budgets["max_replays"]:
                raise ValueError("corpus replay budget exhausted")
            if time.monotonic() - started >= budgets["max_seconds"]:
                raise ValueError("corpus time budget exhausted")
            documents = {}
            if "capture_engine" in case:
                engine_path = _reference(manifest_path.parent, case["capture_engine"],
                                         retention.maximum - retention.used)
                engine_manifest = _object(_json(engine_path), "engine manifest")
                options = _object(engine_manifest.get("capture", {}), "engine capture options")
                if mode == "per-kernel" and options.get("checkpoints") is not True:
                    raise ValueError("per-kernel fresh captures must request checkpoints")
                timeouts = _object(engine_manifest.get("timeouts", {}), "engine timeouts")
                engine_seconds = sum(timeouts.get(key, default) for key, default in
                                     (("ready", 120), ("request", 60), ("capture", 10)))
                if engine_seconds + 120 > budgets["max_seconds"] - (time.monotonic() - started):
                    raise ValueError("engine and replay deadlines exceed remaining corpus time budget")
                if options.get("max_bytes", 64 * 1024 * 1024) > (retention.maximum - retention.used) // 2:
                    raise ValueError("engine capture and retained copy exceed remaining corpus byte budget")
                if retention.copy(engine_path, directory / "engine-manifest.json") != case["capture_engine"]["sha256"]:
                    raise ValueError("engine manifest changed while retaining")
                documents["engine-manifest"] = engine_manifest
                try:
                    engine_report = capture_engine(engine_path, directory / "engine")
                finally:
                    _private_tree(directory / "engine", retention)
                _finite(engine_report)
                documents["engine-report"] = engine_report
                retention.save(directory / "engine-report.json", engine_report)
                row["engine_capture"] = engine_report
                if engine_report.get("ok") is not True:
                    raise ValueError("engine capture failed: " + str(engine_report.get("error", "no complete capture")))
                bundle_path = Path(_text(engine_report.get("bundle"), "engine bundle"))
                if not bundle_path.resolve(strict=True).is_relative_to((directory / "engine").resolve()):
                    raise ValueError("engine bundle escaped its evidence directory")
            else:
                bundle_path = _reference(manifest_path.parent, case["capture"],
                                         retention.maximum - retention.used)
            bundle, capture = _retain_capture(bundle_path, directory / "bundle", retention)
            row["capture"] = {"path": str(bundle.relative_to(output)), "sha256": _sha(bundle)}
            if "capture" in case and row["capture"]["sha256"] != case["capture"]["sha256"]:
                raise ValueError("capture manifest changed while retaining")
            documents["capture"] = capture
            if mode == "per-kernel" and capture["scope"].get("oracle") != "per-step-known-allocations":
                raise ValueError("per-kernel correctness requires every intermediate checkpoint")
            evidence = case.get("evidence", [])
            if not isinstance(evidence, list) or len(evidence) > 32:
                raise ValueError("case evidence must be a bounded array")
            for number, ref in enumerate(evidence):
                source = _reference(manifest_path.parent, ref, retention.maximum - retention.used)
                target = directory / ("evidence-%02d.json" % number)
                if retention.copy(source, target) != ref["sha256"]:
                    raise ValueError("evidence changed while retaining")
                documents["evidence:%d" % number] = _json(target)
                _finite(documents["evidence:%d" % number])
            request = capture["scope"].get("request", {})
            verified = request.get("attribution") == "verified"
            row["request_scope"] = "engine-verified-request" if verified else "caller-attested"
            row["metadata"] = _metadata(case.get("metadata", {}), documents, verified)
            speculation = request.get("speculation")
            if verified and isinstance(speculation, dict):
                work = {key: _integer(speculation[key], key) for key in
                        ("draft_tokens", "accepted_tokens", "rejected_tokens", "output_tokens")
                        if key in speculation}
                if work:
                    row["speculation_work"] = {
                        "values": work, "attribution": "engine-verified-request",
                        "evidence": {"source": "capture", "pointer": "/scope/request/speculation"}}
            input_hash, workload_hash = _fingerprints(capture)
            row.update(input_fingerprint=input_hash, workload_fingerprint=workload_hash)
            fingerprints.append((input_hash, workload_hash))
            candidate = _object(case.get("candidate"), "candidate")
            pipeline = _text(candidate.get("pipeline"), "candidate pipeline")
            kind = candidate.get("kind")
            if kind not in ("source", "manifest"):
                raise ValueError("candidate kind must be source or manifest")
            candidate_path = _reference(manifest_path.parent, candidate, retention.total_maximum)
            identity = (kind, candidate_path, candidate["sha256"])
            frozen = retention.candidates.get(identity)
            if frozen is None:
                if kind == "source":
                    frozen = directory / "candidate.metal"
                    retention.copy(candidate_path, frozen)
                else:
                    frozen = _retain_candidate(candidate_path, directory / "candidate", retention)
                retention.candidates[identity] = frozen
            # Only bytes are reused; every arm still validates the original inputs,
            # retained snapshots and invocation aliases, and rebuilds via replay.
            arguments = {"candidate_source" if kind == "source" else "candidate_manifest": frozen,
                         "pipeline": pipeline}
            if _sha(frozen) != candidate["sha256"]:
                raise ValueError("candidate receipt changed while retaining")
            row["candidate"] = {"kind": candidate["kind"], "pipeline": pipeline,
                                "path": str(frozen.relative_to(output)), "sha256": _sha(frozen)}
            retention.unchanged()
            for arm, arguments in (("baseline", {}), ("candidate", arguments)):
                try:
                    if budgets["max_seconds"] - (time.monotonic() - started) < 60:
                        raise ValueError("replay deadline exceeds remaining corpus time budget")
                    retention.unchanged()
                    validate_capture(bundle)
                    if _sha(frozen) != row["candidate"]["sha256"]:
                        raise ValueError("retained candidate changed")
                    replays += 1
                    remaining = budgets["max_seconds"] - (time.monotonic() - started)
                    if remaining <= 0:
                        raise ValueError("corpus time budget exhausted before replay")
                    replay = _object(replay_capture(bundle, repeats=1, timeout=min(60, remaining),
                                                    **arguments), "replay report")
                    _finite(replay)
                    retention.save(directory / (arm + "-replay.json"), replay)
                    row[arm + "_replay"] = replay
                    if replay.get("ok") is not True or replay.get("correctness_eligible") is not True:
                        raise ValueError(arm + " replay failed correctness")
                except (OSError, ValueError, TypeError, KeyError, IndexError, TimeoutError) as exc:
                    row["errors"].append(arm + ": " + str(exc))
            retention.unchanged()
            validate_capture(bundle)
            if _sha(frozen) != row["candidate"]["sha256"]:
                raise ValueError("retained candidate changed")
            if time.monotonic() - started > budgets["max_seconds"]:
                raise ValueError("corpus time budget exceeded")
            row["ok"] = not row["errors"]
        except (OSError, ValueError, TypeError, KeyError, IndexError, TimeoutError) as exc:
            row["errors"].append(str(exc))
        try:
            retention.save(directory / "case.json", row,
                           deadline=started + budgets["max_seconds"] if row["ok"] else None)
        except (OSError, ValueError) as exc:
            row["ok"] = False
            row["errors"].append(str(exc))
    try:
        retention.unchanged()
    except (OSError, ValueError) as exc:
        report["errors"].append(str(exc))
    report["breadth"] = {"declared_cases": len(cases), "fingerprinted_cases": len(fingerprints),
                         "distinct_inputs": len({pair[0] for pair in fingerprints}),
                         "distinct_workload_configs": len({pair[1] for pair in fingerprints}),
                         "distinct_input_workload_pairs": len(set(fingerprints)),
                         "repeated_input_workload_pairs": len(fingerprints) - len(set(fingerprints)),
                         "basis": "captured initial allocation bytes, inline bindings, and dispatch configuration; not case labels"}
    report["replays"] = replays
    report["retained_bytes"] = retention.used
    report["ok"] = not report["errors"] and all(row["ok"] for row in report["cases"])
    report["correctness_eligible"] = report["ok"]
    return _finish_report(output / "corpus.json", report, retention, started + budgets["max_seconds"])
