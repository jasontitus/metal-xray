"""Source-backed offline Metal builds. Byte equivalence, never guessed options.

A seal is an integrity receipt, not a signature or a claim of source authenticity.
Only explicitly supplied source, flags and library inputs are used. A captured
release library without matching build inputs cannot authorize a candidate.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import tempfile
import time


def _sha256(path, *, deadline=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            if deadline is not None:
                _remaining(deadline)
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    if deadline is not None:
        _remaining(deadline)
    return digest.hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _read_json(path):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result
    def nonfinite(value):
        raise ValueError("nonfinite JSON number: " + value)
    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite JSON number: " + value)
        return number
    return json.loads(Path(path).read_text(), object_pairs_hook=object_pairs,
                      parse_constant=nonfinite, parse_float=finite_float)


def _object(value, fields, name):
    if not isinstance(value, dict) or not set(fields) <= value.keys():
        raise ValueError(name + " must be an object containing " + ", ".join(sorted(fields)))
    return value


def _path_string(value, name):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError(name + " must be a nonempty path string")
    return value


def _absolute_file_name(path):
    # Compiler drivers (metallib -> air-lld, clang++ -> clang) dispatch by argv[0].
    # Resolve parent aliases but NEVER replace the executable basename.
    path = Path(path)
    return path.parent.resolve(strict=True) / path.name


def _write_sealed(path, value):
    value = dict(value)
    value["seal_sha256"] = hashlib.sha256(_json_bytes(value)).hexdigest()
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return value


def _load_sealed(path):
    value = _read_json(path)
    if not isinstance(value, dict):
        raise ValueError("receipt must be an object")
    seal = value.pop("seal_sha256", None)
    if seal != hashlib.sha256(_json_bytes(value)).hexdigest():
        raise ValueError("receipt seal mismatch")
    value["seal_sha256"] = seal
    return value


def _fingerprint(path, *, deadline=None):
    path = _absolute_file_name(path)
    if not path.is_file():
        raise ValueError("expected regular file: " + str(path))
    return {"path": str(path), "sha256": _sha256(path, deadline=deadline), "bytes": path.stat().st_size}


def _verify_file(record, *, deadline=None):
    _object(record, ("path", "sha256", "bytes"), "file fingerprint")
    _path_string(record["path"], "fingerprint path")
    if (not Path(record["path"]).is_absolute() or type(record["bytes"]) is not int or record["bytes"] < 0 or
            not isinstance(record["sha256"], str) or len(record["sha256"]) != 64 or
            any(character not in "0123456789abcdef" for character in record["sha256"])):
        raise ValueError("invalid file fingerprint")
    path = Path(record["path"])
    if not path.is_file() or path.stat().st_size != record["bytes"] or _sha256(path, deadline=deadline) != record["sha256"]:
        raise ValueError("file fingerprint mismatch: " + str(path))
    return path


def _relative(name):
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError("expected nonempty relative path")
    path = Path(name)
    if path.is_absolute() or any(part in ("..", ".") for part in name.split("/")):
        raise ValueError("path must stay inside its source tree: " + name)
    return path


def _inside(root, name):
    path = root / _relative(name)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("path escapes source tree: " + name)
    return path


def _flags(values, name):
    if not isinstance(values, list) or any(not isinstance(v, str) or not v or "\x00" in v for v in values):
        raise ValueError(name + " must be an explicit list of arguments")
    for value in values:
        if value in ("-c", "-E", "-S", "-o", "-isysroot", "--sysroot") or value.startswith(("-M", "@", "--sysroot=", "-o=")):
            raise ValueError(name + " contains a reserved output/dependency argument: " + value)
    return list(values)


def _environment(value):
    if not isinstance(value, dict) or any(not isinstance(k, str) or not isinstance(v, str) or "=" in k or "\x00" in k + v for k, v in value.items()):
        raise ValueError("environment must be an explicit string mapping")
    return dict(value)


def _deadline(timeout):
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise ValueError("compilation timeout must be finite seconds in (0, 3600]")
    return time.monotonic() + timeout


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("offline Metal compilation timed out: total deadline expired")
    return remaining


def _run(argv, cwd, environment, log, timeout=60, budget=None):
    with Path(log).open("wb") as output:
        process = subprocess.Popen(argv, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if budget is None:
                status = process.wait(timeout=timeout)
            else:
                deadline = time.monotonic() + timeout
                while True:
                    budget.check()
                    try:
                        status = process.wait(timeout=min(0.05, _remaining(deadline)))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                budget.check()
        except BaseException as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            process.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise ValueError("offline Metal compilation timed out: " + str(log)) from exc
            raise
    if status:
        detail = ""
        try:
            lines = [line.strip() for line in Path(log).read_text(errors="replace").splitlines()
                     if "error:" in line]
            if lines:
                detail = ": " + " | ".join(lines[:2])[:400]
        except OSError:
            pass
        raise ValueError("offline Metal compilation failed: " + str(log) + detail)


def _dependencies(depfile, cwd):
    # Clang make depfiles escape spaces and continue physical lines. -MT below
    # supplies a colon-free target; -MP is deliberately not enabled.
    text = Path(depfile).read_text().replace("\\\n", "")
    if ":" not in text:
        raise ValueError("compiler did not emit a dependency rule")
    return {str((cwd / item).resolve(strict=True)) for item in shlex.split(text.split(":", 1)[1])}


def _compile(manifest, workspace, destination, deadline=None, budget=None):
    deadline = _deadline(60) if deadline is None else deadline
    _remaining(deadline)
    destination.mkdir()
    unit = destination / ("unit.air" if manifest["compile_mode"] == "air" else "unit.metallib")
    deps = destination / "unit.d"
    compiler = manifest["compiler"]["path"]
    argv = [compiler, *manifest["compile_flags"], "-isysroot", manifest["sdk"]["path"],
            "-MD", "-MF", str(deps), "-MT", "unit"]
    if manifest["compile_mode"] == "air":
        argv.append("-c")
    # Keep the translation-unit identity stable across frozen working trees.
    # This does not rewrite absolute paths embedded by an incompatible capture.
    argv += [manifest["source"], "-o", str(unit)]
    _run(argv, workspace, manifest["environment"], destination / "compile.log",
         timeout=_remaining(deadline), **({"budget": budget} if budget is not None else {}))
    actual_dependencies = _dependencies(deps, workspace)
    inputs = [item["path"] for item in manifest["library_inputs"]]
    inputs.insert(manifest["unit_index"], str(unit))
    library = destination / "library.metallib"
    link_argv = [manifest["linker"]["path"], *manifest["link_flags"], *inputs, "-o", str(library)]
    _run(link_argv, workspace, manifest["environment"], destination / "link.log",
         timeout=_remaining(deadline), **({"budget": budget} if budget is not None else {}))
    if not library.is_file() or not library.stat().st_size:
        raise ValueError("compiler produced no library")
    _remaining(deadline)
    return library, actual_dependencies, [argv, link_argv]


def _sdk_record(sdk):
    sdk = Path(sdk).resolve(strict=True)
    settings = sdk / "SDKSettings.json"
    if not settings.is_file():
        settings = sdk / "SDKSettings.plist"
    return {"path": str(sdk), "settings": _fingerprint(settings)}


def _constant_identity(constants):
    if not isinstance(constants, list):
        raise ValueError("function constants must be a list")
    indices = set()
    for constant in constants:
        _object(constant, ("index",), "function constant")
        index = constant["index"]
        if type(index) is not int or not 0 <= index <= 65535 or index in indices:
            raise ValueError("function constants require unique uint16 indices")
        indices.add(index)
    return _json_bytes(sorted(constants, key=lambda constant: constant["index"]))


def seal_compilation(*, source_root, source, dependencies, compiler, linker, sdk,
                     compile_flags, link_flags, environment, captured_library,
                     entrypoint, constants, output, compile_mode="air",
                     library_inputs=None, unit_index=0, target_file=None):
    """Freeze an explicit offline compilation and prove its captured-library match.

    ``dependencies`` names every non-system include relative to ``source_root``.
    ``target_file`` optionally identifies a declared header/source file in
    ``source``/``dependencies`` that candidate builds substitute while still
    compiling ``source``. ``library_inputs`` supplies the other already-built
    units in linker order; the rebuilt source unit is inserted at ``unit_index``.
    ``compile_mode`` is ``metallib`` for Cooler's direct-to-library units,
    ``air`` for -c builds. All flags are caller-supplied; only output, SDK and
    depfile plumbing is added.
    """
    root = Path(source_root).resolve(strict=True)
    output = Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("provenance output must be outside the source tree")
    if compile_mode not in ("air", "metallib"):
        raise ValueError("compile_mode must be air or metallib")
    if not isinstance(entrypoint, str) or not entrypoint:
        raise ValueError("entrypoint and explicit function constants are required")
    _constant_identity(constants)
    if not isinstance(dependencies, list) or any(not isinstance(name, str) for name in dependencies):
        raise ValueError("dependencies must be a list of source-relative paths")
    source_name = str(_relative(source))
    names = sorted(set([source_name, *(str(_relative(name)) for name in dependencies)]))
    target_name = None
    if target_file is not None:
        target_name = str(_relative(target_file))
        if target_name not in names:
            raise ValueError("target_file must be the sealed source or a declared dependency")
    originals = {name: _fingerprint(_inside(root, name)) for name in names}
    library_inputs = [] if library_inputs is None else library_inputs
    if not isinstance(library_inputs, list) or type(unit_index) is not int or not 0 <= unit_index <= len(library_inputs):
        raise ValueError("invalid ordered library inputs/unit_index")
    manifest = {"version": 1, "kind": "metal-compilation", "source_root": str(root),
                "source": source_name, "originals": originals,
                "compiler": _fingerprint(compiler), "linker": _fingerprint(linker),
                "sdk": _sdk_record(sdk), "compile_flags": _flags(compile_flags, "compile_flags"),
                "link_flags": _flags(link_flags, "link_flags"), "environment": _environment(environment),
                "compile_mode": compile_mode, "unit_index": unit_index,
                "entrypoint": entrypoint, "constants": constants}
    if target_name is not None:
        manifest["target_file"] = target_name
    captured = _fingerprint(captured_library)
    additional = [_fingerprint(path) for path in library_inputs]
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "source"
    workspace.mkdir()
    manifest["files"] = {}
    for name, record in originals.items():
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(record["path"], target)
        manifest["files"][name] = _fingerprint(target)
        if manifest["files"][name]["sha256"] != record["sha256"]:
            raise ValueError("source changed while freezing: " + name)
    frozen = output / "captured.metallib"
    shutil.copyfile(captured["path"], frozen)
    manifest["captured_library"] = _fingerprint(frozen)
    if manifest["captured_library"]["sha256"] != captured["sha256"]:
        raise ValueError("captured library changed while freezing")
    manifest["library_inputs"] = []
    for index, record in enumerate(additional):
        target = output / ("input-%d.metallib" % index)
        shutil.copyfile(record["path"], target)
        copied = _fingerprint(target)
        if copied["sha256"] != record["sha256"]:
            raise ValueError("library input changed while freezing")
        manifest["library_inputs"].append(copied)
    baseline, deps, argv = _compile(manifest, workspace, output / "baseline")
    declared = {item["path"] for item in manifest["files"].values()}
    toolchain = Path(manifest["compiler"]["path"]).parent.parent
    manifest["system_dependencies"] = []
    for path in sorted(deps - declared):
        resolved = Path(path)
        if not (resolved.is_relative_to(Path(manifest["sdk"]["path"])) or resolved.is_relative_to(toolchain)):
            raise ValueError("undeclared source dependency: " + path)
        manifest["system_dependencies"].append(_fingerprint(path))
    if str(workspace / source_name) not in deps:
        raise ValueError("compiler dependency rule omits source")
    if target_name is not None and str(workspace / target_name) not in deps:
        raise ValueError("compiler dependency rule omits target_file")
    if _sha256(baseline) != captured["sha256"]:
        raise ValueError("baseline rebuild does not match captured metallib")
    manifest["baseline"] = _fingerprint(baseline)
    manifest["build_argv"] = argv
    return _write_sealed(output / "provenance.json", manifest)


def seal_from_manifest(recipe_path, output):
    """JSON CLI entrypoint. Input paths are relative to the recipe, not the cwd."""
    recipe_path = Path(recipe_path).resolve(strict=True)
    recipe = _read_json(recipe_path)
    required = {"source_root", "source", "dependencies", "compiler", "linker", "sdk", "compile_flags",
                "link_flags", "environment", "captured_library", "entrypoint", "constants"}
    optional = {"compile_mode", "library_inputs", "unit_index", "target_file"}
    if not isinstance(recipe, dict) or not required <= recipe.keys() or recipe.keys() - required - optional:
        raise ValueError("invalid Metal compilation recipe fields")
    for key in ("source_root", "compiler", "linker", "sdk", "captured_library"):
        path = recipe_path.parent / _path_string(recipe[key], key)
        recipe[key] = str(_absolute_file_name(path) if key in ("compiler", "linker") else path.resolve(strict=True))
    if "library_inputs" in recipe:
        if not isinstance(recipe["library_inputs"], list):
            raise ValueError("library_inputs must be a list")
        recipe["library_inputs"] = [str((recipe_path.parent / _path_string(path, "library input")).resolve(strict=True))
                                    for path in recipe["library_inputs"]]
    return seal_compilation(**recipe, output=output)


def verify_compilation(manifest_path, *, deadline=None):
    """Validate all frozen inputs and compiler/SDK identities without compiling."""
    if deadline is not None:
        _remaining(deadline)
    manifest = _load_sealed(manifest_path)
    if manifest.get("version") != 1 or manifest.get("kind") != "metal-compilation":
        raise ValueError("unsupported compilation provenance")
    _object(manifest, ("source", "compiler", "linker", "sdk", "captured_library", "baseline", "files",
                       "library_inputs", "system_dependencies", "compile_flags", "link_flags",
                       "environment", "compile_mode", "unit_index", "entrypoint", "constants"), "compilation")
    _relative(manifest["source"])
    _object(manifest["sdk"], ("path", "settings"), "SDK")
    _path_string(manifest["sdk"]["path"], "SDK path")
    if not isinstance(manifest["files"], dict) or manifest["source"] not in manifest["files"]:
        raise ValueError("compilation files must contain its source")
    for name in manifest["files"]:
        _relative(name)
    if "target_file" in manifest:
        target_name = str(_relative(manifest["target_file"]))
        if target_name != manifest["target_file"] or target_name not in manifest["files"]:
            raise ValueError("compilation target_file must be a declared file")
    if not isinstance(manifest["library_inputs"], list) or not isinstance(manifest["system_dependencies"], list):
        raise ValueError("compilation dependencies must be lists")
    if (manifest["compile_mode"] not in ("air", "metallib") or type(manifest["unit_index"]) is not int or
            not 0 <= manifest["unit_index"] <= len(manifest["library_inputs"])):
        raise ValueError("invalid compilation mode/unit index")
    if not isinstance(manifest["entrypoint"], str) or not manifest["entrypoint"]:
        raise ValueError("invalid compilation entrypoint/constants")
    _constant_identity(manifest["constants"])
    _flags(manifest["compile_flags"], "compile_flags")
    _flags(manifest["link_flags"], "link_flags")
    _environment(manifest["environment"])
    for record in [manifest["compiler"], manifest["linker"], manifest["sdk"]["settings"],
                   manifest["captured_library"], manifest["baseline"], *manifest["files"].values(),
                   *manifest["library_inputs"], *manifest["system_dependencies"]]:
        _verify_file(record, deadline=deadline)
    return manifest


def prepare_candidate(manifest_path, candidate_source, output, *, timeout=60):
    """Rebuild the sealed baseline, then compile a source replacement into a proof.

    Returned candidate fields are consumed by native capture replay; its caller
    selects the pipeline and must match baseline hash, entrypoint and constants.
    The native replay independently hashes the candidate and proof files.
    ``timeout`` bounds both baseline and candidate builds together.
    """
    return _prepare_candidate(manifest_path, candidate_source, output, _deadline(timeout))


class _RunCompilationCache:
    """Private causal build records, never authorization supplied by a receipt."""
    def __init__(self, root, deadline, *, budget=None):
        self.root, self.deadline, self.budget = Path(root), deadline, budget
        self.baselines = {}
        self.tools = {}
        self.local_candidates = set()
        self.counters = {"baseline_build_attempts": 0, "baseline_cache_hits": 0,
                         "candidate_build_attempts": 0, "local_candidate_verification_hits": 0,
                         "external_candidate_rebuilds": 0}

    def check_tools(self, manifest):
        identities = []
        for record in (manifest["compiler"], manifest["linker"]):
            _remaining(self.deadline)
            path = Path(record["path"])
            identity = (str(path.resolve(strict=True)), str(path.readlink()) if path.is_symlink() else None)
            previous = self.tools.setdefault(str(path), identity)
            if previous != identity:
                raise ValueError("compilation tool invocation alias changed: " + str(path))
            identities.append(identity)
        return identities

    def baseline(self, manifest, workspace, deadline):
        tools = self.check_tools(manifest)
        key = hashlib.sha256(_json_bytes({"compilation": manifest, "tool_invocations": tools})).hexdigest()
        if key in self.baselines:
            entry = self.baselines[key]
            if "error" in entry:
                raise ValueError(entry["error"])
            baseline = _verify_file(entry["artifact"], deadline=deadline)
            self.counters["baseline_cache_hits"] += 1
            return baseline, None, entry["argv"]
        directory = self.root / key
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        if self.budget is not None:
            self.budget.add(self.root)
        self.counters["baseline_build_attempts"] += 1
        try:
            baseline, dependencies, argv = _compile(
                manifest, workspace, directory / "baseline", deadline,
                **({"budget": self.budget} if self.budget is not None else {}))
            artifact = _fingerprint(baseline, deadline=deadline)
            if artifact["sha256"] != manifest["captured_library"]["sha256"]:
                raise ValueError("baseline rebuild does not match captured metallib")
            allowed = {str(workspace / name) for name in manifest["files"]}
            allowed.update(item["path"] for item in manifest["system_dependencies"])
            if dependencies - allowed:
                raise ValueError("baseline has unsealed dependencies")
            self.check_tools(manifest)
            self.baselines[key] = {"artifact": artifact, "argv": argv}
            return baseline, dependencies, argv
        except (ValueError, OSError) as exc:
            self.baselines[key] = {"error": str(exc)}
            raise

    def prepare(self, manifest, source, output):
        candidate = _prepare_candidate(manifest, source, output, self.deadline,
                                       budget=self.budget, compilation_cache=self)
        # Only a completed invocation of our actual compilation path creates this
        # witness. A loaded/resealed external receipt can never add an entry.
        self.local_candidates.add(_json_bytes(candidate))
        return candidate

    def verify(self, candidate, *, timeout=None):
        remaining = _remaining(self.deadline)
        return _verify_candidate(candidate, timeout=min(remaining, timeout) if timeout is not None else remaining,
                                 budget=self.budget, compilation_cache=self)


def _prepare_candidate(manifest_path, candidate_source, output, deadline, budget=None, compilation_cache=None):
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = verify_compilation(manifest_path, deadline=deadline)
    _remaining(deadline)
    output = Path(output).resolve()
    if output.is_relative_to(manifest_path.parent):
        raise ValueError("candidate output must not modify the sealed provenance tree")
    candidate = Path(candidate_source).resolve(strict=True)
    candidate_record = _fingerprint(candidate, deadline=deadline)
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "source"
    workspace.mkdir()
    if budget is not None:
        budget.add(output)
    for name, record in manifest["files"].items():
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if budget is None:
            shutil.copyfile(record["path"], target)
        else:
            budget.copy(record["path"], target)
    if compilation_cache is None:
        baseline, baseline_deps, baseline_argv = _compile(
            manifest, workspace, output / "baseline", deadline, **({"budget": budget} if budget is not None else {}))
    else:
        baseline, baseline_deps, baseline_argv = compilation_cache.baseline(manifest, workspace, deadline)
    baseline_hash = manifest["captured_library"]["sha256"]
    if compilation_cache is None and _sha256(baseline, deadline=deadline) != baseline_hash:
        raise ValueError("baseline rebuild does not match captured metallib")
    allowed = {str(workspace / name) for name in manifest["files"]}
    allowed.update(item["path"] for item in manifest["system_dependencies"])
    if baseline_deps is not None and baseline_deps - allowed:
        raise ValueError("baseline has unsealed dependencies")
    target_name = manifest.get("target_file", manifest["source"])
    if budget is None:
        shutil.copyfile(candidate, workspace / target_name)
    else:
        budget.copy(candidate, workspace / target_name)
    if _sha256(workspace / target_name, deadline=deadline) != candidate_record["sha256"]:
        raise ValueError("candidate source changed while freezing")
    if compilation_cache is not None:
        compilation_cache.counters["candidate_build_attempts"] += 1
    library, deps, argv = _compile(manifest, workspace, output / "candidate", deadline,
                                  **({"budget": budget} if budget is not None else {}))
    if deps - allowed:
        raise ValueError("candidate has unsealed dependencies")
    # Detect concurrent edits during either compiler invocation before issuing proof.
    verify_compilation(manifest_path, deadline=deadline)
    if compilation_cache is not None:
        compilation_cache.check_tools(manifest)
    for name, record in manifest["files"].items():
        expected = candidate_record["sha256"] if name == target_name else record["sha256"]
        if _sha256(workspace / name, deadline=deadline) != expected:
            raise ValueError("candidate build inputs changed during compilation")
    artifact = _fingerprint(library, deadline=deadline)
    proof_path = output / "candidate-provenance.json"
    proof = {"version": 1, "kind": "metal-candidate", "compilation_manifest": _fingerprint(manifest_path, deadline=deadline),
             "baseline_sha256": baseline_hash, "baseline_rebuild": _fingerprint(baseline, deadline=deadline),
             "candidate_source": _fingerprint(workspace / target_name, deadline=deadline),
             "artifact": artifact, "entrypoint": manifest["entrypoint"], "constants": manifest["constants"],
             "baseline_argv": baseline_argv, "candidate_argv": argv}
    if target_name != manifest["source"]:
        proof["target_file"] = target_name
    _write_sealed(proof_path, proof)
    candidate = {"library_kind": "metallib", "artifact": artifact["path"], "sha256": artifact["sha256"],
                 "metadata": {"provenance_manifest": str(proof_path), "provenance_sha256": _sha256(proof_path, deadline=deadline),
                              "baseline_sha256": baseline_hash, "entrypoint": manifest["entrypoint"],
                              "constants": manifest["constants"]}}
    (output / "candidate.json").write_text(json.dumps(candidate, sort_keys=True, indent=2) + "\n")
    if budget is not None:
        budget.check()
    _remaining(deadline)
    return candidate


def verify_candidate(candidate, *, timeout=60):
    """Rebuild and validate a candidate from candidate.json or its dictionary.

    Public seals detect accidental changes, not fabricated source/artifact claims.
    Independently rebuilding both arms establishes correspondence under the
    explicitly supplied compiler/toolchain; no compiler publisher is authenticated.
    """
    return _verify_candidate(candidate, timeout=timeout)


def _verify_candidate(candidate, *, timeout=60, budget=None, compilation_cache=None):
    deadline = _deadline(timeout)
    if isinstance(candidate, (str, Path)):
        candidate = _read_json(candidate)
    if not isinstance(candidate, dict) or candidate.get("library_kind") != "metallib":
        raise ValueError("expected a prepared metallib candidate")
    _object(candidate, ("artifact", "sha256", "metadata"), "candidate")
    _path_string(candidate["artifact"], "candidate artifact")
    metadata = candidate["metadata"]
    _object(metadata, ("provenance_manifest", "provenance_sha256", "baseline_sha256", "entrypoint", "constants"), "candidate metadata")
    _path_string(metadata["provenance_manifest"], "candidate proof path")
    proof_path = Path(metadata["provenance_manifest"])
    if _sha256(proof_path, deadline=deadline) != metadata["provenance_sha256"]:
        raise ValueError("candidate proof fingerprint mismatch")
    proof = _load_sealed(proof_path)
    if proof.get("version") != 1 or proof.get("kind") != "metal-candidate":
        raise ValueError("unsupported candidate proof")
    _object(proof, ("compilation_manifest", "baseline_rebuild", "candidate_source", "artifact",
                    "baseline_sha256", "entrypoint", "constants"), "candidate proof")
    compilation_path = _verify_file(proof["compilation_manifest"], deadline=deadline)
    compilation = verify_compilation(compilation_path, deadline=deadline)
    for key in ("artifact", "candidate_source", "baseline_rebuild"):
        _verify_file(proof[key], deadline=deadline)
    if (candidate["artifact"] != proof["artifact"]["path"] or
            candidate["sha256"] != proof["artifact"]["sha256"] or
            metadata["baseline_sha256"] != proof["baseline_rebuild"]["sha256"] or
            metadata["baseline_sha256"] != compilation["captured_library"]["sha256"]):
        raise ValueError("candidate artifact/baseline identity mismatch")
    for key in ("baseline_sha256", "entrypoint"):
        if _json_bytes(metadata[key]) != _json_bytes(proof[key]):
            raise ValueError("candidate metadata contradicts proof: " + key)
    for key in ("entrypoint",):
        if _json_bytes(proof[key]) != _json_bytes(compilation[key]):
            raise ValueError("candidate proof contradicts compilation: " + key)
    if _constant_identity(metadata["constants"]) != _constant_identity(proof["constants"]):
        raise ValueError("candidate metadata contradicts proof: constants")
    if _constant_identity(proof["constants"]) != _constant_identity(compilation["constants"]):
        raise ValueError("candidate proof contradicts compilation: constants")
    expected_target = compilation.get("target_file", compilation["source"])
    expected_proof_target = expected_target if expected_target != compilation["source"] else None
    if (expected_proof_target is None and "target_file" in proof) or proof.get("target_file") != expected_proof_target:
        raise ValueError("candidate proof contradicts compilation: target_file")
    if compilation_cache is not None:
        compilation_cache.check_tools(compilation)
    locally_built = compilation_cache is not None and _json_bytes(candidate) in compilation_cache.local_candidates
    if locally_built:
        compilation_cache.counters["local_candidate_verification_hits"] += 1
    else:
        if compilation_cache is not None:
            compilation_cache.counters["external_candidate_rebuilds"] += 1
        with tempfile.TemporaryDirectory(prefix="metal-xray-verify-candidate-") as temporary:
            options = {}
            if budget is not None:
                options["budget"] = budget
            if compilation_cache is not None:
                options["compilation_cache"] = compilation_cache
            rebuilt = _prepare_candidate(compilation_path, proof["candidate_source"]["path"],
                                         Path(temporary) / "build", deadline, **options)
            if rebuilt["sha256"] != candidate["sha256"]:
                raise ValueError("candidate rebuild does not match claimed metallib")
    # Compilation can take time: do not authorize artifacts changed meanwhile.
    for key in ("compilation_manifest", "artifact", "candidate_source", "baseline_rebuild"):
        _verify_file(proof[key], deadline=deadline)
    if _sha256(proof_path, deadline=deadline) != metadata["provenance_sha256"]:
        raise ValueError("candidate proof changed during verification")
    if compilation_cache is not None:
        compilation_cache.check_tools(compilation)
    _remaining(deadline)
    return candidate
