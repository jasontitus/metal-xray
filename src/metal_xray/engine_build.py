"""Isolated engine build recipes with frozen inputs and integrity receipts.

Recipes are trusted executable build instructions, not a sandbox for hostile
compilers. They never operate in the original checkout, share writable caches,
or claim runtime capabilities from a successful build alone.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import time

from .capture_provenance import (_absolute_file_name, _environment, _fingerprint, _inside,
                                 _json_bytes, _load_sealed, _object, _path_string,
                                 _read_json, _relative, _sha256, _verify_file, _write_sealed)

_EXCLUDED = {".git", ".zig-cache", ".zig-global-cache", ".ccache", "__pycache__",
             ".zig-toolchain", "zig-out", "build-capture", "node_modules", ".DS_Store"}
_CAPTURE_MARKERS = (b"metal_xray_capture_event", b"METAL_XRAY_CAPTURE_", b"mxray_event",
                    b"mxray_cooler_event", b"capture_mlx_support.h", b"capture_hook.h")
_TOKEN = re.compile(r"\{([^{}]+)\}")


def _tree(root, exclude=True):
    """Hash dereferenced files; detect symlink-directory cycles before copying."""
    root = Path(root).resolve(strict=True)
    records = {}
    def visit(directory, ancestors):
        resolved = directory.resolve(strict=True)
        if resolved in ancestors:
            raise ValueError("source directory symlink cycle: " + str(directory))
        for path in sorted(directory.iterdir()):
            if exclude and path.name in _EXCLUDED:
                continue
            name = path.relative_to(root).as_posix()
            if path.is_dir():
                visit(path, ancestors | {resolved})
            elif path.is_file():
                record = _fingerprint(path)
                records[name] = {"sha256": record["sha256"], "bytes": record["bytes"],
                                 "executable": bool(path.stat().st_mode & 0o111)}
            else:
                raise ValueError("source contains a missing/special file: " + str(path))
    visit(root, set())
    return records


def _tree_digest(records):
    import hashlib
    return hashlib.sha256(_json_bytes(records)).hexdigest()


def _copy_tree(source, destination, exclude=True):
    ignore = (lambda directory, names: set(names) & _EXCLUDED) if exclude else None
    shutil.copytree(source, destination, symlinks=False, ignore=ignore)


def _expand(value, paths):
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError("recipe arguments must be strings")
    def replace(match):
        if match[1] not in paths:
            raise ValueError("unknown recipe path token: " + match[0])
        return paths[match[1]]
    return _TOKEN.sub(replace, value)


def _argv(values, paths):
    if not isinstance(values, list) or not values:
        raise ValueError("command argv must be a nonempty list")
    argv = [_expand(value, paths) for value in values]
    if not Path(argv[0]).is_absolute() or not Path(argv[0]).is_file():
        raise ValueError("command executable must be an explicit existing absolute path")
    return argv


def _execute(argv, cwd, environment, log, timeout):
    if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
        raise ValueError("step timeout must be in (0, 3600] seconds")
    with log.open("wb") as stream:
        process = subprocess.Popen(argv, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            process.wait()
            raise
    if status:
        raise ValueError("engine recipe step failed (%d): %s" % (status, log))


def _capture_markers(paths):
    found = []
    overlap = max(map(len, _CAPTURE_MARKERS)) - 1
    for path in dict.fromkeys(paths):
        path = Path(path)
        if any(marker.decode() in path.name for marker in _CAPTURE_MARKERS):
            found.append(str(path))
            continue
        with path.open("rb") as stream:
            tail = b""
            while True:
                data = stream.read(1024 * 1024)
                if not data:
                    break
                window = tail + data
                if any(marker in window for marker in _CAPTURE_MARKERS):
                    found.append(str(path))
                    break
                tail = window[-overlap:]
    return sorted(set(found))


def _runtime_libraries(source, artifacts):
    known = {item["path"]: item for item in artifacts.values()}
    result = {}
    for directory, folders, files in os.walk(source):
        folders[:] = [name for name in folders if name not in _EXCLUDED or name == "zig-out"]
        for name in files:
            if name.endswith((".dylib", ".so", ".metallib")) or ".so." in name:
                path = Path(directory) / name
                result[str(path)] = known.get(str(path)) or _fingerprint(path)
    return result


def _resolve_recipe(recipe, base):
    if not isinstance(recipe, dict) or recipe.get("version") != 1:
        raise ValueError("engine recipe version must be 1")
    required = {"version", "engine", "source_root", "tools", "environment", "commands", "artifacts"}
    optional = {"inputs", "overlay", "generated_overlay", "capabilities", "model", "invocation", "runtime_dependencies", "verify_nax"}
    if not required <= recipe.keys() or recipe.keys() - required - optional:
        raise ValueError("invalid engine recipe fields")
    recipe = json.loads(json.dumps(recipe, allow_nan=False))
    if recipe["engine"] not in ("cooler", "mlx-serve"):
        raise ValueError("engine must be cooler or mlx-serve")
    def absolute(path):
        return str((base / _path_string(path, "recipe path")).resolve(strict=True))
    recipe["source_root"] = absolute(recipe["source_root"])
    if not isinstance(recipe["tools"], dict) or not recipe["tools"]:
        raise ValueError("explicit toolchain required")
    recipe["tools"] = {name: str(_absolute_file_name(base / _path_string(path, "tool path")))
                       for name, path in recipe["tools"].items()}
    recipe["environment"] = _environment(recipe["environment"])
    if not isinstance(recipe["commands"], list) or not recipe["commands"]:
        raise ValueError("build commands required")
    if not isinstance(recipe["artifacts"], dict) or "executable" not in recipe["artifacts"]:
        raise ValueError("named artifacts must include executable")
    for field in ("inputs", "overlay", "capabilities", "runtime_dependencies"):
        if field in recipe and not isinstance(recipe[field], dict):
            raise ValueError(field + " must be an object")
    recipe["runtime_dependencies"] = {name: absolute(path) for name, path in recipe.get("runtime_dependencies", {}).items()}
    for name in recipe["artifacts"].values():
        _relative(name)
    for target, path in recipe.get("inputs", {}).items():
        relative = _relative(target)
        if set(relative.parts) & _EXCLUDED:
            raise ValueError("external inputs cannot occupy excluded build/cache directories")
        recipe["inputs"][target] = absolute(path)
    for target, overlay in recipe.get("overlay", {}).items():
        relative = _relative(target)
        if set(relative.parts) & _EXCLUDED:
            raise ValueError("overlays cannot occupy excluded build/cache directories")
        if not isinstance(overlay, dict) or set(overlay) != {"source", "before_sha256"}:
            raise ValueError("overlay needs source and before_sha256 (null for new files)")
        overlay["source"] = absolute(overlay["source"])
    if recipe.get("generated_overlay"):
        generated = recipe["generated_overlay"]
        _object(generated, ("producer", "hook_header"), "generated_overlay")
        if set(generated) != {"producer", "hook_header"} or generated["producer"] != recipe["engine"]:
            raise ValueError("generated overlay must match engine and provide hook_header")
        generated["hook_header"] = absolute(generated["hook_header"])
    if recipe.get("model"):
        _object(recipe["model"], ("id", "path"), "model")
        if set(recipe["model"]) != {"id", "path"}:
            raise ValueError("model needs id and path")
        recipe["model"]["path"] = absolute(recipe["model"]["path"])
    if recipe.get("invocation"):
        _object(recipe["invocation"], ("argv", "environment"), "invocation")
    if "verify_nax" in recipe:
        if not isinstance(recipe["verify_nax"], bool):
            raise ValueError("verify_nax must be a boolean")
        if recipe["verify_nax"] and not {"metallib", "mlx"} <= set(recipe["artifacts"]):
            raise ValueError("verify_nax requires metallib and mlx artifacts")
    return recipe


def _instrumentation_audit(receipt):
    snapshot = Path(receipt["frozen_source_root"])
    markers = set(_capture_markers(
        [snapshot / name for name in receipt["frozen_sources"]] +
        [Path(item["path"]) for item in receipt["artifacts"].values()] +
        [Path(item["path"]) for item in receipt["runtime_libraries"].values()]))
    environment = _environment(receipt["environment"])
    if receipt["invocation"] is not None:
        _object(receipt["invocation"], ("environment",), "invocation")
        environment = {**environment, **_environment(receipt["invocation"]["environment"])}
    for key in environment:
        if key.startswith(("METAL_XRAY_CAPTURE_", "DYLD_INSERT_LIBRARIES", "LD_PRELOAD")):
            markers.add("environment:" + key)
    recipe = _object(_read_json(receipt["recipe"]["path"]), (), "build recipe")
    status = "capture" if markers or recipe.get("generated_overlay") else "none"
    return status, {"scope": "known-metal-xray-markers", "matches": sorted(markers)}


def _runtime_closure(executable, invocation, libraries):
    """Resolve the host Mach-O load-command closure, never launch an engine."""
    root = _verify_file(executable).resolve(strict=True)
    if invocation is not None:
        _object(invocation, ("argv", "cwd", "environment"), "invocation")
        argv = invocation["argv"]
        if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) for arg in argv):
            raise ValueError("invocation argv must be a nonempty string list")
        if Path(argv[0]).resolve(strict=True) != root:
            raise ValueError("invocation must launch the receipted executable")
        _path_string(invocation["cwd"], "invocation cwd")
        if not Path(invocation["cwd"]).is_absolute() or not Path(invocation["cwd"]).is_dir():
            raise ValueError("invocation cwd must be an existing absolute directory")
        environment = _environment(invocation["environment"])
        if any(key.startswith(("DYLD_", "LD_")) for key in environment):
            raise ValueError("unsupported dynamic loader environment override")
    with root.open("rb") as stream:
        magic = stream.read(4)
    if magic not in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe",
                     b"\xfe\xed\xfa\xce", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
                     b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca"):
        return {"verified": False, "scope": "non-Mach-O", "images": {}, "edges": []}
    if platform.system() != "Darwin":
        raise ValueError("Mach-O closure verification requires Darwin")
    inspector = _fingerprint("/usr/bin/otool")
    cache_contains = getattr(ctypes.CDLL(None), "_dyld_shared_cache_contains_path", None)
    if cache_contains is None:
        raise ValueError("dyld shared-cache membership API unavailable")
    cache_contains.argtypes = [ctypes.c_char_p]
    cache_contains.restype = ctypes.c_bool
    cache_membership = {}
    inventory = {}
    for record in libraries.values():
        path = _verify_file(record).resolve(strict=True)
        if str(path) in inventory and inventory[str(path)] != (record["sha256"], record["bytes"]):
            raise ValueError("conflicting runtime library inventory")
        inventory[str(path)] = (record["sha256"], record["bytes"])
    architecture = platform.machine()
    deadline = time.monotonic() + 30
    images, commands, edges, seen = {}, {}, {}, set()
    load_commands = {"LC_LOAD_DYLIB", "LC_LOAD_WEAK_DYLIB", "LC_REEXPORT_DYLIB",
                     "LC_LOAD_UPWARD_DYLIB", "LC_LAZY_LOAD_DYLIB"}

    def system_image(path):
        if not str(path).startswith(("/usr/lib/", "/System/Library/")):
            return False
        if path not in cache_membership:
            cache_membership[path] = bool(cache_contains(os.fsencode(path)))
        return cache_membership[path]

    def expand(name, loader):
        for token, directory in (("@loader_path", loader.parent), ("@executable_path", root.parent)):
            if name == token:
                return directory
            if name.startswith(token + "/"):
                return (directory / name[len(token) + 1:]).resolve()
        if Path(name).is_absolute():
            return Path(name).resolve()
        raise ValueError("unsupported relative dyld path: " + name)

    with tempfile.TemporaryDirectory(prefix="metal-xray-dyld-") as temporary:
        log = Path(temporary) / "load-commands.log"
        def inspect(path):
            if path in commands:
                return commands[path]
            if len(commands) >= 256:
                raise ValueError("dynamic library closure exceeds 256 images")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError("dynamic library closure inspection timed out")
            _execute([inspector["path"], "-arch", architecture, "-l", str(path)],
                     path.parent, {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}, log, min(5, remaining))
            if log.stat().st_size > 8 * 1024 * 1024:
                raise ValueError("Mach-O load commands exceed inspection budget")
            dependencies, rpaths, command = [], [], None
            for line in log.read_text().splitlines():
                text = line.strip()
                if text.startswith("cmd LC_"):
                    command = text[4:]
                    if command == "LC_DYLD_ENVIRONMENT":
                        raise ValueError("embedded dyld environment is unsupported")
                elif command in load_commands and text.startswith("name "):
                    dependencies.append(text[5:].rsplit(" (offset ", 1)[0])
                elif command == "LC_RPATH" and text.startswith("path "):
                    rpaths.append(text[5:].rsplit(" (offset ", 1)[0])
            commands[path] = (dependencies, rpaths)
            return commands[path]

        def visit(path, inherited):
            dependencies, local = inspect(path)
            search = tuple(dict.fromkeys([*(expand(name, path) for name in local), *inherited]))
            key = (path, search)
            if key in seen:
                return
            if len(seen) >= 1024:
                raise ValueError("dynamic library closure has ambiguous/excessive runpath chains")
            seen.add(key)
            for name in dependencies:
                if name.startswith("@rpath/"):
                    candidates = [(directory / name[len("@rpath/"):]).resolve() for directory in search]
                    target = next((item for item in candidates if item.is_file() or system_image(item)), None)
                    if target is None:
                        raise ValueError("unresolved dynamic library: " + name)
                else:
                    target = expand(name, path)
                edge = (str(path), name)
                if edge in edges and edges[edge] != str(target):
                    raise ValueError("ambiguous dynamic library resolution: " + name)
                edges[edge] = str(target)
                if system_image(target):
                    continue  # Exempt only confirmed images in the actual shared cache.
                if not target.is_file():
                    raise ValueError("missing dynamic library: " + str(target))
                record = _fingerprint(target)
                if inventory.get(str(target)) != (record["sha256"], record["bytes"]):
                    raise ValueError("resolved dynamic library is absent from runtime inventory: " + str(target))
                images[str(target)] = record
                visit(target, search)
        visit(root, ())
    for record in [executable, inspector, *images.values()]:
        _verify_file(record)
    return {"verified": invocation is not None, "scope": "Mach-O-load-command-closure",
            "architecture": architecture, "inspector": inspector,
            "system": {"release": os.uname().release, "version": os.uname().version},
            "images": images, "edges": [{"loader": loader, "install_name": name, "resolved": target}
                                      for (loader, name), target in sorted(edges.items())]}


def verify_mlx_nax_artifacts(metallib_path, libmlx_path, *, min_minos=(26, 2)) -> dict:
    """Verify AOT mlx.metallib contains NAX symbols and libmlx targets min_minos."""
    if (not isinstance(min_minos, (tuple, list)) or len(min_minos) != 2
            or any(type(part) is not int or part < 0 for part in min_minos)):
        raise ValueError("min_minos must be a (major, minor) integer tuple")
    min_minos_tuple = (min_minos[0], min_minos[1])
    metallib = Path(metallib_path)
    if not metallib.is_file():
        raise ValueError("metallib artifact not found: " + str(metallib_path))
    libmlx = Path(libmlx_path)
    if not libmlx.is_file():
        raise ValueError("libmlx artifact not found: " + str(libmlx_path))
    needle = b"_nax"
    nax_symbol_hits = 0
    tail = b""
    with metallib.open("rb") as stream:
        magic = stream.read(4)
        if magic != b"MTLB":
            raise ValueError("metallib artifact does not have MTLB magic header: " + str(metallib))
        while True:
            chunk = stream.read(4 * 1024 * 1024)
            if not chunk:
                break
            window = tail + chunk
            nax_symbol_hits += window.count(needle)
            tail = window[-(len(needle) - 1):]
    if nax_symbol_hits <= 0:
        raise ValueError("metallib contains no _nax symbols: " + str(metallib))
    result = subprocess.run(
        ["/usr/bin/otool", "-arch", platform.machine(), "-l", str(libmlx)],
        capture_output=True, text=True, timeout=30, check=False,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise ValueError(f"otool -l failed for {libmlx}: {detail}")
    found_minos = []
    in_build_version = False
    for line in result.stdout.splitlines():
        text = line.strip()
        if text.startswith("cmd LC_"):
            in_build_version = text == "cmd LC_BUILD_VERSION"
        elif in_build_version and text.startswith("minos "):
            raw = text[6:].strip().split()[0]
            parts = raw.split(".")
            if len(parts) < 2 or not all(part.isdigit() for part in parts):
                raise ValueError("invalid LC_BUILD_VERSION minos value: " + raw)
            found_minos.append((int(parts[0]), int(parts[1])))
    if not found_minos:
        raise ValueError("LC_BUILD_VERSION minos not found in " + str(libmlx))
    lowest = min(found_minos)
    if lowest < min_minos_tuple:
        raise ValueError(
            f"libmlx minos {lowest[0]}.{lowest[1]} is below required "
            f"{min_minos_tuple[0]}.{min_minos_tuple[1]}"
        )
    return {
        "verified": True,
        "nax_symbol_hits": nax_symbol_hits,
        "libmlx_minos": f"{lowest[0]}.{lowest[1]}",
    }


def run_recipe(recipe_path, output):
    """Build in a new output/source tree; return and persist build-receipt.json.

    Argument tokens: {source}, {output}, {tool:NAME}, {model}. External inputs
    map source-relative destinations to files/directories, copied before overlay.
    Explicit overlay entries require a preimage hash (null means absent).
    Capability probes are {argv, expected, timeout}; stdout must be exact JSON.
    Invocation is a frozen {argv, environment} object for the corpus/engine owner.
    runtime_dependencies names external dynamic libraries, such as Homebrew webp.
    All staged dylibs/shared objects/metallibs are fingerprinted automatically.
    """
    recipe_path = Path(recipe_path).resolve(strict=True)
    recipe = _resolve_recipe(_read_json(recipe_path), recipe_path.parent)
    original = Path(recipe["source_root"])
    output = Path(output).resolve()
    if output.is_relative_to(original) or original.is_relative_to(output):
        raise ValueError("output and original checkout must be disjoint")
    tools = {name: _fingerprint(path) for name, path in recipe["tools"].items()}
    external_libraries = {name: _fingerprint(path) for name, path in recipe["runtime_dependencies"].items()}
    before = _tree(original)
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    _copy_tree(original, source)
    if _tree(source) != before:
        raise ValueError("original changed during source snapshot")
    paths = {"source": str(source), "output": str(output)}
    paths.update({"tool:" + name: item["path"] for name, item in tools.items()})
    input_records = {}
    for target, origin in recipe.get("inputs", {}).items():
        destination = _inside(source, target)
        origin = Path(origin)
        if destination.exists():
            raise ValueError("input destination already exists: " + target)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if origin.is_dir():
            expected = _tree(origin, exclude=False)
            _copy_tree(origin, destination, exclude=False)
            if _tree(destination, exclude=False) != expected:
                raise ValueError("external input changed while freezing: " + str(origin))
            input_records[target] = {"origin": str(origin), "files": expected}
        else:
            expected = _fingerprint(origin)
            shutil.copy2(origin, destination)
            if _sha256(destination) != expected["sha256"]:
                raise ValueError("external input changed while freezing: " + str(origin))
            input_records[target] = {"origin": str(origin), "file": _fingerprint(destination)}
    overlay_records = {}
    for target, item in recipe.get("overlay", {}).items():
        destination = _inside(source, target)
        actual = _sha256(destination) if destination.is_file() else None
        if actual != item["before_sha256"]:
            raise ValueError("overlay preimage mismatch: " + target)
        origin = _fingerprint(item["source"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin["path"], destination)
        if _sha256(destination) != origin["sha256"]:
            raise ValueError("overlay changed while freezing: " + target)
        overlay_records[target] = {"before_sha256": actual, "after_sha256": origin["sha256"]}
    if recipe.get("generated_overlay"):
        hook = source / "metal_xray_capture_hook.h"
        if hook.exists():
            raise ValueError("generated capture hook would overwrite an existing file")
        shutil.copyfile(recipe["generated_overlay"]["hook_header"], hook)
        if recipe["engine"] == "cooler":
            from .capture_cooler import instrumentation
        else:
            from .capture_mlx_serve import instrumentation
        replacements = instrumentation(source, str(hook))
        if set(replacements) & set(overlay_records):
            raise ValueError("generated and explicit overlays overlap")
        for target, text in replacements.items():
            destination = _inside(source, target)
            actual = _sha256(destination) if destination.is_file() else None
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text)
            overlay_records[target] = {"before_sha256": actual, "after_sha256": _sha256(destination)}
        overlay_records[hook.relative_to(source).as_posix()] = {"before_sha256": None, "after_sha256": _sha256(hook)}
    frozen_sources = _tree(source)
    # Retain a separate immutable input snapshot: generators legitimately rewrite
    # registry/source files in the working tree. Verification checks this snapshot.
    snapshot = output / "inputs"
    _copy_tree(source, snapshot)
    if _tree(snapshot) != frozen_sources:
        raise ValueError("source changed while freezing build inputs")
    model = None
    if recipe.get("model"):
        model_path = Path(recipe["model"]["path"])
        model = dict(recipe["model"])
        if model_path.is_dir():
            model["files"] = _tree(model_path, exclude=False)
            model["sha256"] = _tree_digest(model["files"])
        else:
            model["file"] = _fingerprint(model_path)
        paths["model"] = str(model_path)
    environment = {key: _expand(value, paths) for key, value in recipe["environment"].items()}
    for key, relative in {"HOME": "home", "TMPDIR": "tmp", "ZIG_GLOBAL_CACHE_DIR": "zig-global-cache", "CCACHE_DIR": "ccache"}.items():
        expected = output / relative
        if key in environment and Path(environment[key]).resolve() != expected:
            raise ValueError(key + " must use the isolated output directory")
        expected.mkdir()
        environment[key] = str(expected)
    logs = output / "logs"
    logs.mkdir()
    commands = []
    # Remove only our copied executable, so a successful no-op cannot reuse it.
    # An actual deterministic rebuild may legitimately produce identical bytes.
    executable_target = _inside(source, recipe["artifacts"]["executable"])
    if executable_target.exists():
        executable_target.unlink()
    try:
        for index, command in enumerate(recipe["commands"]):
            if not isinstance(command, dict) or set(command) - {"argv", "timeout"} or "argv" not in command:
                raise ValueError("command needs argv and optional timeout")
            argv = _argv(command["argv"], paths)
            if argv[0] not in {item["path"] for item in tools.values()}:
                raise ValueError("build executable is not a declared tool")
            log = logs / ("build-%03d.log" % index)
            _execute(argv, source, environment, log, command.get("timeout", 600))
            commands.append({"argv": argv, "cwd": str(source), "log": _fingerprint(log)})
        artifacts = {name: _fingerprint(_inside(source, relative)) for name, relative in recipe["artifacts"].items()}
        runtime_libraries = _runtime_libraries(source, artifacts)
        runtime_libraries.update({item["path"]: item for item in external_libraries.values()})
        verified = {}
        for index, (name, probe) in enumerate(recipe.get("capabilities", {}).items()):
            if not isinstance(probe, dict) or set(probe) - {"argv", "expected", "timeout"} or not {"argv", "expected"} <= probe.keys():
                raise ValueError("capability probe needs argv and expected JSON")
            argv = _argv(probe["argv"], paths)
            log = logs / ("capability-%03d.log" % index)
            executable = _fingerprint(argv[0])
            _execute(argv, source, environment, log, probe.get("timeout", 30))
            if log.stat().st_size > 1024 * 1024:
                raise ValueError("capability probe output exceeds 1 MiB")
            observed = _read_json(log)
            if _json_bytes(observed) != _json_bytes(probe["expected"]):
                raise ValueError("capability probe mismatch: " + name)
            verified[name] = {"argv": argv, "executable": executable, "observed": observed, "log": _fingerprint(log)}
    finally:
        if _tree(original) != before:
            raise ValueError("original checkout changed during build; no receipt issued")
    for record in [*tools.values(), *runtime_libraries.values(), *artifacts.values()]:
        _verify_file(record)
    invocation = None
    if recipe.get("invocation"):
        invocation = recipe["invocation"]
        if set(invocation) != {"argv", "environment"}:
            raise ValueError("invocation needs argv and environment")
        invocation = {"argv": _argv(invocation["argv"], paths), "cwd": str(source),
                      "environment": {key: _expand(value, paths) for key, value in _environment(invocation["environment"]).items()}}
        if invocation["argv"][0] != artifacts["executable"]["path"]:
            raise ValueError("invocation must launch the built executable")
    runtime_closure = _runtime_closure(artifacts["executable"], invocation, runtime_libraries)
    nax_verification = None
    if recipe.get("verify_nax"):
        if not {"metallib", "mlx"} <= set(artifacts):
            raise ValueError("verify_nax requires metallib and mlx artifacts")
        nax_verification = verify_mlx_nax_artifacts(
            artifacts["metallib"]["path"], artifacts["mlx"]["path"]
        )
    frozen_recipe = output / "recipe.json"
    frozen_recipe.write_text(json.dumps(recipe, sort_keys=True, indent=2) + "\n")
    receipt = {"version": 1, "kind": "engine-build", "engine": recipe["engine"],
               "output": str(output), "source_root": str(original), "source_sha256": _tree_digest(before),
               "original_files": before, "frozen_source_root": str(snapshot), "frozen_sources": frozen_sources,
               "frozen_source_sha256": _tree_digest(frozen_sources), "recipe": _fingerprint(frozen_recipe),
               "tools": tools, "inputs": input_records, "overlay": overlay_records,
               "environment": environment, "commands": commands, "artifacts": artifacts,
               "runtime_libraries": runtime_libraries,
               "runtime_closure": runtime_closure,
               "verified_capabilities": verified, "model": model, "invocation": invocation,
               "verification_scope": "build-and-explicit-probes" if verified else "build-integrity-only"}
    if nax_verification is not None:
        receipt["nax_verification"] = nax_verification
    receipt["instrumentation"], receipt["instrumentation_audit"] = _instrumentation_audit(receipt)
    return _write_sealed(output / "build-receipt.json", receipt)


def verify_build_receipt(path):
    """Verify frozen build inputs, executable/dependencies and probe evidence."""
    return _verify_build_receipt(path, check_closure=True)


def _verify_build_receipt(path, *, check_closure):
    receipt = _load_sealed(path)
    if receipt.get("version") != 1 or receipt.get("kind") != "engine-build":
        raise ValueError("unsupported engine build receipt")
    _object(receipt, ("recipe", "tools", "artifacts", "commands", "verified_capabilities",
                      "frozen_source_root", "frozen_sources", "frozen_source_sha256",
                      "model", "instrumentation", "instrumentation_audit", "runtime_libraries", "invocation", "environment"), "engine receipt")
    for field in ("tools", "artifacts", "verified_capabilities", "frozen_sources", "runtime_libraries"):
        _object(receipt[field], (), field)
    _object(receipt["artifacts"], ("executable",), "artifacts")
    if not isinstance(receipt["commands"], list):
        raise ValueError("receipt commands must be a list")
    for command in receipt["commands"]:
        _object(command, ("argv", "log"), "build command")
    _path_string(receipt["frozen_source_root"], "frozen source root")
    _verify_file(receipt["recipe"])
    for record in [*receipt["tools"].values(), *receipt["artifacts"].values(), *receipt["runtime_libraries"].values(),
                   *(item["log"] for item in receipt["commands"])]:
        _verify_file(record)
    for probe in receipt["verified_capabilities"].values():
        _object(probe, ("executable", "log", "observed"), "capability probe")
        _verify_file(probe["executable"])
        log = _verify_file(probe["log"])
        if _json_bytes(_read_json(log)) != _json_bytes(probe["observed"]):
            raise ValueError("capability receipt contradicts probe output")
    records = _tree(receipt["frozen_source_root"])
    if records != receipt["frozen_sources"] or _tree_digest(records) != receipt["frozen_source_sha256"]:
        raise ValueError("frozen engine sources changed")
    if receipt["model"]:
        model = receipt["model"]
        _object(model, ("path",), "model")
        if "file" in model:
            _verify_file(model["file"])
        else:
            _object(model, ("files",), "model")
            _path_string(model["path"], "model path")
            if _tree(model["path"], exclude=False) != model["files"]:
                raise ValueError("model identity changed")
    if check_closure:
        _object(receipt, ("runtime_closure",), "engine receipt")
        actual = _runtime_closure(receipt["artifacts"]["executable"], receipt["invocation"], receipt["runtime_libraries"])
        if actual != receipt["runtime_closure"]:
            raise ValueError("resolved dynamic library closure changed")
    status, audit = _instrumentation_audit(receipt)
    if status != receipt["instrumentation"] or audit != receipt["instrumentation_audit"]:
        raise ValueError("instrumentation audit changed")
    recipe_data = _object(_read_json(receipt["recipe"]["path"]), (), "build recipe")
    if recipe_data.get("verify_nax") or "nax_verification" in receipt:
        _object(receipt.get("nax_verification"), ("verified", "nax_symbol_hits", "libmlx_minos"), "nax_verification")
        _object(receipt["artifacts"], ("metallib", "mlx"), "artifacts")
        actual_nax = verify_mlx_nax_artifacts(
            receipt["artifacts"]["metallib"]["path"], receipt["artifacts"]["mlx"]["path"]
        )
        if actual_nax != receipt["nax_verification"]:
            raise ValueError("NAX artifact verification changed")
    return receipt


def attest_runtime_closure(path, *, remove_library_path=False, runtime_dependencies=None):
    """Finalize an in-flight build receipt using measured loader resolution.

    Only the never-executed launch's DYLD_LIBRARY_PATH may be removed. Additional
    external libraries are fingerprinted, not inferred from similarly named files.
    Original build/source/model evidence is preserved and reverified.
    """
    path = Path(path).resolve(strict=True)
    original_hash = _sha256(path)
    receipt = _verify_build_receipt(path, check_closure=False)
    previous_invocation = json.loads(json.dumps(receipt["invocation"]))
    if remove_library_path:
        _object(receipt["invocation"], ("environment",), "invocation")
        _environment(receipt["invocation"]["environment"])
        receipt["invocation"]["environment"].pop("DYLD_LIBRARY_PATH", None)
    if runtime_dependencies is None:
        runtime_dependencies = {}
    if not isinstance(runtime_dependencies, dict):
        raise ValueError("runtime_dependencies must be an object")
    for value in runtime_dependencies.values():
        record = _fingerprint(_path_string(value, "external runtime library"))
        previous = receipt["runtime_libraries"].get(record["path"])
        if previous is not None and previous != record:
            raise ValueError("external runtime library contradicts existing inventory")
        receipt["runtime_libraries"][record["path"]] = record
    receipt["runtime_closure"] = _runtime_closure(
        receipt["artifacts"]["executable"], receipt["invocation"], receipt["runtime_libraries"])
    if not receipt["runtime_closure"]["verified"]:
        raise ValueError("runtime closure attestation requires an explicit Mach-O invocation")
    _verify_build_receipt(path, check_closure=False)
    if _sha256(path) != original_hash:
        raise ValueError("build receipt changed during closure attestation")
    for record in receipt["runtime_libraries"].values():
        _verify_file(record)
    receipt["instrumentation"], receipt["instrumentation_audit"] = _instrumentation_audit(receipt)
    receipt["runtime_closure_attestation"] = {
        "previous_receipt_sha256": original_hash, "superseded_invocation": previous_invocation}
    receipt.pop("seal_sha256")
    return _write_sealed(path, receipt)


def _build_jobs(jobs=None):
    if jobs is None:
        return max(2, min(64, (os.cpu_count() or 4) - 2))
    if type(jobs) is not int or not 1 <= jobs <= 64:
        raise ValueError("build jobs must be an integer in [1, 64]")
    return jobs


def cooler_recipe(*, source_root, tools, environment, version, archs,
                  generated_overlay=None, overlay=None, inputs=None, capabilities=None,
                  model=None, invocation=None, runtime_dependencies=None, jobs=None,
                  metallib=None):
    """Reviewed Sushi Cooler capture-sushi recipe; no shader provenance is inferred.

    An uninstrumented build uses the normal default install target instead.
    The capture target is introduced by capture_cooler.instrumentation.
    """
    target = ["capture-sushi"] if generated_overlay else []
    job_flag = f"-j{_build_jobs(jobs)}"
    metallib_path = (metallib if metallib is not None
                     else ("lib/sushi.metallib" if generated_overlay else "zig-out/lib/sushi.metallib"))
    return {"version": 1, "engine": "cooler", "source_root": str(source_root),
            "tools": tools, "environment": environment,
            "commands": [{"argv": ["{tool:zig}", "build", *target, "-Doptimize=ReleaseFast",
                                    "-Darchs=" + archs, "-Dversion=" + version,
                                    "-Dgit-describe=v" + version + ("-metal-xray-capture" if generated_overlay else ""), job_flag]}],
            "artifacts": {"executable": "zig-out/bin/sushi", "metallib": metallib_path},
            "generated_overlay": generated_overlay, "overlay": overlay or {}, "inputs": inputs or {},
            "runtime_dependencies": runtime_dependencies or {},
            "capabilities": capabilities or {}, "model": model, "invocation": invocation}

def mlx_serve_recipe(*, source_root, tools, environment, fmt_directory,
                     generated_overlay=None, overlay=None, inputs=None, capabilities=None,
                     model=None, invocation=None, runtime_dependencies=None,
                     json_directory="vendor/json", gguf_directory="vendor/gguflib", jobs=None,
                     metal_jit: bool | None = None, verify_nax: bool = False):
    """Reviewed MLX/MLX-C CMake builds followed by the isolated Zig server build.

    Explicit tools include zig, cmake, ninja, cc and cxx. fmt_directory must be
    a source-relative staged fmt CMake directory (supply it through inputs).
    Existing pinned MLX, MLX-C and metal-cpp sources are required; no downloads.
    Frozen json and gguflib source directories must also be supplied via inputs.
    """
    if metal_jit is not None and not isinstance(metal_jit, bool):
        raise ValueError("metal_jit must be a boolean or None")
    if not isinstance(verify_nax, bool):
        raise ValueError("verify_nax must be a boolean")
    use_metal_jit = True if metal_jit is None else metal_jit
    if verify_nax and use_metal_jit:
        raise ValueError("verify_nax requires metal_jit=False (AOT mlx.metallib build)")
    _relative(fmt_directory)
    _relative(json_directory)
    _relative(gguf_directory)
    job_flag = f"-j{_build_jobs(jobs)}"
    common = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_OSX_DEPLOYMENT_TARGET=26.2",
              "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_PREFIX={source}/lib/mlx",
              "-DCMAKE_MAKE_PROGRAM={tool:ninja}", "-DCMAKE_C_COMPILER={tool:cc}",
              "-DCMAKE_CXX_COMPILER={tool:cxx}"]
    commands = [
        ["{tool:cmake}", "-S", "{source}/lib/mlx-src", "-B", "{output}/build/mlx", *common,
         "-DMLX_METAL_JIT=ON" if use_metal_jit else "-DMLX_METAL_JIT=OFF",
         "-DMLX_BUILD_TESTS=OFF", "-DMLX_BUILD_EXAMPLES=OFF",
         "-DMLX_BUILD_PYTHON_BINDINGS=OFF", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
         "-DFETCHCONTENT_SOURCE_DIR_METAL_CPP={source}/lib/mlx/include/metal_cpp",
         "-DFETCHCONTENT_SOURCE_DIR_JSON={source}/" + json_directory,
         "-DFETCHCONTENT_SOURCE_DIR_GGUFLIB={source}/" + gguf_directory,
         "-DUSE_SYSTEM_FMT=ON", "-Dfmt_DIR={source}/" + fmt_directory],
        ["{tool:cmake}", "--build", "{output}/build/mlx", job_flag],
        ["{tool:cmake}", "--install", "{output}/build/mlx"],
        ["{tool:cmake}", "-S", "{source}/lib/mlxc-src", "-B", "{output}/build/mlxc", *common,
         "-DMLX_C_USE_SYSTEM_MLX=ON", "-DMLX_C_BUILD_EXAMPLES=OFF", "-DCMAKE_PREFIX_PATH={source}/lib/mlx"],
        ["{tool:cmake}", "--build", "{output}/build/mlxc", job_flag],
        ["{tool:cmake}", "--install", "{output}/build/mlxc"],
        ["{tool:zig}", "build", "-Doptimize=ReleaseFast", "-Dunits=true", "-Dstrip=true", job_flag],
    ]
    recipe = {"version": 1, "engine": "mlx-serve", "source_root": str(source_root),
              "tools": tools, "environment": environment, "commands": [{"argv": argv} for argv in commands],
              "artifacts": {"executable": "zig-out/bin/mlx-serve", "mlx": "lib/mlx/lib/libmlx.dylib",
                            "mlxc": "lib/mlx/lib/libmlxc.dylib", "jaccl": "lib/mlx/lib/libjaccl.dylib",
                            "metallib": "lib/mlx/lib/mlx.metallib"},
              "generated_overlay": generated_overlay, "overlay": overlay or {}, "inputs": inputs or {},
              "runtime_dependencies": runtime_dependencies or {},
              "capabilities": capabilities or {}, "model": model, "invocation": invocation}
    if verify_nax:
        recipe["verify_nax"] = True
    return recipe
