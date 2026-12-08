"""Serial engine campaigns using the coordinator's existing evidence gates."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import re

from . import optimization_coordinator as coordinator


def _prepare(path):
    path = Path(path).resolve(strict=True)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("campaign manifest exceeds 1 MiB")
    spec = coordinator._fields(coordinator._json(path.read_bytes()),
                               ("version", "engines"), ("iterations", "batch_size"), "campaign")
    if type(spec["version"]) is not int or spec["version"] != 1:
        raise ValueError("unsupported campaign version")
    overrides = {}
    for key, target, maximum in (("iterations", "iterations", 100),
                                 ("batch_size", "candidates_per_iteration", 64)):
        if key in spec:
            overrides[target] = coordinator._integer(spec[key], key, maximum=maximum)
    if not isinstance(spec["engines"], list) or not 1 <= len(spec["engines"]) <= 16:
        raise ValueError("campaign requires 1..16 engines")
    engines = []
    names = set()
    with coordinator._InputIdentities() as identities:
        for entry in spec["engines"]:
            coordinator._fields(entry, ("id", "manifest"), name="campaign engine")
            name = entry["id"]
            if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)
                    or name.casefold() in names):
                raise ValueError("invalid or duplicate campaign engine id")
            names.add(name.casefold())
            source = (path.parent / coordinator._text(entry["manifest"], "engine manifest")).resolve(strict=True)
            manifest, raw, _ = coordinator._load(source, identities)
            manifest.update(overrides)
            # `_load` bounds the seed against the manifest's own batch counts;
            # the campaign may have raised them, so recheck the effective range
            # before any campaign state is published.
            coordinator._integer(manifest["proposer"]["request"]["seed"], "seed", minimum=0,
                                 maximum=2**31 - 1 - 2 * manifest["iterations"] * manifest["candidates_per_iteration"])
            # Resolve and validate every engine before any proposer is launched.
            coordinator._inputs(manifest, identities)
            engines.append({"id": name, "source": str(source),
                            "source_sha256": coordinator._sha(raw), "manifest": manifest})
    return {"version": 1, "engines": engines}


def _publish(path, value, *, resume):
    # The campaign lock excludes writers. Only these derived campaign receipts,
    # never child evidence or start records, may recover an interrupted write.
    pending = path.with_name(path.name + ".pending")
    if resume and (pending.exists() or pending.is_symlink()):
        if pending.is_symlink() or not pending.is_file():
            raise ValueError("unsafe pending campaign receipt")
        pending.unlink()
    coordinator._atomic(path, value)


def run_campaign(manifest_path, output, *, resume=False, on_progress=None):
    """Run engines serially; resume verifies each child, never trusts summary verdicts.

    Progress is observational. Batch speedups are exploratory, not served gains.
    Cancellation propagates through the coordinator's owned-process cleanup.
    """
    definition = _prepare(manifest_path)
    progress = coordinator._Progress(on_progress)
    root = Path(output).absolute()
    if root.is_symlink():
        raise ValueError("campaign output must not be a symlink")
    if resume:
        if not root.is_dir():
            raise ValueError("campaign resume requires an existing output directory")
    else:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
    root.chmod(0o700)
    descriptor = os.open(root / "campaign.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("campaign output is already in use") from exc
        frozen = root / "campaign.json"
        initializing = not frozen.exists()
        if frozen.is_symlink():
            raise ValueError("campaign definition must not be a symlink")
        if resume and not initializing:
            if coordinator._json(frozen.read_bytes()) != definition:
                raise ValueError("campaign definition changed; use a new output directory")
        else:
            if resume and any(path.name not in {"campaign.lock", "campaign.json.pending"}
                              for path in root.iterdir()):
                raise ValueError("missing campaign definition with existing evidence")
            _publish(frozen, definition, resume=resume)
        manifests = root / ".manifests"
        starts = root / ".started"
        if starts.is_symlink():
            raise ValueError("campaign metadata directory must not be a symlink")
        pristine = (not (root / "result.json").exists()
                    and not (starts.exists() and any(starts.iterdir()))
                    and not any((root / entry["id"]).exists() or (root / entry["id"]).is_symlink()
                                for entry in definition["engines"]))
        for directory in (manifests, starts):
            if directory.is_symlink():
                raise ValueError("campaign metadata directory must not be a symlink")
            if not resume or (pristine and not directory.exists()):
                directory.mkdir(mode=0o700)
            elif not directory.is_dir():
                raise ValueError("campaign initialization is incomplete; use a new output directory")
        # Verify every engine's retained state before starting any engine.
        for entry in definition["engines"]:
            name = entry["id"]
            path = manifests / (name + ".json")
            expected = coordinator._bytes(entry["manifest"])
            if resume and pristine and not path.exists() and not path.is_symlink():
                _publish(path, expected, resume=True)
            if resume:
                if path.is_symlink() or not path.is_file() or path.read_bytes() != expected:
                    raise ValueError("campaign engine manifest changed or missing")
                marker = starts / (name + ".json")
                destination = root / name
                if marker.exists() or marker.is_symlink():
                    if (marker.is_symlink() or marker.read_bytes() != expected
                            or destination.is_symlink() or not destination.is_dir()):
                        raise ValueError("started engine evidence changed or missing")
                elif destination.exists() or destination.is_symlink():
                    raise ValueError("engine evidence has no campaign start record")
            else:
                _publish(path, expected, resume=resume)
        results = []
        for entry in definition["engines"]:
            name = entry["id"]
            destination = root / name

            def emit(event):
                progress({**event, "engine": name})

            marker = starts / (name + ".json")
            if not marker.exists():
                if resume and (root / "result.json").exists():
                    raise ValueError("completed campaign cannot start missing engine evidence")
                pending = marker.with_name(marker.name + ".pending")
                if resume and (pending.exists() or pending.is_symlink()):
                    if pending.is_symlink() or not pending.is_file():
                        raise ValueError("unsafe pending start record")
                    pending.unlink()
                coordinator._atomic(marker, entry["manifest"])
            emit({"event": "engine_started", "iterations": entry["manifest"]["iterations"],
                  "batch_size": entry["manifest"]["candidates_per_iteration"]})
            result = coordinator.run_optimization(manifests / (name + ".json"), destination,
                                                  resume=resume and destination.exists(), on_progress=emit)
            summary = {"engine": name, "ok": result["ok"], "verdict": result["verdict"],
                       "batches_completed": len(result["rounds"]),
                       "confirmed_kernel_candidate": result["confirmed_kernel_candidate"],
                       "accepted_engine_improvement": result["accepted_engine_improvement"],
                       "errors": result["errors"], "receipt": str(destination / "optimization.json")}
            if result.get("served_inconclusive"):
                summary["served_inconclusive"] = True
            if isinstance(result.get("engine"), dict) and result["engine"].get("error"):
                summary["served_error"] = result["engine"]["error"]
            if isinstance(result.get("held_out"), dict) and result["held_out"].get("noise_limited"):
                summary["held_out_noise_limited"] = True
            results.append(summary)
            emit({"event": "engine_completed", **summary})
            # A failed report may mean owned-process teardown was not proven.
            # Never launch another engine or invent receipts after such a failure.
            if not result["ok"]:
                break
        report = {"version": 1, "kind": "optimization_campaign", "ok": all(r["ok"] for r in results),
                  "engines": results,
                  "skipped_engines": [entry["id"] for entry in definition["engines"][len(results):]],
                  "limitations": ["Batch screening speedups are exploratory; only served gates establish engine gains.",
                                  "Resume does not retry interrupted rounds or reset child active-time budgets."]}
        terminal = root / "result.json"
        if resume and terminal.exists():
            if terminal.is_symlink() or terminal.read_bytes() != coordinator._bytes(report):
                raise ValueError("campaign result differs from verified child evidence")
        else:
            _publish(terminal, report, resume=resume)
        progress({"event": "campaign_completed", **report})
        return report
