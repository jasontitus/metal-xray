"""Read-only effectiveness summary of retained optimization/campaign evidence."""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import statistics


_MAX_RECEIPT_BYTES = 16 * 1024 * 1024
_MAX_SOURCE_BYTES = 8 * 1024 * 1024
_MAX_LOG_BYTES = 256 * 1024
_MAX_LOG_LINES = 200
_MAX_LOG_LINE_CHARS = 512

_LOG_ALLOWLIST = (
    "mlx-serve",
    "Model:",
    "Prefill chunk",
    "[plugin]",
    "[wired]",
    "pld=",
    "spec-gate",
    "Metal GPU",
    "<- ",
)

_SECRET_NAME = r"(?:api|admin|access|auth|secret|hf|github)[_-]?(?:key|token)|client[_-]?secret|password|passwd"

_REDACT_PATTERNS = (
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer [REDACTED]"),
    (re.compile(r"(?i)\b(Authorization)[\"']?\s*([=:])\s*[\"']?Basic\s+[A-Za-z0-9+/=]+"), r"\1\2 Basic [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]+"), "[REDACTED]"),
    (re.compile(r"\b(?:gh[oprsu]|github_pat)_[A-Za-z0-9_]+"), "[REDACTED]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "[REDACTED]"),
    # Also OPENAI_API_KEY=..., {"api_key": "..."} and the argument after --api-key, alone or in a printed argv.
    (re.compile(r"""(?i)(?<![A-Za-z0-9])(%s)["']?\s*([=:])\s*(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;"']+)""" % _SECRET_NAME),
     r"\1\2[REDACTED]"),
    (re.compile(r"""(?i)(--(?:%s))(?:["']\s*,\s*["']|\s+["']?)(?!-)[^\s,;"']+""" % _SECRET_NAME), r"\1 [REDACTED]"),
    (re.compile(r"(://)[^/\s:@\"']+:[^/\s@\"']+@"), r"\1[REDACTED]@"),
    (re.compile(r"/Users/[^/\s\"']+"), "/Users/[REDACTED]"),
    (re.compile(r"/home/[^/\s\"']+"), "/home/[REDACTED]"),
    # The name of a disk can hold spaces; Bonjour host names usually hold the name of the owner.
    (re.compile(r"/Volumes/[^/\s\"']+(?:(?: [^/\s\"']+){0,3}(?=/))?"), "/Volumes/[REDACTED]"),
    (re.compile(r"(?<![\w.-])(?:[\w.-]{1,64}@)?[A-Za-z0-9-]{1,63}\.local(?![\w-]|\.\w)"), "[REDACTED].local"),
)


def _json(path):
    return json.loads(Path(path).read_bytes())


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _failure_kind(attempt):
    evidence = attempt.get("evidence")
    if not isinstance(evidence, dict) or evidence.get("ok") is not False:
        return None
    errors = list(evidence.get("errors", []))
    for case in evidence.get("cases") or []:
        if isinstance(case, dict):
            errors.extend(case.get("errors", []))
    text = " ".join(str(error) for error in errors)
    if any(token in text for token in ("compilation failed", "compile error",
                                       "Metal source compilation failed")):
        return "compile"
    if "correctness" in text:
        return "correctness"
    return "validation"


def _engine(directory: Path) -> dict:
    terminal_path = directory / "optimization.json"
    terminal = _json(terminal_path) if terminal_path.is_file() else {}
    rounds = []
    for path in sorted(directory.glob("round-*.json")):
        receipt = _json(path)
        attempts = receipt.get("attempts") or []
        ranked = [attempt for attempt in attempts if _number(attempt.get("screening_speedup"))]
        best = max(ranked, key=lambda attempt: attempt["screening_speedup"]) if ranked else None
        case_speedups = [case["screening_speedup"] for case in (best or {}).get("evidence", {}).get("cases", [])
                         if _number(case.get("screening_speedup"))]
        rounds.append({
            "iteration": receipt.get("iteration"),
            "counts": receipt.get("counts", {}),
            "elapsed_seconds": receipt.get("elapsed_seconds"),
            "errors": receipt.get("errors", []),
            "rejected": sum(1 for attempt in attempts if attempt.get("status") == "rejected"),
            "failed_compile": sum(1 for attempt in attempts if _failure_kind(attempt) == "compile"),
            "failed_correctness": sum(1 for attempt in attempts if _failure_kind(attempt) == "correctness"),
            "failed_validation": sum(1 for attempt in attempts if _failure_kind(attempt) == "validation"),
            "best_screening_speedup": best["screening_speedup"] if best else None,
            "best_case_range": [min(case_speedups), max(case_speedups)] if case_speedups else None,
            "best_hypothesis": best.get("hypothesis") if best else None,
        })
    totals = {}
    for key in ("attempted", "valid", "compiled", "ranked", "unique_runtime"):
        totals[key] = sum(round_["counts"].get(key, 0) for round_ in rounds)
    return {
        "engine": directory.name,
        "ok": terminal.get("ok"),
        "verdict": terminal.get("verdict"),
        "selected_finalist": terminal.get("selected_finalist"),
        "confirmed_kernel_candidate": terminal.get("confirmed_kernel_candidate"),
        "accepted_engine_improvement": terminal.get("accepted_engine_improvement"),
        "errors": terminal.get("errors", []),
        "totals": totals,
        "rounds": rounds,
    }


def summarize(path) -> dict:
    """Summarize one engine output directory or a serial campaign directory."""
    root = Path(path).resolve(strict=True)
    result_path = root / "result.json"
    campaign = _json(result_path) if result_path.is_file() else None
    engines = [child for child in sorted(root.iterdir())
               if child.is_dir() and not child.name.startswith(".")
               and ((child / "optimization.json").is_file() or any(child.glob("round-*.json")))]
    if campaign is not None or engines or (root / "campaign.json").is_file():
        return {"kind": "campaign", "path": str(root),
                "ok": campaign.get("ok") if campaign is not None else None,
                "skipped_engines": campaign.get("skipped_engines", []) if campaign is not None else [],
                "engines": [_engine(child) for child in engines]}
    if (root / "campaign.json.pending").exists() or (root / "campaign.lock").exists():
        return {"kind": "campaign", "path": str(root), "ok": None,
                "skipped_engines": [], "engines": []}
    if (root / "optimization.json").is_file() or any(root.glob("round-*.json")):
        engine = _engine(root)
        return {"kind": "engine", "path": str(root), "ok": engine["ok"], "engines": [engine]}
    raise ValueError("no optimization or campaign receipts in " + str(root))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_relpath(relpath: str) -> str:
    if not isinstance(relpath, str) or not relpath:
        raise ValueError("target_relpath must be a nonempty relative path")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in relpath) or "\\" in relpath:
        raise ValueError("target_relpath contains invalid control characters or backslashes")
    if relpath.startswith("/") or Path(relpath).is_absolute():
        raise ValueError("target_relpath must be a relative path")
    parts = relpath.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("target_relpath must not contain empty, '.' or '..' segments")
    return "/".join(parts)


def _safe_read_inside(
    root: Path,
    raw_path: str | Path,
    expected_sha256: str | None = None,
    max_bytes: int = _MAX_SOURCE_BYTES,
    *,
    orig_root: Path | None = None,
    truncate: bool = False,
) -> bytes:
    """Read a regular non-symlink file strictly contained inside ``root``."""
    root_resolved = Path(root).resolve(strict=True)
    if not isinstance(raw_path, (str, Path)) or not str(raw_path) or "\x00" in str(raw_path):
        raise ValueError("invalid path inside optimization root")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        rel_parts = candidate.parts
    else:
        rel_parts = None
        bases = [root_resolved]
        if orig_root is not None:
            bases.append(Path(orig_root).absolute())
        for base in bases:
            try:
                rel_parts = candidate.relative_to(base).parts
                break
            except ValueError:
                continue
        if rel_parts is None and ".." not in candidate.parts:
            for parent in candidate.parents:
                try:
                    if parent.resolve(strict=True) == root_resolved:
                        rel_parts = candidate.relative_to(parent).parts
                        break
                except OSError:
                    continue
        if rel_parts is None:
            raise ValueError("path escapes optimization root: " + str(raw_path))
    if not rel_parts or any(part in ("..", "") for part in rel_parts):
        raise ValueError("path escapes optimization root: " + str(raw_path))
    current = root_resolved
    for part in rel_parts:
        if part == ".":
            continue
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink not permitted inside optimization root: " + str(raw_path))
    resolved = current.resolve(strict=True)
    if not resolved.is_relative_to(root_resolved):
        raise ValueError("path escapes optimization root: " + str(raw_path))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(resolved, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("expected regular file inside optimization root: " + str(raw_path))
        if not truncate and info.st_size > max_bytes:
            raise ValueError(f"file exceeds maximum allowed size ({max_bytes} bytes): {raw_path}")
        chunks = []
        remaining = max_bytes if truncate else max_bytes + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    if not truncate and len(data) > max_bytes:
        raise ValueError(f"file exceeds maximum allowed size ({max_bytes} bytes): {raw_path}")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or _sha256(data) != expected_sha256:
            raise ValueError("SHA-256 verification failed for " + str(raw_path))
    return data


def _safe_json_inside(root: Path, raw_path: str | Path, *, orig_root: Path | None = None) -> dict:
    return json.loads(_safe_read_inside(root, raw_path, max_bytes=_MAX_RECEIPT_BYTES, orig_root=orig_root))


def _write_private(dest: Path, data: bytes) -> dict:
    with dest.open("xb") as stream:
        os.chmod(dest, 0o600)
        stream.write(data)
    return {"path": dest.name, "sha256": _sha256(data), "bytes": len(data)}


def _sanitize_log_line(line: str) -> str:
    clean = line.rstrip("\r\n")
    for pattern, repl in _REDACT_PATTERNS:
        clean = pattern.sub(repl, clean)
    if len(clean) > _MAX_LOG_LINE_CHARS:
        clean = clean[:_MAX_LOG_LINE_CHARS] + "..."
    return clean


def _collect_served_logs(engine_root: Path, orig_root: Path) -> list[dict]:
    served_root = engine_root / "final" / "engine" / "served"
    if served_root.is_symlink():
        raise ValueError("symlink not permitted for served directory")
    if not served_root.is_dir():
        return []
    candidates: list[Path] = []
    servers_dir = served_root / "servers"
    if servers_dir.is_symlink():
        raise ValueError("symlink not permitted for served servers directory")
    if servers_dir.is_dir():
        for arm_dir in sorted(servers_dir.glob("arm-*")):
            if arm_dir.is_symlink():
                raise ValueError("symlink not permitted for served arm directory")
            if not arm_dir.is_dir():
                continue
            for name in ("stdout.log", "stderr.log"):
                log_path = arm_dir / name
                if log_path.exists() or log_path.is_symlink():
                    candidates.append(log_path)
    for stage_dir in sorted(served_root.iterdir()):
        if stage_dir.name == "servers":
            continue
        if stage_dir.is_symlink():
            raise ValueError("symlink not permitted inside served directory")
        if not stage_dir.is_dir():
            continue
        for case_dir in sorted(stage_dir.iterdir()):
            if case_dir.is_symlink():
                raise ValueError("symlink not permitted inside served directory")
            if not case_dir.is_dir():
                continue
            for phase_dir in sorted(case_dir.iterdir()):
                if phase_dir.is_symlink():
                    raise ValueError("symlink not permitted inside served directory")
                if not phase_dir.is_dir():
                    continue
                for sample_dir in sorted(phase_dir.iterdir()):
                    if sample_dir.is_symlink():
                        raise ValueError("symlink not permitted inside served directory")
                    if not sample_dir.is_dir():
                        continue
                    for name in ("stdout.log", "stderr.log"):
                        log_path = sample_dir / name
                        if log_path.exists() or log_path.is_symlink():
                            candidates.append(log_path)
    collected = []
    for log_path in candidates:
        raw = _safe_read_inside(
            engine_root,
            log_path,
            max_bytes=_MAX_LOG_BYTES,
            orig_root=orig_root,
            truncate=True,
        )
        text = raw.decode("utf-8", errors="replace")
        kept = []
        for line in text.splitlines():
            if any(token in line for token in _LOG_ALLOWLIST):
                kept.append(_sanitize_log_line(line))
                if len(kept) >= _MAX_LOG_LINES:
                    break
        if kept:
            rel = log_path.relative_to(served_root).as_posix()
            collected.append({"path": rel, "lines": kept})
    return collected


def _finite_positive(value) -> bool:
    return _number(value) and math.isfinite(value) and value > 0


def _extract_served_summary(served: dict, *, served_manifest: dict | None = None) -> dict:
    stages = served.get("stages") if isinstance(served.get("stages"), dict) else {}
    stage_name = "confirm" if stages.get("confirm") else ("screen" if stages.get("screen") else None)
    metric = (
        served.get("metric")
        or (served_manifest.get("metric") if isinstance(served_manifest, dict) else None)
        or "tokens_per_second"
    )
    higher_metrics = ("tokens_per_second", "prefill_tok_per_sec", "decode_tok_per_sec")
    higher_is_better = metric in higher_metrics
    cases_out = []
    for case in (stages.get(stage_name) or []) if stage_name else []:
        if not isinstance(case, dict):
            continue
        summaries = case.get("summaries") if isinstance(case.get("summaries"), dict) else {}
        comp = summaries.get("comparison") if isinstance(summaries.get("comparison"), dict) else {}
        interval = case.get("uncertainty") or comp.get("uncertainty")
        raw_med = comp.get("median")
        medians = (
            [float(raw_med[0]), float(raw_med[1])]
            if isinstance(raw_med, list) and len(raw_med) == 2
            and _finite_positive(raw_med[0]) and _finite_positive(raw_med[1])
            else None
        )
        raw_min = comp.get("min")
        mins = (
            [float(raw_min[0]), float(raw_min[1])]
            if isinstance(raw_min, list) and len(raw_min) == 2
            and _finite_positive(raw_min[0]) and _finite_positive(raw_min[1])
            else None
        )
        phases = case.get("phases") if isinstance(case.get("phases"), dict) else {}
        comp_rows = phases.get("comparison") if isinstance(phases.get("comparison"), list) else []
        arm_vals: list[list[float]] = [[], []]
        arm_outputs: list[set[str]] = [set(), set()]
        sec_keys = ("prefill_tok_per_sec", "decode_tok_per_sec", "ttft_ms", "latency_ms")
        sec_arm_vals: dict[str, list[list[float]]] = {k: [[], []] for k in sec_keys}
        for row in comp_rows:
            if not isinstance(row, dict):
                continue
            arm = row.get("arm")
            sample = row.get("sample")
            if arm not in (0, 1) or not isinstance(sample, dict):
                continue
            if metric and _finite_positive(sample.get(metric)):
                arm_vals[arm].append(float(sample[metric]))
            for key in sec_keys:
                if _finite_positive(sample.get(key)):
                    sec_arm_vals[key][arm].append(float(sample[key]))
            for resp in sample.get("responses") or []:
                if isinstance(resp, dict) and isinstance(resp.get("output_sha256"), str):
                    arm_outputs[arm].add(resp["output_sha256"])
        if mins is None and arm_vals[0] and arm_vals[1]:
            mins = [min(arm_vals[0]), min(arm_vals[1])]
        if medians is None and arm_vals[0] and arm_vals[1]:
            medians = [statistics.median(arm_vals[0]), statistics.median(arm_vals[1])]
        speedup = None
        if isinstance(interval, dict):
            for key in ("estimate", "median", "point", "mean", "geomean"):
                if _finite_positive(interval.get(key)):
                    speedup = float(interval[key])
                    break
        if speedup is None and medians and _finite_positive(medians[0]) and _finite_positive(medians[1]):
            speedup = (medians[1] / medians[0]) if higher_is_better else (medians[0] / medians[1])
        if arm_outputs[0] and arm_outputs[1]:
            mismatches = 0 if arm_outputs[0] == arm_outputs[1] else len(arm_outputs[0].symmetric_difference(arm_outputs[1]))
        elif comp.get("work_identity") is not None:
            mismatches = 0
        else:
            mismatches = None
        secondary = {}
        if isinstance(comp.get("secondary_metrics"), dict):
            for key, val in comp["secondary_metrics"].items():
                if isinstance(val, dict):
                    entry = dict(val)
                    if entry.get("speedup") is None:
                        sec_med = entry.get("median")
                        if (isinstance(sec_med, list) and len(sec_med) == 2
                                and _finite_positive(sec_med[0]) and _finite_positive(sec_med[1])):
                            b_med, c_med = float(sec_med[0]), float(sec_med[1])
                            entry["speedup"] = (c_med / b_med) if key in higher_metrics else (b_med / c_med)
                    secondary[key] = entry
        for key in sec_keys:
            if key not in secondary and sec_arm_vals[key][0] and sec_arm_vals[key][1]:
                b_med = statistics.median(sec_arm_vals[key][0])
                c_med = statistics.median(sec_arm_vals[key][1])
                secondary[key] = {
                    "median": [b_med, c_med],
                    "min": [min(sec_arm_vals[key][0]), min(sec_arm_vals[key][1])],
                    "speedup": (c_med / b_med) if key in higher_metrics else (b_med / c_med),
                }
        cases_out.append({
            "id": case.get("id"),
            "eligible": case.get("eligible"),
            "verified_gain": case.get("verified_gain"),
            "median": medians,
            "min": mins,
            "speedup": speedup,
            "ci95": ([interval.get("lower"), interval.get("upper")]
                     if isinstance(interval, dict) and _number(interval.get("lower")) and _number(interval.get("upper"))
                     else None),
            "output_mismatches": mismatches,
            "memory_ratio": case.get("memory_ratio"),
            "secondary_metrics": secondary,
        })
    agg = (served.get("aggregate_uncertainty") or {}).get(stage_name) if stage_name else None
    return {
        "ok": served.get("ok"),
        "verdict": served.get("verdict"),
        "accepted_optimization": served.get("accepted_optimization"),
        "metric": metric,
        "stage": stage_name,
        "aggregate_uncertainty": agg,
        "cases": cases_out,
    }


def _extract_air_comparison(
    engine_root: Path,
    orig_root: Path,
    baseline_shas: set[str],
    finalist_shas: set[str],
) -> dict:
    before = None
    after = None
    air_paths = sorted(engine_root.glob("round-*/air-evidence.json"))
    final_air = engine_root / "final" / "air-evidence.json"
    if final_air.exists() or final_air.is_symlink():
        air_paths.append(final_air)
    for index, air_path in enumerate(air_paths):
        payload = _safe_json_inside(engine_root, air_path, orig_root=orig_root)
        if payload.get("ok") is not True or not isinstance(payload.get("lines"), list):
            continue
        sha = payload.get("sha256")
        if not isinstance(sha, str) or not sha:
            continue
        lines = [str(line) for line in payload["lines"]]
        if before is None and air_path.parent.name == "round-000":
            if not baseline_shas or sha in baseline_shas:
                before = {"sha256": sha, "lines": lines, "source_round": air_path.parent.name}
        if finalist_shas and sha in finalist_shas and (sha not in baseline_shas or index > 0):
            after = {"sha256": sha, "lines": lines, "source_round": air_path.parent.name}
    return {"before": before, "after": after}


def _format_num(value) -> str:
    return f"{value:.3f}" if _number(value) and math.isfinite(value) else "n/a"


def _render_pr_summary(dossier: dict, has_patch: bool) -> str:
    lines = [
        f"# Metal X-Ray Optimization Dossier: `{dossier['engine']}`",
        "",
        f"- **Verdict:** `{dossier['verdict']}`",
        f"- **OK:** `{dossier['ok']}`",
        f"- **Winning Finalist:** `{dossier['finalist_id'] or 'none'}`",
    ]
    if dossier.get("target_relpath"):
        lines.append(f"- **Target File:** `{dossier['target_relpath']}`")
    lines.append(f"- **Patch Artifact:** `{'candidate.patch' if has_patch else 'omitted (no verified finalist)'}`")

    air = dossier.get("air") or {}
    if air.get("before") or air.get("after"):
        lines.extend(["", "## AIR Static Evidence"])
        if air.get("before"):
            lines.extend(["", f"### Before AIR (`{air['before']['sha256'][:12]}`)", ""])
            for item in air["before"]["lines"]:
                lines.append(f"- {item}")
        if air.get("after"):
            lines.extend(["", f"### After AIR (`{air['after']['sha256'][:12]}`)", ""])
            for item in air["after"]["lines"]:
                lines.append(f"- {item}")

    served = dossier.get("served")
    if served:
        lines.extend([
            "",
            "## Served Benchmark Summary",
            "",
            f"- **Stage:** `{served.get('stage') or 'n/a'}` | **Metric:** `{served.get('metric') or 'n/a'}` | **Verdict:** `{served.get('verdict')}`",
        ])
        if served.get("cases"):
            lines.extend([
                "",
                "| Case | Baseline median (min) | Candidate median (min) | Speedup | 95% CI | Mismatches |",
                "| --- | --- | --- | --- | --- | --- |",
            ])
            for case in served["cases"]:
                med = case.get("median")
                mn = case.get("min")
                b_col = f"{_format_num(med[0])} ({_format_num(mn[0])})" if med and mn else (_format_num(med[0]) if med else "n/a")
                c_col = f"{_format_num(med[1])} ({_format_num(mn[1])})" if med and mn else (_format_num(med[1]) if med else "n/a")
                ci = case.get("ci95")
                ci_col = f"[{_format_num(ci[0])}, {_format_num(ci[1])}]" if ci else "n/a"
                mm_col = str(case["output_mismatches"]) if case.get("output_mismatches") is not None else "n/a"
                lines.append(f"| `{case.get('id')}` | {b_col} | {c_col} | {_format_num(case.get('speedup'))}x | {ci_col} | {mm_col} |")
            sec_rows = []
            for case in served["cases"]:
                for key, stats in sorted((case.get("secondary_metrics") or {}).items()):
                    med = stats.get("median")
                    mn = stats.get("min")
                    b_col = f"{_format_num(med[0])} ({_format_num(mn[0])})" if med and mn else (_format_num(med[0]) if med else "n/a")
                    c_col = f"{_format_num(med[1])} ({_format_num(mn[1])})" if med and mn else (_format_num(med[1]) if med else "n/a")
                    sec_rows.append(f"| `{case.get('id')}` | `{key}` | {b_col} | {c_col} | {_format_num(stats.get('speedup'))}x |")
            if sec_rows:
                lines.extend([
                    "",
                    "### Secondary Served Metrics",
                    "",
                    "| Case | Metric | Baseline median (min) | Candidate median (min) | Speedup |",
                    "| --- | --- | --- | --- | --- |",
                    *sec_rows,
                ])

    logs = dossier.get("served_logs") or []
    if logs:
        lines.extend(["", "## Served Engine Engagement Logs (Sanitized)"])
        for entry in logs:
            lines.extend(["", f"### `{entry['path']}`", "", "```text", *entry["lines"], "```"])

    return "\n".join(lines) + "\n"


def _export_engine_dossier(
    engine_root: Path,
    orig_root: Path,
    out_dir: Path,
    *,
    target_relpath: str | None = None,
) -> dict:
    terminal_path = engine_root / "optimization.json"
    terminal = _safe_json_inside(engine_root, terminal_path, orig_root=orig_root) if (terminal_path.exists() or terminal_path.is_symlink()) else {}
    manifest_path = engine_root / "manifest.json"
    manifest = _safe_json_inside(engine_root, manifest_path, orig_root=orig_root) if (manifest_path.exists() or manifest_path.is_symlink()) else {}
    identity_path = engine_root / "identity.json"
    identity = _safe_json_inside(engine_root, identity_path, orig_root=orig_root) if (identity_path.exists() or identity_path.is_symlink()) else {}

    overlay_target = (manifest.get("finalization") or {}).get("overlay_target") if isinstance(manifest, dict) else None
    if target_relpath is not None:
        relpath = _validate_relpath(target_relpath)
    elif overlay_target is not None:
        relpath = _validate_relpath(overlay_target)
    else:
        relpath = "target.metal"

    round_receipts = []
    for rpath in sorted(engine_root.glob("round-*.json")):
        round_receipts.append(_safe_json_inside(engine_root, rpath, orig_root=orig_root))
    if not round_receipts and isinstance(terminal.get("rounds"), list):
        round_receipts = terminal["rounds"]

    served_path = engine_root / "final" / "engine" / "served" / "result.json"
    served_manifest_path = engine_root / "final" / "engine" / "served" / "manifest.json"
    served_summary = None
    if served_path.exists() or served_path.is_symlink():
        served_raw = _safe_json_inside(engine_root, served_path, orig_root=orig_root)
        served_manifest = (
            _safe_json_inside(engine_root, served_manifest_path, orig_root=orig_root)
            if (served_manifest_path.exists() or served_manifest_path.is_symlink())
            else None
        )
        served_summary = _extract_served_summary(served_raw, served_manifest=served_manifest)

    served_rejected = served_summary is not None and served_summary.get("accepted_optimization") is not True
    served_ok = (
        terminal.get("accepted_engine_improvement") is True
        or ("engine" not in terminal and not served_rejected)
    )
    finalist_id = None
    if (terminal.get("ok") is True
            and terminal.get("verdict") in ("SERVED_VERIFIED_FASTER", "HELD_OUT_REPLAY_CONFIRMED")
            and served_ok
            and not served_rejected):
        confirmed = terminal.get("confirmed_kernel_candidate")
        selected = terminal.get("selected_finalist")
        if isinstance(confirmed, str) and confirmed:
            finalist_id = confirmed
        elif terminal.get("accepted_engine_improvement") is True and isinstance(selected, str) and selected:
            finalist_id = selected

    finalist_attempt = None
    if finalist_id is not None:
        for receipt in round_receipts:
            for attempt in receipt.get("attempts") or []:
                if isinstance(attempt, dict) and attempt.get("id") == finalist_id:
                    finalist_attempt = attempt
                    break
            if finalist_attempt is not None:
                break
        if finalist_attempt is None:
            raise ValueError(f"verified finalist {finalist_id!r} not found in round receipts")
    baseline_sha = (
        (terminal.get("identity") or {}).get("source_sha256")
        or identity.get("source_sha256")
        or ((manifest.get("target") or {}).get("source") or {}).get("sha256")
    )
    baseline_shas = set()
    if isinstance(baseline_sha, str) and baseline_sha:
        baseline_shas.add(baseline_sha)
    replay_base_sha = ((manifest.get("target") or {}).get("replay_source") or {}).get("sha256")
    if isinstance(replay_base_sha, str) and replay_base_sha:
        baseline_shas.add(replay_base_sha)

    artifacts: dict[str, dict] = {}
    finalist_shas: set[str] = set()
    has_patch = False
    if finalist_id is not None and finalist_attempt is not None:
        source_ref = finalist_attempt.get("overlay_source") or (finalist_attempt.get("candidate") or {}).get("source")
        if not isinstance(source_ref, dict) or not isinstance(source_ref.get("path"), str):
            raise ValueError("winning finalist is missing a verified candidate source reference")
        cand_expected_sha = source_ref.get("sha256")
        if not isinstance(cand_expected_sha, str) or not cand_expected_sha:
            cand_expected_sha = finalist_attempt.get("source_sha256") if "overlay_source" not in finalist_attempt else None
        if not isinstance(cand_expected_sha, str) or not cand_expected_sha:
            raise ValueError("winning finalist is missing a candidate source sha256")
        baseline_bytes = _safe_read_inside(
            engine_root,
            "baseline.metal",
            expected_sha256=baseline_sha if isinstance(baseline_sha, str) and baseline_sha else None,
            max_bytes=_MAX_SOURCE_BYTES,
            orig_root=orig_root,
        )
        candidate_bytes = _safe_read_inside(
            engine_root,
            source_ref["path"],
            expected_sha256=cand_expected_sha,
            max_bytes=_MAX_SOURCE_BYTES,
            orig_root=orig_root,
        )
        finalist_shas.add(cand_expected_sha)
        cand_replay_sha = ((finalist_attempt.get("candidate") or {}).get("source") or {}).get("sha256")
        if isinstance(cand_replay_sha, str) and cand_replay_sha:
            finalist_shas.add(cand_replay_sha)
        if isinstance(finalist_attempt.get("source_sha256"), str) and finalist_attempt["source_sha256"]:
            finalist_shas.add(finalist_attempt["source_sha256"])

        baseline_text = baseline_bytes.decode("utf-8")
        candidate_text = candidate_bytes.decode("utf-8")
        diff_lines = list(difflib.unified_diff(
            baseline_text.splitlines(keepends=True),
            candidate_text.splitlines(keepends=True),
            fromfile=f"a/{relpath}",
            tofile=f"b/{relpath}",
            n=3,
        ))
        patch_text = "".join(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in diff_lines
        )
        artifacts["candidate.patch"] = _write_private(out_dir / "candidate.patch", patch_text.encode("utf-8"))
        has_patch = True

    air = _extract_air_comparison(engine_root, orig_root, baseline_shas, finalist_shas)
    served_logs = _collect_served_logs(engine_root, orig_root)
    summary = _engine(engine_root)
    for part in (summary, *summary["rounds"]):
        part["errors"] = [_sanitize_log_line(str(error)) for error in part["errors"]]
    for part in summary["rounds"]:
        if part["best_hypothesis"] is not None:
            part["best_hypothesis"] = _sanitize_log_line(str(part["best_hypothesis"]))

    dossier = {
        "version": 1,
        "kind": "engine",
        "engine": engine_root.name,
        "ok": terminal.get("ok"),
        "verdict": terminal.get("verdict"),
        "finalist_id": finalist_id,
        "target_relpath": relpath,
        "has_patch": has_patch,
        "summary": summary,
        "air": air,
        "served": served_summary,
        "served_logs": served_logs,
        "artifacts": artifacts,
    }
    pr_md = _render_pr_summary(dossier, has_patch=has_patch).encode("utf-8")
    artifacts["pr-summary.md"] = _write_private(out_dir / "pr-summary.md", pr_md)
    dossier_bytes = (json.dumps(dossier, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _write_private(out_dir / "dossier.json", dossier_bytes)
    return dossier


def export_pr_dossier(path, output_dir, *, target_relpath: str | None = None) -> dict:
    """Export a read-only, sanitized PR dossier from an engine or campaign directory."""
    orig_root = Path(path).absolute()
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("optimization path must be a directory: " + str(path))
    out_raw = Path(output_dir)
    if out_raw.is_symlink() or out_raw.exists():
        raise ValueError("output_dir must not already exist: " + str(output_dir))
    out = out_raw.resolve()
    if out.exists():
        raise ValueError("output_dir must not already exist: " + str(output_dir))
    if out == root or root in out.parents or out in root.parents:
        raise ValueError("output_dir must be disjoint from optimization directory")
    if target_relpath is not None:
        _validate_relpath(target_relpath)

    result_path = root / "result.json"
    campaign_marker = root / "campaign.json"
    children = sorted(root.iterdir())
    engine_dirs = [
        child for child in children
        if not child.name.startswith(".") and not child.is_symlink() and child.is_dir()
        and ((child / "optimization.json").is_file() or any(child.glob("round-*.json")))
    ]
    has_symlink_engine = any(
        not child.name.startswith(".") and child.is_symlink() and child.is_dir()
        and ((child / "optimization.json").is_file() or any(child.glob("round-*.json")))
        for child in children
    )
    is_campaign = (
        result_path.is_file()
        or result_path.is_symlink()
        or bool(engine_dirs)
        or has_symlink_engine
        or campaign_marker.is_file()
        or campaign_marker.is_symlink()
        or (root / "campaign.json.pending").exists()
        or (root / "campaign.json.pending").is_symlink()
        or (root / "campaign.lock").exists()
        or (root / "campaign.lock").is_symlink()
    )
    is_engine = (root / "optimization.json").is_file() or any(root.glob("round-*.json"))
    if not is_campaign and not is_engine:
        raise ValueError("no optimization or campaign receipts in " + str(root))
    if is_campaign:
        for child in children:
            if not child.name.startswith(".") and child.is_symlink():
                raise ValueError("symlink not permitted inside campaign root: " + child.name)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(out, 0o700)
    try:
        if is_campaign:
            campaign = _safe_json_inside(root, result_path, orig_root=orig_root) if (result_path.exists() or result_path.is_symlink()) else None
            engines_meta = []
            all_artifacts: dict[str, dict] = {}
            for child in engine_dirs:
                engine_id = _validate_relpath(child.name)
                child_out = out / engine_id
                child_out.mkdir(mode=0o700, exist_ok=False)
                os.chmod(child_out, 0o700)
                child_dossier = _export_engine_dossier(
                    child,
                    orig_root / child.name,
                    child_out,
                    target_relpath=target_relpath,
                )
                child_dossier_bytes = (child_out / "dossier.json").read_bytes()
                child_dossier_sha = _sha256(child_dossier_bytes)
                all_artifacts[f"{engine_id}/dossier.json"] = {
                    "path": f"{engine_id}/dossier.json",
                    "sha256": child_dossier_sha,
                    "bytes": len(child_dossier_bytes),
                }
                for name, meta in child_dossier["artifacts"].items():
                    rel_art = f"{engine_id}/{name}"
                    all_artifacts[rel_art] = {"path": rel_art, "sha256": meta["sha256"], "bytes": meta["bytes"]}
                engines_meta.append({
                    "engine": engine_id,
                    "ok": child_dossier["ok"],
                    "verdict": child_dossier["verdict"],
                    "finalist_id": child_dossier["finalist_id"],
                    "has_patch": child_dossier["has_patch"],
                    "dossier": f"{engine_id}/dossier.json",
                    "dossier_sha256": child_dossier_sha,
                })
            top_dossier = {
                "version": 1,
                "kind": "campaign",
                "ok": campaign.get("ok") if isinstance(campaign, dict) else None,
                "skipped_engines": campaign.get("skipped_engines", []) if isinstance(campaign, dict) else [],
                "engines": engines_meta,
                "artifacts": all_artifacts,
            }
            _write_private(
                out / "dossier.json",
                (json.dumps(top_dossier, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
            )
            return top_dossier

        return _export_engine_dossier(root, orig_root, out, target_relpath=target_relpath)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
