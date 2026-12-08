"""Read-only effectiveness summary of retained optimization/campaign evidence."""
from __future__ import annotations

import json
from pathlib import Path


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
