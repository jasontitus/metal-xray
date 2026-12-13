#!/usr/bin/env python3
"""Sync or verify parity between metal-xray/src/cpu_xray and a standalone cpu-xray checkout.

Usage:
    python3 scripts/sync_cpu_xray.py --cpu-xray-repo /path/to/cpu-xray --check
    python3 scripts/sync_cpu_xray.py --cpu-xray-repo /path/to/cpu-xray --apply
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

_IGNORE_NAMES = {"__pycache__", ".DS_Store", ".pytest_cache"}


def _iter_files(root: Path) -> dict[Path, Path]:
    out: dict[Path, Path] = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in _IGNORE_NAMES for part in rel.parts):
            continue
        if p.suffix in {".pyc", ".pyo"}:
            continue
        out[rel] = p
    return out


def _sync_tree(src_root: Path, dst_root: Path, *, apply: bool) -> list[str]:
    src_files = _iter_files(src_root)
    dst_files = _iter_files(dst_root)
    diffs: list[str] = []

    for rel, src_path in src_files.items():
        dst_path = dst_root / rel
        if not dst_path.exists():
            diffs.append(f"ADD {rel}")
            if apply:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst_path)
        elif src_path.read_bytes() != dst_path.read_bytes():
            diffs.append(f"UPDATE {rel}")
            if apply:
                shutil.copy2(src_path, dst_path)

    for rel, dst_path in dst_files.items():
        if rel not in src_files:
            diffs.append(f"REMOVE {rel}")
            if apply:
                dst_path.unlink()

    return diffs


def _sync_shared_tests(src_tests: Path, dst_tests: Path, *, apply: bool) -> list[str]:
    """Sync cpu-xray-only test files that already exist in the standalone cpu-xray repo."""
    dst_files = _iter_files(dst_tests)
    diffs: list[str] = []
    for rel, dst_path in dst_files.items():
        src_path = src_tests / rel
        if not src_path.exists():
            continue
        src_bytes = src_path.read_bytes()
        # Skip metal-xray tests that happen to share a filename (e.g. test_experiments.py, test_zig_source.py).
        if b"metal_xray" in src_bytes:
            continue
        if src_bytes != dst_path.read_bytes():
            diffs.append(f"UPDATE tests/{rel}")
            if apply:
                shutil.copy2(src_path, dst_path)
    return diffs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or sync src/cpu_xray between metal-xray and cpu-xray.")
    parser.add_argument(
        "--metal-xray-repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the metal-xray repository (default: repo containing this script).",
    )
    parser.add_argument(
        "--cpu-xray-repo",
        type=Path,
        required=True,
        help="Path to the standalone cpu-xray repository checkout.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Exit 0 if identical, 1 if drifted.")
    mode.add_argument("--apply", action="store_true", help="Copy src/cpu_xray and shared tests from metal-xray to cpu-xray.")
    args = parser.parse_args(argv)

    src_pkg = args.metal_xray_repo / "src" / "cpu_xray"
    dst_pkg = args.cpu_xray_repo / "src" / "cpu_xray"
    if not src_pkg.is_dir():
        print(f"ERROR: missing {src_pkg}", file=sys.stderr)
        return 2
    if not dst_pkg.is_dir():
        print(f"ERROR: missing {dst_pkg}", file=sys.stderr)
        return 2

    diffs = _sync_tree(src_pkg, dst_pkg, apply=args.apply)
    diffs.extend(
        _sync_shared_tests(args.metal_xray_repo / "tests", args.cpu_xray_repo / "tests", apply=args.apply)
    )

    if not diffs:
        print("IN SYNC: src/cpu_xray and shared tests are byte-identical.")
        return 0

    verb = "Applied" if args.apply else "Drift detected"
    print(f"{verb} ({len(diffs)} files):")
    for line in diffs:
        print(f"  {line}")
    return 0 if args.apply else 1


if __name__ == "__main__":
    raise SystemExit(main())
