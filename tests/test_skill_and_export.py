"""Tests for the installable coding-agent skill and Inkling adapter export CLI."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from metal_xray import cli, inkling_export


REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / "skills" / "metal-xray"


class SkillAndExportTests(unittest.TestCase):
    def test_skill_files_and_frontmatter_exist(self) -> None:
        skill_md = SKILL_DIR / "SKILL.md"
        self.assertTrue(skill_md.is_file())
        text = skill_md.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        self.assertIn("name: metal-xray", text)
        self.assertIn("description:", text)
        for rel in (
            "scripts/metal-xray",
            "references/REGIME_PLAYBOOK.md",
            "references/WORKFLOWS.md",
        ):
            self.assertTrue((SKILL_DIR / rel).is_file(), f"missing {rel}")

    def test_skill_has_no_personal_paths_or_private_ips(self) -> None:
        private_ip = re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")
        home_path = re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+")
        for path in SKILL_DIR.rglob("*"):
            if not path.is_file():
                continue
            content = path.read_text(encoding="utf-8")
            self.assertIsNone(private_ip.search(content), f"private IP in {path}")
            self.assertIsNone(home_path.search(content), f"personal path in {path}")

    def test_skill_launcher_resolves_through_symlink(self) -> None:
        launcher = SKILL_DIR / "scripts" / "metal-xray"
        with tempfile.TemporaryDirectory() as tmp:
            sym = Path(tmp) / "metal-xray-skill"
            os.symlink(SKILL_DIR, sym)
            proc = subprocess.run(
                ["/bin/sh", str(sym / "scripts" / "metal-xray"), "--version"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("metal-xray", proc.stdout)
            self.assertTrue(launcher.is_file())

    def test_export_adapter_cli_parser_and_validation(self) -> None:
        parser = cli.build_parser()
        ns = parser.parse_args([
            "export-adapter",
            "--base", "/tmp/base",
            "--adapter", "/tmp/adapter",
            "--out", "/tmp/out",
            "--passes", "3",
        ])
        self.assertEqual(ns.cmd, "export-adapter")
        self.assertEqual(ns.passes, 3)

        # Missing required args returns exit status 2 with JSON error
        rc = cli.main(["export-adapter", "--base", "/tmp/base"])
        self.assertEqual(rc, 2)
        # Combining --verify with --base returns exit status 2
        rc_conflict = cli.main(["export-adapter", "--verify", "/tmp/out", "--base", "/tmp/base"])
        self.assertEqual(rc_conflict, 2)

    def test_inkling_inventory_validates_round6_schema(self) -> None:
        meta = {
            "base_model": "inkling-mini",
            "base_repo": inkling_export.TRAINING_REPO,
            "base_revision": inkling_export.TRAINING_REVISION,
            "train_groups": ["attn", "coda_attn", "controllers", "queries"],
            "rank": 32,
            "alpha": 32.0,
            "coda_rank": 16,
            "coda_alpha": 16.0,
            "passes": 12,
        }
        inv = inkling_export._inventory(meta)
        # 12 core layers * 4 projections * 2 (a,b) + 6 coda layers * 4 * 2 + 12 * 4 * 3 controllers + 1 query = 96 + 48 + 144 + 1 = 289
        self.assertEqual(len(inv), 289)
        self.assertIn("language_model.model.message_queries", inv)
        with self.assertRaisesRegex(ValueError, "Unsupported adapter metadata"):
            inkling_export._inventory({**meta, "unexpected_key": 1})


if __name__ == "__main__":
    unittest.main()
