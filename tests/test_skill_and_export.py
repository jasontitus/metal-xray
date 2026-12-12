"""Tests for the installable coding-agent skill and Inkling adapter export CLI."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from metal_xray import air_analyzer, cli, inkling_export, pick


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

    def test_skill_relative_markdown_links_and_air_fields_exist(self) -> None:
        link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")
        for md_path in SKILL_DIR.rglob("*.md"):
            txt = md_path.read_text(encoding="utf-8")
            for target in link_re.findall(txt):
                if target.startswith(("http://", "https://")):
                    continue
                resolved = (md_path.parent / target).resolve()
                self.assertTrue(resolved.exists(), f"Broken link {target!r} in {md_path} -> {resolved}")

        air_fields = set(
            air_analyzer.AIRKernelProfile(function_name="k", compile_backend="b", metal_std="metal3.1").to_dict().keys()
        )
        skill_txt = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        for expected_field in (
            "pso_max_threads_per_tg",
            "pso_static_tg_bytes",
            "disjoint_tg_reclaimable_bytes",
            "bank_conflict_arrays",
            "loop_strided_or_gather_loads",
            "barriers_total",
            "barriers_in_loop",
        ):
            self.assertIn(expected_field, air_fields)
            self.assertIn(expected_field, skill_txt)

    def test_workflows_pick_spec_example_passes_pick_validator(self) -> None:
        wf = (SKILL_DIR / "references" / "WORKFLOWS.md").read_text(encoding="utf-8")
        m = re.search(r"```json\n(\{\s*\"id\":\s*\"sushi_hc_read_d8_rows7\".*?\n\})\n```", wf, re.S)
        self.assertIsNotNone(m, "Missing pick spec JSON block in WORKFLOWS.md")
        spec = json.loads(m.group(1))
        with tempfile.TemporaryDirectory() as tmp:
            fake_metal = Path(tmp) / "hc_d8.metal"
            fake_metal.write_text("#include <metal_stdlib>\nusing namespace metal;\nkernel void sushi_hc_read_d8() {}\n", encoding="utf-8")
            spec["source_file"] = str(fake_metal)
            document, base = pick.load_spec(spec)
            variants = pick._variants(document)
            source = pick._source(document, base)
            payload = pick._payload(document, source, variants, rounds=5, repeats=30, warmup=6)
            self.assertEqual(document["id"], "sushi_hc_read_d8_rows7")
            self.assertEqual(len(payload["candidates"]), 2)
            self.assertEqual(payload["candidates"][0]["constants"][0]["index"], 0)
            self.assertEqual(payload["checks"][0]["dtype"], "f32")

    def test_copied_skill_launcher_on_path_does_not_self_recurse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copied = Path(tmp) / "copied-skill" / "scripts"
            copied.mkdir(parents=True)
            dst_script = copied / "metal-xray"
            shutil.copy2(SKILL_DIR / "scripts" / "metal-xray", dst_script)
            os.chmod(dst_script, 0o755)
            pybin = Path(tmp) / "pybin"
            pybin.mkdir()
            (pybin / "python3").symlink_to(sys.executable)
            env = dict(os.environ)
            # Put ONLY the copied script dir + pybin + basic system dirs on PATH (no pip metal-xray)
            env["PATH"] = f"{copied}:{pybin}:/usr/bin:/bin"
            env.pop("VIRTUAL_ENV", None)
            proc = subprocess.run(
                ["/bin/sh", str(dst_script), "--version"],
                env=env,
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("could not locate metal_xray package", proc.stderr)

    def test_verify_export_handles_empty_seal_file_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp)
            (pack / "adapter-export.json").write_text("{}", encoding="utf-8")
            (pack / "adapter-export.json.sha256").write_text("   \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                inkling_export.verify_export(pack)

            bad_receipt = json.dumps({
                "schema": 1,
                "quantized_base_revision": "UNKNOWN",
                "cross_baseline_permission": True,
                "inputs": {},
                "outputs": {},
                "base": "/tmp/b",
                "adapter": "/tmp/a",
                "override_keys": [{}],
            })
            (pack / "adapter-export.json").write_text(bad_receipt, encoding="utf-8")
            digest = inkling_export._digest(pack / "adapter-export.json")["sha256"]
            (pack / "adapter-export.json.sha256").write_text(f"{digest}  adapter-export.json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Malformed override_keys"):
                inkling_export.verify_export(pack)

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
        with contextlib.redirect_stderr(io.StringIO()):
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
