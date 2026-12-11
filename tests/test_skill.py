"""The agent skill must stay runnable and in step with the CLI it documents."""
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from metal_xray import cli
from metal_xray.pick import _check_contract, _variants

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "metal-xray"


def _subcommands() -> set[str]:
    for action in cli.build_parser()._actions:
        if isinstance(getattr(action, "choices", None), dict):
            return set(action.choices)
    return set()


class SkillTests(unittest.TestCase):
    def test_frontmatter_names_the_skill(self):
        text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
        match = re.match(r"---\n(.*?)\n---\n", text, re.S)
        self.assertIsNotNone(match)
        self.assertRegex(match.group(1), r"(?m)^name: metal-xray$")
        self.assertIn("description:", match.group(1))

    def test_linked_references_exist(self):
        text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
        for target in re.findall(r"\]\((?!https?:)([^)#]+)\)", text):
            self.assertTrue((SKILL / target).exists(), target)

    def test_documented_subcommands_exist(self):
        known = _subcommands()
        self.assertIn("pick", known)
        for doc in [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md"))]:
            text = doc.read_text(encoding="utf-8")
            for name in re.findall(r"scripts/metal-xray ([a-z][a-z-]+)", text):
                self.assertIn(name, known, f"{doc.name}: {name}")

    def test_example_spec_is_valid(self):
        text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
        spec = json.loads(re.search(r"## Pick spec\n\n```json\n(.*?)```", text, re.S).group(1))
        self.assertEqual(len(_variants(spec)), 2)
        _check_contract(spec)
        bindings = {b["binding_index"] for b in spec["buffers"]}
        self.assertIn(spec["check_buffer_index"], bindings)

    def test_launcher_runs_through_a_symlink(self):
        launcher = SKILL / "scripts" / "metal-xray"
        self.assertTrue(os.access(launcher, os.X_OK))
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "metal-xray"
            link.symlink_to(SKILL)
            out = subprocess.run([str(link / "scripts" / "metal-xray"), "--version"],
                                 capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("metal-xray", out.stdout)


if __name__ == "__main__":
    unittest.main()
