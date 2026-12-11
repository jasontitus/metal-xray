"""The agent skill must stay runnable and in step with the CLI it documents."""
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from metal_xray import air_analyzer, cli, reporting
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

    def test_no_relative_links_escape_skill_directory(self):
        skill_root = SKILL.resolve()
        for md_path in SKILL.rglob("*.md"):
            text = md_path.read_text(encoding="utf-8")
            for target in re.findall(r"\]\((?!https?:)([^)#]+)", text):
                resolved = (md_path.parent / target).resolve()
                self.assertTrue(resolved.exists(), f"{md_path.name}: {target}")
                self.assertTrue(
                    resolved == skill_root or skill_root in resolved.parents,
                    f"Relative link {target!r} in {md_path.name} escapes standalone skill folder -> {resolved}",
                )

    def test_pick_rejects_per_variant_source_file_and_unknown_keys(self):
        with self.assertRaisesRegex(ValueError, "per-variant"):
            _variants({
                "variants": [
                    {"label": "base", "function_name": "k", "source_file": "a.metal"},
                    {"label": "cand", "function_name": "k", "source_file": "b.metal"},
                ]
            })
        with self.assertRaisesRegex(ValueError, "unsupported keys"):
            _variants({
                "variants": [
                    {"label": "base", "function_name": "k"},
                    {"label": "cand", "function_name": "k2", "typo_key": 1},
                ]
            })

    def test_source_fallback_parses_vectors_2d_arrays_uchar_and_loop_barriers(self):
        src = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void demo(device float* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {\n"
            "  threadgroup uchar raw_slab[8192];\n"
            "  threadgroup float4 vec_stage[576];\n"
            "  threadgroup float transpose[32][32];\n"
            "  for (uint i = tid; i < 64; i += 32) { raw_slab[i] = uchar(i); }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  for (uint i = tid; i < 32; i += 32) { transpose[i][0] = float(raw_slab[i]) + vec_stage[0].x; }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  out[tid] = transpose[0][0];\n"
            "}\n"
        )
        prof = air_analyzer.analyze_msl_source_fallback(src, "demo", compile_error="xcrun unavailable")
        # 8192 * 1 + 576 * 16 + 32 * 32 * 4 = 8192 + 9216 + 4096 = 21504 B
        self.assertEqual(prof.static_tg_bytes, 21504)
        self.assertEqual(prof.barriers_total, 2)
        self.assertEqual(prof.barriers_in_loop, 0)
        self.assertIn("transpose[32, 32]", prof.bank_conflict_arrays)

        md = reporting.format_analyze_report(
            {"backend": "static_msl_fallback", "compile_error": "xcrun unavailable", "air_profile": prof.to_dict()},
            fmt="markdown",
        )
        self.assertIn("21,504 B", md)
        self.assertIn("transpose[32, 32]", md)


if __name__ == "__main__":
    unittest.main()
