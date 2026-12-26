"""`hunt --output-file` paths are checked on recorded and held-out inputs too, not only the primary one."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from cpu_xray.autopilot import confirm_session, hunt_command, iterate_session

# Prints its input's size, and always writes result.bin without being told to.
TOOL = '#!/bin/sh\nwc -c < "$1"\n{write}\n'
GOOD = 'cat "$1" > result.bin'


@unittest.skipUnless(shutil.which("git"), "needs git")
class ExplicitOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "repo"
        self.work = self.root / "work"
        self.repo.mkdir()
        self.work.mkdir()
        for name in ("primary", "case", "held"):
            (self.work / f"{name}.txt").write_text(f"{name}\n")
        self.result = self.work / "result.bin"
        self.seen = self.work / "seen"

    def build(self, write: str):
        (self.repo / "tool.sh").write_text(TOOL.format(write=write))
        shutil.copy(self.repo / "tool.sh", self.repo / "tool")
        (self.repo / "tool").chmod(0o755)

    def hunt(self, write: str = GOOD, **kwargs):
        self.build(write)
        return hunt_command([str(self.repo / "tool"), "primary.txt"], output=self.root / "session", cwd=self.work,
                            repo=self.repo, build_cmd="cp tool.sh tool && chmod +x tool", sample_seconds=1,
                            output_files=["result.bin"], **kwargs)["session"]

    def iterate(self, write: str, **kwargs):
        (self.repo / "tool.sh").write_text(TOOL.format(write=write))
        return iterate_session(self.root / "session", hypothesis="t", rounds=1, control=False, simulate="never",
                               file_access_check=False, **kwargs)

    def confirm(self, write: str, **kwargs):
        self.build(write)
        return confirm_session(self.root / "session", held_out=["held.txt"], rounds=1, control=False,
                               use_current_binary=True, file_access_check=False, recorded_cases=0,
                               **kwargs)["held_out"][0]

    def wrong_for(self, name: str, instead: str) -> str:
        return f'if [ "$1" = {name}.txt ]; then {instead}; else {GOOD}; fi'

    def test_recorded_case(self):
        session = self.hunt(cases=["case.txt"])
        self.assertEqual([Path(r["path"]).name for r in session["cases"][0]["output_files"]], ["result.bin"])
        self.assertFalse([w for w in session["warnings"] if w.startswith("OUTPUT_FILE")])
        self.assertFalse(self.result.exists())
        for instead in ("echo wrong > result.bin", ":"):
            with self.subTest(candidate=instead):
                row = self.iterate(self.wrong_for("case", instead))
                self.assertEqual(row["verdict"], "PARITY_FAILED")
                self.assertIn("case #1", row["error"])
                self.assertIn("output files differ", row["error"])
                self.assertFalse(self.result.exists())
        self.assertTrue(self.iterate(GOOD + "; :")["parity_ok"])

    def test_held_out_input(self):
        self.hunt()
        for instead in ("echo wrong > result.bin", ":"):
            with self.subTest(candidate=instead):
                held = self.confirm(self.wrong_for("held", instead))
                self.assertFalse(held["parity_ok"])
                self.assertIn("output differs", held["error"])
                self.assertFalse(self.result.exists())
        self.assertTrue(self.confirm(GOOD + "; :")["parity_ok"])
        self.assertFalse(self.result.exists())

    def test_file_that_only_the_candidate_writes(self):
        skips = '[ "$1" != primary.txt ] || ' + GOOD
        session = self.hunt(skips, cases=["case.txt"])
        self.assertEqual(session["cases"][0]["output_files"], [])
        self.assertIn("output files differ", self.iterate(GOOD)["error"])
        held = self.confirm(GOOD)
        self.assertFalse(held["parity_ok"])
        self.assertIn("output differs", held["error"])
        self.assertFalse(self.result.exists())

    def test_file_the_command_does_not_write_is_reported(self):
        for write, expected in ((":", "did not write"), ("ln -sf primary.txt result.bin", "left a symlink at")):
            with self.subTest(write=write):
                self.result.write_text("old\n")
                session = self.hunt(write)
                warning, = [w for w in session["warnings"] if w.startswith("OUTPUT_FILE_NOT_CHECKED")]
                self.assertIn(f"{expected} `{self.result}`", warning)
                self.assertIn(warning, (self.root / "session" / "turn1_brief.md").read_text())
                self.assertEqual(session["output_files"], [])
                self.result.unlink(missing_ok=True)
                shutil.rmtree(self.root / "session")

    def test_verify_command_is_told_about_the_file(self):
        verify = f'printf "%s %s\\n" "$CPU_XRAY_CASE_KIND" "$CPU_XRAY_OUTPUT_FILES_JSON" >> {self.seen}; test -f result.bin'
        self.hunt(cases=["case.txt"], verify_cmd=verify)
        self.confirm(GOOD + "; :", verify_cmd=verify)
        rows = [line.split(" ", 1) for line in self.seen.read_text().splitlines()]
        self.assertEqual({kind for kind, _ in rows}, {"primary", "recorded", "held_out"})
        for kind, files in rows:
            self.assertEqual(json.loads(files), [str(self.result)], kind)

    def test_sessions_recorded_before_the_paths_were_stored_still_load(self):
        self.hunt()
        path = self.root / "session" / "session.json"
        session = json.loads(path.read_text())
        del session["explicit_outputs"]
        path.write_text(json.dumps(session))
        self.assertTrue(self.confirm(GOOD + "; :")["parity_ok"])


if __name__ == "__main__":
    unittest.main()
