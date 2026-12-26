"""The patch that `iterate --promote` and `confirm` hand over must hold the measured change."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpu_xray.autopilot import confirm_session, hunt_command, iterate_session
from test_autopilot_tolerance import _fake_good_abba

SLOW = "#include <stdio.h>\nint main(void) { putchar('7'); fflush(stdout); putchar('\\n'); return 0; }\n"
FAST = "#include <stdio.h>\n#include \"fast.h\"\nint main(void) { puts(FAST); return 0; }\n"


@unittest.skipUnless(shutil.which("cc") and shutil.which("make") and shutil.which("git"), "requires cc, make, git")
class ConfirmPatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="cpu-xray-patch-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.session = self.root / "session"
        self.git("init", "-q")
        self.git("config", "user.email", "t@localhost")
        self.git("config", "user.name", "t")
        self.write("prog.c", SLOW)
        self.write("Makefile", "prog: prog.c\n\tcc -O1 -o prog prog.c\n")
        self.git("add", ".")
        self.git("commit", "-qm", "init")
        self.build()
        abba = mock.patch("cpu_xray.autopilot.run_abba_comparison", side_effect=lambda *a, **k: _fake_good_abba())
        self.abba = abba.start()
        self.addCleanup(abba.stop)

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True, text=True).stdout

    def write(self, name, text):
        (self.repo / name).write_text(text)

    def build(self):
        subprocess.run(["make", "-B", "prog"], cwd=self.repo, check=True, capture_output=True)

    def hunt(self):
        return hunt_command([str(self.repo / "prog")], output=self.session, cwd=self.root, repo=self.repo,
                            build_cmd="make -B prog", sample_seconds=1)

    def iterate(self, **options):
        return iterate_session(self.session, hypothesis="h", rounds=5, file_access_check=False, **options)

    def confirm(self, **options):
        return confirm_session(self.session, rounds=5, file_access_check=False, **options)

    def assert_rebuilds(self, patch):
        """The patch on a clean checkout gives the changed program."""
        clone = self.root / "clone"
        self.git("clone", "-q", str(self.repo), str(clone))
        subprocess.run(["git", "apply", str(patch)], cwd=clone, check=True, capture_output=True)
        subprocess.run(["make", "prog"], cwd=clone, check=True, capture_output=True)

    def test_confirm_refuses_a_patch_without_a_new_source_file(self):
        self.hunt()
        self.write("fast.h", "#define FAST \"7\"\n")
        self.write("prog.c", FAST)
        self.write("notes.txt", "not a source file\n")
        self.build()
        with self.assertRaisesRegex(ValueError, r"add -N -- fast\.h"):
            self.confirm(use_current_binary=True)
        self.abba.assert_not_called()  # refused before the benchmark, not after it
        self.assertTrue(self.iterate()["accepted"])
        self.git("add", "-N", "--", "fast.h")
        self.assertTrue(self.iterate(allow_unchanged_binary=True)["accepted"])
        report = self.confirm(use_current_binary=True)
        self.assertIn("fast.h", Path(report["patch_path"]).read_text())
        self.assert_rebuilds(report["patch_path"])

    def test_promote_refuses_a_patch_without_a_new_source_file(self):
        self.hunt()
        self.write("fast.h", "#define FAST \"7\"\n")
        self.write("prog.c", FAST)
        with self.assertRaisesRegex(ValueError, r"add -N -- fast\.h"):
            self.iterate(promote=True)
        self.abba.assert_not_called()
        self.assertTrue(self.iterate()["accepted"])  # without --promote nothing is handed over yet
        self.git("add", "-N", "--", "fast.h")
        self.assertTrue(self.iterate(promote=True, allow_unchanged_binary=True)["promoted"])
        report = self.confirm()
        self.assertFalse([a for a in report["advisories"] if "fast.h" in a])
        self.assert_rebuilds(report["patch_path"])

    def test_patch_that_differs_from_the_measured_change_is_reported(self):
        def advice(report):
            return [a for a in report["advisories"] if "against commit" in a or "uncommitted changes" in a]
        first = SLOW.replace("fflush(stdout); ", "")
        second = SLOW.replace("putchar('7')", "puts(\"7\"); return 0")
        self.hunt()
        start = self.git("rev-parse", "HEAD")[:12]
        self.write("prog.c", first)
        self.assertTrue(self.iterate(promote=True)["promoted"])
        self.assertEqual(advice(self.confirm()), [])
        # The first win is committed, so the second patch holds only the second one.
        self.git("commit", "-qam", "first win")
        self.write("prog.c", second)
        self.assertTrue(self.iterate(promote=True)["promoted"])
        note, = advice(self.confirm())
        self.assertIn(start, note)
        self.assertIn(self.git("rev-parse", "HEAD")[:12], note)
        # Uncommitted edits that were already in the baseline.
        shutil.rmtree(self.session)
        self.hunt()
        self.write("prog.c", SLOW)
        self.assertTrue(self.iterate(promote=True)["promoted"])
        note, = advice(self.confirm())
        self.assertIn("uncommitted changes when `hunt` started", note)

    def test_a_new_build_folder_does_not_flood_the_message(self):
        self.hunt()
        self.write("prog.c", FAST.replace('#include "fast.h"', '#define FAST "7"'))
        (self.repo / "build").mkdir()
        for number in range(300):
            self.write(f"build/generated_{number:03}.c", "")
        with self.assertRaisesRegex(ValueError, r"300 new source/build file.*\(290 more\).*info/exclude") as caught:
            self.iterate(promote=True)
        self.assertLess(len(str(caught.exception)), 1500)
        (self.repo / ".git" / "info" / "exclude").write_text("build/\n")
        self.assertTrue(self.iterate(promote=True)["promoted"])

    def test_diff_noprefix_does_not_break_promote_and_revert(self):
        self.git("config", "diff.noprefix", "true")
        self.hunt()
        self.write("prog.c", SLOW.replace("putchar('7')", "puts(\"7\"); return 0"))
        self.assertTrue(self.iterate(promote=True)["promoted"])
        self.write("prog.c", "broken\n")
        self.assertTrue(self.iterate(revert_on_reject=True)["reverted"])
        self.assertIn("puts", (self.repo / "prog.c").read_text())

    def test_output_that_is_not_utf8_does_not_end_the_confirmation(self):
        self.hunt()
        self.write("prog.c", SLOW.replace("putchar('7')", "puts(\"7\"); return 0"))
        latin1 = "printf 'caf\\351\\n'"
        self.assertTrue(self.iterate(promote=True, verify_cmd=latin1)["promoted"])
        report = self.confirm(test_cmds=[latin1, latin1 + "; exit 1"])
        self.assertEqual([t["passed"] for t in report["tests"]], [True, False])
        self.assertIn("caf\N{REPLACEMENT CHARACTER}", report["tests"][1]["detail"])


if __name__ == "__main__":
    unittest.main()
