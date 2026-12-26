"""`iterate --revert-on-reject` with a file from promoted.patch that the user unstaged."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpu_xray.autopilot import _capture_git_tracked_state, _git_diff_vs_head, _safe_revert_repo, _sha256

HELPER = "#define FAST 1\n"


@unittest.skipUnless(shutil.which("git"), "needs git")
class UnstagedPromotedFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        self.sess = Path(tmp.name) / "sess"
        self.repo.mkdir()
        (self.sess / "best").mkdir(parents=True)
        self.helper = self.repo / "helper.h"
        self.main = self.repo / "main.c"
        self.git("init", "-q")
        self.git("config", "user.email", "t@localhost")
        self.git("config", "user.name", "t")
        self.main.write_text("int x = 1;\n")
        self.git("add", "main.c")
        self.git("commit", "-qm", "init")
        # The promoted iteration added helper.h.
        self.helper.write_text(HELPER)
        self.main.write_text('#include "helper.h"\nint x = FAST;\n')
        self.git("add", "helper.h")
        self.promoted = self.sess / "best" / "promoted.patch"
        self.promoted.write_bytes(_git_diff_vs_head(self.repo)[0])
        # The user unstages it; the next iteration changes main.c and is rejected.
        self.git("reset", "-q")
        self.main.write_text("broken\n")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True, text=True).stdout

    def revert(self) -> tuple[bool, str]:
        candidate = self.sess / "candidate.patch"
        candidate.write_bytes(_git_diff_vs_head(self.repo)[0])
        return _safe_revert_repo(
            self.repo, self.sess,
            {"is_git_repo": True, "git_clean_at_start": True, "git_head_at_start": self.git("rev-parse", "HEAD").strip(),
             "incumbent_changed_files": ["helper.h", "main.c"], "incumbent_patch_sha256": _sha256(self.promoted)},
            expected_git_state=_capture_git_tracked_state(self.repo),
            candidate_patch=candidate, patch_sha=_sha256(candidate))

    def assert_refused(self):
        ok, message = self.revert()
        self.assertFalse(ok, message)
        self.assertIn("helper.h", message)
        self.assertEqual(self.main.read_text(), "broken\n")  # nothing else was touched either

    def test_edited_file_is_not_replaced(self):
        self.helper.write_text(HELPER + "/* hours of work */\n")
        self.assert_refused()
        self.assertIn("hours of work", self.helper.read_text())

    def test_same_size_and_time_edit_is_not_replaced(self):
        before = self.helper.stat()
        self.helper.write_text("#define FAST 2\n")
        os.utime(self.helper, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assert_refused()
        self.assertEqual(self.helper.read_text(), "#define FAST 2\n")

    def test_changed_mode_is_not_replaced(self):
        self.helper.chmod(0o755)
        self.assert_refused()
        self.assertTrue(self.helper.stat().st_mode & 0o100)

    def test_unchanged_file_is_still_reverted(self):
        ok, message = self.revert()
        self.assertTrue(ok, message)
        self.assertEqual(self.helper.read_text(), HELPER)
        self.assertIn("FAST", self.main.read_text())


if __name__ == "__main__":
    unittest.main()
