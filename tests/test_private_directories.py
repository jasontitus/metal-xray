"""Directories in the shared temp directory that hold binaries this tool executes."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from cpu_xray import profiler
from cpu_xray.autopilot import hunt_command


class RunnerCacheFallbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # ~/.cache cannot be created: the home directory is a plain file (works as root too).
        home = self.root / "home"
        home.write_text("")
        # A user id nobody has, so that every existing file belongs to "someone else".
        self.uid = 3_000_000_000 + os.getpid()
        self.predictable = Path("/tmp") / f"cpu_xray_{self.uid}"
        self.addCleanup(shutil.rmtree, self.predictable, True)
        for patcher in (mock.patch.object(Path, "home", return_value=home),
                        mock.patch.object(os, "getuid", return_value=self.uid),
                        mock.patch.dict(os.environ)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("CPU_XRAY_CACHE_DIR", None)

    def plant(self) -> Path:
        tag = hashlib.sha256(profiler.RUNNER_SRC.read_bytes()).hexdigest()[:12]
        planted = self.predictable / "bin" / f"cpu_runner-{tag}"
        planted.parent.mkdir(parents=True)
        planted.write_text("#!/bin/sh\necho planted\n")
        planted.chmod(0o755)
        return planted

    @unittest.skipUnless(shutil.which("cc") or shutil.which("clang"), "needs a C compiler")
    def test_runner_planted_by_another_user_is_not_used(self):
        planted = self.plant()
        runner = profiler.build_cpu_runner()
        self.assertNotEqual(runner, planted)
        self.assertNotIn(b"echo planted", runner.read_bytes())
        self.assertEqual(runner.parents[1].stat().st_mode & 0o077, 0)
        # One private directory per process, not one compilation per call.
        self.assertEqual(profiler.build_cpu_runner(), runner)


class PrivateDirectoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "shared"

    def test_new_directory_is_private(self):
        self.assertTrue(profiler.claim_private_dir(self.path))
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o700)
        self.assertTrue(profiler.claim_private_dir(self.path))

    def test_own_directory_others_can_only_read_is_accepted(self):
        self.path.mkdir()
        self.path.chmod(0o755)
        self.assertTrue(profiler.claim_private_dir(self.path))

    def test_unsafe_directories_are_refused(self):
        for mode in (0o777, 0o1777, 0o775):
            with self.subTest(mode=oct(mode)):
                self.path.mkdir(exist_ok=True)
                self.path.chmod(mode)
                self.assertFalse(profiler.claim_private_dir(self.path))
        self.path.rmdir()
        real = self.path.with_name("real")
        real.mkdir(mode=0o700)
        self.path.symlink_to(real)
        self.assertFalse(profiler.claim_private_dir(self.path))
        self.path.unlink()
        self.path.write_text("")
        self.assertFalse(profiler.claim_private_dir(self.path))

    def test_directory_of_another_user_is_refused(self):
        self.path.mkdir(mode=0o700)
        with mock.patch.object(os, "getuid", return_value=os.getuid() + 1):
            self.assertFalse(profiler.claim_private_dir(self.path))


class DefaultSessionDirectoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.shared = self.root / "cpu-xray-hunts"
        patcher = mock.patch.object(tempfile, "tempdir", str(self.root))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tool = self.root / "tool"
        self.tool.write_text("#!/bin/sh\necho done\n")
        self.tool.chmod(0o755)

    def session_dir(self) -> Path:
        return Path(hunt_command([str(self.tool)], cwd=self.root, sample_seconds=1)["session_dir"])

    def test_session_is_not_put_where_others_can_replace_its_baseline(self):
        self.shared.mkdir()
        self.shared.chmod(0o777)
        session = self.session_dir()
        self.assertEqual(list(self.shared.iterdir()), [])
        self.assertTrue((session / "baseline" / "tool").is_file())
        self.assertEqual(session.parent.stat().st_mode & 0o077, 0)

    def test_usual_directory(self):
        self.assertEqual(self.session_dir().parent, self.shared)
        self.assertEqual(self.shared.stat().st_mode & 0o022, 0)


if __name__ == "__main__":
    unittest.main()
