"""Cleanup after an engine that crashed and was not collected yet (a zombie).

macOS answers killpg with EPERM when a process group has only such processes. Linux does not,
so there the answer is a stand-in; on a Mac these tests meet the real one.
"""
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from cpu_xray import compilation, profiler
from metal_xray import engine_adapter, engine_profile, llmprobe_runner, optimization_coordinator

CRASH = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"]
_real_killpg = os.killpg


def _only_zombies(group):
    states = []
    for entry in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = entry.read_text().rpartition(")")[2].split()
        except OSError:
            continue
        if int(fields[2]) == group:
            states.append(fields[0])
    return bool(states) and set(states) == {"Z"}


def macos_killpg(group, signum):
    if platform.system() != "Darwin" and _only_zombies(group):
        raise PermissionError(1, "Operation not permitted")
    _real_killpg(group, signum)


def wait_for_crash(process):
    os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
    time.sleep(0.05)


class CrashedEngineCleanupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        patcher = patch.object(os, "killpg", macos_killpg)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_owned_engine_keeps_the_error_of_the_request(self):
        with self.assertRaisesRegex(ConnectionError, "engine went away"):
            with engine_adapter.owned_process(CRASH, self.root, dict(os.environ), self.root) as process:
                wait_for_crash(process)
                raise ConnectionError("engine went away")
        self.assertEqual(process.returncode, -signal.SIGKILL)

    def test_llmprobe_and_profiler_collect_the_engine(self):
        for terminate in (llmprobe_runner._terminate_process_group, engine_profile._terminate_process_group):
            with self.subTest(terminate=terminate.__module__):
                process = subprocess.Popen(CRASH, start_new_session=True)
                wait_for_crash(process)
                terminate(process)
                self.assertEqual(process.returncode, -signal.SIGKILL)

    def test_optimizer_proves_that_its_model_server_is_gone(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        proposer = {"base_url": f"http://127.0.0.1:{port}/v1", "model": "m",
                    "launch": {"argv": CRASH, "cwd": str(self.root), "environment": dict(os.environ)}}
        with optimization_coordinator._OwnedServer(proposer, self.root) as server:
            wait_for_crash(server.process)
        self.assertTrue(server.stopped)

    def test_cpu_runs_survive_a_child_that_is_not_collected_yet(self):
        """The command ended well; only a zombie of one of its children is left in the group."""
        def refused(group, signum):
            raise PermissionError(1, "Operation not permitted")

        with patch.object(os, "killpg", refused):
            result = profiler._exec_runner([sys.executable, "-c", "print(1)"], 30)
            self.assertEqual((result.returncode, result.stdout), (0, "1\n"))
            compilation._run([sys.executable, "-c", "print(1)"], self.root, {}, self.root / "log", 30)


if __name__ == "__main__":
    unittest.main()
