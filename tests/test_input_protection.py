"""Backup, restore and reporting of a workload's own input files (`_ProtectedInputs`)."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from cpu_xray import autopilot
from cpu_xray.autopilot import (
    _candidate_output_paths,
    _ProtectedInputs,
    confirm_session,
    hunt_command,
    iterate_session,
)

ORIGINAL = b"the user's only copy\n"


class InputProtectionCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        # Backups go to the temp directory: use a private one, so leftovers can be counted.
        self.stage = self.root / "tmpdir"
        self.stage.mkdir()
        patcher = mock.patch.object(tempfile, "tempdir", str(self.stage))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.work = self.root / "work"
        self.work.mkdir()
        self.input = self.work / "data.bin"
        self.input.write_bytes(ORIGINAL)
        self.stderr = io.StringIO()
        redirect = contextlib.redirect_stderr(self.stderr)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def guards(self) -> list[Path]:
        return sorted(self.stage.glob("cpu-xray-input-guard-*"))

    def tool(self, body: str) -> str:
        script = self.work / "tool"
        script.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        script.chmod(0o755)
        return "./tool"

    def hunt_error(self, body: str, *args: str) -> str:
        with self.assertRaises(ValueError) as caught:
            hunt_command([self.tool(body), *(args or ("data.bin",))], output=self.root / "session", cwd=self.work)
        return str(caught.exception)


class RestoreTests(InputProtectionCase):
    def disk_full(self):
        """Every write of a restored file fails; the backup itself was already made."""
        return mock.patch.object(autopilot.shutil, "copyfileobj", side_effect=OSError(28, "No space left on device"))

    def test_failed_restore_keeps_the_backup_and_says_where(self):
        real_copy2 = shutil.copy2

        def copy2(src, dst, **kwargs):
            if "input-guard" in str(src):
                raise OSError(28, "No space left on device")
            return real_copy2(src, dst, **kwargs)

        with self.disk_full(), mock.patch.object(autopilot.shutil, "copy2", side_effect=copy2):
            message = self.hunt_error('printf corrupted > "$1"')
        self.assertNotIn("was restored", message)
        self.assertIn("could NOT be restored", message)
        self.assertIn("No space left on device", message)
        backup = Path(re.search(r"backup is kept at (\S+?\.bak)", message).group(1))
        self.assertEqual(backup.read_bytes(), ORIGINAL)
        # The directory names each original, for whoever finds it later.
        manifest = json.loads((backup.parent / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn({"original": str(self.input), "backup": str(backup)}, manifest["files"])
        self.assertEqual(manifest["symlinks"], [])
        self.assertIn(str(backup), self.stderr.getvalue())

    def test_restore_all_returns_only_what_it_restored(self):
        other = self.work / "other.bin"
        other.write_bytes(b"second input\n")
        with _ProtectedInputs([self.input, other], set()) as guard:
            self.input.unlink()
            other.unlink()
            real = autopilot._copy_file_atomic

            def fail_one(src, dst):
                if dst == other:
                    raise PermissionError(13, "Permission denied")
                real(src, dst)

            with mock.patch.object(autopilot, "_copy_file_atomic", side_effect=fail_one):
                self.assertEqual(guard.restore_all(), [self.input])
        self.assertIn("was restored", guard.outcome(self.input))
        self.assertIn("could NOT be restored", guard.outcome(other))
        self.assertEqual([p.read_bytes() for p in self.guards()[0].glob("*.bak")], [b"second input\n"])

    def test_input_in_a_directory_without_new_files_is_restored_in_place(self):
        # As in a read-only directory with a writable file: mkstemp next to the input fails.
        inode = self.input.stat().st_ino
        with _ProtectedInputs([self.input], set()) as guard:
            self.input.write_bytes(b"x")
            with mock.patch.object(autopilot, "_copy_file_atomic", side_effect=PermissionError(13, "denied")):
                self.assertEqual(guard.restore_all(), [self.input])
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        self.assertEqual(self.input.stat().st_ino, inode)

    def test_every_name_of_a_hard_linked_input_is_restored(self):
        twin = self.work / "twin.bin"
        os.link(self.input, twin)
        with _ProtectedInputs([self.input], set()) as guard:
            self.input.write_bytes(b"corrupted through one name")
            guard.restore_all()
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        self.assertEqual(twin.read_bytes(), ORIGINAL)

    def test_removed_parent_directory_is_recreated(self):
        nested = self.work / "sub" / "dir" / "in.bin"
        nested.parent.mkdir(parents=True)
        nested.write_bytes(ORIGINAL)
        message = self.hunt_error('rm -rf sub', "sub/dir/in.bin")
        self.assertIn("deleted pre-existing input", message)
        self.assertIn("was restored", message)
        self.assertEqual(nested.read_bytes(), ORIGINAL)
        self.assertEqual(self.guards(), [])

    def test_restored_input_keeps_its_time_and_mode_and_leaves_no_backup(self):
        self.input.chmod(0o640)
        before = self.input.stat()
        message = self.hunt_error('rm "$1"')
        self.assertIn("was restored from staging backup", message)
        after = self.input.stat()
        self.assertEqual((after.st_mtime_ns, after.st_mode), (before.st_mtime_ns, before.st_mode))
        self.assertEqual(self.guards(), [])
        self.assertEqual(self.stderr.getvalue(), "")

    @unittest.skipUnless(os.getuid() == 0, "only root can give files away")
    def test_input_restored_by_root_still_belongs_to_the_user(self):
        # `sudo cpu-xray hunt`: a recreated file must not become root's.
        os.chown(self.input, 1234, 2345)
        self.input.chmod(0o4750)
        for body in ('rm "$1"', 'cp "$1" t; printf x >> t; mv t "$1"', 'chown 0:0 "$1"; printf x >> "$1"'):
            with self.subTest(body=body):
                self.assertIn("was restored", self.hunt_error(body))
                st = self.input.stat()
                self.assertEqual((st.st_uid, st.st_gid, st.st_mode & 0o7777), (1234, 2345, 0o4750))

    def test_read_only_input_stays_read_only_when_its_restore_fails(self):
        self.input.chmod(0o444)
        with mock.patch.object(autopilot.shutil, "copy2", side_effect=shutil.copy2) as copy2:
            with _ProtectedInputs([self.input], set()) as guard:
                self.input.chmod(0o644)
                self.input.write_bytes(b"x")
                self.input.chmod(0o444)
                copy2.side_effect = OSError(28, "No space left on device")
                guard.restore_all()
        self.assertIn("could NOT be restored", guard.outcome(self.input))
        self.assertEqual(self.input.stat().st_mode & 0o777, 0o444)

    def test_contents_replaced_by_a_restore_are_kept(self):
        # An edit the user saves while the workload runs looks exactly like a change by the workload.
        message = self.hunt_error('printf "edited meanwhile" > "$1"')
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        kept = Path(re.search(r"found after the run is kept at (\S+?\.after)", message).group(1))
        self.assertEqual(kept.read_bytes(), b"edited meanwhile")

    def test_restore_begun_twice_keeps_the_edit_not_the_half_restored_file(self):
        real = autopilot._copy_over
        calls = []

        def copy_over(src, dst):
            calls.append(dst)
            if len(calls) == 1:
                os.truncate(dst, 3)
                raise KeyboardInterrupt
            real(src, dst)

        with mock.patch.object(autopilot, "_copy_over", side_effect=copy_over):
            with self.assertRaises(KeyboardInterrupt):
                with _ProtectedInputs([self.input], set()) as guard:
                    self.input.write_bytes(b"edited meanwhile")
                    guard.restore_all()
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        self.assertEqual([p.read_bytes() for p in self.guards()[0].glob("*.after")], [b"edited meanwhile"])

    def test_replaced_contents_are_kept_whatever_their_size(self):
        for replace in (False, True):  # rewritten in place; a new file in its place
            with self.subTest(replace=replace), \
                    mock.patch.object(autopilot, "_MAX_PROTECTED_INPUT_COPY_BYTES", len(ORIGINAL)):
                with _ProtectedInputs([self.input], set()) as guard:
                    if replace:
                        self.input.unlink()
                    self.input.write_bytes(b"edited meanwhile" * 100)
                    guard.restore_all()
                self.assertEqual(self.input.read_bytes(), ORIGINAL)
                kept = Path(re.search(r"kept at (\S+?\.after)", guard.outcome(self.input)).group(1))
                self.assertEqual(kept.read_bytes(), b"edited meanwhile" * 100)

    def test_change_that_cannot_be_kept_is_not_overwritten(self):
        real = shutil.copy2

        def copy2(src, dst, **kwargs):
            if str(dst).endswith(".after"):
                raise OSError(28, "No space left on device")
            return real(src, dst, **kwargs)

        with mock.patch.object(autopilot.shutil, "copy2", side_effect=copy2):
            message = self.hunt_error('printf "edited meanwhile" > "$1"')
        self.assertIn("could NOT be restored: No space left on device", message)
        self.assertEqual(self.input.read_bytes(), b"edited meanwhile")
        backup = Path(re.search(r"backup is kept at (\S+?\.bak)", message).group(1))
        self.assertEqual(backup.read_bytes(), ORIGINAL)

    def test_directory_in_place_of_an_input_is_kept_with_its_files(self):
        message = self.hunt_error('rm "$1"; mkdir -p "$1/sub"; printf moved > "$1/sub/f"; chmod 500 "$1/sub"')
        self.assertIn("was restored", message)
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        kept = Path(re.search(r"kept at (\S+?\.after)", message).group(1))
        self.assertEqual((kept / "sub" / "f").read_bytes(), b"moved")

    def test_interrupted_restore_does_not_delete_the_backup(self):
        with self.assertRaises(KeyboardInterrupt):
            with _ProtectedInputs([self.input], set()):
                self.input.unlink()
                patcher = mock.patch.object(autopilot, "_copy_file_atomic", side_effect=KeyboardInterrupt)
                patcher.start()
                self.addCleanup(patcher.stop)
                raise RuntimeError("first interruption")
        (guard,) = self.guards()
        self.assertEqual((guard / "in_0.bak").read_bytes(), ORIGINAL)
        self.assertIn(str(guard), self.stderr.getvalue())

    def test_terminated_run_restores_the_input(self):
        # What `timeout` and coding agents send when a command takes too long.
        self.tool('printf corrupted > "$1"; : > started; sleep 60')
        for name in ("SIGTERM", "SIGHUP"):
            with self.subTest(signal=name):
                started = self.work / "started"
                started.unlink(missing_ok=True)
                proc = subprocess.Popen(
                    [sys.executable, "-m", "cpu_xray.cli", "hunt", "--output", str(self.root / "session"),
                     "--", "./tool", "data.bin"],
                    cwd=self.work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env={**os.environ, "TMPDIR": str(self.stage),
                         "PYTHONPATH": str(Path(autopilot.__file__).parents[1])})
                try:
                    deadline = time.monotonic() + 30
                    while not started.exists() and proc.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(started.exists())
                    proc.send_signal(getattr(signal, name))
                    self.assertEqual(proc.wait(20), 128 + getattr(signal, name))
                finally:
                    proc.kill()
                    proc.wait()
                self.assertEqual(self.input.read_bytes(), ORIGINAL)
                self.assertFalse((self.root / "session").exists())

    def test_child_of_a_case_cannot_change_the_input_after_the_restore(self):
        for name, end in (("timeout", "sleep 30"), ("exit", "exit 0")):
            with self.subTest(run=name):
                self.tool(f'(sleep 1; printf late > "$1"; : > {name}) >/dev/null 2>&1 & {end}')
                with _ProtectedInputs([self.input], set()) as guard:
                    run = autopilot._run_case(
                        ["./tool", "data.bin"], cwd=self.work, stdin_path=None, timeout_s=0.5, outputs=[],
                        stdout_path=self.root / "out", exe_paths=())
                    guard.restore_all()
                self.assertEqual("error" in run, name == "timeout")
                time.sleep(1.5)
                self.assertFalse((self.work / name).exists())
                self.assertEqual(self.input.read_bytes(), ORIGINAL)

    def test_second_signal_does_not_cut_off_the_restore(self):
        # `timeout` signals the command and then its whole process group.
        real = autopilot._copy_over

        def copy_over(src, dst):
            os.truncate(dst, 0)
            os.kill(os.getpid(), signal.SIGTERM)
            real(src, dst)

        before = signal.getsignal(signal.SIGTERM)
        with mock.patch.object(autopilot, "_copy_over", side_effect=copy_over):
            with self.assertRaises(SystemExit) as caught:
                with _ProtectedInputs([self.input], set()):
                    self.input.write_bytes(b"corrupted")
                    os.kill(os.getpid(), signal.SIGTERM)
        self.assertEqual(caught.exception.code, 128 + signal.SIGTERM)
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        self.assertNotIn("interrupted", self.stderr.getvalue())
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    def test_signal_handlers_are_put_back(self):
        ours = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        self.addCleanup(signal.signal, signal.SIGTERM, ours)
        before = signal.getsignal(signal.SIGHUP)
        with _ProtectedInputs([self.input], set()):
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)  # someone else's choice stays
        self.assertIs(signal.getsignal(signal.SIGHUP), before)

    def test_failed_backup_leaves_nothing_behind(self):
        with mock.patch.object(autopilot, "_sha256", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                _ProtectedInputs([self.input], set()).__enter__()
        self.assertEqual(self.guards(), [])


class LargeInputTests(InputProtectionCase):
    """Inputs above the copy limit only have a hard link as backup."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(autopilot, "_MAX_PROTECTED_INPUT_COPY_BYTES", 4)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_in_place_overwrite_is_reported_as_unrecoverable(self):
        os.utime(self.input, ns=(10**18, 10**18))
        message = self.hunt_error('printf corrupted > "$1"')
        self.assertIn("modified pre-existing file", message)
        self.assertNotIn("was restored", message)
        self.assertIn("could NOT be restored", message)
        self.assertNotIn("kept at", message)
        # The file must not look untouched.
        self.assertNotEqual(self.input.stat().st_mtime_ns, 10**18)
        self.assertEqual(self.guards(), [])

    def test_deleted_input_gets_its_own_inode_back(self):
        inode = self.input.stat().st_ino
        message = self.hunt_error('rm "$1"')
        self.assertIn("was restored", message)
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        self.assertEqual(self.input.stat().st_ino, inode)
        self.assertEqual(sorted(p.name for p in self.work.iterdir()), ["data.bin", "tool"])

    def test_overwritten_then_deleted_input_is_not_called_restored(self):
        message = self.hunt_error('printf corrupted > "$1"; rm "$1"')
        self.assertNotIn("was restored", message)
        self.assertIn("could NOT be restored", message)

    def test_replacement_with_the_same_size_and_time_is_undone(self):
        # As `exiftool -P` does: a new file under the old name, with the old modification time.
        inode = self.input.stat().st_ino
        message = self.hunt_error('tr a-z b-za < "$1" > t; touch -r "$1" t; mv t "$1"')
        self.assertIn("was restored", message)
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        self.assertEqual(self.input.stat().st_ino, inode)

    def test_input_on_another_file_system_than_the_backups(self):
        # The usual case where /tmp is a tmpfs: too large to copy there, before or after the run.
        link, copy2 = os.link, shutil.copy2

        def no_link(src, dst, **kwargs):
            if self.stage in Path(src).parents or self.stage in Path(dst).parents:
                raise OSError(18, "Invalid cross-device link")
            link(src, dst, **kwargs)

        def full(src, dst, **kwargs):
            if str(dst).endswith(".after"):
                raise OSError(28, "No space left on device")
            return copy2(src, dst, **kwargs)

        with mock.patch.object(autopilot.os, "link", side_effect=no_link), \
                mock.patch.object(autopilot.shutil, "copy2", side_effect=full):
            message = self.hunt_error('rm "$1"; printf "edited meanwhile" > "$1"')
        self.assertIn("was restored", message)
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        kept = Path(re.search(r"kept at (\S+?\.after)", message).group(1))
        self.assertEqual(kept.read_bytes(), b"edited meanwhile")
        self.assertEqual(sorted(p.name for p in self.work.iterdir()), sorted([kept.name, "data.bin", "tool"]))

    def test_original_changed_then_replaced_is_kept_as_it_is(self):
        # Something was appended to it: the original bytes are still in there.
        message = self.hunt_error('printf more >> "$1"; rm "$1"; printf new > "$1"')
        self.assertIn("could NOT be restored", message)
        self.assertEqual(self.input.read_bytes(), b"new")
        damaged = Path(re.search(r"what is left of it is kept at (\S+?\.bak)", message).group(1))
        self.assertEqual(damaged.read_bytes(), ORIGINAL + b"more")

    def test_input_without_any_backup_is_reported(self):
        with mock.patch.object(autopilot.os, "link", side_effect=OSError(1, "Operation not permitted")):
            message = self.hunt_error('rm "$1"')
        self.assertIn("could NOT be restored", message)
        self.assertIn("no backup", message)

    def test_mode_change_alone_is_undone(self):
        self.input.chmod(0o644)
        with _ProtectedInputs([self.input], set()) as guard:
            self.input.chmod(0o600)
            self.assertEqual(guard.restore_all(), [self.input])
        self.assertEqual(self.input.stat().st_mode & 0o777, 0o644)


class SymlinkedInputTests(InputProtectionCase):
    def setUp(self):
        super().setUp()
        self.link = self.work / "link.bin"
        self.link.symlink_to("data.bin")

    def test_write_through_a_symlink_is_caught_and_undone(self):
        message = self.hunt_error('printf corrupted > "$1"', "link.bin")
        self.assertIn(f"modified pre-existing file `{self.input}`", message)
        self.assertIn("was restored", message)
        self.assertEqual(self.input.read_bytes(), ORIGINAL)
        self.assertEqual(os.readlink(self.link), "data.bin")

    def test_replaced_or_deleted_symlink_is_put_back(self):
        for body in ('rm "$1"', 'cp "$1" t; mv t "$1"', 'rm "$1"; mkdir "$1"', 'ln -sfn tool "$1"'):
            with self.subTest(body=body):
                message = self.hunt_error(body, "link.bin")
                self.assertIn("was restored", message)
                self.assertEqual(os.readlink(self.link), "data.bin")
                self.assertEqual(self.input.read_bytes(), ORIGINAL)

    def test_chain_of_symlinks_in_another_directory(self):
        far = self.root / "far"
        far.mkdir()
        real = far / "real.bin"
        real.write_bytes(ORIGINAL)
        (far / "hop").symlink_to("real.bin")
        (self.work / "chain").symlink_to(far / "hop")
        message = self.hunt_error('printf corrupted > "$1"', "chain")
        self.assertIn(str(real), message)
        self.assertEqual(real.read_bytes(), ORIGINAL)

    def test_target_is_never_listed_as_an_output(self):
        candidates, explicit, flagged = _candidate_output_paths(["./tool", "link.bin"], self.work, None)
        self.assertIn(self.input, candidates)
        self.assertEqual((explicit, flagged), (set(), set()))
        session = hunt_command([self.tool('cat "$1"'), "link.bin"], output=self.root / "session", cwd=self.work,
                               sample_seconds=1)["session"]
        self.assertEqual(session["clean_outputs"], [])
        self.assertEqual(self.input.read_bytes(), ORIGINAL)

    def test_output_through_a_dangling_symlink_is_tracked(self):
        (self.work / "out").symlink_to("made.bin")
        session = hunt_command([self.tool('cat "$1" > "$2"'), "data.bin", "out"], output=self.root / "session",
                               cwd=self.work, sample_seconds=1)["session"]
        self.assertEqual(session["clean_outputs"], [str(self.work / "made.bin")])
        self.assertEqual([p.name for p in sorted(self.work.iterdir())], ["data.bin", "link.bin", "out", "tool"])

    def test_devices_and_descriptors_are_not_followed(self):
        candidates, _, _ = _candidate_output_paths(["./tool", "/dev/stdin", "/dev/fd/0"], self.work, None)
        self.assertFalse([p for p in candidates if p.parts[1] != "dev"])


@unittest.skipUnless(shutil.which("git"), "needs git")
class SessionMessageTests(InputProtectionCase):
    """`iterate` and `confirm` report the same outcome as `hunt` for each kind of run."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(autopilot, "_MAX_PROTECTED_INPUT_COPY_BYTES", 4)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.source = self.repo / "tool.sh"
        for name in ("a.bin", "b.bin", "c.bin"):
            (self.work / name).write_bytes(ORIGINAL)

    def session(self, **kwargs):
        self.write_source("")
        shutil.copy(self.source, self.repo / "tool")
        return hunt_command([str(self.repo / "tool"), "a.bin"], output=self.root / "session", cwd=self.work,
                            repo=self.repo, build_cmd="cp tool.sh tool", sample_seconds=1, cases=["b.bin"], **kwargs)

    def write_source(self, extra: str):
        self.source.write_text(f'#!/bin/sh\ncat "$1"\n{extra}\n', encoding="utf-8")
        self.source.chmod(0o755)

    def corrupt(self, name: str) -> str:
        return f'if [ "$1" = {name} ]; then printf corrupted > "$1"; fi'

    def iterate(self, name: str):
        self.write_source(self.corrupt(name))
        return iterate_session(self.root / "session", hypothesis="t", rounds=2, control=False, simulate="never")

    def test_candidate_that_corrupts_a_large_input(self):
        self.session()
        for name in ("a.bin", "b.bin"):
            with self.subTest(run="iterate", input=name):
                row = self.iterate(name)
                self.assertEqual(row["verdict"], "PARITY_FAILED")
                self.assertIn("could NOT be restored", row["error"])
                self.assertNotIn("restored from", row["error"])
                (self.work / name).write_bytes(ORIGINAL)
        self.write_source(self.corrupt("a.bin") + "\n" + self.corrupt("c.bin"))
        shutil.copy(self.source, self.repo / "tool")
        report = confirm_session(self.root / "session", held_out=["c.bin"], rounds=1, control=False,
                                 use_current_binary=True, file_access_check=False)
        for error in (report["primary"]["error"], report["held_out"][0]["error"]):
            self.assertIn("could NOT be restored", error)
            self.assertNotIn("restored from", error)

    def test_older_session_whose_workload_writes_through_a_symlink(self):
        # Such a `hunt` ignored the file behind the link; now each run of the candidate is stopped for it.
        (self.work / "out").symlink_to("made.bin")
        self.write_source("")
        shutil.copy(self.source, self.repo / "tool")
        hunt_command([str(self.repo / "tool"), "a.bin", "out"], output=self.root / "session", cwd=self.work,
                     repo=self.repo, build_cmd="cp tool.sh tool", sample_seconds=1, cases=["b.bin out"])
        (self.work / "made.bin").write_bytes(b"left there by the hunt\n")
        path = self.root / "session" / "session.json"
        session = json.loads(path.read_text(encoding="utf-8"))
        self.write_source('cat "$1" > "$2"')

        def errors() -> list[str]:
            row = iterate_session(self.root / "session", hypothesis="t", rounds=2, control=False, simulate="never")
            report = confirm_session(self.root / "session", rounds=1, control=False, use_current_binary=True,
                                     file_access_check=False)
            return [row["error"], report["primary"]["error"], report["cases"]["error"]]

        for error in errors():
            self.assertIn("deleted or modified", error)
            self.assertNotIn("run `hunt` again", error)
        del session["explicit_outputs"]
        path.write_text(json.dumps(session), encoding="utf-8")
        for error in errors():
            self.assertIn("run `hunt` again", error)

    def test_baseline_that_corrupts_a_case_input(self):
        self.write_source(self.corrupt("b.bin"))
        with mock.patch.object(self, "write_source"):
            with self.assertRaisesRegex(ValueError, r"--case #1 .*modified pre-existing file .*could NOT be restored"):
                self.session()


if __name__ == "__main__":
    unittest.main()
