"""install.sh, run in a temporary HOME with stubbed commands: no network, nothing outside that HOME."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "install.sh"


class StdlibDownloaderTests(unittest.TestCase):
    """The built-in Hugging Face fetcher, used when neither `hf` nor a venv is available."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.requests: dict[str, list[tuple[str, str | None]]] = {"hub": [], "cdn": []}
        self.cdn = self.serve("cdn", {"/blob": b"weights"})
        self.hub = self.serve("hub", {
            "/api/models/o/r": json.dumps({"siblings": [{"rfilename": "far.bin"}, {"rfilename": "near.json"}]}).encode(),
            "/o/r/resolve/main/far.bin": f"{self.cdn}/blob",
            "/o/r/resolve/main/near.json": "/api/resolve-cache/near.json",
            "/api/resolve-cache/near.json": b"{}",
        })

    def serve(self, name: str, pages: dict[str, bytes | str]) -> str:
        """Serve `pages`; a str is the Location of a redirect."""
        log = self.requests[name]

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                log.append((self.path, self.headers.get("Authorization")))
                page = pages[self.path]
                self.send_response(200 if isinstance(page, bytes) else 302)
                if isinstance(page, str):
                    self.send_header("Location", page)
                body = page if isinstance(page, bytes) else b""
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_token_goes_to_the_hub_only(self):
        source = re.search(r"<<'PY'\n(.*?)\nPY\n", SCRIPT.read_text(encoding="utf-8"), re.S).group(1)
        self.assertIn("https://huggingface.co", source)
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        env.update(HF_TOKEN="hf_test", HOME=str(self.root))
        run = subprocess.run([sys.executable, "-", "o/r", str(self.root / "out")], text=True, capture_output=True,
                             input=source.replace("https://huggingface.co", self.hub), env=env, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual((self.root / "out" / "far.bin").read_bytes(), b"weights")
        self.assertEqual((self.root / "out" / "near.json").read_bytes(), b"{}")
        self.assertEqual(self.requests["cdn"], [("/blob", None)])
        # The Hub redirects small files to itself; a private repository needs the token there too.
        self.assertEqual({auth for _, auth in self.requests["hub"]}, {"Bearer hf_test"})
        self.assertEqual(len(self.requests["hub"]), 4)


class InstallCase(unittest.TestCase):
    """Runs the whole script; `git`, `curl` and every downloader are stand-ins that log their calls."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()
        self.log = self.root / "calls.log"
        self.log.write_text("")
        # What a clone or a download delivers.
        self.payload = self.root / "payload" / "metal-xray-main"
        for name in ("metal-xray", "cpu-xray"):
            script = self.payload / "skills" / name / "scripts" / name
            script.parent.mkdir(parents=True)
            script.write_text(f'#!/bin/sh\necho "{name} $*" >> "{self.log}"\n')
            script.chmod(0o755)
        (self.payload / "VERSION").write_text("new")
        subprocess.run(["tar", "-czf", str(self.root / "main.tar.gz"), "-C", str(self.payload.parent),
                        self.payload.name], check=True)
        # Only the basic tools the script needs, so that a real git, curl, hf or brew is never found.
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for tool in ("bash", "sh", "dirname", "basename", "mkdir", "mv", "ln", "ls", "tar", "gzip", "uname",
                     "mktemp", "cat", "cp", "chmod", "tr", "rmdir", "date"):
            (self.bin / tool).symlink_to(self.system(tool))
        self.stub("rm", f"""
for arg in "$@"; do case "$arg" in
  *..*) echo "rm outside the test: $arg" >&2; exit 99 ;;
  -*|"{self.root}"/*) ;;
  *) echo "rm outside the test: $arg" >&2; exit 99 ;;
esac; done
exec {self.system("rm")} "$@"
""")
        self.stub("curl", f'[ -z "$CURL_FAILS" ] || exit 22; cat "{self.root}/main.tar.gz"')
        self.stub("git", f"""
if [ "$1" = -C ]; then [ -z "$GIT_FAILS" ] || exit 1; cp -R "{self.payload}/." "$2/"; exit 0; fi
[ -z "$GIT_FAILS" ] || exit 128
for target in "$@"; do :; done
[ -z "$(ls -A "$target" 2>/dev/null)" ] || exit 128
mkdir -p "$target/.git" && cp -R "{self.payload}/." "$target/"
""")
        self.dir = self.home / ".local" / "share" / "metal-xray"

    @staticmethod
    def system(tool: str) -> str:
        return shutil.which(tool, path=os.defpath) or tool

    def stub(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text(f'#!/bin/sh\necho "{name} $*" >> "{self.log}"\n{body}\n')
        path.chmod(0o755)

    def no_git(self) -> None:
        (self.bin / "git").unlink()

    def install(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(self.bin / "bash"), str(SCRIPT), *args], cwd=self.root, text=True,
                              capture_output=True, timeout=60, stdin=subprocess.DEVNULL,
                              env={"HOME": str(self.home), "PATH": str(self.bin), **env})

    def old_install(self, where: Path | None = None) -> Path:
        """An earlier tarball install, with a file the user added."""
        where = where or self.dir
        script = where / "skills" / "metal-xray" / "scripts" / "metal-xray"
        script.parent.mkdir(parents=True)
        script.write_text("#!/bin/sh\n")
        script.chmod(0o755)
        (where / "VERSION").write_text("old")
        (where / "notes.txt").write_text("mine")
        return where

    def tree(self) -> list[str]:
        return sorted(str(p.relative_to(self.home)) for p in self.home.rglob("*"))

    def assert_installed(self, run: subprocess.CompletedProcess, where: Path | None = None) -> None:
        where = where or self.dir
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual((where / "VERSION").read_text().strip(), "new")
        self.assertEqual((self.home / ".local/bin/cpu-xray").resolve(),
                         (where / "skills/cpu-xray/scripts/cpu-xray").resolve())
        self.assertEqual([p.name for p in where.parent.iterdir() if "install" in p.name], [])


class InstallDirectoryTests(InstallCase):
    def test_fresh_install_with_and_without_git(self):
        self.assert_installed(self.install())
        shutil.rmtree(self.home)
        self.home.mkdir()
        self.no_git()
        self.assert_installed(self.install())

    def test_foreign_directory_is_never_deleted(self):
        foreign = self.root / "projects"
        for git in (True, False):
            for marker in (None, "file", "dir"):  # plain directory, worktree or submodule, another repository
                with self.subTest(git=git, marker=marker):
                    shutil.rmtree(foreign, ignore_errors=True)
                    foreign.mkdir()
                    (foreign / "thesis.txt").write_text("mine")
                    if marker == "file":
                        (foreign / ".git").write_text("gitdir: elsewhere\n")
                    elif marker == "dir":
                        (foreign / ".git").mkdir()
                    run = self.install(METAL_XRAY_HOME=str(foreign))
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(str(foreign), run.stderr)
                    self.assertEqual((foreign / "thesis.txt").read_text(), "mine")
                    self.assertEqual(self.tree(), [])
            if git:
                self.no_git()
        self.assertNotIn("git -C", self.log.read_text())

    def test_file_or_dangling_link_in_the_way_is_refused(self):
        target = self.root / "target"
        target.write_text("mine")
        self.assertNotEqual(self.install(METAL_XRAY_HOME=str(target)).returncode, 0)
        self.assertEqual(target.read_text(), "mine")
        link = self.root / "link"
        link.symlink_to("nowhere")
        self.assertNotEqual(self.install(METAL_XRAY_HOME=str(link)).returncode, 0)
        self.assertTrue(link.is_symlink())

    def test_empty_directory_is_used(self):
        self.dir.mkdir(parents=True)
        self.assert_installed(self.install())

    def test_failed_download_keeps_the_working_install(self):
        self.old_install()
        self.assertNotEqual(self.install(GIT_FAILS="1").returncode, 0)
        self.no_git()
        self.assertNotEqual(self.install(CURL_FAILS="1").returncode, 0)
        self.assertEqual((self.dir / "VERSION").read_text(), "old")
        self.assertEqual((self.dir / "notes.txt").read_text(), "mine")
        self.assertEqual([p.name for p in self.dir.parent.iterdir()], ["metal-xray"])

    def test_incomplete_download_is_not_installed(self):
        self.old_install()
        shutil.rmtree(self.payload / "skills" / "cpu-xray")
        self.assertNotEqual(self.install().returncode, 0)
        self.assertEqual((self.dir / "VERSION").read_text(), "old")

    def test_replaced_tarball_install_is_kept_aside(self):
        for git in (True, False):
            with self.subTest(git=git):
                shutil.rmtree(self.home)
                self.old_install()
                if not git:
                    self.no_git()
                run = self.install()
                self.assert_installed(run)
                self.assertFalse((self.dir / "notes.txt").exists())
                kept = Path(re.search(r"previous install.*?(/\S+)", run.stdout).group(1))
                self.assertEqual((kept / "notes.txt").read_text(), "mine")

    def test_failed_swap_puts_the_old_install_back(self):
        self.old_install()
        count = self.root / "count"
        (self.bin / "mv").unlink()
        self.stub("mv", f'echo x >> "{count}"; [ "$(cat "{count}" | tr -d "\\n")" != xx ] || exit 1; {self.system("mv")} "$@"')
        self.assertNotEqual(self.install().returncode, 0)
        self.assertEqual((self.dir / "VERSION").read_text(), "old")
        self.assertEqual([p.name for p in self.dir.parent.iterdir()], ["metal-xray"])

    def test_relative_target_with_spaces_and_a_slash(self):
        self.assert_installed(self.install(METAL_XRAY_HOME="my tools/xray/"), self.root / "my tools" / "xray")

    def test_commands_linked_inside_the_target(self):
        local = self.home / ".local"  # holds the default ~/.local/bin
        self.assert_installed(self.install(METAL_XRAY_HOME=str(local)), local)
        shutil.rmtree(self.home)
        self.old_install()
        run = self.install(XRAY_BIN_DIR=str(self.dir / "bin"))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue((self.dir / "bin" / "cpu-xray").is_file())

    def test_target_that_appears_during_the_download_is_left_alone(self):
        self.stub("git", f"""
mkdir -p "{self.dir}" && echo mine > "{self.dir}/notes.txt"
for target in "$@"; do :; done
mkdir -p "$target" && cp -R "{self.payload}/." "$target/"
""")
        run = self.install()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("appeared", run.stderr)
        self.assertEqual([p.name for p in self.dir.iterdir()], ["notes.txt"])
        self.assertEqual([p.name for p in self.dir.parent.iterdir()], ["metal-xray"])

    def test_interrupted_download_leaves_nothing_behind(self):
        self.old_install()
        self.stub("git", 'for target in "$@"; do :; done; mkdir -p "$target"; kill -TERM "$PPID"; sleep 0.2')
        self.assertNotEqual(self.install().returncode, 0)
        self.assertEqual((self.dir / "VERSION").read_text(), "old")
        self.assertEqual([p.name for p in self.dir.parent.iterdir()], ["metal-xray"])

    def test_checkout_is_updated_in_place(self):
        for kind in ("dir", "file"):  # a clone; a git worktree
            with self.subTest(git=kind):
                shutil.rmtree(self.home)
                self.old_install()
                (self.dir / ".git").mkdir() if kind == "dir" else (self.dir / ".git").write_text("gitdir: x\n")
                self.assertEqual(self.install().returncode, 0)
                self.assertEqual((self.dir / "VERSION").read_text().strip(), "new")
                self.assertEqual((self.dir / "notes.txt").read_text(), "mine")

    def test_checkout_without_git_is_left_alone(self):
        self.old_install()
        (self.dir / ".git").mkdir()
        self.no_git()
        run = self.install()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("git", run.stderr)
        self.assertEqual((self.dir / "notes.txt").read_text(), "mine")

    def test_install_directory_behind_a_symlink(self):
        real = self.old_install(self.root / "disk" / "xray")
        self.dir.parent.mkdir(parents=True)
        self.dir.symlink_to(real)
        self.assertEqual(self.install().returncode, 0)
        self.assertTrue(self.dir.is_symlink())
        self.assertEqual((real / "VERSION").read_text().strip(), "new")


class DryRunTests(InstallCase):
    def assert_nothing_happened(self, before: list[str]) -> None:
        self.assertEqual(self.tree(), before)
        self.assertEqual(self.log.read_text(), "")  # no git, curl, download or installed CLI ran

    def test_dry_run_only_prints(self):
        for args in ((), ("--with-mistral",), ("--with-deepseek",), ("--with-inkling",)):
            with self.subTest(args=args):
                run = self.install("--dry-run", *args)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("[dry-run] git clone --depth 1 --quiet https://github.com/", run.stdout)
                self.assertIn(str(self.dir), run.stdout)
                self.assertEqual("hf download" in run.stdout, bool(args))
                self.assert_nothing_happened([])

    def test_dry_run_over_each_kind_of_target(self):
        self.old_install()
        before = self.tree()
        self.assertIn("moved aside", self.install("--dry-run").stdout)
        self.assert_nothing_happened(before)
        (self.dir / ".git").mkdir()
        before = self.tree()
        self.assertIn("pull --ff-only", self.install("--dry-run").stdout)
        self.assert_nothing_happened(before)
        run = self.install("--dry-run", METAL_XRAY_HOME=str(self.home))
        self.assertNotEqual(run.returncode, 0)  # what the real run would say
        self.assertIn("does not hold metal-xray", run.stderr)
        self.assert_nothing_happened(before)

    def test_dry_run_without_git(self):
        self.no_git()
        self.assertIn("[dry-run] curl -fsSL https://codeload.github.com/", self.install("--dry-run").stdout)
        self.assert_nothing_happened([])


if __name__ == "__main__":
    unittest.main()
