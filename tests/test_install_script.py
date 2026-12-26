"""install.sh, run in a temporary HOME with stubbed commands: no network, nothing outside that HOME."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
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


if __name__ == "__main__":
    unittest.main()
