"""Owned HTTP lifecycle tests; the protocol fixture is not an inference engine."""
import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from metal_xray import engine_adapter as adapter
from test_capture import make_bundle

SERVER = r'''
import http.server, json, os, pathlib, shutil, socketserver, sys
port, fixture, mode = sys.argv[1:]
root = pathlib.Path(os.environ["METAL_XRAY_CAPTURE_DIR"]).parent
(root / "pid").write_text(str(os.getpid()))
class FastHTTPServer(http.server.HTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, bound_port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = bound_port
class Handler(http.server.BaseHTTPRequestHandler):
    warmed = False
    def log_message(self, fmt, *args):
        pass
    def reply(self, code, value):
        data = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.reply(200, {"data": [{"id": "fixture-model"}]})
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        armed = pathlib.Path(os.environ["METAL_XRAY_CAPTURE_ARM_FILE"]).exists()
        with (root / "calls.jsonl").open("a") as out:
            out.write(json.dumps({"armed": armed, "tokens": request["max_tokens"]}) + "\n")
        if not armed and not Handler.warmed:
            Handler.warmed = True
            self.reply(503, {"error": "loading"})
            return
        if armed and mode not in ("missing", "badusage", "httpfail"):
            shutil.copytree(fixture, os.environ["METAL_XRAY_CAPTURE_DIR"])
            target = pathlib.Path(os.environ["METAL_XRAY_CAPTURE_DIR"]) / "capture.json"
            bundle = json.loads(target.read_text())
            if mode != "unattributed":
                bundle["scope"]["request"] = {"id": "background" if mode == "wrongrequest" else request["metal_xray_request_id"],
                                               "attribution": "verified"}
                if mode in ("decodephase", "wrongphase"):
                    bundle["scope"]["request"]["phase"] = "decode" if mode == "decodephase" else "prefill"
            target.write_text(json.dumps(bundle))
        if armed and mode == "httpfail":
            self.reply(503, {"error": "request failed"})
            return
        self.reply(200, {"model": "fixture-model", "usage": {"prompt_tokens": 3,
            "completion_tokens": 0 if mode == "badusage" and armed else 1},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}]})
FastHTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()
'''


class EngineAdapterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fixture = self.root / "fixture"
        make_bundle(self.fixture)
        self.server = self.root / "server.py"
        self.server.write_text(SERVER)
        self.runtime = self.root / "runtime"
        self.runtime.write_bytes(b"protocol test only")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.manifest = {"version": 1, "engine": "mlx-serve", "backend": "mlx",
                         "launch": {"argv": [sys.executable, str(self.server), str(self.port), str(self.fixture), "ok"]},
                         "base_url": "http://127.0.0.1:" + str(self.port), "model": "fixture-model",
                         "request": {"model": "fixture-model", "messages": [{"role": "user", "content": "x"}], "max_tokens": 2},
                         "timeouts": {"ready": 15, "request": 5, "capture": 0.1}}
        self.path = self.root / "engine.json"

    def store(self):
        self.path.write_text(json.dumps(self.manifest))

    def run_capture(self, mode="ok"):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.manifest["base_url"] = "http://127.0.0.1:" + str(self.port)
        self.manifest["launch"]["argv"][2] = str(self.port)
        self.manifest["launch"]["argv"][-1] = mode
        self.store()
        output = self.root / mode
        with patch.object(adapter, "build_capture_tools", return_value={"runtime": self.runtime}):
            result = adapter.capture_engine(self.path, output)
        pid = int((output / "pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        return result, output

    def test_owned_request_waits_for_warmup_and_arms_only_capture(self):
        result, output = self.run_capture()
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["accepted_optimization"])
        calls = [json.loads(line) for line in (output / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(calls, [{"armed": False, "tokens": 1}, {"armed": False, "tokens": 1}, {"armed": True, "tokens": 2}])
        self.assertEqual(result["usage"]["completion_tokens"], 1)
        self.assertTrue((output / "capture" / "capture.json").is_file())
        warm = json.loads((output / "warmup-request.json").read_text())
        measured = json.loads((output / "request.json").read_text())
        self.assertNotEqual(warm["messages"], measured["messages"])
        self.assertNotIn("metal_xray_request_id", warm)
        self.assertEqual(result["attribution"]["id"], measured["metal_xray_request_id"])

    def test_mtpmlx_uses_owned_mlx_capture_transport(self):
        self.manifest["engine"] = "mtpmlx"
        result, output = self.run_capture()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["usage"]["completion_tokens"], 1)
        self.assertTrue((output / "capture" / "capture.json").is_file())

    def test_phase_selection_requires_actual_phase_attribution(self):
        self.manifest["capture"] = {"phase": "decode"}
        for mode, expected in (("decodephase", True), ("wrongphase", False), ("ok", False)):
            result, _ = self.run_capture(mode)
            with self.subTest(mode=mode):
                self.assertEqual(result["ok"], expected, result)
                if not expected:
                    self.assertIn("phase", result["error"])

    def test_measured_request_is_never_retried(self):
        result, output = self.run_capture("httpfail")
        self.assertFalse(result["ok"])
        self.assertIn("503", result["error"])
        retained = json.loads((output / "http-error.json").read_text())
        self.assertEqual(retained["status"], 503)
        self.assertEqual(json.loads(retained["body"]), {"error": "request failed"})
        calls = [json.loads(line) for line in (output / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(sum(row["armed"] for row in calls), 1)

    def test_zero_capture_and_invalid_terminal_usage_fail_with_evidence(self):
        for mode, error in (("missing", "no complete capture"), ("badusage", "completion tokens")):
            with self.subTest(mode=mode):
                result, output = self.run_capture(mode)
                self.assertFalse(result["ok"])
                self.assertIn(error, result["error"])
                self.assertTrue((output / "response.json").is_file())
                self.assertTrue((output / "stderr.log").is_file())

    def test_background_and_unattributed_captures_are_rejected(self):
        for mode in ("wrongrequest", "unattributed"):
            with self.subTest(mode=mode):
                result, _ = self.run_capture(mode)
                self.assertFalse(result["ok"])
                self.assertIn("ownership", result["error"])

    def test_child_path_is_resolved_relative_to_launch_directory(self):
        child = self.root / "venv" / "bin"
        child.mkdir(parents=True)
        (child / "selected-python").symlink_to(sys.executable)
        self.manifest["launch"].update(argv=["selected-python", str(self.server)],
                                       cwd=str(self.root), env={"PATH": "venv/bin"})
        self.store()
        _, command, _, _, _, _ = adapter._manifest(self.path)
        self.assertEqual(command[0], str(child.resolve() / "selected-python"))
        (child.parent / "pyvenv.cfg").write_text(
            "home = " + str(Path(sys.executable).parent) + "\ninclude-system-site-packages = true\n")
        result = subprocess.run([command[0], "-c", "import sys; print(sys.prefix)"],
                                capture_output=True, text=True, check=True, timeout=5)
        self.assertEqual(Path(result.stdout.strip()).resolve(), child.parent.resolve())

    def test_existing_listener_is_not_adopted_or_terminated(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", self.port))
            listener.listen()
            self.store()
            with self.assertRaisesRegex(ValueError, "occupied"):
                adapter.capture_engine(self.path, self.root / "occupied")
            self.assertEqual(listener.getsockname()[1], self.port)
            self.assertFalse((self.root / "occupied").exists())

    def test_foreign_listener_fails_ownership(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", self.port))
            listener.listen()
            class Child:
                pid = os.getpid() + 1000000
            self.assertFalse(adapter._owned_listener(adapter._endpoint(self.manifest["base_url"]), Child()))

    def test_listener_probe_timeout_is_a_clear_error(self):
        class Child:
            pid = os.getpid()
        with patch.object(adapter.subprocess, "run",
                          side_effect=subprocess.TimeoutExpired(["lsof"], 10)):
            with self.assertRaisesRegex(ValueError, "listener probe timed out"):
                adapter._owned_listener(adapter._endpoint(self.manifest["base_url"]), Child())

    def test_invalid_capabilities_and_manifest_types_fail_before_launch(self):
        original = copy.deepcopy(self.manifest)
        mutations = [lambda m: m.update(engine={}), lambda m: m.update(backend=[]),
                     lambda m: m.update(engine="omlx", backend="sushi-cooler"),
                     lambda m: m.update(base_url="http://example.com:1234"),
                     lambda m: m["launch"].update(cwd=[]),
                     lambda m: m["launch"].update(env={"METAL_XRAY_CAPTURE_DIR": "elsewhere"}),
                     lambda m: m["request"].update(stream=True),
                     lambda m: m["request"].update(n=True),
                     lambda m: m["timeouts"].update(ready=0)]
        for mutate in mutations:
            self.manifest = copy.deepcopy(original)
            mutate(self.manifest)
            self.store()
            with self.subTest(manifest=self.manifest), self.assertRaises(ValueError):
                adapter._manifest(self.path)

    def test_warmup_rejects_multiple_or_boolean_completion_count(self):
        for count in (2, True, "1", 0):
            self.manifest["warmup_request"] = dict(self.manifest["request"], n=count)
            self.store()
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "exactly one"):
                adapter._manifest(self.path)

    def test_port_probe_allows_closed_connections_but_not_live_listener(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            endpoint = adapter._endpoint("http://127.0.0.1:" + str(listener.getsockname()[1]))
            with self.assertRaises(ValueError):
                adapter._port_free(endpoint)
            with socket.create_connection(("127.0.0.1", endpoint.port)) as client:
                peer, _ = listener.accept()
                peer.close()
                self.assertEqual(client.recv(1), b"")
        adapter._port_free(endpoint)

    def test_trickling_headers_and_body_obey_absolute_deadline(self):
        for headers_only in (False, True):
            with self.subTest(headers_only=headers_only), socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen()
                listener.settimeout(1)
                endpoint = adapter._endpoint("http://127.0.0.1:" + str(listener.getsockname()[1]))
                stopped = threading.Event()

                def serve():
                    with listener.accept()[0] as peer:
                        peer.recv(8192)
                        prefix = b"HTTP/1.1 200 OK\r\n"
                        if not headers_only:
                            prefix += b"Content-Length: 10000\r\n\r\n"
                        peer.sendall(prefix)
                        while not stopped.wait(0.01):
                            try:
                                peer.sendall(b"x")
                            except OSError:
                                break

                thread = threading.Thread(target=serve, daemon=True)
                thread.start()
                start = time.monotonic()
                try:
                    with self.assertRaises(TimeoutError):
                        adapter._http(endpoint, "GET", "/models", None, 0.08)
                    self.assertLess(time.monotonic() - start, 0.5)
                finally:
                    stopped.set()
                    thread.join(1)
                self.assertFalse(thread.is_alive())

    def test_timeout_and_interrupt_reap_owned_process(self):
        for interrupted in (False, True):
            output = self.root / ("interrupt" if interrupted else "timeout")
            output.mkdir()
            process = None
            expected = KeyboardInterrupt if interrupted else TimeoutError
            with self.assertRaises(expected):
                with adapter.owned_process([sys.executable, "-c", "import time; time.sleep(30)"], None, os.environ.copy(), output) as process:
                    if interrupted:
                        raise KeyboardInterrupt()
                    adapter.wait_process(process, 0.05)
            assert process is not None
            self.assertIsNotNone(process.poll())
            with self.assertRaises(ProcessLookupError):
                os.kill(process.pid, 0)


if __name__ == "__main__":
    unittest.main()
