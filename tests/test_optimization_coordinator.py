"""Isolated coordinator regressions: no model weights, compiler, or GPU required."""
import copy
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from metal_xray import optimization_coordinator as coordinator


def alarm_is_set(patience=2.0):
    """The byte watchdog is a one-shot alarm that its handler sets again; read in between, it is 0.

    macOS reads 0 from the moment the alarm is due until the signal arrives, which takes a while on a busy machine.
    """
    give_up = time.monotonic() + patience
    while signal.getitimer(signal.ITIMER_REAL)[0] <= 0:
        if time.monotonic() > give_up:
            return False
        time.sleep(0.001)
    return True


class OptimizationCoordinatorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = ("kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
                       "    float x = out[i];\n    out[i] = x * 2.0f;\n}\n")
        source_path = self.root / "baseline.metal"
        source_path.write_text(self.source)
        train = self.root / "train.json"
        train.write_text(json.dumps(self.capture_identity("training")))
        held = self.root / "held.json"
        held.write_text(json.dumps(self.capture_identity("secret-held-out")))
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            (tokenizer / name).write_text("{}")
        (tokenizer / "chat_template.jinja").write_text("{{ messages }}")
        self.manifest = {
            "version": 2, "iterations": 2, "candidates_per_iteration": 2,
            "context": "M2 Max captured scale entrypoint; not a proven whole-engine hotspot.",
            "proposer": {"base_url": "http://127.0.0.1:32127/v1", "model": "local-inkling", "concurrency": 2,
                         "tokenizer": str(tokenizer),
                         "launch": {"argv": [sys.executable, "-c", "import time; time.sleep(20)"],
                                    "cwd": str(self.root), "environment": {}},
                         "request": {}},
            "target": {"source": self.ref(source_path)},
            "scope": {"spans": [{"start": self.source.index("{") + 1, "end": self.source.rindex("}")}],
                      "max_source_bytes": 65536},
            "cases": [{"id": "train", "capture": self.ref(train), "pipeline": "scale"}],
            "held_out_cases": [{"id": "secret-held-out", "capture": self.ref(held), "pipeline": "scale"}],
            "budgets": {"generation_seconds": 10, "iteration_seconds": 20, "total_seconds": 60,
                        "generation_bytes": 4 * 1024**2, "iteration_bytes": 8 * 1024**2, "total_bytes": 32 * 1024**2},
            "search": {"screen_rounds": 2, "confirm_rounds": 5},
        }
        self.path = self.root / "manifest.json"
        self.output = self.root / "result"
        self.alive = False
        self.events = []
        self.requests = []
        self.searches = []
        self.active = 0
        self.peak = 0
        self.request_lock = threading.Lock()
        self.response_override = None
        self.result_override = None
        self.token_counts = []

        def count_tokens(messages, *, reasoning_effort="low", continue_final_message=False):
            count = 32 + sum(4 + len(message["content"].split()) for message in messages)
            self.token_counts.append((copy.deepcopy(messages), reasoning_effort, continue_final_message, count))
            return count

        self.count_tokens = count_tokens
        tokenizer_patch = patch.object(coordinator, "_token_counter", return_value=count_tokens)
        tokenizer_patch.start()
        self.addCleanup(tokenizer_patch.stop)
        self.network_delay = 0
        self.host_state = lambda: {"thermal": "nominal", "low_power": False}
        host = patch.object(coordinator.engine_benchmark, "host_state", side_effect=lambda: self.host_state())
        host.start()
        self.addCleanup(host.stop)
        outer = self

        class Server:
            def __init__(self, proposer, directory):
                self.endpoint = coordinator.adapter._endpoint(proposer["base_url"])
                self.directory = directory
                self.process = None
                self.stopped = False
                self.timings = {}

            def __enter__(self):
                self.process = SimpleNamespace(pid=123456)
                outer.alive = True
                outer.events.append("start")
                return self

            def ready(self, deadline, maximum):
                outer.events.append("model-ready")

            def __exit__(self, *args):
                outer.alive = False
                self.stopped = True
                outer.events.append("stopped")

        self.server = Server

    @staticmethod
    def ref(path):
        return {"path": str(path), "sha256": coordinator.provenance._sha256(path)}

    @staticmethod
    def capture_identity(label):
        return {"buffers": [{"id": "x", "size_bytes": 4, "initial": {"sha256": coordinator._sha(label.encode())}}],
                "pipelines": [{"id": "scale", "function": "scale", "constants": []}],
                "steps": [{"pipeline": "scale", "bindings": [{"index": 0, "buffer": "x", "offset": 0}],
                           "kind": "threads", "grid": [1, 1, 1], "threads": [1, 1, 1], "threadgroup_memory": []}]}

    def save_manifest(self):
        self.path.write_text(json.dumps(self.manifest))

    def response(self, endpoint, method, suffix, body, deadline, maximum, destination=None):
        self.assertTrue(self.alive, "generation requires the owned server")
        match = re.search(r"r(\d+)-c(\d+)", Path(destination).name)
        self.assertIsNotNone(match)
        prompt = {"iteration": int(match[1]), "proposal": int(match[2]),
                  "messages": copy.deepcopy(body["messages"]), "body": copy.deepcopy(body),
                  "rescue": "-rescue" in Path(destination).name}
        with self.request_lock:
            self.requests.append(prompt)
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.network_delay:
                time.sleep(self.network_delay)
            index = prompt["iteration"] * self.manifest["candidates_per_iteration"] + prompt["proposal"]
            function = self.source.replace("x * 2.0f", f"(x + x) + {index}.0f * 0.0f")
            result = {"model": "local-inkling", "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                      "choices": [{"finish_reason": "stop", "message": {"content": "```metal\n" + function + "\n```"}}]}
            if self.response_override:
                result = self.response_override(prompt, result)
            if destination:
                destination.write_text(json.dumps(result))
            return result
        finally:
            with self.request_lock:
                self.active -= 1

    def search(self, manifest_path, output):
        self.assertFalse(self.alive, "GPU search must follow proven owned-server exit")
        request = json.loads(Path(manifest_path).read_text())
        self.searches.append(request)
        self.events.append("search:" + request["cases"][0]["id"])
        ranking = [{"id": spec["id"], "screening_speedup": 1.1 + index / 100}
                   for index, spec in enumerate(request["candidates"])]
        ranking.sort(key=lambda row: (-row["screening_speedup"], row["id"]))
        result = {"version": 1, "kind": "capture_candidate_search", "ok": True,
                  "publication_complete": True, "database_authority": "evidence_only",
                  "screen_only": request.get("screen_only", False),
                  "confirmed_kernel_candidate": None if request.get("screen_only") else ranking[0]["id"],
                  "accepted_optimization": False,
                  "ranking": ranking, "resources": {"preparation_seconds": 0.01, "native_batches": 1},
                  "candidates": [{"id": spec["id"], "ok": True, "errors": [], "control_only": False,
                                  "artifact_sha256": spec["source"]["sha256"],
                                  "cases": [{"case_id": case["id"], "ok": True, "screening_speedup": ranking[0]["screening_speedup"]}
                                            for case in request["cases"]]}
                                 for spec in request["candidates"]]}
        if self.result_override:
            result = self.result_override(request, result)
        Path(output).mkdir()
        (Path(output) / "search.json").write_text(json.dumps(result))
        return result

    def run_coordinator(self, resume=False, on_progress=None):
        if not resume:
            self.save_manifest()
        with ExitStack() as stack:
            stack.enter_context(patch.object(coordinator, "_OwnedServer", self.server))
            stack.enter_context(patch.object(coordinator, "_http", side_effect=self.response))
            stack.enter_context(patch.object(coordinator.capture_search, "run_capture_search", side_effect=self.search))
            return coordinator.run_optimization(self.path, self.output, resume=resume,
                                                on_progress=on_progress)

    def test_watchdog_slow_storage_check_cannot_reenter_signal_handler(self):
        budget = coordinator._Budget(self.root, self.manifest["budgets"])
        original = budget.check
        active = 0
        calls = 0

        def slow_check(*args, **kwargs):
            nonlocal active, calls
            if active:
                raise RuntimeError("watchdog re-entered a storage check")
            active += 1
            calls += 1
            try:
                original(*args, **kwargs)
                time.sleep(0.08)
            finally:
                active -= 1

        previous = signal.getsignal(signal.SIGALRM)
        with patch.object(budget, "check", side_effect=slow_check):
            with budget.guard(self.root, time.monotonic() + 2, self.manifest["budgets"]["iteration_bytes"]):
                time.sleep(0.3)
        self.assertGreaterEqual(calls, 3)
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))

    def test_alarm_is_set_waits_for_a_late_signal_but_not_for_a_dead_watchdog(self):
        due = time.monotonic() + 0.05
        with patch.object(signal, "getitimer", side_effect=lambda _: (float(time.monotonic() > due), 0.0)):
            self.assertTrue(alarm_is_set())
        self.assertFalse(alarm_is_set(patience=0.1))

    def test_guard_for_timed_work_interrupts_once_at_the_deadline(self):
        budget = coordinator._Budget(self.root, self.manifest["budgets"])
        maximum = self.manifest["budgets"]["iteration_bytes"]
        previous = signal.getsignal(signal.SIGALRM)
        started = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "time budget exhausted"):
            with budget.guard(self.root, started + 0.3, maximum, timed_work=True):
                time.sleep(5)
        self.assertGreaterEqual(time.monotonic() - started, 0.3)
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "phase byte budget exhausted"):
            with budget.guard(self.root, time.monotonic() + 5, maximum, timed_work=True):
                (self.root / "large").write_bytes(b"x" * maximum)

    def test_output_tree_is_not_scanned_while_served_requests_are_timed(self):
        _, comparisons, response, build, served, _ = self.finalization_fixture()
        response.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER",
                        evidence_kind="owned_uninstrumented_http")
        size = coordinator._size
        phase = None
        scans = {"build": 0, "served": 0}

        def counted(root):
            if phase:
                scans[phase] += 1
            return size(root)

        def during(name, work):
            def run(path, output):
                nonlocal phase
                phase = name
                try:
                    time.sleep(0.3)
                    self.assertTrue(alarm_is_set())
                    return work(path, output)
                finally:
                    phase = None
            return run

        with patch.object(coordinator, "_size", side_effect=counted), \
                patch.object(coordinator.engine_build, "run_recipe", side_effect=during("build", build)), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=during("served", served)):
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(len(comparisons), 1)
        self.assertGreater(scans["build"], 0)  # builds stay under the byte watchdog
        self.assertEqual(scans["served"], 0)

    def test_progress_follows_published_receipts_and_resume_does_not_remeasure(self):
        events = []

        def observe(event):
            if event["event"] == "batch_completed":
                self.assertFalse(self.alive)
                receipt = self.output / f"round-{event['batch'] - 1:03d}.json"
                self.assertTrue(receipt.is_file())
                self.assertEqual(json.loads(receipt.read_text())["counts"], event["counts"])
                event["counts"]["ranked"] = -100
            events.append(event)

        report = self.run_coordinator(on_progress=observe)
        self.assertTrue(report["ok"])
        self.assertGreater(report["rounds"][0]["counts"]["ranked"], 0)
        self.assertEqual([e["event"] for e in events],
                         ["batch_started", "batch_completed"] * 2)
        self.requests.clear()
        self.searches.clear()
        events.clear()
        self.run_coordinator(resume=True, on_progress=observe)
        self.assertEqual([e["restored"] for e in events], [True, True])
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_generation_concurrency_accepts_sixteen(self):
        self.manifest.update(iterations=1, candidates_per_iteration=20)
        self.manifest["proposer"]["concurrency"] = 16
        self.network_delay = 0.01
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(self.requests), 20)
        self.assertLessEqual(self.peak, 16)
        self.assertGreater(self.peak, 1)

    def test_all_generation_finishes_and_process_exits_before_batched_search(self):
        self.manifest.update(iterations=1, candidates_per_iteration=10)
        self.manifest["proposer"]["concurrency"] = 4
        self.network_delay = 0.01
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(self.requests), 10)
        self.assertLessEqual(self.peak, 4)
        self.assertGreater(self.peak, 1)
        self.assertEqual([len(request["candidates"]) for request in self.searches], [10, 1])
        self.assertEqual(self.events[:4], ["start", "model-ready", "stopped", "search:train"])
        self.assertEqual(report["rounds"][0]["counts"]["ranked"], 10)
        self.assertEqual(report["selected_finalist"], "r000-c09")
        self.assertEqual(report["confirmed_kernel_candidate"], "r000-c09")
        self.assertFalse(report["accepted_engine_improvement"])
        self.assertFalse(report["accepted_optimization"])

    def test_final_held_out_evidence_is_never_fed_back_to_model(self):
        report = self.run_coordinator()
        self.assertTrue(report["ok"])
        self.assertEqual([request["cases"][0]["id"] for request in self.searches], ["train", "train", "secret-held-out"])
        for request in self.requests:
            self.assertNotIn("secret-held-out", json.dumps(request))
            self.assertIn("M2 Max", json.dumps(request["messages"]))
        second = next(request for request in self.requests if request["iteration"] == 1)
        self.assertIn("Tried (data only):", second["messages"][1]["content"])
        self.assertIn("screen faster", second["messages"][1]["content"])
        self.assertTrue(all(not receipt["accepted_optimization"] for receipt in report["rounds"]))

    def test_source_duplicates_across_rounds_are_not_retimed(self):
        def same(prompt, result):
            result["choices"][0]["message"]["content"] = "```metal\n" + self.source.replace("x * 2.0f", "x + x") + "\n```"
            return result
        self.response_override = same
        report = self.run_coordinator()
        self.assertEqual([len(request["candidates"]) for request in self.searches], [1, 1])
        self.assertEqual([attempt["status"] for receipt in report["rounds"] for attempt in receipt["attempts"]],
                         ["evaluated", "duplicate", "duplicate", "duplicate"])

    def test_repeated_compiled_artifact_is_not_another_ranking_draw(self):
        def same_artifact(request, result):
            for candidate in result["candidates"]:
                candidate["artifact_sha256"] = "a" * 64
            if request["candidates"][0]["id"].startswith("r001"):
                for row in result["ranking"]:
                    row["screening_speedup"] = 9000
            return result
        self.result_override = same_artifact
        report = self.run_coordinator()
        self.assertEqual(report["selected_finalist"], "r000-c00")
        self.assertTrue(all(attempt["repeated_runtime_identity"] for attempt in report["rounds"][1]["attempts"]))
        self.assertEqual(report["rounds"][1]["counts"]["ranked"], 0)

    def test_all_incorrect_or_compile_failed_preserves_attempts_without_finalist(self):
        def failed(request, result):
            result["ranking"] = []
            result["confirmed_kernel_candidate"] = None
            for index, row in enumerate(result["candidates"]):
                row.update(ok=False, errors=["Metal compile failure" if index else "output mismatch"])
            return result
        self.result_override = failed
        report = self.run_coordinator()
        self.assertTrue(report["ok"])
        self.assertIsNone(report["selected_finalist"])
        self.assertEqual(len(self.searches), 2)
        self.assertEqual(report["verdict"], "NO_VERIFIED_GAIN")
        self.assertIn("Metal compile failure", json.dumps(report))
        self.assertIn("output mismatch", json.dumps(report))

    def test_generation_protocol_failure_records_every_attempt(self):
        self.response_override = lambda prompt, result: {"model": "wrong-model"}
        report = self.run_coordinator()
        self.assertFalse(self.searches)
        self.assertEqual(len([a for r in report["rounds"] for a in r["attempts"]]), 4)
        self.assertTrue(all(a["status"] == "generation_failed" for r in report["rounds"] for a in r["attempts"]))
        self.assertTrue(all(r["generation"]["owned_process_exited"] for r in report["rounds"]))

    def test_nonauthoritative_exploration_cannot_promote(self):
        def archived(request, result):
            result["publication_complete"] = False
            result["accepted_optimization"] = True
            return result
        self.result_override = archived
        report = self.run_coordinator()
        self.assertIsNone(report["selected_finalist"])
        self.assertFalse(report["accepted_optimization"])
        self.assertEqual(len(self.searches), 2)

    def test_exploration_confirmation_does_not_override_failed_held_out(self):
        def failed_held_out(request, result):
            if request["cases"][0]["id"] == "secret-held-out":
                result.update(ok=False, confirmed_kernel_candidate=None)
            return result
        self.result_override = failed_held_out
        report = self.run_coordinator()
        self.assertIsNotNone(report["selected_finalist"])
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertFalse(report["accepted_engine_improvement"])

    def test_terminal_resume_has_no_model_or_gpu_calls(self):
        original = self.run_coordinator()
        self.requests.clear()
        self.searches.clear()
        resumed = self.run_coordinator(resume=True)
        self.assertEqual(original, resumed)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_completed_round_resume_does_not_repeat_generation_or_search(self):
        self.save_manifest()
        original_atomic = coordinator._atomic

        def interrupt(path, value):
            original_atomic(path, value)
            if path.name == "round-000.json":
                raise KeyboardInterrupt()

        with patch.object(coordinator, "_atomic", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_coordinator()
        self.requests.clear()
        self.searches.clear()
        report = self.run_coordinator(resume=True)
        self.assertEqual(len(report["rounds"]), 2)
        self.assertEqual({request["iteration"] for request in self.requests}, {1})
        self.assertEqual(len(self.searches), 2)  # remaining training round plus final held-out

    def test_resume_charges_preflight_inventory_and_receipt_publication_not_downtime(self):
        self.manifest["budgets"]["total_seconds"] = 30
        now = [100.0]
        clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda seconds: None)
        original_load, original_inventory, original_atomic = coordinator._load, coordinator._inventory, coordinator._atomic

        loads = iter((12, 7))

        def load(*args, **kwargs):
            result = original_load(*args, **kwargs)
            now[0] += next(loads)
            return result

        def inventory(path, **kwargs):
            result = original_inventory(path, **kwargs)
            if path.name == "round-000":
                now[0] += 3
            return result

        def publish(path, value):
            original_atomic(path, value)
            if path.name == "round-000.json":
                now[0] += 7
                raise KeyboardInterrupt()
            if path.name == "optimization.json":
                now[0] += 5

        with patch.object(coordinator, "time", clock), patch.object(coordinator, "_load", side_effect=load), \
                patch.object(coordinator, "_atomic", side_effect=publish), \
                patch.object(coordinator, "_inventory", side_effect=inventory):
            with self.assertRaises(KeyboardInterrupt):
                self.run_coordinator()
            first = json.loads((self.output / "elapsed-000.json").read_text())
            self.assertEqual(first["elapsed_seconds"], 22)
            self.assertEqual(first["completed_rounds"], 1)
            now[0] += 10000  # Suspended wall time must not consume active budget.
            self.requests.clear()
            self.searches.clear()
            report = self.run_coordinator(resume=True)
        self.assertFalse(report["ok"])
        self.assertIn("time budget exhausted", json.dumps(report))
        self.assertEqual(report["elapsed_seconds"], 32)
        self.assertEqual(len(report["rounds"]), 1)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)
        last = json.loads((self.output / "elapsed-001.json").read_text())
        self.assertEqual(last["elapsed_seconds"], 37)  # Includes terminal publication.

    def test_partial_resume_refuses_missing_or_unfinished_elapsed_accounting(self):
        original_atomic = coordinator._atomic
        for unfinished in (False, True):
            with self.subTest(unfinished=unfinished):
                self.output = self.root / ("unfinished-accounting" if unfinished else "legacy-partial")

                def publish(path, value):
                    if unfinished and path.name == "elapsed-000.json":
                        raise OSError("checkpoint interrupted")
                    original_atomic(path, value)
                    if path.name == "round-000.json":
                        raise KeyboardInterrupt()

                with patch.object(coordinator, "_atomic", side_effect=publish):
                    with self.assertRaises(OSError if unfinished else KeyboardInterrupt):
                        self.run_coordinator()
                if not unfinished:
                    (self.output / "elapsed-000.json").unlink()
                self.requests.clear()
                self.searches.clear()
                if unfinished:
                    # A leftover pending marker is recoverable on resume.
                    self.run_coordinator(resume=True)
                    self.assertTrue(self.requests)
                else:
                    with self.assertRaisesRegex(ValueError, "elapsed accounting"):
                        self.run_coordinator(resume=True)
                    self.assertFalse(self.requests)
                    self.assertFalse(self.searches)

    def test_completed_legacy_terminal_needs_no_elapsed_credit(self):
        report = self.run_coordinator()
        for path in self.output.glob("elapsed-*.json"):
            path.unlink()
        self.requests.clear()
        self.searches.clear()
        self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_interrupted_resume_preflight_keeps_its_active_time_charge(self):
        self.manifest["budgets"]["total_seconds"] = 20
        now = [0.0]
        clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda seconds: None)
        original_atomic, original_load = coordinator._atomic, coordinator._load

        def publish(path, value):
            original_atomic(path, value)
            if path.name == "round-000.json":
                now[0] += 9
                raise KeyboardInterrupt()

        def interrupted_preflight(*args, **kwargs):
            original_load(*args, **kwargs)
            now[0] += 12
            raise KeyboardInterrupt()

        with patch.object(coordinator, "time", clock):
            with patch.object(coordinator, "_atomic", side_effect=publish), self.assertRaises(KeyboardInterrupt):
                self.run_coordinator()
            now[0] += 10000
            self.requests.clear()
            self.searches.clear()
            with patch.object(coordinator, "_load", side_effect=interrupted_preflight), self.assertRaises(KeyboardInterrupt):
                self.run_coordinator(resume=True)
            checkpoint = json.loads((self.output / "elapsed-001.json").read_text())
            self.assertEqual(checkpoint["elapsed_seconds"], 21)
            with patch.object(coordinator._InputIdentities, "digest", side_effect=AssertionError("expired resume must not hash inputs")):
                with self.assertRaisesRegex(TimeoutError, "input identity verification exceeded"):
                    self.run_coordinator(resume=True)
            checkpoint = json.loads((self.output / "elapsed-002.json").read_text())
            self.assertEqual(checkpoint["elapsed_seconds"], 21)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_resume_refuses_manifest_source_and_artifact_drift(self):
        self.run_coordinator()
        frozen = self.output / "round-000" / "r000-c00.metal"
        frozen.write_text(frozen.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "content drift"):
            self.run_coordinator(resume=True)
        Path(self.manifest["target"]["source"]["path"]).write_text(self.source + "\n")
        with self.assertRaisesRegex(ValueError, "identity drift"):
            self.run_coordinator(resume=True)

    def test_unknown_manifest_fields_fail_before_output_creation(self):
        self.manifest["allow_shell_from_model"] = True
        with self.assertRaisesRegex(ValueError, "invalid optimization manifest"):
            self.run_coordinator()
        self.assertFalse(self.output.exists())

    def test_scope_cannot_include_entrypoint_signature(self):
        self.manifest["scope"]["spans"][0]["start"] = 0
        with self.assertRaisesRegex(ValueError, "body|bodies|span"):
            self.run_coordinator()
        self.assertFalse(self.output.exists())

    def test_training_defaults_produce_distinct_complete_candidates_under_prompt_budget(self):
        self.manifest.update(iterations=2, candidates_per_iteration=4)
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["version"], 2)
        self.assertEqual(len(self.requests), 8)
        self.assertEqual({request["body"]["seed"] for request in self.requests}, set(range(8)))
        self.assertEqual([len(search["candidates"]) for search in self.searches], [4, 4, 1])
        best = max(report["rounds"][0]["attempts"], key=lambda attempt: attempt["screening_speedup"])
        best_source = Path(best["candidate"]["source"]["path"]).read_text().strip()
        for request in self.requests:
            body = request["body"]
            self.assertEqual(body["reasoning_effort"], "low")
            self.assertEqual(body["temperature"], 0.45)
            self.assertEqual(body["top_p"], 0.95)
            self.assertEqual(body["max_tokens"], 9216)
            expected = self.source.strip() if request["iteration"] == 0 else best_source
            self.assertIn(expected, body["messages"][1]["content"])
            self.assertLessEqual(self.count_tokens(body["messages"]), 3500)
        for receipt in report["rounds"]:
            self.assertEqual(len({attempt["hypothesis"] for attempt in receipt["attempts"]}), 4)
            for attempt in receipt["attempts"]:
                candidate = self.output / f"round-{receipt['attempts'][0]['id'][1:4]}" / (attempt["id"] + ".metal")
                self.assertTrue(candidate.read_text().startswith("kernel void scale("))
                self.assertNotIn("```", candidate.read_text())

    def test_irreducible_token_budget_fails_before_model_request_or_replay(self):
        self.count_tokens = lambda messages, **kwargs: 3501
        with patch.object(coordinator, "_token_counter", return_value=self.count_tokens):
            report = self.run_coordinator()
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)
        self.assertIn("budget", json.dumps(report).lower())

    def test_length_with_complete_valid_function_is_accepted_without_rescue(self):
        def complete(prompt, result):
            result["choices"][0]["finish_reason"] = "length"
            return result

        self.response_override = complete
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(self.requests), 4)
        self.assertTrue(all(not request["rescue"] for request in self.requests))
        self.assertEqual(len(self.searches), 3)
        self.assertIsNotNone(report["selected_finalist"])

    def test_length_rescue_continues_prefix_once_with_independent_seed_and_retains_evidence(self):
        def truncated(prompt, result):
            choice = result["choices"][0]
            if not prompt["rescue"]:
                choice.update(finish_reason="length", message={"content": "analysis without a complete function"})
            else:
                choice["message"]["content"] = choice["message"]["content"].removeprefix("```metal\n")
            return result

        self.response_override = truncated
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertIsNotNone(report["selected_finalist"])
        self.assertEqual(len(self.requests), 8)
        self.assertEqual({request["body"]["seed"] for request in self.requests}, set(range(8)))
        rescued = [request for request in self.requests if request["rescue"]]
        self.assertEqual(len(rescued), 4)
        for request in rescued:
            body = request["body"]
            self.assertEqual(body["reasoning_effort"], "none")
            self.assertEqual(body["temperature"], 0.2)
            self.assertLessEqual(body["max_tokens"], 3072)
            self.assertTrue(body["continue_final_message"])
            self.assertEqual(body["messages"][-1], {"role": "assistant", "content": "```metal\n"})
            self.assertEqual(body["seed"], 4 + request["iteration"] * 2 + request["proposal"])
        self.assertTrue(any(continuation and effort == "none"
                            for _, effort, continuation, _ in self.token_counts))
        for iteration in range(2):
            directory = self.output / f"round-{iteration:03d}" / "generation"
            for index in range(2):
                artifacts = list(directory.glob(f"r{iteration:03d}-c{index:02d}*rescue*.json"))
                records = [json.loads(artifact.read_text()) for artifact in artifacts]
                self.assertTrue(any(record.get("continue_final_message") is True for record in records))
                self.assertTrue(any(record.get("choices", [{}])[0].get("finish_reason") == "stop"
                                    for record in records))
        self.requests.clear()
        self.searches.clear()
        self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_length_rescue_failure_never_retries_or_replays_invalid_source(self):
        def incomplete(prompt, result):
            result["choices"][0].update(finish_reason="length",
                                       message={"content": "```metal\nkernel void scale("})
            return result

        self.response_override = incomplete
        report = self.run_coordinator()
        self.assertEqual(len(self.requests), 8)
        self.assertEqual(sum(request["rescue"] for request in self.requests), 4)
        self.assertFalse(self.searches)
        self.assertIsNone(report["selected_finalist"])
        self.assertTrue(all(attempt["status"] == "rejected"
                            for receipt in report["rounds"] for attempt in receipt["attempts"]))

    def test_stop_with_obsolete_literal_json_is_rejected_without_rescue(self):
        def obsolete(prompt, result):
            result["choices"][0]["message"]["content"] = json.dumps({
                "hypothesis": "old protocol", "edits": [{"before": "x * 2.0f", "after": "x + x"}]})
            return result

        self.response_override = obsolete
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(self.requests), 4)
        self.assertTrue(all(not request["rescue"] for request in self.requests))
        self.assertFalse(self.searches)
        self.assertTrue(all(attempt["status"] == "rejected"
                            for receipt in report["rounds"] for attempt in receipt["attempts"]))

    def test_comments_in_complete_function_are_accepted_and_not_sent_back_as_history(self):
        def commented(prompt, result):
            choice = result["choices"][0]
            choice["message"]["content"] = choice["message"]["content"].replace(
                "    float x", "    // MODEL_COMMENT_MARKER\n    float x")
            return result

        self.response_override = commented
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertIsNotNone(report["selected_finalist"])
        for request in self.requests:
            self.assertNotIn("MODEL_COMMENT_MARKER", json.dumps(request["messages"]))

    def test_tokenizer_template_drift_refuses_resume_without_generation(self):
        self.run_coordinator()
        template = Path(self.manifest["proposer"]["tokenizer"]) / "chat_template.jinja"
        template.write_text("different chat template")
        self.requests.clear()
        self.searches.clear()
        with self.assertRaisesRegex(ValueError, "identity drift"):
            self.run_coordinator(resume=True)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_tokenizer_companion_file_drift_refuses_resume_without_generation(self):
        self.run_coordinator()
        (Path(self.manifest["proposer"]["tokenizer"]) / "special_tokens_map.json").write_text("{}")
        self.requests.clear()
        self.searches.clear()
        with self.assertRaisesRegex(ValueError, "identity drift"):
            self.run_coordinator(resume=True)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_unusable_tokenizer_fails_before_owned_server_starts(self):
        def broken(proposer):
            raise ValueError("proposer tokenizer could not be loaded locally: incompatible tokenizer.json")

        with patch.object(coordinator, "_token_counter", broken):
            with self.assertRaisesRegex(ValueError, "could not be loaded locally"):
                self.run_coordinator()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.requests)
        self.assertNotIn("start", self.events)

    def test_baseline_raw_strings_and_spliced_comments_outside_scope_load(self):
        prefix = '// continued \\\n ignored {\nconst char* note = R"tag(" // {)tag";\n'
        self.source = prefix + self.source
        source_path = self.root / "baseline.metal"
        source_path.write_text(self.source)
        self.manifest["target"]["source"] = self.ref(source_path)
        opening = self.source.rindex("{")
        self.manifest["scope"]["spans"][0] = {"start": opening + 1, "end": self.source.rindex("}")}

        def only_function(prompt, result):
            function = coordinator.target_function(self.source, self.manifest["scope"])
            function = function.replace("x * 2.0f", "(x + x) + 0.0f * 0.0f")
            result["choices"][0]["message"]["content"] = "```metal\n" + function + "\n```"
            return result

        self.response_override = only_function
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertTrue(self.requests)

    def test_whitespace_context_fails_before_generation(self):
        self.manifest["context"] = "   \n"
        with self.assertRaisesRegex(ValueError, "concrete target diagnostic"):
            self.run_coordinator()
        self.assertFalse(self.output.exists())

    def test_missing_diagnostic_context_fails_before_generation(self):
        del self.manifest["context"]
        with self.assertRaisesRegex(ValueError, "context"):
            self.run_coordinator()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.requests)

    def test_air_diagnostics_are_embedded_and_saved(self):
        self.manifest.update(iterations=1, candidates_per_iteration=4)
        self.manifest["diagnostics"] = {"include_dirs": [str(self.root)], "function": "scale",
                                        "metal_std": "metal3.1"}
        air = SimpleNamespace(
            barriers_total=3, barriers_in_loop=0, device_barriers=0, est_live_regs_32b=32,
            bank_conflict_arrays=[], max_loop_depth=1, loop_vec_coalesced_loads=0,
            loop_scalar_coalesced_loads=2, loop_strided_or_gather_loads=2,
            loop_uniform_bytes_per_iter=0, loop_coalesced_bytes_per_iter=4,
            loop_gather_bytes_per_iter=4, loop_store_bytes_per_iter=4,
            loop_fp32_ops=6, loop_fp16_bf16_ops=2, loop_tg_loads=0, loop_tg_stores=0)
        with patch.object(coordinator.engine_diagnostics, "air_evidence",
                          return_value={"ok": True, "air": air}):
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        for request in self.requests:
            prompt = request["messages"][1]["content"]
            self.assertIn("Barriers: total=3 in_loop=0 device=0", prompt)
            self.assertIn("Live registers: est_32b=32", prompt)
            self.assertIn("Bottleneck: MEMORY_COALESCING_AND_SYNC", prompt)
            self.assertIn("Directive: Vectorize hot-loop loads/stores to the natural per-thread width", prompt)
        evidence = json.loads((self.output / "round-000" / "air-evidence.json").read_text())
        self.assertTrue(evidence["ok"])
        self.assertIn("Barriers: total=3", "\n".join(evidence["lines"]))
        third = next(request for request in self.requests if request["proposal"] == 2)
        self.assertIn("Reduction restructuring", third["messages"][1]["content"])

    def test_invalid_diagnostics_path_fails_before_generation(self):
        self.manifest["diagnostics"] = {"include_dirs": [str(self.root / "missing")],
                                        "function": "scale", "metal_std": "metal3.1"}
        with self.assertRaises(ValueError):
            self.run_coordinator()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.requests)

    def test_replay_payload_is_pruned_and_search_budget_reserves_headroom(self):
        original = self.search

        def padded(path, output):
            result = original(path, output)
            (Path(output) / "captures.bin").write_bytes(b"x" * 4096)
            (Path(output) / "confirmation.json").write_text("{}")
            return result

        self.search = padded
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        for iteration in range(2):
            round_dir = self.output / f"round-{iteration:03d}"
            for replay in (round_dir / "search").glob("attempt-*/replay"):
                self.assertEqual({entry.name for entry in replay.iterdir()},
                                 {"search.json", "confirmation.json"})
            self.assertTrue((round_dir / "search" / "search.json").is_file())
            receipt = json.loads((self.output / f"round-{iteration:03d}.json").read_text())
            self.assertGreater(receipt["search"]["pruned_replay_bytes"], 0)
        budget = self.manifest["budgets"]["iteration_bytes"]
        for request in self.searches:
            self.assertLess(request["budgets"]["max_bytes"], budget - coordinator._RESERVE)
        self.requests.clear()
        self.searches.clear()
        self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_prune_keeps_large_replay_receipts(self):
        round_dir = self.root / "round-x"
        replay = round_dir / "search" / "attempt-000" / "replay"
        replay.mkdir(parents=True)
        (replay / "search.json").write_bytes(b"x" * (600 * 1024))
        (replay / "confirmation.json").write_bytes(b"x" * (600 * 1024))
        (replay / "captures.bin").write_bytes(b"x" * 1024)
        freed = coordinator._prune_replay(round_dir)
        self.assertEqual(freed, 1024)
        self.assertTrue((replay / "search.json").is_file())
        self.assertTrue((replay / "confirmation.json").is_file())
        self.assertFalse((replay / "captures.bin").exists())

    def test_prune_rejects_symlinked_search_and_replay(self):
        outside = self.root / "outside"
        outside.mkdir()
        round_dir = self.root / "round-y"
        round_dir.mkdir()
        (round_dir / "search").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "search symlink"):
            coordinator._prune_replay(round_dir)
        round_dir = self.root / "round-z"
        (round_dir / "search" / "attempt-000").mkdir(parents=True)
        (round_dir / "search" / "attempt-000" / "replay").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "directory symlink"):
            coordinator._prune_replay(round_dir)

    def test_noise_limited_requires_exact_timestamp_error(self):
        base = {"ok": True, "errors": [], "candidates": [{"ok": True}],
                "confirmation": [{"ok": False,
                                  "error": "GPU timestamp variability exceeds noise gate"}]}
        self.assertTrue(coordinator._noise_limited(base))
        lookalike = copy.deepcopy(base)
        lookalike["confirmation"][0]["error"] = "native execution failed: /tmp/noise gate/run"
        self.assertFalse(coordinator._noise_limited(lookalike))

    def test_inconclusive_served_requires_exact_gate_error(self):
        self.assertTrue(coordinator._inconclusive_served(ValueError(
            "served benchmark failed: served A/A interval is outside [0.98,1.02]")))
        self.assertTrue(coordinator._inconclusive_served(ValueError(
            "served benchmark failed: served thermal or power state is unavailable or unsuitable")))
        self.assertTrue(coordinator._inconclusive_served(ValueError(
            "served benchmark failed: served temporal drift exceeds five percent")))
        self.assertFalse(coordinator._inconclusive_served(ValueError(
            "served benchmark failed: build log /tmp/served variability exceeds noise gate/x")))

    def test_build_symlinks_do_not_break_size_or_final_inventory(self):
        build = self.root / "final" / "engine" / "build"
        build.mkdir(parents=True)
        (build / "object.o").write_bytes(b"x" * 10)
        (build / "link").symlink_to(build / "object.o")
        self.assertGreaterEqual(coordinator._size(self.root), 10)
        outside = self.root / "outside"
        outside.mkdir()
        (self.root / "final" / "linked").symlink_to(outside, target_is_directory=True)
        self.assertEqual(coordinator._inventory(self.root / "final",
                                                skip={self.root / "final" / "engine" / "build",
                                                      self.root / "final" / "linked"}), {})
        with self.assertRaisesRegex(ValueError, "symlinks are not permitted"):
            coordinator._inventory(self.root / "final")

    def test_symlinks_in_either_engine_build_keep_the_served_result(self):
        _, comparisons, response, build, served, _ = self.finalization_fixture()
        response.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER",
                        evidence_kind="owned_uninstrumented_http")

        def linked_build(path, output):
            result = build(path, output)
            (Path(output) / "libengine.1.dylib").write_bytes(b"library")
            (Path(output) / "libengine.dylib").symlink_to("libengine.1.dylib")
            return result

        with patch.object(coordinator.engine_build, "run_recipe", side_effect=linked_build), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
            report = self.run_coordinator()
            self.assertTrue(report["ok"], report["errors"])
            self.assertEqual(report["verdict"], "SERVED_VERIFIED_FASTER")
            self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertEqual(len(comparisons), 1)
        self.assertIn("engine/served/result.json", report["final_artifacts"])
        self.assertFalse([name for name in report["final_artifacts"] if "build/" in name])
        # A symlink anywhere else in the final evidence is still refused.
        (self.output / "final" / "engine" / "served" / "extra").symlink_to("result.json")
        with self.assertRaisesRegex(ValueError, "symlinks are not permitted"):
            self.run_coordinator(resume=True)

    def test_terminal_receipt_that_lists_the_baseline_build_still_resumes(self):
        _, _, response, build, served, _ = self.finalization_fixture()
        response.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER",
                        evidence_kind="owned_uninstrumented_http")
        with patch.object(coordinator.engine_build, "run_recipe", side_effect=build), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
            self.run_coordinator()
            final = self.output / "final"
            path = self.output / "optimization.json"
            report = json.loads(path.read_text())
            report["final_artifacts"] = coordinator._inventory(final, skip={final / "engine" / "build"})
            self.assertIn("engine/baseline-build/build-receipt.json", report["final_artifacts"])
            path.write_text(json.dumps(report))
            self.assertEqual(self.run_coordinator(resume=True), report)
            (final / "engine" / "baseline-build" / "build-receipt.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "final evidence content drift"):
                self.run_coordinator(resume=True)

    def test_legacy_manifest_and_partial_body_scope_fail_before_generation(self):
        for legacy in (True, False):
            with self.subTest(legacy=legacy):
                self.manifest["version"] = 1 if legacy else 2
                if not legacy:
                    self.manifest["scope"]["spans"][0]["start"] += 1
                with self.assertRaises(ValueError):
                    self.run_coordinator()
                self.assertFalse(self.output.exists())
                self.assertFalse(self.requests)
                self.assertFalse(self.searches)

    def test_generation_time_failure_stops_model_and_skips_gpu(self):
        def timed_out(*args, **kwargs):
            raise TimeoutError("absolute generation deadline")
        self.save_manifest()
        with patch.object(coordinator, "_OwnedServer", self.server), patch.object(coordinator, "_http", side_effect=timed_out), \
                patch.object(coordinator.capture_search, "run_capture_search") as gpu:
            report = coordinator.run_optimization(self.path, self.output)
        self.assertFalse(self.alive)
        gpu.assert_not_called()
        self.assertTrue(all("absolute generation deadline" in a["errors"] for r in report["rounds"] for a in r["attempts"]))

    def test_byte_budget_counts_generated_search_reports(self):
        self.manifest.update(iterations=1)
        self.manifest["budgets"].update(generation_bytes=2 * 1024**2, iteration_bytes=2 * 1024**2, total_bytes=4 * 1024**2)
        original = self.search

        def oversized(path, output):
            result = original(path, output)
            (Path(output) / "native-report.bin").write_bytes(b"x" * (3 * 1024**2))
            return result

        self.save_manifest()
        with patch.object(coordinator, "_OwnedServer", self.server), patch.object(coordinator, "_http", side_effect=self.response), \
                patch.object(coordinator.capture_search, "run_capture_search", side_effect=oversized):
            report = coordinator.run_optimization(self.path, self.output)
        self.assertIsNone(report["selected_finalist"])
        self.assertIn("byte budget", json.dumps(report))
        self.assertLessEqual(coordinator._size(self.output), self.manifest["budgets"]["total_bytes"])
        self.assertEqual(report["rounds"][0]["counts"]["attempted"], 2)
        self.assertEqual(len(self.searches), 1, "the byte-budget path must reach replay, not host thermal failure")

    def test_pruned_round_then_retained_same_artifact_resumes_without_replay(self):
        self.manifest["budgets"].update(generation_bytes=2 * 1024**2, iteration_bytes=2 * 1024**2,
                                       total_bytes=8 * 1024**2)

        def padded(request, result):
            if request["candidates"][0]["id"].startswith("r000"):
                result["resources"]["retained_detail"] = "x" * 600000
            for candidate in result["candidates"]:
                candidate["artifact_sha256"] = "a" * 64
            return result

        self.result_override = padded
        original_search = self.search

        def fitting_search(path, output):
            result = original_search(path, output)
            round_dir = Path(output).parents[2]
            self.assertLess(coordinator._size(round_dir),
                            self.manifest["budgets"]["iteration_bytes"] - coordinator._RESERVE)
            request = json.loads(Path(path).read_text())
            if request["candidates"][0]["id"].startswith("r000"):
                (round_dir / "unprunable.bin").write_bytes(b"x" * (3 * 1024**2))
            return result

        self.search = fitting_search
        report = self.run_coordinator()
        self.assertEqual(len(self.searches), 2)
        self.assertFalse(report["ok"])
        self.assertIn("uncommitted oversized artifacts removed", json.dumps(report))
        receipt = report["rounds"][0]
        self.assertNotIn("search", receipt)
        self.assertEqual(receipt["artifacts"], {})
        for attempt in receipt["attempts"]:
            for key in ("candidate", "evidence", "artifact_sha256", "repeated_runtime_identity", "screening_speedup"):
                self.assertNotIn(key, attempt)
        self.assertEqual(receipt["counts"]["compiled"], 0)
        self.assertEqual(receipt["counts"]["ranked"], 0)
        retained = report["rounds"][1]
        self.assertEqual(retained["counts"]["compiled"], 2)
        self.assertEqual(retained["counts"]["unique_runtime"], 1)
        self.assertEqual(retained["counts"]["ranked"], 1)
        self.assertNotIn("repeated_runtime_identity", retained["attempts"][0])
        self.assertTrue(retained["attempts"][1]["repeated_runtime_identity"])
        self.assertEqual(retained["attempts"][0]["artifact_sha256"], "a" * 64)
        self.requests.clear()
        self.searches.clear()
        self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_expired_total_deadline_never_starts_model(self):
        self.save_manifest()
        original = coordinator._Budget.__init__

        def expired(budget, *args, **kwargs):
            original(budget, *args, **kwargs)
            budget.deadline = time.monotonic() - 1

        with patch.object(coordinator._Budget, "__init__", expired):
            report = self.run_coordinator()
        self.assertFalse(report["ok"])
        self.assertIn("time budget exhausted", json.dumps(report))
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_occupied_endpoint_is_refused_without_starting_or_killing_external_process(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            self.manifest["proposer"]["base_url"] = "http://127.0.0.1:%d/v1" % listener.getsockname()[1]
            directory = self.root / "occupied"
            directory.mkdir()
            with patch.object(coordinator.subprocess, "Popen") as launch, patch.object(coordinator.os, "killpg") as kill:
                with self.assertRaisesRegex(ValueError, "already occupied"):
                    with coordinator._OwnedServer(self.manifest["proposer"], directory):
                        self.fail("occupied endpoint must not be adopted")
            launch.assert_not_called()
            kill.assert_not_called()
            # The unrelated listener remains usable, not merely still referenced.
            with socket.create_connection(listener.getsockname(), timeout=1):
                connection, _ = listener.accept()
                connection.close()

    def test_occupied_endpoint_leaves_the_round_resumable(self):
        self.manifest.update(iterations=2, candidates_per_iteration=2)
        self.manifest["proposer"]["concurrency"] = 1

        def interrupt_on_second(prompt, result):
            if prompt["proposal"] >= 1:
                raise KeyboardInterrupt()
            return result

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            self.manifest["proposer"]["base_url"] = "http://127.0.0.1:%d/v1" % listener.getsockname()[1]
            self.response_override = interrupt_on_second
            with self.assertRaises(KeyboardInterrupt):
                self.run_coordinator()
            self.response_override = None
            self.requests.clear()
            stand_in, self.server = self.server, coordinator._OwnedServer
            with self.assertRaisesRegex(ValueError, "already occupied.*--resume"):
                self.run_coordinator(resume=True)
            self.assertFalse((self.output / "round-000.json").exists())
            self.assertFalse((self.output / "optimization.json").exists())
            self.assertFalse(self.requests)
            self.assertFalse(self.searches)
        self.server = stand_in
        report = self.run_coordinator(resume=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual([receipt["counts"]["ranked"] for receipt in report["rounds"]], [2, 2])
        self.assertEqual([(r["iteration"], r["proposal"]) for r in self.requests], [(0, 1), (1, 0), (1, 1)])

    def test_terminated_command_stops_the_owned_server(self):
        script = """
import sys, time, types
from pathlib import Path
from metal_xray import cli, optimization_coordinator as coordinator
def run(manifest, output, resume=False):
    proposer = {"base_url": "http://127.0.0.1:18080/v1", "launch": {"cwd": output, "environment": {},
                "argv": [sys.executable, "-c", "import time; time.sleep(60)"]}}
    coordinator.adapter._port_free = lambda endpoint: None
    with coordinator._OwnedServer(proposer, Path(output)) as server:
        print(server.process.pid, flush=True)
        time.sleep(60)
coordinator.run_optimization = run
sys.exit(cli.main(["optimize-engine", "manifest.json", "--output", sys.argv[1]]))
"""
        for signum in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=signum):
                directory = self.root / signum.name
                directory.mkdir()
                command = subprocess.Popen([sys.executable, "-c", script, str(directory)], stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, text=True,
                                           env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
                server = None
                try:
                    server = int(command.stdout.readline())
                    command.send_signal(signum)
                    _, errors = command.communicate(timeout=20)
                    self.assertEqual(command.returncode, 128 + signum, errors)
                    self.assertIn("interrupted", errors)
                    with self.assertRaises(ProcessLookupError):
                        os.killpg(server, 0)
                finally:
                    if command.poll() is None:
                        command.kill()
                        command.communicate()
                    if server is not None:
                        try:
                            os.killpg(server, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_a_repeated_hangup_does_not_break_off_the_cleanup(self):
        # A closed terminal: the kernel and the shell both send SIGHUP.
        script = """
import os, sys, time
from pathlib import Path
from metal_xray import cli, optimization_coordinator as coordinator
from metal_xray.engine_adapter import owned_process
child = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
def run(manifest, output, resume=False):
    log = Path(output) / "stdout.log"
    with owned_process([sys.executable, "-c", child], output, dict(os.environ), output) as process:
        while not log.read_text():
            time.sleep(0.01)
        print(process.pid, flush=True)
        time.sleep(60)
coordinator.run_optimization = run
sys.exit(cli.main(["optimize-engine", "manifest.json", "--output", sys.argv[1]]))
"""
        command = subprocess.Popen([sys.executable, "-c", script, str(self.root)], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True,
                                   env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        child = None
        try:
            child = int(command.stdout.readline())
            command.send_signal(signal.SIGHUP)
            time.sleep(0.5)
            command.send_signal(signal.SIGHUP)
            _, errors = command.communicate(timeout=30)
            self.assertEqual(command.returncode, 128 + signal.SIGHUP, errors)
            with self.assertRaises(ProcessLookupError):
                os.killpg(child, 0)
        finally:
            if command.poll() is None:
                command.kill()
                command.communicate()
            if child is not None:
                try:
                    os.killpg(child, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_a_hangup_ignored_by_nohup_stays_ignored(self):
        from metal_xray import cli
        previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            with patch.object(cli, "cmd_optimize_report", lambda args: os.kill(os.getpid(), signal.SIGHUP) or 0):
                self.assertEqual(cli.main(["optimize-report", "runs"]), 0)
            self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGHUP, previous)

    def test_termination_status_replaces_that_of_a_failed_report(self):
        from metal_xray import cli
        for reported, expected in ((130, 143), (2, 143), (0, 0)):
            def command(args):
                try:
                    os.kill(os.getpid(), signal.SIGTERM)
                    time.sleep(5)
                except KeyboardInterrupt:
                    return reported
            with self.subTest(reported), patch.object(cli, "cmd_optimize", command):
                self.assertEqual(cli.main(["optimize", "k.metal", "--function", "k", "--model", "m", "--workload", "{}",
                                           "--output-elements", "1", "--buffer-elements", "{}"]), expected)
                self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_termination_waits_for_the_owned_process_to_be_registered(self):
        def interrupt(signum, frame):
            raise KeyboardInterrupt

        for signum in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=signum):
                previous = signal.signal(signum, interrupt)
                finished = False
                try:
                    with self.assertRaises(KeyboardInterrupt):
                        with coordinator._defer_cancellation():
                            os.kill(os.getpid(), signum)
                            time.sleep(0.01)
                            finished = True
                    self.assertTrue(finished)
                    self.assertIs(signal.getsignal(signum), interrupt)
                finally:
                    signal.signal(signum, previous)

    def test_real_owned_process_group_is_reaped_before_context_returns(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        proposer = copy.deepcopy(self.manifest["proposer"])
        proposer["base_url"] = "http://127.0.0.1:%d/v1" % port
        directory = self.root / "owned"
        directory.mkdir()
        with coordinator._OwnedServer(proposer, directory) as server:
            pid = server.process.pid
            self.assertIsNone(server.process.poll())
        self.assertTrue(server.stopped)
        self.assertIsNotNone(server.process.returncode)
        with self.assertRaises(ProcessLookupError):
            os.killpg(pid, 0)

    def test_sigint_during_graceful_shutdown_reaps_live_term_ignoring_group(self):
        ready = self.root / "term-ignore-ready"
        self.manifest["proposer"]["launch"]["argv"] = [sys.executable, "-c",
            "import pathlib, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "pathlib.Path(sys.argv[1]).touch(); time.sleep(20)", str(ready)]
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGALRM)}
        server = sender = None
        delivered = threading.Event()
        outer = self

        def interrupt():
            delivered.set()
            os.kill(os.getpid(), signal.SIGINT)

        class Server(coordinator._OwnedServer):
            def __init__(self, *args):
                nonlocal server
                super().__init__(*args)
                server = self

            def ready(self, deadline, maximum):
                deadline = min(deadline, time.monotonic() + 2)
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                outer.assertTrue(ready.exists(), "child must install SIGTERM ignore before shutdown")
                outer.alive = True
                wait = self.process.wait

                def waiting(timeout=None):
                    nonlocal sender
                    if timeout == 1:
                        outer.assertIsNone(self.process.poll(), "SIGTERM must leave the child alive")
                        sender = threading.Timer(0.02, interrupt)
                        sender.start()
                    return wait(timeout=timeout)

                self.process.wait = waiting

        self.server = Server
        try:
            with patch.object(coordinator.adapter, "_port_free"), self.assertRaises(KeyboardInterrupt):
                self.run_coordinator()
            # These assertions run after Ctrl-C is propagated, before test cleanup.
            self.assertTrue(delivered.is_set())
            self.assertTrue(server.stopped)
            self.assertEqual(server.process.returncode, -signal.SIGKILL)
            with self.assertRaises(ProcessLookupError):
                os.killpg(server.process.pid, 0)
            for sig, handler in previous.items():
                self.assertEqual(signal.getsignal(sig), handler)
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))
            self.assertEqual(len(self.requests), self.manifest["candidates_per_iteration"])
            self.assertFalse((self.output / "round-001").exists())
            self.assertFalse((self.output / "optimization.json").exists())
            self.assertFalse(self.searches)
        finally:
            if sender is not None:
                sender.cancel()
                sender.join()
            if server is not None and server.process is not None and server.process.poll() is None:
                os.killpg(server.process.pid, signal.SIGKILL)
                server.process.wait(timeout=2)

    def test_pending_sigint_then_spawn_error_cancels_without_later_rounds(self):
        self.server = coordinator._OwnedServer
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGALRM)}

        def failed_spawn(*args, **kwargs):
            os.kill(os.getpid(), signal.SIGINT)
            raise OSError("spawn failed after cancellation")

        with patch.object(coordinator.adapter, "_port_free"), \
                patch.object(coordinator.subprocess, "Popen", side_effect=failed_spawn) as launch:
            with self.assertRaises(KeyboardInterrupt):
                self.run_coordinator()
        self.assertEqual(launch.call_count, 1)
        for sig, handler in previous.items():
            self.assertEqual(signal.getsignal(sig), handler)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))
        self.assertFalse((self.output / "round-001").exists())
        self.assertFalse((self.output / "optimization.json").exists())
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_enter_interruption_after_process_assignment_reaps_owned_group(self):
        for exception in (KeyboardInterrupt, TimeoutError):
            with self.subTest(exception=exception):
                directory = self.root / exception.__name__
                directory.mkdir()

                class InterruptedServer(coordinator._OwnedServer):
                    def __setattr__(self, name, value):
                        super().__setattr__(name, value)
                        if name == "process" and value is not None:
                            raise exception("interrupted immediately after registration")

                server = InterruptedServer(self.manifest["proposer"], directory)
                with patch.object(coordinator.adapter, "_port_free"), self.assertRaises(exception):
                    with server:
                        self.fail("interrupted enter must not reach the body")
                self.assertTrue(server.stopped)
                self.assertIsNotNone(server.process.returncode)
                with self.assertRaises(ProcessLookupError):
                    os.killpg(server.process.pid, 0)

    def test_pending_watchdog_during_spawn_waits_for_process_registration(self):
        directory = self.root / "pending-watchdog"
        directory.mkdir()
        server = coordinator._OwnedServer(self.manifest["proposer"], directory)
        original_popen = coordinator.subprocess.Popen

        def launch(*args, **kwargs):
            child = original_popen(*args, **kwargs)
            os.kill(os.getpid(), signal.SIGALRM)
            return child

        def alarm(signum, frame):
            raise TimeoutError("pending spawn watchdog")

        previous = signal.signal(signal.SIGALRM, alarm)
        try:
            with patch.object(coordinator.adapter, "_port_free"), \
                    patch.object(coordinator.subprocess, "Popen", side_effect=launch):
                with self.assertRaisesRegex(TimeoutError, "pending spawn watchdog"):
                    with server:
                        self.fail("pending watchdog must interrupt context entry")
        finally:
            signal.signal(signal.SIGALRM, previous)
        self.assertTrue(server.stopped)
        self.assertIsNotNone(server.process.returncode)
        with self.assertRaises(ProcessLookupError):
            os.killpg(server.process.pid, 0)

    def test_owned_child_inherits_original_signal_mask(self):
        directory = self.root / "child-signal-mask"
        directory.mkdir()
        proposer = copy.deepcopy(self.manifest["proposer"])
        proposer["launch"]["argv"] = [sys.executable, "-c",
            "import json, signal; print(json.dumps(sorted(int(s) for s in signal.pthread_sigmask(signal.SIG_BLOCK, []))))"]
        expected = sorted(int(sig) for sig in signal.pthread_sigmask(signal.SIG_BLOCK, []))
        with patch.object(coordinator.adapter, "_port_free"):
            with coordinator._OwnedServer(proposer, directory) as server:
                self.assertEqual(server.process.wait(timeout=2), 0)
        self.assertTrue(server.stopped)
        self.assertEqual(json.loads((directory / "server.log").read_text()), expected)

    def test_endpoint_appearing_after_owned_shutdown_prevents_gpu_transition(self):
        proposer = copy.deepcopy(self.manifest["proposer"])
        directory = self.root / "raced"
        directory.mkdir()
        with patch.object(coordinator.adapter, "_port_free", side_effect=[None, ValueError("external listener appeared")]):
            with self.assertRaisesRegex(ValueError, "external listener appeared"):
                with coordinator._OwnedServer(proposer, directory) as server:
                    pass
        self.assertFalse(server.stopped)
        self.assertIsNotNone(server.process.returncode)


    def test_proposer_artifact_drift_refuses_resume_without_generation(self):
        artifact = self.root / "model-identity.txt"
        artifact.write_text("original model weights identity")
        self.manifest["proposer"]["artifacts"] = [self.ref(artifact)]
        self.run_coordinator()
        artifact.write_text("different model weights identity")
        self.requests.clear()
        with self.assertRaisesRegex(ValueError, "identity drift"):
            self.run_coordinator(resume=True)
        self.assertFalse(self.requests)

    def test_held_out_relabeling_does_not_create_independent_work(self):
        held = Path(self.manifest["held_out_cases"][0]["capture"]["path"])
        duplicate = self.capture_identity("training")
        duplicate["description"] = "different JSON bytes, identical work"
        held.write_text(json.dumps(duplicate))
        self.manifest["held_out_cases"][0]["capture"] = self.ref(held)
        with self.assertRaisesRegex(ValueError, "held-out input/workload"):
            self.run_coordinator()
        self.assertFalse(self.output.exists())

    def finalization_fixture(self):
        source_root = self.root / "engine-source"
        source_root.mkdir()
        (source_root / "baseline.metal").write_text(self.source)
        (source_root / "existing.cpp").write_text("original")
        overlay = self.root / "existing-overlay.cpp"
        overlay.write_text("trusted existing overlay")
        recipe = self.root / "recipe.json"
        recipe.write_text(json.dumps({
            "version": 1, "engine": "mlx-serve", "source_root": str(source_root),
            "tools": {"python": sys.executable}, "environment": {}, "commands": [{"argv": ["{tool:python}", "-V"]}],
            "artifacts": {"executable": "built-engine"},
            "overlay": {"existing.cpp": {"source": str(overlay), "before_sha256": coordinator._sha(b"original")}},
        }))
        template = self.root / "engine-template.json"
        template.write_text(json.dumps({"model": "old-model",
                                        "request": {"model": "old-model", "stream": True},
                                        "launch": {"argv": ["{build}/source/built-engine", "--model", "/old/model"],
                                                   "cwd": "{build}/source", "env": {"HOME": "{build}/home"}}}))
        baseline = self.root / "baseline-engine.json"
        baseline.write_text(json.dumps({"model": "old-model",
                                        "request": {"model": "old-model", "stream": True},
                                        "launch": {"argv": ["/old/engine", "--model", "/old/model"],
                                                   "cwd": str(self.root), "env": {}}}))
        receipt = self.root / "baseline-build.json"
        receipt.write_text("{}")
        benchmark = self.root / "benchmark.json"
        benchmark.write_text(json.dumps({"version": 1, "baseline": {"manifest": str(baseline), "build_receipt": str(receipt)},
                                        "candidate": {}, "cases": [], "model_artifacts": []}))
        self.manifest["finalization"] = {
            "recipe": self.ref(recipe), "benchmark": self.ref(benchmark), "candidate_manifest": self.ref(template),
            "overlay_target": "baseline.metal", "preimage_sha256": self.manifest["target"]["source"]["sha256"],
        }
        builds, comparisons = [], []

        def build(path, output):
            config = json.loads(Path(path).read_text())
            builds.append(config)
            self.assertEqual(config["overlay"]["existing.cpp"]["source"], str(overlay))
            if "baseline.metal" in config["overlay"]:
                replacement = config["overlay"]["baseline.metal"]
                self.assertEqual(replacement["before_sha256"], self.manifest["target"]["source"]["sha256"])
                self.assertNotEqual(Path(replacement["source"]).read_text(), self.source)
            Path(output).mkdir()
            (Path(output) / "build-receipt.json").write_text(json.dumps({
                "model": {"id": config["model"]["id"], "path": config["model"]["path"], "files": {}}}))
            return {}

        served_response = {}

        def served(path, output):
            config = json.loads(Path(path).read_text())
            comparisons.append(config)
            candidate = json.loads(Path(config["candidate"]["manifest"]).read_text())
            self.assertEqual(candidate["request"], {"model": candidate["model"], "stream": False})
            baseline = json.loads(Path(config["baseline"]["manifest"]).read_text())
            self.assertEqual(baseline["request"], {"model": baseline["model"], "stream": False})
            self.assertTrue(candidate["launch"]["cwd"].endswith("/build/source"))
            self.assertTrue(candidate["launch"]["env"]["HOME"].endswith("/build/home"))
            result = dict(served_response)
            Path(output).mkdir()
            (Path(output) / "result.json").write_text(json.dumps(result))
            return result
        return builds, comparisons, served_response, build, served, source_root

    def test_noise_limited_held_out_escalates_to_served_gate(self):
        builds, comparisons, served_response, build, served, source_root = self.finalization_fixture()
        served_response.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER",
                               evidence_kind="owned_uninstrumented_http", error=None)
        original = self.search

        def noise_limited(path, output):
            result = original(path, output)
            request = json.loads(Path(path).read_text())
            if [case["id"] for case in request["cases"]] == ["secret-held-out"]:
                result.update(confirmed_kernel_candidate=None,
                              confirmation=[{"case_id": "secret-held-out", "ok": False,
                                             "error": "GPU timestamp variability exceeds noise gate"}])
                (Path(output) / "search.json").write_text(json.dumps(result))
            return result

        self.search = noise_limited
        with patch.object(coordinator.engine_build, "run_recipe", side_effect=build), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
            report = self.run_coordinator()
            self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertTrue(report["ok"], report)
        self.assertIsNone(report["confirmed_kernel_candidate"])
        self.assertTrue(report["accepted_engine_improvement"])
        self.assertEqual(report["verdict"], "SERVED_VERIFIED_FASTER")
        self.assertTrue(report["held_out"]["noise_limited"])
        self.assertEqual(len(comparisons), 1)

    def test_served_control_drift_is_inconclusive_not_operational_failure(self):
        builds, comparisons, served_response, build, served, source_root = self.finalization_fixture()
        served_response.update(ok=False, accepted_optimization=False, verdict="EVIDENCE_FAILED",
                               evidence_kind="owned_uninstrumented_http",
                               error="served A/A interval is outside [0.98,1.02]")
        with patch.object(coordinator.engine_build, "run_recipe", side_effect=build), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
            report = self.run_coordinator()
            self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["verdict"], "SERVED_INCONCLUSIVE")
        self.assertFalse(report["accepted_engine_improvement"])
        self.assertIn("A/A interval", report["engine"]["error"])

    def test_finalization_replaces_only_declared_source_and_requires_served_gate(self):
        builds, comparisons, served_response, build, served, source_root = self.finalization_fixture()

        for index, (ok, verdict, accepted) in enumerate(((False, "EVIDENCE_FAILED", False),
                                                       (True, "NO_VERIFIED_GAIN", False),
                                                       (True, "SERVED_VERIFIED_FASTER", True))):
            with self.subTest(verdict=verdict):
                self.output = self.root / ("finalization-%d" % index)
                served_response.update(ok=ok, accepted_optimization=True, verdict=verdict,
                                       evidence_kind="owned_uninstrumented_http", error="fixture failure" if not ok else None)
                with patch.object(coordinator.engine_build, "run_recipe", side_effect=build), \
                        patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
                    report = self.run_coordinator()
                self.assertEqual(report["ok"], ok, report)
                self.assertEqual(report["accepted_engine_improvement"], accepted)
                self.assertEqual(report["accepted_optimization"], accepted)
                self.assertEqual(report["verdict"], verdict)
                self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertEqual(len(builds), 6)
        self.assertEqual(len(comparisons), 3)
        self.assertEqual((source_root / "baseline.metal").read_text(), self.source)

    def test_finalization_allocates_a_distinct_baseline_port(self):
        builds, comparisons, response, build, served, source_root = self.finalization_fixture()
        recipe = json.loads((self.root / "recipe.json").read_text())
        recipe["invocation"] = {"argv": ["/old/engine", "--model", "/old/model", "--port", "19001"],
                                "cwd": str(source_root), "environment": {}}
        (self.root / "recipe.json").write_text(json.dumps(recipe))
        self.manifest["finalization"]["recipe"] = self.ref(self.root / "recipe.json")
        template = json.loads((self.root / "engine-template.json").read_text())
        template["base_url"] = "http://127.0.0.1:19001"
        template["launch"]["argv"] = ["{build}/source/built-engine", "--model=/old/model", "--port", "19001",
                                      "--prefix-cache-entries", "0", "--prefix-cache-disk", "0"]
        template["warmup_request"] = {"model": "old-model", "stream": True,
                                      "messages": [{"role": "user", "content": "x"}]}
        (self.root / "engine-template.json").write_text(json.dumps(template))
        self.manifest["finalization"]["candidate_manifest"] = self.ref(self.root / "engine-template.json")
        response.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER",
                        evidence_kind="owned_uninstrumented_http")
        with patch.object(coordinator.engine_build, "run_recipe", side_effect=build), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        served_manifest = comparisons[0]
        candidate = json.loads(Path(served_manifest["candidate"]["manifest"]).read_text())
        baseline = json.loads(Path(served_manifest["baseline"]["manifest"]).read_text())
        candidate_port = int(candidate["launch"]["argv"][candidate["launch"]["argv"].index("--port") + 1])
        baseline_port = int(baseline["launch"]["argv"][baseline["launch"]["argv"].index("--port") + 1])
        self.assertEqual(candidate_port, 19001)
        self.assertNotEqual(baseline_port, candidate_port)
        self.assertTrue(1 <= baseline_port <= 65535)
        from urllib.parse import urlsplit
        self.assertEqual(urlsplit(baseline["base_url"]).port, baseline_port)
        self.assertEqual(served_manifest["server_policy"], "arm")
        self.assertEqual(baseline["launch"]["cwd"], str(Path(baseline["launch"]["cwd"]).resolve()))
        self.assertEqual(baseline["launch"]["env"]["HOME"], str(Path(baseline["launch"]["env"]["HOME"]).resolve()))
        for config in builds:
            self.assertFalse(any("/old/model" in argument for argument in config["invocation"]["argv"]))
        self.assertFalse(any("/old/model" in argument for argument in candidate["launch"]["argv"]))
        self.assertIn("--model", candidate["launch"]["argv"])
        self.assertEqual(candidate["launch"]["argv"][candidate["launch"]["argv"].index("--model") + 1],
                         self.manifest["proposer"]["tokenizer"])
        self.assertEqual(candidate["warmup_request"]["model"], candidate["model"])
        self.assertFalse(candidate["warmup_request"]["stream"])

    def test_finalization_preserves_an_explicit_sample_policy(self):
        builds, comparisons, response, build, served, source_root = self.finalization_fixture()
        recipe = json.loads((self.root / "recipe.json").read_text())
        recipe["invocation"] = {"argv": ["/old/engine", "--port", "19001"],
                                "cwd": str(source_root), "environment": {}}
        (self.root / "recipe.json").write_text(json.dumps(recipe))
        self.manifest["finalization"]["recipe"] = self.ref(self.root / "recipe.json")
        template = json.loads((self.root / "engine-template.json").read_text())
        template["base_url"] = "http://127.0.0.1:19001"
        template["launch"]["argv"] = ["{build}/source/built-engine", "--model", "/old/model", "--port", "19001",
                                      "--prefix-cache-entries", "0", "--prefix-cache-disk", "0"]
        (self.root / "engine-template.json").write_text(json.dumps(template))
        self.manifest["finalization"]["candidate_manifest"] = self.ref(self.root / "engine-template.json")
        benchmark = json.loads((self.root / "benchmark.json").read_text())
        benchmark["server_policy"] = "sample"
        (self.root / "benchmark.json").write_text(json.dumps(benchmark))
        self.manifest["finalization"]["benchmark"] = self.ref(self.root / "benchmark.json")
        response.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER",
                        evidence_kind="owned_uninstrumented_http")
        with patch.object(coordinator.engine_build, "run_recipe", side_effect=build), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(comparisons[0]["server_policy"], "sample")

    def test_finalization_rejects_a_port_divergence(self):
        builds, comparisons, response, build, served, source_root = self.finalization_fixture()
        recipe = json.loads((self.root / "recipe.json").read_text())
        recipe["invocation"] = {"argv": ["/old/engine", "--port", "19001"],
                                "cwd": str(source_root), "environment": {}}
        (self.root / "recipe.json").write_text(json.dumps(recipe))
        self.manifest["finalization"]["recipe"] = self.ref(self.root / "recipe.json")
        template = json.loads((self.root / "engine-template.json").read_text())
        template["base_url"] = "http://127.0.0.1:19002"
        template["launch"]["argv"] = ["{build}/source/built-engine", "--model", "/old/model", "--port", "19002"]
        (self.root / "engine-template.json").write_text(json.dumps(template))
        self.manifest["finalization"]["candidate_manifest"] = self.ref(self.root / "engine-template.json")
        with patch.object(coordinator.engine_build, "run_recipe", side_effect=build), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
            report = self.run_coordinator()
        self.assertFalse(report["ok"])
        self.assertIn("port differs", " ".join(report["errors"]))
        self.assertFalse(comparisons)

    def test_finalization_rewrites_an_ipv6_baseline_url(self):
        builds, comparisons, response, build, served, source_root = self.finalization_fixture()
        recipe = json.loads((self.root / "recipe.json").read_text())
        recipe["invocation"] = {"argv": ["/old/engine", "--port", "19001"],
                                "cwd": str(source_root), "environment": {}}
        (self.root / "recipe.json").write_text(json.dumps(recipe))
        self.manifest["finalization"]["recipe"] = self.ref(self.root / "recipe.json")
        template = json.loads((self.root / "engine-template.json").read_text())
        template["base_url"] = "http://[::1]:19001/v1"
        template["launch"]["argv"] = ["{build}/source/built-engine", "--model", "/old/model", "--port", "19001"]
        (self.root / "engine-template.json").write_text(json.dumps(template))
        self.manifest["finalization"]["candidate_manifest"] = self.ref(self.root / "engine-template.json")
        response.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER",
                        evidence_kind="owned_uninstrumented_http")
        with patch.object(coordinator.engine_build, "run_recipe", side_effect=build), \
                patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served):
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        baseline = json.loads(Path(comparisons[0]["baseline"]["manifest"]).read_text())
        self.assertTrue(baseline["base_url"].startswith("http://[::1]:"))
        self.assertNotEqual(baseline["base_url"], "http://[::1]:19001/v1")
        from metal_xray.engine_adapter import _endpoint
        _endpoint(baseline["base_url"])

    def test_successful_finalization_final_inventory_deadline_revokes_acceptance_and_resumes(self):
        _, comparisons, response, build, served, _ = self.finalization_fixture()
        response.update(ok=True, accepted_optimization=True, verdict="SERVED_VERIFIED_FASTER",
                        evidence_kind="owned_uninstrumented_http")
        original_inventory = coordinator._inventory
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                self.output = self.root / ("interrupted-final-hash" if interrupted else "completed-final-hash")
                now = [0.0]
                clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda seconds: None)
                final_inventories = []

                def inventory(path, **kwargs):
                    if path.name != "final":
                        return original_inventory(path, **kwargs)
                    final_inventories.append(path)
                    self.assertTrue(comparisons, "the real finalization path must complete served comparison")
                    served_receipt = json.loads((path / "engine" / "served" / "result.json").read_text())
                    self.assertTrue(coordinator._served_gate(served_receipt))
                    self.assertTrue(alarm_is_set())
                    if interrupted:
                        now[0] += 61
                        signal.raise_signal(signal.SIGALRM)
                        self.fail("expired watchdog must interrupt final hashing")
                    result = original_inventory(path, **kwargs)
                    now[0] += 61
                    return result

                with patch.object(coordinator.engine_build, "run_recipe", side_effect=build) as build_call, \
                        patch.object(coordinator.engine_benchmark, "run_served_experiment", side_effect=served) as served_call:
                    with patch.object(coordinator, "time", clock), \
                            patch.object(coordinator, "_inventory", side_effect=inventory):
                        report = self.run_coordinator()
                    self.assertEqual(build_call.call_count, 2)
                    served_call.assert_called_once()
                    self.assertEqual(len(final_inventories), 1, "failed hashing must never be retried")
                    self.assertFalse(report["ok"])
                    self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
                    self.assertFalse(report["accepted_optimization"])
                    self.assertFalse(report["accepted_engine_improvement"])
                    self.assertIsNone(report["confirmed_kernel_candidate"])
                    self.assertEqual(report["elapsed_seconds"], 61)
                    self.assertIn("time budget exhausted", json.dumps(report["errors"]))
                    if interrupted:
                        self.assertEqual(report["final_artifacts"], {})
                        self.assertFalse((self.output / "final").exists())
                        self.assertNotIn("engine", report)
                        self.assertNotIn("held_out", report)
                    else:
                        self.assertIn("engine/served/result.json", report["final_artifacts"])
                        self.assertFalse(report["engine"]["accepted_engine_improvement"])
                    self.requests.clear()
                    self.searches.clear()
                    build_call.reset_mock()
                    served_call.reset_mock()
                    self.assertEqual(self.run_coordinator(resume=True), report)
                    self.assertFalse(self.requests)
                    self.assertFalse(self.searches)
                    build_call.assert_not_called()
                    served_call.assert_not_called()


    def test_external_weights_have_separate_identity_and_output_limits(self):
        weights = self.root / "large-weights.bin"
        weights.write_bytes(b"w" * (5 * 1024**2))
        self.manifest["budgets"].update(generation_bytes=2 * 1024**2, iteration_bytes=4 * 1024**2,
                                       total_bytes=4 * 1024**2)
        self.manifest["proposer"]["artifacts"] = [self.ref(weights)]
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertLess(coordinator._size(self.output), weights.stat().st_size)
        self.assertEqual(report["identity"]["inputs"][str(weights)], self.ref(weights)["sha256"])

    def test_run_private_identity_cache_hashes_once_and_closes_pinned_files(self):
        artifact = self.root / "identity.bin"
        artifact.write_bytes(b"unchanged")
        with coordinator._InputIdentities() as cache:
            digest = cache.digest(artifact)
            with patch.object(coordinator.hashlib, "sha256", side_effect=AssertionError("unnecessary rehash")):
                self.assertEqual(cache.digest(artifact), digest)
                cache.check()
            stream = cache.files[artifact][0]
            self.assertFalse(stream.closed)
        self.assertTrue(stream.closed)

    def test_identity_cache_detects_mutation_even_with_restored_mtime(self):
        artifact = self.root / "identity.bin"
        artifact.write_bytes(b"original")
        info = artifact.stat()
        with coordinator._InputIdentities() as cache:
            cache.digest(artifact)
            artifact.write_bytes(b"modified")
            os.utime(artifact, ns=(info.st_atime_ns, info.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "identity drift"):
                cache.check()

    def test_identity_cache_detects_alias_retarget_with_old_file_unchanged(self):
        original, other, alias = (self.root / name for name in ("original.bin", "other.bin", "alias.bin"))
        original.write_bytes(b"same contents")
        other.write_bytes(b"same contents")
        alias.symlink_to(original)
        with coordinator._InputIdentities() as cache:
            cache.digest(alias)
            alias.unlink()
            alias.symlink_to(other)
            with self.assertRaisesRegex(ValueError, "path binding drift"):
                cache.check()

    def test_failed_training_round_cannot_displace_valid_finalist(self):
        def failed_second(request, result):
            if len(self.searches) == 2:
                result.update(ok=False, errors=["GPU lock timed out"])
                result["ranking"][0]["screening_speedup"] = 999
            return result
        self.result_override = failed_second
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertTrue(report["rounds"][1]["errors"])
        self.assertEqual([r.get("screen_only", False) for r in self.searches], [True, True, False])
        self.assertEqual(report["confirmed_kernel_candidate"], "r000-c01")
        self.assertFalse(report["accepted_optimization"])
        self.assertEqual(self.run_coordinator(resume=True), report)

    def test_unpublished_failure_blocks_finalization_even_with_a_clean_winner(self):
        def failed_second(request, result):
            if len(self.searches) == 2:
                result.update(ok=False, publication_complete=False, errors=["database publication failed"])
            return result
        self.result_override = failed_second
        report = self.run_coordinator()
        self.assertFalse(report["ok"])
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        self.assertIsNone(report["selected_finalist"])
        self.assertEqual(len(self.searches), 2)
        self.assertEqual(self.run_coordinator(resume=True), report)

    def test_operational_search_failure_is_not_reported_as_completed_no_gain(self):
        def failed(request, result):
            result.update(ok=False, confirmed_kernel_candidate=None, errors=["GPU lock timed out"])
            return result
        self.result_override = failed
        report = self.run_coordinator()
        self.assertFalse(report["ok"])
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        self.assertIsNone(report["selected_finalist"])
        self.assertEqual(len(self.searches), 2)
        self.assertIn("GPU lock timed out", json.dumps(report["rounds"]))
        self.assertEqual(self.run_coordinator(resume=True), report)

    def test_resume_rejects_forged_terminal_acceptance_without_new_work(self):
        self.run_coordinator()
        terminal = self.output / "optimization.json"
        report = json.loads(terminal.read_text())
        report.update(accepted_optimization=True, accepted_engine_improvement=True, verdict="SERVED_VERIFIED_FASTER")
        terminal.write_text(json.dumps(report))
        self.requests.clear()
        self.searches.clear()
        with self.assertRaisesRegex(ValueError, "acceptance decision drift"):
            self.run_coordinator(resume=True)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_resume_rejects_edited_round_ranking_without_new_work(self):
        original_atomic = coordinator._atomic

        def interrupt(path, value):
            original_atomic(path, value)
            if path.name == "round-000.json":
                raise KeyboardInterrupt()

        with patch.object(coordinator, "_atomic", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.run_coordinator()
        receipt_path = self.output / "round-000.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["attempts"][0]["screening_speedup"] = 9000
        receipt_path.write_text(json.dumps(receipt))
        self.requests.clear()
        self.searches.clear()
        with self.assertRaisesRegex(ValueError, "ranking/evidence decision drift"):
            self.run_coordinator(resume=True)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_readiness_retries_503_but_not_permanent_protocol_errors(self):
        directory = self.root / "readiness"
        directory.mkdir()
        server = coordinator._OwnedServer(self.manifest["proposer"], directory)
        server.process = SimpleNamespace(poll=lambda: None)
        server.started = time.monotonic()
        models = {"data": [{"id": "local-inkling"}]}
        ready = {"model": "local-inkling", "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                 "choices": [{"finish_reason": "stop", "message": {"content": "ready"}}]}
        responses = [coordinator.adapter._HTTPStatusError(503, b"warming"), models,
                     coordinator.adapter._HTTPStatusError(503, b"still warming"), models, ready]
        with patch.object(coordinator.adapter, "_owned_listener", return_value=True), \
                patch.object(coordinator, "_http", side_effect=responses) as http, \
                patch.object(coordinator.time, "sleep"):
            server.ready(time.monotonic() + 1, 4096)
        self.assertEqual(http.call_count, 5)
        self.assertTrue((directory / "warmup-000-request.json").exists())
        self.assertTrue((directory / "warmup-001-request.json").exists())
        for error in (coordinator.adapter._HTTPStatusError(404, b"missing"), ValueError("malformed JSON")):
            with patch.object(coordinator.adapter, "_owned_listener", return_value=True), \
                    patch.object(coordinator, "_http", side_effect=error) as http, self.assertRaises(ValueError):
                server.ready(time.monotonic() + 1, 4096)
            self.assertEqual(http.call_count, 1)

    def test_nonobject_warmup_retains_failure_and_reaps_real_owned_group(self):
        self.manifest["iterations"] = 1
        original_server = coordinator._OwnedServer
        servers = []

        class Server(original_server):
            def __init__(self, *args):
                super().__init__(*args)
                servers.append(self)

        def connection(payload):
            response = SimpleNamespace(status=200, read=lambda maximum: json.dumps(payload).encode())
            return nullcontext(SimpleNamespace(request=lambda *args, **kwargs: None, getresponse=lambda: response))

        for payload in (None, []):
            with self.subTest(payload=payload):
                self.output = self.root / ("null-warmup" if payload is None else "list-warmup")
                self.save_manifest()
                with patch.object(coordinator, "_OwnedServer", Server), \
                        patch.object(coordinator.adapter, "_port_free"), \
                        patch.object(coordinator.adapter, "_owned_listener", return_value=True), \
                        patch.object(coordinator.adapter, "http_transport", side_effect=[
                            connection({"data": [{"id": "local-inkling"}]}), connection(payload)]), \
                        patch.object(coordinator.capture_search, "run_capture_search") as gpu:
                    report = coordinator.run_optimization(self.path, self.output)
                gpu.assert_not_called()
                self.assertFalse(report["ok"])
                self.assertIn("warmup response must be an object", json.dumps(report))
                self.assertTrue(report["rounds"][0]["generation"]["owned_process_exited"])
                retained = self.output / "round-000" / "generation" / "warmup-000-response.json"
                self.assertEqual(json.loads(retained.read_text()), payload)
                server = servers[-1]
                self.assertTrue(server.stopped)
                self.assertIsNotNone(server.process.returncode)
                with self.assertRaises(ProcessLookupError):
                    os.killpg(server.process.pid, 0)
                self.assertEqual(self.run_coordinator(resume=True), report)

    def test_http_preserves_typed_503_and_bounded_response_evidence(self):
        response = SimpleNamespace(status=503, read=lambda maximum: b"warming")
        connection = SimpleNamespace(request=lambda *args, **kwargs: None, getresponse=lambda: response)
        destination = self.root / "503-response.json"
        endpoint = coordinator.adapter._endpoint(self.manifest["proposer"]["base_url"])
        with patch.object(coordinator.adapter, "http_transport", return_value=nullcontext(connection)):
            with self.assertRaises(coordinator.adapter._HTTPStatusError) as raised:
                coordinator._http(endpoint, "GET", "/models", None, time.monotonic() + 1, 4096, destination)
        self.assertEqual(raised.exception.status, 503)
        self.assertEqual(destination.read_bytes(), b"warming")

    def test_cancellation_stops_owned_server_before_waiting_for_workers(self):
        outer = self

        class Pool:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def submit(self, *args):
                def result():
                    raise ValueError("early resource budget cancellation")
                return SimpleNamespace(result=result)

            def __exit__(self, *args):
                outer.assertFalse(outer.alive, "server must stop before joining request workers")
                outer.events.append("workers-joined")

        with patch.object(coordinator, "ThreadPoolExecutor", Pool):
            report = self.run_coordinator()
        self.assertFalse(report["ok"])
        self.assertFalse(self.searches)
        self.assertEqual(self.events[:4], ["start", "model-ready", "stopped", "workers-joined"])


    def test_mixed_generation_failures_still_search_successful_candidates(self):
        def response(prompt, result):
            if prompt["proposal"] == 0:
                raise coordinator.adapter._HTTPStatusError(500, b"server error")
            return result

        self.response_override = response
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertTrue(self.searches)
        self.assertIn("generation request failed", json.dumps(report["rounds"]))

    def test_all_generation_failures_are_operational(self):
        def response(prompt, result):
            raise coordinator.adapter._HTTPStatusError(500, b"server error")

        self.response_override = response
        report = self.run_coordinator()
        self.assertFalse(report["ok"])
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        self.assertIsNone(report["selected_finalist"])
        self.assertFalse(self.searches)
        self.assertIn("generation request failed", json.dumps(report["rounds"]))

    def test_invalid_generated_function_is_rejection_not_operational_failure(self):
        def invalid_function(prompt, result):
            function = self.source.replace("x * 2.0f", "#include <bad>")
            result["choices"][0]["message"]["content"] = "```metal\n" + function + "\n```"
            return result

        self.response_override = invalid_function
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["verdict"], "NO_VERIFIED_GAIN")
        self.assertTrue(all(attempt["status"] == "rejected" for receipt in report["rounds"] for attempt in receipt["attempts"]))
        self.assertFalse(self.searches)

    def test_replay_waits_for_post_generation_cooldown(self):
        states = iter([{"thermal": "serious", "low_power": False},
                       {"thermal": "critical", "low_power": False}])

        def host_state():
            self.assertFalse(self.alive)
            return next(states, {"thermal": "nominal", "low_power": False})

        self.host_state = host_state
        with patch.object(coordinator.time, "sleep") as sleep:
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(sleep.call_count, 2)
        evidence = json.loads((self.output / "round-000" / "search" / "attempt-000" / "thermal-readiness.json").read_text())
        self.assertTrue(evidence["ready"])
        self.assertEqual(evidence["initial"]["thermal"], "serious")
        self.assertEqual(evidence["last"]["thermal"], "nominal")
        self.assertEqual(self.run_coordinator(resume=True), report)

    def test_unavailable_or_low_power_state_prevents_replay(self):
        for state in ({"thermal": "unavailable", "low_power": None},
                      {"thermal": "nominal", "low_power": True}):
            with self.subTest(state=state):
                self.output = self.root / ("thermal-" + state["thermal"])
                self.host_state = lambda: state
                report = self.run_coordinator()
                self.assertFalse(report["ok"])
                self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
                self.assertFalse(self.searches)
                self.assertEqual(self.run_coordinator(resume=True), report)

    def test_thermal_wait_is_bounded_and_records_timeout(self):
        now = [0.0]
        budget = SimpleNamespace(deadline=3.0, check=lambda: None, save=coordinator._atomic)
        clock = SimpleNamespace(monotonic=lambda: now[0],
                                sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
        with patch.object(coordinator, "time", clock), patch.object(
                coordinator.engine_benchmark, "host_state", return_value={"thermal": "serious", "low_power": False}):
            with self.assertRaisesRegex(TimeoutError, "thermal readiness"):
                coordinator._await_nominal(self.root, budget, 3.0)
        evidence = json.loads((self.root / "thermal-readiness.json").read_text())
        self.assertFalse(evidence["ready"])
        self.assertEqual(evidence["elapsed_seconds"], 2.0)
        self.assertEqual(evidence["last"]["thermal"], "serious")

    @staticmethod
    def thermal_failure(request, result):
        result.update(ranking=[], confirmed_kernel_candidate=None)
        for candidate in result["candidates"]:
            candidate["ok"] = False
            for case in candidate["cases"]:
                case.update(ok=False, errors=["non-nominal GPU thermal state"], retryable_thermal=True)
        return result

    def test_thermal_invalid_measurement_retries_same_batch_after_cooldown(self):
        self.manifest["iterations"] = 1
        self.result_override = lambda request, result: (
            self.thermal_failure(request, result) if len(self.searches) == 1 else result)
        states = iter([{"thermal": "nominal", "low_power": False},
                       {"thermal": "serious", "low_power": False}])
        self.host_state = lambda: next(states, {"thermal": "nominal", "low_power": False})
        with patch.object(coordinator.time, "sleep") as sleep:
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(self.searches), 3)  # Invalid training, cooled training, held-out.
        self.assertEqual(self.searches[0]["candidates"], self.searches[1]["candidates"])
        self.assertEqual(sleep.call_count, 1)
        first = self.output / "round-000" / "search" / "attempt-000" / "replay" / "search.json"
        self.assertTrue(coordinator._thermal_retryable(json.loads(first.read_text())))
        self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertEqual(len(self.searches), 3)

    def test_thermal_failure_is_retried_beside_an_ordinary_failure(self):
        self.manifest["iterations"] = 1
        for hot, searches in ((1, 3), (3, 4)):  # Training attempts, then held-out.
            with self.subTest(hot_attempts=hot):
                self.output = self.root / f"mixed-{hot}"
                self.searches.clear()

                def result_override(request, result):
                    if len(request["candidates"]) < 2:
                        return result
                    failed = [(result["candidates"][0], {"errors": ["correctness failed"]})]
                    if len(self.searches) <= hot:
                        failed.append((result["candidates"][1], {"errors": ["non-nominal GPU thermal state"],
                                                                 "retryable_thermal": True}))
                    for candidate, failure in failed:
                        candidate["ok"] = False
                        candidate["cases"][0].update(ok=False, **failure)
                        result["ranking"] = [row for row in result["ranking"] if row["id"] != candidate["id"]]
                    return result

                self.manifest["candidates_per_iteration"] = 3
                self.result_override = result_override
                report = self.run_coordinator()
                self.assertTrue(report["ok"], report)
                self.assertEqual(len(self.searches), searches)
                ranked = [row["id"] for row in report["rounds"][0]["attempts"] if "screening_speedup" in row]
                self.assertEqual(ranked, ["r000-c01", "r000-c02"] if hot == 1 else ["r000-c02"])
                self.assertEqual(self.run_coordinator(resume=True), report)
                self.assertEqual(len(self.searches), searches)

    def test_heat_does_not_buy_a_failed_finalist_another_held_out_run(self):
        """The finalist is wrong in one held-out case; the hot second case cannot change that."""
        self.manifest["iterations"] = 1

        def result_override(request, result):
            if len(request["candidates"]) == 1 and len(self.searches) == 2:
                result["confirmed_kernel_candidate"] = None
                result["confirmation"] = [
                    {"case_id": "wrong", "ok": False, "error": "correctness failed"},
                    {"case_id": "hot", "ok": False, "error": "non-nominal GPU thermal state", "retryable_thermal": True}]
            return result

        self.result_override = result_override
        report = self.run_coordinator()
        self.assertEqual(len(self.searches), 2)
        self.assertEqual((report["ok"], report["verdict"]), (True, "NO_VERIFIED_GAIN"), report["errors"])
        self.assertEqual(self.run_coordinator(resume=True), report)

    def test_mixed_batch_is_kept_when_there_is_no_time_for_another_attempt(self):
        self.manifest.update(iterations=1, candidates_per_iteration=3)
        self.manifest["budgets"].update(generation_seconds=1, iteration_seconds=5)

        def result_override(request, result):
            if len(request["candidates"]) > 1:
                time.sleep(3)
                for index, failure in enumerate(({"errors": ["correctness failed"]},
                                                 {"errors": ["non-nominal GPU thermal state"], "retryable_thermal": True})):
                    result["candidates"][index]["ok"] = False
                    result["candidates"][index]["cases"][0].update(ok=False, **failure)
                result["ranking"] = [row for row in result["ranking"] if row["id"].endswith("c02")]
            return result

        self.result_override = result_override
        report = self.run_coordinator()
        self.assertEqual(report["rounds"][0]["errors"], [])
        ranked = [row["id"] for row in report["rounds"][0]["attempts"] if "screening_speedup" in row]
        self.assertEqual(ranked, ["r000-c02"])
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(self.run_coordinator(resume=True), report)

    def test_valid_slow_and_incorrect_measurements_are_not_retried(self):
        self.manifest["iterations"] = 1
        for incorrect in (False, True):
            with self.subTest(incorrect=incorrect):
                self.output = self.root / ("incorrect" if incorrect else "slow")
                self.searches.clear()

                def result_override(request, result):
                    result.update(ranking=[], confirmed_kernel_candidate=None)
                    for candidate in result["candidates"]:
                        candidate["ok"] = not incorrect
                        for case in candidate["cases"]:
                            case.update(ok=not incorrect, screening_speedup=0.9,
                                        errors=["correctness failed"] if incorrect else [])
                    return result

                self.result_override = result_override
                report = self.run_coordinator()
                self.assertEqual(len(self.searches), 1)
                self.assertFalse(report["accepted_optimization"])

    def test_repeated_thermal_invalidity_fails_with_all_attempts_retained(self):
        self.manifest["iterations"] = 1
        self.result_override = self.thermal_failure
        report = self.run_coordinator()
        self.assertFalse(report["ok"])
        self.assertEqual(len(self.searches), 3)
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        self.assertEqual(len(list((self.output / "round-000" / "search").glob("attempt-*/replay/search.json"))), 3)
        self.assertEqual(self.run_coordinator(resume=True), report)

    def finalization_references(self, benchmark_value):
        refs = {}
        for name, value in (("recipe", {}), ("candidate_manifest", {}), ("benchmark", benchmark_value)):
            path = self.root / (name + "-fixture.json")
            path.write_text(json.dumps(value))
            refs[name] = self.ref(path)
        return {**refs, "overlay_target": "baseline.metal",
                "preimage_sha256": self.manifest["target"]["source"]["sha256"]}

    def test_nested_served_weight_identity_is_not_limited_by_generated_storage(self):
        weights = self.root / "served-weights.bin"
        weights.write_bytes(b"w" * (5 * 1024**2))
        self.manifest["budgets"].update(generation_bytes=2 * 1024**2, iteration_bytes=4 * 1024**2,
                                       total_bytes=4 * 1024**2)
        self.manifest["finalization"] = self.finalization_references({"model_artifacts": [self.ref(weights)]})
        self.save_manifest()
        with coordinator._InputIdentities() as cache:
            manifest, _, _ = coordinator._load(self.path, cache)
            inputs = coordinator._inputs(manifest, cache)
        self.assertEqual(inputs[str(weights)], self.ref(weights)["sha256"])
        self.assertFalse(self.output.exists())

    def test_finalization_subprocess_failure_publishes_terminal_failure(self):
        # A build step exceeding its timeout raises subprocess.TimeoutExpired, which
        # is neither OSError nor TimeoutError; it must still yield a terminal receipt.
        self.manifest["finalization"] = self.finalization_references({})
        for error in (subprocess.TimeoutExpired(["cmake", "--build"], 600),
                      subprocess.CalledProcessError(1, ["ps"])):
            with self.subTest(error=type(error).__name__):
                if self.output.exists():
                    shutil.rmtree(self.output)
                self.requests.clear()
                self.searches.clear()
                with patch.object(coordinator, "_finalize", side_effect=error):
                    report = self.run_coordinator()
                self.assertFalse(report["ok"])
                self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
                self.assertFalse(report["accepted_optimization"])
                self.assertTrue((self.output / "optimization.json").is_file())
                self.requests.clear()
                self.searches.clear()
                self.assertEqual(self.run_coordinator(resume=True), report)
                self.assertFalse(self.requests)

    def test_pruned_final_budget_failure_resumes_without_stale_success_metadata(self):
        self.manifest["budgets"].update(generation_bytes=2 * 1024**2, iteration_bytes=4 * 1024**2,
                                       total_bytes=4 * 1024**2)
        self.manifest["finalization"] = self.finalization_references({})

        def oversized(manifest, finalist, directory, budget):
            directory.mkdir()
            (directory / "oversized-build.bin").write_bytes(b"x" * (4 * 1024**2))
            return {"accepted_engine_improvement": True, "verdict": "SERVED_VERIFIED_FASTER",
                    "receipt": str(directory / "served" / "result.json")}

        with patch.object(coordinator, "_finalize", side_effect=oversized):
            report = self.run_coordinator()
        self.assertFalse(report["ok"])
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        self.assertNotIn("held_out", report)
        self.assertNotIn("engine", report)
        self.assertFalse((self.output / "final").exists())
        self.assertLessEqual(coordinator._size(self.output), self.manifest["budgets"]["total_bytes"])
        self.requests.clear()
        self.searches.clear()
        self.assertEqual(self.run_coordinator(resume=True), report)
        self.assertFalse(self.requests)
        self.assertFalse(self.searches)

    def test_wrong_manifest_resume_does_not_mutate_leftover_marker(self):
        original_atomic = coordinator._atomic
        def fail_checkpoint(path, value):
            if path.name == "elapsed-000.json":
                raise OSError("crash before elapsed")
            original_atomic(path, value)
            if path.name == "round-000.json":
                raise KeyboardInterrupt()
        with patch.object(coordinator, "_atomic", side_effect=fail_checkpoint):
            with self.assertRaises(OSError):
                self.run_coordinator()
        marker = self.output / "active-elapsed.json"
        self.assertTrue(marker.is_file())
        before = marker.read_bytes()
        other = self.root / "other-manifest.json"
        altered = copy.deepcopy(self.manifest)
        altered["iterations"] = 3
        other.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "identity drift"):
            coordinator.run_optimization(other, self.output, resume=True)
        self.assertEqual(marker.read_bytes(), before)
        self.assertEqual(list(self.output.glob("elapsed-*.json")), [])

    def test_mid_round_generation_resume_reuses_completed_responses_and_refuses_mid_search(self):
        self.manifest.update(iterations=1, candidates_per_iteration=4)
        self.manifest["proposer"]["concurrency"] = 1
        def interrupt_on_third(prompt, result):
            if prompt["proposal"] >= 2:
                raise KeyboardInterrupt()
            return result
        self.response_override = interrupt_on_third
        with self.assertRaises(KeyboardInterrupt):
            self.run_coordinator()
        self.assertTrue((self.output / "round-000" / "generation" / "r000-c00-response.json").is_file())
        self.assertTrue((self.output / "round-000" / "generation" / "r000-c01-response.json").is_file())
        self.assertFalse((self.output / "round-000" / "search").exists())

        self.response_override = None
        self.requests.clear()
        report = self.run_coordinator(resume=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(report["rounds"][0]["counts"]["attempted"], 4)

        search_root = self.root / "mid-search-run"
        self.output = search_root
        self.manifest.update(iterations=1, candidates_per_iteration=2)
        with patch.object(coordinator, "_run_search", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                self.run_coordinator()
        (search_root / "round-000" / "search").mkdir(exist_ok=True)
        with self.assertRaisesRegex(ValueError, "unfinished round cannot be resumed"):
            self.run_coordinator(resume=True)

    def test_replay_source_decouples_jit_replay_from_repo_overlay_and_relative_diagnostics(self):
        self.manifest.update(iterations=1, candidates_per_iteration=2)
        jit_prefix = "#include <metal_stdlib>\n#include <metal_math>\nusing namespace metal;\n"
        jit_suffix = "\n// JIT instantiation\n"
        jit_text = jit_prefix + self.source + jit_suffix
        jit_path = self.root / "captured_jit.metal"
        jit_path.write_text(jit_text)
        orig_span = self.manifest["scope"]["spans"][0]
        shift = len(jit_prefix)
        self.manifest["target"]["replay_source"] = {"path": str(jit_path), "sha256": coordinator._sha(jit_path.read_bytes())}
        self.manifest["target"]["replay_scope"] = {
            "spans": [{"start": orig_span["start"] + shift, "end": orig_span["end"] + shift}],
            "max_source_bytes": 65536,
        }
        tu = self.root / "wrapper.metal"
        tu.write_text('#include "baseline.metal"\n')
        self.manifest["diagnostics"] = {
            "include_dirs": ["."], "function": "scale", "metal_std": "metal3.1",
            "translation_unit": {"path": "wrapper.metal", "sha256": coordinator._sha(tu.read_bytes())},
            "target_file": "baseline.metal", "defines": ["BM=16"],
        }
        seen_diag = []
        fake_air = SimpleNamespace(available=True, barriers_total=0, barriers_in_loop=0, device_barriers=0,
                                   est_live_regs_32b=16, bank_conflict_arrays=[], max_loop_depth=1,
                                   loop_vec_coalesced_loads=1, loop_scalar_coalesced_loads=0,
                                   loop_strided_or_gather_loads=0, loop_uniform_bytes_per_iter=0,
                                   loop_coalesced_bytes_per_iter=16, loop_gather_bytes_per_iter=0,
                                   loop_store_bytes_per_iter=16, loop_fp32_ops=4, loop_fp16_bf16_ops=0,
                                   loop_tg_loads=0, loop_tg_stores=0)
        def fake_air_evidence(source_path, **kwargs):
            seen_diag.append((Path(source_path), kwargs))
            return {"ok": True, "air": fake_air}
        with patch.object(coordinator.engine_diagnostics, "air_evidence", side_effect=fake_air_evidence):
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertTrue(seen_diag)
        self.assertEqual(seen_diag[0][1]["translation_unit"], str(tu.resolve()))
        self.assertEqual(seen_diag[0][1]["target_file"], "baseline.metal")
        self.assertEqual(seen_diag[0][1]["defines"], ["BM=16"])
        self.assertEqual(seen_diag[0][1]["include_dirs"], [str(self.root.resolve())])
        attempt = report["rounds"][0]["attempts"][0]
        self.assertTrue(attempt["candidate"]["source"]["path"].endswith("-replay.metal"))
        self.assertIn("#include <metal_math>", Path(attempt["candidate"]["source"]["path"]).read_text())
        self.assertIn("overlay_source", attempt)
        self.assertNotIn("#include <metal_math>", Path(attempt["overlay_source"]["path"]).read_text())

        bad_jit = self.root / "bad_jit.metal"
        bad_jit.write_text(jit_text.replace("2.0f", "9.0f"))
        self.manifest["target"]["replay_source"] = {"path": str(bad_jit), "sha256": coordinator._sha(bad_jit.read_bytes())}
        self.output = self.root / "bad-replay-run"
        with self.assertRaisesRegex(ValueError, "replay_source target function differs"):
            self.run_coordinator()


    def test_owned_server_mid_round_resume_rotates_log_and_warmup_and_heartbeats(self):
        with tempfile.TemporaryDirectory() as directory:
            gen = Path(directory)
            (gen / "server.log").write_bytes(b"first-run\n")
            (gen / "warmup-000-request.json").write_bytes(b"{}")
            (gen / "warmup-000-response.json").write_bytes(b"{}")
            proposer = {
                "base_url": "http://127.0.0.1:18080/v1",
                "model": "local-inkling",
                "launch": {"argv": ["true"], "cwd": directory, "environment": {}},
            }
            server = coordinator._OwnedServer(proposer, gen)
            server.resume = True
            heartbeats = []
            server.heartbeat = lambda: heartbeats.append(1)
            fake_proc = SimpleNamespace(pid=99999, poll=lambda: None, wait=lambda timeout=None: 0, returncode=0)
            def fake_http(endpoint, method, suffix, body, deadline, maximum, destination=None):
                if suffix == "/models":
                    return {"data": [{"id": "local-inkling"}]}
                if destination is not None:
                    destination.write_bytes(b'{"choices":[]}')
                return {"model": "local-inkling", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
            with patch.object(coordinator.adapter, "_port_free"), \
                 patch.object(coordinator.adapter, "_owned_listener", return_value=True), \
                 patch.object(coordinator.adapter, "_completion"), \
                 patch.object(coordinator, "_http", side_effect=fake_http), \
                 patch.object(coordinator.subprocess, "Popen", return_value=fake_proc), \
                 patch.object(coordinator.os, "killpg", side_effect=ProcessLookupError):
                with server:
                    server.ready(time.monotonic() + 10.0, 1024 * 1024)
            self.assertTrue((gen / "server-resume-000.log").is_file())
            self.assertTrue((gen / "warmup-001-request.json").is_file())
            self.assertTrue((gen / "warmup-001-response.json").is_file())
            self.assertTrue(heartbeats)

    def test_tampered_mid_round_resume_aborts_without_writing_receipts(self):
        self.manifest.update(iterations=1, candidates_per_iteration=2)
        self.manifest["proposer"]["concurrency"] = 1
        def interrupt_on_second(prompt, result):
            if prompt["proposal"] >= 1:
                raise KeyboardInterrupt()
            return result
        self.response_override = interrupt_on_second
        with self.assertRaises(KeyboardInterrupt):
            self.run_coordinator()
        req0 = self.output / "round-000" / "generation" / "r000-c00-request.json"
        tampered = json.loads(req0.read_text())
        tampered["seed"] = 999999
        req0.write_text(json.dumps(tampered))
        self.response_override = None
        with self.assertRaisesRegex(ValueError, "request identity drift"):
            self.run_coordinator(resume=True)
        self.assertFalse((self.output / "round-000.json").exists())
        self.assertFalse((self.output / "optimization.json").exists())

    def test_wrong_manifest_clean_resume_does_not_create_elapsed_checkpoint(self):
        self.manifest.update(iterations=1, candidates_per_iteration=1)
        self.run_coordinator()
        self.assertFalse((self.output / "active-elapsed.json").exists())
        before = sorted(p.name for p in self.output.glob("elapsed-*.json"))
        other = self.root / "wrong-clean-resume.json"
        altered = copy.deepcopy(self.manifest)
        altered["iterations"] = 2
        other.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "identity drift"):
            coordinator.run_optimization(other, self.output, resume=True)
        after = sorted(p.name for p in self.output.glob("elapsed-*.json"))
        self.assertEqual(before, after)

    def test_verify_receipt_rejects_mismatched_overlay_body_under_replay_source(self):
        self.manifest.update(iterations=1, candidates_per_iteration=1)
        jit_text = "#include <metal_math>\n" + self.source
        jit_path = self.root / "jit_check.metal"
        jit_path.write_text(jit_text)
        open_brace = jit_text.index("{") + 1
        close_brace = jit_text.rindex("}")
        self.manifest["target"]["replay_source"] = {"path": str(jit_path), "sha256": coordinator._sha(jit_path.read_bytes())}
        self.manifest["target"]["replay_scope"] = {"spans": [{"start": open_brace, "end": close_brace}], "max_source_bytes": 10000}
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        # Tamper overlay_source file + round receipt sha256 + artifacts to point to different body
        round_dir = self.output / "round-000"
        receipt_path = self.output / "round-000.json"
        receipt = json.loads(receipt_path.read_text())
        overlay_path = Path(receipt["attempts"][0]["overlay_source"]["path"])
        before = overlay_path.read_text()
        mutated = before.replace("0.0f", "7.0f")
        self.assertNotEqual(before, mutated)
        overlay_path.write_text(mutated)
        receipt["attempts"][0]["overlay_source"]["sha256"] = coordinator._sha(overlay_path.read_bytes())
        receipt["artifacts"] = coordinator._inventory(round_dir)
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "function body mismatch"):
            self.run_coordinator(resume=True)

    def test_multispan_proposal_runs_end_to_end_and_resumes_cleanly(self):
        multi = (
            "static inline float helper_load(device const float* p, uint i) {\n"
            "    return p[i] * 1.0f;\n"
            "}\n\n"
            "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    float x = helper_load(out, i);\n"
            "    out[i] = x * 2.0f;\n"
            "}\n"
        )
        source_path = self.root / "baseline.metal"
        source_path.write_text(multi)
        self.source = multi
        h_open = multi.index("{") + 1
        h_close = multi.index("}")
        k_open = multi.index("{", h_close) + 1
        k_close = multi.rindex("}")
        self.manifest["target"]["source"] = self.ref(source_path)
        self.manifest["scope"]["spans"] = [
            {"start": h_open, "end": h_close},
            {"start": k_open, "end": k_close},
        ]
        self.manifest.update(iterations=2, candidates_per_iteration=1)

        def multi_reply(prompt, result):
            idx = prompt["iteration"]
            block1 = (
                "static inline float helper_load(device const float* p, uint i) {\n"
                f"    return p[i] + {idx}.0f * 0.0f;\n"
                "}"
            )
            block2 = (
                "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
                "    float x = helper_load(out, i);\n"
                f"    out[i] = (x + x) + {idx}.0f * 0.0f;\n"
                "}"
            )
            content = f"```metal\n{block1}\n```\n\n```metal\n{block2}\n```"
            result["choices"][0]["message"]["content"] = content
            return result

        self.response_override = multi_reply
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["verdict"], "HELD_OUT_REPLAY_CONFIRMED")
        # Round 1 prompt must carry both updated functions from round 0 best
        r1_prompt = self.requests[-1]["messages"][-1]["content"]
        self.assertIn("helper_load", r1_prompt)
        self.assertIn("kernel void scale", r1_prompt)
        self.assertIn("x + x", r1_prompt)
        # Resume after completion must verify both round receipts and terminal without re-running
        calls_before = len(self.requests)
        resumed = self.run_coordinator(resume=True)
        self.assertEqual(resumed["verdict"], report["verdict"])
        self.assertEqual(len(self.requests), calls_before)

    def test_search_math_mode_and_tolerance_propagate_and_guard_receipts(self):
        self.manifest.update(iterations=1, candidates_per_iteration=1)
        tol = {"buffers": {"0": {"dtype": "bf16", "atol": 1e-2, "rtol": 1e-2, "max_ulp": 2}}}
        self.manifest["search"]["math_mode"] = "relaxed"
        self.manifest["search"]["tolerance"] = tol
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["correctness_mode"], "typed_tolerance")
        self.assertEqual(report["math_mode"], "relaxed")
        self.assertEqual(report["tolerance"], tol)
        self.assertTrue(any("Typed numeric tolerance" in item for item in report["limitations"]))
        # Both round search and held-out search received exact math_mode and tolerance
        self.assertEqual(len(self.searches), 2)
        for req in self.searches:
            self.assertEqual(req["math_mode"], "relaxed")
            self.assertEqual(req["tolerance"], tol)
        # 1. Tampering round-000/search-manifest.json alone must fail thermal retry request check
        req_path = self.output / "round-000" / "search-manifest.json"
        attempt_req_path = self.output / "round-000" / "search" / "attempt-000" / "search-manifest.json"
        receipt_path = self.output / "round-000.json"
        orig_req = req_path.read_bytes()
        orig_attempt_req = attempt_req_path.read_bytes()
        orig_receipt = receipt_path.read_bytes()

        tampered = json.loads(orig_req)
        tampered["math_mode"] = "fast"
        req_path.write_text(json.dumps(tampered))
        receipt = json.loads(orig_receipt)
        receipt["artifacts"] = coordinator._inventory(self.output / "round-000")
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "thermal retry changed the frozen search request"):
            self.run_coordinator(resume=True)

        # 2. Tampering both round-000/search-manifest.json and attempt-000/search-manifest.json
        #    must fail round decision drift check
        tampered_attempt = json.loads(orig_attempt_req)
        tampered_attempt["math_mode"] = "fast"
        attempt_req_path.write_text(json.dumps(tampered_attempt))
        receipt = json.loads(orig_receipt)
        receipt["artifacts"] = coordinator._inventory(self.output / "round-000")
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "decision drift"):
            self.run_coordinator(resume=True)

        # 3. Restore round-000 and tamper terminal optimization.json tolerance / math_mode
        req_path.write_bytes(orig_req)
        attempt_req_path.write_bytes(orig_attempt_req)
        receipt_path.write_bytes(orig_receipt)
        term_path = self.output / "optimization.json"
        orig_term = term_path.read_bytes()

        term_tol = json.loads(orig_term)
        term_tol["tolerance"] = {"buffers": {"0": {"dtype": "bf16", "atol": 0.5, "rtol": 0.5, "max_ulp": 2}}}
        term_path.write_text(json.dumps(term_tol))
        with self.assertRaisesRegex(ValueError, "terminal tolerance drift"):
            self.run_coordinator(resume=True)

        term_mm = json.loads(orig_term)
        term_mm["math_mode"] = "fast"
        term_path.write_text(json.dumps(term_mm))
        with self.assertRaisesRegex(ValueError, "terminal math_mode drift"):
            self.run_coordinator(resume=True)

        term_path.write_bytes(orig_term)
        resumed = self.run_coordinator(resume=True)
        self.assertEqual(resumed["verdict"], report["verdict"])

    def test_multispan_partial_edit_in_round1_preserves_round0_win(self):
        multi = (
            "static inline float helper_load(device const float* p, uint i) {\n"
            "    return p[i] * 1.0f;\n"
            "}\n\n"
            "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    float x = helper_load(out, i);\n"
            "    out[i] = x * 2.0f;\n"
            "}\n"
        )
        source_path = self.root / "baseline.metal"
        source_path.write_text(multi)
        self.source = multi
        h_open, h_close = multi.index("{") + 1, multi.index("}")
        k_open, k_close = multi.index("{", h_close) + 1, multi.rindex("}")
        self.manifest["target"]["source"] = self.ref(source_path)
        self.manifest["scope"]["spans"] = [
            {"start": h_open, "end": h_close},
            {"start": k_open, "end": k_close},
        ]
        jit_prefix = "#include <metal_math>\n"
        jit_text = jit_prefix + multi
        jit_path = self.root / "jit_multi.metal"
        jit_path.write_text(jit_text)
        shift = len(jit_prefix)
        self.manifest["target"]["replay_source"] = self.ref(jit_path)
        self.manifest["target"]["replay_scope"] = {
            "spans": [
                {"start": h_open + shift, "end": h_close + shift},
                {"start": k_open + shift, "end": k_close + shift},
            ],
            "max_source_bytes": 65536,
        }
        self.manifest.update(iterations=2, candidates_per_iteration=1)

        def partial_replies(prompt, result):
            if prompt["iteration"] == 0:
                block = (
                    "static inline float helper_load(device const float* p, uint i) {\n"
                    "    return p[i] + 0.0f;\n"
                    "}"
                )
            else:
                block = (
                    "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
                    "    float x = helper_load(out, i);\n"
                    "    out[i] = x + x;\n"
                    "}"
                )
            result["choices"][0]["message"]["content"] = f"```metal\n{block}\n```"
            return result

        self.response_override = partial_replies
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        r1_overlay = (self.output / "round-001" / "r001-c00.metal").read_text()
        r1_replay = (self.output / "round-001" / "r001-c00-replay.metal").read_text()
        for text in (r1_overlay, r1_replay):
            self.assertIn("p[i] + 0.0f", text)
            self.assertIn("x + x", text)
        self.assertIn("#include <metal_math>", r1_replay)
        self.assertNotIn("#include <metal_math>", r1_overlay)
        resumed = self.run_coordinator(resume=True)
        self.assertEqual(resumed["verdict"], report["verdict"])

    def test_multispan_untouched_baseline_with_typedef_and_backtick_comment_survives_round1(self):
        multi = (
            "static inline float helper_load(device const float* p, uint i) {\n"
            "    // example ``` fenced comment in untouched baseline\n"
            "    typedef float elem_t;\n"
            "    elem_t v = p[i];\n"
            "    return v;\n"
            "}\n\n"
            "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    float x = helper_load(out, i);\n"
            "    out[i] = x * 2.0f;\n"
            "}\n"
        )
        source_path = self.root / "baseline.metal"
        source_path.write_text(multi)
        self.source = multi
        h_open, h_close = multi.index("{") + 1, multi.index("}")
        k_open, k_close = multi.index("{", h_close) + 1, multi.rindex("}")
        self.manifest["target"]["source"] = self.ref(source_path)
        self.manifest["scope"]["spans"] = [
            {"start": h_open, "end": h_close},
            {"start": k_open, "end": k_close},
        ]
        self.manifest.update(iterations=2, candidates_per_iteration=1)

        def edit_scale_only(prompt, result):
            idx = prompt["iteration"]
            block = (
                "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
                "    float x = helper_load(out, i);\n"
                f"    out[i] = (x + x) + {idx}.0f * 0.0f;\n"
                "}"
            )
            result["choices"][0]["message"]["content"] = f"```metal\n{block}\n```"
            return result

        self.response_override = edit_scale_only
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(report["rounds"]), 2)
        self.assertEqual(report["rounds"][1]["counts"]["ranked"], 1)
        r1_text = (self.output / "round-001" / "r001-c00.metal").read_text()
        self.assertIn("typedef float elem_t;", r1_text)
        self.assertIn("+ 1.0f * 0.0f", r1_text)

    def test_multispan_partial_edit_replay_source_with_different_comments_resumes_cleanly(self):
        overlay_multi = (
            "static inline float helper_load(device const float* p, uint i) {\n"
            "    // repo helper comment\n"
            "    return p[i] * 1.0f;\n"
            "}\n\n"
            "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    float x = helper_load(out, i);\n"
            "    out[i] = x * 2.0f;\n"
            "}\n"
        )
        replay_multi = (
            "#include <metal_math>\n"
            "static inline float helper_load(device const float* p, uint i) {\n"
            "  return p[i] * 1.0f;\n"
            "}\n\n"
            "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "  float x = helper_load(out, i);\n"
            "  out[i] = x * 2.0f;\n"
            "}\n"
        )
        source_path = self.root / "baseline.metal"
        source_path.write_text(overlay_multi)
        jit_path = self.root / "jit_comments.metal"
        jit_path.write_text(replay_multi)
        self.source = overlay_multi
        oh_open, oh_close = overlay_multi.index("{") + 1, overlay_multi.index("}")
        ok_open, ok_close = overlay_multi.index("{", oh_close) + 1, overlay_multi.rindex("}")
        rh_open, rh_close = replay_multi.index("{") + 1, replay_multi.index("}")
        rk_open, rk_close = replay_multi.index("{", rh_close) + 1, replay_multi.rindex("}")
        self.manifest["target"]["source"] = self.ref(source_path)
        self.manifest["scope"]["spans"] = [
            {"start": oh_open, "end": oh_close},
            {"start": ok_open, "end": ok_close},
        ]
        self.manifest["target"]["replay_source"] = self.ref(jit_path)
        self.manifest["target"]["replay_scope"] = {
            "spans": [
                {"start": rh_open, "end": rh_close},
                {"start": rk_open, "end": rk_close},
            ],
            "max_source_bytes": 65536,
        }
        self.manifest.update(iterations=1, candidates_per_iteration=1)

        def edit_scale_only(prompt, result):
            block = (
                "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
                "    float x = helper_load(out, i);\n"
                "    out[i] = x + x;\n"
                "}"
            )
            result["choices"][0]["message"]["content"] = f"```metal\n{block}\n```"
            return result

        self.response_override = edit_scale_only
        report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        resumed = self.run_coordinator(resume=True)
        self.assertEqual(resumed["verdict"], report["verdict"])

        # Tampering the untouched span in ONLY overlay must still be rejected
        round_dir = self.output / "round-000"
        receipt_path = self.output / "round-000.json"
        receipt = json.loads(receipt_path.read_text())
        overlay_path = Path(receipt["attempts"][0]["overlay_source"]["path"])
        overlay_path.write_text(overlay_path.read_text().replace("1.0f", "3.0f"))
        receipt["attempts"][0]["overlay_source"]["sha256"] = coordinator._sha(overlay_path.read_bytes())
        receipt["artifacts"] = coordinator._inventory(round_dir)
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "function body mismatch"):
            self.run_coordinator(resume=True)

    def test_diagnostics_fast_math_and_discover_helpers_validated_and_forwarded(self):
        self.manifest.update(iterations=1, candidates_per_iteration=1)
        inc = self.root / "inc"
        inc.mkdir()
        self.manifest["diagnostics"] = {
            "include_dirs": [str(inc)],
            "function": "scale",
            "metal_std": "metal3.2",
            "fast_math": False,
            "discover_helpers": False,
        }
        seen = []

        def fake_air(path, **kwargs):
            seen.append((path, kwargs))
            return {"ok": False, "error": "stubbed"}

        with patch.object(coordinator.engine_diagnostics, "air_evidence", side_effect=fake_air):
            report = self.run_coordinator()
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0][1]["fast_math"], False)
        self.assertIs(seen[0][1]["discover_helpers"], False)
        # Non-boolean fast_math must be rejected at manifest load
        self.manifest["diagnostics"]["fast_math"] = "false"
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "fast_math must be a boolean"):
            coordinator._load(self.path)


class LocalTokenizerCountTests(unittest.TestCase):
    def test_token_count_is_ids_not_mapping_keys(self):
        class Tokenizer:
            chat_template = "local template"

            def __init__(self):
                self.calls = []

            def apply_chat_template(self, messages, **kwargs):
                self.calls.append((messages, kwargs))
                ids = list(range(42))
                return ids if kwargs.get("return_dict") is False else {"input_ids": ids, "attention_mask": [1] * len(ids)}

            def encode(self, text, add_special_tokens=False):
                self.calls.append((text, add_special_tokens))
                return [42, 43, 44]

        tokenizer = Tokenizer()
        factory = SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoTokenizer=factory)}):
            counter = coordinator._token_counter({"tokenizer": "/local/model"})
            self.assertEqual(counter([{"role": "user", "content": "kernel"}]), 42)
            self.assertEqual(counter([{"role": "user", "content": "kernel"},
                                      {"role": "assistant", "content": "```metal\n"}],
                                     reasoning_effort="none", continue_final_message=True), 45)
        template_calls = [call for call in tokenizer.calls if isinstance(call[0], list)]
        self.assertTrue(all(call[1]["add_generation_prompt"] is True for call in template_calls))
        self.assertEqual(template_calls[-1][0], [{"role": "user", "content": "kernel"}])
        self.assertIn(("```metal", False), tokenizer.calls)

    def test_empty_token_sequence_cannot_bypass_prompt_budget(self):
        tokenizer = SimpleNamespace(chat_template="local", apply_chat_template=lambda *args, **kwargs: [])
        factory = SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoTokenizer=factory)}):
            counter = coordinator._token_counter({"tokenizer": "/local/model"})
            with self.assertRaisesRegex(ValueError, "nonempty flat token-ID"):
                counter([{"role": "user", "content": "kernel"}])

    def test_unexpected_tokenizer_shape_cannot_underestimate_prompt(self):
        tokenizer = SimpleNamespace(chat_template="local", apply_chat_template=lambda *args, **kwargs: {"input_ids": [1, 2, 3]})
        factory = SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoTokenizer=factory)}):
            counter = coordinator._token_counter({"tokenizer": "/local/model"})
            with self.assertRaisesRegex(ValueError, "flat token-ID"):
                counter([{"role": "user", "content": "kernel"}])

    def test_tokenizer_load_failure_is_reported_as_retained_value_error(self):
        def fail(*args, **kwargs):
            raise OSError("data did not match any variant of untagged enum ModelWrapper")

        factory = SimpleNamespace(from_pretrained=fail)
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoTokenizer=factory)}):
            with self.assertRaisesRegex(ValueError, "could not be loaded locally"):
                coordinator._token_counter({"tokenizer": "/local/model"})


class ActiveElapsedRecoveryTests(unittest.TestCase):
    def test_resume_closes_leftover_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "active-elapsed.json").write_text(json.dumps({"identity": "x"}))
            with coordinator._active_elapsed(root, "x", time.monotonic(), True) as elapsed:
                self.assertGreaterEqual(elapsed, 0.0)
            self.assertFalse((root / "active-elapsed.json").exists())
            self.assertEqual(len(list(root.glob("elapsed-*.json"))), 2)

    def test_resume_rejects_foreign_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "active-elapsed.json").write_text(json.dumps({"identity": "y"}))
            with self.assertRaises(ValueError):
                with coordinator._active_elapsed(root, "x", time.monotonic(), True):
                    pass

    def test_non_resume_rejects_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "active-elapsed.json").write_text(json.dumps({"identity": "x"}))
            with self.assertRaises(ValueError):
                with coordinator._active_elapsed(root, "x", time.monotonic(), False):
                    pass

    def test_resume_refuses_corrupt_or_gapped_checkpoints_without_unlinking_marker(self):
        for name, content in (
            ("elapsed-000.json", json.dumps({"identity": "x", "completed_rounds": 0})),
            ("elapsed-001.json", json.dumps({"identity": "x", "elapsed_seconds": 1.0, "completed_rounds": 0})),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / name).write_text(content)
                marker = root / "active-elapsed.json"
                marker.write_text(json.dumps({"identity": "x", "active_seconds": 2.0}))
                with self.assertRaises(ValueError):
                    with coordinator._active_elapsed(root, "x", time.monotonic(), True):
                        pass
                self.assertTrue(marker.exists())

    def test_resume_refuses_symlinked_marker_and_cleans_stale_pending_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside.json"
            outside.write_text(json.dumps({"identity": "x", "active_seconds": 0.0}))
            (root / "active-elapsed.json").symlink_to(outside)
            with self.assertRaises(ValueError):
                with coordinator._active_elapsed(root, "x", time.monotonic(), True):
                    pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "active-elapsed.json").write_text(json.dumps({"identity": "x", "active_seconds": 3.0}))
            stale = root / "elapsed-000.json.pending"
            stale.write_text("partial")
            with coordinator._active_elapsed(root, "x", time.monotonic(), True) as elapsed:
                self.assertAlmostEqual(elapsed, 3.0)
            self.assertFalse(stale.exists())

    def test_heartbeat_recovery_ignores_offline_sleep_and_respects_round_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "active-elapsed.json"
            marker.write_text(json.dumps({"identity": "x", "active_seconds": 17.5}))
            old_time = time.time() - 36000
            os.utime(marker, (old_time, old_time))
            with coordinator._active_elapsed(root, "x", time.monotonic(), True) as elapsed:
                self.assertAlmostEqual(elapsed, 17.5)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "active-elapsed.json"
            marker.write_text(json.dumps({"identity": "x"}))
            future = time.time() + 3600
            os.utime(marker, (future, future))
            (root / "round-000.json").write_text(json.dumps({"elapsed_seconds": 12.0}))
            with coordinator._active_elapsed(root, "x", time.monotonic(), True) as elapsed:
                self.assertGreaterEqual(elapsed, 12.0)


if __name__ == "__main__":
    unittest.main()
