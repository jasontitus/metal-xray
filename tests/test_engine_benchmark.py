"""Protocol/acceptance regressions, not inference performance measurements."""
from contextlib import contextmanager
import copy
import http.server
import json
from pathlib import Path
import os
import sys
import tempfile
import subprocess
import threading
import time
import unittest
import warnings
from unittest.mock import patch

from metal_xray import engine_benchmark as bench
from metal_xray.engine_adapter import _endpoint


@contextmanager
def server(mode="ok"):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            rows = [
                {"model": request["model"], "choices": [{"index": 0, "delta": {"content": "hel"}, "finish_reason": None}]},
                {"model": request["model"], "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": None}]},
                {"model": request["model"], "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {"model": request["model"], "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 0}}},
            ]
            if mode == "wrongmodel":
                rows[0]["model"] = "other"
            if mode == "nousage":
                rows.pop()
            if mode == "dupeusage":
                rows.append(rows[-1])
            if mode == "latecontent":
                rows.append(rows[0])
            if mode == "zerowork":
                rows[-1]["usage"]["completion_tokens"] = 0
            if mode == "earlyusage":
                rows.insert(1, rows.pop())
            if mode == "choiceafterusage":
                rows.append({"choices": [{"index": 0, "delta": {}}]})
            if mode == "combinedterminal":
                usage = rows.pop()["usage"]
                rows[-1]["usage"] = usage
            try:
                for row in rows:
                    self.wfile.write(b"data: " + json.dumps(row).encode() + b"\n\n")
                    self.wfile.flush()
                    if mode == "trickle":
                        time.sleep(0.06)
                if mode != "nodone":
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    endpoint = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=endpoint.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield _endpoint("http://127.0.0.1:" + str(endpoint.server_port))
    finally:
        endpoint.shutdown()
        endpoint.server_close()
        thread.join(1)


class StreamingTests(unittest.TestCase):
    request = {"model": "test", "messages": [{"role": "user", "content": "x"}], "max_tokens": 2}

    def test_stream_preserves_text_usage_and_chunk_not_token_semantics(self):
        with server() as endpoint:
            result = bench.stream_completion(endpoint, self.request, 1)
        self.assertEqual(result["content"], "hello")
        self.assertEqual(result["usage"]["completion_tokens"], 2)
        self.assertGreater(result["latency_ms"], result["ttft_ms"])
        self.assertEqual(len(result["chunk_interarrival_ms"]), 1)
        self.assertIsNone(result["inter_token_latency_ms"])

    def test_stream_protocol_failures_never_become_measurements(self):
        for mode in ("wrongmodel", "nousage", "dupeusage", "latecontent", "zerowork", "nodone",
                     "earlyusage", "choiceafterusage"):
            with self.subTest(mode=mode), server(mode) as endpoint:
                with self.assertRaises(ValueError):
                    bench.stream_completion(endpoint, self.request, 1)

    def test_stream_deadline_covers_trickling_events(self):
        with server("trickle") as endpoint:
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                bench.stream_completion(endpoint, self.request, 0.08)
            self.assertLess(time.monotonic() - start, 0.5)

    def test_usage_may_share_terminal_choice(self):
        with server("combinedterminal") as endpoint:
            self.assertEqual(bench.stream_completion(endpoint, self.request, 1)["usage"]["completion_tokens"], 2)


class ReceiptBindingTests(unittest.TestCase):
    def test_matching_argv_binds_and_spelling_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            executable = root / "engine"
            executable.write_bytes(b"binary")
            model = root / "model"
            model.mkdir()
            (model / "f").write_text("w")
            cwd = (root / "cwd").resolve()
            cwd.mkdir()
            digest = bench._sha(executable)
            receipt = {
                "instrumentation": "none",
                "runtime_closure": {"verified": True},
                "invocation": {"argv": [str(executable), "--model", str(model), "--port", "19001"],
                               "cwd": str(cwd), "environment": {}},
                "artifacts": {"executable": {"path": str(executable), "sha256": digest}},
                "runtime_libraries": {},
                "model": {"id": "m", "path": str(model),
                          "files": {"f": {"sha256": bench._sha(model / "f")}}},
            }

            def item(argv):
                return ({"model": "m", "launch": {"argv": argv, "cwd": str(cwd), "env": {}}},
                        argv, cwd, digest, "http://127.0.0.1:19001", [])

            bench._bind_receipt(item([str(executable), "--model", str(model), "--port", "19001"]), receipt)
            with self.assertRaisesRegex(ValueError, "invocation differs"):
                bench._bind_receipt(item([str(executable), "--model=" + str(model), "--port", "19001"]), receipt)


class NominalGateTests(unittest.TestCase):
    def setUp(self):
        # The gate reads Darwin thermal state; exercise its policy on any host.
        platform = patch.object(bench.sys, "platform", "darwin")
        platform.start()
        self.addCleanup(platform.stop)

    def test_fair_sustained_load_state_is_suitable(self):
        with patch.object(bench, "host_state",
                          return_value={"thermal": "fair", "low_power": False}):
            bench._wait_nominal(timeout=0)

    def test_waits_through_transient_serious_state(self):
        states = [{"thermal": "serious", "low_power": False},
                  {"thermal": "nominal", "low_power": False}]
        with patch.object(bench, "host_state", side_effect=states), \
                patch.object(bench.time, "sleep", lambda _: None):
            bench._wait_nominal()

    def test_persistent_serious_state_is_inconclusive(self):
        with patch.object(bench, "host_state",
                          return_value={"thermal": "serious", "low_power": False}):
            with self.assertRaisesRegex(ValueError, "thermal or power"):
                bench._wait_nominal(timeout=0)


class ServedRetryTests(unittest.TestCase):
    def test_single_work_mismatch_is_retried_once(self):
        calls = []

        def run(arm, case, location):
            calls.append(location.name)
            if len(calls) == 1:
                raise ValueError("served comparison did not perform declared fixed token work")
            return {"ok": True}

        sample, retried, error = bench._sample_with_retry(run, "arm", {}, Path("/tmp/sample"))
        self.assertEqual(sample, {"ok": True})
        self.assertTrue(retried)
        self.assertIn("declared fixed token work", error)
        self.assertEqual(calls, ["sample", "sample-retry"])

    def test_consistent_work_mismatch_still_fails(self):
        def run(arm, case, location):
            raise ValueError("served comparison did not perform declared fixed token work")

        with self.assertRaisesRegex(ValueError, "declared fixed token work"):
            bench._sample_with_retry(run, "arm", {}, Path("/tmp/sample"))

    def test_other_sample_failures_are_not_retried(self):
        calls = []

        def run(arm, case, location):
            calls.append(location)
            raise ValueError("served endpoint ownership changed")

        with self.assertRaisesRegex(ValueError, "ownership"):
            bench._sample_with_retry(run, "arm", {}, Path("/tmp/sample"))
        self.assertEqual(len(calls), 1)


class ServedPreflightTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "weights").write_bytes(b"weights")
        self.command = [sys.executable, "--model", str(self.model)]
        self.environment = {"PATH": "/usr/bin:/bin"}
        self.manifest = {"model": "test", "launch": {"env": self.environment},
                         "request": {"logprobs": True, "top_logprobs": 20}}
        digest = bench._sha(sys.executable)
        self.item = (self.manifest, self.command, self.root, digest, None, [])
        self.receipt = {"instrumentation": "none",
                        "invocation": {"argv": self.command.copy(), "cwd": str(self.root),
                                       "environment": self.environment.copy()},
                        "artifacts": {"executable": {"path": sys.executable, "sha256": digest}},
                        "runtime_closure": {"verified": True},
                        "runtime_libraries": {},
                        "model": {"id": "test", "path": str(self.model),
                                  "files": {"weights": {"sha256": bench._sha(self.model / "weights"), "bytes": 7}}}}

    def test_receipt_binds_complete_invocation_and_model(self):
        files, identity = bench._bind_receipt(self.item, self.receipt)
        self.assertEqual(files, {self.model / "weights": bench._sha(self.model / "weights")})
        mutations = [
            lambda r: r["invocation"]["argv"].append("--logprobs"),
            lambda r: r["invocation"].update(cwd=str(self.model)),
            lambda r: r["invocation"]["environment"].update(DYLD_LIBRARY_PATH="/other"),
            lambda r: r.update(invocation=None),
            lambda r: r["model"].update(id="other"),
            lambda r: r["model"].update(path=str(self.root)),
            lambda r: r.update(runtime_closure={"verified": False}),
        ]
        for mutate in mutations:
            receipt = copy.deepcopy(self.receipt)
            mutate(receipt)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                bench._bind_receipt(self.item, receipt)

    def test_receipt_accepts_resolved_symlink_of_served_executable(self):
        link = self.root / "engine-link"
        link.symlink_to(sys.executable)
        command = [str(link), *self.command[1:]]
        item = (self.manifest, command, self.root, bench._sha(sys.executable), None, [])
        receipt = copy.deepcopy(self.receipt)
        receipt["invocation"]["argv"] = [str(Path(sys.executable).resolve()), *self.command[1:]]
        files, identity = bench._bind_receipt(item, receipt)
        self.assertEqual(files, {self.model / "weights": bench._sha(self.model / "weights")})

    def test_instrumentation_environment_rejected_even_when_receipted(self):
        for key in ("DYLD_INSERT_LIBRARIES", "LD_PRELOAD", "METAL_CAPTURE_ENABLED", "MTL_CAPTURE_ENABLED"):
            self.environment[key] = "1"
            receipt = copy.deepcopy(self.receipt)
            receipt["invocation"]["environment"] = self.environment.copy()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "instrumentation"):
                bench._bind_receipt(self.item, receipt)
            del self.environment[key]

    def test_case_request_has_no_arm_specific_hidden_work(self):
        case = {"request": {"messages": [{"role": "user", "content": "x"}], "max_tokens": 2}}
        request = bench._case_request(self.manifest, case)
        self.assertEqual(request, dict(case["request"], model="test", stream=False, temperature=0))
        self.assertNotIn("logprobs", request)

    def test_launch_ignores_ambient_instrumentation(self):
        case = {"request": {"messages": [{"role": "user", "content": "x"}], "max_tokens": 2}}
        with patch.dict(os.environ, {"DYLD_INSERT_LIBRARIES": "host-injection"}), \
                patch.object(bench.adapter, "_port_free"), \
                patch.object(bench.adapter, "owned_process", side_effect=ValueError("stop before launch")) as launch:
            with self.assertRaisesRegex(ValueError, "stop before launch"):
                bench._run_sample(self.item, case, self.root / "sample")
        self.assertEqual(launch.call_args.args[2], self.environment)

    def test_complete_shared_model_identity_and_declared_coverage(self):
        case = {"id": "cold", "request": {"messages": [{"role": "user", "content": "x"}], "max_tokens": 2},
                "completion_tokens": 2, "cached_tokens": 0, "cache_policy": "cold"}
        spec = {"version": 1, "baseline": {"manifest": "a.json", "build_receipt": "a-build.json"},
                "candidate": {"manifest": "b.json", "build_receipt": "b-build.json"}, "cases": [case],
                "model_artifacts": [{"path": str(self.model / "weights"), "sha256": bench._sha(self.model / "weights")}]}
        path = self.root / "experiment.json"
        for name in ("a-build.json", "b-build.json"):
            (self.root / name).write_text("{}")

        def load(items, receipts):
            path.write_text(json.dumps(spec))
            with patch.object(bench.adapter, "_manifest", side_effect=items), \
                    patch("metal_xray.engine_build.verify_build_receipt", side_effect=receipts):
                return bench._load(path)

        load([self.item, self.item], [self.receipt, self.receipt])
        spec["candidate"]["build_receipt"] = "a-build.json"
        # A/A shares one immutable build/model verification, not two weight reads.
        load([self.item, self.item], [self.receipt])
        spec["candidate"]["build_receipt"] = "b-build.json"
        wrong_warmup = copy.deepcopy(self.manifest)
        wrong_warmup["warmup"] = False
        item = (wrong_warmup, *self.item[1:])
        with self.assertRaisesRegex(ValueError, "warmup policies"):
            load([self.item, item], [self.receipt, self.receipt])
        unrelated = self.root / "unrelated"
        unrelated.write_bytes(b"not model weights")
        original = copy.deepcopy(spec["model_artifacts"])
        spec["model_artifacts"] = [{"path": str(unrelated), "sha256": bench._sha(unrelated)}]
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            load([self.item, self.item], [self.receipt, self.receipt])
        spec["model_artifacts"] = copy.deepcopy(original)
        spec["model_artifacts"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            load([self.item, self.item], [self.receipt, self.receipt])
        spec["model_artifacts"] = copy.deepcopy(original)
        other = self.root / "other-model"
        other.mkdir()
        (other / "weights").write_bytes(b"different weights")
        receipt = copy.deepcopy(self.receipt)
        receipt["model"].update(path=str(other), files={"weights": {"sha256": bench._sha(other / "weights"), "bytes": 17}})
        command = [sys.executable, "--model", str(other)]
        receipt["invocation"]["argv"] = command
        item = (self.manifest, command, self.root, self.item[3], None, [])
        with self.assertRaisesRegex(ValueError, "identical complete model"):
            load([self.item, item], [self.receipt, receipt])

    def test_effective_warmup_includes_fallback_request_and_enabled_state(self):
        base = {"request": {"model": "test", "messages": [{"role": "user", "content": "x"}], "max_tokens": 2}}
        other = copy.deepcopy(base)
        other["warmup"] = False
        self.assertNotEqual(bench._warmup_policy(base), bench._warmup_policy(other))
        other = copy.deepcopy(base)
        other["request"]["logprobs"] = True
        self.assertNotEqual(bench._warmup_policy(base), bench._warmup_policy(other))
        other = copy.deepcopy(base)
        other["warmup_request"] = dict(base["request"], messages=[{"role": "user", "content": "different warmup"}])
        self.assertNotEqual(bench._warmup_policy(base), bench._warmup_policy(other))

    def test_aggregate_point_gain_is_not_sufficient(self):
        cases = [{"summaries": {"comparison": {"paired_ratios": values}}}
                 for values in ([1.01] * 5, [0.981, 0.981, 1.02, 1.02, 1.02])]
        interval = bench._aggregate_uncertainty(cases)
        self.assertGreater(interval["estimate"], 1)
        self.assertLess(interval["lower"], 1)
        cases[1]["summaries"]["comparison"]["paired_ratios"] = [1.02] * 5
        self.assertGreater(bench._aggregate_uncertainty(cases)["lower"], 1)
    def test_context_ladder_cases_and_load_contract(self):
        cases = bench.context_ladder_cases()
        self.assertEqual([c["id"] for c in cases],
                         ["prefill_approx_512", "prefill_approx_2048", "prefill_approx_4096", "decode_128"])
        self.assertEqual(cases, bench.context_ladder_cases())
        for case in cases:
            self.assertEqual(case["request"]["temperature"], 0)
            self.assertEqual(case["request"]["max_tokens"], case["completion_tokens"])
            for forbidden in ("model", "stream", "n", "metal_xray_request_id"):
                self.assertNotIn(forbidden, case["request"])

        # Generated cases must pass _load() validation verbatim.
        spec = {"version": 1, "baseline": {"manifest": "a.json", "build_receipt": "a-build.json"},
                "candidate": {"manifest": "b.json", "build_receipt": "b-build.json"},
                "cases": cases,
                "metric": "prefill_tok_per_sec",
                "model_artifacts": [{"path": str(self.model / "weights"), "sha256": bench._sha(self.model / "weights")}]}
        path = self.root / "ladder.json"
        for name in ("a-build.json", "b-build.json"):
            (self.root / name).write_text("{}")
        path.write_text(json.dumps(spec))
        with patch.object(bench.adapter, "_manifest", side_effect=[self.item, self.item]), \
                patch("metal_xray.engine_build.verify_build_receipt", side_effect=[self.receipt, self.receipt]):
            loaded, _, _, _, _ = bench._load(path)
        self.assertEqual(len(loaded["cases"]), 4)

        # Reject warm cache without cached_tokens > 0 and cold cache with cached_tokens > 0.
        with self.assertRaisesRegex(ValueError, "cache policy"):
            bench.context_ladder_cases(cache_policy="warm", cached_tokens=0)
        with self.assertRaisesRegex(ValueError, "cache policy"):
            bench.context_ladder_cases(cache_policy="cold", cached_tokens=16)
        warm = bench.context_ladder_cases(rungs=(256,), cache_policy="warm", cached_tokens=64)
        self.assertEqual(warm[0]["cached_tokens"], 64)
        for bad_kwargs in ({"rungs": ()}, {"rungs": (128, 128)}, {"rungs": tuple(range(1, 33))},
                           {"rungs": (0,)}, {"decode_tokens": 0}, {"concurrency": 0}):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                bench.context_ladder_cases(**bad_kwargs)

    def test_load_gates_for_prefill_and_decode_objectives(self):
        base_case = {"id": "c1", "request": {"messages": [{"role": "user", "content": "x"}], "max_tokens": 2},
                     "completion_tokens": 2, "cached_tokens": 0, "cache_policy": "cold", "concurrency": 1}
        path = self.root / "objective.json"
        for name in ("a-build.json", "b-build.json"):
            (self.root / name).write_text("{}")

        def load_with(metric, **case_overrides):
            case = copy.deepcopy(base_case)
            case.update(case_overrides)
            case["request"]["max_tokens"] = case["completion_tokens"]
            spec = {"version": 1, "baseline": {"manifest": "a.json", "build_receipt": "a-build.json"},
                    "candidate": {"manifest": "b.json", "build_receipt": "b-build.json"},
                    "metric": metric, "cases": [case],
                    "model_artifacts": [{"path": str(self.model / "weights"), "sha256": bench._sha(self.model / "weights")}]}
            path.write_text(json.dumps(spec))
            with patch.object(bench.adapter, "_manifest", side_effect=[self.item, self.item]), \
                    patch("metal_xray.engine_build.verify_build_receipt", side_effect=[self.receipt, self.receipt]):
                return bench._load(path)

        load_with("decode_tok_per_sec", completion_tokens=2, concurrency=1)
        load_with("prefill_tok_per_sec", completion_tokens=1, concurrency=1)
        with self.assertRaisesRegex(ValueError, "decode_tok_per_sec requires"):
            load_with("decode_tok_per_sec", completion_tokens=1, concurrency=1)
        with self.assertRaisesRegex(ValueError, "decode_tok_per_sec requires"):
            load_with("decode_tok_per_sec", completion_tokens=4, concurrency=2)
        with self.assertRaisesRegex(ValueError, "prefill_tok_per_sec requires"):
            load_with("prefill_tok_per_sec", completion_tokens=4, concurrency=2)



class ServedAcceptanceTests(unittest.TestCase):
    def rows(self, speedup=1.0):
        rows = []
        for round_index in range(5):
            order = (0, 1, 1, 0) if round_index % 2 == 0 else (1, 0, 0, 1)
            for position, arm in enumerate(order):
                sample = {"tokens_per_second": 10 * (speedup if arm else 1),
                          "ttft_ms": 10 / (speedup if arm else 1),
                          "host_before": {"thermal": "nominal", "low_power": False},
                          "host_after": {"thermal": "nominal", "low_power": False},
                          "responses": [{"output_sha256": "same", "finish_reason": "length", "usage": {
                              "prompt_tokens": 4, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}}}]}
                rows.append({"round": round_index, "position": position, "arm": arm, "sample": sample})
        return rows

    def test_metric_direction_and_control_gates(self):
        for metric in ("tokens_per_second", "ttft_ms"):
            info = bench._inspect_phase(self.rows(1.2), 5, metric)
            self.assertAlmostEqual(info["uncertainty"]["estimate"], 1.2)
            with self.assertRaisesRegex(ValueError, "A/A"):
                bench._inspect_phase(self.rows(1.2), 5, metric, controls=True)

    def test_slow_round_drift_cancels_in_paired_control_ratios(self):
        rows = []
        for round_index, value in enumerate((9.4, 10.6, 9.4, 10.6, 9.4)):
            order = (0, 1, 1, 0) if round_index % 2 == 0 else (1, 0, 0, 1)
            for position, arm in enumerate(order):
                sample = {"tokens_per_second": value,
                          "host_before": {"thermal": "nominal", "low_power": False},
                          "host_after": {"thermal": "nominal", "low_power": False},
                          "responses": [{"output_sha256": "same", "finish_reason": "length", "usage": {
                              "prompt_tokens": 4, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}}}]}
                rows.append({"round": round_index, "position": position, "arm": arm, "sample": sample})
        info = bench._inspect_phase(rows, 5, "tokens_per_second", controls=True)
        self.assertGreater(info["noise_cv"][0], 0.05)
        self.assertAlmostEqual(info["uncertainty"]["estimate"], 1.0)

    def test_single_cold_start_outlier_does_not_trip_control_gate(self):
        rows = []
        for round_index in range(8):
            order = (0, 1, 1, 0) if round_index % 2 == 0 else (1, 0, 0, 1)
            for position, arm in enumerate(order):
                sample = {"tokens_per_second": 10.0,
                          "host_before": {"thermal": "nominal", "low_power": False},
                          "host_after": {"thermal": "nominal", "low_power": False},
                          "responses": [{"output_sha256": "same", "finish_reason": "length", "usage": {
                              "prompt_tokens": 4, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}}}]}
                rows.append({"round": round_index, "position": position, "arm": arm, "sample": sample})
        rows[0]["sample"]["tokens_per_second"] = 1.11
        info = bench._inspect_phase(rows, 8, "tokens_per_second", controls=True)
        self.assertLess(info["uncertainty"]["lower"], 1.02)
        self.assertGreater(info["uncertainty"]["upper"], 0.98)
        self.assertEqual(info["robust_uncertainty"]["method"], "paired_round_log_median_bootstrap")

    def test_mean_interval_rejects_a_single_large_regression_round(self):
        ratios = [1.1] * 7 + [0.5]
        mean = bench.paired_uncertainty(ratios)
        robust = bench.paired_uncertainty(ratios, robust=True)
        self.assertLess(mean["lower"], 0.98)
        self.assertGreater(robust["lower"], 1.0)

    def test_non_darwin_thermal_state_fails_immediately(self):
        with patch.object(bench.sys, "platform", "linux"):
            with self.assertRaisesRegex(ValueError, "thermal or power"):
                bench._wait_nominal()

    def test_output_work_cache_and_host_must_match(self):
        mutations = [lambda r: r[1]["sample"]["responses"][0].update(output_sha256="other"),
                     lambda r: r[1]["sample"]["responses"][0]["usage"].update(completion_tokens=3),
                     lambda r: r[1]["sample"]["responses"][0]["usage"]["prompt_tokens_details"].update(cached_tokens=1),
                     lambda r: r[1]["sample"]["host_after"].update(thermal="serious"),
                     lambda r: r[1].update(arm=0)]
        for mutation in mutations:
            rows = self.rows()
            mutation(rows)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                bench._inspect_phase(rows, 5, "tokens_per_second")

    def test_memory_accounting_includes_workers_not_unrelated_processes(self):
        class Process:
            pid = 123
        class Result:
            stdout = "123 12\n123 1024\n456 99999\n"
        with patch.object(bench.subprocess, "run", return_value=Result()):
            self.assertEqual(bench._rss(Process()), (12 + 1024) * 1024)

    def test_no_gain_does_not_trigger_confirmation_or_acceptance(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "run"
            manifest = {"cases": [{"id": "case"}], "metric": "tokens_per_second"}
            prepared = [object(), object()]
            sample = self.rows()[0]["sample"]
            sample.update(rss_after_bytes=100)
            with patch.object(bench, "_load", return_value=(manifest, prepared, [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_run_sample", return_value=sample) as execute:
                report = bench.run_served_experiment("unused", output)
            self.assertTrue(report["ok"], report)
            self.assertFalse(report["accepted_optimization"])
            self.assertEqual(execute.call_count, 60)
            self.assertNotIn("confirm", report["stages"])

    def test_memory_regression_is_a_completed_negative_result(self):
        """The gates run on real phase data; the coordinator must accept both outcomes and go on."""
        from metal_xray import optimization_coordinator as coordinator

        def experiment(rss, after_scale):
            sample = self.rows()[0]["sample"]
            calls = []

            def run_sample(item, case, location):
                calls.append(location)
                value = copy.deepcopy(sample)
                value["rss_after_bytes"] = rss if item == "candidate" else 100
                if "after" in Path(location).parts:
                    value["tokens_per_second"] *= after_scale
                return value

            with tempfile.TemporaryDirectory() as raw, \
                    patch.object(bench, "_load", return_value=(
                        {"cases": [{"id": "case"}, {"id": "next"}], "metric": "tokens_per_second"},
                        ["baseline", "candidate"], [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_run_sample", side_effect=run_sample):
                report = bench.run_served_experiment("unused", Path(raw) / "run")
                self.assertEqual(json.loads((Path(raw) / "run" / "result.json").read_text()), report)
            return report, len(calls)

        report, calls = experiment(110, 1)
        self.assertEqual((report["ok"], report["verdict"], report.get("reason")),
                         (True, "NO_VERIFIED_GAIN", "served resident memory regression"))
        self.assertFalse(report["accepted_optimization"])
        self.assertEqual(calls, 60)  # The second case and the confirmation are not measured.
        self.assertIn("NO_VERIFIED_GAIN", bench.render_markdown_table(report))
        report, _ = experiment(100, 1.1)
        self.assertFalse(report["ok"])
        self.assertTrue(coordinator._inconclusive_served(ValueError("served benchmark failed: " + report["error"])))

    def test_cleanup_closes_remaining_servers_after_one_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "run"
            manifest = {"cases": [{"id": "case"}], "metric": "tokens_per_second", "server_policy": "arm"}
            prepared = [("manifest-0",), ("manifest-1",)]
            sample = copy.deepcopy(self.rows()[0]["sample"])
            sample["rss_after_bytes"] = 100

            class Context:
                def __init__(self, fail):
                    self.fail = fail
                    self.entered = 0
                    self.exited = 0

                def __enter__(self):
                    self.entered += 1
                    return object()

                def __exit__(self, *args):
                    self.exited += 1
                    if self.fail:
                        raise RuntimeError("cleanup failed")

            contexts = [Context(True), Context(False)]

            def start(item, out):
                out.mkdir(parents=True, exist_ok=True)
                return contexts[0 if item is prepared[0] else 1], "http://127.0.0.1:1/v1"

            with patch.object(bench, "_load", return_value=(manifest, prepared, [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_start_server", side_effect=start), \
                    patch.object(bench.adapter, "ready_engine", lambda *a, **k: None), \
                    patch.object(bench, "_prime_server", lambda *a, **k: None), \
                    patch.object(bench, "_request_sample", return_value=sample):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    report = bench.run_served_experiment("unused", output)
            self.assertTrue(report["ok"], report)
            self.assertEqual([context.exited for context in contexts], [1, 1])
            self.assertTrue(any(issubclass(item.category, RuntimeWarning) for item in caught))

    def test_cleanup_isolation_survives_warnings_as_errors(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "run"
            manifest = {"cases": [{"id": "case"}], "metric": "tokens_per_second", "server_policy": "arm"}
            prepared = [("manifest-0",), ("manifest-1",)]
            sample = copy.deepcopy(self.rows()[0]["sample"])
            sample["rss_after_bytes"] = 100

            class Context:
                def __init__(self, fail):
                    self.fail = fail
                    self.exited = 0

                def __enter__(self):
                    return object()

                def __exit__(self, *args):
                    self.exited += 1
                    if self.fail:
                        raise RuntimeError("cleanup failed")

            contexts = [Context(True), Context(False)]

            def start(item, out):
                out.mkdir(parents=True, exist_ok=True)
                return contexts[0 if item is prepared[0] else 1], "http://127.0.0.1:1/v1"

            with patch.object(bench, "_load", return_value=(manifest, prepared, [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_start_server", side_effect=start), \
                    patch.object(bench.adapter, "ready_engine", lambda *a, **k: None), \
                    patch.object(bench, "_prime_server", lambda *a, **k: None), \
                    patch.object(bench, "_request_sample", return_value=sample):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    report = bench.run_served_experiment("unused", output)
            self.assertTrue(report["ok"], report)
            self.assertEqual([context.exited for context in contexts], [1, 1])

    def test_prime_server_creates_its_case_directory(self):
        with tempfile.TemporaryDirectory() as raw:
            server_dir = Path(raw) / "arm-0"
            server_dir.mkdir()
            case = {"cache_policy": "cold", "id": "case", "request": {"messages": [{"role": "user", "content": "x"}]}}
            prepared = ({"launch": {"env": {}}, "model": "model", "timeouts": {}},
                        [], None, None, "http://127.0.0.1:1/v1", None)
            with patch.object(bench.adapter, "_http", return_value={"ok": True}), \
                    patch.object(bench.adapter, "_completion", lambda *a, **k: None):
                bench._prime_server(prepared, object(), case, server_dir / case["id"])
            self.assertTrue((server_dir / "case" / "prime.json").is_file())

    def test_arm_policy_starts_two_servers_and_reuses_them(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "run"
            manifest = {"cases": [{"id": "case"}], "metric": "tokens_per_second",
                        "server_policy": "arm"}
            prepared = [("manifest-0",), ("manifest-1",)]
            sample = copy.deepcopy(self.rows()[0]["sample"])
            sample["rss_after_bytes"] = 100

            class Context:
                def __init__(self):
                    self.entered = 0
                    self.exited = 0

                def __enter__(self):
                    self.entered += 1
                    return object()

                def __exit__(self, *args):
                    self.exited += 1

            contexts = [Context(), Context()]

            def start(item, out):
                out.mkdir(parents=True, exist_ok=True)
                return contexts[0 if item is prepared[0] else 1], "http://127.0.0.1:1/v1"

            seen = []

            def request(item, process, case, location):
                seen.append(tuple(context.entered for context in contexts))
                return sample

            with patch.object(bench, "_load", return_value=(manifest, prepared, [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_start_server", side_effect=start) as start_server, \
                    patch.object(bench.adapter, "ready_engine", lambda *a, **k: None), \
                    patch.object(bench, "_prime_server", lambda *a, **k: None), \
                    patch.object(bench, "_request_sample", side_effect=request) as request_mock:
                report = bench.run_served_experiment("unused", output)
            self.assertTrue(report["ok"], report)
            self.assertEqual(start_server.call_count, 2)
            self.assertEqual(request_mock.call_count, 60)
            self.assertEqual(seen[0], (1, 1))
            self.assertEqual([c.entered for c in contexts], [1, 1])
            self.assertEqual([c.exited for c in contexts], [1, 1])

    def test_stage_rounds_use_declared_counts(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "run"
            manifest = {"cases": [{"id": "case"}], "metric": "tokens_per_second",
                        "screen_rounds": 5, "confirm_rounds": 8}
            prepared = [object(), object()]

            def execute(arm, case, location):
                sample = copy.deepcopy(self.rows()[0]["sample"])
                sample["rss_after_bytes"] = 100
                if "comparison" in location.parts and arm is prepared[1]:
                    sample["tokens_per_second"] = 12
                return sample

            with patch.object(bench, "_load", return_value=(manifest, prepared, [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_run_sample", side_effect=execute) as run:
                report = bench.run_served_experiment("unused", output)
            self.assertTrue(report["ok"], report)
            self.assertTrue(report["accepted_optimization"], report)
            self.assertEqual(run.call_count, 60 + 96)

    def test_failed_confirmation_never_accepts_screened_candidate(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "run"
            manifest = {"cases": [{"id": "case"}], "metric": "tokens_per_second"}
            prepared = [object(), object()]
            def execute(arm, case, location):
                sample = copy.deepcopy(self.rows()[0]["sample"])
                sample.update(rss_after_bytes=100)
                if "comparison" in location.parts and arm is prepared[1]:
                    sample["tokens_per_second"] = 12 if "screen" in location.parts else 9
                return sample
            with patch.object(bench, "_load", return_value=(manifest, prepared, [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_run_sample", side_effect=execute):
                report = bench.run_served_experiment("unused", output)
            self.assertTrue(report["ok"], report)
            self.assertFalse(report["accepted_optimization"])
            self.assertIn("confirm", report["stages"])


    def test_same_build_control_cannot_be_promoted_by_apparent_gain(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            receipt = root / "build.json"
            receipt.write_text("{}")
            copied = root / "copied-build.json"
            copied.write_bytes(receipt.read_bytes())
            metadata = root / "rebuilt.json"
            metadata.write_text('{"build_metadata": "different"}')
            identity = {"invocation": {"argv": ["engine"], "cwd": "/build", "environment": {}},
                        "artifacts": {"executable": {"sha256": "same"}},
                        "runtime_libraries": {}}
            builds = [{"path": str(path), "sha256": bench._sha(path), "receipt": identity}
                      for path in (receipt, copied, metadata)]
            manifest = {"cases": [{"id": "case"}], "metric": "tokens_per_second"}
            prepared = [object(), object()]
            def execute(arm, case, location):
                sample = copy.deepcopy(self.rows()[0]["sample"])
                sample["rss_after_bytes"] = 100
                if "comparison" in location.parts and arm is prepared[1]:
                    sample["tokens_per_second"] = 12
                return sample
            for index, arms in enumerate(([builds[0]], builds[:2], [builds[0], builds[2]])):
                with self.subTest(arms=index), \
                        patch.object(bench, "_load", return_value=(manifest, prepared, arms, [], 5)), \
                        patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                        patch.object(bench, "_run_sample", side_effect=execute), \
                        patch("metal_xray.engine_build.verify_build_receipt", return_value={}):
                    report = bench.run_served_experiment("unused", root / ("run-" + str(index)))
                self.assertTrue(report["ok"], report)
                self.assertEqual(report["comparison_kind"], "same-build-control")
                self.assertFalse(report["accepted_optimization"])
                self.assertNotIn("confirm", report["stages"])

    def test_sample_cooldown_seconds_validation(self):
        with tempfile.TemporaryDirectory() as raw:
            manifest = Path(raw) / "bad.json"
            for bad in (-0.1, 31.0, True, "1.0"):
                manifest.write_text(json.dumps({"version": 1, "rounds": 5, "sample_cooldown_seconds": bad}))
                with self.assertRaisesRegex(ValueError, "cooldown"):
                    bench._load(manifest)
    def test_phase_throughputs_prefill_uncached_and_decode_honesty(self):
        def resp(prompt_tokens, cached_tokens, completion_tokens, ttft_ms, latency_ms, chunks):
            return {
                "ttft_ms": ttft_ms,
                "latency_ms": latency_ms,
                "text_chunk_times_ms": chunks,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            }

        # Prefill must subtract cached_tokens; decode uses (ct - 1) / (latency - ttft).
        prefill, decode = bench._phase_throughputs(
            [resp(1000, 600, 11, 200.0, 700.0, [200.0, 450.0, 700.0])], 1
        )
        self.assertAlmostEqual(prefill, 400 / 0.2)
        self.assertAlmostEqual(decode, 10 / 0.5)

        # 100% cache hit -> uncached == 0 -> prefill_tok_per_sec is None.
        prefill, decode = bench._phase_throughputs(
            [resp(1000, 1000, 5, 100.0, 500.0, [100.0, 200.0, 500.0])], 1
        )
        self.assertIsNone(prefill)
        self.assertAlmostEqual(decode, 4 / 0.4)

        # Single-chunk coalesced SSE -> decode_tok_per_sec is None even when ct > 1 and latency > ttft.
        prefill, decode = bench._phase_throughputs(
            [resp(512, 0, 10, 100.0, 105.0, [100.0])], 1
        )
        self.assertAlmostEqual(prefill, 512 / 0.1)
        self.assertIsNone(decode)

        # completion_tokens == 1 -> decode_tok_per_sec is None.
        _, decode = bench._phase_throughputs(
            [resp(512, 0, 1, 100.0, 120.0, [100.0, 120.0])], 1
        )
        self.assertIsNone(decode)

        # Zero decode_ms -> decode_tok_per_sec is None (never clamped to 0.001 ms).
        _, decode = bench._phase_throughputs(
            [resp(512, 0, 5, 100.0, 100.0, [100.0, 100.0])], 1
        )
        self.assertIsNone(decode)

        # Concurrency > 1: aggregate prefill uses uncached / max(ttft); decode is None.
        prefill, decode = bench._phase_throughputs([
            resp(500, 100, 8, 150.0, 500.0, [150.0, 500.0]),
            resp(500, 100, 8, 200.0, 550.0, [200.0, 550.0]),
        ], 2)
        self.assertAlmostEqual(prefill, 800 / 0.2)
        self.assertIsNone(decode)

        # Verify _request_sample records prefill_tok_per_sec and decode_tok_per_sec in sample.json.
        with tempfile.TemporaryDirectory() as raw:
            out = Path(raw) / "sample"
            manifest = {"model": "test", "timeouts": {"request": 5}}
            prepared = (manifest, ["cmd"], Path(raw), "sha", _endpoint("http://127.0.0.1:9999/v1"), [])
            case = {"id": "c1", "request": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5},
                    "completion_tokens": 5, "cached_tokens": 100, "cache_policy": "warm", "concurrency": 1}
            mock_resp = resp(500, 100, 5, 250.0, 650.0, [250.0, 450.0, 650.0])
            mock_resp.update(finish_reason="length", output_sha256="abc")
            with patch.object(bench.adapter, "_owned_listener", return_value=True), \
                    patch.object(bench, "host_state", return_value={"thermal": "nominal", "low_power": False}), \
                    patch.object(bench, "stream_completion", return_value=mock_resp), \
                    patch.object(bench, "_rss", return_value=4096):
                sample = bench._request_sample(prepared, object(), case, out)
            self.assertAlmostEqual(sample["prefill_tok_per_sec"], 400 / 0.25)
            self.assertAlmostEqual(sample["decode_tok_per_sec"], 4 / 0.4)
            persisted = json.loads((out / "sample.json").read_text())
            self.assertAlmostEqual(persisted["prefill_tok_per_sec"], sample["prefill_tok_per_sec"])
            self.assertAlmostEqual(persisted["decode_tok_per_sec"], sample["decode_tok_per_sec"])

    def test_inspect_phase_min_max_secondary_metrics_and_new_objectives(self):
        # Partial fixture (only tokens_per_second and ttft_ms present):
        partial = bench._inspect_phase(self.rows(1.2), 5, "tokens_per_second")
        self.assertEqual(partial["min"], [10.0, 12.0])
        self.assertEqual(partial["max"], [10.0, 12.0])
        self.assertEqual(set(partial["secondary_metrics"]), {"tokens_per_second", "ttft_ms"})
        self.assertEqual(partial["secondary_metrics"]["tokens_per_second"]["median"], [10.0, 12.0])
        self.assertEqual(partial["secondary_metrics"]["tokens_per_second"]["min"], [10.0, 12.0])
        self.assertAlmostEqual(partial["secondary_metrics"]["tokens_per_second"]["speedup"], 1.2, places=6)
        self.assertAlmostEqual(partial["secondary_metrics"]["ttft_ms"]["speedup"], 1.2, places=6)

        # Full fixture with slight deterministic spread across rounds:
        full_rows = []
        for round_index, factor in enumerate((0.98, 0.99, 1.0, 1.01, 1.02)):
            order = (0, 1, 1, 0) if round_index % 2 == 0 else (1, 0, 0, 1)
            for position, arm in enumerate(order):
                mult = 1.25 if arm else 1.0
                sample = {
                    "tokens_per_second": 50.0 * factor * mult,
                    "prefill_tok_per_sec": 1000.0 * factor * mult,
                    "decode_tok_per_sec": 80.0 * factor * mult,
                    "ttft_ms": 20.0 / (factor * mult),
                    "latency_ms": 200.0 / (factor * mult),
                    "host_before": {"thermal": "nominal", "low_power": False},
                    "host_after": {"thermal": "nominal", "low_power": False},
                    "responses": [{"output_sha256": "same", "finish_reason": "length", "usage": {
                        "prompt_tokens": 512, "completion_tokens": 16,
                        "prompt_tokens_details": {"cached_tokens": 0}}}],
                }
                full_rows.append({"round": round_index, "position": position, "arm": arm, "sample": sample})

        for metric in ("prefill_tok_per_sec", "decode_tok_per_sec", "latency_ms"):
            info = bench._inspect_phase(full_rows, 5, metric)
            self.assertAlmostEqual(info["uncertainty"]["estimate"], 1.25, places=6)
            self.assertEqual(set(info["secondary_metrics"]),
                             {"prefill_tok_per_sec", "decode_tok_per_sec", "ttft_ms", "latency_ms", "tokens_per_second"})
            self.assertLess(info["min"][0], info["median"][0])
            self.assertGreater(info["max"][0], info["median"][0])
            for sec_name, sec_entry in info["secondary_metrics"].items():
                self.assertAlmostEqual(sec_entry["speedup"], 1.25, places=6, msg=sec_name)

        # A single None in decode_tok_per_sec omits it from secondary_metrics and fails when primary.
        broken = copy.deepcopy(full_rows)
        broken[0]["sample"]["decode_tok_per_sec"] = None
        info = bench._inspect_phase(broken, 5, "prefill_tok_per_sec")
        self.assertNotIn("decode_tok_per_sec", info["secondary_metrics"])
        self.assertIn("prefill_tok_per_sec", info["secondary_metrics"])
        with self.assertRaisesRegex(ValueError, "invalid served timing sample"):
            bench._inspect_phase(broken, 5, "decode_tok_per_sec")

    def test_render_markdown_table(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "run"
            manifest = {"cases": [{"id": "prefill_approx_512"}], "metric": "tokens_per_second",
                        "screen_rounds": 5, "confirm_rounds": 6}
            prepared = [object(), object()]

            def execute(arm, case, location):
                sample = copy.deepcopy(self.rows()[0]["sample"])
                sample["rss_after_bytes"] = 100
                if "comparison" in location.parts and arm is prepared[1]:
                    sample["tokens_per_second"] = 12.0
                return sample

            with patch.object(bench, "_load", return_value=(manifest, prepared, [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_run_sample", side_effect=execute):
                report = bench.run_served_experiment("unused", output)
            persisted = json.loads((output / "result.json").read_text())

        table = bench.render_markdown_table(report)
        self.assertIn("| Case | Stage | Runs/arm | Baseline Median (min) | Candidate Median (min) | Speedup | 95% CI | Verdict |", table)
        self.assertIn("| prefill_approx_512 | screen | 10 | 10.00 (10.00) | 12.00 (12.00) | 1.200x |", table)
        self.assertIn("| prefill_approx_512 | confirm | 12 | 10.00 (10.00) | 12.00 (12.00) | 1.200x |", table)
        self.assertIn("VERIFIED_GAIN", table)
        self.assertIn("Overall verdict: `SERVED_VERIFIED_FASTER`", table)
        self.assertEqual(report["metric"], "tokens_per_second")
        self.assertEqual(persisted["metric"], "tokens_per_second")

        # Non-default primary metric is persisted into result.json.
        with tempfile.TemporaryDirectory() as raw:
            out_prefill = Path(raw) / "run-prefill"
            manifest_prefill = {"cases": [{"id": "prefill_approx_512"}], "metric": "prefill_tok_per_sec",
                                "screen_rounds": 5, "confirm_rounds": 5}
            prepared_prefill = [object(), object()]

            def exec_prefill(arm, case, location):
                sample = copy.deepcopy(self.rows()[0]["sample"])
                sample["prefill_tok_per_sec"] = 1200.0 if ("comparison" in location.parts and arm is prepared_prefill[1]) else 1000.0
                sample["rss_after_bytes"] = 100
                return sample

            with patch.object(bench, "_load", return_value=(manifest_prefill, prepared_prefill, [], [], 5)), \
                    patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                    patch.object(bench, "_run_sample", side_effect=exec_prefill):
                prefill_report = bench.run_served_experiment("unused", out_prefill)
            self.assertEqual(prefill_report["metric"], "prefill_tok_per_sec")
            self.assertEqual(json.loads((out_prefill / "result.json").read_text())["metric"], "prefill_tok_per_sec")

        # Legacy report without min and failed report render cleanly.
        legacy = {
            "verdict": "NO_VERIFIED_GAIN",
            "stages": {
                "screen": [{
                    "id": "legacy_case",
                    "eligible": True,
                    "verified_gain": False,
                    "summaries": {"comparison": {
                        "median": [100.0, 101.0],
                        "paired_ratios": [1.01] * 5,
                        "uncertainty": {"estimate": 1.01, "lower": 0.99, "upper": 1.03},
                    }},
                }]
            },
        }
        legacy_md = bench.render_markdown_table(legacy)
        self.assertIn("| legacy_case | screen | 10 | 100.00 | 101.00 | 1.010x | [0.990x, 1.030x] | NO_VERIFIED_GAIN |", legacy_md)

        failed = {"verdict": "EVIDENCE_FAILED", "stages": {"screen": [{"id": "c_fail", "eligible": False}]}}
        failed_md = bench.render_markdown_table(failed)
        self.assertIn("| c_fail | screen | n/a | n/a | n/a | n/a | n/a | EVIDENCE_FAILED |", failed_md)

        # None / non-finite / bool numeric fields never crash render_markdown_table.
        malformed = {
            "verdict": "NO_VERIFIED_GAIN",
            "stages": {
                "screen": [{
                    "id": "null_fields_case",
                    "eligible": True,
                    "verified_gain": False,
                    "uncertainty": {"estimate": None, "lower": None, "upper": 1.02},
                    "summaries": {"comparison": {
                        "median": [None, 12.5],
                        "min": [9.0, None],
                        "paired_ratios": [1.0] * 5,
                    }},
                }, {
                    "id": "nonfinite_fields_case",
                    "eligible": True,
                    "verified_gain": False,
                    "uncertainty": {"estimate": float("nan"), "lower": float("-inf"), "upper": float("inf")},
                    "summaries": {"comparison": {
                        "median": [float("inf"), True],
                        "min": [float("nan"), 1.0],
                        "paired_ratios": [1.0] * 5,
                    }},
                }],
            },
        }
        malformed_md = bench.render_markdown_table(malformed)
        self.assertIn("| null_fields_case | screen | 10 | n/a | 12.50 | n/a | n/a | NO_VERIFIED_GAIN |", malformed_md)
        self.assertIn("| nonfinite_fields_case | screen | 10 | n/a | n/a | n/a | n/a | NO_VERIFIED_GAIN |", malformed_md)



class ServedSubprocessFailureTests(unittest.TestCase):
    def test_sampler_subprocess_failure_is_recorded_evidence_failure(self):
        # ps (via _rss) uses check=True and a 2 s timeout; neither may escape
        # without publishing a terminal served receipt.
        for error in (subprocess.CalledProcessError(1, ["ps"]), subprocess.TimeoutExpired(["ps"], 2)):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as raw:
                output = Path(raw) / "run"
                manifest = {"cases": [{"id": "case"}], "metric": "tokens_per_second"}
                with patch.object(bench, "_load", return_value=(manifest, [object(), object()], [], [], 5)), \
                        patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                        patch.object(bench, "_run_sample", side_effect=error):
                    report = bench.run_served_experiment("unused", output)
                self.assertFalse(report["ok"])
                self.assertFalse(report["accepted_optimization"])
                self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
                self.assertEqual(json.loads((output / "result.json").read_text()), report)


class PrimeCachePolicyTests(unittest.TestCase):
    """A prefix-caching fake engine: an exact repeated prompt reports cached tokens."""

    def run_sample(self, case, argv=None):
        cache, primes = set(), []

        caching = not bench._cache_disabled(argv or [])

        def key(request):
            # A cache-disabled engine never reuses a prefix.
            return json.dumps(request["messages"], sort_keys=True) if caching else object()

        def http(endpoint, method, suffix, body, timeout):
            primes.append(copy.deepcopy(body))
            cached = 10 if key(body) in cache else 0
            cache.add(key(body))
            return {"model": "m", "usage": {"prompt_tokens": 10, "completion_tokens": body["max_tokens"],
                                            "prompt_tokens_details": {"cached_tokens": cached}},
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant"}}]}

        def stream(endpoint, request, timeout):
            cached = 10 if key(request) in cache else 0
            cache.add(key(request))
            return {"latency_ms": 10.0, "ttft_ms": 2.0, "text_chunk_times_ms": [2.0, 10.0],
                    "output_sha256": "x", "finish_reason": "length",
                    "usage": {"prompt_tokens": 10, "completion_tokens": case["completion_tokens"],
                              "prompt_tokens_details": {"cached_tokens": cached}}}

        @contextmanager
        def process():
            yield object()

        manifest = {"model": "m", "launch": {"env": {}, "argv": argv or ["/bin/engine"]},
                    "timeouts": {"request": 5}}
        prepared = (manifest, ["/bin/true"], Path("/"), "digest", _endpoint("http://127.0.0.1:1/v1"), [])
        with tempfile.TemporaryDirectory() as raw, \
                patch.object(bench, "_start_server", lambda item, out: (process(), item[4])), \
                patch.object(bench.adapter, "ready_engine", lambda *a, **k: None), \
                patch.object(bench.adapter, "_http", side_effect=http), \
                patch.object(bench, "stream_completion", side_effect=stream), \
                patch.object(bench.adapter, "_owned_listener", lambda *a: True), \
                patch.object(bench, "_rss", lambda process: 1), \
                patch.object(bench, "host_state", lambda: {"thermal": "nominal", "low_power": False}):
            sample = bench._run_sample(prepared, case, Path(raw) / "sample")
        return sample, primes

    def case(self, policy, cached, content="Explain the cache."):
        return {"id": "c", "request": {"messages": [{"role": "user", "content": content}], "max_tokens": 4},
                "completion_tokens": 4, "cached_tokens": cached, "cache_policy": policy, "concurrency": 1}

    def test_cold_case_is_not_primed_with_its_own_prompt(self):
        case = self.case("cold", 0)
        sample, primes = self.run_sample(case)
        self.assertEqual(sample["responses"][0]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(len(primes), 2)
        for prime in primes:
            # Same untimed decode work and roles, but a different first message.
            self.assertEqual(prime["max_tokens"], 2)
            self.assertEqual([m["role"] for m in prime["messages"]], ["user"])
            self.assertNotEqual(prime["messages"][0]["content"], case["request"]["messages"][0]["content"])
            self.assertFalse(prime["messages"][0]["content"].startswith(case["request"]["messages"][0]["content"][:1]))

    def test_cold_case_list_content_is_also_distinct(self):
        content = [{"type": "text", "text": "Explain the cache."}]
        _, primes = self.run_sample(self.case("cold", 0, content))
        self.assertNotEqual(primes[0]["messages"][0]["content"], content)
        self.assertEqual(primes[0]["messages"][0]["content"][1:], content)

    def test_cold_case_on_cache_disabled_engine_primes_the_measured_shape(self):
        # No prefix cache to defeat: prime the exact prompt so prefill warms the measured length.
        case = self.case("cold", 0)
        argv = ["/bin/engine", "--prefix-cache-entries", "0", "--prefix-cache-disk=0"]
        _, primes = self.run_sample(case, argv=argv)
        self.assertEqual([p["messages"] for p in primes], [case["request"]["messages"]] * 2)

    def test_cold_case_without_text_content_primes_exact_request(self):
        for content in (None, []):
            request = {"messages": [{"role": "user", "content": content}], "max_tokens": 4}
            self.assertIs(bench._cold_prime_request(request), request)

    def test_warm_case_primes_its_exact_request(self):
        case = self.case("warm", 10)
        sample, primes = self.run_sample(case)
        self.assertEqual(sample["responses"][0]["usage"]["prompt_tokens_details"]["cached_tokens"], 10)
        self.assertEqual([p["messages"] for p in primes], [case["request"]["messages"]] * 2)


class ArmPolicyPrimingTests(unittest.TestCase):
    def test_both_arm_servers_are_primed_before_control_samples(self):
        events = []
        rows = ServedAcceptanceTests().rows()

        @contextmanager
        def server(name):
            yield name

        def request(item, process, case, location):
            events.append(("sample", item[0], location.parts[-2]))
            if len(events) > 30:
                raise ValueError("stop after first comparison samples")
            sample = copy.deepcopy(rows[0]["sample"])
            sample["rss_after_bytes"] = 100
            return sample

        manifest = {"cases": [{"id": "a"}, {"id": "b"}], "metric": "tokens_per_second", "server_policy": "arm"}
        prepared = [("A",), ("B",)]
        with tempfile.TemporaryDirectory() as raw, \
                patch.object(bench, "_load", return_value=(manifest, prepared, [], [], 5)), \
                patch.object(bench, "_wait_nominal", lambda *a, **k: None), \
                patch.object(bench, "_start_server", lambda item, out: (server(item[0]), None)), \
                patch.object(bench.adapter, "ready_engine", lambda *a, **k: None), \
                patch.object(bench, "_prime_server",
                             lambda item, process, case, out: events.append(("prime", item[0], case["id"]))), \
                patch.object(bench, "_request_sample", side_effect=request):
            report = bench.run_served_experiment("unused", Path(raw) / "run")
        self.assertEqual(report["verdict"], "EVIDENCE_FAILED")
        self.assertEqual(events[:2], [("prime", "A", "a"), ("prime", "B", "a")])
        self.assertEqual(sum(event[0] == "prime" for event in events), 2)
        self.assertEqual(events[2], ("sample", "A", "before"))


if __name__ == "__main__":
    unittest.main()
