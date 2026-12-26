"""Native parser, provenance, ownership, and failure coverage without an engine."""
from contextlib import ExitStack, contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from metal_xray import engine_profile as profile
from metal_xray.cli import main


SAMPLE = """Analysis of sampling worker (pid 123) every 1 millisecond
Process: worker [123]
Date/Time: 2026-12-08 00:00:00.000 +0000
Call graph:
    10 Thread_1
      10 main  (in worker) + 4  [0x1004]
        6 compute  (in worker) + 8  [0x2008]
        + 2 helper  (in worker) + 0  [0x3000]
        4 mach_msg2_trap  (in libsystem_kernel.dylib) + 8  [0x4008]
    5 Thread_2
      5 helper  (in worker) + 0  [0x3000]

Total number in stack (recursive counted multiple, when >=5):
    999 main
Sort by top of stack, same collapsed (when >= 5):
    ignored 999
Binary Images:
    ignored
"""


def native_xml(rows):
    columns = [("start", "start-time"), ("duration", "duration"), ("process", "process"), ("state", "gpu-state")]
    schema = "".join("<col><mnemonic>" + name + "</mnemonic><engineering-type>" + kind + "</engineering-type></col>"
                     for name, kind in columns)
    return '<trace-query-result><node><schema name="metal-gpu-intervals">' + schema + '</schema>' + rows + '</node></trace-query-result>'


class SampleParserTests(unittest.TestCase):
    def test_exclusive_counts_include_blocked_threads_without_double_counting(self):
        result = profile.parse_sample(SAMPLE, 123)
        counts = {row["frame"]: row["count"] for row in result["leaf_observations"]}
        self.assertEqual(counts, {"helper  (in worker)": 7, "compute  (in worker)": 4,
                                  "mach_msg2_trap  (in libsystem_kernel.dylib)": 4})
        self.assertEqual(result["thread_stack_observations"], 15)
        self.assertEqual(sum(counts.values()), 15)
        self.assertIsNotNone(result["sample_start_unix_ns"])
        self.assertFalse(result["individual_timestamps_available"])
        hypotheses = profile.rank_hypotheses(result)
        self.assertEqual(hypotheses[0]["frame"], "helper  (in worker)")
        self.assertTrue(all(row["predicted_speedup"] is None for row in hypotheses))
        self.assertTrue(all(row["causal_status"] == "unproven" for row in hypotheses))

    def test_wrong_pid_and_malformed_graph_fail_closed(self):
        for text, pid in [(SAMPLE, 999), (SAMPLE.replace("6 compute", "60 compute"), 123),
                          (SAMPLE.replace("    10 Thread_1\n", ""), 123),
                          (SAMPLE.replace("6 compute", "? compute"), 123), ("", 123)]:
            with self.subTest(text=text[:40], pid=pid), self.assertRaises(ValueError):
                profile.parse_sample(text, pid)

    def test_missing_timestamp_remains_unknown(self):
        parsed = profile.parse_sample(SAMPLE.replace("Date/Time:", "Unknown:"))
        self.assertIsNone(parsed["sample_start_unix_ns"])

    def test_unresolved_thread_weight_is_not_dropped(self):
        sample = SAMPLE.replace("      5 helper  (in worker) + 0  [0x3000]\n", "")
        result = profile.parse_sample(sample)
        self.assertEqual(sum(row["count"] for row in result["leaf_observations"]), 15)
        self.assertIn("<unresolved thread stack>", [row["frame"] for row in result["leaf_observations"]])


class NativeIntervalTests(unittest.TestCase):
    def test_native_references_and_process_filtering(self):
        text = native_xml('<row><start-time id="s">10</start-time><duration>20</duration>'
                          '<process id="p"><pid>123</pid></process><gpu-state id="g">Active</gpu-state></row>'
                          '<row><start-time ref="s"/><duration>30</duration><process ref="p"/><gpu-state ref="g"/></row>'
                          '<row><start-time>12</start-time><duration>99</duration>'
                          '<process><pid>999</pid></process><gpu-state>Active</gpu-state></row>')
        parsed = profile.parse_metal_intervals(text, 123)
        self.assertEqual([row["end_ns"] for row in parsed["intervals"]], [30, 40])
        self.assertTrue(all(row["gpu_active"] for row in parsed["intervals"]))
        self.assertEqual(parsed["other_process_rows_excluded"], 1)
        self.assertEqual(parsed["request_attribution"], "unavailable")

    def test_optional_sentinels_preserve_positions_and_other_process_filtering(self):
        text = native_xml('<row><start-time>10</start-time><duration>20</duration>'
                          '<process><pid>999</pid></process><gpu-state>Active</gpu-state><sentinel id="absent"/></row>'
                          '<row><start-time>30</start-time><duration>40</duration>'
                          '<process><pid>123</pid></process><sentinel/><gpu-frame-number ref="absent"/></row>')
        text = text.replace('</schema>', '<col><mnemonic>frame</mnemonic>'
                            '<engineering-type>gpu-frame-number</engineering-type></col></schema>')
        result = profile.parse_metal_intervals(text, 123)
        self.assertEqual(result["other_process_rows_excluded"], 1)
        self.assertEqual(result["intervals"][0]["start_ns"], 30)
        self.assertEqual(result["intervals"][0]["end_ns"], 70)
        self.assertIsNone(result["intervals"][0]["state"])
        self.assertFalse(result["intervals"][0]["gpu_active"])
        self.assertEqual(result["intervals"][0]["missing_optional_columns"], ["state", "frame"])

    def test_required_sentinels_fail_instead_of_inventing_timing_or_ownership(self):
        cells = ['<start-time>10</start-time>', '<duration>20</duration>',
                 '<process><pid>123</pid></process>', '<gpu-state>Active</gpu-state>']
        for index in range(3):
            with self.subTest(column=index):
                absent = cells[:]
                absent[index] = '<sentinel/>'
                with self.assertRaisesRegex(ValueError, "lacks required"):
                    profile.parse_metal_intervals(native_xml('<row>' + ''.join(absent) + '</row>'), 123)

    def test_unsupported_schema_and_dangling_references_rejected(self):
        good = native_xml('<row><start-time>10</start-time><duration>20</duration>'
                          '<process><pid>123</pid></process><gpu-state>Active</gpu-state></row>')
        bad = [good.replace("metal-gpu-intervals", "unknown"),
               good.replace('<start-time>10</start-time>', '<start-time ref="missing"/>'),
               good.replace('<duration>20</duration>', '<duration>-1</duration>'),
               good.replace('<duration>20</duration>', '<uint64>20</uint64>')]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                profile.parse_metal_intervals(text, 123)

    def test_gpu_unknown_state_is_not_activity(self):
        text = native_xml('<row><start-time>10</start-time><duration>20</duration>'
                          '<process><pid>123</pid></process><gpu-state>Unknown</gpu-state></row>')
        self.assertFalse(profile.parse_metal_intervals(text, 123)["intervals"][0]["gpu_active"])

    def test_overlapping_queues_and_categories_never_add_into_critical_path(self):
        spans = [{"kind": "gpu_busy", "start": 0, "end": 3, "evidence": "queue 1"},
                 {"kind": "gpu_busy", "start": 1, "end": 4, "evidence": "queue 2"},
                 {"kind": "cpu_wait", "start": 0, "end": 5, "evidence": "thread state"}]
        result = profile.summarize_spans(spans, (0, 6))
        self.assertEqual(result["by_kind_seconds"]["gpu_busy"], 4)
        self.assertEqual(result["wall_coverage_seconds"], 5)
        self.assertIsNone(result["critical_path_seconds"])
        self.assertIsNone(result["gpu_idle_seconds"])
        complete = profile.summarize_spans(spans, (0, 6), gpu_coverage_complete=True)
        self.assertEqual(complete["gpu_idle_seconds"], 2)
        self.assertIsNone(profile.summarize_spans([], (0, 6))["by_kind_seconds"]["gpu_busy"])

    def test_span_guesses_and_invalid_times_rejected(self):
        for span in [{"kind": "decode", "start": 0, "end": 1, "evidence": "name guess"},
                     {"kind": "launch", "start": 0, "end": 1},
                     {"kind": "setup", "start": float("nan"), "end": 1, "evidence": "native"}]:
            with self.assertRaises(ValueError):
                profile.summarize_spans([span], (0, 1))

    def test_platform_failure_preserves_native_artifact_without_fake_gpu_facts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "trace"
            source.write_bytes(b"native trace fixture")
            with patch.object(profile.sys, "platform", "linux"):
                result = profile.import_metal_trace(source, root / "import", 123)
            self.assertEqual(result["status"], "unavailable")
            self.assertIsNone(result["gpu_idle_seconds"])
            self.assertEqual((root / "import/metal.trace").read_bytes(), source.read_bytes())
            self.assertEqual(result["artifacts"][0]["sha256"], profile._sha(source))


class NativeClockTests(unittest.TestCase):
    # Actual xctrace time-info column/row shape, with its decimal Unix epoch.
    CLOCK = '''<trace-query-result><node><schema name="time-info">
    <col><mnemonic>update-time</mnemonic><engineering-type>sample-time</engineering-type></col>
    <col><mnemonic>mabs-epoch</mnemonic><engineering-type>mach-absolute-time</engineering-type></col>
    <col><mnemonic>mct-epoch</mnemonic><engineering-type>mach-continuous-time</engineering-type></col>
    <col><mnemonic>timebase-info</mnemonic><engineering-type>mach-timebase-info</engineering-type></col>
    <col><mnemonic>trace-start-time</mnemonic><engineering-type>time-since-epoch</engineering-type></col>
    </schema><row><sample-time id="1">0</sample-time>
    <mach-absolute-time>51892672745329</mach-absolute-time>
    <mach-continuous-time>55311198359591</mach-continuous-time>
    <mach-timebase-info><mach-timebase-info-field>125</mach-timebase-info-field>
    <mach-timebase-info-field>3</mach-timebase-info-field></mach-timebase-info>
    <time-since-epoch id="2">1796685173.056437016</time-since-epoch></row></node></trace-query-result>'''
    SCHEMAS = ["metal-gpu-intervals", "metal-application-intervals"]

    def setUp(self):
        self.anchor = profile.parse_time_info(self.CLOCK)
        self.epoch = self.anchor["trace_start_unix_ns"]
        self.window = {"start_unix_ns": self.epoch + 100000000,
                       "end_unix_ns": self.epoch + 500000000,
                       "start_monotonic_ns": 10000000000, "end_monotonic_ns": 10400000000}

    def analyze(self, rows, **kwargs):
        options = {"anchor": self.anchor, "request_window": self.window, "expected_pid": 123,
                   "schemas": self.SCHEMAS, "trace_duration_ns": 1000000000}
        options.update(kwargs)
        return profile.correlate_request_window(rows, **options)

    def test_native_epoch_keeps_decimal_nanoseconds_without_float_rounding(self):
        self.assertEqual(self.epoch, 1796685173056437016)
        referenced = self.CLOCK.replace('</node>', '<row><sample-time ref="1"/><sentinel/><sentinel/>'
                                       '<sentinel/><time-since-epoch ref="2"/></row></node>')
        self.assertEqual(profile.parse_time_info(referenced)["trace_start_unix_ns"], self.epoch)

    def test_missing_invalid_and_inconsistent_clock_anchors_fail(self):
        for xml in [self.CLOCK.replace('<time-since-epoch id="2">1796685173.056437016</time-since-epoch>', '<sentinel/>'),
                    self.CLOCK.replace("1796685173.056437016", "NaN"),
                    self.CLOCK.replace('name="time-info"', 'name="unknown"'),
                    self.CLOCK.replace('<sample-time id="1">0</sample-time>', '<sample-time id="1">10</sample-time>'),
                    self.CLOCK.replace('</node>', '<row><sample-time>1</sample-time><sentinel/><sentinel/>'
                                       '<sentinel/><time-since-epoch>1796685174</time-since-epoch></row></node>')]:
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                profile.parse_time_info(xml)

    def test_overlapping_intervals_and_other_pid_do_not_inflate_request_coverage(self):
        rows = [{"pid": pid, "start_ns": a, "end_ns": b, "schema": schema,
                 "state": "Active" if schema == "metal-gpu-intervals" else None, "event_type": "Encoding"}
                for pid, a, b, schema in [
                    (123, 100000000, 250000000, self.SCHEMAS[0]),
                    (123, 200000000, 300000000, self.SCHEMAS[0]),
                    (123, 250000000, 400000000, self.SCHEMAS[1]),
                    (123, 300000000, 450000000, self.SCHEMAS[1]),
                    (999, 0, 1000000000, self.SCHEMAS[0])]]
        result = self.analyze(rows)
        self.assertEqual(result["status"], "available")
        self.assertAlmostEqual(result["gpu_active_union_seconds"], 0.2)
        self.assertAlmostEqual(result["encoding_union_seconds"], 0.2)
        self.assertAlmostEqual(result["encoding_gpu_overlap_seconds"], 0.05)
        self.assertAlmostEqual(result["observed_activity_union_seconds"], 0.35)
        self.assertEqual(result["other_process_intervals_excluded"], 1)
        gap = result["largest_observed_gpu_activity_gaps"][0]
        self.assertEqual((gap["start_trace_ns"], gap["end_trace_ns"]), (300000000, 500000000))
        self.assertAlmostEqual(gap["encoding_overlap_seconds"], 0.15)
        self.assertIsNone(result["gpu_idle_seconds"])
        self.assertIsNone(result["critical_path_seconds"])
        self.assertEqual(result["request_attribution"], "temporal_only")

    def test_clock_jump_missing_anchor_or_missing_schema_remain_unknown(self):
        jump = dict(self.window, end_unix_ns=self.window["end_unix_ns"] + 2000000)
        for kwargs in [{"request_window": jump}, {"anchor": {"status": "unavailable"}},
                       {"schemas": ["metal-gpu-intervals"]}, {"trace_duration_ns": None}]:
            with self.subTest(kwargs=kwargs):
                result = self.analyze([], **kwargs)
                self.assertEqual(result["status"], "unavailable")
                self.assertIsNone(result["gpu_active_union_seconds"])
                self.assertIsNone(result["encoding_union_seconds"])
                self.assertEqual(result["largest_observed_gpu_activity_gaps"], [])

    def test_partial_trace_window_and_absent_observations_are_explicit(self):
        result = self.analyze([], trace_duration_ns=300000000)
        self.assertEqual(result["coverage"], "partial_window")
        self.assertEqual(result["covered_trace_window_ns"], [100000000, 300000000])
        self.assertEqual(result["window_coverage_fraction"], 0.5)
        self.assertEqual(result["gpu_active_union_seconds"], 0)
        self.assertEqual(result["unobserved_gpu_activity_seconds"], 0.2)
        self.assertIsNone(result["gpu_idle_seconds"])


class ProfilerReadinessTests(unittest.TestCase):
    def test_trace_wait_requires_notification_and_finite_deadline(self):
        process = SimpleNamespace(poll=lambda: None)
        read_fd, write_fd = os.pipe()
        try:
            with patch.object(profile.time, "monotonic", side_effect=[0, 11]):
                with self.assertRaisesRegex(TimeoutError, "did not signal"):
                    profile._wait_trace_started(process, read_fd)
            os.write(write_fd, b"\0\0\0\1")
            result = profile._wait_trace_started(process, read_fd)
            self.assertEqual(result["status"], "tracing_started")
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_recorder_exit_is_not_readiness(self):
        with self.assertRaisesRegex(ValueError, "exited before"):
            profile._wait_trace_started(SimpleNamespace(poll=lambda: 1), -1)

    def test_cpu_wait_needs_target_announcement_and_live_sampler(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "stderr.log"
            log.write_text("Sampling process 999 for 1 second\n")
            process = SimpleNamespace(poll=lambda: None)
            with patch.object(profile.time, "monotonic", side_effect=[0, 0, 11]), \
                    patch.object(profile.time, "sleep"):
                with self.assertRaisesRegex(TimeoutError, "did not announce"):
                    profile._wait_sample_started(process, directory, 123)
            log.write_text("Sampling process 123 for 1 second with 1 millisecond between samples\n")
            result = profile._wait_sample_started(process, directory, 123)
            self.assertEqual(result["status"], "sampling_announced")
            self.assertFalse(result["first_stack_time_verified"])
            with self.assertRaisesRegex(ValueError, "exited before request"):
                profile._wait_sample_started(SimpleNamespace(poll=lambda: 0), directory, 123)


class ProfileOwnershipTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "manifest.json"
        self.manifest = {"version": 1, "engine": "mlx-serve", "backend": "mlx",
                         "launch": {"argv": [sys.executable, "-c", "pass"]},
                         "base_url": "http://127.0.0.1:49123", "model": "fixture",
                         "request": {"model": "fixture", "messages": [{"role": "user", "content": "x"}], "max_tokens": 8},
                         "warmup": False}
        self.path.write_text(json.dumps(self.manifest))

    def test_occupied_endpoint_is_never_adopted(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.manifest["base_url"] = "http://127.0.0.1:" + str(sock.getsockname()[1])
            self.path.write_text(json.dumps(self.manifest))
            with patch.dict(os.environ, {}, clear=True), patch.object(profile.engine, "owned_process") as launch:
                with self.assertRaisesRegex(ValueError, "already occupied"):
                    profile.profile_engine(self.path, self.root / "profile")
            launch.assert_not_called()
        self.assertFalse((self.root / "profile").exists())

    def test_instrumentation_environment_is_rejected(self):
        for key in ("METAL_XRAY_CAPTURE_DIR", "DYLD_INSERT_LIBRARIES", "LD_PRELOAD", "METAL_CAPTURE_ENABLED"):
            with self.subTest(key=key), patch.dict(os.environ, {key: "fixture"}, clear=True):
                with self.assertRaisesRegex(ValueError, "instrumentation"):
                    profile.profile_engine(self.path, self.root / "profile")

    def test_non_native_platform_fails_cleanly_before_launch(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(profile.sys, "platform", "linux"), \
                patch.object(profile.engine, "_port_free"), patch.object(profile.engine, "owned_process") as launch:
            result = profile.profile_engine(self.path, self.root / "profile")
        launch.assert_not_called()
        self.assertFalse(result["ok"])
        self.assertIn("unavailable", result["error"])
        self.assertTrue((self.root / "profile/profile.json").is_file())
        self.assertEqual(len(result["artifact_set_sha256"]), 64)

    def test_listener_pid_cannot_escape_owned_group(self):
        with patch.object(profile.engine, "_owned_listener", return_value=True), \
                patch.object(profile.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="123\n")), \
                patch.object(profile.os, "getpgid", return_value=999):
            with self.assertRaisesRegex(ValueError, "ownership changed"):
                profile._listener_pid(SimpleNamespace(port=49123), SimpleNamespace(pid=123))

    def test_request_failure_retains_window_and_releases_both_owned_contexts(self):
        is_file = Path.is_file
        active = set()

        @contextmanager
        def owned(command, cwd, environment, output):
            target = 2 if command[0] == "/usr/bin/sample" else 1
            active.add(target)
            try:
                yield SimpleNamespace(pid=target)
            finally:
                active.remove(target)

        with patch.dict(os.environ, {}, clear=True), patch.object(profile.sys, "platform", "darwin"), \
                patch.object(profile.engine, "_port_free"), patch.object(profile.engine, "ready_engine"), \
                patch.object(profile.engine, "owned_process", side_effect=owned), \
                patch.object(profile, "_listener_pid", return_value=1), \
                patch.object(profile, "_identity", return_value={"pid": 1}), \
                patch.object(profile, "_wait_sample_started", return_value={"status": "sampling_announced"}), \
                patch.object(profile.engine, "_http", side_effect=TimeoutError("request deadline")), \
                patch.object(profile.Path, "is_file", autospec=True,
                             side_effect=lambda path: str(path) == "/usr/bin/sample" or is_file(path)), \
                patch.object(profile, "_sha", return_value="fixture-sha256"):
            result = profile.profile_engine(self.path, self.root / "profile")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "request deadline")
        self.assertIn("end_monotonic_ns", result["request_window"])
        self.assertFalse(active)
        self.assertEqual(result["hypotheses"], [])
        self.assertNotIn("work", result)

    def test_terminal_committed_work_and_missed_sample_are_not_fabricated(self):
        is_file = Path.is_file
        response = {"model": "fixture", "usage": {"prompt_tokens": 2, "completion_tokens": 3},
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}]}

        @contextmanager
        def owned(command, cwd, environment, output):
            sampler = command[0] == "/usr/bin/sample"
            if sampler:
                Path(command[-1]).write_text(SAMPLE)
            yield SimpleNamespace(pid=456 if sampler else 123, returncode=0, wait=lambda timeout: 0)

        with patch.dict(os.environ, {}, clear=True), patch.object(profile.sys, "platform", "darwin"), \
                patch.object(profile.engine, "_port_free"), patch.object(profile.engine, "ready_engine"), \
                patch.object(profile.engine, "owned_process", side_effect=owned), \
                patch.object(profile, "_listener_pid", return_value=123), \
                patch.object(profile, "_identity", return_value={"pid": 123}), \
                patch.object(profile, "_wait_sample_started", return_value={"status": "sampling_announced"}), \
                patch.object(profile.engine, "_http", return_value=response) as request, \
                patch.object(profile.Path, "is_file", autospec=True,
                             side_effect=lambda path: str(path) == "/usr/bin/sample" or is_file(path)), \
                patch.object(profile, "_sha", return_value="fixture-sha256"), \
                patch.object(profile.time, "time_ns", return_value=2000000000000000000), \
                patch.object(profile.engine, "_manifest",
                             return_value=(self.manifest, [sys.executable], self.root, "fixture-sha256",
                                           profile.engine._endpoint(self.manifest["base_url"]), [])):
            result = profile.profile_engine(self.path, self.root / "profile")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["work"]["committed_tokens"], 3)
        self.assertNotEqual(result["work"]["committed_tokens"], self.manifest["request"]["max_tokens"])
        self.assertEqual(request.call_args.args[3], dict(self.manifest["request"], stream=False))
        self.assertEqual(result["hypotheses"], [])
        self.assertIn("sampling missed", result["cpu"]["request_scope"])
        self.assertIsNone(result["gpu"]["busy_seconds"])

    def _native_readiness_case(self, failure=None):
        is_file = Path.is_file
        events = []

        @contextmanager
        def owned(command, cwd, environment, output):
            native = command[0] == "xcrun"
            sampler = command[0] == "/usr/bin/sample"
            events.append("native-launch" if native else "cpu-launch" if sampler else "engine-launch")
            if sampler:
                Path(command[-1]).write_text(SAMPLE)
            yield SimpleNamespace(pid=456 if sampler else 123, returncode=1 if native else 0,
                                  wait=lambda timeout: 0, poll=lambda: None)

        @contextmanager
        def notification():
            events.append("notification-registered")
            yield "fixture-notification", -1

        def native_ready(*args):
            if failure:
                raise failure
            events.append("native-ready")
            return {"observed_monotonic_ns": profile.time.monotonic_ns()}

        def cpu_ready(*args):
            events.append("cpu-ready")
            return {"status": "sampling_announced"}

        def request(*args):
            events.append("request")
            return {"model": "fixture", "usage": {"prompt_tokens": 2, "completion_tokens": 3},
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}]}

        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {}, clear=True))
            for target, name, replacement in [
                    (profile.sys, "platform", "darwin"),
                    (profile.engine, "_port_free", lambda endpoint: None),
                    (profile.engine, "ready_engine", lambda *args: None),
                    (profile.engine, "owned_process", owned),
                    (profile, "_listener_pid", lambda *args: 123),
                    (profile, "_identity", lambda *args: {"pid": 123}),
                    (profile, "_trace_start_notification", notification),
                    (profile, "_wait_trace_started", native_ready),
                    (profile, "_wait_sample_started", cpu_ready),
                    (profile.engine, "_http", request),
                    (profile.Path, "is_file", lambda path: str(path) == "/usr/bin/sample" or is_file(path)),
                    (profile, "_sha", lambda path: "fixture-sha256"),
                    (profile.engine, "_manifest", lambda path:
                        (self.manifest, [sys.executable], self.root, "fixture-sha256",
                         profile.engine._endpoint(self.manifest["base_url"]), []))]:
                stack.enter_context(patch.object(target, name, replacement))
            result = profile.profile_engine(self.path, self.root / "profile", profile.ProfileConfig(native_metal=True))
        return result, events

    def test_request_and_cpu_sampling_wait_for_native_recording(self):
        result, events = self._native_readiness_case()
        self.assertTrue(result["ok"], result)
        self.assertLess(events.index("notification-registered"), events.index("native-launch"))
        self.assertLess(events.index("native-ready"), events.index("cpu-launch"))
        self.assertLess(events.index("cpu-ready"), events.index("request"))
        self.assertEqual(result["work"]["committed_tokens"], 3)

    def test_missing_native_start_event_never_sends_unprofiled_request(self):
        result, events = self._native_readiness_case(TimeoutError("native recording readiness deadline"))
        self.assertFalse(result["ok"])
        self.assertNotIn("request", events)
        self.assertNotIn("cpu-launch", events)
        self.assertNotIn("work", result)
        self.assertNotIn("request_window", result)

    def test_configuration_limits_are_finite(self):
        for kwargs in ({"seconds": 0}, {"seconds": True}, {"seconds": 31}, {"interval_ms": 0}, {"native_metal": "yes"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile.ProfileConfig(**kwargs)


class ShaderProfileTests(unittest.TestCase):
    XML = """<trace-query-result><node><schema name="metal-shader-profiler-intervals">
<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>name</mnemonic></col><col><mnemonic>process</mnemonic></col></schema>
<row><start>10</start><duration>100</duration><name fmt="affine_qmv_fast (1)"/><process id="p1" fmt="mlx-serve (42)"><pid id="pid42">42</pid></process></row>
<row><start>20</start><duration>300</duration><name fmt="sdpa_vector (2)"/><process ref="p1"/></row>
<row><start>30</start><duration>600</duration><name fmt="affine_qmv_fast (1)"/><process fmt="mlx-serve (42)"><pid ref="pid42"/></process></row>
<row><start>40</start><duration>999</duration><name fmt="other"/><process fmt="python (7)"><pid id="pid7">7</pid></process></row>
</node></trace-query-result>"""

    def test_parse_matches_exact_pid_including_refs_and_reports_counts(self):
        info = profile.parse_shader_intervals(self.XML, 42)
        self.assertAlmostEqual(info["total_seconds"], 1e-6)
        self.assertEqual([k["name"] for k in info["kernels"]], ["affine_qmv_fast", "sdpa_vector"])
        self.assertEqual([k["samples"] for k in info["kernels"]], [2, 1])
        self.assertAlmostEqual(info["kernels"][0]["share"], 0.7)
        self.assertAlmostEqual(info["kernels"][1]["share"], 0.3)
        self.assertEqual(info["matched_rows"], 3)
        self.assertEqual(info["excluded_rows"], 1)

    def test_parse_pid_element_overrides_spoofed_fmt_label(self):
        xml = """<trace-query-result><node><schema name="metal-shader-profiler-intervals">
<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>name</mnemonic></col><col><mnemonic>process</mnemonic></col></schema>
<row><start>10</start><duration>100</duration><name fmt="spoof"/><process fmt="fake (42)"><pid id="pid7">7</pid></process></row>
</node></trace-query-result>"""
        info = profile.parse_shader_intervals(xml, 42)
        self.assertEqual(info["matched_rows"], 0)
        self.assertEqual(info["excluded_rows"], 1)
        self.assertEqual(info["kernels"], [])

    def test_parse_accepts_integer_string_pid_and_rejects_invalid_pids(self):
        self.assertEqual(profile.parse_shader_intervals(self.XML, "42")["matched_rows"], 3)
        for bad in ("mlx-serve", True, False, 0, -1, "0", "²"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile.parse_shader_intervals(self.XML, bad)

    def test_parse_rejects_negative_duration_missing_ref_and_malformed_xml(self):
        bad_duration = self.XML.replace("<duration>100</duration>", "<duration>-5</duration>")
        bad_ref = self.XML.replace('ref="pid42"', 'ref="missing"')
        bad_schema = self.XML.replace("metal-shader-profiler-intervals", "wrong-schema")
        for xml in (bad_duration, bad_ref, bad_schema, "<trace-query-result><unclosed>"):
            with self.assertRaises(ValueError):
                profile.parse_shader_intervals(xml, 42)
        unnamed_no_table = self.XML.replace(' name="metal-shader-profiler-intervals"', "")
        with self.assertRaises(ValueError):
            profile.parse_shader_intervals(unnamed_no_table, 42)
        sentinel_xml = self.XML.replace('<name fmt="sdpa_vector (2)"/>', '<sentinel/>')
        parsed = profile.parse_shader_intervals(sentinel_xml, 42)
        self.assertEqual([k["name"] for k in parsed["kernels"]], ["affine_qmv_fast"])


    def test_parse_wrong_pid_is_empty_not_success(self):
        info = profile.parse_shader_intervals(self.XML, 99)
        self.assertEqual(info["kernels"], [])
        self.assertEqual(info["matched_rows"], 0)
        self.assertEqual(info["excluded_rows"], 4)

    def test_prompt_argv_handles_equals_flags_and_preserves_vision_plugins(self):
        argv = profile._prompt_argv([
            "/engine", "--model", "/pack", "--serve", "--host=127.0.0.1",
            "--port", "18461", "--ctx-size", "512", "--max-tokens=4",
            "--prompt", "old", "--no-pld", "--no-vision", "--no-plugins",
        ], "hello", 16)
        self.assertNotIn("--serve", argv)
        self.assertNotIn("--host=127.0.0.1", argv)
        self.assertNotIn("--port", argv)
        self.assertNotIn("18461", argv)
        self.assertNotIn("--max-tokens=4", argv)
        self.assertNotIn("old", argv)
        self.assertIn("--no-pld", argv)
        self.assertIn("--no-vision", argv)
        self.assertIn("--no-plugins", argv)
        self.assertEqual(argv[-4:], ["--prompt", "hello", "--max-tokens", "16"])

    def test_prompt_argv_rejects_missing_value_and_unsupported_engine(self):
        with self.assertRaises(ValueError):
            profile._prompt_argv(["/engine", "--port", "--model", "/pack"], "hi", 16)
        with self.assertRaises(ValueError):
            profile._prompt_argv(["/engine", "--model", "/pack"], "hi", 16, engine_name="cooler")

    def manifest(self):
        return {"launch": {"env": {}}, "engine": "mlx-serve", "backend": "metal"}

    def launch(self, output, target, export="", *, wait_side_effect=None, sha_values=None, record_status=0):
        def wait(timeout=None):
            if wait_side_effect is not None and timeout is not None and timeout > 10:
                raise wait_side_effect
            return 0
        popen = SimpleNamespace(wait=wait, returncode=record_status, pid=123)
        run = SimpleNamespace(returncode=0, stdout=export, stderr="")
        shas = iter(sha_values) if sha_values is not None else None
        sha_mock = (lambda path: next(shas)) if shas is not None else (lambda path: "sha")
        return [patch.dict(os.environ, {}, clear=True),
                patch.object(profile.sys, "platform", "darwin"),
                patch.object(profile.shutil, "which", return_value="/usr/bin/xcrun"),
                patch.object(profile.engine, "_manifest",
                             return_value=(self.manifest(), ["/bin/engine"], Path("/tmp"), "sha", None, [])),
                patch.object(profile.subprocess, "Popen", return_value=popen),
                patch.object(profile, "_launched_process", return_value=target),
                patch.object(profile.subprocess, "run", return_value=run),
                patch.object(profile, "_sha", side_effect=sha_mock)]

    def test_shader_profile_rejects_capture_and_instrumentation_env(self):
        for manifest in (
            {"capture": {"enabled": True}, "launch": {"env": {}}, "engine": "mlx-serve"},
            {"launch": {"env": {"DYLD_INSERT_LIBRARIES": "/tmp/hook.dylib"}}, "engine": "mlx-serve"},
            {"launch": {"env": {"METAL_CAPTURE_ENABLED": "1"}}, "engine": "mlx-serve"},
        ):
            with tempfile.TemporaryDirectory() as directory, \
                 patch.dict(os.environ, {}, clear=True), \
                 patch.object(profile.sys, "platform", "darwin"), \
                 patch.object(profile.shutil, "which", return_value="/usr/bin/xcrun"), \
                 patch.object(profile.engine, "_manifest",
                              return_value=(manifest, ["/bin/engine"], Path("/tmp"), "sha", None, [])):
                with self.assertRaises(ValueError):
                    profile.shader_profile("m", Path(directory) / "out", "p")

    def test_shader_profile_reports_target_failure_and_allows_time_limit_stop(self):
        bad = {"pid": 42, "exit_status": "1", "termination_reason": "crash", "name": "engine", "end_reason": None}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            with ExitStack() as stack:
                for cm in self.launch(output, bad):
                    stack.enter_context(cm)
                report = profile.shader_profile("m", output, "p")
        self.assertFalse(report["ok"])
        self.assertIn("did not exit cleanly", report["reason"])

        timed = {"pid": 42, "exit_status": None, "termination_reason": None, "name": "engine",
                 "end_reason": "Time limit reached"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            with ExitStack() as stack:
                for cm in self.launch(output, timed, self.XML):
                    stack.enter_context(cm)
                report = profile.shader_profile("m", output, "p")
        self.assertTrue(report["ok"])
        self.assertIn("scope", report)
        self.assertTrue(any("time-limit" in item for item in report["limitations"]))

        crashed_at_limit = {"pid": 42, "exit_status": "1", "termination_reason": "exit(1)",
                            "name": "engine", "end_reason": "Time limit reached"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            with ExitStack() as stack:
                for cm in self.launch(output, crashed_at_limit, self.XML):
                    stack.enter_context(cm)
                report = profile.shader_profile("m", output, "p")
        self.assertFalse(report["ok"])

    def test_shader_profile_reads_the_trace_when_xctrace_exits_nonzero(self):
        def record(target, *, saved=True):
            with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                output = Path(directory) / "out"
                for cm in self.launch(output, target, self.XML, record_status=54):
                    stack.enter_context(cm)
                popen = profile.subprocess.Popen.return_value

                def start(*args, **kwargs):
                    if saved:
                        (output / "metal.trace").mkdir()
                    return popen

                profile.subprocess.Popen.side_effect = start
                if isinstance(target, Exception):
                    profile._launched_process.side_effect = target
                report = profile.shader_profile("m", output, "p")
                self.assertEqual(json.loads((output / "shader-profile.json").read_text())["ok"], report["ok"])
                return report

        timed = {"pid": 42, "exit_status": None, "termination_reason": None, "name": "engine",
                 "end_reason": "Time limit reached"}
        report = record(timed)
        self.assertTrue(report["ok"])
        self.assertTrue(report["kernels"])
        self.assertTrue(any("time-limit" in item for item in report["limitations"]))
        self.assertTrue(any("exited with status 54" in item for item in report["limitations"]))
        # As recorded with Xcode 16.4: xctrace kills the target at the limit.
        killed = {**timed, "exit_status": "9", "termination_reason": "SIGKILL"}
        self.assertTrue(record(killed)["ok"])
        self.assertFalse(record({**killed, "end_reason": "Target app exited"})["ok"])

        crashed = {"pid": 42, "exit_status": "1", "termination_reason": "exit(1)", "name": "engine", "end_reason": None}
        report = record(crashed)
        self.assertFalse(report["ok"])
        self.assertIn("did not exit cleanly", report["reason"])
        self.assertEqual(report["kernels"], [])

        clean = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine", "end_reason": None}
        for name, target, saved in (("no trace", timed, False), ("target exited cleanly", clean, True),
                                    ("unreadable trace", ValueError("trace target export failed"), True)):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "xctrace record failed.*54"):
                record(target, saved=saved)

    def test_shader_profile_kills_process_group_on_timeout_and_interrupt(self):
        target = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine", "end_reason": None}
        for exc, expected in (
            (profile.subprocess.TimeoutExpired("xcrun", 190), ValueError),
            (KeyboardInterrupt(), KeyboardInterrupt),
        ):
            killed = []
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "out"
                with ExitStack() as stack:
                    for cm in self.launch(output, target, wait_side_effect=exc):
                        stack.enter_context(cm)
                    stack.enter_context(patch.object(profile.os, "killpg",
                                                     side_effect=lambda p, s: killed.append((p, s))))
                    with self.assertRaises(expected):
                        profile.shader_profile("m", output, "p")
                self.assertTrue(killed)
                self.assertTrue((output / "record.log").is_file())
                self.assertEqual((output / "record.log").stat().st_mode & 0o777, 0o600)

    def test_shader_profile_detects_executable_drift(self):
        target = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine", "end_reason": None}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            with ExitStack() as stack:
                for cm in self.launch(output, target, self.XML, sha_values=["different-sha"]):
                    stack.enter_context(cm)
                with self.assertRaisesRegex(ValueError, "executable changed"):
                    profile.shader_profile("m", output, "p")

    def test_shader_profile_empty_samples_is_not_success(self):
        target = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine", "end_reason": None}
        other = self.XML.replace("<pid id=\"pid42\">42</pid>", "<pid id=\"pid42\">7</pid>")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            with ExitStack() as stack:
                for cm in self.launch(output, target, other):
                    stack.enter_context(cm)
                report = profile.shader_profile("m", output, "p")
        self.assertFalse(report["ok"])
        self.assertIn("no shader samples", report["reason"])

    def test_launched_process_reads_single_run_toc_and_writes_export_log_on_failure(self):
        toc = ('<trace-toc><run number="1"><info><target>'
               '<process type="launched" pid="77131" return-exit-status="0" '
               'termination-reason="exit(0)" name="mlx-serve"/></target>'
               '<summary><end-reason>Target app exited</end-reason></summary></info></run></trace-toc>')
        run = SimpleNamespace(returncode=0, stdout=toc, stderr="")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(profile.subprocess, "run", return_value=run):
                target = profile._launched_process(Path("/tmp/trace"), output)
            self.assertEqual(target["pid"], 77131)
            self.assertEqual(target["exit_status"], "0")
            self.assertEqual(target["name"], "mlx-serve")
            self.assertEqual(target["end_reason"], "Target app exited")
            self.assertEqual((output / "toc.xml").stat().st_mode & 0o777, 0o600)

            failed = SimpleNamespace(returncode=1, stdout="", stderr="xctrace boom")
            with patch.object(profile.subprocess, "run", return_value=failed):
                with self.assertRaises(ValueError):
                    profile._launched_process(Path("/tmp/trace"), output)
            self.assertEqual((output / "export.log").read_text(), "xctrace boom")
            self.assertEqual((output / "export.log").stat().st_mode & 0o777, 0o600)

    def test_launched_process_rejects_missing_target_multi_run_and_bad_xml(self):
        for xml in (
            "<trace-toc><run/></trace-toc>",
            "<trace-toc><run/><run/></trace-toc>",
            "<trace-toc><unclosed>",
        ):
            run = SimpleNamespace(returncode=0, stdout=xml, stderr="")
            with patch.object(profile.subprocess, "run", return_value=run):
                with self.assertRaises(ValueError):
                    profile._launched_process(Path("/tmp/trace"))

    def test_cli_shader_profile_failure_exits_2(self):
        with patch.object(profile, "shader_profile", return_value={"ok": False, "reason": "no samples"}):
            with tempfile.TemporaryDirectory() as directory:
                with redirect_stdout(io.StringIO()):
                    code = main(["shader-profile", "m", "--output", directory, "--prompt", "p", "--max-tokens", "4"])
        self.assertEqual(code, 2)

    def test_parse_shader_intervals_window_buckets_and_avg_us(self):
        xml = """<trace-query-result><node><schema name="metal-shader-profiler-intervals">
<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>name</mnemonic></col><col><mnemonic>process</mnemonic></col></schema>
<row><start>500000000</start><duration>400000</duration><name fmt="load_kernel (1)"/><process id="p1" fmt="sushi (42)"><pid id="pid42">42</pid></process></row>
<row><start>2500000000</start><duration>200000</duration><name fmt="decode_a (2)"/><process ref="p1"/></row>
<row><start>3000000000</start><duration>600000</duration><name fmt="decode_a (2)"/><process ref="p1"/></row>
<row><start>4500000000</start><duration>100000</duration><name fmt="tail_kernel (3)"/><process ref="p1"/></row>
</node></trace-query-result>"""
        info = profile.parse_shader_intervals(xml, 42, start_after=2.0, end_before=4.0, bucket_seconds=1.0)
        self.assertEqual(info["matched_rows"], 2)
        self.assertEqual(info["window_excluded_rows"], 2)
        self.assertEqual([k["name"] for k in info["kernels"]], ["decode_a"])
        self.assertAlmostEqual(info["kernels"][0]["avg_us"], 400.0)
        self.assertEqual(len(info["buckets"]), 2)
        self.assertEqual(info["buckets"][0]["start_s"], 2.0)
        self.assertEqual(info["buckets"][0]["end_s"], 3.0)
        self.assertEqual(info["buckets"][0]["top_kernels"][0]["name"], "decode_a")

        for kwargs in (
            {"start_after": -1.0},
            {"start_after": True},
            {"end_before": 0.0},
            {"start_after": 3.0, "end_before": 2.0},
            {"bucket_seconds": 0.0},
            {"bucket_seconds": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile.parse_shader_intervals(xml, 42, **kwargs)

    def test_prompt_argv_supports_sushi_serve_and_bench_manifests(self):
        argv = profile._prompt_argv([
            "/bin/sushi", "serve", "--model", "/packs/qwen4", "--host", "127.0.0.1",
            "--port", "18080", "--api-key", "secret", "--kv-quant", "q8", "--no-mtp",
            "--api-key-strict", "--log-file=off",
        ], prompt=None, max_tokens=256, engine_name="sushi", bench_output=Path("/tmp/out/sushi-bench"))
        self.assertEqual(argv[:4], ["/bin/sushi", "bench", "--model", "/packs/qwen4"])
        self.assertIn("--kv-quant", argv)
        self.assertIn("q8", argv)
        self.assertIn("--no-mtp", argv)
        self.assertNotIn("--host", argv)
        self.assertNotIn("--port", argv)
        self.assertNotIn("--api-key", argv)
        self.assertNotIn("secret", argv)
        self.assertNotIn("--api-key-strict", argv)
        self.assertEqual(argv[-7:], ["--rungs", "4k", "--tokens", "256", "--code-only", "--out", "/tmp/out/sushi-bench"])

        bench_argv = profile._prompt_argv(
            ["/bin/sushi", "bench", "--model=/packs/qwen4", "--rungs", "8k", "--tokens", "64", "--out", "/old"],
            max_tokens=512, engine_name="sushi",
        )
        self.assertEqual(bench_argv, ["/bin/sushi", "bench", "--model=/packs/qwen4", "--rungs", "4k", "--tokens", "512", "--code-only"])

        with self.assertRaisesRegex(ValueError, "--model"):
            profile._prompt_argv(["/bin/sushi", "serve", "--port", "8080"], engine_name="sushi")

    def test_shader_profile_forwards_launch_env_and_reports_metal4_empty_hint(self):
        target = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "sushi", "end_reason": None}
        sushi_manifest = {
            "launch": {"env": {"DYLD_LIBRARY_PATH": "/opt/mlx/lib", "SUSHI_MTP_TRACE": "1"}},
            "engine": "sushi",
            "backend": "sushi-cooler",
        }
        empty_xml = """<trace-query-result><node><schema name="metal-shader-profiler-intervals">
<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>name</mnemonic></col><col><mnemonic>process</mnemonic></col></schema>
</node></trace-query-result>"""
        seen_records = []

        def fake_popen(cmd, **kwargs):
            seen_records.append(list(cmd))
            return SimpleNamespace(wait=lambda timeout=None: 0, returncode=0, pid=123)

        with tempfile.TemporaryDirectory() as directory:
            out1 = Path(directory) / "out_m4"
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {}, clear=True))
                stack.enter_context(patch.object(profile.sys, "platform", "darwin"))
                stack.enter_context(patch.object(profile.shutil, "which", return_value="/usr/bin/xcrun"))
                stack.enter_context(patch.object(
                    profile.engine, "_manifest",
                    return_value=(sushi_manifest, ["/bin/sushi", "serve", "--model", "/pack"], Path("/tmp"), "sha", None, []),
                ))
                stack.enter_context(patch.object(profile.subprocess, "Popen", side_effect=fake_popen))
                stack.enter_context(patch.object(profile, "_launched_process", return_value=target))
                stack.enter_context(patch.object(profile.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=empty_xml, stderr="")))
                stack.enter_context(patch.object(profile, "_sha", return_value="sha"))
                report = profile.shader_profile("m", out1, seconds=15, max_tokens=256)

            self.assertFalse(report["ok"])
            self.assertIn("Metal 4", report["reason"])
            self.assertIn("--metal3-counters", report["reason"])
            launch_idx = seen_records[0].index("--launch")
            self.assertIn("--env", seen_records[0][:launch_idx])
            self.assertIn("DYLD_LIBRARY_PATH=/opt/mlx/lib", seen_records[0][:launch_idx])
            self.assertIn("SUSHI_MTP_TRACE=1", seen_records[0][:launch_idx])

            out2 = Path(directory) / "out_m3"
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {}, clear=True))
                stack.enter_context(patch.object(profile.sys, "platform", "darwin"))
                stack.enter_context(patch.object(profile.shutil, "which", return_value="/usr/bin/xcrun"))
                stack.enter_context(patch.object(
                    profile.engine, "_manifest",
                    return_value=(sushi_manifest, ["/bin/sushi", "serve", "--model", "/pack"], Path("/tmp"), "sha", None, []),
                ))
                stack.enter_context(patch.object(profile.subprocess, "Popen", side_effect=fake_popen))
                stack.enter_context(patch.object(profile, "_launched_process", return_value=target))
                stack.enter_context(patch.object(profile.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=self.XML, stderr="")))
                stack.enter_context(patch.object(profile, "_sha", return_value="sha"))
                report2 = profile.shader_profile("m", out2, seconds=15, max_tokens=256, metal3_counters=True, bucket_seconds=1.0)

            self.assertTrue(report2["ok"])
            launch_idx2 = seen_records[1].index("--launch")
            self.assertIn("SUSHI_METAL4=0", seen_records[1][:launch_idx2])
            self.assertIn("buckets", report2)
            self.assertTrue(any("SUSHI_METAL4=0" in item for item in report2["limitations"]))

    def test_cli_shader_profile_forwards_window_bucket_and_metal3_flags(self):
        seen = {}

        def fake_shader_profile(*args, **kwargs):
            seen["args"] = args
            seen["kwargs"] = kwargs
            return {"ok": True, "kernels": []}

        with patch.object(profile, "shader_profile", side_effect=fake_shader_profile):
            with tempfile.TemporaryDirectory() as directory:
                with redirect_stdout(io.StringIO()):
                    code = main([
                        "shader-profile", "m", "--output", directory,
                        "--seconds", "20", "--max-tokens", "256",
                        "--start-after", "4.0", "--end-before", "12.0",
                        "--bucket-seconds", "2.0", "--metal3-counters",
                    ])
        self.assertEqual(code, 0)
        self.assertEqual(seen["args"], ("m", directory, None, 20))
        self.assertEqual(seen["kwargs"], {
            "max_tokens": 256,
            "start_after": 4.0,
            "end_before": 12.0,
            "bucket_seconds": 2.0,
            "metal3_counters": True,
        })

if __name__ == "__main__":
    unittest.main()
