"""Unit & CLI tests for cross-boundary CPU / GPU / SSD stream-xray analysis and Perfetto export."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from metal_xray import cli, reporting, stream_xray
from test_engine_profile import native_xml


class StreamXrayTests(unittest.TestCase):
    def _sample_events_jsonl(self) -> str:
        # 10 ms total window [0, 10_000_000 ns]:
        # GPU passes: [0, 4ms] and [7ms, 10ms] -> 7ms busy (70%), 3ms idle [4ms, 7ms]
        # SSD pread L18: [2ms, 6ms] (4ms total; 2ms overlapped with GPU, 2ms during idle), 16 MiB (2x 8 MiB or 1x 16 MiB)
        # Explicit gpu.wait_slab L18: [4ms, 6ms] -> 2ms stalled on SSD (20%)
        # CPU verify_build: [6ms, 7ms] -> 1ms stalled on CPU (10%)
        base = 1_000_000_000_000
        rows = [
            {"v": 1, "ts_ns": base + 0,         "dur_ns": 4_000_000, "lane": "gpu", "event": "gpu.pass",         "tid": "gpu0",   "layer": -1, "bytes": 0},
            {"v": 1, "ts_ns": base + 2_000_000, "dur_ns": 4_000_000, "lane": "ssd", "event": "ssd.pread",        "tid": "fill-0", "layer": 18, "bytes": 16 * 1024 * 1024, "meta": {"direct": True, "hits": 2, "misses": 8}},
            {"v": 1, "ts_ns": base + 4_000_000, "dur_ns": 2_000_000, "lane": "gpu", "event": "gpu.wait_slab",    "tid": "main",   "layer": 18, "bytes": 0},
            {"v": 1, "ts_ns": base + 6_000_000, "dur_ns": 1_000_000, "lane": "cpu", "event": "cpu.verify_build", "tid": "main",   "layer": -1, "bytes": 0},
            {"v": 1, "ts_ns": base + 7_000_000, "dur_ns": 3_000_000, "lane": "gpu", "event": "gpu.pass",         "tid": "gpu0",   "layer": -1, "bytes": 0},
        ]
        return "\n".join(json.dumps(r) for r in rows) + "\n"

    def test_critical_path_exact_decomposition_and_ssd_forensics(self):
        with tempfile.TemporaryDirectory() as directory:
            tl = Path(directory) / "timeline.jsonl"
            tl.write_text(self._sample_events_jsonl(), encoding="utf-8")
            events = stream_xray.parse_timeline_jsonl(tl)
            self.assertEqual(len(events), 5)

            rep = stream_xray.analyze_stream_timeline(events, nvme_ceiling_gbs=6.5)
            self.assertTrue(rep["ok"])
            cp = rep["critical_path"]
            self.assertEqual(cp["attribution_mode"], "explicit_causal")
            self.assertAlmostEqual(cp["window_ms"], 10.0)
            self.assertAlmostEqual(cp["gpu_busy_ms"], 7.0)
            self.assertAlmostEqual(cp["gpu_busy_pct"], 70.0)
            self.assertAlmostEqual(cp["stalled_on_ssd_ms"], 2.0)
            self.assertAlmostEqual(cp["stalled_on_ssd_pct"], 20.0)
            self.assertAlmostEqual(cp["stalled_on_cpu_ms"], 1.0)
            self.assertAlmostEqual(cp["stalled_on_cpu_pct"], 10.0)
            self.assertAlmostEqual(cp["unattributed_idle_ms"], 0.0)
            # 2ms of the 4ms SSD pread overlapped with GPU [2ms, 4ms] => 50% hidden!
            self.assertAlmostEqual(cp["ssd_overlapped_ms"], 2.0)
            self.assertAlmostEqual(cp["ssd_overlap_pct"], 50.0)

            ssd = rep["ssd"]
            self.assertEqual(ssd["reads"], 1)
            self.assertEqual(ssd["reads_direct"], 1)
            self.assertAlmostEqual(ssd["read_mb"], 16.0)
            self.assertAlmostEqual(ssd["cache_hit_pct"], 20.0)
            self.assertEqual(ssd["read_size_histogram"][">=1MiB"], 1)
            self.assertEqual(rep["layer_hotspots"][0]["layer"], 18)
            self.assertAlmostEqual(rep["layer_hotspots"][0]["wait_ms"], 2.0)

            cats = {f["category"] for f in rep["findings"]}
            self.assertIn("ssd_stall", cats)
            self.assertIn("cache_thrash", cats)
            self.assertIn("cpu_stall", cats)

    def test_perfetto_export_and_cli_stream_analyze_markdown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tl = root / "timeline.jsonl"
            tl.write_text(self._sample_events_jsonl(), encoding="utf-8")
            pf = root / "out.pftrace.json"
            md = root / "report.md"

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = cli.main([
                    "stream-analyze", str(tl),
                    "--perfetto", str(pf),
                    "--report-md", str(md),
                    "--format", "markdown",
                ])
            self.assertEqual(code, 0, err.getvalue())
            rendered = out.getvalue()
            self.assertIn("### CPU / GPU / SSD Stream X-Ray", rendered)
            self.assertIn("GPU Stalled on SSD", rendered)
            self.assertIn("L18", rendered)
            self.assertTrue(md.is_file())
            self.assertTrue(pf.is_file())

            pf_data = json.loads(pf.read_text(encoding="utf-8"))
            self.assertIn("traceEvents", pf_data)
            x_events = [e for e in pf_data["traceEvents"] if e.get("ph") == "X"]
            self.assertEqual(len(x_events), 5)
            self.assertTrue(any(e["name"] == "ssd.pread L18" and e["pid"] == 3 for e in x_events))

    def test_xctrace_file_activity_parser_and_temporal_fallback(self):
        xml = """<trace-query-result><node><schema name="syscall">
<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>operation</mnemonic></col><col><mnemonic>bytes</mnemonic></col>
<col><mnemonic>path</mnemonic></col><col><mnemonic>process</mnemonic></col></schema>
<row><start>2000000</start><duration>3000000</duration><operation fmt="pread"/><bytes>32768</bytes>
<path fmt="/models/shard.safetensors"/><process fmt="sushi (42)"><pid id="p42">42</pid></process></row>
<row><start>6000000</start><duration>1000000</duration><operation fmt="pwrite"/><bytes>65536</bytes>
<path fmt="/tmp/cache.kvp"/><process fmt="sushi (42)"><pid ref="p42"/></process></row>
<row><start>7000000</start><duration>500000</duration><operation fmt="pread"/><bytes>4096</bytes>
<path fmt="/other"/><process fmt="other (9)"><pid id="p9">9</pid></process></row>
</node></trace-query-result>"""
        io_events = stream_xray.parse_xctrace_file_activity(xml, pid=42)
        self.assertEqual(len(io_events), 2)
        self.assertEqual(io_events[0]["event"], "ssd.pread")
        self.assertEqual(io_events[0]["bytes"], 32768)
        self.assertEqual(io_events[1]["event"], "ssd.kvp_write")

        # Combined with GPU passes (no explicit wait_slab) -> falls back to temporal_overlap cleanly
        combined = [
            {"v": 1, "ts_ns": 0, "dur_ns": 3_000_000, "lane": "gpu", "event": "gpu.pass", "tid": "gpu0", "layer": -1, "bytes": 0, "meta": {}},
            {"v": 1, "ts_ns": 5_000_000, "dur_ns": 2_000_000, "lane": "gpu", "event": "gpu.pass", "tid": "gpu0", "layer": -1, "bytes": 0, "meta": {}},
            *io_events,
        ]
        rep = stream_xray.analyze_stream_timeline(combined)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["critical_path"]["attribution_mode"], "temporal_overlap")
        self.assertAlmostEqual(rep["critical_path"]["stalled_on_ssd_ms"], 2.0)

    # Values of two recordings with Xcode 16.4: the mprotect row is from one, the pread row from the other. Cut down to
    # the columns that matter here, with another process id and with ids that fit together.
    REAL_SYSCALL_XML = """<?xml version="1.0"?>
<trace-query-result>
<node xpath='//trace-toc[1]/run[1]/data[1]/table[33]'><schema name="syscall"><col><mnemonic>start</mnemonic><name>Start Time</name><engineering-type>start-time</engineering-type></col><col><mnemonic>thread</mnemonic><name>Thread</name><engineering-type>thread</engineering-type></col><col><mnemonic>call</mnemonic><name>Call</name><engineering-type>syscall</engineering-type></col><col><mnemonic>duration</mnemonic><name>Duration</name><engineering-type>duration</engineering-type></col><col><mnemonic>process</mnemonic><name>Process</name><engineering-type>process</engineering-type></col><col><mnemonic>cputime</mnemonic><name>CPU Time</name><engineering-type>duration-on-core</engineering-type></col><col><mnemonic>arg3</mnemonic><engineering-type>syscall-arg</engineering-type></col><col><mnemonic>return</mnemonic><engineering-type>syscall-return</engineering-type></col><col><mnemonic>errno</mnemonic><engineering-type>syscall-return</engineering-type></col></schema>
<row><start-time id="18" fmt="00:00.378.222">378222166</start-time><thread id="2" fmt="Main Thread"/><syscall id="19" fmt="mprotect">BSC_mprotect</syscall><duration id="20" fmt="5.79 µs">5792</duration><process id="4" fmt="engine (42)"><pid id="5" fmt="42">42</pid></process><sentinel/><syscall-arg id="23" fmt="0x1">1</syscall-arg><syscall-return id="12" fmt="0x0">0</syscall-return><syscall-return ref="12"/></row>
<row><start-time id="37" fmt="00:00.444.752">444752208</start-time><thread ref="2"/><syscall id="38" fmt="pread">BSC_pread</syscall><duration id="39" fmt="4.88 µs">4875</duration><process ref="4"/><sentinel/><syscall-arg id="40" fmt="0x1000">4096</syscall-arg><syscall-return id="41" fmt="0x1000">4096</syscall-return><syscall-return ref="12"/></row>
</node></trace-query-result>"""

    def test_calls_of_a_real_system_call_table_are_found(self):
        event, = stream_xray.parse_xctrace_file_activity(self.REAL_SYSCALL_XML, pid=42)
        self.assertEqual((event["event"], event["ts_ns"], event["dur_ns"]), ("ssd.pread", 444752208, 4875))
        self.assertEqual(event["bytes"], 4096)
        self.assertEqual(stream_xray.parse_xctrace_file_activity(self.REAL_SYSCALL_XML, pid=9), [])
        with tempfile.TemporaryDirectory() as directory:
            report = self._xctrace_stream_profile(directory, exports={"syscall": (0, self.REAL_SYSCALL_XML)})
        self.assertEqual(report["ssd"]["reads"], 1)
        # Made up from that row: a read that got less than it asked for, and one that failed.
        got = '4096</syscall-return><syscall-return ref="12"/>'
        for name, answer, expected in (
                ("short", '1000</syscall-return><syscall-return ref="12"/>', 1000),
                ("failed", '4096</syscall-return><syscall-return id="42" fmt="0x4">4</syscall-return>', 0)):
            with self.subTest(name):
                self.assertEqual(self.REAL_SYSCALL_XML.count(got), 1)
                event, = stream_xray.parse_xctrace_file_activity(self.REAL_SYSCALL_XML.replace(got, answer), pid=42)
                self.assertEqual(event["bytes"], expected)

    def test_only_read_and_write_calls_count_as_ssd_transfers(self):
        # A System Call Trace has every call of the process; "bsdthread" contains "read".
        def events(call):
            return stream_xray.parse_xctrace_file_activity(self.SYSCALL_XML.replace("pread", call), pid=42)

        for call in ("bsdthread_create", "thread_selfid", "__pthread_kill", "readlink", "mach_vm_read_overwrite_trap",
                     "psynch_rw_rdlock", "open"):
            with self.subTest(call):
                self.assertEqual(events(call), [])
        for call, name in (("pread", "ssd.pread"), ("BSC_pread_nocancel", "ssd.pread"), ("preadv", "ssd.pread"),
                           ("File Read", "ssd.pread"), ("pwrite", "ssd.pwrite"), ("guarded_pwrite_np", "ssd.pwrite")):
            with self.subTest(call):
                self.assertEqual([event["event"] for event in events(call)], [name])

    def test_calls_that_can_be_on_a_pipe_are_left_out_and_said_to_be(self):
        # Made up: the engine waits 3 s for a pipe in a trace of 10 s, with and without a pread beside it.
        def table(*calls):
            row = """<row><start>{0}</start><duration>{1}</duration><syscall fmt="{2}"/>
<process fmt="engine (42)"><pid>42</pid></process></row>"""
            head, rest = self.SYSCALL_XML.split("<row>")
            return head + "".join(row.format(*call) for call in calls) + rest[rest.index("</node>"):]

        target = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine",
                  "end_reason": None, "duration_ns": 10_000_000_000}
        for call in ("read", "read_nocancel", "BSC_readv", "write", "writev"):
            for others in ((), ((6_000_000_000, 5_000_000, "pread"),)):
                with self.subTest(call=call, others=others), tempfile.TemporaryDirectory() as directory:
                    xml = table((2_000_000_000, 3_000_000_000, call), *others)
                    self.assertEqual(len(stream_xray.parse_xctrace_file_activity(xml, pid=42)), len(others))
                    report = self._xctrace_stream_profile(directory, target=target, exports={"syscall": (0, xml)})
                    path, ssd = report["critical_path"], report["ssd"]
                    self.assertFalse(report["io_paging_clamped"])
                    self.assertNotIn("SSD-bound", json.dumps(report))
                    finding, = [row for row in report["findings"] if row["category"] == "ssd_calls_left_out"]
                    self.assertIn("1 read or write calls (3000.0 ms", finding["message"])
                    self.assertIn("a pipe", finding["message"])
                    text = reporting.format_stream_report(report, fmt="markdown")
                    self.assertIn(finding["message"], text)
                    stalled = next(line for line in text.splitlines() if "GPU Stalled on SSD" in line)
                    if others:
                        self.assertEqual((ssd["reads"], path["stalled_on_ssd_ms"]), (1, 5.0))
                        self.assertIn("at least 5.00 ms", stalled)
                    else:
                        self.assertEqual((ssd["reads"], ssd["read_mb"], path["stalled_on_ssd_ms"]), (None, None, None))
                        self.assertIn("not measured", stalled)
                        self.assertNotIn("0.0", stalled)
        # A busy GPU says nothing about calls that were left out.
        busy = native_xml(self.GPU_ROW.replace("8000000<", "9500000000<"))
        for xml, healthy in ((table((2_000_000_000, 3_000_000_000, "read")), False), (table(), True)):
            with self.subTest(healthy=healthy), tempfile.TemporaryDirectory() as directory:
                report = self._xctrace_stream_profile(
                    directory, target=target, exports={"syscall": (0, xml), "metal-gpu-intervals": (0, busy)})
                self.assertIn("GPU-bound (95.0% busy", report["findings"][0]["message"])
                self.assertEqual("CPU/SSD overlap is healthy" in report["findings"][0]["message"], healthy)
        # A window that ends before the call has nothing left out.
        with tempfile.TemporaryDirectory() as directory:
            report = self._xctrace_stream_profile(directory, target=target, end_before=1.0, exports={
                "syscall": (0, table((2_000_000_000, 3_000_000_000, "read")))})
        self.assertNotIn("ssd_calls_left_out", json.dumps(report))
        self.assertEqual(report["ssd"]["reads"], 0)

    SYSCALL_XML = """<trace-query-result><node><schema name="syscall">
<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>syscall</mnemonic></col><col><mnemonic>process</mnemonic></col></schema>
<row><start>2000000</start><duration>3000000</duration><syscall fmt="pread"/>
<process fmt="engine (42)"><pid id="p42">42</pid></process></row></node></trace-query-result>"""

    GPU_ROW = """<row><start-time>1000000</start-time><duration>8000000</duration>
<process fmt="engine (42)"><pid>42</pid></process><gpu-state>Active</gpu-state></row>"""

    def _xctrace_stream_profile(self, directory, *, target=None, status=0, saved=True, exports=None, timeline=None, **options):
        """stream-profile --xctrace with stand-ins for Xcode, the engine and its manifest."""
        output = Path(directory) / "out"
        target = target or {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine",
                            "end_reason": None, "duration_ns": 10_000_000}
        self.xctrace_calls = []

        def popen(command, **kwargs):
            self.xctrace_calls.append(command)
            if saved:
                Path(command[command.index("--output") + 1]).mkdir()
            if timeline is not None:
                (output / "timeline.jsonl").write_text(timeline, encoding="utf-8")
            return SimpleNamespace(wait=lambda timeout=None: status, returncode=status, pid=123)

        def run(command, **kwargs):
            self.xctrace_calls.append(command)
            schema = "syscall" if '"syscall"' in command[-1] else "metal-gpu-intervals"
            tables = {"syscall": (0, self.SYSCALL_XML), "metal-gpu-intervals": (0, native_xml(self.GPU_ROW))}
            code, text = {**tables, **(exports or {})}[schema]
            return SimpleNamespace(returncode=code, stderr="no such table" if code else "", stdout=text)

        manifest = {"launch": {"env": {}}, "engine": "mlx-serve", "backend": "metal"}
        with patch.dict(stream_xray.os.environ, {}, clear=True), \
                patch.object(stream_xray.sys, "platform", "darwin"), \
                patch.object(stream_xray.shutil, "which", return_value="/usr/bin/xcrun"), \
                patch.object(stream_xray.engine, "_manifest",
                             return_value=(manifest, ["/bin/engine"], Path("/tmp"), "sha", None, [])), \
                patch.object(stream_xray, "_sha", return_value="sha"), \
                patch.object(stream_xray, "_launched_process", return_value=target), \
                patch.object(stream_xray.subprocess, "Popen", side_effect=popen), \
                patch.object(stream_xray.subprocess, "run", side_effect=run):
            return stream_xray.stream_profile("m", output, prompt="p", use_xctrace=True, **options)

    def test_xctrace_records_the_instrument_whose_table_is_read(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self._xctrace_stream_profile(directory)
        record = self.xctrace_calls[0]
        self.assertEqual(record[record.index("--template") + 1], "Metal System Trace")
        # "File Activity" is a template; xctrace knows no instrument of that name.
        self.assertEqual(record[record.index("--instrument") + 1], "System Call Trace")
        self.assertTrue(any('@schema="syscall"' in part for call in self.xctrace_calls[1:] for part in call))
        self.assertIn("ssd", json.dumps(report))

    def test_trace_saved_at_the_time_limit_is_read_despite_the_exit_status(self):
        timed = {"pid": 42, "exit_status": None, "termination_reason": None, "name": "engine",
                 "end_reason": "Time limit reached", "duration_ns": 10_000_000}
        with tempfile.TemporaryDirectory() as directory:
            report = self._xctrace_stream_profile(directory, target=timed, status=54)
            self.assertIn("exited with status 54", report["recording_note"])
            self.assertTrue((Path(directory) / "out" / "stream-report.json").is_file())
        # As recorded with Xcode 16.4: xctrace kills the target at the limit.
        with tempfile.TemporaryDirectory() as directory:
            report = self._xctrace_stream_profile(
                directory, target={**timed, "exit_status": "9", "termination_reason": "SIGKILL"}, status=54)
            self.assertIn("covers only the recorded part", report["recording_note"])
        crashed = {**timed, "exit_status": "1", "termination_reason": "exit(1)"}
        killed = {**timed, "exit_status": "9", "termination_reason": "SIGKILL", "end_reason": "Target app exited"}
        clean = {**timed, "exit_status": "0", "termination_reason": "exit(0)", "end_reason": None}
        for name, options in (("target failed", {"target": crashed}), ("killed by others", {"target": killed}),
                              ("target exited cleanly", {"target": clean}),
                              ("no trace", {"target": timed, "saved": False})):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "command failed .rc=54"):
                    self._xctrace_stream_profile(directory, status=54, **options)

    def test_cpu_stall_names_cpu_work_not_gpu_wait_or_idle(self):
        def event(start, duration, lane, name):
            return {"v": 1, "ts_ns": start * 10**6, "dur_ns": duration * 10**6, "lane": lane, "event": name,
                    "tid": "t", "layer": -1, "bytes": 0, "meta": {}}

        report = stream_xray.analyze_stream_timeline([
            event(0, 80, "gpu", "gpu.pass"), event(0, 80, "cpu", "cpu.gpu_wait_pass"),
            event(80, 20, "cpu", "cpu.draft"), event(100, 40, "cpu", "cpu.idle")])
        message = next(row["message"] for row in report["findings"] if row["category"] == "cpu_stall")
        self.assertIn("(top: cpu.draft 20.0 ms", message)
        self.assertEqual(next(iter(report["cpu"])), "cpu.gpu_wait_pass")  # The table still lists every event.

    def test_error_says_how_the_target_ended_when_xctrace_fails_with_it(self):
        # Status, reason and duration as recorded with Xcode 16.4: xctrace saves the trace and exits with 54.
        for exit_status, reason, duration in (("1", "exit(1)", 2_774_581_000), ("11", "SIGSEGV", 2_436_885_000)):
            target = {"pid": 42, "exit_status": exit_status, "termination_reason": reason, "name": "engine",
                      "end_reason": "Target app exited", "duration_ns": duration}
            with self.subTest(reason), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError) as failure:
                    self._xctrace_stream_profile(directory, target=target, status=54)
                self.assertEqual(str(failure.exception), "stream profile command failed (rc=54): "
                                                         f"target did not exit cleanly ({reason}); see run.log")

    def test_target_that_failed_is_an_error_although_xctrace_exits_with_0(self):
        # Made up: xctrace of Xcode 16.4 exits with 54 then, but nothing says that every version does.
        clean = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine",
                 "end_reason": "Target app exited", "duration_ns": 10_000_000}
        limited = {**clean, "exit_status": "9", "termination_reason": "SIGKILL", "end_reason": "Time limit reached"}
        for timeline in (None, self._sample_events_jsonl()):
            for exit_status, reason in (("11", "SIGSEGV"), ("1", "exit(1)"), ("9", "SIGKILL")):
                with self.subTest(reason, timeline=bool(timeline)), tempfile.TemporaryDirectory() as directory:
                    with self.assertRaisesRegex(ValueError, "did not exit cleanly .*see run.log"):
                        self._xctrace_stream_profile(directory, timeline=timeline, target={
                            **clean, "exit_status": exit_status, "termination_reason": reason})
            for target in (clean, limited):
                with self.subTest(target["end_reason"], timeline=bool(timeline)), \
                        tempfile.TemporaryDirectory() as directory:
                    report = self._xctrace_stream_profile(directory, timeline=timeline, target=target)
                    self.assertTrue(report["ok"])
                    self.assertEqual("recording_note" in report, target is limited)

    def test_line_cut_by_the_time_limit_is_dropped_and_reported(self):
        whole = self._sample_events_jsonl()
        clean = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine",
                 "end_reason": "Target app exited", "duration_ns": 10_000_000}
        limited = {**clean, "exit_status": "9", "termination_reason": "SIGKILL", "end_reason": "Time limit reached"}

        def profile(timeline, target=limited, status=54):
            with tempfile.TemporaryDirectory() as directory:
                return self._xctrace_stream_profile(directory, timeline=timeline, target=target, status=status)

        report = profile(whole + '{"v": 1, "ts_ns": 1000000000')
        self.assertEqual(report["event_count"], 5)
        finding, = [row for row in report["findings"] if row["category"] == "timeline_cut"]
        self.assertIn("last line", finding["message"])
        for timeline in (whole, whole.rstrip("\n")):  # nothing is cut
            report = profile(timeline)
            self.assertEqual(report["event_count"], 5)
            self.assertNotIn("timeline_cut", json.dumps(report))
        only = profile('{"v": 1, "ts_ns": 1000000000')
        self.assertEqual((only["ok"], only["findings"][0]["category"]), (False, "timeline_cut"))
        cut = '{"v": 1, "ts_'
        for name, timeline, options in (
                ("no time limit", whole + cut, {"target": clean, "status": 0}),
                ("in the middle", cut + "\n" + whole, {}),
                ("a whole last line", whole + cut + "\n", {}),
                ("not a cut object", whole + "garbage", {}),
                ("object with garbage", whole + '{"v": 1} garbage', {})):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "invalid timeline JSON on line"):
                profile(timeline, **options)

    def test_missing_trace_tables_are_not_reported_as_zero_activity(self):
        no_table = "<?xml version='1.0'?>\n<trace-query-result/>"
        for export in ((1, ""), (0, ""), (0, no_table)):
            with self.subTest(export=export), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "no metal-gpu-intervals table .*see gpu-intervals-export.log"):
                    self._xctrace_stream_profile(directory, exports={"metal-gpu-intervals": export})
                self.assertTrue((Path(directory) / "out" / "gpu-intervals-export.log").is_file())
            with self.subTest(export=export), tempfile.TemporaryDirectory() as directory:
                report = self._xctrace_stream_profile(directory, exports={"syscall": export})
                self.assertAlmostEqual(report["critical_path"]["gpu_busy_ms"], 8.0)
                self.assertEqual((report["ssd"]["reads"], report["critical_path"]["stalled_on_ssd_ms"]), (None, None))
                text = reporting.format_stream_report(report, fmt="markdown")
                self.assertIn("SSD activity was not measured", text)
                self.assertRegex(text, r"GPU Stalled on SSD\W+not measured")
                self.assertTrue((Path(directory) / "out" / "file-activity-export.log").is_file())
        with tempfile.TemporaryDirectory() as directory:
            report = self._xctrace_stream_profile(directory, exports={"metal-gpu-intervals": (0, native_xml(""))})
        self.assertEqual(report["critical_path"]["gpu_busy_ms"], 0)  # An empty table is a measurement.
        self.assertNotIn("not measured", json.dumps(report))
        # A trace without a duration, so there is no window at all.
        target = {"pid": 42, "exit_status": "0", "termination_reason": "exit(0)", "name": "engine",
                  "end_reason": None, "duration_ns": None}
        with tempfile.TemporaryDirectory() as directory:
            report = self._xctrace_stream_profile(
                directory, target=target, exports={"metal-gpu-intervals": (0, native_xml("")), "syscall": (0, no_table)})
        self.assertEqual((report["ok"], report["reason"]), (False, "no timeline events in window"))
        self.assertIn("SSD activity was not measured", report["findings"][0]["message"])

    def test_leading_trailing_stalls_strict_pid_and_validation_guards(self):
        # 1) Leading SSD stall [0, 8ms] -> GPU pass [8ms, 10ms] -> trailing CPU verify_build [10ms, 15ms]
        #    Plus ssd.wait_slab on ssd lane must NOT be counted as active SSD I/O or workers_observed!
        events = [
            {"v": 1, "ts_ns": 0,          "dur_ns": 8_000_000, "lane": "ssd", "event": "ssd.pread",        "tid": "io-0", "layer": 3, "bytes": 32 * 1024 * 1024, "meta": {}},
            {"v": 1, "ts_ns": 0,          "dur_ns": 8_000_000, "lane": "ssd", "event": "ssd.wait_slab",    "tid": "main", "layer": 3, "bytes": 0,                "meta": {}},
            {"v": 1, "ts_ns": 8_000_000,  "dur_ns": 2_000_000, "lane": "gpu", "event": "gpu.pass",         "tid": "gpu0", "layer": -1, "bytes": 0,               "meta": {}},
            {"v": 1, "ts_ns": 10_000_000, "dur_ns": 5_000_000, "lane": "cpu", "event": "cpu.verify_build", "tid": "main", "layer": -1, "bytes": 0,               "meta": {}},
        ]
        rep = stream_xray.analyze_stream_timeline(events)
        cp = rep["critical_path"]
        self.assertAlmostEqual(cp["window_ms"], 15.0)
        self.assertAlmostEqual(cp["gpu_busy_ms"], 2.0)
        self.assertAlmostEqual(cp["stalled_on_ssd_ms"], 8.0)
        self.assertAlmostEqual(cp["stalled_on_cpu_ms"], 5.0)
        self.assertEqual(rep["ssd"]["workers_observed"], 1)
        self.assertLessEqual(rep["ssd"]["wall_read_gbs"], rep["ssd"]["active_read_gbs"])

        # 2) Long inline JSONL string (>1024 bytes) parses cleanly without ENAMETOOLONG,
        #    while missing CLI file returns exit code 2 (FileNotFoundError) instead of parsing filename as JSONL!
        long_inline = "\n".join(
            json.dumps({"v": 1, "ts_ns": i * 1000, "dur_ns": 500, "lane": "gpu", "event": "gpu.pass", "tid": "g" * 80})
            for i in range(30)
        )
        parsed_inline = stream_xray.parse_timeline_jsonl(long_inline)
        self.assertEqual(len(parsed_inline), 30)
        with self.assertRaises(FileNotFoundError):
            stream_xray.parse_timeline_jsonl("/nonexistent/missing_timeline.jsonl")

        # 3) Fail-closed PID filtering on sentinel/missing process in parse_xctrace_file_activity
        xml_sentinel = """<trace-query-result><node><schema name="syscall">
<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>operation</mnemonic></col><col><mnemonic>bytes</mnemonic></col>
<col><mnemonic>path</mnemonic></col><col><mnemonic>process</mnemonic></col></schema>
<row><start>1000</start><duration>500</duration><operation fmt="pread"/><bytes>4096</bytes>
<path fmt="/secret/other_proc"/><sentinel/></row>
<row><start>2000</start><duration>500</duration><operation fmt="pread"/><bytes>4096</bytes>
<path fmt="/unparsed/pid"/><process fmt="unknown_format"/></row>
</node></trace-query-result>"""
        self.assertEqual(stream_xray.parse_xctrace_file_activity(xml_sentinel, pid=42), [])

        # 4) Reject bool ts_ns, null hits, and invalid nvme_ceiling_gbs
        with self.assertRaises(ValueError):
            stream_xray.parse_timeline_jsonl('{"v":1,"ts_ns":true,"dur_ns":10,"lane":"gpu","event":"gpu.pass"}\n')
        with self.assertRaises(ValueError):
            stream_xray.parse_timeline_jsonl('{"v":1,"ts_ns":10,"dur_ns":10,"lane":"ssd","event":"ssd.pread","meta":{"hits":null}}\n')
        with self.assertRaises(ValueError):
            stream_xray.analyze_stream_timeline(events, nvme_ceiling_gbs=-1.0)


if __name__ == "__main__":
    unittest.main()
