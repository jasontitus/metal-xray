"""A program that outlives the counter probe is still profiled, without counters."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cpu_xray import cli, hotspot, linux_perf, trace_instructions
from cpu_xray.hotspot import HotspotReport
from cpu_xray.profiler import ExecSample


def counters(exit_code, timed_out):
    return ExecSample(label="probe", exit_code=exit_code, wall_ms=0.0, cycles=0, instructions=0, ipc=0.0,
                      pcore_cycle_share=None, energy_mj=None, peak_rss_mb=0.0, timed_out=timed_out)


TIMEOUT = counters(124, True)
EXIT_124 = counters(124, False)


class ProbeTimeoutTests(unittest.TestCase):
    def sampled(self):
        return HotspotReport(mode="stand-in", total_weight=17, weight_unit="samples")

    def check(self, run):
        report = run(TIMEOUT)
        self.assertEqual(report.total_weight, 17)
        self.assertTrue(report.exec_counters.timed_out)
        text = " ".join(report.warnings)
        self.assertIn("PROBE_TIMEOUT", text)
        self.assertIn("30 s", text)
        for wrong in ("TARGET_FAILED", "exited with code", "SHORT_WORKLOAD", "COUNTER_SCOPE"):
            self.assertNotIn(wrong, text)
        failed = run(EXIT_124)
        self.assertEqual(failed.total_weight, 0)
        self.assertIn("exited with code 124", " ".join(failed.warnings))

    def test_linux_instruction_capture(self):
        def record(argv, data, **kwargs):
            data.write_bytes(b"")
            return {}, []

        def run(sample):
            with patch.object(linux_perf, "exec_with_counters", return_value=sample), \
                 patch.object(linux_perf, "find_perf", return_value="perf"), \
                 patch.object(linux_perf, "record_command", side_effect=record), \
                 patch.object(linux_perf, "parse_perf_instruction_data", return_value=self.sampled()):
                return linux_perf.discover_hot_instructions_perf(["/bin/sh"])
        self.check(run)

    def test_linux_stack_sampling(self):
        def record(argv, data, **kwargs):
            data.write_bytes(b"")
            return {"event": "cycles"}, []

        def run(sample):
            with patch.object(linux_perf, "exec_with_counters", return_value=sample), \
                 patch.object(linux_perf, "find_perf", return_value="perf"), \
                 patch.object(linux_perf, "record_command", side_effect=record), \
                 patch.object(linux_perf, "run_perf_script", return_value=""), \
                 patch.object(linux_perf, "recorded_build_ids", return_value={}), \
                 patch.object(linux_perf, "_report_from_samples", return_value=self.sampled()):
                return linux_perf.discover_hotspots_perf(["/bin/sh"])
        self.check(run)

    def test_macos_instruction_capture(self):
        def record(argv, **kwargs):
            Path(argv[argv.index("--output") + 1]).mkdir()
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def run(sample):
            with patch.object(trace_instructions.platform, "system", return_value="Darwin"), \
                 patch.object(trace_instructions, "exec_with_counters", return_value=sample), \
                 patch.object(trace_instructions.subprocess, "run", side_effect=record), \
                 patch.object(trace_instructions, "parse_instruction_trace", return_value=self.sampled()):
                return trace_instructions.discover_hot_instructions_live(["/bin/sh"])
        self.check(run)

    def test_macos_stack_sampling(self):
        def run(sample):
            with patch.object(hotspot.platform, "system", return_value="Darwin"), \
                 patch.object(hotspot, "exec_with_counters", return_value=sample), \
                 patch.object(hotspot.shutil, "which", return_value="/bin/sh"), \
                 patch.object(hotspot.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), \
                 patch.object(hotspot, "parse_macos_sample_output", return_value=self.sampled()):
                return hotspot.discover_hotspots_live(["/bin/sleep", "0.3"])
        self.check(run)

    def test_text_output_does_not_print_zero_counters_as_a_measurement(self):
        report = self.sampled()
        report.exec_counters = TIMEOUT
        out = StringIO()
        with patch.object(cli, "discover_hot_instructions_live", return_value=report), redirect_stdout(out):
            self.assertEqual(cli.main(["discover", "--instructions", "--", "/bin/sh"]), 0)
        self.assertNotIn("Telemetry", out.getvalue())


if __name__ == "__main__":
    unittest.main()
