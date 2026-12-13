"""Adversarial checks for opt-in engine exploration and legacy isolation."""
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from metal_xray import cli, engine_explore, reporting, stream_xray


def dispatch(t, duration, kernel, phase=2, fc=0):
    return {"v": 1, "event": "gpu.dispatch", "lane": "gpu", "ts_ns": t, "dur_ns": duration,
            "meta": {"phase": phase, "kernel": kernel, "fc_ints": {"0": fc}}}


class EngineExploreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "plan.json"
        self.timeline = self.root / "timeline.jsonl"
        self.profile = self.root / "profile.json"
        self.design = {"version": 1, "workload": "warm KV 4k decode", "served_metric": "ms per committed token",
                       "hypothesis": "write directly into the consumed layout", "experiment": "bypass the pack pass",
                       "prediction": "fewer calls and lower latency", "falsifier": "a second consumer requires a copy"}
        self.plan.write_text(json.dumps(self.design))

    def run_cli(self, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = cli.main(["engine-explore", *map(str, args)])
        self.assertEqual(status, code, err.getvalue())
        if code:
            self.assertFalse(out.getvalue())
            self.assertIs(json.loads(err.getvalue())["ok"], False)
            return err.getvalue()
        return out.getvalue()

    def analyze(self, events, **kwargs):
        self.timeline.write_text("\n".join(map(json.dumps, events)))
        return engine_explore.explore(self.plan, timeline=self.timeline, **kwargs)

    def test_template_and_invalid_plans_do_not_open_evidence(self):
        with patch.object(engine_explore, "_timeline", side_effect=AssertionError("opened evidence")):
            blank = json.loads(self.run_cli("--template"))
            self.assertEqual(set(blank), set(self.design))
            self.run_cli("--template", "--timeline", self.timeline, code=2)
            self.run_cli("--plan", self.plan, code=2)
            self.run_cli("--plan", self.plan, "--profile", self.profile, "--start-after", "0", code=2)
            for invalid in [blank, dict(self.design, version=True), dict(self.design, prediction="  "),
                            dict(self.design, falsifier=None), dict(self.design, accepted_optimization=True)]:
                self.plan.write_text(json.dumps(invalid))
                self.run_cli("--plan", self.plan, "--timeline", self.timeline, code=2)

    def test_work_before_duration_cut_and_legacy_output_isolation(self):
        events = [dispatch(i * 100, 100, f"gemm_{i}") for i in range(15)]
        events += [dispatch(1500 + i * 5, 5, "pack", fc=i % 2) for i in range(6)]
        old = stream_xray.analyze_stream_timeline(events)
        self.assertNotIn("pack", [r["name"] for r in old["metal4_kernels"]])
        self.assertNotIn("metal4_phase_work", old)
        self.assertNotIn("phase_work", stream_xray.summarize_metal4_dispatches(events))
        self.assertNotIn("Architecture proposal", reporting.format_stream_report(old))
        report = self.analyze(events)
        phase = report["profiler"]["phase_work"][0]
        self.assertEqual(phase["most_calls"], [{"name": "pack", "calls": 6, "timed_calls": 6, "summed_ns": 30}])
        self.assertEqual(len(phase["most_summed_time"]), 15)
        self.assertEqual(report["architect"]["plan"], self.design)
        self.assertTrue(report["advisory_only"])
        self.assertFalse(report["accepted_optimization"])
        self.assertFalse(report["accepted_engine_improvement"])
        self.assertIsNone(report["predicted_speedup"])
        self.assertEqual(stream_xray.analyze_stream_timeline(events), old)

    def test_ties_unknown_phase_unnamed_and_untimed_keep_honest_denominators(self):
        events = [dispatch(0, 1000, "gemm__bf16"), dispatch(0, 1000, "gemm__float32")]
        events += [dispatch(0, 0, "pack", True)] * 4 + [dispatch(0, 1000, "")] * 7
        report = self.analyze(events)
        named, unknown = report["profiler"]["phase_work"]
        self.assertEqual(named["calls"], 9)
        self.assertEqual(named["unnamed_calls"], 7)
        self.assertIsNone(unknown["phase"])
        self.assertEqual(unknown["untimed_calls"], 4)
        self.assertEqual(unknown["most_summed_time"], [])
        self.assertIsNone(unknown["most_calls"][0]["summed_ns"])
        self.assertEqual([r["name"] for r in named["most_summed_time"]], ["gemm__bf16", "gemm__float32"])
        self.assertEqual(report["profiler"]["observed_union_ns"]["gpu.dispatch"], 1000)
        md = engine_explore.format_markdown(report)
        self.assertIn("gemm__bf16", md)
        self.assertIn("gemm__float32", md)

    def test_missing_phase_cannot_establish_a_phase_specific_target(self):
        report = self.analyze([dispatch(0, 5000, "pack", None)])
        phase = report["profiler"]["phase_work"][0]
        self.assertIsNone(phase["phase"])
        self.assertEqual(phase["most_summed_time"][0]["summed_ns"], 5000)
        self.assertNotIn("analyze-trace", report["local_experiment"])
        self.assertIn("missing phase", " ".join(report["critic"]))

    def test_watch_a_proposed_operation_below_both_rankings(self):
        self.plan.write_text(json.dumps(dict(self.design, watch_kernel="pack")))
        events = [dispatch(0, 1000, "gemm"), dispatch(1000, 5, "pack")]
        events += [dispatch(2000 + i, 1, "reduce") for i in range(10)]
        events.append(dispatch(4000, 10, "pack__other", 3))
        report = self.analyze(events)
        p, q = report["profiler"]["phase_work"]
        self.assertEqual(p["most_calls"][0]["name"], "reduce")
        self.assertEqual(p["most_summed_time"][0]["name"], "gemm")
        self.assertEqual(p["watched"]["summed_ns"], 5)
        self.assertIsNone(q["watched"])
        self.assertIn("Watched", engine_explore.format_markdown(report))
        self.assertIn("not observed", " ".join(self.analyze(events[-1:])["critic"]))
        self.run_cli("--plan", self.plan, "--profile", self.profile, code=2)

    def test_window_clipping_and_phase_isolation(self):
        events = [dispatch(500, 3000, "pack", 1), dispatch(2000, 3000, "pack", 2), dispatch(4500, 5, "x", 3)]
        report = self.analyze(events, start_after=1e-6, end_before=4e-6)
        self.assertEqual(report["profiler"]["window_ns"], (1000, 4000))
        phases = report["profiler"]["phase_work"]
        self.assertEqual([(p["phase"], p["most_calls"][0]["summed_ns"]) for p in phases], [(1, 2000), (2, 2500)])
        self.assertEqual(report["profiler"]["observed_union_ns"]["gpu.dispatch"], 3000)
        with self.assertRaises(ValueError):
            self.analyze(events, start_after=1.0)
        with self.assertRaises(ValueError):
            self.analyze(events, end_before=1e308)

    def test_ssd_alone_never_proves_gpu_idle_or_suggests_a_shader(self):
        report = self.analyze([{"event": "ssd.pread", "ts_ns": 10, "dur_ns": 200, "lane": "ssd"}])
        self.assertEqual(report["profiler"]["observed_union_ns"], {"ssd_activity": 200})
        self.assertIn("GPU timing is missing", " ".join(report["critic"]))
        self.assertNotIn("analyze-trace", report["local_experiment"])
        self.assertNotIn("gpu_idle", json.dumps(report))
        self.assertNotIn("ssd_stall", json.dumps(report))

    def test_cli_read_only_identity_and_literal_names(self):
        self.timeline.write_text(json.dumps(dispatch(0, 100, "k\n# next instruction")))
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        args = ("--plan", self.plan, "--timeline", self.timeline)
        with patch("subprocess.Popen", side_effect=AssertionError("launched process")):
            report = json.loads(self.run_cli(*args))
            md = self.run_cli(*args, "--format", "markdown")
        self.assertEqual(report["profiler"]["sha256"], hashlib.sha256(before[self.timeline]).hexdigest())
        self.assertEqual(report["architect"]["sha256"], hashlib.sha256(before[self.plan]).hexdigest())
        self.assertNotIn("\n# next instruction", md)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})

    def test_bad_trace_and_bad_profile_fail_closed(self):
        for row in [dict(dispatch(0, 20, "x"), v=2), dict(dispatch(0, 20, "x"), lane="cpu"),
                    dict(dispatch(0, 20, "x"), dur_ns=-1), {}]:
            self.timeline.write_text(json.dumps(row))
            self.run_cli("--plan", self.plan, "--timeline", self.timeline, code=2)
        for data in [{"version": 1, "ok": False}, {"kind": "shader_profile", "ok": True, "version": 1}]:
            self.profile.write_text(json.dumps(data))
            self.run_cli("--plan", self.plan, "--profile", self.profile, code=2)

    def test_owned_engine_profile_no_gpu_then_partial_temporal_only(self):
        data = {"version": 1, "ok": True, "accepted_optimization": False, "engine": "mlx-serve",
                "request_window": {"latency_seconds": 0.5}, "work": {"committed_tokens": 20},
                "command": ["secret"], "gpu": {"status": "unavailable", "trace_gpu_active_union_seconds": 33}}
        self.profile.write_text(json.dumps(data))
        args = ("--plan", self.plan, "--profile", self.profile)
        report = json.loads(self.run_cli(*args))
        self.assertNotIn("secret", json.dumps(report))
        self.assertEqual(report["profiler"]["coverage"], "unavailable")
        self.assertNotIn("gpu_active_union_seconds", report["profiler"])
        data["gpu"] = {"request_window_analysis": {"status": "available", "coverage": "partial_window",
                       "request_attribution": "temporal_only", "gpu_active_union_seconds": 0.1,
                       "encoding_union_seconds": 0.05}}
        self.profile.write_text(json.dumps(data))
        report = json.loads(self.run_cli(*args))
        self.assertEqual(report["profiler"]["gpu_active_union_seconds"], 0.1)
        self.assertEqual(report["profiler"]["coverage"], "partial_window")
        self.assertIn("partial or unavailable", " ".join(report["critic"]))
        self.assertNotIn("phase_work", report["profiler"])
        data["gpu"]["request_window_analysis"]["encoding_union_seconds"] = 5
        self.profile.write_text(json.dumps(data))
        self.run_cli(*args, code=2)
