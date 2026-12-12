"""Run from the checkout with PYTHONPATH=src:tests python3.13 docs/reviews/2026-12-11/review_probes.py -v.

The tests assert desired behavior. Failures expose bugs in d2a2cda.
Uses disposable temporary directories and the repository's own test helper.
No network, GPU timing, or changes to the checkout are needed.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import test_autopilot_tolerance as fixture
from cpu_xray.profiler import run_abba_comparison
from cpu_xray.pr_dossier import export_pr_dossier
from metal_xray.cost_model import eval_grid_dim_strict
from metal_xray.llmprobe_runner import extract_llmprobe_metrics, summarize_abba_passes
from metal_xray.stream_xray import parse_timeline_jsonl, analyze_stream_timeline
from metal_xray.trace_analyzer import decode_capture_function_constants


@unittest.skipUnless(all(shutil.which(x) for x in ("cc", "git", "make")), "needs cc, git and make")
class ConfirmationChecks(unittest.TestCase):
    def setUp(self):
        fx = self.fx = fixture.ToleranceLifecycleTests()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.session = fx.root / "session"
        fixture.hunt_command([str(fx.repo / "prog")], output=self.session, cwd=fx.work, sample_seconds=1)
        self.tol = {"stdout": {"rtol": 1e-5}}
        # The compiled C programs and their stdout checks are real. Only timing is controlled.
        timing = patch("cpu_xray.autopilot.run_abba_comparison", return_value=fixture._fake_good_abba())
        timing.start()
        self.addCleanup(timing.stop)

    def check_held_out(self, **opts):
        self.fx._write("argc > 1 ? 500.0 : 1.0")
        source = self.fx.repo / "prog.c"
        source.write_text(source.read_text().replace("main(void)", "main(int argc, char **argv)"))
        subprocess.run(["make", "-B", "prog"], cwd=self.fx.repo, check=True, capture_output=True)
        result = fixture.confirm_session(self.session, rounds=5, held_out=["other"],
                                         use_current_binary=True, file_access_check=False, **opts)
        row = result["held_out"][0]
        self.assertFalse(result["ship_ready"] or row["parity_ok"],
                         (result["verdict"], result["correctness_mode"], row["verdict"], row["error"]))

    def test_tolerance_rejects_wrong_held_out_answer(self):
        self.check_held_out(tolerance=self.tol)

    def test_verifier_checks_held_out_answer(self):
        self.check_held_out(allow_different_output=True,
                            verify_cmd='grep -qx "value=1.000000000" "$CPU_XRAY_CANDIDATE_STDOUT"')

    def test_confirmed_patch_is_bound_to_promoted_source(self):
        self.fx._write("1.0000001")
        fixture.iterate_session(self.session, hypothesis="fixture", rounds=5, tolerance=self.tol, promote=True)
        r = fixture.confirm_session(self.session, rounds=5, tolerance=self.tol, file_access_check=False)
        self.assertTrue(r["ship_ready"])
        self.fx._write("500.0")
        out = self.fx.root / "export"
        report = export_pr_dossier(self.session, out)
        if report["verdict"] == "SHIP_READY":
            self.assertEqual((out / "candidate.patch").read_bytes(),
                             (self.session / "best" / "promoted.patch").read_bytes())


class EvidenceChecks(unittest.TestCase):
    def test_batch_does_not_hide_bad_output(self):
        with tempfile.TemporaryDirectory() as wd:
            cmd = 'if [ -e odd ]; then echo good; mv odd even; else echo bad; touch odd; fi'
            r = run_abba_comparison(["/bin/sh", "-c", "echo good"], ["/bin/sh", "-c", cmd],
                                    rounds=1, batch=2, cwd=wd,
                                    expected_stdout_sha256=hashlib.sha256(b"good\n").hexdigest())
            self.assertEqual(r.verdict, "TIMED_OUTPUT_CHANGED")

    def test_patch_digest_matches_file(self):
        with tempfile.TemporaryDirectory() as wd:
            s = Path(wd) / "session"
            (s / "best").mkdir(parents=True)
            (s / "session.json").write_text(json.dumps(dict(original_argv=["prog"], cwd=wd)))
            raw = f"--- a/lib.c\n+++ b/lib.c\n@@ -1 +1 @@\n-old\n+char *p = \"{wd}/docs\";\n"
            (s / "best" / "promoted.patch").write_text(raw)
            out = export_pr_dossier(s, Path(wd) / "out")
            actual = Path(out["patch_path"]).read_bytes()
            self.assertEqual(out["patch_sha256"], hashlib.sha256(actual).hexdigest())
            self.assertEqual(actual, raw.encode())

    def test_context_rung_order_does_not_create_speedup(self):
        rungs = [{"targetTokens": 4096, "decodeTokPerSec": 100},
                 {"targetTokens": 16384, "decodeTokPerSec": 50}]
        passes = []
        for arm in ("baseline", "candidate", "candidate", "baseline"):
            data = rungs if arm == "candidate" else rungs[::-1]
            metrics = extract_llmprobe_metrics({"bench": {"contextScaling": data}})
            passes.append(dict(arm=arm, metrics=metrics))
        summary = summarize_abba_passes(passes, expected_per_arm=2)
        self.assertIn(summary["decode_tok_per_sec"]["speedup_x"], (None, 1.0))

    def test_capture_keeps_most_used_default_pipeline(self):
        data = dict(pipelines=[dict(id="default", function="k", constants=[]),
                               dict(id="alt", function="k", constants=[dict(index=0, type=53, hex="01")])],
                    steps=[{"pipeline": "default"}] * 10 + [{"pipeline": "alt"}])
        self.assertFalse(decode_capture_function_constants(data).get("k"))

    def test_stream_respects_window_edges(self):
        events = [dict(ts_ns=0, lane="cpu", event="cpu.idle", dur_ns=500000000),
                  dict(ts_ns=2000000000, lane="gpu", event="gpu.pass", dur_ns=100000000),
                  dict(ts_ns=4000000000, lane="cpu", event="cpu.idle", dur_ns=300000000)]
        sliced = parse_timeline_jsonl("\n".join(map(json.dumps, events)), start_after=1, end_before=3)
        cp = analyze_stream_timeline(sliced)["critical_path"]
        self.assertEqual((cp["window_ms"], cp["gpu_busy_pct"]), (2000, 5))

    def test_dispatch_follows_c(self):
        for expr, n, expected in [("((N-1)%32)+32", 0, 31), ("N & 1 == 0 ? 32 : 64", 2, 64)]:
            with self.subTest(expr=expr):
                self.assertEqual(eval_grid_dim_strict(expr, {"N": n}), expected)


if __name__ == "__main__":
    unittest.main()
