"""Permanent regression suite for all 16 findings in docs/reviews/2026-12-11/README.md."""
from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEW_DIR = REPO_ROOT / "docs" / "reviews" / "2026-12-11"
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_autopilot_tolerance as tol_fixture
from cpu_xray.autopilot import confirm_session, hunt_command, iterate_session
from cpu_xray.pr_dossier import export_pr_dossier
from cpu_xray.profiler import ABBAResult, ExecSample, exec_batch, run_abba_comparison
from metal_xray.air_analyzer import (
    AIRKernelProfile,
    _preprocessed_specialization_evidence,
    _toolchain_identity,
    compile_msl_to_air,
    parse_air_llvm_ir,
    specialize_function_constants,
)
from metal_xray.autotuner import apply_verified_pso_reflection
from metal_xray.cli import main as metal_cli_main
from metal_xray.cost_model import eval_grid_dim_strict, evaluate_kernel_cost
from metal_xray.diff_tester import DiffTestVerdict
from metal_xray.llmprobe_runner import extract_llmprobe_metrics, summarize_abba_passes
from metal_xray.pick import PICK_VERIFICATION_CONTRACT, cache_key, pick, read_pick
from metal_xray.stream_xray import analyze_stream_timeline, parse_timeline_jsonl
from metal_xray.trace_analyzer import decode_capture_function_constants, inspect_capture_function_constants


@functools.lru_cache(maxsize=1)
def _has_apple_metal_toolchain() -> bool:
    if platform.system() != "Darwin":
        return False
    ident = _toolchain_identity()
    return bool(ident.get("compiler_path") and ident.get("compiler_version"))


def _fake_pmuless_cpu_time_abba() -> ABBAResult:
    """Passing PMU-less CPU-time ABBA fixture (6 rounds, before/after A/A controls, strong gain)."""
    ctrl = ABBAResult(
        ok=True, rounds=6, baseline_label="ctrl_A", candidate_label="ctrl_B",
        baseline_median_ms=100.0, candidate_median_ms=100.0, wall_speedup=1.0,
        cycle_reduction_ratio=0.0, instruction_ratio_cand_over_base=0.0,
        baseline_ipc=0.0, candidate_ipc=0.0, min_pcore_share=None, noise_cv_pct=0.5,
        verdict="PMU_UNAVAILABLE", pmu_ok=False, residency_known=False,
        quiet_for_timing=True, fixed_work=True,
    )
    samples: list[ExecSample] = []
    for _ in range(6):
        for lbl, ms in (("base", 100.0), ("cand", 50.0), ("cand", 50.0), ("base", 100.0)):
            samples.append(ExecSample(
                label=lbl, exit_code=0, wall_ms=ms, cycles=0, instructions=0, ipc=0.0,
                pcore_cycle_share=None, energy_mj=None, peak_rss_mb=4.0, pmu_ok=False,
                residency_known=False, task_clock_ms=ms,
            ))
    res = ABBAResult(
        ok=True, rounds=6, baseline_label="baseline", candidate_label="candidate",
        baseline_median_ms=100.0, candidate_median_ms=50.0, wall_speedup=2.0,
        cycle_reduction_ratio=0.0, instruction_ratio_cand_over_base=0.0,
        baseline_ipc=0.0, candidate_ipc=0.0, min_pcore_share=None, noise_cv_pct=0.5,
        verdict="PMU_UNAVAILABLE", samples=samples, pmu_ok=False, residency_known=False,
        quiet_for_timing=True, fixed_work=True, controls=[ctrl, ctrl],
        cpu_time_evidence={
            "available": True,
            "metric": "task_clock_ms",
            "baseline_median_ms": 100.0,
            "candidate_median_ms": 50.0,
            "cpu_time_speedup": 2.0,
            "paired_ratio": 2.0,
            "noise_cv_pct": 0.5,
            "speedup_95pct_interval": {"lower": 1.95, "upper": 2.05, "method": "paired_round_percentile_bootstrap"},
            "speedup_95pct_t_interval": {"ratio": 2.0, "lower": 1.92, "upper": 2.08, "confidence": 0.95, "df": 5},
            "verdict": "CPU_TIME_FASTER",
            "verdict_basis": "paired_interval",
            "advisory_only": True,
            "aa_controls": {
                "before": {
                    "passed": True, "t_passed": True, "resolution": 0.01, "t_resolution": 0.01,
                    "t_interval": {"ratio": 1.0, "lower": 0.99, "upper": 1.01},
                    "pmu_seen": False, "host_steal_fraction": 0.0,
                },
                "after": {
                    "passed": True, "t_passed": True, "resolution": 0.01, "t_resolution": 0.01,
                    "t_interval": {"ratio": 1.0, "lower": 0.99, "upper": 1.01},
                    "pmu_seen": False, "host_steal_fraction": 0.0,
                },
            },
        },
        host_steal_fraction=0.0,
    )
    res.compute_uncertainty()
    return res


@unittest.skipUnless(all(shutil.which(x) for x in ("cc", "git", "make")), "needs cc, git and make")
class ReviewConfirmationAndGitTests(unittest.TestCase):
    """Findings 1, 2, 3, 4, and 12 (compiled C programs, real files, git repos)."""

    def setUp(self) -> None:
        fx = self.fx = tol_fixture.ToleranceLifecycleTests()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.session = fx.root / "session"
        hunt_command([str(fx.repo / "prog")], output=self.session, cwd=fx.work, sample_seconds=1)
        self.tol = {"stdout": {"rtol": 1e-5}}

    def _compile_wrong_held_out(self) -> None:
        self.fx._write("argc > 1 ? 500.0 : 1.0")
        source = self.fx.repo / "prog.c"
        source.write_text(
            source.read_text(encoding="utf-8").replace("main(void)", "main(int argc, char **argv)"),
            encoding="utf-8",
        )
        subprocess.run(["make", "-B", "prog"], cwd=self.fx.repo, check=True, capture_output=True)

    def test_finding_01_held_out_mismatch_stops_before_timing_in_both_modes_and_tiers(self) -> None:
        self._compile_wrong_held_out()

        # 1a. Typed-tolerance mismatch stops before held-out ABBA starts (only 1 ABBA call: primary).
        with patch("cpu_xray.autopilot.run_abba_comparison", return_value=tol_fixture._fake_good_abba()) as m_abba:
            res_tol = confirm_session(
                self.session, rounds=5, held_out=["other"],
                use_current_binary=True, file_access_check=False, tolerance=self.tol,
            )
        row_tol = res_tol["held_out"][0]
        self.assertFalse(res_tol["ship_ready"])
        self.assertFalse(row_tol["parity_ok"])
        self.assertIsNone(row_tol["abba"])
        self.assertEqual(m_abba.call_count, 1)

        # 1b. Byte-exact mismatch also stops before held-out ABBA starts.
        with patch("cpu_xray.autopilot.run_abba_comparison", return_value=tol_fixture._fake_good_abba()) as m_exact:
            res_exact = confirm_session(
                self.session, rounds=5, held_out=["other"],
                use_current_binary=True, file_access_check=False,
            )
        row_exact = res_exact["held_out"][0]
        self.assertFalse(res_exact["ship_ready"])
        self.assertFalse(row_exact["parity_ok"])
        self.assertIsNone(row_exact["abba"])
        self.assertEqual(m_exact.call_count, 1)

        # 1c. CPU-time evidence tier is also disqualified when held-out parity fails.
        sess_json = self.session / "session.json"
        sdata = json.loads(sess_json.read_text(encoding="utf-8"))
        sdata["hunt_saw_pmu"] = False
        sess_json.write_text(json.dumps(sdata), encoding="utf-8")
        with patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_pmuless_cpu_time_abba()) as m_cpu:
            res_cpu = confirm_session(
                self.session, rounds=6, held_out=["other"], evidence="cpu-time",
                use_current_binary=True, file_access_check=False, tolerance=self.tol,
            )
        self.assertFalse(res_cpu["ship_ready"])
        self.assertIsNone(res_cpu["ship_ready_tier"])
        self.assertEqual(res_cpu["verdict"], "NEEDS_WORK")
        self.assertEqual(m_cpu.call_count, 1)

    def test_finding_02_semantic_verification_covers_all_cases_and_withholds_unverified(self) -> None:
        # Blank/whitespace verifiers must be rejected across hunt, iterate, and confirm.
        for blank in ("", "   ", "\t\n"):
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                hunt_command([str(self.fx.repo / "prog")], output=self.fx.root / "blank_h", cwd=self.fx.work, verify_cmd=blank)
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                iterate_session(self.session, verify_cmd=blank)
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                confirm_session(self.session, use_current_binary=True, verify_cmd=blank)

        # Wrong held-out answer under --allow-different-output is caught by --verify before timing.
        self._compile_wrong_held_out()
        with patch("cpu_xray.autopilot.run_abba_comparison", return_value=tol_fixture._fake_good_abba()) as m_abba:
            bad_ho = confirm_session(
                self.session, rounds=5, held_out=["other"],
                use_current_binary=True, file_access_check=False,
                allow_different_output=True,
                verify_cmd='grep -qx "value=1.000000000" "$CPU_XRAY_CANDIDATE_STDOUT"',
            )
        self.assertEqual(bad_ho["correctness_mode"], "semantic_verify")
        self.assertFalse(bad_ho["ship_ready"])
        self.assertFalse(bad_ho["held_out"][0]["parity_ok"])
        self.assertIsNone(bad_ho["held_out"][0]["abba"])
        self.assertEqual(m_abba.call_count, 1)

        # Program writing an output file for recorded + held-out cases: verifier inspects args & output files BEFORE cleanup.
        prog_src = (
            "#include <stdio.h>\n"
            "#include <string.h>\n"
            "int main(int argc, char **argv) {\n"
            "  const char *out = NULL;\n"
            "  for (int i = 1; i + 1 < argc; i++) if (strcmp(argv[i], \"-o\") == 0) out = argv[i + 1];\n"
            "  if (out) { FILE *f = fopen(out, \"w\"); fprintf(f, \"ok:%d\\n\", argc); fclose(f); }\n"
            "  printf(\"ok:%d\\n\", argc);\n"
            "  return 0;\n"
            "}\n"
        )
        (self.fx.repo / "prog.c").write_text(prog_src, encoding="utf-8")
        subprocess.run(["git", "add", "prog.c"], cwd=self.fx.repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "io"],
            cwd=self.fx.repo, check=True, capture_output=True,
        )
        subprocess.run(["make", "-B", "prog"], cwd=self.fx.repo, check=True, capture_output=True)

        s2 = self.fx.root / "session_cases"
        hunt_command(
            [str(self.fx.repo / "prog"), "-o", "prim.out"],
            output=s2, cwd=self.fx.work, sample_seconds=1, cases=["-o rec.out"],
        )
        # Candidate alters formatting (legal only under --allow-different-output + --verify).
        (self.fx.repo / "prog.c").write_text(prog_src.replace("ok:%d", "OK:%d"), encoding="utf-8")
        subprocess.run(["make", "-B", "prog"], cwd=self.fx.repo, check=True, capture_output=True)

        env_log = self.fx.root / "verify_calls.jsonl"
        verifier_py = self.fx.root / "verifier.py"
        verifier_py.write_text(
            "import json, os, pathlib\n"
            "outs = json.loads(os.environ['CPU_XRAY_OUTPUT_FILES_JSON'])\n"
            "assert all(pathlib.Path(p).is_file() for p in outs), outs\n"
            "txt = pathlib.Path(os.environ['CPU_XRAY_CANDIDATE_STDOUT']).read_text().strip()\n"
            "assert txt.startswith('OK:'), txt\n"
            f"with open({str(env_log)!r}, 'a', encoding='utf-8') as fh:\n"
            "    fh.write(json.dumps({\n"
            "        'kind': os.environ['CPU_XRAY_CASE_KIND'],\n"
            "        'idx': os.environ['CPU_XRAY_CASE_INDEX'],\n"
            "        'args': os.environ['CPU_XRAY_CASE_ARGS'],\n"
            "        'outs': len(outs),\n"
            "    }) + '\\n')\n",
            encoding="utf-8",
        )
        verifier = f'"{sys.executable}" "{verifier_py}"'
        with patch("cpu_xray.autopilot.run_abba_comparison", return_value=tol_fixture._fake_good_abba()):
            ok_conf = confirm_session(
                s2, rounds=5, held_out=["-o ho.out"], recorded_cases=0,
                use_current_binary=True, file_access_check=False,
                allow_different_output=True, verify_cmd=verifier,
            )
        self.assertTrue(ok_conf["ship_ready"], ok_conf)
        self.assertEqual(ok_conf["correctness_mode"], "semantic_verify")
        self.assertTrue(ok_conf["verification"]["all_cases_covered"])
        logged = [json.loads(ln) for ln in env_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual([r["kind"] for r in logged], ["primary", "recorded", "held_out"])
        self.assertTrue(all(r["outs"] == 1 for r in logged))

        # Disabling case verification under --allow-different-output withholds SHIP_READY
        # (both when recorded cases exist AND when only --held-out cases exist).
        with patch("cpu_xray.autopilot.run_abba_comparison", return_value=tol_fixture._fake_good_abba()):
            withheld = confirm_session(
                s2, rounds=5, held_out=["-o ho2.out"], recorded_cases=0,
                use_current_binary=True, file_access_check=False,
                allow_different_output=True, verify_cmd=verifier, verify_cases=False,
            )
        self.assertFalse(withheld["ship_ready"])
        self.assertFalse(withheld["verification"]["all_cases_covered"])

        s_no_cases = self.fx.root / "session_no_cases"
        (self.fx.repo / "prog.c").write_text(prog_src, encoding="utf-8")
        subprocess.run(["make", "-B", "prog"], cwd=self.fx.repo, check=True, capture_output=True)
        hunt_command([str(self.fx.repo / "prog"), "-o", "prim2.out"], output=s_no_cases, cwd=self.fx.work, sample_seconds=1)
        (self.fx.repo / "prog.c").write_text(prog_src.replace("ok:%d", "OK:%d"), encoding="utf-8")
        subprocess.run(["make", "-B", "prog"], cwd=self.fx.repo, check=True, capture_output=True)
        with patch("cpu_xray.autopilot.run_abba_comparison", return_value=tol_fixture._fake_good_abba()):
            withheld_ho_only = confirm_session(
                s_no_cases, rounds=5, held_out=["-o ho_only.out"],
                use_current_binary=True, file_access_check=False,
                allow_different_output=True, verify_cmd=verifier, verify_cases=False,
            )
        self.assertFalse(withheld_ho_only["ship_ready"])
        self.assertFalse(withheld_ho_only["verification"]["all_cases_covered"])

    def test_finding_03_confirmed_patch_binding_and_stale_detection(self) -> None:
        self.fx._write("1.0000001")
        with patch("cpu_xray.autopilot.run_abba_comparison", return_value=tol_fixture._fake_good_abba()):
            iterate_session(self.session, hypothesis="fixture", rounds=5, tolerance=self.tol, promote=True)
            conf = confirm_session(self.session, rounds=5, tolerance=self.tol, file_access_check=False)
        self.assertTrue(conf["ship_ready"])
        self.assertIsNotNone(conf["patch_sha256"])

        # Editing working source after confirmation must NOT leak into exported candidate.patch.
        self.fx._write("500.0")
        out_dir = self.fx.root / "export_ok"
        report = export_pr_dossier(self.session, out_dir)
        self.assertEqual(report["verdict"], "SHIP_READY")
        exported_bytes = (out_dir / "candidate.patch").read_bytes()
        promoted_bytes = (self.session / "best" / "promoted.patch").read_bytes()
        self.assertEqual(exported_bytes, promoted_bytes)
        self.assertNotIn(b"500.0", exported_bytes)
        self.assertEqual(report["patch_sha256"], hashlib.sha256(exported_bytes).hexdigest())

        # Tampering with confirmed.patch invalidates SHIP_READY -> STALE_CONFIRMATION.
        (self.session / "confirm" / "confirmed.patch").write_text("tampered\n", encoding="utf-8")
        stale_out = self.fx.root / "export_stale"
        stale_rep = export_pr_dossier(self.session, stale_out)
        self.assertEqual(stale_rep["verdict"], "STALE_CONFIRMATION")

    def test_finding_04_destructive_commands_rejected_and_inputs_restored_with_original_bytes(self) -> None:
        # 4a. Known destructive modes are rejected BEFORE launch.
        live_in = self.fx.work / "precious.txt"
        original_bytes = b"irreplaceable-user-input-payload\n"
        live_in.write_bytes(original_bytes)
        for bad_cmd in (
            ["gzip", str(live_in)],
            ["zstd", "--rm", str(live_in)],
            ["sed", "-i", "s/a/b/", str(live_in)],
            ["rm", str(live_in)],
        ):
            with self.assertRaisesRegex(ValueError, "before launch"):
                hunt_command(bad_cmd, output=self.fx.root / "never_created", cwd=self.fx.work)
            self.assertEqual(live_in.read_bytes(), original_bytes)
            self.assertFalse((self.fx.work / "precious.txt.gz").exists())

        # 4b. Unknown destructive wrapper deleting input: refused AND original bytes restored!
        del_wrap = self.fx.root / "wrap_del.sh"
        del_wrap.write_text('#!/bin/sh\ncp "$1" "$1.gz" && rm "$1"\n', encoding="utf-8")
        del_wrap.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "deleted pre-existing input"):
            hunt_command([str(del_wrap), str(live_in)], output=self.fx.root / "s_del", cwd=self.fx.work)
        self.assertTrue(live_in.is_file())
        self.assertEqual(live_in.read_bytes(), original_bytes)

        # 4c. Unknown wrapper overwriting input in place (same byte length!): refused AND original bytes restored!
        inplace_wrap = self.fx.root / "wrap_overwrite.py"
        inplace_wrap.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "p = sys.argv[1]\n"
            "data = open(p, 'rb').read()\n"
            "with open(p, 'r+b') as fh:\n"
            "    fh.write(b'X' * len(data))\n",
            encoding="utf-8",
        )
        inplace_wrap.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "modified pre-existing file"):
            hunt_command([str(inplace_wrap), str(live_in)], output=self.fx.root / "s_mut", cwd=self.fx.work)
        self.assertEqual(live_in.read_bytes(), original_bytes)

    def test_finding_12_revert_on_reject_preserves_concurrent_unstaged_and_staged_edits(self) -> None:
        other = self.fx.repo / "unrelated.txt"
        other.write_text("clean-v0\n", encoding="utf-8")
        subprocess.run(["git", "add", "unrelated.txt"], cwd=self.fx.repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "add unrelated"],
            cwd=self.fx.repo, check=True, capture_output=True,
        )
        s_rev = self.fx.root / "session_revert"
        hunt_command([str(self.fx.repo / "prog")], output=s_rev, cwd=self.fx.work, sample_seconds=1)

        slow_abba = ABBAResult(
            ok=True, rounds=5, baseline_label="baseline", candidate_label="iter",
            baseline_median_ms=50.0, candidate_median_ms=90.0, wall_speedup=0.55,
            cycle_reduction_ratio=0.55, instruction_ratio_cand_over_base=1.5,
            baseline_ipc=2.0, candidate_ipc=1.5, min_pcore_share=0.99, noise_cv_pct=1.0,
            verdict="REGRESSION", pmu_ok=True, residency_known=True, quiet_for_timing=True, fixed_work=True,
        )

        # 12a. Unstaged concurrent edit arriving mid-benchmark is preserved.
        self.fx._write("1.0000001")

        def _abba_with_unstaged_drift(*_a, **_kw):
            other.write_text("concurrent-unstaged-edit\n", encoding="utf-8")
            return slow_abba

        with patch("cpu_xray.autopilot.run_abba_comparison", side_effect=_abba_with_unstaged_drift):
            r_unstaged = iterate_session(
                s_rev, hypothesis="reject with unstaged drift", rounds=5,
                tolerance=self.tol, revert_on_reject=True,
            )
        self.assertFalse(r_unstaged["accepted"])
        self.assertFalse(r_unstaged["reverted"])
        self.assertEqual(other.read_text(encoding="utf-8"), "concurrent-unstaged-edit\n")

        # Reset unrelated.txt and test 12b: staged concurrent edit arriving mid-benchmark is preserved.
        subprocess.run(["git", "checkout", "--", "."], cwd=self.fx.repo, check=True, capture_output=True)
        self.fx._write("1.0000002")

        def _abba_with_staged_drift(*_a, **_kw):
            other.write_text("concurrent-staged-edit\n", encoding="utf-8")
            subprocess.run(["git", "add", "unrelated.txt"], cwd=self.fx.repo, check=True, capture_output=True)
            return slow_abba

        with patch("cpu_xray.autopilot.run_abba_comparison", side_effect=_abba_with_staged_drift):
            r_staged = iterate_session(
                s_rev, hypothesis="reject with staged drift", rounds=5,
                tolerance=self.tol, revert_on_reject=True,
            )
        self.assertFalse(r_staged["accepted"])
        self.assertFalse(r_staged["reverted"])
        self.assertEqual(other.read_text(encoding="utf-8"), "concurrent-staged-edit\n")
        cached = subprocess.run(
            ["git", "diff", "--cached", "--name-only"], cwd=self.fx.repo,
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        self.assertIn("unrelated.txt", cached)


class ReviewCrossPlatformUnitTests(unittest.TestCase):
    """Findings 3 (digest/tier), 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, and 16."""

    def test_finding_03_patch_digest_verbatim_warnings_and_tier_notes(self) -> None:
        with tempfile.TemporaryDirectory() as wd:
            s = Path(wd) / "session"
            (s / "best").mkdir(parents=True)
            (s / "session.json").write_text(
                json.dumps({"original_argv": ["prog"], "cwd": wd}), encoding="utf-8"
            )
            raw = f'--- a/lib.c\n+++ b/lib.c\n@@ -1 +1 @@\n-old\n+char *p = "{wd}/docs";\n'
            (s / "best" / "promoted.patch").write_text(raw, encoding="utf-8")
            out = export_pr_dossier(s, Path(wd) / "out")
            actual = Path(out["patch_path"]).read_bytes()
            self.assertEqual(out["patch_sha256"], hashlib.sha256(actual).hexdigest())
            self.assertEqual(actual, raw.encode("utf-8"))
            self.assertTrue(out["patch_warnings"])
            summary = Path(out["summary_path"]).read_text(encoding="utf-8")
            self.assertNotIn(wd, summary)
            self.assertNotIn("Profiled and verified with `cpu-xray` (hardware PMU counters", summary)

            # CPU-time confirmed report describes task-clock CPU time, not hardware PMU counters.
            (s / "confirm").mkdir()
            (s / "confirm" / "confirmed.patch").write_text(raw, encoding="utf-8")
            (s / "confirm" / "confirm_report.json").write_text(json.dumps({
                "ok": True, "ship_ready": False, "ship_ready_tier": "cpu_time",
                "verdict": "SHIP_READY_CPU_TIME",
                "candidate_sha256": "b" * 64, "candidate_source": "current_executable",
                "patch_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                "primary": {"parity_ok": True, "passed": False},
                "held_out": [], "tests": [], "advisories": [],
            }), encoding="utf-8")
            out_cpu = export_pr_dossier(s, Path(wd) / "out_cpu")
            summary_cpu = Path(out_cpu["summary_path"]).read_text(encoding="utf-8")
            self.assertIn("task-clock CPU time", summary_cpu)
            self.assertNotIn("Profiled and verified with `cpu-xray` (hardware PMU counters", summary_cpu)

    def test_finding_05_batch_validates_every_member_stdout_and_declared_files(self) -> None:
        with tempfile.TemporaryDirectory() as wd:
            # 5a. Alternating bad/good stdout fails on member 1 of batch=2.
            cmd = "if [ -e odd ]; then echo good; mv odd even; else echo bad; touch odd; fi"
            r = run_abba_comparison(
                ["/bin/sh", "-c", "echo good"],
                ["/bin/sh", "-c", cmd],
                rounds=1, batch=2, cwd=wd,
                expected_stdout_sha256=hashlib.sha256(b"good\n").hexdigest(),
            )
            self.assertEqual(r.verdict, "TIMED_OUTPUT_CHANGED")
            self.assertTrue(any("batch member 1/2" in w for w in r.warnings), r.warnings)

            # 5b. Alternating bad/good declared output file also fails on member 1 of batch=2.
            out_f = Path(wd) / "declared.out"
            good_sha = hashlib.sha256(b"ok\n").hexdigest()
            f_cmd = (
                f'if [ -e odd_f ]; then echo ok > "{out_f}"; mv odd_f even_f; '
                f'else echo corrupt > "{out_f}"; touch odd_f; fi'
            )
            r_file = run_abba_comparison(
                ["/bin/sh", "-c", f'echo ok > "{out_f}"'],
                ["/bin/sh", "-c", f_cmd],
                rounds=1, batch=2, cwd=wd,
                clean_outputs=[out_f],
                expected_output_files={out_f: good_sha},
            )
            self.assertEqual(r_file.verdict, "TIMED_OUTPUT_CHANGED")
            self.assertTrue(any("batch member 1/2" in w for w in r_file.warnings), r_file.warnings)

            # 5c. Direct exec_batch records failed_member_index when member 2 corrupts stdout,
            # and cleans relative expected_output_files against cwd even when clean_outputs is omitted.
            cmd_m2 = "if [ -e seen1 ]; then echo bad2; else echo good; touch seen1; fi"
            s_m2 = exec_batch(
                ["/bin/sh", "-c", cmd_m2], 2, label="cand", cwd=wd,
                expected_stdout_sha256=hashlib.sha256(b"good\n").hexdigest(),
            )
            self.assertTrue(s_m2.output_mismatch)
            self.assertEqual(s_m2.failed_member_index, 2)

            cmd_skip_m2 = "if [ -e wrote1 ]; then true; else echo ok > rel.out; touch wrote1; fi"
            s_rel = exec_batch(
                ["/bin/sh", "-c", cmd_skip_m2], 2, label="cand", cwd=wd,
                expected_output_files={"rel.out": good_sha},
            )
            self.assertTrue(s_rel.output_mismatch)
            self.assertEqual(s_rel.failed_member_index, 2)

    def test_finding_06_pso_reflection_verifies_options_device_and_withholds_mismatch(self) -> None:
        # 6a. Compile-option mismatch (reflected metal3.2 vs AIR metal3.1) withholds mixed ranking.
        air = AIRKernelProfile(
            function_name="k", compile_backend="local_xcrun_air", metal_std="metal3.1",
            static_tg_bytes=512, available=True, eligible_for_ranking=True,
        )
        mismatch_pso = {
            "ok": True,
            "device": {"name": "Apple M2 Max", "apple8": True},
            "results": [{
                "ok": True,
                "pso_max_threads_per_tg": 1024,
                "pso_static_tg_bytes": 4096,
                "evidence": [{"compile_options": {"metal_std": "metal3.2", "fast_math": True, "defines": []}}],
            }],
        }
        reason = apply_verified_pso_reflection(
            air, mismatch_pso, expected_metal_std="metal3.1", expected_fast_math=True,
            expected_defines=(), target_chip_family="apple8",
        )
        self.assertEqual(reason, "COMPILE_OPTIONS_MISMATCH")
        self.assertFalse(air.eligible_for_ranking)
        self.assertIsNone(air.pso_static_tg_bytes)
        self.assertEqual(air.pso_reflection_device, "Apple M2 Max (apple8)")

        # 6b. Cross-family device mismatch (reflected on apple8 for target apple10) withholds mixed ranking.
        air2 = AIRKernelProfile(
            function_name="k", compile_backend="local_xcrun_air", metal_std="metal3.1",
            static_tg_bytes=512, available=True, eligible_for_ranking=True,
        )
        ok_pso = {
            "ok": True,
            "device": {"name": "Apple M2 Max", "apple8": True},
            "results": [{
                "ok": True,
                "pso_max_threads_per_tg": 1024,
                "pso_static_tg_bytes": 512,
                "evidence": [{"compile_options": {"metal_std": "metal3.1", "fast_math": True, "defines": ["FOO=1"]}}],
            }],
        }
        reason2 = apply_verified_pso_reflection(
            air2, ok_pso, expected_metal_std="metal3.1", expected_fast_math=True,
            expected_defines=("FOO=1",), target_chip_family="apple10",
        )
        self.assertEqual(reason2, "DEVICE_MISMATCH(apple8!=apple10)")
        self.assertFalse(air2.eligible_for_ranking)

        # 6c. Matching options + matching device family merges cleanly.
        air3 = AIRKernelProfile(
            function_name="k", compile_backend="local_xcrun_air", metal_std="metal3.1",
            static_tg_bytes=512, available=True, eligible_for_ranking=True,
        )
        reason3 = apply_verified_pso_reflection(
            air3, ok_pso, expected_metal_std="metal3.1", expected_fast_math=True,
            expected_defines=("FOO=1",), target_chip_family="apple8",
        )
        self.assertIsNone(reason3)
        self.assertTrue(air3.eligible_for_ranking)
        self.assertEqual(air3.pso_static_tg_bytes, 512)

        # 6d. Missing compile_options evidence or missing device family fails closed.
        air4 = AIRKernelProfile(
            function_name="k", compile_backend="local_xcrun_air", metal_std="metal3.1",
            static_tg_bytes=512, available=True, eligible_for_ranking=True,
        )
        no_ev_pso = {"ok": True, "device": {"name": "Apple M2 Max", "apple8": True}, "results": [{"ok": True, "pso_max_threads_per_tg": 1024, "pso_static_tg_bytes": 512}]}
        self.assertEqual(
            apply_verified_pso_reflection(air4, no_ev_pso, expected_metal_std="metal3.1", target_chip_family="apple8"),
            "REFLECTION_MISSING_COMPILE_OPTIONS",
        )
        self.assertFalse(air4.eligible_for_ranking)

        air5 = AIRKernelProfile(
            function_name="k", compile_backend="local_xcrun_air", metal_std="metal3.1",
            static_tg_bytes=512, available=True, eligible_for_ranking=True,
        )
        no_dev_pso = {**ok_pso, "device": {"name": "Unknown"}}
        self.assertEqual(
            apply_verified_pso_reflection(air5, no_dev_pso, expected_metal_std="metal3.1", expected_defines=("FOO=1",), target_chip_family="apple8"),
            "DEVICE_UNKNOWN",
        )
        self.assertFalse(air5.eligible_for_ranking)

    def test_finding_07_capture_ranking_preserves_default_empty_pipeline_and_flags_ties(self) -> None:
        data = {
            "pipelines": [
                {"id": "default", "function": "k", "constants": []},
                {"id": "alt", "function": "k", "constants": [{"index": 0, "type": 53, "hex": "01"}]},
            ],
            "steps": [{"pipeline": "default"}] * 10 + [{"pipeline": "alt"}],
        }
        self.assertEqual(decode_capture_function_constants(data), {"k": {}})
        inspected = inspect_capture_function_constants(data)["k"]
        self.assertEqual(inspected["selected_constants"], {})
        self.assertEqual(inspected["selected_pipeline_ids"], ["default"])
        self.assertEqual(inspected["selected_step_count"], 10)
        self.assertEqual(len(inspected["alternatives"]), 2)

        # Equal dispatch counts surface ambiguous_tie and omit automatic selection.
        tied = {
            "pipelines": data["pipelines"],
            "steps": [{"pipeline": "default"}] * 3 + [{"pipeline": "alt"}] * 3,
        }
        tied_info = inspect_capture_function_constants(tied)["k"]
        self.assertTrue(tied_info["ambiguous_tie"])
        self.assertNotIn("k", decode_capture_function_constants(tied))

        # Unsupported MTLDataType raises explicitly instead of disappearing.
        bad_type = {
            "pipelines": [{"id": "p", "function": "k", "constants": [{"index": 0, "type": 999, "hex": "01"}]}],
            "steps": [{"pipeline": "p"}],
        }
        with self.assertRaisesRegex(ValueError, "unsupported MTLDataType"):
            decode_capture_function_constants(bad_type)

        # Winning empty `constants: []` pipeline materializes optional FC defaults and `is_function_constant_defined -> false`.
        opt_src = (
            "constant bool flag [[function_constant(0)]] = false;\n"
            "constant bool has_ flag_check = is_function_constant_defined(flag);\n".replace("has_ ", "has_")
            + "kernel void k(device uint *o [[buffer(0)]]) { o[0] = (flag || has_flag_check) ? 1u : 0u; }\n"
        )
        spec_code, _ = specialize_function_constants(opt_src, {}, materialize_unset_optionals=True)
        self.assertEqual(_preprocessed_specialization_evidence(spec_code)["status"], "materialized_or_absent")
        self.assertIn("false", spec_code)

    def test_finding_08_materialized_conditional_bindings_and_clean_siblings(self) -> None:
        # Materialized `constant constexpr bool flag = true;` + `[[buffer(1), function_constant(flag)]]` is specialized.
        materialized = (
            "constant constexpr bool flag = true;\n"
            "kernel void k(device uint *out [[buffer(0)]],\n"
            "              device const uint *opt [[buffer(1), function_constant(flag)]]) { out[0] = opt[0]; }\n"
        )
        ev_true = _preprocessed_specialization_evidence(materialized)
        self.assertEqual(ev_true["status"], "materialized_or_absent")

        # `constexpr bool flag = false;` spelling is also recognized as materialized.
        materialized_false = (
            "constexpr bool flag = false;\n"
            "kernel void k(device uint *out [[buffer(0)]],\n"
            "              device const uint *opt [[buffer(1), function_constant(flag)]]) { out[0] = 0u; }\n"
        )
        self.assertEqual(_preprocessed_specialization_evidence(materialized_false)["status"], "materialized_or_absent")

        # Partial specialization (fc0 materialized, fc1 still unspecialized) stays unresolved.
        partial_src = (
            "constant bool flag0 [[function_constant(0)]];\n"
            "constant uint tile1 [[function_constant(1)]];\n"
            "kernel void k(device uint *out [[buffer(0)]],\n"
            "              device const uint *opt [[buffer(1), function_constant(flag0)]]) { out[0] = tile1; }\n"
        )
        partial_code, _ = specialize_function_constants(partial_src, {0: True})
        self.assertEqual(_preprocessed_specialization_evidence(partial_code)["status"], "unresolved")

        # Unmaterialized `constant bool flag [[function_constant(0)]];` stays unresolved.
        unspec = (
            "constant bool flag [[function_constant(0)]];\n"
            "kernel void k(device uint *out [[buffer(0)]],\n"
            "              device const uint *opt [[buffer(1), function_constant(flag)]]) { out[0] = 1; }\n"
        )
        ev_unspec = _preprocessed_specialization_evidence(unspec)
        self.assertEqual(ev_unspec["status"], "unresolved")

        # Clean sibling kernel in a multi-kernel translation unit remains eligible when its own AIR uses no FC.
        sibling_src = (
            "constant bool flag [[function_constant(0)]];\n"
            "kernel void uses_fc(device uint *out [[buffer(0)]]) { out[0] = flag ? 1u : 0u; }\n"
            "kernel void clean_sibling(device uint *out [[buffer(0)]]) { out[0] = 42u; }\n"
        )
        fake_ll = (
            'define void @uses_fc(ptr addrspace(1) %out) {\n'
            'entry:\n'
            '  %fc = load i1, ptr addrspace(2) @flag\n'
            '  store i32 1, ptr addrspace(1) %out\n'
            '  ret void\n'
            '}\n'
            'define void @clean_sibling(ptr addrspace(1) %out) {\n'
            'entry:\n'
            '  store i32 42, ptr addrspace(1) %out\n'
            '  ret void\n'
            '}\n'
            '!air.kernel = !{!0, !1}\n'
            '!0 = !{ptr @uses_fc, !2, !3}\n'
            '!1 = !{ptr @clean_sibling, !2, !4}\n'
            '!2 = !{}\n'
            '!3 = !{!"air.function_constant", i32 0}\n'
            '!4 = !{}\n'
        )
        prov_line = '; metal-xray-provenance: ' + json.dumps({
            "compile_succeeded": True,
            "source_sha256": hashlib.sha256(sibling_src.encode("utf-8")).hexdigest(),
            "specialization_evidence": _preprocessed_specialization_evidence(sibling_src),
        }) + "\n"
        prof_clean = parse_air_llvm_ir(
            prov_line + fake_ll, function_name="clean_sibling", original_msl=sibling_src,
        )
        self.assertFalse(prof_clean.unspecialized_fc)
        self.assertTrue(prof_clean.eligible_for_ranking)
        prof_fc = parse_air_llvm_ir(
            prov_line + fake_ll, function_name="uses_fc", original_msl=sibling_src,
        )
        self.assertTrue(prof_fc.unspecialized_fc)
        self.assertFalse(prof_fc.eligible_for_ranking)

    def test_finding_09_llmprobe_matches_context_rungs_and_enforces_model_identity(self) -> None:
        rungs = [
            {"targetTokens": 4096, "decodeTokPerSec": 100},
            {"targetTokens": 16384, "decodeTokPerSec": 50},
        ]
        passes = []
        for arm in ("baseline", "candidate", "candidate", "baseline"):
            data = rungs if arm == "candidate" else rungs[::-1]
            metrics = extract_llmprobe_metrics({"model": "qwen-test", "bench": {"contextScaling": data}})
            passes.append({"arm": arm, "metrics": metrics})
        summary = summarize_abba_passes(passes, expected_per_arm=2)
        self.assertIn(summary["decode_tok_per_sec"]["speedup_x"], (None, 1.0))
        by_tokens = {r["tokens"]: r for r in summary["context_scaling"].values()}
        self.assertEqual(by_tokens[4096]["decode_tok_per_sec"]["speedup_x"], 1.0)
        self.assertEqual(by_tokens[16384]["decode_tok_per_sec"]["speedup_x"], 1.0)

        # Two scenarios at the same token count pair by scenario rather than colliding.
        scen_rungs = [
            {"scenario": "novel", "targetTokens": 4096, "decodeTokPerSec": 50},
            {"scenario": "predictable", "targetTokens": 4096, "decodeTokPerSec": 100},
        ]
        scen_passes = [
            {"arm": "baseline", "metrics": extract_llmprobe_metrics({"model": "m1", "bench": {"contextScaling": scen_rungs[::-1]}})},
            {"arm": "candidate", "metrics": extract_llmprobe_metrics({"model": "m1", "bench": {"contextScaling": scen_rungs}})},
        ]
        s_scen = summarize_abba_passes(scen_passes, expected_per_arm=1)
        for r_entry in s_scen["context_scaling"].values():
            self.assertEqual(r_entry["decode_tok_per_sec"]["speedup_x"], 1.0)

        # Asymmetric missing model ID on one arm must be rejected.
        asym = [
            {"arm": "baseline", "metrics": extract_llmprobe_metrics({"model": "model-A", "decodeTokPerSec": 80})},
            {"arm": "candidate", "metrics": extract_llmprobe_metrics({"decodeTokPerSec": 80})},
        ]
        with self.assertRaisesRegex(ValueError, "model identity is missing"):
            summarize_abba_passes(asym, expected_per_arm=1)

        # Different models between baseline and candidate must be rejected.
        mismatched = [
            {"arm": "baseline", "metrics": extract_llmprobe_metrics({"model": "model-A", "decodeTokPerSec": 80})},
            {"arm": "candidate", "metrics": extract_llmprobe_metrics({"model": "model-B", "decodeTokPerSec": 90})},
        ]
        with self.assertRaisesRegex(ValueError, "different models"):
            summarize_abba_passes(mismatched, expected_per_arm=1)

        # Incomplete per-rung samples mark the rung incomplete and withhold speedup_x.
        partial_passes = [
            {"arm": "baseline", "metrics": extract_llmprobe_metrics({"decodeTokPerSec": 100, "bench": {"contextScaling": rungs}})},
            {"arm": "candidate", "metrics": extract_llmprobe_metrics({"decodeTokPerSec": 100, "bench": {"contextScaling": rungs}})},
            {"arm": "candidate", "metrics": extract_llmprobe_metrics({"decodeTokPerSec": 100, "bench": {"contextScaling": [rungs[0]]}})},
            {"arm": "baseline", "metrics": extract_llmprobe_metrics({"decodeTokPerSec": 100, "bench": {"contextScaling": rungs}})},
        ]
        s_partial = summarize_abba_passes(partial_passes, expected_per_arm=2)
        r16k = {r["tokens"]: r for r in s_partial["context_scaling"].values()}[16384]
        self.assertIsNone(r16k["decode_tok_per_sec"]["speedup_x"])
        self.assertEqual(r16k["decode_tok_per_sec"]["missing_candidate_samples"], 1)

    def test_finding_10_dispatch_arithmetic_matches_c_precedence_and_truncation(self) -> None:
        cases = [
            ("((N-1)%32)+32", {"N": 0}, 31),
            ("N & 1 == 0 ? 32 : 64", {"N": 2}, 64),
            ("(N & 1) == 0 ? 32 : 64", {"N": 2}, 32),
            ("((-7) / 2) + 10", {"N": 1}, 7),
            ("((-7) % 2) + 10", {"N": 1}, 9),
            ("(7 % (-2)) + 10", {"N": 1}, 11),
            ("1 + 2 << 3", {"N": 1}, 24),
            ("0 && 1 || 1 ? 16 : 8", {"N": 1}, 16),
        ]
        for expr, shape, expected in cases:
            with self.subTest(expr=expr):
                self.assertEqual(eval_grid_dim_strict(expr, shape), expected)

    def test_finding_11_stream_window_preserves_requested_edges_across_both_loaders(self) -> None:
        events = [
            {"ts_ns": 0, "lane": "cpu", "event": "cpu.idle", "dur_ns": 500_000_000},
            {"ts_ns": 2_000_000_000, "lane": "gpu", "event": "gpu.pass", "dur_ns": 100_000_000},
            {"ts_ns": 4_000_000_000, "lane": "cpu", "event": "cpu.idle", "dur_ns": 300_000_000},
        ]
        raw_jsonl = "\n".join(json.dumps(e) for e in events)
        sliced = parse_timeline_jsonl(raw_jsonl, start_after=1, end_before=3)
        cp = analyze_stream_timeline(sliced)["critical_path"]
        self.assertEqual((cp["window_ms"], cp["gpu_busy_pct"]), (2000, 5))

        with tempfile.TemporaryDirectory() as wd:
            p = Path(wd) / "trace.jsonl"
            p.write_text(raw_jsonl, encoding="utf-8")
            loaded = parse_timeline_jsonl(p, start_after=1, end_before=3)
            cp_file = analyze_stream_timeline(loaded)["critical_path"]
            self.assertEqual((cp_file["window_ms"], cp_file["gpu_busy_pct"]), (2000, 5))

        # Direct window_bounds_ns passed to analyze_stream_timeline clips raw spans cleanly.
        cp_direct = analyze_stream_timeline(events, window_bounds_ns=(1_000_000_000, 3_000_000_000))["critical_path"]
        self.assertEqual((cp_direct["window_ms"], cp_direct["gpu_busy_pct"]), (2000, 5))

    def test_finding_13_bank_conflict_layout_hint_vs_stride_verified_penalty(self) -> None:
        base_profile = AIRKernelProfile(
            function_name="k", compile_backend="local_xcrun_air", metal_std="metal3.1",
            static_tg_bytes=512, num_loops=1, loop_fp32_ops=32, loop_tg_loads=4,
            loop_coalesced_bytes_per_iter=64, est_live_regs_32b=24,
            available=True, eligible_for_ranking=True,
        )
        disp = {"threads": [128, 1, 1], "grid": [64, 1, 1]}
        work = [{"M": 64, "N": 1024, "K": 1024}]
        c_clean = evaluate_kernel_cost(base_profile, disp, work, "m2_pro")

        # Unverified power-of-two layout hint alone must NOT multiply cost by 1.28x.
        hint_only = AIRKernelProfile(**{
            **base_profile.__dict__,
            "bank_conflict_arrays": ["shared[128]"],
            "bank_conflict_details": [{"array": "shared[128]", "stride_verified": False}],
        })
        c_hint = evaluate_kernel_cost(hint_only, disp, work, "m2_pro")
        self.assertEqual(c_hint.geomean_est_us, c_clean.geomean_est_us)
        self.assertTrue(any("SMEM_POW2_LAYOUT_HINT" in f for f in c_hint.bottleneck_flags))

        # Stride-verified power-of-two conflict DOES apply the 1.28x bank-conflict penalty.
        verified = AIRKernelProfile(**{
            **base_profile.__dict__,
            "bank_conflict_arrays": ["shared[32][32]"],
            "bank_conflict_details": [{"array": "shared[32][32]", "stride_verified": True}],
        })
        c_verified = evaluate_kernel_cost(verified, disp, work, "m2_pro")
        self.assertGreater(c_verified.geomean_est_us, c_clean.geomean_est_us)
        self.assertTrue(any("SMEM_POW2_BANK_CONFLICT" in f for f in c_verified.bottleneck_flags))

    def test_finding_14_pick_cache_key_includes_runner_contract_and_validates_provenance(self) -> None:
        spec = {
            "id": "k_test",
            "grid": [1, 1, 1],
            "threads": [32, 1, 1],
            "buffers": [{"index": 0, "dtype": "f32", "elements": 32, "init": "zeros"}],
            "check_buffer_index": 0,
            "check_elements": 32,
            "check_dtype": "f32",
        }
        variants = [
            {"label": "a", "function_name": "ka"},
            {"label": "b", "function_name": "kb"},
        ]
        src = "kernel void ka(device float *o [[buffer(0)]]) {} kernel void kb(device float *o [[buffer(0)]]) {}"
        full_spec = {**spec, "source": src, "variants": variants}
        id_v1 = {
            "name": "Apple M2 Max", "registry_id": 1, "families": ["apple8"],
            "max_threadgroup_memory_bytes": 32768, "compiler_sha256": "c1", "sdk_build": "s1",
            "runner_source_sha256": "runner_sha_old", "verification_contract": "v1",
        }
        id_v2 = {**id_v1, "runner_source_sha256": "runner_sha_new", "verification_contract": PICK_VERIFICATION_CONTRACT}
        self.assertNotEqual(cache_key(spec, src, id_v1, variants), cache_key(spec, src, id_v2, variants))

        with tempfile.TemporaryDirectory() as wd:
            cpath = Path(wd) / "picks.json"
            bad_probe = lambda _payload: {
                "ok": True,
                "provenance": {"compiler_sha256": "c1", "sdk_build": "s1", "runner_source_sha256": "WRONG_RUNNER"},
                "results": [
                    {"label": "a", "ok": True, "parity_ok": True, "median_us": 10.0, "round_us": [10.0]},
                    {"label": "b", "ok": True, "parity_ok": True, "median_us": 5.0, "round_us": [5.0]},
                ],
            }
            empty_prov_probe = lambda _payload: {
                "ok": True,
                "provenance": {"compiler_sha256": "", "sdk_build": "", "runner_source_sha256": ""},
                "results": [
                    {"label": "a", "ok": True, "parity_ok": True, "median_us": 10.0, "round_us": [10.0]},
                    {"label": "b", "ok": True, "parity_ok": True, "median_us": 5.0, "round_us": [5.0]},
                ],
            }
            with patch("metal_xray.pick.device_identity", return_value=id_v2):
                with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                    pick(full_spec, cache_path=cpath, probe=bad_probe, allow_contended=True)
                with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                    pick(full_spec, cache_path=cpath, probe=empty_prov_probe, allow_contended=True)
                self.assertIsNone(read_pick(full_spec, cache_path=cpath))

    def test_finding_15_skill_diff_test_example_has_workload_cases_and_exact_tolerances(self) -> None:
        for rel in ("skills/metal-xray/SKILL.md", "skills/metal-xray/references/WORKFLOWS.md"):
            doc_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("diff-test", doc_text)
            for flag in ("--workload", "--cases", "--base-dispatch", "--atol 0", "--rtol 0"):
                self.assertIn(flag, doc_text, rel)

    def test_finding_16_interrupted_diff_test_returns_nonzero_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as wd:
            kfile = Path(wd) / "k.metal"
            kfile.write_text("kernel void k(device float *o [[buffer(0)]]) { o[0] = 1.0f; }\n", encoding="utf-8")
            interrupted = DiffTestVerdict(
                ok=False, parity_passed=True, bug_category="INTERRUPTED",
                diagnostic_summary="Probe interrupted during ABBA timing",
            )
            with patch("metal_xray.cli.run_differential_micro_fuzz", return_value=interrupted):
                rc = metal_cli_main([
                    "diff-test", "--baseline", str(kfile), "--candidate", str(kfile),
                    "--function", "k", "--output-elements", "64", "--buffer-elements", '{"0": 64}',
                    "--workload", '{"N": 64}', "--cases", '[{"N": 64}]',
                ])
            self.assertNotEqual(rc, 0)
            self.assertEqual(rc, 130)


class ReviewLiveAppleMetalTests(unittest.TestCase):
    """Live Apple Metal compiler & reflection checks on docs/reviews/2026-12-11/{version,k}.metal."""

    def setUp(self) -> None:
        if not _has_apple_metal_toolchain():
            self.skipTest("needs macOS Apple Metal toolchain")

    def test_live_version_metal_air_and_bank_conflict_behavior(self) -> None:
        v_src = (REVIEW_DIR / "version.metal").read_text(encoding="utf-8")
        ir_txt, backend, err = compile_msl_to_air(v_src, metal_std="metal3.1", allow_remote=False)
        self.assertIsNone(err)
        self.assertIsNotNone(ir_txt)
        air_31 = parse_air_llvm_ir(
            ir_txt, function_name="k", backend_tag=backend, metal_std="metal3.1", original_msl=v_src
        )
        self.assertTrue(air_31.available)
        self.assertEqual(air_31.static_tg_bytes, 512)
        self.assertEqual(air_31.bank_conflict_arrays, [])

    def test_live_k_metal_conditional_binding_cli_exit_codes(self) -> None:
        k_path = str(REVIEW_DIR / "k.metal")
        rc_true = metal_cli_main(["analyze", k_path, "--offline", "--function", "k", "--chip", "m2_pro", "--fc", "0=true"])
        rc_false = metal_cli_main(["analyze", k_path, "--offline", "--function", "k", "--chip", "m2_pro", "--fc", "0=false"])
        rc_unspec = metal_cli_main(["analyze", k_path, "--offline", "--function", "k", "--chip", "m2_pro"])
        self.assertEqual(rc_true, 0)
        self.assertEqual(rc_false, 0)
        self.assertEqual(rc_unspec, 2)


if __name__ == "__main__":
    unittest.main()
