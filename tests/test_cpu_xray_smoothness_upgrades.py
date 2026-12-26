"""Adversarial & regression tests for cpu-xray smoothness upgrades:
1. Split-quarantined IR vault (`ir_vault.py`) with benchmark-leakage hard override
2. Apple Silicon `doctor` ISA (`SME2`/`NEON`/`BF16`/`I8MM`) + no bogus ARM64 macOS Valgrind advice
3. Apple Silicon unified-memory / GPU lock contention awareness (`inspect_apple_unified_contention`)
4. Early prime/SIMD-boundary lengths (`7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4099`), default `check_unaligned=True`,
   unclosed `<think>` stall defense in `parse_llm_optimization_response`, and pre-ABBA `--canary-cmd` in `iterate`
5. Backend-agnostic Two-Stage Lazy Best-of-k + Counterexample Repair (`llm_optimizer.py` / `cpu-xray optimize`)
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from cpu_xray import cli, cpu_profiles
from cpu_xray.autopilot import hunt_command, iterate_session
from cpu_xray.autotuner import AutotuneSweepReport, VariantEvaluation, parse_llm_optimization_response
from cpu_xray.diff_tester import _stress_lengths
from cpu_xray.doctor import diagnose
from cpu_xray.ir_vault import IR_VAULT_SCHEMA, append_ir_vault_record, sanitize_path_pii
from cpu_xray.llm_optimizer import default_temperature_ladder, run_lazy_best_of_k_cpu_optimization
from cpu_xray.profiler import ABBAResult, inspect_apple_unified_contention, query_host_status


class TestCPUXRaySmoothnessUpgrades(unittest.TestCase):
    def test_stress_lengths_cover_simd_boundaries_and_prime_4099(self) -> None:
        lengths = _stress_lengths("byte_reduce", None)
        for must_have in (1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4097, 4099):
            self.assertIn(must_have, lengths)

    def test_unclosed_think_stall_never_extracts_draft_code(self) -> None:
        stalled = "<think>Drafting unfinished unsafe code...\n```rust\npub fn f(x: &[u8]) -> u64 { 0 }\n```"
        parsed = parse_llm_optimization_response(stalled, default_lang="rust")
        self.assertFalse(parsed.ok)
        self.assertIn("Truncated <think>", parsed.error or "")

        closed = (
            "<think>Ignore this draft:\n```rust\npub fn wrong() {}\n```\n</think>\n"
            "```rust\npub fn right(x: &[u8]) -> usize { x.len() }\n```"
        )
        ok_p = parse_llm_optimization_response(closed, default_lang="rust")
        self.assertTrue(ok_p.ok)
        self.assertIn("pub fn right", ok_p.code)
        self.assertNotIn("wrong", ok_p.code)

    def test_doctor_apple_silicon_no_bogus_valgrind_advice(self) -> None:
        rep = diagnose()
        self.assertIn("capabilities", rep)
        if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
            self.assertIn("apple_silicon", rep)
            self.assertIn("has_sme2", rep["apple_silicon"])
            for item in rep["advice"]:
                self.assertNotIn("Install valgrind", item)

    def test_unified_memory_gpu_contention_detection(self) -> None:
        if platform.system() != "Darwin":
            res = inspect_apple_unified_contention()
            self.assertFalse(res["contended"])
            return

        # Simulate high Metal GPU utilization (78%) via mocked ioreg output
        fake_ioreg = subprocess.CompletedProcess(
            args=["ioreg"], returncode=0,
            stdout='  "PerformanceStatistics" = {"Device Utilization %" = 78, "In use system memory" = 12345}\n',
            stderr="",
        )
        with mock.patch.dict(os.environ, {"CPU_XRAY_IGNORE_GPU_CONTENTION": "0"}, clear=False), \
                mock.patch("cpu_xray.profiler._find_apple_gpu_lock_script", return_value=None), \
                mock.patch("cpu_xray.profiler.subprocess.run", return_value=fake_ioreg):
            cont = inspect_apple_unified_contention(gpu_busy_threshold_pct=35.0)
            self.assertTrue(cont["contended"])
            self.assertEqual(cont["gpu_utilization_pct"], 78.0)
            self.assertIn("78%", cont["reason"])

        # Low desktop compositing utilization (8%) must NOT trigger contention
        idle_ioreg = subprocess.CompletedProcess(
            args=["ioreg"], returncode=0,
            stdout='  "PerformanceStatistics" = {"Device Utilization %" = 8}\n',
            stderr="",
        )
        with mock.patch.dict(os.environ, {"CPU_XRAY_IGNORE_GPU_CONTENTION": "0"}, clear=False), \
                mock.patch("cpu_xray.profiler._find_apple_gpu_lock_script", return_value=None), \
                mock.patch("pathlib.Path.exists", return_value=False), \
                mock.patch("cpu_xray.profiler.subprocess.run", return_value=idle_ioreg):
            quiet = inspect_apple_unified_contention(gpu_busy_threshold_pct=35.0)
            self.assertFalse(quiet["contended"])

    def test_optimize_keeps_the_detected_host_profile(self) -> None:
        source = "pub fn sum(p: &[u8]) -> u64 { p.iter().map(|&b| b as u64).sum() }\n"
        for cpu_id, name in (("m3_pro", "Apple M3 Pro"), ("m2", "Apple M2")):
            host = replace(cpu_profiles.CPU_PROFILES["m2_max"], cpu_id=cpu_id, display_name=name, l2_kb=12345)
            prompts, evaluated = [], []

            def fake_chat(messages, **kwargs):
                prompts.append(messages[-1]["content"])
                return "```rust\n" + source + "```"

            def fake_eval(raw_reply, **kwargs):
                evaluated.append([cpu_profiles.resolve_cpu_profile(c) for c in kwargs["target_cpus"]])
                abba = mock.Mock(cycle_reduction_ratio=2.0, wall_speedup=2.0)
                return AutotuneSweepReport(
                    ok=True, function_name="sum", parsed_variants_count=1, compiling_variants_count=1,
                    winning_label="default", winning_code=source, parity_passed=True, abba_result=abba)

            with self.subTest(cpu=cpu_id), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.dict(os.environ, {"CPU_XRAY_CPU_PROFILE": ""}), \
                    mock.patch.object(cpu_profiles, "_local_profile", return_value=host), \
                    mock.patch("cpu_xray.llm_optimizer.accepts_autotune_winner", return_value=True):
                src_f = Path(tmp) / "lib.rs"
                src_f.write_text(source, encoding="utf-8")
                vault = Path(tmp) / "vault.jsonl"
                res = run_lazy_best_of_k_cpu_optimization(
                    src_f, function_name="sum", model="mock", api_base="http://127.0.0.1:1/v1",
                    baseline_standalone_file=src_f, k=1, turns=1, concurrency=1,
                    emit_xray_trace=vault, chat_fn=fake_chat, eval_fn=fake_eval)
                self.assertTrue(res["ok"])
                self.assertIn(name, prompts[0])
                self.assertNotIn("M2 Max", prompts[0])
                # Another target changes the advice, not the machine that measured.
                run_lazy_best_of_k_cpu_optimization(
                    src_f, function_name="sum", model="mock", api_base="http://127.0.0.1:1/v1", target_cpus=["m1"],
                    baseline_standalone_file=src_f, k=1, turns=1, concurrency=1,
                    emit_xray_trace=Path(tmp) / "other.jsonl", chat_fn=fake_chat, eval_fn=fake_eval)
                self.assertEqual(json.loads((Path(tmp) / "other.jsonl").read_text())["hardware_id"], cpu_id)
                self.assertEqual(evaluated[0], [host])
                self.assertEqual(json.loads(vault.read_text())["hardware_id"], cpu_id)

    def test_ir_vault_scrubs_a_home_that_is_not_under_home_or_users(self) -> None:
        from metal_xray import ir_vault as metal_vault
        for sanitize in (sanitize_path_pii, metal_vault.sanitize_path_pii):
            for home in ("/export/homes/alice", "/Users/Alice Example", "/root"):
                with self.subTest(module=sanitize.__module__, home=home), mock.patch.dict(os.environ, HOME=home):
                    self.assertEqual(sanitize(f"cwd={home}; flags=-I{home}/include"),
                                     "cwd=$HOME; flags=-I$HOME/include")
                    self.assertEqual(sanitize("/rooted/x.c"), "/rooted/x.c")
            with mock.patch.dict(os.environ, HOME="/"):
                self.assertEqual(sanitize("/usr/x.c"), "/usr/x.c")

    def test_ir_vault_scrubs_home_paths_in_every_field(self) -> None:
        from metal_xray import ir_vault as metal_vault
        chunk = ("/* TU=/home/alice/zlib/crc.c; cwd=/home/alice/zlib; flags=-I/Users/zoë.b/include -O2 */\n"
                 "int f(void) { return 1 + 1; }\n")
        for append in (append_ir_vault_record, metal_vault.append_ir_vault_record):
            with self.subTest(module=append.__module__), tempfile.TemporaryDirectory() as tmp:
                vault = Path(tmp) / "vault.jsonl"
                receipt = append(
                    vault, domain="cpu", task_id="/home/alice/zlib::f", baseline_code=chunk,
                    winner_code=chunk.replace("1 + 1", "2"), speedup_x=2.0, parity_passed=True,
                    source_path="/home/alice/zlib/crc.c", function_name="/home/alice/zlib/crc.c:12",
                    hardware_id="/home/alice", forensics={"/home/alice/a": [("/home/alice/b", 3, None)]},
                    repair_trajectory=[{"log": "/home/alice/c: error"}], metadata={"cwd": "/home/alice"})
                self.assertTrue(receipt["emitted"])
                text = vault.read_text()
                self.assertNotRegex(text, r"alice|zo")
                record = json.loads(text)
                self.assertIn("TU=$HOME/zlib/crc.c; cwd=$HOME/zlib; flags=-I$HOME/include -O2", record["baseline_code"])
                self.assertEqual(record["forensics"], {"$HOME/a": [["$HOME/b", 3, None]]})
                for kind in ("baseline", "winner"):  # The hashes belong to the stored text.
                    stored = record[f"{kind}_code"].strip().encode()
                    self.assertEqual(record[f"{kind}_sha256"], hashlib.sha256(stored).hexdigest())

    def test_rollout_that_raises_does_not_lose_the_winner_before_it(self) -> None:
        source = "pub fn sum(p: &[u8]) -> u64 { p.iter().map(|&b| b as u64).sum() }\n"
        for user_edits_source in (False, True):
            replies = [source, source + "// 2\n", source + "// 3\n"]
            evaluated = []
            with self.subTest(user_edits_source=user_edits_source), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch("cpu_xray.llm_optimizer.accepts_autotune_winner", return_value=True):
                src_f = Path(tmp) / "lib.rs"
                src_f.write_text(source, encoding="utf-8")

                def fake_eval(raw_reply, **kwargs):
                    evaluated.append(raw_reply)
                    if len(evaluated) == 2:
                        if user_edits_source:
                            src_f.write_text(source + "// edited\n", encoding="utf-8")
                        raise ValueError("Cannot specialize multiline macro XRAY_K")
                    return AutotuneSweepReport(
                        ok=True, function_name="sum", parsed_variants_count=1, compiling_variants_count=1,
                        winning_label="default", winning_code=source, parity_passed=True,
                        abba_result=mock.Mock(cycle_reduction_ratio=2.0, wall_speedup=2.0))

                def optimize():
                    return run_lazy_best_of_k_cpu_optimization(
                        src_f, function_name="sum", model="mock", api_base="http://127.0.0.1:1/v1",
                        target_cpus=["m2_max"], baseline_standalone_file=src_f, k=3, turns=1, concurrency=1,
                        mode="best-of-k", chat_fn=lambda *a, **k: f"```rust\n{replies.pop(0)}```", eval_fn=fake_eval)

                if user_edits_source:  # Nothing after this could be measured or applied.
                    with self.assertRaisesRegex(ValueError, "multiline macro"):
                        optimize()
                    continue
                res = optimize()
                self.assertTrue(res["ok"])
                rows = res["turns"][0]["rollouts"]
                self.assertEqual([r["status"] for r in rows], ["accepted", "evaluation_error", "accepted"])
                self.assertIn("multiline macro", rows[1]["error"])

    def test_ir_vault_quarantine_and_lazy_best_of_k_cpu_optimizer(self) -> None:
        self.assertEqual(default_temperature_ladder(4), [0.0, 0.35, 0.35, 0.35])
        with tempfile.TemporaryDirectory() as tmp:
            src_f = Path(tmp) / "sum_bytes.c"
            base_c = (
                "#include <stddef.h>\n#include <stdint.h>\n"
                "uint64_t sum_bytes(const uint8_t *p, size_t n) {\n"
                "    uint64_t s = 0;\n"
                "    for (size_t i = 0; i < n; ++i) s += p[i];\n"
                "    return s;\n"
                "}\n"
            )
            fast_c = (
                "#include <stddef.h>\n#include <stdint.h>\n"
                "uint64_t sum_bytes(const uint8_t *p, size_t n) {\n"
                "    uint64_t s0 = 0, s1 = 0;\n"
                "    size_t i = 0;\n"
                "    for (; i + 2 <= n; i += 2) { s0 += p[i]; s1 += p[i + 1]; }\n"
                "    if (i < n) s0 += p[i];\n"
                "    return s0 + s1;\n"
                "}\n"
            )
            src_f.write_text(base_c, encoding="utf-8")
            vault_p = Path(tmp) / "cpu_vault.jsonl"

            # Verify holdout leak protection on cpu domain
            leak = append_ir_vault_record(
                vault_p, domain="cpu", task_id="cpu_xray_holdout::sum_bytes",
                baseline_code=base_c, winner_code=fast_c, speedup_x=2.5, parity_passed=True, split="train",
            )
            self.assertTrue(leak["emitted"])
            self.assertFalse(leak["training_eligible"])
            self.assertEqual(leak["split"], "eval_quarantine")

            replies = iter([
                "<think>stalled without closing tag...",
                f"```c\n{base_c}```",
                f"```c\n{base_c}```",  # duplicate -> skipped before eval_fn!
                f"```c\n{fast_c}```",  # Turn 2 repair winner!
                f"```c\n{fast_c}```",  # Turn 2 duplicate -> also skipped before eval_fn!
            ])
            eval_calls = 0

            def fake_chat(messages, **kwargs):
                if len(messages) >= 4:
                    self.assertIn("TURN-2 FORENSICS", messages[-1]["content"])
                return next(replies)

            def fake_eval(raw_reply, **kwargs):
                nonlocal eval_calls
                eval_calls += 1
                self.assertTrue(kwargs.get("check_unaligned"))
                if "s0 = 0, s1 = 0" not in raw_reply:
                    return AutotuneSweepReport(
                        ok=True, function_name="sum_bytes", parsed_variants_count=1, compiling_variants_count=1,
                        winning_label=None, winning_code="", parity_passed=False,
                        variants=[VariantEvaluation(label="default", defines={}, compiled=True, parity_passed=False, bug_category="TAIL_BUG")],
                        turn2_prompt="=== CPU X-RAY TURN-2 FORENSICS (`sum_bytes`) ===\nFailed prime length seeded_4099.",
                    )
                good_abba = ABBAResult(
                    ok=True, rounds=6, baseline_label="base", candidate_label="default",
                    baseline_median_ms=20.0, candidate_median_ms=8.0,
                    wall_speedup=2.50, cycle_reduction_ratio=2.60,
                    instruction_ratio_cand_over_base=0.55, baseline_ipc=2.0, candidate_ipc=3.2,
                    min_pcore_share=0.99, noise_cv_pct=0.8, verdict="VERIFIED_FASTER",
                    pmu_ok=True, residency_known=True, quiet_for_timing=True, fixed_work=True,
                    controls=[{"label": "base_aa"}, {"label": "cand_bb"}],
                    uncertainty={"available": True, "wall": {"lower": 2.3, "upper": 2.7, "ratio": 2.5},
                                 "cycles": {"lower": 2.4, "upper": 2.8, "ratio": 2.6}},
                    hardware_gate={"passed": True},
                )
                return AutotuneSweepReport(
                    ok=True, function_name="sum_bytes", parsed_variants_count=1, compiling_variants_count=1,
                    winning_label="default", winning_code=fast_c, parity_passed=True, abba_result=good_abba,
                )

            res = run_lazy_best_of_k_cpu_optimization(
                src_f,
                function_name="sum_bytes",
                model="mock-cpu-model",
                api_base="http://127.0.0.1:11434/v1",
                baseline_standalone_file=src_f,
                abi_unused=None,
                k=3,
                turns=2,
                concurrency=1,
                abba_rounds=6,
                emit_xray_trace=vault_p,
                trace_split="train",
                chat_fn=fake_chat,
                eval_fn=fake_eval,
            ) if False else run_lazy_best_of_k_cpu_optimization(
                src_f,
                function_name="sum_bytes",
                model="mock-cpu-model",
                api_base="http://127.0.0.1:11434/v1",
                baseline_standalone_file=src_f,
                k=3,
                turns=2,
                concurrency=1,
                abba_rounds=6,
                emit_xray_trace=vault_p,
                trace_split="train",
                chat_fn=fake_chat,
                eval_fn=fake_eval,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(eval_calls, 2)  # duplicate & stalled rollouts were skipped before eval_fn!
            self.assertEqual(res["turns_executed"], 2)
            self.assertAlmostEqual(res["best_speedup_x"], 2.60)
            self.assertTrue(res["ir_vault"]["emitted"])
            self.assertTrue(res["ir_vault"]["training_eligible"])

    @unittest.skipUnless(
        shutil.which("clang") and shutil.which("git"),
        "requires clang and git",
    )
    def test_iterate_pre_abba_canary_cmd_blocks_before_timing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            c_code = (
                "#include <stdio.h>\n#include <string.h>\n"
                "int main(int argc, char **argv) {\n"
                "    if (argc > 1 && strcmp(argv[1], \"--odd-tail\") == 0) { puts(\"CANARY_PASS\"); return 0; }\n"
                "    puts(\"MAIN\"); return 0;\n"
                "}\n"
            )
            (repo / "tool.c").write_text(c_code, encoding="utf-8")
            env_g = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                     "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
            subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True, env=env_g)
            subprocess.run(["git", "add", "tool.c"], cwd=str(repo), check=True, capture_output=True, env=env_g)
            subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True, env=env_g)
            subprocess.run(["clang", "-O2", "-o", "tool", "tool.c"], cwd=str(repo), check=True)

            sess = Path(tmp) / "sess"
            hunt_command(
                [str(repo / "tool")],
                output=sess,
                cwd=repo,
                repo=repo,
                build_cmd="clang -O2 -o tool tool.c",
                canary_cmd='"$CPU_XRAY_CANDIDATE_BIN" --odd-tail | grep -qx CANARY_PASS',
                sample_seconds=1,
            )
            # Break ONLY the --odd-tail path while keeping primary output "MAIN" identical!
            bad_code = c_code.replace('puts("CANARY_PASS"); return 0;', 'puts("TAIL_MISMATCH"); return 1;')
            (repo / "tool.c").write_text(bad_code, encoding="utf-8")
            with mock.patch("cpu_xray.autopilot.run_abba_comparison") as m_abba:
                it = iterate_session(sess, hypothesis="break odd tail", rounds=5, revert_on_reject=True)
                m_abba.assert_not_called()  # Must abort BEFORE burning any ABBA rounds!
            self.assertFalse(it["accepted"])
            self.assertEqual(it["verdict"], "CANARY_FAILED")
            self.assertTrue(it["reverted"])

    def test_cli_optimize_parser(self) -> None:
        p = cli.build_parser()
        ns = p.parse_args([
            "optimize", "foo.rs", "--function", "bar", "--model", "m",
            "--api-base", "http://127.0.0.1:8080/v1", "--baseline-file", "base.rs",
            "--k", "8", "--reasoning-budget-tokens", "2048",
        ])
        self.assertEqual(ns.cmd, "optimize")
        self.assertEqual(ns.k, 8)
        self.assertEqual(ns.reasoning_budget_tokens, 2048)


    def test_suppress_macos_app_nap_context_clean(self) -> None:
        import os
        from unittest import mock
        from cpu_xray.profiler import suppress_macos_app_nap
        with mock.patch.dict(os.environ, {"XRAY_DISABLE_CAFFEINATE": "1"}, clear=False):
            with suppress_macos_app_nap():
                self.assertEqual(os.environ.get("XRAY_DISABLE_CAFFEINATE"), "1")
        with suppress_macos_app_nap():
            pass


if __name__ == "__main__":
    unittest.main()
