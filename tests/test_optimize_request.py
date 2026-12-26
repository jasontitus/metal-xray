"""`metal-xray optimize` with its real harness; only the model, the native runner and the AIR compiler are stand-ins."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import air_analyzer, cli, diff_tester, llm_optimizer, measurement


def kernel(body, name="my_kernel"):
    return f"""#include <metal_stdlib>
using namespace metal;
kernel void {name}(device const float* a [[buffer(0)]], device const float* s [[buffer(1)]],
                      device float* out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {{
    {body}
}}
"""


BASELINE = kernel("out[tid] = a[tid] * s[0];")
FASTER = kernel("float scale = s[0]; out[tid] = scale * a[tid];")
WORK = {"work": {"fixed": True, "operations": "M*N"}, "execution": {"idempotent": True, "reset": "before_sample"}}
AIR = """
define void @{name}(float addrspace(1)* nocapture readonly %0, float addrspace(1)* nocapture readonly %1, float addrspace(1)* nocapture writeonly %2, i32 %3) {{
  ret void
}}
!air.kernel = !{{!0}}
!0 = !{{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32)* @{name}, !1, !1}}
!1 = !{{}}
; {source}
"""
SKILL = Path(__file__).parents[1] / "skills" / "metal-xray" / "SKILL.md"


def native_sweep(payload, host):
    """Raw native result of a controlled comparison in which FASTER takes half the time."""
    times = [5.0 if "float scale" in candidate["source"] else 10.0 for candidate in payload["candidates"]]
    ordered, samples = [], [[], []]
    for number in range(payload["abba_rounds"]):
        for position, index in enumerate((0, 1, 1, 0) if number % 2 == 0 else (1, 0, 0, 1)):
            ordered.append({"phase": "measurement", "ok": True, "gpu_us": times[index], "round": number,
                            "position": position, "candidate_index": index})
            samples[index].append(times[index])
    return {
        "ok": True, "ordered_samples": ordered,
        "provenance": {"runner_sha256": "a" * 64, "runner_source_sha256": "b" * 64, "compiler": "c", "sdk": "s"},
        "device": {"name": "stand-in", "registry_id": 1, "low_power_mode": False,
                   "thermal_state_before": "nominal", "thermal_state_after": "nominal"},
        "results": [{"ok": True, "timing_ok": True, "parity_ok": True, "samples_us": row,
                     "total_checked_elems": payload["check_elements"]} for row in samples],
    }


def compile_to_air(code, **options):
    """AIR of the kernel that is really in the source, whatever name was asked for."""
    name = re.search(r"kernel void (\w+)", code).group(1)
    return AIR.format(name=name, source=hash(code)), "stand-in", None


class OptimizeRequestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "baseline.metal").write_text(BASELINE, encoding="utf-8")
        self.replies = [f"```metal\n{FASTER}\n```"]
        self.chats = []
        self.shapes = []
        self.sweep = native_sweep
        self.compile = lambda code, **options: (None, "none", "xcrun not found")

    def chat(self, messages, **options):
        self.chats.append(messages)
        reply = self.replies[min(len(self.chats), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def probe(self, payload, hosts):
        self.shapes.append(payload["check_elements"])
        return {"ok": True, "results": [{"ok": True, "parity_ok": True} for _ in payload["candidates"]]}, hosts[0]

    def run_cli(self, *arguments):
        """Exit code, report and stderr of one real CLI call."""
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(llm_optimizer, "query_chat_completion", self.chat), \
             patch.object(llm_optimizer, "compile_msl_to_air", self.compile), \
             patch.object(diff_tester, "_execute_probe_any_worker", side_effect=self.probe), \
             patch.object(measurement, "_execute", side_effect=self.sweep), \
             contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = cli.main(["optimize", str(self.root / "baseline.metal"), *arguments])
        return code, json.loads(output.getvalue() or "null"), errors.getvalue()

    def optimize(self, *extra, workload=None, work=WORK, output="M*N", buffers=None):
        arguments = ["--function", "my_kernel", "--model", "m", "--api-base", "http://127.0.0.1:1/v1", "--k", "1",
                     "--chip", "m2_max_38c", "--hosts", "local", "--output-elements", output,
                     "--workload", json.dumps(workload or {"M": 64, "N": 128}),
                     "--buffer-elements", json.dumps(buffers or {"0": "M*N", "1": "N"})]
        if work is not None:
            arguments += ["--work", json.dumps(work)]
        return self.run_cli(*arguments, *extra)

    def test_untimeable_request_is_refused_before_any_model_call(self):
        for work, message in (
            (None, "--work"),
            ({"work": {"operations": "M*N"}, "execution": WORK["execution"]}, "fixed:true"),
            ({"work": WORK["work"], "execution": {}}, "idempotent"),
            ({"work": {"fixed": True, "operations": "M*Q"}, "execution": WORK["execution"]}, "Q"),
        ):
            with self.subTest(work=work):
                code, report, errors = self.optimize("--dims", "M,N", work=work)
                self.assertEqual((code, report, self.chats, self.shapes), (2, None, [], []))
                self.assertIn(message, errors)
        code, _, errors = self.optimize("--dims", "M,N", buffers={"0": "M*N"})
        self.assertEqual((code, self.chats), (2, []))
        self.assertIn("buffer_elements", errors)

    def test_valid_request_finds_the_faster_kernel(self):
        code, report, errors = self.optimize("--dims", "M,N")
        self.assertEqual((code, errors), (0, ""))
        self.assertAlmostEqual(report["best_winner"]["speedup_x"], 2.0)

    def test_refused_timing_is_named_and_not_called_slow(self):
        self.sweep = lambda payload, host: {"ok": False, "error": "GPU is busy"}
        code, report, _ = self.optimize("--dims", "M,N", "--turns", "1")
        self.assertEqual(code, 2)
        rollout = report["turns"][0]["rollouts"][0]
        self.assertIsNone(rollout["speedup_x"])
        self.assertIn("GPU is busy", rollout["diagnostic_summary"])
        self.assertIn("NOT_PROVEN_FASTER", rollout["feedback"])
        self.assertNotIn("SLOW", rollout["feedback"])

    def test_skill_example_runs_as_written(self):
        text = SKILL.read_text(encoding="utf-8")
        example = re.search(r"\./scripts/metal-xray optimize baseline\.metal .*?\n\s*```", text, re.DOTALL).group(0)
        words = shlex.split(example.rstrip("` \n").replace("\\\n", " "))[3:]
        vault = self.root / "vault.jsonl"
        words[words.index("--emit-xray-trace") + 1] = str(vault)
        code, report, errors = self.run_cli(*words, "--hosts", "local", "--chip", "m2_max_38c")
        self.assertEqual((code, errors), (0, ""))
        self.assertAlmostEqual(report["best_winner"]["speedup_x"], 2.0)
        self.assertIn(33 * 128, self.shapes)
        self.assertIn(64 * 33, self.shapes)

    def test_workload_with_only_one_shape_is_refused(self):
        coupled = {"M": 64, "N": 128, "group_size": 32}
        for workload, output, extra in (
            (coupled, "M*N", ()),
            (coupled, "M*N", ("--dims", "M,N")),
            (coupled, "M*N", ("--cases", json.dumps([coupled]))),
            ({"rows": 64, "N": 128.0}, "rows", ("--base-dispatch", '{"threads":[64],"grid":["rows"]}')),
        ):
            with self.subTest(workload=workload, extra=extra):
                code, report, errors = self.optimize(
                    *extra, workload=workload, output=output, buffers={"0": output, "1": 1},
                    work={**WORK, "work": {"fixed": True, "operations": output}})
                self.assertEqual((code, report, self.chats), (2, None, []))
                self.assertIn("on the sample shape only", errors)

    def test_winner_says_whether_ragged_tails_were_tested(self):
        coupled = {"M": 64, "N": 128, "group_size": 32}
        for extra, tested in ((("--cases", json.dumps([coupled, {**coupled, "M": 33}])), True),
                              (("--cases", json.dumps([coupled, {**coupled, "M": 32}])), False),
                              (("--dims", ""), False)):
            for mode in ("best-of-k", "lazy-pass"):
                with self.subTest(extra=extra, mode=mode):
                    vault = self.root / f"{len(self.chats)}.jsonl"
                    code, report, errors = self.optimize(*extra, "--mode", mode, "--emit-xray-trace", str(vault),
                                                         workload=coupled)
                    self.assertEqual((code, errors), (0, ""))
                    self.assertIs(report["best_winner"]["ragged_tails_tested"], tested)
                    self.assertIs(json.loads(vault.read_text())["metadata"]["ragged_tails_tested"], tested)

    def test_named_dimension_missing_from_the_workload_costs_no_model_call(self):
        code, report, errors = self.optimize("--dims", "M,N,K")
        self.assertEqual((code, report, self.chats), (2, None, []))
        self.assertIn("Dimension K", errors)

    def test_diff_test_varies_the_dimensions_of_the_workload(self):
        source = str(self.root / "baseline.metal")
        common = ["diff-test", "--baseline", source, "--candidate", source, "--function", "my_kernel",
                  "--hosts", "local", "--output-elements", "N", "--buffer-elements", '{"0":"N","1":"N"}']
        for given in (["--workload", '{"N":128}'], ["--cases", '[{"N":128}]']):
            with self.subTest(given=given), contextlib.redirect_stdout(io.StringIO()) as output, \
                 patch.object(diff_tester, "_execute_probe_any_worker", side_effect=self.probe):
                self.shapes.clear()
                self.assertEqual(cli.main([*common, *given]), 0)
                self.assertEqual(self.shapes, [128, 0, 1, 3, 5, 31, 32, 33])
                self.assertTrue(json.loads(output.getvalue())["odd_ok"])

    def test_unusable_reply_does_not_lose_the_other_rollouts(self):
        renamed = kernel("out[tid] = a[tid] * s[0];", name="my_kernel_v2")
        retyped = FASTER.replace("device const float* s", "device const half* s")
        for compiler in (self.compile, compile_to_air):
            for mode in ("best-of-k", "lazy-pass"):
                with self.subTest(compiler=compiler, mode=mode):
                    self.compile = compiler
                    self.chats.clear()
                    self.replies = [f"```metal\n{code}\n```" for code in (renamed, retyped, FASTER)]
                    code, report, errors = self.optimize("--k", "3", "--concurrency", "1", "--mode", mode)
                    self.assertEqual((code, errors), (0, ""))
                    self.assertEqual(report["best_winner"]["label"], "t1_r2")
                    rollouts = report["turns"][0]["rollouts"]
                    self.assertEqual([row["status"] for row in rollouts],
                                     ["contract_error", "contract_error", "compiled_unique"])
                    self.assertIn("no kernel `my_kernel`", rollouts[0]["feedback"])
                    self.assertIn("buffer parameters", rollouts[1]["feedback"])

    def compile_with_provenance(self, code, **options):
        """As a real local compile: AIR without names of locals, after a first line with the hash of the source."""
        barrier = "  call void @air.wg.barrier(i32 2, i32 1)\n" * code.count("threadgroup_barrier")
        text = AIR.format(name="my_kernel", source="").replace("  ret void", barrier + "  ret void")
        return air_analyzer._with_provenance(text, {
            "source_sha256": hashlib.sha256(code.encode()).hexdigest(), "compile_succeeded": True,
            "specialization_evidence": air_analyzer._preprocessed_specialization_evidence("kernel void my_kernel() {}"),
        }), "stand-in", None

    def test_finalists_are_the_candidates_with_the_lowest_estimate(self):
        self.compile = self.compile_with_provenance
        barrier = "threadgroup_barrier(mem_flags::mem_device); "
        slow = [kernel(barrier * count + "out[tid] = s[0] * a[tid];") for count in (3, 2)]
        self.replies = [f"```metal\n{code}\n```" for code in (*slow, FASTER)]
        code, report, errors = self.optimize("--k", "3", "--concurrency", "1", "--max-finalists", "1")
        estimates = [row["est_gpu_us"] for row in report["turns"][0]["rollouts"]]
        self.assertEqual(len(set(estimates) - {None}), 3)
        self.assertEqual(estimates, sorted(estimates, reverse=True))
        self.assertEqual((code, errors), (0, ""))
        self.assertEqual(report["best_winner"]["label"], "t1_r2")

    def test_same_compiled_kernel_takes_only_one_finalist_slot(self):
        self.compile = self.compile_with_provenance
        slow = [kernel(f"threadgroup_barrier(mem_flags::mem_device); float {name} = s[0]; out[tid] = {name} * a[tid];")
                for name in ("x", "y")]
        self.replies = [f"```metal\n{code}\n```" for code in (*slow, FASTER)]
        code, report, errors = self.optimize("--k", "3", "--concurrency", "1", "--max-finalists", "2")
        self.assertEqual((code, errors), (0, ""))
        self.assertEqual([row["status"] for row in report["turns"][0]["rollouts"]],
                         ["compiled_unique", "duplicate_compiled_air_skipped", "compiled_unique"])

    def test_metal41_candidate_uses_metal41_on_a_chip_that_has_it(self):
        fast = FASTER.replace("using namespace", "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                              "using namespace").replace("float scale", "auto l = mpp::layout::linear; float scale")
        self.replies = [f"```metal\n{fast}\n```"]
        standards = []

        def compiler(code, *, metal_std, **options):
            standards.append(metal_std)
            return self.compile_with_provenance(code)

        self.compile = compiler
        for chip, statuses, expected in (("m5_max_40c", ["compiled_unique"], ["metal4.1"]),
                                         ("m2_max_38c", ["metal4_seam_error"], [])):
            with self.subTest(chip=chip):
                standards.clear()
                _, report, _ = self.optimize("--chip", chip, "--turns", "1")
                self.assertEqual([row["status"] for row in report["turns"][0]["rollouts"]], statuses)
                self.assertEqual(standards, expected)

    def test_renamed_kernel_is_repaired_in_the_next_turn(self):
        self.compile = compile_to_air
        self.replies = [f"```metal\n{kernel('out[tid] = s[0] * a[tid];', name='other')}\n```", f"```metal\n{FASTER}\n```"]
        code, report, _ = self.optimize()
        self.assertEqual((code, report["best_winner"]["turn"]), (0, 2))
        self.assertIn("Keep the entry name `my_kernel`", self.chats[1][-1]["content"])

    def test_failing_evaluation_belongs_to_its_candidate(self):
        """For example a Metal 4 kernel for a single worker that cannot run it."""
        real = diff_tester.run_differential_micro_fuzz

        def fuzz(baseline, dispatch, candidates, **options):
            if "metal4" in candidates[0]["code"]:
                raise ValueError("Host 'local' does not support Metal 4")
            return real(baseline, dispatch, candidates, **options)

        self.replies = [f"```metal\n{kernel('out[tid] = metal4(a[tid], s[0]);')}\n```", f"```metal\n{FASTER}\n```"]
        with patch.object(llm_optimizer, "run_differential_micro_fuzz", fuzz):
            code, report, _ = self.optimize("--k", "2", "--concurrency", "1")
        self.assertEqual((code, report["best_winner"]["label"]), (0, "t1_r1"))
        self.assertEqual(report["turns"][0]["rollouts"][0]["status"], "evaluation_error")
        self.assertIn("does not support Metal 4", report["turns"][0]["rollouts"][0]["feedback"])

    def test_worker_failure_is_no_reason_for_a_repair(self):
        broken_baseline = {"ok": False, "results": [{"ok": False, "parity_ok": False, "error": "GPU lost"},
                                                    {"ok": True, "parity_ok": True}]}
        for response, reason in (
            ({"ok": False, "error_kind": "unavailable", "error": "no unlocked Metal worker reachable"}, "no unlocked"),
            ({"ok": False, "error_kind": "lock", "skipped_busy_lock": True, "lock_status": "held by eval"}, "held by eval"),
            ({"ok": False, "error_kind": "exit", "returncode": 255, "error": "connection closed"}, "connection closed"),
            ({"ok": False, "error_kind": "exit", "returncode": 1, "error": "xcrun: error: invalid active developer path",
              "runner_started": False}, "developer path"),
            (broken_baseline, "GPU lost"),
        ):
            with self.subTest(response=response):
                self.chats.clear()
                self.probe = lambda payload, hosts: (response, hosts[0])
                code, report, _ = self.optimize()
                self.assertEqual((code, len(self.chats)), (2, 1))  # no second, paid turn
                rollout = report["turns"][0]["rollouts"][0]
                self.assertEqual(rollout["status"], "not_tested")
                self.assertIn(reason, rollout["error"])
                self.assertNotIn("feedback", rollout)

    def test_interrupt_ends_the_run(self):
        probes = []

        def probe(payload, hosts):
            probes.append(payload)
            return {"ok": False, "error_kind": "interrupt", "error": "Probe interrupted"}, hosts[0]

        self.probe = probe
        self.replies = [f"```metal\n{FASTER}\n```", f"```metal\n{kernel('out[tid] = s[0] * a[tid];')}\n```"]
        for mode in ("best-of-k", "lazy-pass"):
            with self.subTest(mode=mode):
                self.chats.clear()
                probes.clear()
                code, report, _ = self.optimize("--k", "2", "--concurrency", "1", "--mode", mode)
                self.assertEqual((code, report["interrupted"], len(probes)), (130, True, 1))

    def test_candidate_failure_is_still_repaired(self):
        rows = [{"ok": True, "parity_ok": True}, {"ok": False, "parity_ok": False, "error": "threads 4096 exceeds PSO"}]
        self.probe = lambda payload, hosts: ({"ok": False, "results": rows}, hosts[0])
        self.optimize()
        self.assertEqual(len(self.chats), 2)
        self.assertIn("exceeds PSO", self.chats[1][-1]["content"])

    def test_winner_survives_a_failing_static_comparison(self):
        with patch.object(diff_tester, "compare_kernel_forensics_delta", side_effect=ValueError("no such AIR")):
            code, report, _ = self.optimize("--min-speedup", "3", "--turns", "1")
        rollout = report["turns"][0]["rollouts"][0]
        self.assertEqual((code, rollout["static_analysis_error"]), (2, "no such AIR"))
        self.assertIn("CORRECT_BUT_SLOW (2.000x", rollout["feedback"])


if __name__ == "__main__":
    unittest.main()
