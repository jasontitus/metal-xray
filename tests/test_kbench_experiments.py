"""The kbench experiment scripts must not count infrastructure failures against a model."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import metal_xray.autotuner  # noqa: F401  (stays loaded when load() restores sys.modules)

DIRECTORY = Path(__file__).resolve().parents[1] / "benchmarks" / "kbench_eval"


def module(name, **attributes):
    result = types.ModuleType(name)
    result.__dict__.update(attributes)
    return result


def unavailable(*args, **kwargs):
    raise AssertionError("no network access in tests")


def load(name):
    """Import one script with stand-ins for the modules of the separate evaluation repository."""
    stand_ins = {
        "build_assisted_baselines": module("build_assisted_baselines", build_msl_hints=lambda err: "hints",
                                           clean_compiler_err=lambda err: err),
        "eval_kbench": module("eval_kbench", sha256_json=lambda value: "sha", sha256_text=lambda text: "sha:" + text),
        "eval_openai_kbench": module("eval_openai_kbench", load_api_key=unavailable, post_chat=unavailable,
                                     split_think_tags=lambda content, reasoning: (content, reasoning)),
        "prepare_metal_data": module(
            "prepare_metal_data",
            parse_kbench_response=lambda text: (text, {"threads": [128, 1, 1], "grid": [1, 1, 1]}, None)),
    }
    path = list(sys.path)
    try:
        with patch.dict(sys.modules, stand_ins), \
                patch.dict(os.environ, {"INKLING_REPO": str(DIRECTORY / "missing")}):
            sys.path.insert(0, str(DIRECTORY))
            spec = importlib.util.spec_from_file_location("kbench_test_" + name, DIRECTORY / (name + ".py"))
            loaded = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded)
            return loaded
    finally:
        sys.path[:] = path


class FusionScoringTests(unittest.TestCase):
    def setUp(self):
        self.fusion = load("run_xray_fusion_experiment")
        self.task = self.fusion.build_fusion_tasks()[0]
        self.probes = []
        self.waits = []

    def score(self, *responses):
        """Score one candidate; the last response repeats."""
        def probe(host, payload, **kwargs):
            self.probes.append(payload)
            return responses[min(len(self.probes), len(responses)) - 1]

        with patch.object(self.fusion, "run_probe_on_remote_mac", side_effect=probe), \
                patch("time.sleep", side_effect=self.waits.append), \
                contextlib.redirect_stdout(io.StringIO()):
            return self.fusion.score_fused_candidate_m4(self.task, "kernel void fused_main() {}", allow_sweep=False)

    def turn2(self, score):
        messages = self.fusion.build_fusion_turn2_messages([{"role": "user", "content": "task"}], "answer", score,
                                                           "arm0_raw_fusion")
        return messages[-1]["content"]

    @staticmethod
    def rows(candidate, reference=None):
        reference = {"ok": True, "parity_ok": True, "median_gpu_us": 20.0, **(reference or {})}
        return {"ok": bool(reference["ok"] and candidate.get("ok")), "results": [reference, candidate]}

    GOOD = {"ok": True, "parity_ok": True, "median_gpu_us": 10.0}

    def test_a_busy_or_unreachable_host_is_waited_for_and_not_scored(self):
        for host_problem in ({"ok": False, "error_kind": "lock", "skipped_busy_lock": True, "lock_status": "held"},
                             {"ok": False, "reachable": False, "error": "no route"},
                             {"ok": False, "error_kind": "exit", "returncode": 255, "error": "ssh failed"}):
            with self.subTest(host_problem):
                self.probes.clear()
                score = self.score(host_problem, host_problem, self.rows(self.GOOD))
                self.assertEqual((score["status"], score["speedup"]), ("correct", 2.0))
                self.probes.clear()
                with self.assertRaisesRegex(RuntimeError, "nothing was scored"):
                    self.score(host_problem)
                self.assertEqual(len(self.probes), self.fusion.SCORING_ATTEMPTS)

    def test_ctrl_c_during_a_probe_is_not_retried(self):
        with self.assertRaises(KeyboardInterrupt):
            self.score({"ok": False, "error_kind": "interrupt", "error": "Probe interrupted"})
        self.assertEqual((len(self.probes), self.waits), (1, []))

    def test_a_host_that_fails_later_does_not_cost_the_finished_models(self):
        scored = []

        def score(task, answer, allow_sweep):
            scored.append(answer)
            if "second" in answer:
                raise RuntimeError("scoring host gave no usable result")
            return {"status": "correct", "speedup": 2.0}

        def post_chat(base_url, api_key, body, **options):
            return {"choices": [{"message": {"content": body["model"]}}]}, 0.1

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "results.json"
            with patch.object(self.fusion, "load_api_key", return_value="none"), \
                    patch.object(self.fusion, "post_chat", side_effect=post_chat), \
                    patch.object(self.fusion, "score_fused_candidate_m4", side_effect=score), \
                    patch.object(sys, "argv", ["experiment", "--models", "lab/first", "lab/second", "--out", str(out)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "no usable result"):
                    self.fusion.main()
            self.assertEqual(list(json.loads(out.read_text())), ["lab/first"])

    def test_a_failing_reference_is_not_the_fault_of_the_candidate(self):
        blamed = {"ok": False, "parity_ok": False, "error": "reference failed: GPU error"}
        unusable = {"ok": True, "parity_ok": False, "error": "reference correctness failed"}
        for candidate, reference in ((blamed, {"ok": False, "error": "GPU error"}), (unusable, {"parity_ok": False}),
                                     (self.GOOD, {"ok": False, "error": "GPU error"})):
            with self.subTest(candidate), self.assertRaisesRegex(RuntimeError, "reference kernels failed"):
                self.score(self.rows(candidate, reference))

    def test_runtime_failures_are_not_called_compile_errors(self):
        error = "threads per threadgroup exceed the pipeline limit"
        for response in (self.rows({"ok": False, "parity_ok": False, "error": error}),
                         self.rows({"ok": False, "parity_ok": False, "error": error}, {"ok": False, "error": "hang"}),
                         {"ok": False, "error_kind": "runner", "error": error}):
            with self.subTest(response):
                score = self.score(response)
                self.assertEqual(score, {"status": "runtime_error", "error": error, "speedup": 0.0})
                message = self.turn2(score)
                self.assertIn(error, message)
                self.assertNotIn("failed to compile", message)
                self.assertNotIn("numerically correct", message)

    def test_a_timeout_counts_only_when_it_repeats(self):
        timeout = {"ok": False, "error_kind": "timeout", "error": "Owned command timeout"}
        self.assertEqual(self.score(timeout, self.rows(self.GOOD))["status"], "correct")
        self.probes.clear()
        self.assertEqual(self.score(timeout)["status"], "runtime_error")
        self.assertEqual(len(self.probes), 2)

    def test_compile_errors_and_wrong_output_keep_their_status(self):
        score = self.score({"ok": False, "compile_error": "error: use of undeclared identifier 'x'"})
        self.assertEqual(score["status"], "compile_error")
        self.assertIn("failed to compile", self.turn2(score))
        self.assertIn("undeclared identifier", self.turn2(score))
        score = self.score(self.rows({"ok": True, "parity_ok": False, "max_abs_diff": 3.5}))
        self.assertEqual((score["status"], score["error"]), ("incorrect", "incorrect:max_abs_diff=3.5"))
        self.assertFalse(self.waits)


class ModelExperimentTests(unittest.TestCase):
    CORRECT = {"status": "correct", "speedup": 1.0, "min_speedup": 1.0, "workloads": []}

    def setUp(self):
        self.ab = load("run_xray_ab_experiment")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.calls = []
        self.scored = []

    def run_experiment(self, post_chat):
        def post(base_url, api_key, body, **kwargs):
            self.calls.append(body["messages"][-1]["content"])
            return post_chat(self.calls[-1]), 0.1

        def score(items, cache_path, work_dir, **kwargs):
            self.scored.append([item["visible_answer"] for item in items])
            return {(i["task_id"], self.ab.sha256_text(i["visible_answer"])): self.CORRECT for i in items}

        with patch.object(self.ab, "post_chat", side_effect=post), \
                patch.object(self.ab, "score_candidates_polite_m4", side_effect=score), \
                patch.object(self.ab, "build_turn1_messages",
                             side_effect=lambda task, arm: [{"role": "user", "content": "T1 " + arm}]), \
                patch.object(self.ab, "build_turn2_messages",
                             side_effect=lambda messages, visible, row, task, arm: [{"role": "user", "content": "T2 " + arm}]), \
                contextlib.redirect_stdout(io.StringIO()):
            return self.ab.run_model_experiment("lab/model", [({"task_id": "task", "prompt_sha256": "p"}, "slow")],
                                                self.out, base_url="http://127.0.0.1:1", api_key="none", workers=1)

    @staticmethod
    def answer(prompt):
        return {"choices": [{"message": {"content": "answer to " + prompt}, "finish_reason": "stop"}]}

    def test_a_failed_api_call_is_never_scored_or_saved_as_completed(self):
        for turn in ("T1", "T2"):
            for name, failure in (("exception", OSError("HTTP 429")), ("no choices", {"error": "HTTP 429"})):
                with self.subTest(turn=turn, failure=name):
                    self.calls.clear()
                    self.scored.clear()

                    def post(prompt):
                        if prompt == turn + " arm1_xray_dossier":
                            if isinstance(failure, Exception):
                                raise failure
                            return failure
                        return self.answer(prompt)

                    with self.assertRaisesRegex(RuntimeError, "1 of 3 API calls failed.*arm1_xray_dossier.*429"):
                        self.run_experiment(post)
                    self.assertEqual(len(self.scored), 0 if turn == "T1" else 1)
                    self.assertNotIn("", [answer for batch in self.scored for answer in batch])
                    self.assertFalse((self.out / "model" / "trajectories.json").exists())

    def test_a_call_that_succeeds_when_repeated_is_scored_in_its_place(self):
        def post(prompt):
            if prompt == "T1 arm1_xray_dossier" and self.calls.count(prompt) == 1:
                raise OSError("HTTP 503")
            return self.answer(prompt)

        summary = self.run_experiment(post)
        self.assertTrue(summary["completed"])
        self.assertEqual(self.scored[0], ["answer to T1 " + arm for arm in
                                          ("arm0_raw", "arm1_xray_dossier", "arm2_xray_autotune")])
        self.assertEqual(len(self.calls), 7)

    def test_a_lost_score_row_is_neither_a_result_nor_cached(self):
        cache = self.out / "cache.json"
        cache.write_text(json.dumps({"a:sha:x": {"status": "harness_error", "error": "missing score row"},
                                     "c:sha:x": self.CORRECT}))
        items = [{"task_id": name, "visible_answer": "x", "prompt_sha256": "p"} for name in "abc"]
        sent = []

        def run(command, **kwargs):
            if command[0] == "rsync" and command[-1].endswith("scores.jsonl"):
                rows = [json.loads(line) for line in
                        (Path(command[-1]).parent / "generations.jsonl").read_text().splitlines()]
                sent.append([row["task_id"] for row in rows])
                Path(command[-1]).write_text("".join(json.dumps({**self.CORRECT, "sample_idx": row["sample_idx"]}) + "\n"
                                                     for row in rows if row["task_id"] != "b" or len(sent) > 1))
            return types.SimpleNamespace(returncode=0, stdout="free", stderr="")

        with patch.object(self.ab.subprocess, "run", side_effect=run), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "no row for b"):
                self.ab.score_candidates_polite_m4(items, cache, self.out)
            scores = self.ab.score_candidates_polite_m4(items, cache, self.out)
        self.assertEqual(sent, [["a", "b"], ["b"]])
        self.assertEqual({row["status"] for row in scores.values()}, {"correct"})

    def test_an_answer_without_a_score_is_not_called_correct(self):
        row = {"status": "harness_error", "error": "GPU hang"}
        for arm in ("arm0_raw", "arm1_xray_dossier"):
            with self.subTest(arm):
                message = self.ab.build_turn2_messages([], "answer", row, {}, arm)[-1]["content"]
                self.assertIn("GPU hang", message)
                self.assertNotIn("numerically correct", message)
                self.assertNotIn("passed correctness", message)


if __name__ == "__main__":
    unittest.main()
