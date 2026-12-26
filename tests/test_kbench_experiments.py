"""The kbench experiment scripts must not count infrastructure failures against a model."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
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


if __name__ == "__main__":
    unittest.main()
