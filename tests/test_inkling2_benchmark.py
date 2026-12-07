"""CLI evidence gates with deterministic native responses; no GPU required."""
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import air_analyzer, autotuner, measurement


SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "inkling2_native.py"
benchmark = runpy.run_path(str(SCRIPT))


def winning_measurement():
    return {"ok": True, "eligible": True, "verdict": "GPU_TIMESTAMP_VERIFIED_FASTER",
            "gpu_speedup": 1.2, "uncertainty": {"lower": 1.1, "upper": 1.3},
            "controls": {"before": {"retained": True}}, "error": None}


def passing_edge(request):
    return {"ok": True, "correctness_eligible": True,
            "results": [{"ok": True, "parity_ok": True, "correctness_checked": True,
                         "total_checked_elems": request["check_elements"],
                         "guard_corrupted_bytes": 0, "input_mutated_bytes": 0}
                        for _ in request["candidates"]]}


class InklingBenchmarkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.engine = self.root / "engine"
        for name in benchmark["HELPERS"] + [
            "plugins/inkling2/kernels/ups.metal", "plugins/inkling2/kernels/oproj.metal",
            "plugins/inkling2/kernels/topk.metal",
        ]:
            path = self.engine / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("// isolated orchestration fixture\n")
        self.serial = 0

    def invoke(self, *, kind="ups", extra=(), mutate=None, measured=None):
        self.serial += 1
        output = self.root / str(self.serial)
        stdout, stderr = io.StringIO(), io.StringIO()
        observed = []

        def edge_probe(request):
            # A partial screening winner must not be published before edge checks finish.
            self.assertFalse((output / "result.json").exists())
            self.assertNotIn("GPU_TIMESTAMP_VERIFIED_FASTER", stdout.getvalue())
            raw = passing_edge(request)
            if mutate:
                mutate(raw, len(observed))
            observed.append(copy.deepcopy(raw))
            return raw

        argv = [str(SCRIPT), "--engine-src", str(self.engine), "--output", str(output),
                "--kind", kind, "--rows", "2", "--hypothesis", "regression fixture", *extra]
        with patch.object(sys, "argv", argv), redirect_stdout(stdout), redirect_stderr(stderr), \
                patch.object(air_analyzer, "compile_msl_to_air", return_value=("", "unavailable", "fixture")), \
                patch.object(autotuner, "reflect_pso_local", return_value={"ok": True}), \
                patch.object(measurement, "controlled_compare", return_value=copy.deepcopy(
                    winning_measurement() if measured is None else measured)), \
                patch.object(autotuner, "run_probe_local", side_effect=edge_probe):
            with self.assertRaises(SystemExit) as stopped:
                runpy.run_path(str(SCRIPT), run_name="__main__")
        report = json.loads((output / "result.json").read_text()) if (output / "result.json").exists() else {}
        return stopped.exception.code, report, stdout.getvalue(), stderr.getvalue(), output, observed

    def test_each_routing_edge_mismatch_disqualifies_screening_winner(self):
        for failed_index, name in enumerate(("ties", "ascending", "descending")):
            def mismatch(raw, index):
                if index == failed_index:
                    raw["correctness_eligible"] = False
                    raw["results"][1]["parity_ok"] = False
            with self.subTest(case=name):
                code, report, stdout, _, output, observed = self.invoke(mutate=mismatch)
                self.assertEqual(code, 1)
                final = report["measurement"]
                self.assertFalse(final["ok"])
                self.assertFalse(final["eligible"])
                self.assertEqual(final["verdict"], "EVIDENCE_FAILED")
                self.assertIsNone(final["gpu_speedup"])
                self.assertIsNone(final["uncertainty"])
                self.assertIn(name, final["error"])
                self.assertEqual(final["screening_result"]["gpu_speedup"], 1.2)
                self.assertEqual(final["controls"], {"before": {"retained": True}})
                self.assertNotIn("GPU_TIMESTAMP_VERIFIED_FASTER", stdout)
                self.assertFalse(report["edge_parity"][name])
                retained = json.loads((output / "edges.json").read_text())
                self.assertTrue(retained[name]["ok"])
                self.assertFalse(retained[name]["results"][1]["parity_ok"])
                self.assertEqual(len(observed), 3)

    def test_edge_evidence_must_be_complete_and_consistent(self):
        mutations = {
            "execution failure": lambda raw: raw.update(ok=False, error="GPU failed"),
            "missing eligibility": lambda raw: raw.pop("correctness_eligible"),
            "candidate mismatch": lambda raw: raw["results"][1].update(parity_ok=False),
            "missing candidate": lambda raw: raw["results"].pop(),
            "unchecked output": lambda raw: raw["results"][1].update(correctness_checked=False),
            "partial coverage": lambda raw: raw["results"][1].update(total_checked_elems=1),
            "guard write": lambda raw: raw["results"][1].update(guard_corrupted_bytes=1),
            "input write": lambda raw: raw["results"][1].update(input_mutated_bytes=1),
        }
        for name, mutation in mutations.items():
            with self.subTest(case=name):
                code, report, _, _, _, _ = self.invoke(
                    mutate=lambda raw, index: mutation(raw) if index == 0 else None)
                self.assertEqual(code, 1)
                self.assertFalse(report["measurement"]["eligible"])
                self.assertFalse(report["edge_parity"]["ties"])

    def test_passing_edges_preserve_winner(self):
        code, report, stdout, _, _, _ = self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(report["measurement"], winning_measurement())
        self.assertEqual(report["edge_parity"], dict.fromkeys(("ties", "ascending", "descending"), True))
        self.assertEqual(json.loads(stdout.splitlines()[0])["gpu_speedup"], 1.2)

    def test_passing_edges_do_not_rescue_failed_timing_controls(self):
        failed = {"ok": False, "eligible": False, "verdict": "EVIDENCE_FAILED",
                  "gpu_speedup": None, "uncertainty": None, "error": "A/A control failure"}
        code, report, _, _, _, _ = self.invoke(measured=failed)
        self.assertEqual(code, 1)
        self.assertEqual(report["measurement"], failed)

    def test_valid_inconclusive_and_regression_results_exit_successfully(self):
        for verdict in ("INCONCLUSIVE", "REGRESSION"):
            measured = winning_measurement()
            measured.update(verdict=verdict, gpu_speedup=0.99)
            with self.subTest(verdict=verdict):
                code, report, _, _, _, _ = self.invoke(measured=measured)
                self.assertEqual(code, 0)
                self.assertEqual(report["measurement"]["verdict"], verdict)

    def test_oproj_rejects_each_unsupported_option_before_creating_artifacts(self):
        for extra in (("--body", "missing.metal"), ("--split-route",), ("--groups", "4")):
            with self.subTest(option=extra[0]):
                code, report, stdout, stderr, output, observed = self.invoke(kind="oproj", extra=extra)
                self.assertEqual(code, 2)
                self.assertIn("--kind oproj does not support " + extra[0], stderr)
                self.assertEqual(report, {})
                self.assertFalse(output.exists())
                self.assertEqual(stdout, "")
                self.assertEqual(observed, [])

    def test_oproj_default_options_remain_runnable(self):
        code, report, _, _, output, observed = self.invoke(kind="oproj")
        self.assertEqual(code, 0)
        self.assertEqual(report["measurement"], winning_measurement())
        request = json.loads((output / "request.json").read_text())
        self.assertEqual(request["candidates"][1]["threads"], [32, 4, 1])
        self.assertEqual(observed, [])

    def test_ups_explicit_groups_and_body_are_applied(self):
        body = self.root / "candidate.metal"
        body.write_text("ACT[0] = T(3);\n")
        code, _, _, _, output, _ = self.invoke(extra=("--groups", "4", "--body", str(body)))
        self.assertEqual(code, 0)
        request = json.loads((output / "request.json").read_text())
        candidate = request["candidates"][1]["steps"][-2]
        self.assertEqual(candidate["threads"], [32, 4, 1])
        self.assertEqual(candidate["grid"], [1, 144, 8])
        self.assertIn("ACT[0] = T(3);", candidate["source"])
        self.assertNotIn("ACT[0] = T(3);", request["candidates"][0]["steps"][0]["source"])


if __name__ == "__main__":
    unittest.main()
