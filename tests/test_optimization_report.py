"""Effectiveness summaries read retained evidence without inventing verdicts."""
import json
from pathlib import Path
import tempfile
import unittest

from metal_xray.optimization_report import summarize


def receipt(iteration, attempts, errors=()):
    return {"iteration": iteration, "elapsed_seconds": 12.5, "errors": list(errors),
            "counts": {"attempted": len(attempts),
                       "valid": sum("source_sha256" in attempt for attempt in attempts),
                       "compiled": sum("artifact_sha256" in attempt for attempt in attempts),
                       "ranked": sum(isinstance(attempt.get("screening_speedup"), float) for attempt in attempts),
                       "unique_runtime": sum("artifact_sha256" in attempt for attempt in attempts)},
            "attempts": attempts}


class ReportTests(unittest.TestCase):
    def test_engine_summary_reports_validity_and_best_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "round-000.json").write_text(json.dumps(receipt(0, [
                {"status": "evaluated", "screening_speedup": 1.02, "source_sha256": "a", "artifact_sha256": "b",
                 "evidence": {"ok": True, "cases": [{"screening_speedup": 0.99}, {"screening_speedup": 1.05}]}},
                {"status": "rejected", "source_sha256": "c"},
                {"status": "evaluated", "source_sha256": "d", "artifact_sha256": "e",
                 "evidence": {"ok": False, "errors": [], "cases": []}},
                {"status": "evaluated", "source_sha256": "f",
                 "evidence": {"ok": False, "errors": ["offline Metal compilation failed: log"], "cases": []}},
            ])))
            (root / "optimization.json").write_text(json.dumps({
                "ok": True, "verdict": "HELD_OUT_REPLAY_CONFIRMED", "selected_finalist": "r000-c00",
                "confirmed_kernel_candidate": "r000-c00", "accepted_engine_improvement": False}))
            summary = summarize(root)
        engine = summary["engines"][0]
        self.assertEqual(summary["kind"], "engine")
        self.assertEqual(engine["totals"], {"attempted": 4, "valid": 4, "compiled": 2, "ranked": 1, "unique_runtime": 2})
        self.assertEqual(engine["rounds"][0]["best_screening_speedup"], 1.02)
        self.assertEqual(engine["rounds"][0]["best_case_range"], [0.99, 1.05])
        self.assertEqual(engine["rounds"][0]["rejected"], 1)
        self.assertEqual(engine["rounds"][0]["failed_correctness"], 0)
        self.assertEqual(engine["rounds"][0]["failed_compile"], 1)
        self.assertEqual(engine["rounds"][0]["failed_validation"], 1)
        self.assertEqual(engine["verdict"], "HELD_OUT_REPLAY_CONFIRMED")

    def test_partial_engine_without_terminal_receipt_is_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "round-000.json").write_text(json.dumps(receipt(0, [{"status": "evaluated"}])))
            engine = summarize(root)["engines"][0]
        self.assertIsNone(engine["verdict"])
        self.assertEqual(engine["totals"]["attempted"], 1)

    def test_campaign_summary_covers_each_started_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("sushi", "mlx-serve"):
                engine = root / name
                engine.mkdir()
                (engine / "round-000.json").write_text(json.dumps(receipt(0, [{"status": "evaluated"}])))
            (root / "result.json").write_text(json.dumps({
                "ok": False, "skipped_engines": ["sushi"],
                "engines": [{"engine": "mlx-serve", "ok": True}]}))
            summary = summarize(root)
        self.assertEqual(summary["kind"], "campaign")
        self.assertEqual([engine["engine"] for engine in summary["engines"]], ["mlx-serve", "sushi"])
        self.assertEqual(summary["skipped_engines"], ["sushi"])

    def test_running_campaign_is_summarized_before_terminal_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "campaign.json").write_text("{}")
            engine = root / "mlx-serve"
            engine.mkdir()
            (engine / "round-000.json").write_text(json.dumps(receipt(0, [{"status": "evaluated"}])))
            summary = summarize(root)
        self.assertIsNone(summary["ok"])
        self.assertEqual([engine["engine"] for engine in summary["engines"]], ["mlx-serve"])

    def test_case_level_compile_failure_is_not_correctness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "round-000.json").write_text(json.dumps(receipt(0, [
                {"status": "evaluated", "source_sha256": "a",
                 "evidence": {"ok": False, "errors": [], "cases": [
                     {"case_id": "x", "ok": False, "errors": ["Metal source compilation failed: boom"]}]}}])))
            engine = summarize(root)["engines"][0]
        self.assertEqual(engine["rounds"][0]["failed_compile"], 1)
        self.assertEqual(engine["rounds"][0]["failed_correctness"], 0)
        self.assertEqual(engine["rounds"][0]["failed_validation"], 0)

    def test_terminal_errors_and_interrupted_campaign_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "optimization.json").write_text(json.dumps({"ok": False, "errors": ["held-out failed"]}))
            engine = summarize(root)["engines"][0]
            self.assertEqual(engine["errors"], ["held-out failed"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "campaign.lock").touch()
            (root / "campaign.json.pending").write_text("x")
            summary = summarize(root)
        self.assertEqual(summary["kind"], "campaign")
        self.assertIsNone(summary["ok"])
        self.assertEqual(summary["engines"], [])

    def test_cli_exit_code_reflects_failed_evidence(self):
        from contextlib import redirect_stdout
        import io
        from metal_xray.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "optimization.json").write_text(json.dumps({"ok": False, "verdict": "EVIDENCE_FAILED"}))
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["optimize-report", str(root)])
        self.assertEqual(code, 2)

    def test_failed_engine_report_is_not_ok(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "optimization.json").write_text(json.dumps({"ok": False, "verdict": "EVIDENCE_FAILED"}))
            summary = summarize(root)
        self.assertFalse(summary["ok"])
        self.assertFalse(summary["engines"][0]["ok"])

    def test_missing_evidence_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "no optimization"):
                summarize(directory)


if __name__ == "__main__":
    unittest.main()
