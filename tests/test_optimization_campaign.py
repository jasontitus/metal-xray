"""Campaign output, isolation, and resume contracts; no model/GPU dependencies."""
from contextlib import ExitStack, redirect_stdout
import io
import json
import shutil
import unittest
from unittest.mock import patch

from metal_xray import optimization_campaign as campaign
from metal_xray import optimization_coordinator as coordinator
from metal_xray.cli import main
import test_optimization_coordinator as fixtures


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.OptimizationCoordinatorTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.save_manifest()
        self.root = self.fixture.root
        self.path = self.root / "campaign-input.json"
        self.output = self.root / "campaign-output"
        self.spec = {"version": 1, "iterations": 1, "batch_size": 2,
                     "engines": [{"id": name, "manifest": "manifest.json"}
                                 for name in ("sushi", "mlx-serve")]}
        self.save()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(coordinator, "_OwnedServer", self.fixture.server))
        self.stack.enter_context(patch.object(coordinator, "_http", side_effect=self.fixture.response))
        self.stack.enter_context(patch.object(coordinator.capture_search, "run_capture_search",
                                             side_effect=self.fixture.search))

    def save(self):
        self.path.write_text(json.dumps(self.spec))

    def test_interrupted_start_marker_is_recovered_on_resume(self):
        definition = campaign._prepare(self.path)
        self.output.mkdir()
        coordinator._atomic(self.output / "campaign.json", definition)
        manifests = self.output / ".manifests"
        manifests.mkdir()
        starts = self.output / ".started"
        starts.mkdir()
        for entry in definition["engines"]:
            (manifests / (entry["id"] + ".json")).write_bytes(coordinator._bytes(entry["manifest"]))
        (starts / "sushi.json.pending").write_text("partial")
        report = campaign.run_campaign(self.path, self.output, resume=True)
        self.assertTrue(report["ok"])
        self.assertEqual(len(self.fixture.requests), 4)
        self.assertFalse((starts / "sushi.json.pending").exists())

    def test_summary_carries_served_inconclusive_error(self):
        def fake(manifest_path, output, *, resume=False, on_progress=None):
            return {"ok": True, "verdict": "SERVED_INCONCLUSIVE", "rounds": [], "errors": [],
                    "confirmed_kernel_candidate": None, "accepted_engine_improvement": False,
                    "served_inconclusive": True,
                    "engine": {"error": "served benchmark failed: served A/A interval is outside [0.98,1.02]"}}

        with patch.object(coordinator, "run_optimization", side_effect=fake):
            report = campaign.run_campaign(self.path, self.output)
        self.assertTrue(report["engines"][0]["served_inconclusive"])
        self.assertEqual(report["engines"][0]["served_error"],
                         "served benchmark failed: served A/A interval is outside [0.98,1.02]")

    def test_effective_seed_bound_is_checked_before_publication(self):
        self.fixture.manifest["proposer"]["request"] = {"seed": 2**31 - 1 - 2 * 2 * 2}
        self.fixture.save_manifest()
        self.spec.update(iterations=10, batch_size=10)
        self.save()
        with self.assertRaisesRegex(ValueError, "seed"):
            campaign.run_campaign(self.path, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.fixture.requests)

    def test_case_insensitive_engine_ids_are_rejected_before_execution(self):
        self.spec["engines"][1]["id"] = "SUSHI"
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate campaign engine id"):
            campaign.run_campaign(self.path, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.fixture.requests)

    def test_interrupted_terminal_publication_recovers_without_remeasurement(self):
        campaign.run_campaign(self.path, self.output)
        (self.output / "result.json").unlink()
        (self.output / "result.json.pending").write_text("interrupted")
        self.fixture.requests.clear()
        self.fixture.searches.clear()
        report = campaign.run_campaign(self.path, self.output, resume=True)
        self.assertTrue(report["ok"])
        self.assertFalse(self.fixture.requests)
        self.assertFalse(self.fixture.searches)
        self.assertFalse((self.output / "result.json.pending").exists())

    def test_interrupted_initial_definition_recovers_before_any_work(self):
        self.output.mkdir()
        (self.output / "campaign.lock").touch()
        (self.output / "campaign.json.pending").write_text("interrupted")
        report = campaign.run_campaign(self.path, self.output, resume=True)
        self.assertTrue(report["ok"])
        self.assertEqual(len(self.fixture.requests), 4)

    def test_interrupted_manifest_preparation_resumes_before_any_engine_started(self):
        definition = campaign._prepare(self.path)
        self.output.mkdir()
        coordinator._atomic(self.output / "campaign.json", definition)
        manifests = self.output / ".manifests"
        manifests.mkdir()
        (manifests / "sushi.json.pending").write_text("partial")
        report = campaign.run_campaign(self.path, self.output, resume=True)
        self.assertTrue(report["ok"])
        self.assertEqual(len(self.fixture.requests), 4)

    def test_pending_summary_symlink_is_not_followed_or_removed(self):
        campaign.run_campaign(self.path, self.output)
        (self.output / "result.json").unlink()
        victim = self.root / "unrelated"
        victim.write_text("keep")
        (self.output / "result.json.pending").symlink_to(victim)
        self.fixture.requests.clear()
        with self.assertRaisesRegex(ValueError, "unsafe pending"):
            campaign.run_campaign(self.path, self.output, resume=True)
        self.assertEqual(victim.read_text(), "keep")
        self.assertTrue((self.output / "result.json.pending").is_symlink())
        self.assertFalse(self.fixture.requests)

    def test_metadata_names_are_valid_engine_names_without_collisions(self):
        self.spec["engines"][0]["id"] = "campaign"
        self.spec["engines"][1]["id"] = "result"
        self.save()
        report = campaign.run_campaign(self.path, self.output)
        self.assertTrue(report["ok"])
        self.assertTrue((self.output / "campaign" / "optimization.json").is_file())
        self.assertTrue((self.output / "result" / "optimization.json").is_file())
        self.assertTrue(campaign.run_campaign(self.path, self.output, resume=True)["ok"])

    def test_missing_started_engine_never_remeasures_even_without_campaign_terminal(self):
        campaign.run_campaign(self.path, self.output)
        shutil.rmtree(self.output / "sushi")
        self.fixture.requests.clear()
        for terminal_present in (True, False):
            with self.subTest(terminal_present=terminal_present):
                if not terminal_present:
                    (self.output / "result.json").unlink()
                with self.assertRaisesRegex(ValueError, "started engine evidence"):
                    campaign.run_campaign(self.path, self.output, resume=True)
                self.assertFalse(self.fixture.requests)

    def test_progress_mutation_cannot_change_summary_or_break_resume(self):
        def mutate(event):
            if "errors" in event:
                event["errors"].append("observer injected error")
            if event["event"] == "campaign_completed":
                event["engines"][0]["accepted_engine_improvement"] = True
        report = campaign.run_campaign(self.path, self.output, on_progress=mutate)
        self.assertEqual(report["engines"][0]["errors"], [])
        self.assertFalse(report["engines"][0]["accepted_engine_improvement"])
        self.assertTrue(campaign.run_campaign(self.path, self.output, resume=True)["ok"])

    def test_broken_cli_progress_pipe_does_not_change_execution_or_verdict(self):
        class ClosedPipe(io.StringIO):
            def write(self, text):
                if "batch_completed" in text:
                    raise BrokenPipeError("consumer closed stdout")
                return super().write(text)

        with redirect_stdout(ClosedPipe()), self.assertWarnsRegex(RuntimeWarning, "Progress output unavailable"):
            code = main(["optimize-engines", str(self.path), "--output", str(self.output)])
        report = json.loads((self.output / "result.json").read_text())
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["engines"]), 2)
        self.assertEqual(len(self.fixture.requests), 4)

    def test_callback_io_failure_aborts_without_falsifying_engine_evidence(self):
        def broken(event):
            if event["event"] == "batch_completed":
                raise OSError("custom observer failed")
        with self.assertRaises(coordinator._ProgressCallbackError):
            campaign.run_campaign(self.path, self.output, on_progress=broken)
        self.assertFalse((self.output / "sushi" / "optimization.json").exists())
        self.assertFalse((self.output / "mlx-serve").exists())

    def test_unexpected_progress_error_is_not_failed_gpu_evidence(self):
        def broken(event):
            if event["event"] == "batch_completed":
                raise ValueError("invalid observer")
        with self.assertRaises(coordinator._ProgressCallbackError):
            campaign.run_campaign(self.path, self.output, on_progress=broken)
        self.assertFalse(self.fixture.alive)
        self.assertTrue((self.output / "sushi" / "round-000.json").exists())
        self.assertFalse((self.output / "sushi" / "optimization.json").exists())
        self.assertFalse((self.output / "mlx-serve").exists())

    def test_unproven_shutdown_stops_campaign_before_second_engine(self):
        outer = self.fixture

        class Unreaped(outer.server):
            def __exit__(self, *args):
                super().__exit__(*args)
                self.stopped = False
                raise RuntimeError("owned proposer process group did not exit; GPU work prohibited")

        with patch.object(coordinator, "_OwnedServer", Unreaped):
            report = campaign.run_campaign(self.path, self.output)
        self.assertFalse(report["ok"])
        self.assertEqual(report["skipped_engines"], ["mlx-serve"])
        self.assertFalse((self.output / "mlx-serve").exists())
        self.assertFalse(self.fixture.searches)

    def test_cli_serial_batches_progress_and_resume_preserve_evidence(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["optimize-engines", str(self.path), "--output", str(self.output)])
        self.assertEqual(code, 0, out.getvalue())
        events = [json.loads(line) for line in out.getvalue().splitlines()]
        completed = [e for e in events if e["event"] == "batch_completed"]
        self.assertEqual([e["engine"] for e in completed], ["sushi", "mlx-serve"])
        self.assertEqual([e["counts"]["attempted"] for e in completed], [2, 2])
        self.assertEqual([e["event"] for e in events],
                         ["engine_started", "batch_started", "batch_completed", "engine_completed"] * 2
                         + ["campaign_completed"])
        self.assertFalse(any(e["accepted_engine_improvement"] for e in completed))
        self.assertEqual([len(r["candidates"]) for r in self.fixture.searches], [2, 1, 2, 1])
        self.fixture.requests.clear()
        self.fixture.searches.clear()
        original = (self.output / "sushi" / "optimization.json").read_bytes()
        resumed = campaign.run_campaign(self.path, self.output, resume=True)
        self.assertTrue(resumed["ok"])
        self.assertFalse(self.fixture.requests)
        self.assertFalse(self.fixture.searches)
        self.assertEqual(original, (self.output / "sushi" / "optimization.json").read_bytes())

    def test_changed_campaign_and_tampered_child_summary_cannot_resume(self):
        campaign.run_campaign(self.path, self.output)
        self.spec["batch_size"] = 3
        self.save()
        with self.assertRaisesRegex(ValueError, "definition changed"):
            campaign.run_campaign(self.path, self.output, resume=True)
        self.spec["batch_size"] = 2
        self.save()
        campaign_summary = self.output / "result.json"
        original_summary = campaign_summary.read_bytes()
        forged = json.loads(original_summary)
        forged["engines"][0]["accepted_engine_improvement"] = True
        campaign_summary.write_text(json.dumps(forged))
        with self.assertRaisesRegex(ValueError, "campaign result differs"):
            campaign.run_campaign(self.path, self.output, resume=True)
        campaign_summary.write_bytes(original_summary)
        terminal = self.output / "sushi" / "optimization.json"
        report = json.loads(terminal.read_text())
        report["accepted_engine_improvement"] = True
        terminal.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "acceptance decision drift"):
            campaign.run_campaign(self.path, self.output, resume=True)

    def test_invalid_second_engine_prevents_first_engine_launch(self):
        self.spec["engines"][1]["manifest"] = "missing.json"
        self.save()
        with self.assertRaises(OSError):
            campaign.run_campaign(self.path, self.output)
        self.assertFalse(self.fixture.requests)
        self.assertFalse(self.output.exists())

    def test_duplicate_ids_and_unsafe_names_rejected(self):
        for name in ("sushi", "../escape", "", "."):
            with self.subTest(name=name):
                self.spec["engines"][1]["id"] = name
                self.save()
                with self.assertRaisesRegex(ValueError, "engine id"):
                    campaign.run_campaign(self.path, self.output)
        self.assertFalse(self.output.exists())

    def test_invalid_batch_limits_rejected_before_launch(self):
        for key, value in (("iterations", 0), ("iterations", 101),
                           ("batch_size", 0), ("batch_size", 33), ("batch_size", True)):
            with self.subTest(key=key, value=value):
                spec = dict(self.spec, **{key: value})
                self.path.write_text(json.dumps(spec))
                with self.assertRaisesRegex(ValueError, "invalid"):
                    campaign.run_campaign(self.path, self.output)
                self.assertFalse(self.output.exists())
        self.assertFalse(self.fixture.requests)

    def test_cancellation_does_not_start_next_engine(self):
        def cancel(event):
            if event["event"] == "batch_completed":
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            campaign.run_campaign(self.path, self.output, on_progress=cancel)
        self.assertFalse(self.fixture.alive)
        self.assertTrue((self.output / "sushi" / "round-000.json").exists())
        self.assertFalse((self.output / "mlx-serve").exists())

    def test_interrupted_unreceipted_round_is_not_replayed(self):
        def cancel(event):
            if event["event"] == "batch_started":
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            campaign.run_campaign(self.path, self.output, on_progress=cancel)
        (self.output / "sushi" / "round-000").mkdir()
        with self.assertRaisesRegex(ValueError, "unfinished round"):
            campaign.run_campaign(self.path, self.output, resume=True)
        self.assertFalse(self.fixture.requests)

    def test_start_intent_without_child_evidence_is_explicitly_refused(self):
        def cancel(event):
            if event["event"] == "engine_started":
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            campaign.run_campaign(self.path, self.output, on_progress=cancel)
        self.assertFalse((self.output / "sushi").exists())
        with self.assertRaisesRegex(ValueError, "started engine evidence changed or missing"):
            campaign.run_campaign(self.path, self.output, resume=True)
        self.assertFalse(self.fixture.requests)

    def test_operational_failure_is_not_reported_as_campaign_success(self):
        def fail(prompt, result):
            result["choices"][0]["finish_reason"] = "tool_calls"
            return result
        self.fixture.response_override = fail
        report = campaign.run_campaign(self.path, self.output)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["engines"]), 1)
        self.assertEqual(report["skipped_engines"], ["mlx-serve"])
        self.assertFalse((self.output / "mlx-serve").exists())
        self.assertTrue(all(not row["accepted_engine_improvement"] for row in report["engines"]))
        self.assertTrue(all(row["errors"] for row in report["engines"]))
        self.fixture.requests.clear()
        resumed = campaign.run_campaign(self.path, self.output, resume=True)
        self.assertEqual(resumed, report)
        self.assertFalse(self.fixture.requests)


if __name__ == "__main__":
    unittest.main()
