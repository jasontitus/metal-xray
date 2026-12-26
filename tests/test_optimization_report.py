"""Effectiveness summaries read retained evidence without inventing verdicts."""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from metal_xray.optimization_report import export_pr_dossier, summarize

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



def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_engine_dir(
    engine_root: Path,
    *,
    with_finalist: bool = True,
    use_overlay: bool = False,
    with_after_air: bool = True,
    with_served: bool = True,
    overlay_target: str = "mlx/backend/metal/kernels/quantized.h",
):
    engine_root.mkdir(parents=True, exist_ok=True)
    baseline_src = "kernel void f(device float* x) {\n    x[0] = 1.0f;\n}\n"
    candidate_overlay_src = "kernel void f(device float* x) {\n    x[0] = 2.0f;\n}\n"
    replay_src = "// huge JIT capture prefix\n" + candidate_overlay_src + "// huge JIT suffix\n"

    base_bytes = baseline_src.encode()
    cand_bytes = candidate_overlay_src.encode()
    replay_bytes = replay_src.encode()
    (engine_root / "baseline.metal").write_bytes(base_bytes)
    (engine_root / "manifest.json").write_text(json.dumps({
        "target": {"source": {"sha256": _sha(base_bytes)}},
        "finalization": {"overlay_target": overlay_target},
    }))
    r0_dir = engine_root / "round-000"
    r0_dir.mkdir()
    gen_dir = r0_dir / "generation"
    gen_dir.mkdir()
    # Proposer log MUST NEVER be exported into PR dossier!
    (gen_dir / "server.log").write_text("mlx-serve PROPOSER_SECRET_LINE sk-proposer123\n")

    cand_path = r0_dir / "r000-c00.metal"
    cand_path.write_bytes(cand_bytes)
    attempt = {
        "id": "r000-c00",
        "status": "evaluated",
        "screening_speedup": 1.15,
        "source_sha256": _sha(replay_bytes if use_overlay else cand_bytes),
        "artifact_sha256": "art0",
        "evidence": {"ok": True, "cases": [{"screening_speedup": 1.15}]},
    }
    if use_overlay:
        replay_path = r0_dir / "r000-c00-replay.metal"
        replay_path.write_bytes(replay_bytes)
        attempt["overlay_source"] = {"path": str(cand_path), "sha256": _sha(cand_bytes)}
        attempt["candidate"] = {"source": {"path": str(replay_path), "sha256": _sha(replay_bytes)}}
    else:
        attempt["candidate"] = {"source": {"path": str(cand_path), "sha256": _sha(cand_bytes)}}

    (engine_root / "round-000.json").write_text(json.dumps(receipt(0, [attempt])))
    (r0_dir / "air-evidence.json").write_text(json.dumps({
        "source": str(engine_root / "baseline.metal"),
        "sha256": _sha(base_bytes),
        "ok": True,
        "lines": ["Live registers: 48", "Bottleneck: MEMORY_BANDWIDTH"],
    }))

    if with_after_air:
        r1_dir = engine_root / "round-001"
        r1_dir.mkdir()
        (r1_dir / "air-evidence.json").write_text(json.dumps({
            "source": str(cand_path),
            "sha256": _sha(cand_bytes),
            "ok": True,
            "lines": ["Live registers: 32", "Bottleneck: NONE"],
        }))

    if with_served:
        served_dir = engine_root / "final" / "engine" / "served"
        served_dir.mkdir(parents=True)
        (served_dir / "result.json").write_text(json.dumps({
            "ok": True,
            "verdict": "SERVED_VERIFIED_FASTER",
            "accepted_optimization": True,
            "metric": "tokens_per_second",
            "aggregate_uncertainty": {"confirm": {"median": 1.12, "lower": 1.08, "upper": 1.16}},
            "stages": {
                "confirm": [{
                    "id": "decode_128",
                    "eligible": True,
                    "verified_gain": True,
                    "memory_ratio": 1.00,
                    "uncertainty": {"median": 1.12, "lower": 1.08, "upper": 1.16},
                    "summaries": {
                        "comparison": {
                            "median": [100.0, 112.0],
                            "work_identity": ["hash1", "stop", 512, 128, 0],
                        }
                    },
                    "phases": {
                        "comparison": [
                            {"arm": 0, "sample": {
                                "tokens_per_second": 99.0, "prefill_tok_per_sec": 800.0,
                                "decode_tok_per_sec": 100.0, "ttft_ms": 50.0,
                                "responses": [{"output_sha256": "abc"}],
                            }},
                            {"arm": 0, "sample": {
                                "tokens_per_second": 101.0, "prefill_tok_per_sec": 820.0,
                                "decode_tok_per_sec": 102.0, "ttft_ms": 48.0,
                                "responses": [{"output_sha256": "abc"}],
                            }},
                            {"arm": 1, "sample": {
                                "tokens_per_second": 111.0, "prefill_tok_per_sec": 890.0,
                                "decode_tok_per_sec": 112.0, "ttft_ms": 44.0,
                                "responses": [{"output_sha256": "abc"}],
                            }},
                            {"arm": 1, "sample": {
                                "tokens_per_second": 113.0, "prefill_tok_per_sec": 910.0,
                                "decode_tok_per_sec": 114.0, "ttft_ms": 42.0,
                                "responses": [{"output_sha256": "abc"}],
                            }},
                        ]
                    },
                }]
            },
        }))
        arm0 = served_dir / "servers" / "arm-0"
        arm0.mkdir(parents=True)
        (arm0 / "stderr.log").write_text(
            "mlx-serve starting on Metal GPU Apple M4\n"
            "Model: /Users/alice/models/qwen api_key=mysecret123 Bearer tok_xyz sk-live999 gho_token42\n"
            "RANDOM DEBUG LINE SHOULD BE DROPPED\n"
            "[wired] limit=48GB pld=on\n"
            "<- 200 OK 112 tok/s\n"
        )
        sample_dir = served_dir / "confirm" / "decode_128" / "comparison" / "0-0"
        sample_dir.mkdir(parents=True)
        (sample_dir / "stdout.log").write_text("Prefill chunk 512 tokens\nunrelated prompt text\n")

    terminal = {
        "ok": True,
        "identity": {"source_sha256": _sha(base_bytes)},
        "verdict": "SERVED_VERIFIED_FASTER" if with_finalist else "NO_VERIFIED_GAIN",
        "selected_finalist": "r000-c00",
        "confirmed_kernel_candidate": "r000-c00" if with_finalist else None,
        "accepted_engine_improvement": bool(with_finalist and with_served),
    }
    (engine_root / "optimization.json").write_text(json.dumps(terminal))


class PRDossierExportTests(unittest.TestCase):
    def test_single_engine_overlay_diff_air_served_and_log_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eng = base / "mlx-serve"
            out = base / "dossier-out"
            _make_engine_dir(eng, with_finalist=True, use_overlay=True, with_after_air=True, with_served=True)

            dossier = export_pr_dossier(eng, out)
            self.assertEqual(dossier["kind"], "engine")
            self.assertTrue(dossier["has_patch"])
            self.assertEqual(dossier["finalist_id"], "r000-c00")
            self.assertEqual(dossier["target_relpath"], "mlx/backend/metal/kernels/quantized.h")

            # Permissions
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o700)
            for fname in ("candidate.patch", "pr-summary.md", "dossier.json"):
                self.assertEqual(stat.S_IMODE(os.stat(out / fname).st_mode), 0o600)

            # Patch uses overlay_source (NOT replay_source!) with git a/ b/ headers
            patch = (out / "candidate.patch").read_text()
            self.assertIn("--- a/mlx/backend/metal/kernels/quantized.h", patch)
            self.assertIn("+++ b/mlx/backend/metal/kernels/quantized.h", patch)
            self.assertIn("-    x[0] = 1.0f;", patch)
            self.assertIn("+    x[0] = 2.0f;", patch)
            self.assertNotIn("huge JIT capture prefix", patch)

            # Artifact SHA-256 verification
            self.assertEqual(dossier["artifacts"]["candidate.patch"]["sha256"], _sha((out / "candidate.patch").read_bytes()))
            self.assertEqual(dossier["artifacts"]["pr-summary.md"]["sha256"], _sha((out / "pr-summary.md").read_bytes()))

            # Verified Before & After AIR
            self.assertIsNotNone(dossier["air"]["before"])
            self.assertIsNotNone(dossier["air"]["after"])
            self.assertIn("Live registers: 32", dossier["air"]["after"]["lines"])

            # Served metrics & secondary metrics
            case = dossier["served"]["cases"][0]
            self.assertEqual(case["median"], [100.0, 112.0])
            self.assertEqual(case["min"], [99.0, 111.0])
            self.assertEqual(case["output_mismatches"], 0)
            self.assertIn("prefill_tok_per_sec", case["secondary_metrics"])
            self.assertIn("decode_tok_per_sec", case["secondary_metrics"])
            self.assertIn("ttft_ms", case["secondary_metrics"])

            # Served logs allowlist & redaction; proposer logs excluded!
            summary_md = (out / "pr-summary.md").read_text()
            self.assertIn("mlx-serve starting on Metal GPU Apple M4", summary_md)
            self.assertIn("/Users/[REDACTED]/models/qwen", summary_md)
            self.assertIn("Prefill chunk 512 tokens", summary_md)
            for forbidden in ("alice", "mysecret123", "tok_xyz", "sk-live999", "gho_token42",
                              "PROPOSER_SECRET_LINE", "sk-proposer123", "RANDOM DEBUG LINE", "unrelated prompt"):
                self.assertNotIn(forbidden, summary_md)
                self.assertNotIn(forbidden, json.dumps(dossier))

    def test_omits_patch_when_no_verified_finalist_and_omits_unverified_after_air(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eng = base / "no-win"
            out = base / "out-no-win"
            _make_engine_dir(eng, with_finalist=False, with_after_air=False, with_served=False)
            dossier = export_pr_dossier(eng, out, target_relpath="kernels/a.metal")
            self.assertFalse(dossier["has_patch"])
            self.assertIsNone(dossier["finalist_id"])
            self.assertFalse((out / "candidate.patch").exists())
            self.assertNotIn("candidate.patch", dossier["artifacts"])
            self.assertIsNotNone(dossier["air"]["before"])
            self.assertIsNone(dossier["air"]["after"])

            # Even with a finalist, an air-evidence.json with a non-matching SHA is NOT labeled After AIR
            eng2 = base / "win-no-after-air"
            out2 = base / "out-win2"
            _make_engine_dir(eng2, with_finalist=True, with_after_air=False, with_served=False)
            r1 = eng2 / "round-001"
            r1.mkdir()
            (r1 / "air-evidence.json").write_text(json.dumps({
                "sha256": "0" * 64, "ok": True, "lines": ["Live registers: 1"]
            }))
            dossier2 = export_pr_dossier(eng2, out2)
            self.assertTrue(dossier2["has_patch"])
            self.assertIsNone(dossier2["air"]["after"])

    def test_exported_errors_and_hypothesis_are_redacted(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eng = base / "failed"
            _make_engine_dir(eng, with_served=False)
            leak = "engine recipe step failed (1): /Users/alice/run/step.log api_key=mysecret123"
            terminal = json.loads((eng / "optimization.json").read_text())
            terminal.update(ok=False, verdict="EVIDENCE_FAILED", errors=[leak])
            (eng / "optimization.json").write_text(json.dumps(terminal))
            receipt = json.loads((eng / "round-000.json").read_text())
            receipt["errors"] = ["reference identity drift: /home/alice/kernel.metal"]
            for attempt in receipt["attempts"]:
                attempt.update(screening_speedup=1.1, hypothesis="see /Users/alice/notes")
            (eng / "round-000.json").write_text(json.dumps(receipt))
            export_pr_dossier(eng, base / "out")
            written = "".join(path.read_text() for path in (base / "out").iterdir())
            summary = json.loads((base / "out" / "dossier.json").read_text())["summary"]
            self.assertEqual(summary["errors"],
                             ["engine recipe step failed (1): /Users/[REDACTED]/run/step.log api_key=[REDACTED]"])
            self.assertEqual(summary["rounds"][0]["errors"],
                             ["reference identity drift: /home/[REDACTED]/kernel.metal"])
            self.assertEqual(summary["rounds"][0]["best_hypothesis"], "see /Users/[REDACTED]/notes")
            self.assertNotIn("alice", written)
            self.assertNotIn("mysecret123", written)
            self.assertEqual(summarize(eng)["engines"][0]["errors"], [leak])  # The local summary keeps the path.

    def test_exported_errors_hide_common_secrets_disks_and_host_names(self):
        token = "hf_" + "a1B2" * 6
        cases = {
            "env OPENAI_API_KEY=topsecret failed": "env OPENAI_API_KEY=[REDACTED] failed",
            '{"api_key": "topsecret", "status": 401}': '{"api_key:[REDACTED], "status": 401}',
            "argv ['--api-key', 'topsecret', '--port', '80']": "argv ['--api-key [REDACTED]', '--port', '80']",
            "serve --api-key topsecret --port 80": "serve --api-key [REDACTED] --port 80",
            f"download with {token}": "download with [REDACTED]",
            "github_pat_topsecret": "[REDACTED]",
            "Authorization: Basic topsecret": "Authorization: Basic [REDACTED]",
            "GET https://alice:topsecret@example.org/x": "GET https://[REDACTED]@example.org/x",
            "missing /Volumes/Alice SSD/run/step.log": "missing /Volumes/[REDACTED]/run/step.log",
            "ssh alice@alices-mini.local: refused": "ssh [REDACTED].local: refused",
        }
        # What a reader needs stays.
        for text in ("KeyError: 'api_key'", "--api-key-env NAME", "max_tokens: 12, token_ids=3", "hf_hub_download failed",
                     "engine recipe step failed (1): ~/.local/bin/x", "http://127.0.0.1:8080/v1: 503"):
            cases[text] = text
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp) / "failed"
            _make_engine_dir(eng, with_served=False)
            terminal = json.loads((eng / "optimization.json").read_text())
            terminal.update(ok=False, verdict="EVIDENCE_FAILED", errors=list(cases))
            (eng / "optimization.json").write_text(json.dumps(terminal))
            export_pr_dossier(eng, Path(tmp) / "out")
            exported = json.loads((Path(tmp) / "out" / "dossier.json").read_text())["summary"]["errors"]
        self.assertEqual(dict(zip(cases, exported)), cases)

    def test_campaign_export_writes_per_engine_subdirs_and_top_dossier(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            camp = base / "campaign"
            camp.mkdir()
            _make_engine_dir(camp / "mlx-serve", with_finalist=True, with_served=True)
            _make_engine_dir(camp / "sushi", with_finalist=False, with_served=False)
            (camp / "result.json").write_text(json.dumps({"ok": True, "skipped_engines": []}))
            out = base / "campaign-dossier"

            top = export_pr_dossier(camp, out)
            self.assertEqual(top["kind"], "campaign")
            self.assertEqual([e["engine"] for e in top["engines"]], ["mlx-serve", "sushi"])
            self.assertTrue((out / "mlx-serve" / "candidate.patch").is_file())
            self.assertFalse((out / "sushi" / "candidate.patch").exists())
            self.assertIn("mlx-serve/candidate.patch", top["artifacts"])
            self.assertIn("sushi/pr-summary.md", top["artifacts"])
            self.assertNotIn("sushi/candidate.patch", top["artifacts"])
            self.assertEqual(
                top["artifacts"]["mlx-serve/dossier.json"]["sha256"],
                _sha((out / "mlx-serve" / "dossier.json").read_bytes()),
            )

    def test_disjoint_output_dir_and_relpath_and_symlink_escape_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eng = base / "eng"
            _make_engine_dir(eng, with_finalist=True, with_served=False)

            # Disjoint / existing output_dir checks
            existing = base / "exists"
            existing.mkdir()
            for bad_out in (existing, eng, eng / "inside", base):
                with self.subTest(bad_out=bad_out), self.assertRaises(ValueError):
                    export_pr_dossier(eng, bad_out)

            # Invalid target_relpath checks
            for bad_rel in ("", "../escape.metal", "/abs/path.metal", "a\nb.metal", "a//b.metal", "a\\b.metal"):
                with self.subTest(bad_rel=bad_rel), self.assertRaises(ValueError):
                    export_pr_dossier(eng, base / "bad-rel-out", target_relpath=bad_rel)

            # Path escape via candidate source outside root
            secret = base / "secret.metal"
            secret.write_text("SECRET_OUTSIDE")
            r0 = json.loads((eng / "round-000.json").read_text())
            r0["attempts"][0]["candidate"]["source"] = {"path": str(secret), "sha256": _sha(secret.read_bytes())}
            (eng / "round-000.json").write_text(json.dumps(r0))
            with self.assertRaisesRegex(ValueError, "escapes"):
                export_pr_dossier(eng, base / "escape-out")
            self.assertFalse((base / "escape-out").exists())

            # Symlink rejection inside root
            eng_sym = base / "eng-sym"
            _make_engine_dir(eng_sym, with_finalist=True, with_served=False)
            cand = eng_sym / "round-000" / "r000-c00.metal"
            cand.unlink()
            cand.symlink_to(secret)
            with self.assertRaisesRegex(ValueError, "symlink"):
                export_pr_dossier(eng_sym, base / "sym-out")
            self.assertFalse((base / "sym-out").exists())

            # SHA-256 mismatch rejection
            eng_sha = base / "eng-sha"
            _make_engine_dir(eng_sha, with_finalist=True, with_served=False)
            (eng_sha / "round-000" / "r000-c00.metal").write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                export_pr_dossier(eng_sha, base / "sha-out")
            self.assertFalse((base / "sha-out").exists())

            # Symlinked served log rejection
            eng_log_sym = base / "eng-log-sym"
            _make_engine_dir(eng_log_sym, with_finalist=True, with_served=True)
            served_log = eng_log_sym / "final" / "engine" / "served" / "servers" / "arm-0" / "stderr.log"
            served_log.unlink()
            served_log.symlink_to(secret)
            with self.assertRaisesRegex(ValueError, "symlink"):
                export_pr_dossier(eng_log_sym, base / "log-sym-out")
            self.assertFalse((base / "log-sym-out").exists())

    def test_log_read_capped_at_256kib(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eng = base / "big-log"
            _make_engine_dir(eng, with_finalist=True, with_served=True)
            big_log = eng / "final" / "engine" / "served" / "servers" / "arm-0" / "stderr.log"
            # Put an allowlisted line AFTER 256 KiB; it must not be read!
            big_log.write_text("mlx-serve early\n" + ("x" * (260 * 1024)) + "\nmlx-serve LATE_TAIL_MARKER\n")
            out = base / "out-big"
            dossier = export_pr_dossier(eng, out)
            rendered = (out / "pr-summary.md").read_text()
            self.assertIn("mlx-serve early", rendered)
            self.assertNotIn("LATE_TAIL_MARKER", rendered)
            self.assertNotIn("LATE_TAIL_MARKER", json.dumps(dossier))

    def test_real_engine_benchmark_legacy_served_receipt_speedup_min_and_secondary(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eng = base / "mlx-real-served"
            _make_engine_dir(eng, with_finalist=True, with_served=False)
            served_dir = eng / "final" / "engine" / "served"
            served_dir.mkdir(parents=True)
            # Real engine_benchmark served/manifest.json + legacy served/result.json (no top-level "metric")
            (served_dir / "manifest.json").write_text(json.dumps({
                "version": 1,
                "metric": "tokens_per_second",
            }))
            (served_dir / "result.json").write_text(json.dumps({
                "ok": True,
                "verdict": "SERVED_VERIFIED_FASTER",
                "accepted_optimization": True,
                "aggregate_uncertainty": {"confirm": {"estimate": 1.25, "lower": 1.18, "upper": 1.32}},
                "stages": {
                    "confirm": [
                        {
                            "id": "decode_128",
                            "eligible": True,
                            "verified_gain": True,
                            "memory_ratio": 1.0,
                            "uncertainty": {"estimate": 1.25, "lower": 1.18, "upper": 1.32},
                            "summaries": {
                                "comparison": {
                                    "median": [100.0, 125.0],
                                    "min": [98.0, 122.0],
                                    "work_identity": ["h1", "stop", 512, 128, 0],
                                    "secondary_metrics": {
                                        "tokens_per_second": {"median": [100.0, 125.0], "min": [98.0, 122.0]},
                                        "prefill_tok_per_sec": {"median": [800.0, 1000.0], "min": [790.0, 990.0]},
                                        "ttft_ms": {"median": [50.0, 40.0], "min": [48.0, 38.0]},
                                    },
                                }
                            },
                            "phases": {"comparison": []},
                        },
                        {
                            "id": "decode_fallback",
                            "eligible": True,
                            "verified_gain": True,
                            "memory_ratio": 1.0,
                            "summaries": {
                                "comparison": {
                                    "median": [100.0, 125.0],
                                    "min": [97.0, 121.0],
                                    "work_identity": ["h2", "stop", 512, 128, 0],
                                }
                            },
                            "phases": {"comparison": []},
                        },
                    ]
                },
            }))
            terminal = json.loads((eng / "optimization.json").read_text())
            terminal["accepted_engine_improvement"] = True
            (eng / "optimization.json").write_text(json.dumps(terminal))

            out = base / "out-real-served"
            dossier = export_pr_dossier(eng, out)
            self.assertEqual(dossier["served"]["metric"], "tokens_per_second")
            c0, c1 = dossier["served"]["cases"]
            self.assertAlmostEqual(c0["speedup"], 1.25)
            self.assertAlmostEqual(c1["speedup"], 1.25)
            self.assertEqual(c0["min"], [98.0, 122.0])
            self.assertEqual(c1["min"], [97.0, 121.0])
            self.assertAlmostEqual(c0["secondary_metrics"]["tokens_per_second"]["speedup"], 1.25)
            self.assertAlmostEqual(c0["secondary_metrics"]["prefill_tok_per_sec"]["speedup"], 1.25)
            self.assertAlmostEqual(c0["secondary_metrics"]["ttft_ms"]["speedup"], 1.25)

            summary_md = (out / "pr-summary.md").read_text()
            self.assertIn("1.250x", summary_md)
            self.assertNotIn("0.800x", summary_md)
            self.assertNotIn("n/ax", summary_md)
            self.assertIn("100.000 (98.000)", summary_md)
            self.assertIn("125.000 (122.000)", summary_md)

    def test_served_regression_and_inconclusive_do_not_export_patch_and_missing_finalist_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for verdict in ("SERVED_REGRESSION", "SERVED_INCONCLUSIVE"):
                with self.subTest(verdict=verdict):
                    eng = base / f"eng-{verdict}"
                    _make_engine_dir(eng, with_finalist=True, with_served=True)
                    served_path = eng / "final" / "engine" / "served" / "result.json"
                    served = json.loads(served_path.read_text())
                    served["verdict"] = verdict
                    served["accepted_optimization"] = False
                    served_path.write_text(json.dumps(served))
                    term_path = eng / "optimization.json"
                    term = json.loads(term_path.read_text())
                    term["verdict"] = verdict
                    term["accepted_engine_improvement"] = False
                    term["engine"] = {"accepted_engine_improvement": False, "verdict": verdict}
                    term_path.write_text(json.dumps(term))
                    out = base / f"out-{verdict}"
                    dossier = export_pr_dossier(eng, out)
                    self.assertFalse(dossier["has_patch"])
                    self.assertIsNone(dossier["finalist_id"])
                    self.assertFalse((out / "candidate.patch").exists())
                    self.assertNotIn("candidate.patch", dossier["artifacts"])

            # Verified finalist missing from round_receipts must fail closed
            eng_missing = base / "eng-missing-finalist"
            _make_engine_dir(eng_missing, with_finalist=True, with_served=False)
            term_path = eng_missing / "optimization.json"
            term = json.loads(term_path.read_text())
            term["verdict"] = "HELD_OUT_REPLAY_CONFIRMED"
            term["confirmed_kernel_candidate"] = "r999-c99"
            term_path.write_text(json.dumps(term))
            with self.assertRaisesRegex(ValueError, "not found in round receipts"):
                export_pr_dossier(eng_missing, base / "out-missing")
            self.assertFalse((base / "out-missing").exists())

    def test_diff_without_trailing_newline_emits_no_newline_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eng = base / "eng-no-nl"
            _make_engine_dir(eng, with_finalist=True, with_served=False)
            base_src = b"kernel void f(device float* x) {\n    x[0] = 1.0f;\n}"
            cand_src = b"kernel void f(device float* x) {\n    x[0] = 2.0f;\n}"
            (eng / "baseline.metal").write_bytes(base_src)
            cand_path = eng / "round-000" / "r000-c00.metal"
            cand_path.write_bytes(cand_src)
            r0_path = eng / "round-000.json"
            r0 = json.loads(r0_path.read_text())
            r0["attempts"][0]["source_sha256"] = _sha(cand_src)
            r0["attempts"][0]["candidate"]["source"]["sha256"] = _sha(cand_src)
            r0_path.write_text(json.dumps(r0))
            term_path = eng / "optimization.json"
            term = json.loads(term_path.read_text())
            term["identity"]["source_sha256"] = _sha(base_src)
            term["verdict"] = "HELD_OUT_REPLAY_CONFIRMED"
            term_path.write_text(json.dumps(term))

            out = base / "out-no-nl"
            export_pr_dossier(eng, out)
            patch = (out / "candidate.patch").read_text()
            self.assertIn("\\ No newline at end of file\n", patch)
            # Ensure no two diff lines are glued together on the same line
            self.assertNotIn("}+", patch)
            self.assertNotIn("}-", patch)

    def test_symlink_aliased_root_path_and_campaign_symlink_rejection_and_quoted_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eng = base / "real-eng"
            _make_engine_dir(eng, with_finalist=True, with_served=True)
            # Simulate macOS /var vs /private/var symlink alias in recorded receipt path
            alias_root = base / "alias-eng"
            alias_root.symlink_to(eng.resolve())
            r0_path = eng / "round-000.json"
            r0 = json.loads(r0_path.read_text())
            r0["attempts"][0]["candidate"]["source"]["path"] = str(alias_root / "round-000" / "r000-c00.metal")
            r0_path.write_text(json.dumps(r0))
            # Put quoted secrets in served log
            log_path = eng / "final" / "engine" / "served" / "servers" / "arm-0" / "stderr.log"
            log_path.write_text(
                'mlx-serve api_key="mysecret123" access_token=\'tok secret 456\'\n'
            )

            out = base / "out-alias"
            dossier = export_pr_dossier(eng.resolve(), out)
            self.assertTrue(dossier["has_patch"])
            rendered = (out / "pr-summary.md").read_text()
            self.assertIn("api_key=[REDACTED]", rendered)
            self.assertIn("access_token=[REDACTED]", rendered)
            self.assertNotIn("mysecret123", rendered)
            self.assertNotIn("tok secret 456", rendered)

            # Campaign root with a non-hidden symlink child must fail closed
            camp = base / "camp-sym"
            camp.mkdir()
            _make_engine_dir(camp / "mlx-serve", with_finalist=True, with_served=False)
            (camp / "result.json").write_text(json.dumps({"ok": True, "skipped_engines": []}))
            (camp / "evil-link").symlink_to(eng.resolve())
            with self.assertRaisesRegex(ValueError, "symlink"):
                export_pr_dossier(camp, base / "out-camp-sym")
            self.assertFalse((base / "out-camp-sym").exists())

if __name__ == "__main__":
    unittest.main()
