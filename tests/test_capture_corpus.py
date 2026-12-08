"""Corpus orchestration and evidence checks, without Metal or engine processes."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import capture_corpus


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _bundle(root, initial=1, steps=1, checkpoints=False):
    root.mkdir()

    def artifact(name, data):
        path = root / name
        path.write_bytes(data)
        return {"path": name, "size_bytes": len(data), "sha256": _ref(path)["sha256"]}

    before = artifact("initial.bin", initial.to_bytes(4, "little"))
    after = artifact("expected.bin", (initial + 1).to_bytes(4, "little"))
    source = artifact("source.metal", b"kernel void fixture() {}")
    dispatch = {"pipeline": "pso", "kind": "threads", "grid": [1, 1, 1], "threads": [1, 1, 1],
                "bindings": [{"index": 0, "buffer": "buffer", "offset": 0}], "threadgroup_memory": []}
    capture = {"version": 1, "kind": "metal_dispatch_capture", "complete": True, "backend": "mlx",
               "device": {"name": "fixture", "registry_id": 1},
               "scope": {"dispatches": steps, "instrumented": True, "scheduling": "serialized_single_encoder"},
               "libraries": [{"id": "library", "kind": "source", "artifact": source,
                              "language_version": 262145, "math_mode": "safe"}],
               "pipelines": [{"id": "pso", "library": "library", "function": "fixture", "constants": []}],
               "buffers": [{"id": "buffer", "size_bytes": 4, "initial": before, "expected": after}],
               "steps": [copy.deepcopy(dispatch) for _ in range(steps)],
               "limitations": ["Synthetic orchestration fixture, not model execution."]}
    if checkpoints:
        capture["scope"]["oracle"] = "per-step-known-allocations"
        capture["checkpoints"] = [
            {"step": index, "buffers": [{"buffer": "buffer", "expected": after if index == steps - 1 else before}]}
            for index in range(steps)]
    return _write_json(root / "capture.json", capture)


class CaptureCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.candidate = self.root / "candidate.metal"
        self.candidate.write_text("kernel void fixture() {}")

    def case(self, name, **kwargs):
        bundle = _bundle(self.root / name, **kwargs)
        return {"id": name, "capture": _ref(bundle),
                "candidate": {"kind": "source", "pipeline": "pso", **_ref(self.candidate)}}

    def run_cases(self, cases, **options):
        manifest = _write_json(self.root / "corpus-input.json", {"version": 1, "cases": cases, **options})
        return capture_corpus.run_corpus(manifest, self.root / "results")

    @staticmethod
    def correct(*args, **kwargs):
        return {"ok": True, "correctness_eligible": True, "accepted_optimization": False}

    def test_bad_candidate_one_case_rejects_corpus_and_retains_later_cases(self):
        cases = [self.case("first"), self.case("bad", initial=2), self.case("last", initial=3)]

        def replay(bundle, **kwargs):
            failed = "case-0001" in str(bundle) and "candidate_source" in kwargs
            return {"ok": not failed, "correctness_eligible": not failed}

        with patch.object(capture_corpus, "replay_capture", side_effect=replay) as runner:
            report = self.run_cases(cases)
        self.assertFalse(report["ok"])
        self.assertEqual([row["ok"] for row in report["cases"]], [True, False, True])
        self.assertEqual(runner.call_count, 6)
        self.assertTrue((self.root / "results/case-0001/candidate-replay.json").is_file())
        self.assertTrue((self.root / "results/case-0002/baseline-replay.json").is_file())

    def test_final_window_cannot_mask_missing_intermediate_oracle(self):
        case = self.case("masked", steps=2)
        with patch.object(capture_corpus, "replay_capture") as runner:
            report = self.run_cases([case], correctness_mode="per-kernel")
        self.assertFalse(report["ok"])
        self.assertIn("intermediate checkpoint", report["cases"][0]["errors"][0])
        runner.assert_not_called()

    def test_intermediate_mismatch_rejects_even_when_final_output_matches(self):
        case = self.case("checkpointed", steps=2, checkpoints=True)

        def replay(bundle, **kwargs):
            if "candidate_source" in kwargs:
                return {"ok": False, "correctness_eligible": False, "final_mismatches": 0,
                        "steps": [{"step": 0, "ok": False, "mismatch_count": 1}]}
            return self.correct()

        with patch.object(capture_corpus, "replay_capture", side_effect=replay):
            report = self.run_cases([case], correctness_mode="per-kernel")
        self.assertFalse(report["ok"])
        self.assertEqual(report["cases"][0]["candidate_replay"]["final_mismatches"], 0)

    def test_duplicate_inputs_and_labels_do_not_create_breadth_or_performance(self):
        cases = [self.case("one"), self.case("two")]
        cases[0]["metadata"] = {"context_length": 100, "cache_policy": "cold"}
        cases[1]["metadata"] = {"context_length": 200, "cache_policy": "warm"}
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct) as runner:
            report = self.run_cases(cases)
        self.assertTrue(report["ok"])
        self.assertEqual(report["breadth"]["distinct_inputs"], 1)
        self.assertEqual(report["breadth"]["distinct_workload_configs"], 1)
        self.assertEqual(report["breadth"]["repeated_input_workload_pairs"], 1)
        self.assertFalse(report["performance_eligible"])
        self.assertFalse(report["accepted_optimization"])
        self.assertTrue(all(call.kwargs["repeats"] == 1 for call in runner.call_args_list))
        self.assertEqual(report["cases"][0]["metadata"]["context_length"]["attribution"], "caller-attested")

    def test_stale_capture_identity_and_changed_artifact_reject(self):
        cases = [self.case("stale"), self.case("tampered")]
        cases[0]["capture"]["sha256"] = "0" * 64
        (self.root / "tampered/initial.bin").write_bytes(b"bad!")
        with patch.object(capture_corpus, "replay_capture") as runner:
            report = self.run_cases(cases)
        self.assertFalse(report["ok"])
        self.assertIn("stale artifact identity", report["cases"][0]["errors"][0])
        self.assertIn("artifact changed", report["cases"][1]["errors"][0])
        runner.assert_not_called()

    def test_stale_candidate_identity_rejects(self):
        case = self.case("case")
        self.candidate.write_text("changed candidate")
        with patch.object(capture_corpus, "replay_capture") as runner:
            report = self.run_cases([case])
        self.assertFalse(report["ok"])
        runner.assert_not_called()

    def test_duplicate_ids_and_missing_required_case_fail_without_skipping_rows(self):
        cases = [self.case("one"), self.case("two")]
        cases[1]["id"] = "one"
        with patch.object(capture_corpus, "replay_capture") as runner:
            report = self.run_cases(cases, required_case_ids=["one", "missing"])
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["cases"]), 2)
        self.assertTrue(all("duplicate case id" in row["errors"][0] for row in report["cases"]))
        self.assertIn("missing required cases", report["errors"][0])
        runner.assert_not_called()

    def test_nonfinite_replay_rejects_but_retains_both_arm_errors(self):
        with patch.object(capture_corpus, "replay_capture", return_value={"ok": True, "elapsed": float("nan")}):
            report = self.run_cases([self.case("case")])
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["cases"][0]["errors"]), 2)
        self.assertTrue(all("nonfinite" in error for error in report["cases"][0]["errors"]))

    def test_empty_cases_and_nonfinite_manifest_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "nonempty cases"):
            self.run_cases([])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.run_cases([self.case("case")], budgets={"max_seconds": float("inf")})

    def test_metadata_assertion_must_match_actual_evidence(self):
        case = self.case("case")
        case["metadata"] = {"shape": {"value": [2, 1, 1],
                                     "evidence": {"source": "capture", "pointer": "/steps/0/grid"}}}
        with patch.object(capture_corpus, "replay_capture") as runner:
            report = self.run_cases([case])
        self.assertFalse(report["ok"])
        self.assertIn("disagrees with retained evidence", report["cases"][0]["errors"][0])
        runner.assert_not_called()

    def test_engine_verified_request_does_not_verify_unbound_labels(self):
        case = self.case("case")
        path = Path(case["capture"]["path"])
        capture = json.loads(path.read_text())
        capture["scope"]["request"] = {"id": "request", "attribution": "verified", "context_length": 17}
        _write_json(path, capture)
        case["capture"] = _ref(path)
        case["metadata"] = {"context_length": {"value": 17, "evidence": {
            "source": "capture", "pointer": "/scope/request/context_length"}}, "cache_policy": "warm"}
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases([case])
        metadata = report["cases"][0]["metadata"]
        self.assertEqual(metadata["context_length"]["attribution"], "engine-verified-request")
        self.assertEqual(metadata["cache_policy"]["attribution"], "caller-attested")
        self.assertEqual(metadata["speculation"]["attribution"], "unknown")

    def test_evidence_is_private_and_survives_original_removal(self):
        case = self.case("case")
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases([case])
        self.assertTrue(report["ok"])
        output = self.root / "results"
        for path in [output, *output.rglob("*")]:
            self.assertEqual(path.stat().st_mode & 0o077, 0)
        (self.root / "case/initial.bin").unlink()
        retained = output / report["cases"][0]["capture"]["path"]
        self.assertEqual(capture_corpus.validate_capture(retained)["buffers"][0]["size_bytes"], 4)

    def test_mutation_between_replays_cannot_accept_candidate(self):
        case = self.case("case")

        def replay(bundle, **kwargs):
            self.candidate.write_text("mutated")
            return self.correct()

        with patch.object(capture_corpus, "replay_capture", side_effect=replay) as runner:
            report = self.run_cases([case])
        self.assertFalse(report["ok"])
        self.assertEqual(runner.call_count, 1)
        self.assertTrue(any("changed" in error for error in report["cases"][0]["errors"]))

    def test_exhausted_replay_budget_retains_every_failed_case(self):
        cases = [self.case("one"), self.case("two")]
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases(cases, budgets={"max_replays": 2})
        self.assertFalse(report["ok"])
        self.assertTrue(report["cases"][0]["ok"])
        self.assertIn("replay budget", report["cases"][1]["errors"][0])

    def test_fresh_per_kernel_capture_requires_checkpoint_request(self):
        case = self.case("case")
        del case["capture"]
        engine = _write_json(self.root / "engine.json", {"capture": {"dispatches": 2}})
        case["capture_engine"] = _ref(engine)
        with patch.object(capture_corpus, "capture_engine") as engine_runner:
            report = self.run_cases([case], correctness_mode="per-kernel")
        self.assertFalse(report["ok"])
        self.assertIn("request checkpoints", report["cases"][0]["errors"][0])
        engine_runner.assert_not_called()

    def test_fresh_engine_capture_uses_actual_bundle(self):
        case = self.case("case")
        del case["capture"]
        engine = _write_json(self.root / "engine.json", {"capture": {"checkpoints": True}})
        case["capture_engine"] = _ref(engine)

        def engine_capture(manifest, output):
            output.mkdir(mode=0o700)
            path = _bundle(output / "capture", steps=2, checkpoints=True)
            return {"ok": True, "bundle": str(path)}

        with patch.object(capture_corpus, "capture_engine", side_effect=engine_capture) as engine_runner, \
                patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases([case], correctness_mode="per-kernel")
        self.assertTrue(report["ok"])
        self.assertEqual(engine_runner.call_args.args[0], engine)
        self.assertTrue((self.root / "results/case-0000/engine-manifest.json").is_file())

    def _prepared_case(self, *, tool_alias=False, tool_payload=None):
        case = self.case("case")
        blob = self.root / "fixture-input"
        blob.write_bytes(b"synthetic provenance input; no compiler execution")
        record = {**_ref(blob), "bytes": blob.stat().st_size}

        def sealed(path, document):
            canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            _write_json(path, {**document, "seal_sha256": hashlib.sha256(canonical).hexdigest()})
            return {**_ref(path), "bytes": path.stat().st_size}

        linker = record
        if tool_alias:
            target = self.root / "air-lld"
            target.write_bytes(tool_payload if tool_payload is not None else
                               b"synthetic linker input; no compiler execution")
            alias = self.root / "metallib"
            alias.symlink_to(target.name)
            linker = {**_ref(alias), "bytes": target.stat().st_size}

        compilation = sealed(self.root / "compilation.json", {
            "version": 1, "kind": "metal-compilation", "compiler": record, "linker": linker,
            "sdk": {"path": str(self.root), "settings": record},
            "captured_library": record, "baseline": record,
            "files": {"fixture.metal": record}, "library_inputs": [], "system_dependencies": [],
            "source": "fixture.metal", "compile_flags": [], "link_flags": [],
            "environment": {}, "compile_mode": "air", "unit_index": 0,
            "entrypoint": "fixture", "constants": []})
        proof = sealed(self.root / "proof.json", {
            "version": 1, "kind": "metal-candidate", "compilation_manifest": compilation,
            "baseline_sha256": record["sha256"], "baseline_rebuild": record,
            "candidate_source": record, "artifact": record, "entrypoint": "fixture", "constants": []})
        receipt = _write_json(self.root / "candidate.json", {
            "library_kind": "metallib", "artifact": str(blob), "sha256": record["sha256"],
            "metadata": {"provenance_manifest": proof["path"], "provenance_sha256": proof["sha256"],
                         "baseline_sha256": record["sha256"], "entrypoint": "fixture", "constants": []}})
        case["candidate"] = {"kind": "manifest", "pipeline": "pso", **_ref(receipt)}
        return case, receipt, proof, compilation, blob

    def test_prepared_candidate_preserves_sealed_receipts_and_archives_inputs(self):
        case, receipt, proof, compilation, blob = self._prepared_case()
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct) as runner:
            report = self.run_cases([case])
        self.assertTrue(report["ok"], report)
        archive = self.root / "results/case-0000/candidate"
        self.assertEqual((archive / "receipt.json").read_bytes(), receipt.read_bytes())
        index = json.loads((archive / "archive-index.json").read_text())
        self.assertEqual({entry["original"] for entry in index},
                         {str(receipt), proof["path"], compilation["path"], str(blob)})
        for entry in index:
            self.assertEqual(_ref(archive / entry["path"])["sha256"], entry["sha256"])
        self.assertEqual(runner.call_args.kwargs["candidate_manifest"], archive / "receipt.json")

    def test_tool_alias_archives_bytes_without_rewriting_invocation_basename(self):
        case, receipt, _, _, _ = self._prepared_case(tool_alias=True)
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases([case])
        self.assertTrue(report["ok"], report)
        archive = self.root / "results/case-0000/candidate"
        index = json.loads((archive / "archive-index.json").read_text())
        alias = self.root / "metallib"
        target = self.root / "air-lld"
        entry = next(item for item in index if item["original"] == str(alias))
        self.assertEqual(entry["tool_invocation"], {
            "path": str(alias), "resolved_path": str(target), "symlink_target": target.name})
        self.assertFalse((archive / entry["path"]).is_symlink())
        self.assertEqual((archive / entry["path"]).read_bytes(), target.read_bytes())
        self.assertEqual((archive / "receipt.json").read_bytes(), receipt.read_bytes())

    def test_retargeted_tool_alias_fails_even_with_identical_target_bytes(self):
        case, _, _, _, _ = self._prepared_case(tool_alias=True)
        alias = self.root / "metallib"
        replacement = self.root / "other-air-lld"
        replacement.write_bytes((self.root / "air-lld").read_bytes())

        def replay(*args, **kwargs):
            alias.unlink()
            alias.symlink_to(replacement.name)
            return self.correct()

        with patch.object(capture_corpus, "replay_capture", side_effect=replay) as runner:
            report = self.run_cases([case])
        self.assertFalse(report["ok"], report)
        self.assertEqual(runner.call_count, 1)
        self.assertTrue(any("tool invocation alias changed" in error
                            for error in report["cases"][0]["errors"]))

    def test_capture_manifest_symlinks_remain_rejected(self):
        case = self.case("case")
        alias = self.root / "capture-alias.json"
        alias.symlink_to(Path(case["capture"]["path"]))
        case["capture"] = _ref(alias)
        with patch.object(capture_corpus, "replay_capture") as runner:
            report = self.run_cases([case])
        self.assertFalse(report["ok"], report)
        self.assertIn("symlinks are unsupported", report["cases"][0]["errors"][0])
        runner.assert_not_called()

    def test_speculative_work_requires_actual_request_counters(self):
        case = self.case("case")
        path = Path(case["capture"]["path"])
        capture = json.loads(path.read_text())
        capture["scope"]["request"] = {
            "id": "request", "attribution": "verified",
            "speculation": {"draft_tokens": 7, "accepted_tokens": 4, "rejected_tokens": 3}}
        _write_json(path, capture)
        case["capture"] = _ref(path)
        case["metadata"] = {"speculation": {"draft_tokens": 100, "output_tokens": 200}}
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases([case])
        work = report["cases"][0]["speculation_work"]["values"]
        self.assertEqual(work, {"draft_tokens": 7, "accepted_tokens": 4, "rejected_tokens": 3})
        self.assertNotIn("output_tokens", work)

    def test_deadline_reserves_native_timeout_without_launching_replay(self):
        case = self.case("case")
        with patch.object(capture_corpus, "replay_capture") as runner:
            report = self.run_cases([case], budgets={"max_seconds": 1})
        self.assertFalse(report["ok"])
        self.assertTrue(all("time budget" in error for error in report["cases"][0]["errors"]))
        runner.assert_not_called()

    def test_rewritten_retained_manifest_cannot_change_oracle_between_arms(self):
        case = self.case("case")

        def replay(bundle, **kwargs):
            document = json.loads(bundle.read_text())
            document["limitations"].append("changed after baseline")
            _write_json(bundle, document)
            return self.correct()

        with patch.object(capture_corpus, "replay_capture", side_effect=replay) as runner:
            report = self.run_cases([case])
        self.assertFalse(report["ok"])
        self.assertEqual(runner.call_count, 1)
        self.assertTrue(any("artifact changed" in error for error in report["cases"][0]["errors"]))

    def test_malformed_compilation_collection_retains_failure_and_later_case(self):
        bad = self.case("malformed")
        good = self.case("later")
        compilation = _write_json(self.root / "invalid-compilation.json", {"files": []})
        proof = _write_json(self.root / "invalid-proof.json", {"compilation_manifest": _ref(compilation)})
        receipt = _write_json(self.root / "invalid-candidate.json", {
            "metadata": {"provenance_manifest": str(proof), "provenance_sha256": _ref(proof)["sha256"]}})
        bad["candidate"] = {"kind": "manifest", "pipeline": "pso", **_ref(receipt)}
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct) as runner:
            report = self.run_cases([bad, good])
        self.assertFalse(report["ok"])
        self.assertIn("compilation files", report["cases"][0]["errors"][0])
        self.assertTrue(report["cases"][1]["ok"], report)
        self.assertEqual(runner.call_count, 2)
        retained = json.loads((self.root / "results/corpus.json").read_text())
        self.assertEqual([row["id"] for row in retained["cases"]], ["malformed", "later"])

    def test_exact_input_budget_reserves_failure_report_and_never_accepts(self):
        self.candidate.write_text("/*" + "x" * 8192 + "*/ kernel void fixture() {}")
        case = self.case("case")
        manifest_path = self.root / "corpus-input.json"
        inputs = self.candidate.stat().st_size + sum(path.stat().st_size for path in
                                                   (self.root / "case").iterdir())
        manifest = {"version": 1, "cases": [case], "budgets": {"max_bytes": inputs}}
        while True:
            _write_json(manifest_path, manifest)
            budget = inputs + manifest_path.stat().st_size
            if budget == manifest["budgets"]["max_bytes"]:
                break
            manifest["budgets"]["max_bytes"] = budget
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = capture_corpus.run_corpus(manifest_path, self.root / "results")
        self.assertFalse(report["ok"], report)
        self.assertFalse(report["correctness_eligible"])
        retained = json.loads((self.root / "results/corpus.json").read_text())
        self.assertEqual(len(retained["cases"]), 1)
        actual = sum(path.stat().st_size for path in (self.root / "results").rglob("*") if path.is_file())
        self.assertLessEqual(actual, budget)
        self.assertEqual(report["retained_bytes"], actual)

    def test_oversized_generated_replays_fail_within_total_evidence_budget(self):
        case = self.case("case")
        replay = {**self.correct(), "diagnostic": "x" * 65536}
        with patch.object(capture_corpus, "replay_capture", return_value=replay):
            report = self.run_cases([case], budgets={"max_bytes": 32768})
        self.assertFalse(report["ok"], report)
        self.assertTrue(all("byte budget" in error for error in report["cases"][0]["errors"]))
        actual = sum(path.stat().st_size for path in (self.root / "results").rglob("*") if path.is_file())
        self.assertEqual(report["retained_bytes"], actual)
        self.assertLessEqual(actual, 32768)

    def test_successful_budget_includes_generated_and_terminal_reports(self):
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases([self.case("case")])
        self.assertTrue(report["ok"], report)
        actual = sum(path.stat().st_size for path in (self.root / "results").rglob("*") if path.is_file())
        self.assertEqual(report["retained_bytes"], actual)

    def test_detailed_final_report_cannot_consume_reserved_failure_space(self):
        replay = {**self.correct(), "diagnostic": "x" * 6000}
        with patch.object(capture_corpus, "replay_capture", return_value=replay):
            report = self.run_cases([self.case("case")], budgets={"max_bytes": 32768})
        self.assertFalse(report["ok"], report)
        self.assertTrue(report["detail_budget_exhausted"])
        self.assertEqual([row["id"] for row in report["cases"]], ["case"])
        actual = sum(path.stat().st_size for path in (self.root / "results").rglob("*") if path.is_file())
        self.assertEqual(report["retained_bytes"], actual)
        self.assertLessEqual(actual, 32768)

    def _slow_report(self, filename):
        case = self.case("case")
        clock = [0]
        original_chmod = Path.chmod

        def delayed_chmod(path, *args, **kwargs):
            result = original_chmod(path, *args, **kwargs)
            if path.name == filename:
                clock[0] = 601
            return result

        with patch.object(capture_corpus.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(Path, "chmod", delayed_chmod), \
                patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases([case])
        retained = json.loads((self.root / "results/corpus.json").read_text())
        self.assertFalse(report["ok"], report)
        self.assertFalse(retained["ok"], retained)
        self.assertFalse(retained["correctness_eligible"])
        actual = sum(path.stat().st_size for path in (self.root / "results").rglob("*") if path.is_file())
        self.assertEqual(report["retained_bytes"], actual)
        return report

    def test_case_report_write_crossing_deadline_cannot_accept(self):
        report = self._slow_report("case.json")
        self.assertFalse(report["cases"][0]["ok"])
        self.assertTrue(any("time budget" in error for error in report["cases"][0]["errors"]))

    def test_terminal_report_write_crossing_deadline_cannot_accept(self):
        report = self._slow_report("corpus.json")
        self.assertTrue(any("time budget" in error for error in report["errors"]))

    def test_repeated_candidate_reuses_one_archive_with_per_case_pipeline(self):
        first, _, _, _, _ = self._prepared_case(tool_alias=True, tool_payload=b"x" * (128 * 1024))
        second = self.case("later")
        second["candidate"] = dict(first["candidate"], pipeline="other")
        path = Path(second["capture"]["path"])
        document = json.loads(path.read_text())
        document["pipelines"][0]["id"] = "other"
        document["steps"][0]["pipeline"] = "other"
        _write_json(path, document)
        second["capture"] = _ref(path)
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct) as runner:
            report = self.run_cases([first, second], budgets={"max_bytes": 192 * 1024})
        self.assertTrue(report["ok"], report)
        self.assertEqual(runner.call_count, 4)
        self.assertEqual(report["cases"][0]["candidate"]["path"], report["cases"][1]["candidate"]["path"])
        self.assertEqual([row["candidate"]["pipeline"] for row in report["cases"]], ["pso", "other"])
        self.assertEqual(len(list((self.root / "results").rglob("archive-index.json"))), 1)
        actual = sum(path.stat().st_size for path in (self.root / "results").rglob("*") if path.is_file())
        self.assertEqual(report["retained_bytes"], actual)
        self.assertLessEqual(actual, 192 * 1024)

    def _reused_archive_mutation(self, kind):
        first, _, _, _, blob = self._prepared_case(tool_alias=True)
        second = self.case("later")
        second["candidate"] = dict(first["candidate"])
        save = capture_corpus._Retention.save

        def mutate_after_first_case(retention, path, value, **kwargs):
            save(retention, path, value, **kwargs)
            if path.name != "case.json" or value["index"] != 0:
                return
            if kind == "original":
                blob.write_bytes(b"changed sealed artifact")
            elif kind == "snapshot":
                archive = self.root / "results/case-0000/candidate"
                index = json.loads((archive / "archive-index.json").read_text())
                entry = next(item for item in index if item["original"] == str(blob))
                (archive / entry["path"]).write_bytes(b"changed archived artifact")
            else:
                replacement = self.root / "replacement-air-lld"
                replacement.write_bytes((self.root / "air-lld").read_bytes())
                alias = self.root / "metallib"
                alias.unlink()
                alias.symlink_to(replacement.name)

        with patch.object(capture_corpus._Retention, "save", mutate_after_first_case), \
                patch.object(capture_corpus, "replay_capture", side_effect=self.correct) as runner:
            report = self.run_cases([first, second])
        self.assertFalse(report["ok"], report)
        self.assertTrue(report["cases"][0]["ok"], report)
        self.assertFalse(report["cases"][1]["ok"], report)
        self.assertEqual(runner.call_count, 2)
        self.assertTrue(any("changed" in error for error in report["cases"][1]["errors"]))

    def test_reused_archive_revalidates_original_artifacts(self):
        self._reused_archive_mutation("original")

    def test_reused_archive_revalidates_retained_snapshots(self):
        self._reused_archive_mutation("snapshot")

    def test_reused_archive_revalidates_invocation_aliases(self):
        self._reused_archive_mutation("alias")

    def test_explicit_corpus_budget_can_exceed_individual_bundle_cap(self):
        case = self.case("case")
        with patch.object(capture_corpus, "replay_capture", side_effect=self.correct):
            report = self.run_cases([case], budgets={"max_bytes": 3 * 1024 ** 3})
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["budgets"]["max_bytes"], 3 * 1024 ** 3)

    def test_corpus_budget_rejects_more_than_sixteen_gib(self):
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            self.run_cases([self.case("case")], budgets={"max_bytes": 16 * 1024 ** 3 + 1})


if __name__ == "__main__":
    unittest.main()
