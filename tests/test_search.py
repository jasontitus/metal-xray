"""Offline provenance, intervention isolation and held-out search regression tests."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from metal_xray.search import evaluate_search, rank_hypotheses, run_probe
from metal_xray.workload import analyze_workload, normalize_gpu_time


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.fingerprint = {"device": "test-gpu", "toolchain": "test-compiler-sdk",
                            "api": "test-api", "workload": "test-workload"}
        self.work = {"fixed": True, "operations": 4, "bytes": 16}
        self.hypothesis = {"id": "candidate", "family": "copy", "statement": "Removing the copy reduces GPU time"}

    def save(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        return path

    def reference(self, path, **extra):
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **extra}

    def payload(self):
        return {"source": "kernel void a() {}", "candidates": [
                    {"source": "kernel void a() {}", "function_name": "a", "grid": [4, 1, 1], "threads": [4, 1, 1]},
                    {"source": "kernel void a() { /* changed */ }", "function_name": "a", "grid": [4, 1, 1], "threads": [4, 1, 1]}],
                "work": self.work, "execution": {"idempotent": True, "reset": "before_sample"},
                "buffers": [{"binding_index": 0, "size_bytes": 16, "init": "hex_bytes", "hex": "00" * 16, "writable": False},
                            {"binding_index": 1, "size_bytes": 16, "init": "zeros", "writable": True}],
                "check_buffer_index": 1, "check_elements": 4, "check_dtype": "f32"}

    def probe(self):
        payload = self.payload()
        payload_path = self.save("payload.json", payload)
        return {"version": 1, "fingerprint": self.fingerprint, "hypothesis": self.hypothesis,
                "work": self.work, "intervention_work": self.work,
                "independent_variable": {"kind": "code", "name": "copy removal", "path": "/source",
                                         "baseline": payload["candidates"][0]["source"],
                                         "intervention": payload["candidates"][1]["source"]},
                "prediction": {"metric": "gpu_time", "direction": "decrease", "threshold": 0.1},
                "payload": self.reference(payload_path)}

    def result(self, ratio=1.25, eligible=True):
        return {"ok": True, "eligible": eligible,
                "verdict": "GPU_TIMESTAMP_VERIFIED_FASTER" if ratio > 1 else "REGRESSION",
                "gpu_speedup": ratio, "uncertainty": {"lower": ratio, "upper": ratio, "confidence": 0.95},
                "paired_ratios": [ratio] * 5,
                "measurement": {"device": {"registry_id": "test-gpu"}, "provenance": {"compiler": "test-compiler"}}}

    def telemetry(self):
        provenance = {}
        for key in ("source", "artifact", "workload"):
            path = self.root / (key + ".bin")
            path.write_bytes(key.encode())
            provenance[key] = self.reference(path)
        return {"version": 1, "fingerprint": self.fingerprint, "provenance": provenance,
                "counters": {"copy_bytes": {"value": 1024, "unit": "bytes"}},
                "histograms": {
                    "shape": {"unit": "dimensions", "bins": [{"value": [0, 4], "count": 1}, {"value": [], "count": 2}]},
                    "dtype": {"unit": "dtype", "bins": [{"value": "float16", "count": 3}]},
                    "sparsity": {"unit": "fraction", "bins": [{"value": 0.5, "count": 3}]}}}

    def ranking(self):
        return {"version": 1, "fingerprint": self.fingerprint, "hypotheses": [copy.deepcopy(self.hypothesis)]}

    def experiment(self, name="experiment", *, ratio=1.25, accepted=True, fingerprint=None, extra_candidate=False):
        root = self.root / name
        root.mkdir()
        artifacts = []
        scope = fingerprint or self.fingerprint

        def retain(filename, value):
            path = self.save(name + "/" + filename, value)
            reference = {"path": filename, "sha256": self.reference(path)["sha256"]}
            artifacts.append(reference)
            return reference

        candidates = [{"id": "candidate", "hypothesis": self.hypothesis["statement"], "family": "copy"}]
        if extra_candidate:
            candidates.append({"id": "rejected", "hypothesis": "Other transform"})
        manifest = {"version": 1, "fingerprint": scope, "candidates": candidates,
                    "cases": [{"id": "case", "host": "local"}]}
        retain("manifest.json", manifest)
        retain("frozen/source.json", {"source": name})

        def matrix(candidate, phase, value):
            result = self.result(value)
            reference = retain(phase + "/" + candidate + "-result.json", result)
            return {"candidate_id": candidate, "eligible": value > 1, "verified_gain": value > 1,
                    "geomean": value,
                    "cases": [{"case_id": "case", "host": "local", "result": result, "result_artifact": reference}]}

        screening = [matrix("candidate", "screening", ratio)]
        if extra_candidate:
            screening.append(matrix("rejected", "screening", 0.8))
        confirmation = matrix("candidate", "confirmation", ratio) if accepted else None
        report = {"version": 1, "ok": True, "status": "accepted" if accepted else "rejected",
                  "fingerprint": scope, "accepted_candidate": "candidate" if accepted else None,
                  "screening": screening, "confirmation": confirmation, "artifacts": artifacts}
        path = self.save(name + "/report.json", report)
        path.with_suffix(".sha256").write_text(self.reference(path)["sha256"])
        return path

    def evaluation(self, result):
        return {"version": 1, "fingerprint": self.fingerprint, "search_budget": {"max_candidates": 1},
                "holdout": [{"id": "known-fix", "label": "fix", "candidate_id": "candidate", "result": self.reference(result)}],
                "recommendations": ["known-fix"]}

    def test_observed_shapes_and_missing_distributions_remain_explicit(self):
        path = self.save("telemetry.json", self.telemetry())
        result = analyze_workload(path)
        self.assertEqual(result["histograms"]["shape"]["total_count"], 3)
        self.assertEqual(result["histograms"]["dtype"]["bins"][0]["value"], "float16")
        self.assertIn("launch", result["unavailable_distributions"])
        self.assertFalse(result["release_correspondence"])
        self.assertEqual(normalize_gpu_time(20, self.work)["gpu_us_per_operation"], 5)

    def test_telemetry_tamper_and_nonfinite_values_rejected(self):
        data = self.telemetry()
        path = self.save("telemetry.json", data)
        Path(data["provenance"]["artifact"]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            analyze_workload(path)
        data = self.telemetry()
        for value in (-1, True, "infinity"):
            with self.subTest(value=value):
                data["counters"]["copy_bytes"]["value"] = value
                with self.assertRaises(ValueError):
                    analyze_workload(self.save("telemetry.json", data))
        path.write_text('{"version":1,"counters":{"x":{"value":1e999}}}')
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            analyze_workload(path)

    def test_duplicate_histogram_and_wrong_total_are_rejected(self):
        data = self.telemetry()
        data["histograms"]["sparsity"]["bins"].append({"value": 0.5, "count": 1})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze_workload(self.save("telemetry.json", data))
        data = self.telemetry()
        data["histograms"]["shape"]["total_count"] = 100
        with self.assertRaisesRegex(ValueError, "total_count"):
            analyze_workload(self.save("telemetry.json", data))

    def test_probe_classifies_threshold_without_accepting_candidate(self):
        path = self.save("probe.json", self.probe())
        with patch("metal_xray.measurement.controlled_compare", return_value=self.result()):
            report = run_probe(path, self.root / "probe-bundle")
        self.assertEqual(report["outcome"], "supported")
        self.assertIsNone(report["accepted_candidate"])
        ranking = self.ranking()
        ranking["probes"] = [self.reference(self.root / "probe-bundle/results.json", id="probe")]
        ranking["hypotheses"][0]["evidence"] = [{"source": "probe", "id": "probe", "reason": "Discriminating copy perturbation"}]
        ranked = rank_hypotheses(self.save("ranking.json", ranking))
        self.assertEqual(ranked["ranked"][0]["status"], "worth_probing")
        (self.root / "probe-bundle/payload-0.json").write_text("{}")
        ranked = rank_hypotheses(self.root / "ranking.json")
        self.assertEqual(ranked["ranked"][0]["status"], "unsupported")
        self.assertIn("digest mismatch", ranked["rejected_evidence"][0]["reason"])

    def test_probe_requires_equal_work_and_one_actual_variable(self):
        spec = self.probe()
        spec["intervention_work"] = {"fixed": True, "operations": 8, "bytes": 16}
        with self.assertRaisesRegex(ValueError, "equal declared work"):
            run_probe(self.save("probe.json", spec), self.root / "unused")
        spec = self.probe()
        payload = self.payload()
        payload["candidates"][1]["threads"] = [2, 1, 1]
        spec["payload"] = self.reference(self.save("payload.json", payload))
        with self.assertRaisesRegex(ValueError, "more than"):
            run_probe(self.save("probe.json", spec), self.root / "unused")
        spec = self.probe()
        spec["independent_variable"]["baseline"] = "not actual source"
        with self.assertRaisesRegex(ValueError, "identity"):
            run_probe(self.save("probe.json", spec), self.root / "unused")

    def test_failed_correctness_cannot_support_a_probe(self):
        with patch("metal_xray.measurement.controlled_compare", return_value=self.result(eligible=False)):
            report = run_probe(self.save("probe.json", self.probe()), self.root / "bundle")
        self.assertEqual(report["outcome"], "inconclusive")

    def test_failed_execution_and_interrupt_are_not_completed_probes(self):
        for verdict, status in (("EVIDENCE_FAILED", "failed"), ("INTERRUPTED", "interrupted")):
            with self.subTest(verdict=verdict):
                with patch("metal_xray.measurement.controlled_compare",
                           return_value={"ok": False, "eligible": False, "verdict": verdict}) as compare:
                    report = run_probe(self.save("probe.json", self.input_probe()), self.root / verdict)
                self.assertFalse(report["ok"])
                self.assertEqual(report["status"], status)
                self.assertEqual(report["outcome"], "inconclusive")
                self.assertEqual(compare.call_count, 1)

    def test_multistep_ignored_outer_fields_cannot_support_intervention(self):
        for field, kind, before, after in (("threads", "setup", [4, 1, 1], [2, 1, 1]),
                                            ("grid", "setup", [4, 1, 1], [8, 1, 1]),
                                            ("constants", "code", [], [{"index": 0, "value": 1}]),
                                            ("function_name", "code", "a", "b")):
            with self.subTest(field=field):
                spec = self.probe()
                payload = self.payload()
                candidate = payload["candidates"][0]
                candidate["steps"] = [{"function_name": "a", "grid": [4, 1, 1], "threads": [4, 1, 1]}]
                candidate[field] = before
                payload["candidates"] = [candidate, copy.deepcopy(candidate)]
                payload["candidates"][1][field] = after
                spec["payload"] = self.reference(self.save("payload.json", payload))
                spec["independent_variable"].update(kind=kind, path="/" + field, baseline=before, intervention=after)
                with self.assertRaisesRegex(ValueError, "step-level"):
                    run_probe(self.save("probe.json", spec), self.root / "unused")

    def test_multistep_root_source_intervention_expands_inherited_steps(self):
        for explicit, inherited_root in ((False, False), (True, False), (False, True)):
            with self.subTest(explicit=explicit, inherited_root=inherited_root):
                spec = self.probe()
                payload = self.payload()
                for candidate in payload["candidates"]:
                    candidate["steps"] = [{"function_name": "a"}, {"function_name": "a"}]
                    if explicit:
                        candidate["steps"][1]["source"] = "kernel void a() { /* fixed step */ }"
                if inherited_root:
                    del payload["candidates"][0]["source"]
                spec["payload"] = self.reference(self.save("payload.json", payload))
                with patch("metal_xray.measurement.controlled_compare", return_value=self.result()) as compare:
                    report = run_probe(self.save("probe.json", spec), self.root / f"{explicit}-{inherited_root}")
                self.assertEqual(report["outcome"], "supported")
                self.assertEqual(compare.call_args.args[0], payload)

    def test_multistep_source_intervention_rejects_extra_or_ineffective_changes(self):
        for extra in ("threads", "source", "all_explicit"):
            with self.subTest(extra=extra):
                spec = self.probe()
                payload = self.payload()
                for candidate in payload["candidates"]:
                    candidate["steps"] = [{"function_name": "a", "threads": [4, 1, 1]}]
                if extra == "all_explicit":
                    for candidate in payload["candidates"]:
                        candidate["steps"][0]["source"] = payload["source"]
                else:
                    payload["candidates"][1]["steps"][0][extra] = (
                        [2, 1, 1] if extra == "threads" else "kernel void a() { /* unrelated */ }")
                spec["payload"] = self.reference(self.save("payload.json", payload))
                message = "effective execution" if extra == "all_explicit" else "more than"
                with patch("metal_xray.measurement.controlled_compare") as compare:
                    with self.assertRaisesRegex(ValueError, message):
                        run_probe(self.save("probe.json", spec), self.root / "unused")
                compare.assert_not_called()

    def test_multistep_step_source_can_override_inherited_source(self):
        spec = self.probe()
        payload = self.payload()
        after = payload["candidates"][1]["source"]
        for candidate in payload["candidates"]:
            candidate["source"] = payload["source"]
            candidate["steps"] = [{"function_name": "a"}, {"function_name": "a"}]
        payload["candidates"][1]["steps"][0]["source"] = after
        spec["independent_variable"].update(path="/steps/0/source", baseline=payload["source"], intervention=after)
        spec["payload"] = self.reference(self.save("payload.json", payload))
        with patch("metal_xray.measurement.controlled_compare", return_value=self.result()):
            report = run_probe(self.save("probe.json", spec), self.root / "step-source")
        self.assertEqual(report["outcome"], "supported")

    def test_multistep_nested_setup_intervention_changes_execution(self):
        spec = self.probe()
        payload = self.payload()
        for candidate in payload["candidates"]:
            candidate["source"] = payload["source"]
            candidate["steps"] = [{"function_name": "a", "threads": [4, 1, 1]}]
        payload["candidates"][1]["steps"][0]["threads"][0] = 2
        spec["independent_variable"].update(kind="setup", path="/steps/0/threads/0", baseline=4, intervention=2)
        spec["payload"] = self.reference(self.save("payload.json", payload))
        with patch("metal_xray.measurement.controlled_compare", return_value=self.result()):
            report = run_probe(self.save("probe.json", spec), self.root / "nested-setup")
        self.assertEqual(report["outcome"], "supported")

    def test_probe_rejects_retained_payload_tamper_before_execution(self):
        from metal_xray import search

        original_save = search._save
        executed = []

        def tamper_after_preregistration(path, value):
            original_save(path, value)
            if path.name == "results.json" and value["status"] == "running" and not value.get("conditions"):
                (path.parent / "payload-0.json").write_text("{}")

        with patch("metal_xray.search._save", side_effect=tamper_after_preregistration):
            with patch("metal_xray.measurement.controlled_compare", side_effect=lambda payload, **kw: executed.append(payload)):
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    run_probe(self.save("probe.json", self.probe()), self.root / "tampered")
        self.assertEqual(executed, [])

    def test_probe_executes_validated_snapshot_not_reloaded_tampered_bytes(self):
        from metal_xray import search

        original_reference = search._reference
        executed = []
        bundle = self.root / "snapshot"
        original_bytes = None

        def race_after_validation(value, base):
            nonlocal original_bytes
            result = original_reference(value, base)
            if Path(base).resolve() == bundle.resolve() and value["path"] == "payload-0.json" and original_bytes is None:
                path = bundle / "payload-0.json"
                original_bytes = path.read_bytes()
                path.write_text("{}")
            return result

        def compare(payload, **kwargs):
            executed.append(copy.deepcopy(payload))
            (bundle / "payload-0.json").write_bytes(original_bytes)
            return self.result()

        expected = self.payload()
        with patch("metal_xray.search._reference", side_effect=race_after_validation):
            with patch("metal_xray.measurement.controlled_compare", side_effect=compare):
                report = run_probe(self.save("probe.json", self.probe()), bundle)
        self.assertEqual(executed, [expected])
        self.assertTrue(report["ok"])

    def input_probe(self):
        spec = self.probe()
        del spec["payload"]
        payloads, inputs = {}, {}
        for index, condition in enumerate(("baseline", "intervention")):
            data = bytes([index]) * 16
            path = self.root / (condition + ".bin")
            path.write_bytes(data)
            inputs[condition] = self.reference(path)
            payload = self.payload()
            payload["buffers"][0]["hex"] = data.hex()
            payloads[condition] = self.reference(self.save(condition + ".json", payload))
        spec.update(input_payloads=payloads,
                    independent_variable={"kind": "input", "name": "input pattern", "path": "/buffers/0/hex", **inputs},
                    prediction={"metric": "relative_speedup", "direction": "increase", "threshold": 0.1})
        return spec

    def test_input_conditioned_relative_speedup_has_independent_uncertainty(self):
        spec = self.input_probe()
        with patch("metal_xray.measurement.controlled_compare", side_effect=[self.result(1.1), self.result(1.5)]):
            report = run_probe(self.save("input-probe.json", spec), self.root / "input-bundle")
        self.assertEqual(report["outcome"], "supported")
        self.assertAlmostEqual(report["measurement"]["relative_speedup"], 1.5 / 1.1)
        self.assertEqual(report["measurement"]["uncertainty"]["method"], "independent_condition_round_log_bootstrap")
        self.assertTrue(any("not direct cross-input" in message for message in report["limitations"]))

    def test_input_conditions_reject_changed_setup_and_direct_latency_claims(self):
        spec = self.input_probe()
        path = Path(spec["input_payloads"]["intervention"]["path"])
        payload = json.loads(path.read_text())
        payload["candidates"][1]["grid"] = [8, 1, 1]
        spec["input_payloads"]["intervention"] = self.reference(self.save(path.name, payload))
        with self.assertRaisesRegex(ValueError, "changed code, setup"):
            run_probe(self.save("input-probe.json", spec), self.root / "unused")
        spec = self.input_probe()
        spec["prediction"]["metric"] = "gpu_time"
        with self.assertRaisesRegex(ValueError, "not direct cross-input"):
            run_probe(self.save("input-probe.json", spec), self.root / "unused")

    def test_fingerprint_mismatch_and_opcode_presence_supply_no_confidence(self):
        telemetry = self.telemetry()
        telemetry["fingerprint"] = dict(self.fingerprint, api="different-api")
        telemetry_path = self.save("telemetry.json", telemetry)
        spec = self.ranking()
        spec["telemetry"] = [self.reference(telemetry_path, id="telemetry")]
        spec["hypotheses"][0]["evidence"] = [
            {"source": "telemetry", "id": "telemetry", "metric": "counters.copy_bytes.value", "reason": "Copy traffic"},
            {"source": "opcode", "id": "simd_load", "reason": "Opcode exists"}]
        result = rank_hypotheses(self.save("ranking.json", spec))
        self.assertEqual(result["ranked"][0]["score"], 0)
        self.assertEqual(result["ranked"][0]["status"], "unsupported")
        self.assertIn("fingerprint", result["rejected_evidence"][0]["reason"])

    def test_telemetry_metric_requires_explicit_evidence_and_deduplicates_aliases(self):
        telemetry = self.save("telemetry.json", self.telemetry())
        spec = self.ranking()
        spec["telemetry"] = [self.reference(telemetry, id="first"), self.reference(telemetry, id="alias")]
        spec["hypotheses"][0]["evidence"] = [
            {"source": "telemetry", "id": name, "metric": "counters.copy_bytes.value", "reason": "Observed copy traffic"}
            for name in ("first", "alias")]
        result = rank_hypotheses(self.save("ranking.json", spec))
        self.assertEqual(result["ranked"][0]["score"], 1)

    def test_telemetry_deduplicates_reserialization_and_provenance_path_aliases(self):
        original = self.telemetry()
        paths = [self.save("telemetry.json", original)]
        copied = copy.deepcopy(original)
        copied["notes"] = "not another observation"
        copied["counters"]["copy_bytes"]["value"] = 1024.0
        copied["histograms"]["shape"]["bins"].reverse()
        for name, reference in copied["provenance"].items():
            alias = self.root / ("alias-" + name + ".bin")
            shutil.copyfile(reference["path"], alias)
            reference.update(path=alias.name, sha256=reference["sha256"].upper())
        alias = self.root / "telemetry-copy.json"
        alias.write_text(json.dumps(copied, sort_keys=True, indent=4))
        paths.append(alias)
        distinct = copy.deepcopy(original)
        distinct["counters"]["copy_bytes"]["value"] = 2048
        paths.append(self.save("telemetry-distinct.json", distinct))
        spec = self.ranking()
        spec["telemetry"] = [self.reference(path, id=str(index)) for index, path in enumerate(paths)]
        spec["hypotheses"][0]["evidence"] = [
            {"source": "telemetry", "id": str(index), "metric": "counters.copy_bytes.value", "reason": "Observed copy traffic"}
            for index in range(3)]
        result = rank_hypotheses(self.save("ranking.json", spec))
        self.assertEqual(result["rejected_evidence"], [])
        self.assertEqual(result["ranked"][0]["score"], 2)
        self.assertEqual([item["id"] for item in result["ranked"][0]["evidence"]], ["0", "2"])

    def test_probe_deduplicates_cloned_reserialized_execution(self):
        spec = self.probe()
        with patch("metal_xray.measurement.controlled_compare", return_value=self.result()):
            run_probe(self.save("probe.json", spec), self.root / "original-probe")
        original = self.root / "original-probe/results.json"
        paths = [original]
        for name in ("alias-probe", "distinct-probe"):
            root = self.root / name
            shutil.copytree(original.parent, root)
            report = json.loads(original.read_text())
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["payload"]["path"] = "renamed-payload.json"
            report["manifest"] = manifest
            report["notes"] = "metadata is not an observation"
            report["provenance"]["manifest"]["path"] = "/relocated/manifest.json"
            for reference in report["artifacts"]:
                path = root / reference["path"]
                data = manifest if path.name == "manifest.json" else json.loads(path.read_text())
                path.write_text(json.dumps(data, sort_keys=True, indent=4))
                reference["sha256"] = self.reference(path)["sha256"]
            if name == "distinct-probe":
                report["measurement"] = self.result(1.5)
                report["conditions"] = [report["measurement"]]
            path = root / "results.json"
            path.write_text(json.dumps(report, sort_keys=True, indent=4))
            paths.append(path)
        ranking = self.ranking()
        ranking["probes"] = [self.reference(path, id=str(index)) for index, path in enumerate(paths)]
        ranking["hypotheses"][0]["evidence"] = [
            {"source": "probe", "id": str(index), "reason": "Controlled copy perturbation"} for index in range(3)]
        result = rank_hypotheses(self.save("ranking.json", ranking))
        self.assertEqual(result["rejected_evidence"], [])
        self.assertEqual(result["ranked"][0]["score"], 4)
        self.assertEqual([item["id"] for item in result["ranked"][0]["evidence"]], ["0", "2"])

    def test_rejected_history_is_retained_but_not_global_blacklist(self):
        report = self.experiment(ratio=0.8, accepted=False)
        spec = self.ranking()
        spec["history"] = [self.reference(report, id="prior")]
        spec["hypotheses"][0]["evidence"] = [{"source": "history", "id": "prior", "reason": "Earlier controlled attempt"}]
        spec["hypotheses"].append({"id": "unrelated", "family": "copy", "statement": "Another copy transform"})
        result = rank_hypotheses(self.save("ranking.json", spec))
        by_id = {item["id"]: item for item in result["ranked"]}
        self.assertEqual(by_id["candidate"]["status"], "contradicted")
        self.assertEqual(by_id["candidate"]["evidence"][0]["finding"]["outcome"], "measured_regression")
        self.assertEqual(by_id["unrelated"]["status"], "unsupported")

    def test_evaluation_counts_wins_false_recommendations_and_budget(self):
        report = self.experiment(extra_candidate=True)
        spec = self.evaluation(report)
        spec["holdout"].append({"id": "known-regression", "label": "regression", "candidate_id": "rejected", "result": self.reference(report)})
        spec["recommendations"].append("known-regression")
        result = evaluate_search(self.save("evaluation.json", spec))
        self.assertEqual(result["confirmed_wins_per_attempt"], 0.5)
        self.assertEqual(result["false_recommendations"], ["known-regression"])
        self.assertEqual(result["escaped_regressions"], [])
        self.assertTrue(result["search_budget"]["exceeded"])
        self.assertTrue(any("chronology is not verified" in limitation for limitation in result["limitations"]))

    def test_evaluation_reports_escaped_known_regression(self):
        report = self.experiment()
        spec = self.evaluation(report)
        spec["holdout"][0]["label"] = "regression"
        result = evaluate_search(self.save("evaluation.json", spec))
        self.assertEqual(result["escaped_regressions"], ["known-fix"])
        self.assertEqual(result["confirmed_wins"], 0)

    def test_evaluation_rejects_history_leakage_and_cherry_picked_attempts(self):
        report = self.experiment(extra_candidate=True)
        spec = self.evaluation(report)
        with self.assertRaisesRegex(ValueError, "every attempted"):
            evaluate_search(self.save("evaluation.json", spec))
        spec["ranking_history"] = [self.reference(report)]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            evaluate_search(self.save("evaluation.json", spec))

    def test_evaluation_rejects_tampered_retained_result(self):
        report = self.experiment()
        spec = self.evaluation(report)
        retained = self.root / "experiment/confirmation/candidate-result.json"
        retained.write_text("{}")
        with self.assertRaisesRegex(ValueError, "provenance"):
            evaluate_search(self.save("evaluation.json", spec))

    def test_evaluation_rejects_duplicate_attempt_under_alias(self):
        report = self.experiment()
        spec = self.evaluation(report)
        spec["holdout"].append(dict(spec["holdout"][0], id="alias"))
        with self.assertRaisesRegex(ValueError, "duplicate held-out"):
            evaluate_search(self.save("evaluation.json", spec))

    def copied_report(self, report):
        copied = self.root / "renamed-copy"
        shutil.copytree(report.parent, copied)
        path = copied / "report.json"
        data = json.loads(path.read_text())
        data["notes"] = "metadata does not create another attempt"
        path.write_text(json.dumps(data, indent=4, sort_keys=True))
        path.with_suffix(".sha256").write_text(self.reference(path)["sha256"])
        return path

    def test_evaluation_rejects_reserialized_copied_execution(self):
        report = self.experiment()
        copied = self.copied_report(report)
        spec = self.evaluation(report)
        spec["holdout"].append({"id": "copied", "label": "fix", "candidate_id": "candidate", "result": self.reference(copied)})
        with self.assertRaisesRegex(ValueError, "duplicate held-out"):
            evaluate_search(self.save("evaluation.json", spec))

    def test_history_deduplicates_reserialized_copied_execution(self):
        report = self.experiment(ratio=0.8, accepted=False)
        copied = self.copied_report(report)
        spec = self.ranking()
        spec["history"] = [self.reference(report, id="original"), self.reference(copied, id="copied")]
        spec["hypotheses"][0]["evidence"] = [
            {"source": "history", "id": name, "reason": "Controlled prior experiment"}
            for name in ("original", "copied")]
        result = rank_hypotheses(self.save("ranking.json", spec))
        self.assertEqual(result["ranked"][0]["score"], -1)


if __name__ == "__main__":
    unittest.main()
