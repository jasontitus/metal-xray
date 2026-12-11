"""Small real-Metal regressions. Skipped only when the native platform is absent."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(platform.system() == "Darwin", "Metal requires macOS")
class TestNativeRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("xcrun") is None:
            raise unittest.SkipTest("Xcode command-line tools are absent")
        from metal_xray.autotuner import build_local_runner_binary

        cls.temp = tempfile.TemporaryDirectory(prefix="metal-xray-native-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.binary = build_local_runner_binary(Path(cls.temp.name) / "runner")
        device = cls.run_request({"mode": "device_info"})
        if device.get("error") == "no Metal device available":
            raise unittest.SkipTest("Metal device is absent")
        if not device.get("ok"):
            raise AssertionError(device)

    @classmethod
    def run_request(cls, request: dict) -> dict:
        proc = subprocess.run(
            [str(cls.binary)], input=json.dumps(request), text=True,
            capture_output=True, timeout=30, check=True,
        )
        return json.loads(proc.stdout)

    def request(self, body: str = "out[gid] = 1;", *, dtype: str = "u32",
                metal_type: str = "uint", elements: int = 1, candidate: str | None = None) -> dict:
        prefix = "#include <metal_stdlib>\nusing namespace metal;\n"
        def kernel(name: str, code: str) -> str:
            return (f"kernel void {name}(device {metal_type}* out [[buffer(0)]], "
                    f"uint gid [[thread_position_in_grid]]) {{ if (gid < {elements}u) {{ {code} }} }}\n")
        return {
            "mode": "parity_only", "source": prefix + kernel("base", body) + kernel("candidate", candidate or body),
            "candidates": [{"label": "base", "function_name": "base", "grid": [1], "threads": [1]},
                           {"label": "candidate", "function_name": "candidate", "grid": [1], "threads": [1]}],
            "buffers": [{"binding_index": 0, "size_bytes": elements * (int(dtype[1:]) // 8), "writable": True}],
            "check_buffer_index": 0, "check_elements": elements, "check_dtype": dtype,
            "warmup": 1, "iters": 1, "repeats_per_cb": 1,
        }

    def test_wrapped_mlx_collectives_run_in_controlled_requests(self) -> None:
        from metal_xray.air_analyzer import wrap_mlx_fast_kernel
        from metal_xray.measurement import validate_request

        wrapped = wrap_mlx_fast_kernel(
            "out[thread_position_in_grid.x] = simd_sum(thread_index_in_simdgroup);",
            kernel_name="candidate", input_names=[], output_names=["out"],
            output_dtypes={"out": "uint32"},
        )
        req = self.request(elements=32)
        req["source"] = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void base(device uint* out [[buffer(0)]], "
            "uint gid [[thread_position_in_grid]]) { out[gid] = 496u; }\n"
            + wrapped
        )
        for candidate in req["candidates"]:
            candidate.update(grid=[1, 1, 1], threads=[32, 1, 1])
        req.update(
            work={"fixed": True, "operations": 32},
            execution={"idempotent": True, "reset": "before_sample"},
        )
        validate_request(req, 5)
        result = self.run_request(req)
        self.assertTrue(result["ok"], result)
        self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)

    def test_wrapped_mlx_matrix_body_keeps_sdk_intrinsics(self) -> None:
        from metal_xray.air_analyzer import wrap_mlx_fast_kernel
        from metal_xray.measurement import validate_request

        wrapped = wrap_mlx_fast_kernel(
            "simdgroup_float8x8 a, b;\n"
            "auto c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "simdgroup_load(a, x, 8);\n"
            "simdgroup_load(b, x, 8);\n"
            "simdgroup_multiply_accumulate(c, a, b, c);\n"
            "simdgroup_store(c, out, 8);\n",
            kernel_name="candidate", input_names=["x"], output_names=["out"],
            input_dtypes={"x": "float32"}, output_dtypes={"out": "float32"},
        )
        req = self.request(dtype="f32", metal_type="float", elements=64)
        req["source"] = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void base(device float* out [[buffer(1)]], "
            "uint gid [[thread_position_in_grid]]) { "
            "for (uint i = gid; i < 64; i += 32) out[i] = 8.0f; }\n"
            + wrapped
        )
        req["buffers"] = [
            {"binding_index": 0, "size_bytes": 256, "writable": False,
             "init": "f32_array", "values": [1.0] * 64},
            {"binding_index": 1, "size_bytes": 256, "writable": True},
        ]
        req["check_buffer_index"] = 1
        for candidate in req["candidates"]:
            candidate.update(grid=[1, 1, 1], threads=[32, 1, 1])
        req.update(
            work={"fixed": True, "operations": 64},
            execution={"idempotent": True, "reset": "before_sample"},
        )
        validate_request(req, 5)
        result = self.run_request(req)
        self.assertTrue(result["ok"], result)
        self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)

    def test_invalid_binding_and_extent_fail_closed(self) -> None:
        for value in (-1, 1, 999, 0.5, "0"):
            with self.subTest(index=value):
                req = self.request()
                req["check_buffer_index"] = value
                self.assertFalse(self.run_request(req)["ok"])
        for value in (None, -1, 2):
            with self.subTest(elements=value):
                req = self.request()
                if value is None:
                    del req["check_elements"]
                else:
                    req["check_elements"] = value
                self.assertFalse(self.run_request(req)["ok"])
        req = self.request()
        del req["check_buffer_index"]
        req["mode"] = "sweep"
        result = self.run_request(req)
        self.assertFalse(result["correctness_eligible"])
        self.assertTrue(all(not row["parity_ok"] for row in result["results"]))

    def test_exact_integer_one_vs_two_and_u64_low_bit(self) -> None:
        types = {"i8": "char", "u8": "uchar", "i16": "short", "u16": "ushort",
                 "i32": "int", "u32": "uint", "i64": "long", "u64": "ulong"}
        for dtype, metal_type in types.items():
            with self.subTest(dtype=dtype):
                req = self.request(dtype=dtype, metal_type=metal_type, candidate="out[gid] = 2;")
                result = self.run_request(req)
                self.assertTrue(result["results"][0]["parity_ok"], result)
                self.assertFalse(result["results"][1]["parity_ok"], result)
                mismatch = result["results"][1]["first_mismatches"][0]
                self.assertEqual((mismatch["ref_val"], mismatch["cand_val"]), (1, 2))
        req = self.request("out[gid] = 18446744073709551614ul;", dtype="u64", metal_type="ulong",
                           candidate="out[gid] = 18446744073709551615ul;")
        row = self.run_request(req)["results"][1]
        self.assertFalse(row["parity_ok"])
        self.assertEqual(row["first_mismatches"][0]["cand_val"], 2**64 - 1)

    def test_sparse_reordered_bindings_and_missing_binding(self) -> None:
        req = self.request()
        req["source"] = ("#include <metal_stdlib>\nusing namespace metal;\n"
                         "kernel void base(device uint* out [[buffer(7)]], constant uint& x [[buffer(2)]]) { out[0] = x; }")
        req["candidates"] = [{"function_name": "base", "threads": [1]}] * 2
        req["buffers"] = [{"binding_index": 7, "size_bytes": 4, "writable": True},
                          {"binding_index": 2, "size_bytes": 4, "init": "scalar_u32", "value": 17}]
        req["check_buffer_index"] = 7
        result = self.run_request(req)
        self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)
        mapped = copy.deepcopy(req)
        for candidate in mapped["candidates"]:
            candidate["buffer_indices"] = {"7": 7, "2": 2}
        self.assertTrue(self.run_request(mapped)["ok"])
        duplicate = copy.deepcopy(req)
        duplicate["buffers"][1]["binding_index"] = 7
        self.assertFalse(self.run_request(duplicate)["ok"])
        req["buffers"].pop()
        result = self.run_request(req)
        self.assertFalse(result["ok"])
        self.assertIn("missing used buffer binding", result["results"][0]["error"])

    def test_optional_constants_remain_undefined_and_validate_explicit_values(self) -> None:
        req = self.request()
        req["source"] = ("#include <metal_stdlib>\nusing namespace metal;\n"
                         "constant bool flag [[function_constant(3)]];\n"
                         "kernel void base(device uint* out [[buffer(0)]]) { out[0] = 7; }\n"
                         "kernel void candidate(device uint* out [[buffer(0)]]) {\n"
                         " if (is_function_constant_defined(flag)) out[0] = flag ? 11 : 13; else out[0] = 7; }\n")
        self.assertTrue(self.run_request(req)["results"][1]["parity_ok"])
        for value, expected in ((True, 11), (False, 13)):
            with self.subTest(flag=value):
                req["candidates"][1]["constants"] = [{"index": 3, "type": "bool", "value": value}]
                row = self.run_request(req)["results"][1]
                self.assertFalse(row["parity_ok"])
                self.assertEqual(row["first_mismatches"][0]["cand_val"], expected)
        for constants in ([{"index": 3, "type": "uint", "value": 1}],
                          [{"index": 3, "type": "bool", "value": 2}],
                          [{"index": 9, "type": "bool", "value": True}],
                          [{"index": 3, "type": "bool", "value": True}] * 2):
            with self.subTest(constants=constants):
                req["candidates"][1]["constants"] = constants
                self.assertFalse(self.run_request(req)["results"][1]["ok"])
        req["source"] = req["source"].replace(
            "if (is_function_constant_defined(flag)) out[0] = flag ? 11 : 13; else out[0] = 7;",
            "out[0] = flag ? 11 : 13;",
        )
        req["candidates"][1]["constants"] = []
        self.assertFalse(self.run_request(req)["results"][1]["ok"])

    def test_unwritten_baseline_pre_and_post_guards_empty_short_tail(self) -> None:
        req = self.request(body="out[gid] = 1;", elements=3)
        result = self.run_request(req)
        self.assertFalse(result["ok"], result)
        self.assertGreater(result["results"][0]["unwritten_poison_count"], 0)
        for bad_body in ("out[-1] = 1; out[gid] = 1;", "out[gid] = 1; out[1] = 1;"):
            for baseline in (True, False):
                with self.subTest(body=bad_body, baseline=baseline):
                    req = self.request(body=bad_body if baseline else "out[gid] = 1;",
                                       candidate="out[gid] = 1;" if baseline else bad_body)
                    result = self.run_request(req)
                    row = result["results"][0 if baseline else 1]
                    self.assertFalse(row["parity_ok"])
                    self.assertGreater(row["guard_corrupted_bytes"], 0)
        for elements in (0, 1, 3, 33):
            with self.subTest(elements=elements):
                req = self.request(dtype="u8", metal_type="uchar", elements=elements)
                for candidate in req["candidates"]:
                    candidate["threads"] = [max(1, elements)]
                    if elements == 0:
                        candidate["grid"] = [0]
                result = self.run_request(req)
                self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)
                self.assertEqual(result["results"][0]["total_checked_elems"], elements)
                if elements == 0:
                    req["mode"] = "sweep"
                    result = self.run_request(req)
                    self.assertTrue(all(not row["timing_ok"] for row in result["results"]))
                    self.assertTrue(all(row["median_gpu_us"] is None for row in result["results"]))

    def test_floats_finite_and_tolerance(self) -> None:
        req = self.request("out[gid] = 1.0f;", dtype="f32", metal_type="float",
                           candidate="out[gid] = 1.001f;")
        req.update(atol=0.002, rtol=0)
        self.assertTrue(self.run_request(req)["results"][1]["parity_ok"])
        req["atol"] = 0.0001
        self.assertFalse(self.run_request(req)["results"][1]["parity_ok"])
        req = self.request("out[gid] = INFINITY;", dtype="f32", metal_type="float")
        result = self.run_request(req)
        self.assertFalse(result["ok"])
        self.assertGreater(result["results"][0]["nan_count"], 0)
        # Even a deliberately permissive tolerance cannot waive output coverage.
        req = self.request("out[gid] = 1.0f;", dtype="f32", metal_type="float", elements=2)
        req.update(atol=1e30, rtol=1e30)
        result = self.run_request(req)
        self.assertFalse(result["ok"])
        self.assertGreater(result["results"][0]["unwritten_poison_count"], 0)

    def test_declared_initializer_conditional_write_cannot_pass_poison_checks(self) -> None:
        for initial in (0, 7):
            for mode in ("parity_only", "sweep"):
                with self.subTest(initial=initial, mode=mode):
                    req = self.request(candidate=f"if (out[gid] != {initial}u) out[gid] = 1;")
                    req["buffers"][0].update(init="scalar_u32", value=initial)
                    req["mode"] = mode
                    result = self.run_request(req)
                    baseline, candidate = result["results"]
                    self.assertTrue(baseline["parity_ok"], result)
                    self.assertFalse(candidate["parity_ok"], result)
                    self.assertGreater(candidate["unwritten_poison_count"], 0)
                    self.assertFalse(candidate["timing_ok"])
                    self.assertEqual(candidate["samples_us"], [])
                    self.assertTrue(all(row["gpu_us"] is None for row in result["ordered_samples"]
                                        if row["candidate_index"] == 1))
        req = self.request("if (out[gid]) out[gid] = 1;")
        req["mode"] = "sweep"
        result = self.run_request(req)
        self.assertFalse(result["ok"], result)
        self.assertFalse(result["results"][0]["parity_ok"])
        self.assertTrue(all(not row["timing_ok"] for row in result["results"]))

    def test_declared_initializer_execution_still_checks_guards_and_inputs(self) -> None:
        req = self.request(candidate="if (!out[gid]) out[-1] = 7; out[gid] = 1;")
        result = self.run_request(req)
        self.assertFalse(result["results"][1]["parity_ok"], result)
        self.assertGreater(result["results"][1]["guard_corrupted_bytes"], 0)
        req["source"] = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void base(device uint* out [[buffer(0)]]) { out[0] = 1; }\n"
            "kernel void candidate(device uint* out [[buffer(0)]], "
            "device uint* input [[buffer(1)]]) { if (!out[0]) input[0] = 9; out[0] = 1; }\n"
        )
        req["buffers"].append({"binding_index": 1, "size_bytes": 4, "writable": False})
        result = self.run_request(req)
        self.assertFalse(result["results"][1]["ok"], result)
        self.assertGreater(result["results"][1]["input_mutated_bytes"], 0)

    def test_empty_execution_plan_does_not_claim_success(self) -> None:
        req = self.request()
        req["candidates"][0]["steps"] = []
        result = self.run_request(req)
        self.assertFalse(result["ok"])
        self.assertFalse(result["results"][0]["parity_ok"])
        self.assertFalse(result["results"][0]["timing_ok"])

    def test_read_only_input_mutation_rejected_and_next_candidate_isolated(self) -> None:
        for check_output in (True, False):
            with self.subTest(check_output=check_output):
                req = self.request()
                req["source"] = (
                    "#include <metal_stdlib>\nusing namespace metal;\n"
                    "kernel void base(device uint* out [[buffer(0)]], "
                    "constant uint& input [[buffer(2)]]) { out[0] = input; }\n"
                    "kernel void candidate(device uint* out [[buffer(0)]], "
                    "device uint* input [[buffer(2)]]) { input[0] = 9; out[0] = 7; }\n"
                )
                req["buffers"].append({
                    "binding_index": 2, "size_bytes": 4, "writable": False,
                    "init": "scalar_u32", "value": 7,
                })
                req["candidates"].append({
                    "label": "after_mutator", "function_name": "base", "threads": [1],
                })
                req["mode"] = "sweep"
                if not check_output:
                    del req["check_buffer_index"]
                    del req["check_elements"]
                result = self.run_request(req)
                self.assertFalse(result["ok"])
                baseline, mutator, after = result["results"]
                self.assertGreater(mutator["input_mutated_bytes"], 0)
                self.assertFalse(mutator["parity_ok"])
                self.assertFalse(mutator["timing_ok"])
                self.assertIsNone(mutator["median_gpu_us"])
                self.assertEqual(mutator["samples_us"], [])
                self.assertIn("read-only input", mutator["error"])
                self.assertEqual(baseline["input_mutated_bytes"], 0)
                self.assertEqual(after["input_mutated_bytes"], 0)
                self.assertTrue(baseline["timing_ok"], result)
                self.assertTrue(after["timing_ok"], result)
                if check_output:
                    self.assertTrue(baseline["parity_ok"])
                    self.assertTrue(after["parity_ok"])

    def test_abba_raw_samples_and_failed_warmup_rejection(self) -> None:
        req = self.request()
        req.update(mode="sweep", abba_rounds=2)
        result = self.run_request(req)
        rows = [row for row in result["ordered_samples"] if row["phase"] == "measurement"]
        self.assertEqual([row["candidate_index"] for row in rows], [0, 1, 1, 0, 1, 0, 0, 1])
        self.assertEqual([row["round"] for row in rows], [0] * 4 + [1] * 4)
        self.assertEqual([row["position"] for row in rows], [0, 1, 2, 3] * 2)
        self.assertTrue(all(row["timing_ok"] for row in result["results"]), result)
        for ci, candidate in enumerate(result["results"]):
            self.assertEqual(candidate["samples_us"], [r["gpu_us"] for r in rows if r["candidate_index"] == ci])
        # No correctness request: the guard violation occurs during warmup itself,
        # not during a preceding parity gate. Failed rows must never enter summaries.
        req = self.request("out[1] = 2;")
        req.update(mode="sweep", abba_rounds=1)
        del req["check_buffer_index"]
        del req["check_elements"]
        result = self.run_request(req)
        self.assertTrue(any(not row["ok"] for row in result["ordered_samples"] if row["phase"] == "warmup"))
        for row in result["results"]:
            self.assertFalse(row["timing_ok"])
            self.assertEqual(row["samples_us"], [])
            self.assertIsNone(row["median_gpu_us"])
        self.assertTrue(all(row["gpu_us"] is None for row in result["ordered_samples"]))

    def test_repetitions_require_explicit_reset_or_idempotence(self) -> None:
        req = self.request()
        req.update(mode="sweep", repeats_per_cb=2)
        self.assertFalse(self.run_request(req)["ok"])
        req["reset_between_repetitions"] = True
        result = self.run_request(req)
        self.assertTrue(all(row["timing_ok"] for row in result["results"]), result)
        self.assertEqual(result["reset_semantics"], "before_each_repetition")

    def test_repetition_prefixes_reject_false_idempotence_but_allow_reset(self) -> None:
        toggle = "out[gid] = out[gid] == 1u ? 2u : 1u;"
        for repeats in (2, 3):
            for reset in (False, True):
                with self.subTest(repeats=repeats, reset=reset):
                    req = self.request(candidate=toggle)
                    req.update(mode="sweep", repeats_per_cb=repeats, idempotent=True,
                               reset_between_repetitions=reset)
                    result = self.run_request(req)
                    baseline, candidate = result["results"]
                    self.assertTrue(baseline["timing_ok"], result)
                    self.assertEqual(candidate["parity_ok"], reset, result)
                    self.assertEqual(candidate["timing_ok"], reset, result)
                    if not reset:
                        self.assertFalse(result["ok"])
                        self.assertEqual(candidate["samples_us"], [])
                        self.assertEqual(candidate["first_mismatches"][0]["kind"], "repetition_value_mismatch")
        req = self.request(toggle)
        req.update(mode="sweep", repeats_per_cb=3, idempotent=True)
        result = self.run_request(req)
        self.assertFalse(result["ok"], result)
        self.assertFalse(result["results"][0]["parity_ok"])
        self.assertTrue(all(not row["timing_ok"] for row in result["results"]))

    def run_differential(self, source: str, variants: list[dict], **kwargs):
        from metal_xray import diff_tester

        # Replace only worker selection/transport; every response comes from
        # the real native binary compiled by this test class.
        def execute(payload, hosts):
            return self.run_request(payload), hosts[0]

        with patch.object(diff_tester, "_execute_probe_any_worker", side_effect=execute):
            return diff_tester.run_differential_micro_fuzz(
                source, {"threads": [1], "grid": [1]}, variants,
                function_name="base", sample_workload={"N": 1}, output_elements="N",
                preferred_hosts=("local",), **kwargs,
            )

    def test_differential_api_isolates_candidate_local_errors(self) -> None:
        source = self.request()["source"]
        good = {"label": "good", "code": source, "function_name": "candidate",
                "dispatch": {"threads": [1], "grid": [1]}}
        bad = {**good, "label": "bad",
               "constants": [{"index": 9, "type": "bool", "value": True}]}
        for variants in ([bad, good], [good, bad]):
            with self.subTest(labels=[variant["label"] for variant in variants]):
                verdict = self.run_differential(source, variants)
                self.assertTrue(verdict.ok, verdict)
                self.assertTrue(verdict.parity_passed, verdict)
                response = verdict.case_results[0]["response"]
                self.assertFalse(response["ok"])
                rows = {row["label"]: row for row in response["results"]}
                self.assertTrue(rows["baseline"]["parity_ok"])
                self.assertTrue(rows["good"]["parity_ok"])
                self.assertFalse(rows["bad"]["ok"])
                self.assertIn("function constant", rows["bad"]["error"])
        verdict = self.run_differential(source, [bad])
        self.assertTrue(verdict.ok, verdict)
        self.assertFalse(verdict.parity_passed)
        self.assertEqual(verdict.bug_category, "EXECUTION_ERROR")

    def test_differential_api_preserves_forensics_and_fatal_reference_errors(self) -> None:
        source = self.request(candidate="if (out[gid]) out[gid] = 1;")["source"]
        candidate = {"label": "candidate", "code": source, "function_name": "candidate",
                     "dispatch": {"threads": [1], "grid": [1]}}
        verdict = self.run_differential(source, [candidate])
        self.assertTrue(verdict.ok, verdict)
        self.assertFalse(verdict.parity_passed)
        self.assertEqual(verdict.bug_category, "UNWRITTEN_OUTPUT_POISON")
        invalid_reference = self.request("if (out[gid]) out[gid] = 1;", candidate="out[gid] = 1;")["source"]
        for baseline, options in ((invalid_reference, {}), (source, {"atol": -1})):
            with self.subTest(options=options):
                verdict = self.run_differential(baseline, [candidate], **options)
                self.assertFalse(verdict.ok, verdict)
                self.assertFalse(verdict.parity_passed)
                self.assertEqual(verdict.bug_category, "RUNNER_OR_REFERENCE_ERROR")

    def test_counters_have_actual_samples_or_unavailable_reasons(self) -> None:
        req = self.request()
        req.update(mode="sweep", diagnostic_counters=True, counter_set="not-a-counter-set")
        result = self.run_request(req)
        self.assertFalse(result["counters"]["available"])
        self.assertTrue(result["counters"]["reason"])
        self.assertTrue(all(row["timing_ok"] for row in result["results"]), result)
        del req["counter_set"]
        req["mode"] = "counters"
        result = self.run_request(req)
        self.assertEqual(result["ordered_samples"], [])
        self.assertTrue(all(not row["timing_ok"] for row in result["results"]))
        counters = result["counters"]
        if counters["available"]:
            measured = [row for row in counters["sets"] if row["available"]]
            self.assertTrue(measured)
            for row in measured:
                valid = [value for value in row["values"] if value["value"] is not None]
                self.assertTrue(valid)
                for value in valid:
                    self.assertEqual(value["value"], value["after"] - value["before"])
                    self.assertIsNone(value["reason"])
        else:
            self.assertTrue(counters["reason"])
            for row in counters["sets"]:
                self.assertTrue(row["reason"])

    def test_multi_output_checks_metal_std_and_bit_exact_signed_zero(self) -> None:
        source = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void base(device float* a [[buffer(0)]], device float* b [[buffer(1)]]) { a[0] = 0.0f; b[0] = 3.5f; }\n"
            "kernel void same(device float* a [[buffer(0)]], device float* b [[buffer(1)]]) { a[0] = 0.0f; b[0] = 3.5f; }\n"
            "kernel void bad_second(device float* a [[buffer(0)]], device float* b [[buffer(1)]]) { a[0] = 0.0f; b[0] = 4.5f; }\n"
            "kernel void neg_zero(device float* a [[buffer(0)]], device float* b [[buffer(1)]]) { a[0] = -0.0f; b[0] = 3.5f; }\n"
        )
        req = {
            "mode": "parity_only",
            "metal_std": "metal3.2",
            "bit_exact": True,
            "source": source,
            "candidates": [
                {"label": "base", "function_name": "base", "grid": [1], "threads": [1]},
                {"label": "same", "function_name": "same", "grid": [1], "threads": [1]},
                {"label": "bad_second", "function_name": "bad_second", "grid": [1], "threads": [1]},
                {"label": "neg_zero", "function_name": "neg_zero", "grid": [1], "threads": [1]},
            ],
            "buffers": [
                {"binding_index": 0, "size_bytes": 4, "writable": True},
                {"binding_index": 1, "size_bytes": 4, "writable": True},
            ],
            "checks": [
                {"buffer_index": 0, "elements": 1, "dtype": "f32"},
                {"buffer_index": 1, "elements": 1, "dtype": "f32"},
            ],
            "atol": 0.0,
            "rtol": 0.0,
        }
        result = self.run_request(req)
        self.assertEqual(result["evidence"]["compile_options"]["language_version"], (3 << 16) + 2)
        by_label = {row["label"]: row for row in result["results"]}
        self.assertTrue(by_label["base"]["parity_ok"], result)
        self.assertTrue(by_label["same"]["parity_ok"], result)
        self.assertEqual(by_label["same"]["total_checked_elems"], 2)
        self.assertFalse(by_label["bad_second"]["parity_ok"], result)
        self.assertEqual(by_label["bad_second"]["first_mismatches"][0]["buffer_index"], 1)
        self.assertFalse(by_label["neg_zero"]["parity_ok"], "-0.0f must fail bit_exact check against +0.0f")
        bad_std = copy.deepcopy(req)
        bad_std["metal_std"] = "metal9.9"
        self.assertFalse(self.run_request(bad_std)["ok"])

    def test_undeclared_function_constant_error_is_not_masked_by_later_required_constant(self) -> None:
        src = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "constant int FC_USED [[function_constant(13)]];\n"
            "kernel void k(device int* out [[buffer(0)]]) { out[0] = FC_USED; }\n"
        )
        res = self.run_request({
            "mode": "reflect",
            "source": src,
            "function_name": "k",
            "candidates": [{
                "label": "bad_fc",
                "constants": [
                    {"index": 5, "type": "int", "value": 8},
                    {"index": 13, "type": "int", "value": 42},
                ],
            }],
        })
        self.assertTrue(res["ok"])
        self.assertFalse(res["results"][0]["ok"])
        self.assertIn("declared index", res["results"][0]["error"])
        self.assertNotIn("missing required function constant 13", res["results"][0]["error"])

    def test_missing_function_is_reported_before_constant_validation(self) -> None:
        req = self.request()
        req["candidates"][1]["function_name"] = "does_not_exist"
        req["candidates"][1]["constants"] = [{"index": 3, "type": "bool", "value": True}]
        row = self.run_request(req)["results"][1]
        self.assertFalse(row["ok"])
        self.assertIn("missing function does_not_exist", row["error"])

    def test_short_reference_binding_is_rejected_but_empty_pointer_extent_is_not(self) -> None:
        prefix = "#include <metal_stdlib>\nusing namespace metal;\nstruct P { uint a; uint b; uint c; uint d; };\n"
        body = "(device uint* out [[buffer(0)]], constant P& p [[buffer(1)]]) { out[0] = p.d; }\n"
        req = self.request()
        req["source"] = prefix + "kernel void base" + body + "kernel void candidate" + body
        req["buffers"] = [{"binding_index": 0, "size_bytes": 4, "writable": True},
                          {"binding_index": 1, "size_bytes": 4, "init": "scalar_u32", "value": 9}]
        result = self.run_request(req)
        self.assertFalse(result["ok"])
        self.assertIn("shorter than its reflected 16-byte argument", result["results"][0]["error"])
        req["buffers"][1] = {"binding_index": 1, "size_bytes": 16}
        result = self.run_request(req)
        self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)
        # Zero-byte pointer bindings remain the empty-extent diagnostic case.
        req = self.request(dtype="u8", metal_type="uchar", elements=0)
        for candidate in req["candidates"]:
            candidate["grid"] = [0]
        result = self.run_request(req)
        self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)

    def test_threadgroup_memory_arguments_require_index_zero_dynamic_bytes(self) -> None:
        def source(index: int) -> str:
            body = (f"(device uint* out [[buffer(0)]], threadgroup uint* scratch [[threadgroup({index})]], "
                    "uint gid [[thread_position_in_grid]]) { scratch[0] = 1; "
                    "threadgroup_barrier(mem_flags::mem_threadgroup); if (gid < 1u) out[gid] = scratch[0]; }\n")
            return ("#include <metal_stdlib>\nusing namespace metal;\n"
                    "kernel void base" + body + "kernel void candidate" + body)
        req = self.request()
        req["source"] = source(0)
        result = self.run_request(req)
        self.assertFalse(result["ok"])
        self.assertIn("threadgroup memory argument 0", result["results"][0]["error"])
        for candidate in req["candidates"]:
            candidate["dynamic_tg_bytes"] = 16
        result = self.run_request(req)
        self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)
        req["source"] = source(1)
        result = self.run_request(req)
        self.assertFalse(result["ok"])
        self.assertIn("threadgroup memory argument 1", result["results"][0]["error"])

    def test_null_check_dtype_is_absent_and_tolerances_must_be_numbers(self) -> None:
        req = self.request("out[gid] = 1.0f;", dtype="f32", metal_type="float")
        req["check_dtype"] = None
        result = self.run_request(req)
        self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)
        for value in (None, "0.1", True):
            with self.subTest(atol=value):
                bad = copy.deepcopy(req)
                bad["atol"] = value
                result = self.run_request(bad)
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"], "atol must be a number")
        checks = copy.deepcopy(req)
        del checks["check_buffer_index"], checks["check_elements"], checks["check_dtype"]
        checks["checks"] = [{"buffer_index": 0, "elements": 1, "dtype": None}]
        result = self.run_request(checks)
        self.assertTrue(all(row["parity_ok"] for row in result["results"]), result)
        checks["checks"][0]["rtol"] = None
        result = self.run_request(checks)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "checks rtol must be a number")


class TestNativeRunnerSourceContracts(unittest.TestCase):
    """Platform-independent guards for runner contracts that only real Metal can execute."""

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[1]
        cls.source = (root / "src" / "metal_xray" / "native" / "metal_runner.mm").read_text(encoding="utf-8")

    def test_missing_function_checked_before_constants(self) -> None:
        lookup = self.source.index("id<MTLFunction> base_fn = [lib newFunctionWithName:fn_name];")
        missing = self.source.index('@"missing function %@", fn_name]', lookup)
        constants = self.source.index("MTLFunctionConstantValues* fcv", lookup)
        self.assertLess(missing, constants)

    def test_reflected_buffer_and_threadgroup_sizes_are_enforced(self) -> None:
        self.assertIn("bound_bytes > 0 &&\n                                bound_bytes < (uint64_t)arg.bufferDataSize",
                      self.source)
        self.assertIn("arg.type == MTLArgumentTypeThreadgroupMemory", self.source)
        self.assertIn("std::max<NSUInteger>(arg.threadgroupMemoryDataSize, 1)", self.source)
        self.assertIn("arg.index != 0 || dyn_tg < required_tg", self.source)

    def test_null_dtype_is_absent_and_tolerances_are_type_checked(self) -> None:
        self.assertIn("raw_check_dtype == [NSNull null]", self.source)
        self.assertIn("raw_dt == [NSNull null]", self.source)
        self.assertNotIn('[req[@"atol"] ?: @1e-2 doubleValue]', self.source)
        self.assertNotIn('[cdict[@"atol"] doubleValue]', self.source)
        for call in ('tolerance_value(req[@"atol"], 1e-2, @"atol")',
                     'tolerance_value(req[@"rtol"], 1e-2, @"rtol")',
                     'tolerance_value(cdict[@"atol"], atol, @"checks atol")',
                     'tolerance_value(cdict[@"rtol"], rtol, @"checks rtol")'):
            self.assertIn(call, self.source)
        self.assertIn("CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()", self.source)


class TestDifferentialResponseValidation(unittest.TestCase):
    def test_malformed_and_global_failures_remain_fatal_with_healthy_rows(self) -> None:
        from metal_xray import diff_tester

        source = "kernel void base(device uint* out [[buffer(0)]]) { out[0] = 1; }"
        dispatch = {"threads": [1], "grid": [1]}
        healthy = {"ok": True, "parity_ok": True}
        failed = {"ok": False, "parity_ok": False, "error": "candidate failed"}
        responses = [
            None, [], {"ok": False},
            {"ok": False, "results": [healthy, healthy]},
            {"ok": False, "results": [healthy, failed], "error": "request rejected"},
            {"ok": False, "results": [healthy, failed], "compile_error": "root compile failed"},
            {"ok": False, "results": [healthy, failed], "error_kind": "timeout"},
            {"ok": True, "results": [healthy, None]},
            {"ok": True, "results": [healthy, {"ok": True}]},
            {"ok": False, "results": [healthy, {"ok": False}]},
            {"ok": True, "results": [healthy]},
            {"ok": True, "results": {"0": healthy, "1": healthy}},
            {"ok": "true", "results": [healthy, healthy]},
            {"ok": True, "results": [healthy, {**healthy, "label": "wrong"}]},
        ]
        for response in responses:
            with self.subTest(response=response):
                with patch.object(diff_tester, "_execute_probe_any_worker", return_value=(response, "local")):
                    verdict = diff_tester.run_differential_micro_fuzz(
                        source, dispatch, [{"label": "candidate", "code": source, "dispatch": dispatch}],
                        function_name="base", sample_workload={"N": 1}, output_elements="N",
                        preferred_hosts=("local",),
                    )
                self.assertFalse(verdict.ok)
                self.assertFalse(verdict.parity_passed)
                self.assertEqual(verdict.bug_category, "RUNNER_OR_REFERENCE_ERROR")


if __name__ == "__main__":
    unittest.main()
