"""Deterministic evidence-boundary tests; no compiler, network or GPU required."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import air_analyzer as air
from metal_xray.chip_profiles import resolve_chip_profile
from metal_xray.cost_model import (
    compare_kernels_static,
    eval_grid_dim,
    eval_grid_dim_checked,
    eval_grid_dim_strict,
    evaluate_kernel_cost,
    render_compact_turn2_digest,
    render_synthesis_dossier,
)
from metal_xray.fusion_planner import OpNode, SubgraphDAG, TensorEdge, plan_subgraph_fusion


SOURCE = "kernel void selected() {}"
IR = 'target triple = "air64-apple-macosx"\ndefine void @selected() {\nentry:\n  ret void\n}\n'
TOOLCHAIN = {
    "compiler_path": "/toolchain/metal",
    "compiler_version": "test compiler 1",
    "compiler_sha256": "a" * 64,
    "sdk_path": "/sdk",
    "sdk_version": "27.0",
    "sdk_build": "test-sdk-build",
}
DISPATCH = {"threads": [32, 1, 1], "grid": [1, 1, 1]}


class StaticEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        env = patch.dict(os.environ, {"METAL_XRAY_CACHE_DIR": directory.name, "METAL_XRAY_NO_REMOTE": "1"})
        env.start()
        self.addCleanup(env.stop)
        identity = patch.object(air, "_toolchain_identity", return_value=dict(TOOLCHAIN))
        identity.start()
        self.addCleanup(identity.stop)
        self._real_local_preprocess = air._run_single_local_preprocess
        preprocessor = patch.object(
            air, "_run_single_local_preprocess", side_effect=lambda code, standard, **kwargs: (code, None)
        )
        preprocessor.start()
        self.addCleanup(preprocessor.stop)

    def compile_profile(self, source: str = SOURCE, standard: str = "metal3.1") -> air.AIRKernelProfile:
        with patch.object(air, "_run_single_local_xcrun", return_value=(IR, None)):
            text, backend, error = air.compile_msl_to_air(source, metal_std=standard, allow_remote=False)
        self.assertIsNone(error)
        return air.parse_air_llvm_ir(text, function_name="selected", backend_tag=backend, original_msl=source)

    def test_missing_explicit_function_never_selects_another(self) -> None:
        with self.assertRaisesRegex(ValueError, "absent"):
            air.parse_air_llvm_ir(IR, function_name="missing")
        fallback = air.analyze_msl_source_fallback(SOURCE, "missing")
        self.assertEqual(fallback.function_name, "missing")
        self.assertFalse(fallback.available)
        self.assertFalse(fallback.eligible_for_ranking)
        self.assertTrue(any("absent" in message for message in fallback.limitations))

    def test_ambiguous_air_requires_exact_selection(self) -> None:
        combined = IR + "define void @other() {\n  ret void\n}\n"
        with self.assertRaisesRegex(ValueError, "exact AIR function"):
            air.parse_air_llvm_ir(combined)
        self.assertEqual(air.parse_air_llvm_ir(combined, function_name="other").function_name, "other")

    def test_unknown_chip_is_not_a_family_substring_guess(self) -> None:
        for name in ("m5_typo", "unknown-studio", "m3", "", "   "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve_chip_profile(name)
        self.assertEqual(resolve_chip_profile("apple9").chip_id, "m4_pro_14c")

    def test_requested_standard_is_never_downgraded(self) -> None:
        def compiler(command, **kwargs):
            if "-std=metal4.0" in command:
                return subprocess.CompletedProcess(command, 1, "", "unsupported metal4.0")
            return subprocess.CompletedProcess(command, 0, IR, "")

        with patch.object(air.subprocess, "run", side_effect=compiler):
            text, backend, error = air.compile_msl_to_air(SOURCE, metal_std="metal4.0", allow_remote=False)
        self.assertIsNone(text)
        self.assertEqual(str(backend), "compile_failed")
        self.assertIn("unsupported metal4.0", error)
        self.assertEqual(backend.provenance["requested_metal_std"], "metal4.0")
        self.assertEqual(backend.provenance["effective_metal_std"], "metal4.0")
        fallback = air.analyze_msl_source_fallback(SOURCE, "selected", backend_tag=backend, compile_error=error)
        self.assertFalse(fallback.eligible_for_ranking)
        self.assertEqual(fallback.compile_provenance["toolchain"], TOOLCHAIN)
        self.assertIn(error, fallback.limitations)

    def test_failed_compilation_does_not_poison_future_success(self) -> None:
        with patch.object(air, "_run_single_local_xcrun", side_effect=[(None, "temporary compiler failure"), (IR, None)]):
            first = air.compile_msl_to_air(SOURCE, allow_remote=False)
            second = air.compile_msl_to_air(SOURCE, allow_remote=False)
        self.assertIsNone(first[0])
        self.assertIsNotNone(second[0])
        self.assertTrue(air.parse_air_llvm_ir(second[0]).eligible_for_ranking)

    def test_include_changes_with_preserved_mtime_cannot_reuse_air(self) -> None:
        header = self.directory / "shape.h"
        header.write_text("7", encoding="utf-8")
        timestamp = header.stat().st_mtime_ns
        source = f'#include "{header}"\n{SOURCE}'

        def compiler(code, standard):
            value = header.read_text(encoding="utf-8")
            return IR.replace("  ret void", f"  %extent = add i32 {value}, 0\n  ret void"), None

        with patch.object(air, "_run_single_local_xcrun", side_effect=compiler):
            before = air.compile_msl_to_air(source, allow_remote=False)
            header.write_text("9", encoding="utf-8")
            os.utime(header, ns=(timestamp, timestamp))
            after = air.compile_msl_to_air(source, allow_remote=False)
        self.assertIn("add i32 7", before[0])
        self.assertIn("add i32 9", after[0])
        self.assertFalse(after[1].provenance["dependencies"]["tracked"])
        self.assertFalse(after[1].provenance["cache_eligible"])

    def test_compiler_identity_change_invalidates_cached_air(self) -> None:
        replacement = IR.replace("selected", "replacement")
        with patch.object(air, "_run_single_local_xcrun", side_effect=[(IR, None), (replacement, None)]):
            before = air.compile_msl_to_air(SOURCE, allow_remote=False)
            with patch.object(air, "_toolchain_identity", return_value={**TOOLCHAIN, "compiler_sha256": "b" * 64}):
                after = air.compile_msl_to_air(SOURCE, allow_remote=False)
        self.assertEqual(air.parse_air_llvm_ir(before[0]).function_name, "selected")
        self.assertEqual(air.parse_air_llvm_ir(after[0]).function_name, "replacement")
        self.assertFalse(after[1].provenance["cache_hit"])

    def test_provenance_and_specialization_survive_cache_reuse(self) -> None:
        first = self.compile_profile()
        with patch.object(air, "_run_single_local_xcrun", side_effect=AssertionError("unexpected compiler invocation")):
            text, backend, error = air.compile_msl_to_air(SOURCE, metal_std="metal3.1", allow_remote=False)
        second = air.parse_air_llvm_ir(text, backend_tag=backend, original_msl=SOURCE)
        self.assertIsNone(error)
        self.assertTrue(second.compile_provenance["cache_hit"])
        self.assertEqual(first.specialization_identity, second.specialization_identity)
        self.assertEqual(second.compile_provenance["toolchain"], TOOLCHAIN)
        self.assertIn("-std=metal3.1", second.compile_provenance["options"])
        with self.assertRaisesRegex(ValueError, "source identity"):
            air.parse_air_llvm_ir(text, original_msl=SOURCE + " // different specialization")

    def test_unresolved_constants_are_not_rankable(self) -> None:
        profile = self.compile_profile("constant uint SIZE [[function_constant(0)]];\n" + SOURCE)
        self.assertTrue(profile.available)
        self.assertFalse(profile.eligible_for_ranking)

    def test_hidden_function_constants_fail_closed(self) -> None:
        sources = (
            "constant uint SIZE [[/* gap */ function_constant /* gap */ (0)]];\n" + SOURCE,
            "constant uint SIZE [[function_\\\nconstant(0)]];\n" + SOURCE,
            "#define ATTRIBUTE function_constant\nconstant uint SIZE [[ATTRIBUTE(0)]];\n" + SOURCE,
            '#include "constants.h"\n' + SOURCE,
            '%:include "constants.h"\n' + SOURCE,
        )
        for source in sources:
            with self.subTest(source=source):
                profile = self.compile_profile(source)
                self.assertTrue(profile.available)
                self.assertFalse(profile.eligible_for_ranking)
                self.assertIn(profile.specialization_identity["function_constants"], ("unresolved", "unavailable"))

    def test_preprocessed_active_and_inactive_constants_control_eligibility(self) -> None:
        cases = (
            (
                "#define ATTR function_constant\nconstant uint SIZE [[ATTR(0)]];\n" + SOURCE,
                "constant uint SIZE [[function_constant(0)]];\n" + SOURCE,
                False,
            ),
            (
                "#if 0\nconstant uint SIZE [[function_constant(0)]];\n#endif\n" + SOURCE,
                SOURCE,
                True,
            ),
            (
                "#include <metal_stdlib>\n#define XRAY_WIDTH 32\n" + SOURCE,
                "namespace metal { typedef unsigned int uint; }\n" + SOURCE,
                True,
            ),
            (
                "/* function_constant(0) */\n" + SOURCE,
                "/* function_constant(0) */\n" + SOURCE,
                True,
            ),
        )
        for source, preprocessed, eligible in cases:
            with self.subTest(source=source):
                with patch.object(air, "_run_single_local_preprocess", return_value=(preprocessed, None)):
                    profile = self.compile_profile(source)
                self.assertEqual(profile.eligible_for_ranking, eligible)
                evidence = profile.compile_provenance["specialization_evidence"]
                self.assertEqual(evidence["origin"], "compiler_preprocessor")
                self.assertIsNotNone(evidence["preprocessed_sha256"])
                self.assertEqual(profile.specialization_identity["preprocessed_sha256"], evidence["preprocessed_sha256"])
                self.assertIn("-E", profile.compile_provenance["preprocessing_options"])
                self.assertIn("-P", profile.compile_provenance["preprocessing_options"])

    def test_failed_preprocessing_keeps_compiled_air_unrankable(self) -> None:
        with patch.object(air, "_run_single_local_preprocess", return_value=(None, "missing include")):
            profile = self.compile_profile()
        self.assertTrue(profile.available)
        self.assertFalse(profile.eligible_for_ranking)
        self.assertFalse(profile.compile_provenance["cache_eligible"])
        self.assertTrue(any("missing include" in limitation for limitation in profile.limitations))

    def test_remote_preprocessing_preserves_active_constant_evidence(self) -> None:
        source = "#include <metal_stdlib>\n#define XRAY_SIZE 32\n" + SOURCE
        cases = (
            (SOURCE, True),
            ("constant uint SIZE [[function_constant(0)]];\n" + SOURCE, False),
            (None, False),
        )
        for preprocessed, eligible in cases:
            with self.subTest(preprocessed=preprocessed):
                def remote_compiler(command, **kwargs):
                    if "-E" in command:
                        if preprocessed is None or not {"-P", "-O2", "-std=metal3.2"}.issubset(command):
                            return subprocess.CompletedProcess(command, 1, "", "preprocessing unavailable")
                        return subprocess.CompletedProcess(command, 0, preprocessed, "")
                    if "-emit-llvm" in command:
                        return subprocess.CompletedProcess(command, 0, IR, "")
                    return subprocess.CompletedProcess(command, 0, "fixture-toolchain", "")

                def transport(command, **kwargs):
                    output = io.StringIO()
                    script = shlex.split(command[-1])[-1]
                    with patch("sys.stdin", io.StringIO(kwargs["input"])), redirect_stdout(output):
                        with patch.object(air.subprocess, "run", side_effect=remote_compiler):
                            exec(script, {"__name__": "__main__"})
                    return subprocess.CompletedProcess(command, 0, output.getvalue(), "")

                with patch.dict(os.environ, {"METAL_XRAY_NO_REMOTE": "0"}):
                    with patch.object(air, "_toolchain_identity", return_value={}):
                        with patch.object(air, "_select_polite_remote_host", return_value=["fixture-host"]):
                            with patch.object(air.subprocess, "run", side_effect=transport):
                                text, backend, error = air.compile_msl_to_air(source, metal_std="metal3.2")
                self.assertIsNone(error)
                profile = air.parse_air_llvm_ir(text, original_msl=source, backend_tag=backend)
                self.assertEqual(profile.eligible_for_ranking, eligible)
                evidence = profile.compile_provenance["specialization_evidence"]
                self.assertEqual(evidence["origin"], "compiler_preprocessor")
                self.assertEqual(evidence["preprocessed_sha256"] is not None, preprocessed is not None)

    def test_cache_rejects_valid_ir_with_mismatched_compilation_identity(self) -> None:
        self.compile_profile()
        cache_file = next((self.directory / "air_ir").glob("*.json"))
        original = json.loads(cache_file.read_text(encoding="utf-8"))
        for field, replacement in (("effective_metal_std", "metal4.0"), ("source_sha256", "different-source"), ("toolchain", {})):
            with self.subTest(field=field):
                cached = {**original, "provenance": {**original["provenance"], field: replacement}}
                cache_file.write_text(json.dumps(cached), encoding="utf-8")
                changed_ir = IR.replace("  ret void", "  %new = add i32 1, 2\n  ret void")
                with patch.object(air, "_run_single_local_xcrun", return_value=(changed_ir, None)):
                    text, backend, error = air.compile_msl_to_air(SOURCE, metal_std="metal3.1", allow_remote=False)
                self.assertIsNone(error)
                self.assertIn("%new = add", text)
                self.assertFalse(backend.provenance["cache_hit"])

    def test_dispatch_dimension_containers_are_not_guessed(self) -> None:
        profile = self.compile_profile()
        for field in ("threads", "grid"):
            for invalid in ("128", 128, None, [], (), {}):
                with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, "lists or tuples"):
                    evaluate_kernel_cost(profile, {**DISPATCH, field: invalid}, [{"N": 64}], "m5_max_40c")
        estimate = evaluate_kernel_cost(profile, {"threads": (32,), "grid": (1,)}, [{"N": 64}], "m5_max_40c")
        self.assertTrue(estimate.eligible_for_ranking)

    def test_newer_metal_language_does_not_imply_tensor_hardware(self) -> None:
        profile = self.compile_profile(standard="metal4.1")
        estimate = evaluate_kernel_cost(profile, DISPATCH, [{"N": 64}], "m2_max_38c")
        self.assertTrue(estimate.eligible_for_ranking, estimate.bottleneck_flags)
        self.assertIn("METAL_LANGUAGE_REQUIRES_RUNTIME_VALIDATION", estimate.bottleneck_flags)
        self.assertFalse(estimate.measured)

        profile.metal4_tensor_ops = 1
        tensor_estimate = evaluate_kernel_cost(profile, DISPATCH, [{"N": 64}], "m2_max_38c")
        self.assertFalse(tensor_estimate.eligible_for_ranking)
        self.assertIn("UNSUPPORTED_METAL4_TENSOR", tensor_estimate.bottleneck_flags)

    def test_cross_chip_dossier_uses_matching_standards_in_either_order(self) -> None:
        for chips in (["m5_max_40c", "m4_pro_14c"], ["m4_pro_14c", "m5_max_40c"]):
            with self.subTest(chips=chips):
                with patch.object(air, "_run_single_local_xcrun", return_value=(IR, None)):
                    dossier = render_synthesis_dossier(SOURCE, DISPATCH, [{"N": 64}], chips, require_available=True)
                for chip_name in chips:
                    standard = resolve_chip_profile(chip_name).metal_std
                    evidence = next(line for line in dossier.splitlines() if line.startswith(f"Evidence [{chip_name}]"))
                    self.assertIn(f"standard={standard}", evidence)
                    self.assertIn("AVAILABLE", evidence)

    def test_dispatch_expressions_fail_closed(self) -> None:
        for expression in ("MYSTERY / 32", "ceil_div(N, 0)", "N / 0", "N.__class__", "__import__('os')", "1.5", "", "-1", "0", "(float)N / 32"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                eval_grid_dim_strict(expression, {"N": 64})
        with self.assertRaises(ValueError):
            eval_grid_dim("MYSTERY", {"N": 64})
        self.assertEqual(eval_grid_dim_checked("MYSTERY", {"N": 64})[1], ["MYSTERY"])
        self.assertEqual(eval_grid_dim_strict("N", {"N": 0}, allow_zero=True), 0)
        self.assertEqual(eval_grid_dim_strict("(N > 0) ? ((uint)(N + 63u) / 64u) : 1u", {"N": 1000}), 16)
        self.assertEqual(eval_grid_dim_strict("ceil_div(N, 32)", {"N": 33}), 2)

    def test_dispatch_boolean_operators_short_circuit(self) -> None:
        cases = (
            ("(N == 0 || 32 / N > 0) ? 1 : 2", 0, 1),
            ("(N != 0 && 32 / N > 0) ? 1 : 2", 0, 2),
            ("(N == 0 || 32 / N > 0) ? 1 : 2", 64, 2),
            ("(N != 0 && 32 / N > 0) ? 1 : 2", 16, 1),
        )
        for expression, n, expected in cases:
            with self.subTest(expression=expression, n=n):
                self.assertEqual(eval_grid_dim_strict(expression, {"N": n}), expected)
        for expression in ("(N != 0 || 32 / N > 0) ? 1 : 2", "(N == 0 && 32 / N > 0) ? 1 : 2"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                eval_grid_dim_strict(expression, {"N": 0})

    def test_dispatch_bitwise_arithmetic_is_bounded(self) -> None:
        cases = {
            "(N + 31) >> 5": 3, "(N + 31) & ~31": 96,
            "1 << 5": 32, "(N | 3) ^ 1": 66,
            "(1 << 63) >> 63": 1,
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(eval_grid_dim_strict(expression, {"N": 65}), expected)
        for expression in (
            "1 << -1", "1 >> -1", "1 << 64", "1 >> 64", "1 << N", "1 >> N",
            "(1 << 63) << 63", "(18446744073709551615 * 18446744073709551615) >> 63",
            "(18446744073709551615 + 1) >> 63", "N / N",
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                eval_grid_dim_strict(expression, {"N": 1 << 128})

    def test_model_and_reflection_do_not_become_measured_evidence(self) -> None:
        profile = self.compile_profile()
        profile.pso_max_threads_per_tg = 1024
        profile.pso_static_tg_bytes = 128
        estimate = evaluate_kernel_cost(profile, DISPATCH, [{"N": 64}], "m5_max_40c")
        self.assertEqual(estimate.evidence_kind, "static_hypothesis")
        self.assertFalse(estimate.measured)
        self.assertTrue(estimate.eligible_for_ranking)
        self.assertIn("not_hardware_registers", profile.field_evidence["est_live_regs_32b"])
        self.assertIn("not_occupancy", profile.field_evidence["pso_max_threads_per_tg"])
        raw = air.parse_air_llvm_ir(IR)
        self.assertTrue(raw.available)
        self.assertFalse(raw.eligible_for_ranking)
        self.assertFalse(evaluate_kernel_cost(raw, DISPATCH, [{"N": 64}], "m5_max_40c").eligible_for_ranking)

    def test_unsupported_chip_and_unresolved_dispatch_cannot_rank(self) -> None:
        profile = self.compile_profile(standard="metal4.0")
        profile.metal4_tensor_ops = 1
        self.assertFalse(evaluate_kernel_cost(profile, DISPATCH, [{"N": 64}], "m1_mini_8c").eligible_for_ranking)
        invalid = {"threads": [32], "grid": ["UNKNOWN"]}
        self.assertFalse(evaluate_kernel_cost(profile, invalid, [{"N": 64}], "m5_max_40c").eligible_for_ranking)

    def test_failed_compiler_never_selects_a_static_winner(self) -> None:
        with patch("metal_xray.cost_model.compile_msl_to_air", return_value=(None, "compile_failed", "syntax error")):
            result = compare_kernels_static(SOURCE, DISPATCH, SOURCE + "invalid", DISPATCH, [{"N": 64}], "m5_max_40c", function_name="selected")
        self.assertIsNone(result["predicted_winner"])
        self.assertIsNone(result["predicted_speedup_a_over_b"])
        self.assertFalse(result["eligible_for_ranking"])
        self.assertIn("syntax error", result["limitations"])

    def test_dossier_availability_gate_keeps_diagnostics_separate(self) -> None:
        with patch("metal_xray.cost_model.compile_msl_to_air", return_value=(None, "compile_failed", "syntax error")):
            diagnostic = render_compact_turn2_digest(SOURCE, DISPATCH, [{"N": 64}], "m5_max_40c")
            self.assertIn("UNAVAILABLE for ranking", diagnostic)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                render_compact_turn2_digest(SOURCE, DISPATCH, [{"N": 64}], "m5_max_40c", require_available=True)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                render_synthesis_dossier(SOURCE, DISPATCH, [{"N": 64}], ["m5_max_40c"], require_available=True)

    def test_fusion_is_a_hypothesis_not_acceptance(self) -> None:
        dag = SubgraphDAG("single", 1, {
            "input": TensorEdge("input", [32], is_graph_input=True),
            "output": TensorEdge("output", [32], is_graph_output=True),
        }, [OpNode("map", "elementwise", ["input"], ["output"], 32)])
        result = plan_subgraph_fusion(dag, "m5_max_40c").to_dict()
        self.assertEqual(result["evidence_kind"], "static_hypothesis")
        self.assertFalse(result["measured"])
        self.assertFalse(result["eligible_for_acceptance"])
        self.assertTrue(any("not compiled" in text for text in result["limitations"]))

    def test_helper_traversal_folds_loop_metrics_and_handles_this_ptr(self) -> None:
        ir_with_helpers = """\
target triple = "air64-apple-macosx"
%struct.Loader = type { i8 addrspace(1)*, <4 x half> addrspace(1)* }

define internal fastcc <4 x bfloat> @"Fp4HalfLoader::load_step"(%struct.Loader* %this, ptr addrspace(1) %dst, float addrspace(2)* %cptr) {
entry:
  %local_tmp = alloca [4 x float], align 16
  %src_field = getelementptr inbounds %struct.Loader, %struct.Loader* %this, i32 0, i32 0
  %src_ptr = load i8 addrspace(1)*, i8 addrspace(1)** %src_field, align 8
  %byte_val = load i8, i8 addrspace(1)* %src_ptr, align 1
  %vec_field = getelementptr inbounds %struct.Loader, %struct.Loader* %this, i32 0, i32 1
  %vec_ptr = load <4 x half> addrspace(1)*, <4 x half> addrspace(1)** %vec_field, align 8
  %vh = load <4 x half>, <4 x half> addrspace(1)* %vec_ptr, align 8
  %cval = load float, float addrspace(2)* %cptr, align 4
  %h0 = extractelement <4 x half> %vh, i32 0
  %f0 = fpext half %h0 to float
  %f1 = fadd float %f0, %cval
  %bf0 = fptrunc float %f1 to bfloat
  %vbf = call <4 x float> @air.convert.f.v4f32.v4bf16(<4 x bfloat> undef)
  store bfloat %bf0, ptr addrspace(1) %dst, align 2
  call void @"sub::barrier_helper"(float addrspace(3)* null)
  ret <4 x bfloat> undef
}

define internal void @"sub::barrier_helper"(float addrspace(3)* %tg) {
entry:
  %tgv = load float, float addrspace(3)* %tg, align 4
  call void @air.wg.barrier(i32 2, i32 1)
  ret void
}

define void @selected(i8 addrspace(1)* %src, ptr addrspace(1) %dst, float addrspace(2)* %cptr, i32 %tid) {
entry:
  %loader = alloca [2 x float], align 8
  %this = bitcast [2 x float]* %loader to %struct.Loader*
  %f0 = getelementptr inbounds %struct.Loader, %struct.Loader* %this, i32 0, i32 0
  store i8 addrspace(1)* %src, i8 addrspace(1)** %f0, align 8
  br label %loop
loop:
  %k = phi i32 [ 0, %entry ], [ %kn, %loop ]
  %res = call fastcc <4 x bfloat> @"Fp4HalfLoader::load_step"(%struct.Loader* %this, ptr addrspace(1) %dst, float addrspace(2)* %cptr)
  %kn = add i32 %k, 1
  %cond = icmp slt i32 %kn, 16
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

!air.kernel = !{!0}
!0 = !{void (i8 addrspace(1)*, ptr addrspace(1), float addrspace(2)*, i32)* @selected, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_name", !"src", !"air.arg_type_name", !"uchar"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_name", !"dst", !"air.arg_type_name", !"ushort"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_name", !"cptr", !"air.arg_type_name", !"float"}
!6 = !{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint"}
"""
        profile = air.parse_air_llvm_ir(ir_with_helpers)
        self.assertEqual(profile.function_name, "selected")
        self.assertEqual(profile.called_helpers_analyzed, ["Fp4HalfLoader::load_step", "sub::barrier_helper"])
        self.assertEqual(profile.loop_strided_or_gather_loads, 1)
        self.assertEqual(profile.loop_vec_coalesced_loads, 1)
        self.assertEqual(profile.loop_uniform_loads, 0)
        self.assertEqual(profile.outer_global_loads, 0)
        self.assertEqual(profile.outer_global_stores, 0)
        self.assertEqual(profile.loop_global_stores, 1)
        self.assertEqual(profile.loop_store_bytes_per_iter, 2)
        self.assertEqual(profile.loop_dtype_conversions, 3)
        self.assertEqual(profile.barriers_total, 1)
        self.assertEqual(profile.barriers_in_loop, 1)
        self.assertEqual(profile.loop_tg_loads, 1)
        self.assertTrue(profile.uses_bf16)
        self.assertEqual(profile.private_alloca_bytes, 16)
        self.assertEqual(profile.field_evidence["loop_dtype_conversions"], "compiler_derived_static")
        self.assertEqual(profile.field_evidence["called_helpers_analyzed"], "compiler_derived_static")

    def test_mutual_recursion_in_helpers_terminates_safely(self) -> None:
        recursive_ir = """\
target triple = "air64-apple-macosx"
define internal i32 @helper_a(i32 %x) {
entry:
  %r = call i32 @helper_b(i32 %x)
  ret i32 %r
}
define internal i32 @helper_b(i32 %y) {
entry:
  %r = call i32 @helper_a(i32 %y)
  ret i32 %r
}
define void @selected() {
entry:
  %v = call i32 @helper_a(i32 1)
  ret void
}
!air.kernel = !{!0}
!0 = !{void ()* @selected, !1, !1}
!1 = !{}
"""
        profile = air.parse_air_llvm_ir(recursive_ir)
        self.assertEqual(profile.function_name, "selected")
        self.assertEqual(profile.called_helpers_analyzed, ["helper_a", "helper_b"])

    def test_fast_math_false_passes_flag_and_changes_cache_key(self) -> None:
        commands: list[list[str]] = []

        def fake_run(command, **kwargs):
            commands.append(list(command))
            ir_out = IR.replace("ret void", "%strict = add i32 1, 2\n  ret void") if "-fno-fast-math" in command else IR
            return subprocess.CompletedProcess(command, 0, ir_out, "")

        with patch.object(air.subprocess, "run", side_effect=fake_run):
            fast_ir, fast_backend, fast_err = air.compile_msl_to_air(SOURCE, metal_std="metal3.1", allow_remote=False)
            strict_ir, strict_backend, strict_err = air.compile_msl_to_air(
                SOURCE, metal_std="metal3.1", allow_remote=False, fast_math=False
            )
        self.assertIsNone(fast_err)
        self.assertIsNone(strict_err)
        self.assertEqual(len(commands), 2)
        self.assertNotIn("-fno-fast-math", commands[0])
        self.assertIn("-fno-fast-math", commands[1])
        self.assertTrue(fast_backend.provenance["fast_math"])
        self.assertFalse(strict_backend.provenance["fast_math"])
        self.assertIn("-fno-fast-math", strict_backend.provenance["options"])
        self.assertFalse(strict_backend.provenance["cache_hit"])
        self.assertIn("%strict = add", strict_ir)
        self.assertNotIn("%strict = add", fast_ir)

        # Second strict call hits its own separate cache entry.
        with patch.object(air.subprocess, "run", side_effect=AssertionError("expected cache hit")):
            cached_ir, cached_backend, cached_err = air.compile_msl_to_air(
                SOURCE, metal_std="metal3.1", allow_remote=False, fast_math=False
            )
        self.assertIsNone(cached_err)
        self.assertTrue(cached_backend.provenance["cache_hit"])
        self.assertFalse(cached_backend.provenance["fast_math"])
        self.assertIn("%strict = add", cached_ir)

    def test_fast_math_false_preprocessing_passes_flag_and_evaluates_fast_math_guard(self) -> None:
        guarded_source = (
            "#if !defined(__FAST_MATH__)\n"
            "constant uint STRICT_FC [[function_constant(0)]];\n"
            "#endif\n"
            + SOURCE
        )
        local_commands: list[list[str]] = []

        def fake_local_run(command, **kwargs):
            local_commands.append(list(command))
            if "-E" in command:
                if "-fno-fast-math" in command:
                    return subprocess.CompletedProcess(
                        command, 0, "constant uint STRICT_FC [[function_constant(0)]];\n" + SOURCE, ""
                    )
                return subprocess.CompletedProcess(command, 0, SOURCE, "")
            return subprocess.CompletedProcess(command, 0, IR, "")

        with patch.object(air, "_run_single_local_preprocess", side_effect=self._real_local_preprocess):
            with patch.object(air.subprocess, "run", side_effect=fake_local_run):
                fast_ir, fast_backend, fast_err = air.compile_msl_to_air(
                    guarded_source, metal_std="metal3.1", allow_remote=False, fast_math=True
                )
                strict_ir, strict_backend, strict_err = air.compile_msl_to_air(
                    guarded_source, metal_std="metal3.1", allow_remote=False, fast_math=False
                )

        self.assertIsNone(fast_err)
        self.assertIsNone(strict_err)
        preprocess_cmds = [cmd for cmd in local_commands if "-E" in cmd]
        self.assertEqual(len(preprocess_cmds), 2)
        self.assertNotIn("-fno-fast-math", preprocess_cmds[0])
        self.assertIn("-fno-fast-math", preprocess_cmds[1])
        self.assertNotIn("-fno-fast-math", fast_backend.provenance["preprocessing_options"])
        self.assertIn("-fno-fast-math", strict_backend.provenance["preprocessing_options"])

        fast_profile = air.parse_air_llvm_ir(fast_ir, original_msl=guarded_source, backend_tag=fast_backend)
        strict_profile = air.parse_air_llvm_ir(strict_ir, original_msl=guarded_source, backend_tag=strict_backend)
        self.assertTrue(fast_profile.eligible_for_ranking)
        self.assertEqual(fast_profile.compile_provenance["specialization_evidence"]["status"], "materialized_or_absent")
        self.assertFalse(strict_profile.eligible_for_ranking)
        self.assertEqual(strict_profile.compile_provenance["specialization_evidence"]["status"], "unresolved")

        # Verify remote payload and remote preprocessing also receive -fno-fast-math when fast_math=False.
        for fast_math, expected_eligible in ((True, True), (False, False)):
            with self.subTest(remote_fast_math=fast_math):
                captured_payloads: list[list[dict]] = []
                remote_preprocess_cmds: list[list[str]] = []

                def remote_compiler(command, **kwargs):
                    if "-E" in command:
                        remote_preprocess_cmds.append(list(command))
                        if "-fno-fast-math" in command:
                            return subprocess.CompletedProcess(
                                command, 0, "constant uint STRICT_FC [[function_constant(0)]];\n" + SOURCE, ""
                            )
                        return subprocess.CompletedProcess(command, 0, SOURCE, "")
                    if "-emit-llvm" in command:
                        return subprocess.CompletedProcess(command, 0, IR, "")
                    return subprocess.CompletedProcess(command, 0, "fixture-toolchain", "")

                def transport(command, **kwargs):
                    captured_payloads.append(json.loads(kwargs["input"]))
                    output = io.StringIO()
                    script = shlex.split(command[-1])[-1]
                    with patch("sys.stdin", io.StringIO(kwargs["input"])), redirect_stdout(output):
                        with patch.object(air.subprocess, "run", side_effect=remote_compiler):
                            exec(script, {"__name__": "__main__"})
                    return subprocess.CompletedProcess(command, 0, output.getvalue(), "")

                with patch.dict(os.environ, {"METAL_XRAY_NO_REMOTE": "0"}):
                    with patch.object(air, "_toolchain_identity", return_value={}):
                        with patch.object(air, "_select_polite_remote_host", return_value=["fixture-host"]):
                            with patch.object(air.subprocess, "run", side_effect=transport):
                                text, backend, error = air.compile_msl_to_air(
                                    guarded_source, metal_std="metal3.2", fast_math=fast_math
                                )
                self.assertIsNone(error)
                self.assertEqual(len(captured_payloads), 1)
                item = captured_payloads[0][0]
                self.assertEqual("-fno-fast-math" in item["preprocess_options"], not fast_math)
                self.assertEqual("-fno-fast-math" in item["options"], not fast_math)
                self.assertEqual("-fno-fast-math" in remote_preprocess_cmds[0], not fast_math)
                self.assertEqual("-fno-fast-math" in backend.provenance["preprocessing_options"], not fast_math)
                profile = air.parse_air_llvm_ir(text, original_msl=guarded_source, backend_tag=backend)
                self.assertEqual(profile.eligible_for_ranking, expected_eligible)

    def test_compile_msl_batch_to_air_deduplicates_and_compiles_misses_in_parallel(self) -> None:
        import threading

        barrier = threading.Barrier(2, timeout=3.0)
        compile_inputs: list[str] = []
        compile_threads: set[int] = set()
        lock = threading.Lock()

        src_a = "kernel void k_a() {}"
        src_b = "kernel void k_b() {}"

        def fake_subprocess_run(command, **kwargs):
            code = kwargs.get("input", "")
            if "-v" in command:
                return subprocess.CompletedProcess(command, 0, "", "Apple metal version 32023.850")
            if "-E" in command:
                return subprocess.CompletedProcess(command, 0, code, "")
            if "-emit-llvm" in command:
                with lock:
                    compile_inputs.append(code)
                    compile_threads.add(threading.get_ident())
                barrier.wait()
                fn = "k_a" if "k_a" in code else "k_b"
                ir_out = f'target triple = "air64-apple-macosx"\ndefine void @{fn}() {{\nentry:\n  ret void\n}}\n'
                return subprocess.CompletedProcess(command, 0, ir_out, "")
            return subprocess.CompletedProcess(command, 0, "", "")

        air.clear_toolchain_caches()
        with patch.object(air, "_run_single_local_preprocess", self._real_local_preprocess), \
             patch.object(air, "_DEFAULT_LOCAL_PREPROCESS", self._real_local_preprocess), \
             patch.object(air.subprocess, "run", side_effect=fake_subprocess_run) as patched_run, \
             patch.object(air, "_DEFAULT_SUBPROCESS_RUN", patched_run):
            outcomes = air.compile_msl_batch_to_air(
                [(src_a, "metal3.1"), (src_b, "metal3.1"), (src_a, "metal3.1")],
                allow_remote=False,
            )

        self.assertEqual(len(outcomes), 3)
        self.assertTrue(all(err is None and ir is not None for ir, _, err in outcomes))
        self.assertIn("@k_a()", outcomes[0][0])
        self.assertIn("@k_b()", outcomes[1][0])
        self.assertIn("@k_a()", outcomes[2][0])
        self.assertEqual(len(compile_inputs), 2, "duplicate (code, std) in batch must compile only once")
        self.assertEqual(len(compile_threads), 2, "distinct misses must compile concurrently across worker threads")


if __name__ == "__main__":
    unittest.main()
