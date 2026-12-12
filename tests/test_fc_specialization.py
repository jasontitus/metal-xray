"""Regression tests for PR #5: unspecialized [[function_constant]] detection, alarm suppression, and capture FC loading."""
from __future__ import annotations

import contextlib
from functools import lru_cache
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

from metal_xray import air_analyzer, chip_profiles, cli, cost_model, reporting, trace_analyzer


@lru_cache(maxsize=1)
def _has_local_xcrun_metal() -> bool:
    if sys.platform != "darwin":
        return False
    ir, _, _ = air_analyzer.compile_msl_to_air(
        "kernel void p(device int* o [[buffer(0)]]) { o[0] = 1; }",
        metal_std="metal3.1",
        allow_remote=False,
    )
    return bool(ir)


_TIERED_FC_MSL = """
#include <metal_stdlib>
using namespace metal;

constant uint CAP [[function_constant(0)]];

kernel void k_tiered_tg(
    const device float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float tg2[1024];
    threadgroup float tg4[2048];
    threadgroup float tg9[4608];
    float v = 0.0f;
    if (CAP == 2) {
        tg2[tid] = x[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tg2[(tid + 1) & 1023];
    } else if (CAP == 4) {
        tg4[tid] = x[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tg4[(tid + 1) & 2047];
    } else {
        tg9[tid] = x[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tg9[(tid + 1) & 4095];
    }
    out[tid] = v;
}

kernel void k_clean_sibling(
    const device float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    out[tid] = x[tid] * 2.0f;
}
"""

_MULTI_FC_MSL = """
#include <metal_stdlib>
using namespace metal;

constant bool HAS_BIAS [[function_constant(2)]];
constant uint RATE [[function_constant(5)]];
constant bool HAS_RATE = is_function_constant_defined(RATE);

kernel void k_multi_fc(
    device float* out [[buffer(0)]],
    const device float* bias [[buffer(1), function_constant(HAS_BIAS)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    float acc[64];
    for (uint i = 0; i < 64; ++i) acc[i] = float(tid + i);
    float v = acc[tid & 63];
    if (HAS_BIAS) v += bias[tid];
    if (HAS_RATE) v *= float(RATE);
    out[tid] = v;
}
"""


class TestFunctionConstantSpecialization(unittest.TestCase):
    def test_extract_function_constants_with_optional_default(self) -> None:
        sample = """
        constant bool HAS_BIAS [[function_constant(2)]];
        constant uint RATE [[function_constant(5)]] = 4;
        """
        fcs = air_analyzer.extract_function_constants(sample)
        self.assertEqual(
            fcs,
            [
                {"index": 2, "name": "HAS_BIAS", "type": "bool"},
                {"index": 5, "name": "RATE", "type": "uint"},
            ],
        )

    def test_air_detects_union_summed_tg_and_suppresses_false_alarms(self) -> None:
        if not _has_local_xcrun_metal():
            self.skipTest("local xcrun metal unavailable")
        ir, backend, err = air_analyzer.compile_msl_to_air(
            _TIERED_FC_MSL, metal_std="metal3.1", allow_remote=False,
        )
        self.assertIsNotNone(ir, err)

        chip = chip_profiles.resolve_chip_profile("m2_max_38c")
        prof = air_analyzer.parse_air_llvm_ir(
            ir, function_name="k_tiered_tg", backend_tag=backend,
            metal_std="metal3.1", original_msl=_TIERED_FC_MSL,
        )
        self.assertTrue(prof.unspecialized_fc)
        self.assertEqual(prof.unresolved_function_constants, [{"index": 0, "name": "CAP", "type": "uint"}])
        self.assertEqual(prof.static_tg_bytes, 30720)
        self.assertFalse(prof.eligible_for_ranking)

        # Clean sibling kernel in the exact same .metal file must NOT be tagged UNSPECIALIZED_FC.
        sib = air_analyzer.parse_air_llvm_ir(
            ir, function_name="k_clean_sibling", backend_tag=backend,
            metal_std="metal3.1", original_msl=_TIERED_FC_MSL,
        )
        self.assertFalse(sib.unspecialized_fc)
        self.assertEqual(sib.unresolved_function_constants, [])

        # Cost model must emit UNSPECIALIZED_FC and suppress TG_SRAM_OCCUPANCY_CLIFF,
        # DISJOINT_BRANCH_TG_ALIASING, EXCEEDS_THREADGROUP_MEMORY, & HIGH_LIVE_REGISTERS.
        est = cost_model.evaluate_kernel_cost(
            prof, {"threads": [128, 1, 1], "grid": [64, 1, 1]}, [{"M": 64, "N": 1024, "K": 1024}], chip,
        )
        self.assertIn("UNSPECIALIZED_FC", est.bottleneck_flags)
        self.assertFalse(any(f.startswith("TG_SRAM_OCCUPANCY_CLIFF") for f in est.bottleneck_flags))
        self.assertFalse(any(f.startswith("DISJOINT_BRANCH_TG_ALIASING") for f in est.bottleneck_flags))
        self.assertFalse(any(f.startswith("EXCEEDS_THREADGROUP_MEMORY") for f in est.bottleneck_flags))
        self.assertFalse(any(f.startswith("HIGH_LIVE_REGISTERS") for f in est.bottleneck_flags))
        self.assertFalse(est.eligible_for_ranking)

        # Reporting must tag UNSPECIALIZED_FC and suppress TG-cliff/alloca/disjoint-TG alarms.
        findings = reporting._hotspot_findings(prof.to_dict())
        self.assertTrue(any("UNSPECIALIZED_FC" in f and "fc0:CAP" in f for f in findings))
        self.assertFalse(any("TG SRAM" in f or "reclaim" in f or "alloca" in f for f in findings))

        # Once specialized with --fc 0=2, union-sum collapses to 4096 B and UNSPECIALIZED_FC clears.
        prep, info, perr = air_analyzer.prepare_msl_for_analysis(
            _TIERED_FC_MSL, metal_std="metal3.1", function_constants={0: 2},
        )
        self.assertIsNone(perr)
        self.assertIsNotNone(prep)
        ir_spec, be_spec, cerr = air_analyzer.compile_msl_to_air(prep, metal_std="metal3.1", allow_remote=False)
        self.assertIsNone(cerr)
        prof_spec = air_analyzer.parse_air_llvm_ir(
            ir_spec, function_name="k_tiered_tg", backend_tag=be_spec,
            metal_std="metal3.1", original_msl=prep,
        )
        self.assertFalse(prof_spec.unspecialized_fc)
        self.assertEqual(prof_spec.unresolved_function_constants, [])
        self.assertEqual(prof_spec.static_tg_bytes, 4096)
        self.assertTrue(prof_spec.eligible_for_ranking)

    def test_derived_is_function_constant_defined_and_partial_specialization(self) -> None:
        if not _has_local_xcrun_metal():
            self.skipTest("local xcrun metal unavailable")
        ir, backend, err = air_analyzer.compile_msl_to_air(
            _MULTI_FC_MSL, metal_std="metal3.1", allow_remote=False,
        )
        self.assertIsNotNone(ir, err)

        prof = air_analyzer.parse_air_llvm_ir(
            ir, function_name="k_multi_fc", backend_tag=backend,
            metal_std="metal3.1", original_msl=_MULTI_FC_MSL,
        )
        self.assertTrue(prof.unspecialized_fc)
        self.assertEqual([c["index"] for c in prof.unresolved_function_constants], [2, 5])

        # Specialize only fc2 -> fc5 (and HAS_RATE = is_function_constant_defined(RATE)) must remain unresolved!
        prep, _, perr = air_analyzer.prepare_msl_for_analysis(
            _MULTI_FC_MSL, metal_std="metal3.1", function_constants={2: True},
        )
        self.assertIsNone(perr)
        self.assertIn("is_function_constant_defined(RATE)", prep)
        ir_part, be_part, cerr = air_analyzer.compile_msl_to_air(prep, metal_std="metal3.1", allow_remote=False)
        self.assertIsNone(cerr)
        prof_part = air_analyzer.parse_air_llvm_ir(
            ir_part, function_name="k_multi_fc", backend_tag=be_part,
            metal_std="metal3.1", original_msl=prep,
        )
        self.assertTrue(prof_part.unspecialized_fc)
        self.assertEqual([c["index"] for c in prof_part.unresolved_function_constants], [5])

        # Inactive #if 0 [[function_constant]] must NOT taint a clean compiled kernel.
        inactive_fc_msl = """
        #include <metal_stdlib>
        using namespace metal;
        #if 0
        constant uint SIZE [[function_constant(0)]];
        #else
        constant constexpr uint SIZE = 32;
        #endif
        kernel void k_inactive(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
            out[tid] = SIZE;
        }
        """
        ir_inact, be_inact, ierr = air_analyzer.compile_msl_to_air(
            inactive_fc_msl, metal_std="metal3.1", allow_remote=False,
        )
        self.assertIsNone(ierr)
        prof_inact = air_analyzer.parse_air_llvm_ir(
            ir_inact, function_name="k_inactive", backend_tag=be_inact,
            metal_std="metal3.1", original_msl=inactive_fc_msl,
        )
        self.assertFalse(prof_inact.unspecialized_fc)
        self.assertEqual(prof_inact.unresolved_function_constants, [])

        # Multi-way ternary/switch derived constant in _GLOBAL__sub_I must propagate taint to kernel,
        # while a clean sibling kernel in the same TU stays untainted.
        switch_fc_msl = """
        #include <metal_stdlib>
        using namespace metal;
        constant uint MODE [[function_constant(3)]];
        constant uint TILE = (MODE == 1) ? 64u : ((MODE == 2) ? 128u : ((MODE == 3) ? 256u : 32u));
        constant uint CLEAN_CONST = 16u;
        kernel void k_switch_derived(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
            out[tid] = TILE;
        }
        kernel void k_switch_clean(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
            out[tid] = CLEAN_CONST;
        }
        """
        ir_sw, be_sw, sw_err = air_analyzer.compile_msl_to_air(
            switch_fc_msl, metal_std="metal3.1", allow_remote=False,
        )
        self.assertIsNone(sw_err)
        prof_sw = air_analyzer.parse_air_llvm_ir(
            ir_sw, function_name="k_switch_derived", backend_tag=be_sw,
            metal_std="metal3.1", original_msl=switch_fc_msl,
        )
        self.assertTrue(prof_sw.unspecialized_fc)
        self.assertEqual([c["index"] for c in prof_sw.unresolved_function_constants], [3])
        prof_sw_clean = air_analyzer.parse_air_llvm_ir(
            ir_sw, function_name="k_switch_clean", backend_tag=be_sw,
            metal_std="metal3.1", original_msl=switch_fc_msl,
        )
        self.assertFalse(prof_sw_clean.unspecialized_fc)
        self.assertEqual(prof_sw_clean.unresolved_function_constants, [])

        # Synthetic multi-line LLVM IR `switch ... [\n ...\n ]` in `_GLOBAL__sub_I` must also propagate taint.
        multiline_switch_ir = """
define internal void @_GLOBAL__sub_I_test.metal() {
entry:
  %0 = load i32, i32 addrspace(2)* @.MTL_FC_INIT_7, align 4
  switch i32 %0, label %sw.default [
    i32 17, label %sw.bb1
    i32 131, label %sw.bb2
  ]
sw.bb1:
  store i32 64, i32 addrspace(2)* @_ZL4TILE, align 4
  br label %sw.epilog
sw.bb2:
  store i32 128, i32 addrspace(2)* @_ZL4TILE, align 4
  br label %sw.epilog
sw.default:
  store i32 32, i32 addrspace(2)* @_ZL4TILE, align 4
  br label %sw.epilog
sw.epilog:
  store i32 16, i32 addrspace(2)* @_ZL5CLEAN, align 4
  ret void
}
define void @k_ml_sw(i32 addrspace(1)* %out) {
entry:
  %v = load i32, i32 addrspace(2)* @_ZL4TILE, align 4
  store i32 %v, i32 addrspace(1)* %out, align 4
  ret void
}
define void @k_ml_clean(i32 addrspace(1)* %out) {
entry:
  %v = load i32, i32 addrspace(2)* @_ZL5CLEAN, align 4
  store i32 %v, i32 addrspace(1)* %out, align 4
  ret void
}
!air.kernel = !{!0, !2}
!air.function_constants = !{!4}
!0 = !{void (i32 addrspace(1)*)* @k_ml_sw, !1, !1}
!1 = !{}
!2 = !{void (i32 addrspace(1)*)* @k_ml_clean, !1, !1}
!4 = !{i32 addrspace(2)* @.MTL_FC_INIT_7, !"uint", !"SPARSE_MODE", i32 7}
"""
        prof_ml = air_analyzer.parse_air_llvm_ir(multiline_switch_ir, function_name="k_ml_sw")
        self.assertTrue(prof_ml.unspecialized_fc)
        self.assertEqual(prof_ml.unresolved_function_constants, [{"index": 7, "name": "SPARSE_MODE", "type": "uint"}])
        prof_ml_clean = air_analyzer.parse_air_llvm_ir(multiline_switch_ir, function_name="k_ml_clean")
        self.assertFalse(prof_ml_clean.unspecialized_fc)

    def test_decode_capture_function_constants_and_per_kernel_fc_json(self) -> None:
        bf16_2_5 = struct.pack("<f", 2.5)[2:]  # upper 16 bits of IEEE754 2.5f
        manifest = {
            "pipelines": [
                {
                    "id": "p_unused",
                    "function": "k_tiered_tg",
                    "constants": [{"index": 0, "type": 33, "hex": struct.pack("<I", 9).hex()}],
                },
                {
                    "id": "p_hot",
                    "function": "k_tiered_tg",
                    "constants": [{"index": 0, "type": 33, "hex": struct.pack("<I", 4).hex()}],
                },
                {
                    "id": "p1",
                    "function": "k_multi_fc",
                    "constants": [
                        {"index": 2, "type": 53, "hex": struct.pack("<?", True).hex()},
                        {"index": 5, "type": 33, "hex": struct.pack("<I", 8).hex()},
                        {"index": 7, "type": 121, "hex": bf16_2_5.hex()},
                    ],
                },
            ],
            "steps": [{"pipeline": "p_hot"}, {"pipeline": "p_hot"}, {"pipeline": "p1"}],
        }
        decoded = trace_analyzer.decode_capture_function_constants(manifest)
        self.assertEqual(decoded, {"k_tiered_tg": {0: 4}, "k_multi_fc": {2: True, 5: 8, 7: 2.5}})

        with self.assertRaises(ValueError):
            trace_analyzer.decode_capture_function_constants({
                "pipelines": [{"id": "p0", "function": "k_nan", "constants": [{"index": 0, "type": 3, "hex": "0000c07f"}]}]
            })
        with self.assertRaises(ValueError):
            trace_analyzer.decode_capture_function_constants("   ")

        # Per-kernel --fc-json glob support
        g_fc, pk_fc = trace_analyzer.parse_trace_function_constants(
            fc_items=None,
            fc_json={"k_tiered*": {"0": 2}, "k_multi*": {"2": False, "5": 16}},
        )
        self.assertEqual(g_fc, {})
        self.assertEqual(pk_fc, {"k_tiered*": {0: 2}, "k_multi*": {2: False, 5: 16}})

    def test_analyze_trace_unspecialized_skips_pso_and_capture_fc_specializes(self) -> None:
        if not _has_local_xcrun_metal():
            self.skipTest("local xcrun metal unavailable")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tiered.metal").write_text(_TIERED_FC_MSL, encoding="utf-8")
            trace_json = root / "shader-profile.json"
            trace_json.write_text(
                json.dumps({
                    "total_seconds": 0.1,
                    "kernels": [
                        {"name": "k_tiered_tg", "share": 0.7, "seconds": 0.07, "samples": 100},
                        {"name": "k_clean_sibling", "share": 0.3, "seconds": 0.03, "samples": 100},
                    ],
                }),
                encoding="utf-8",
            )
            cap_json = root / "capture.json"
            cap_json.write_text(
                json.dumps({
                    "pipelines": [
                        {
                            "id": "p0",
                            "function": "k_tiered_tg",
                            "constants": [{"index": 0, "type": 33, "hex": struct.pack("<I", 2).hex()}],
                        }
                    ]
                }),
                encoding="utf-8",
            )

            # 1) Unspecialized analyze-trace --reflect-pso: skips bogus PSO reflection on k_tiered_tg,
            #    runs PSO reflection normally on k_clean_sibling.
            fake_pso = {
                "ok": True,
                "device": {"name": "Apple M2 Max", "apple8": True},
                "results": [{
                    "ok": True,
                    "pso_max_threads_per_tg": 1024,
                    "pso_static_tg_bytes": 4096,
                    "evidence": [{"compile_options": {"metal_std": "metal3.1", "fast_math": True, "defines": []}}],
                }],
            }
            with mock.patch.object(trace_analyzer, "reflect_pso_local", return_value=fake_pso) as m_pso:
                rep = trace_analyzer.analyze_trace_hotspots(
                    trace_json, [root], chip_id="m2_max_38c", reflect_pso=True, allow_remote=False, summary_only=True,
                )
            self.assertEqual(rep["unspecialized_fc_count"], 1)
            h_tiered, h_clean = rep["hotspots"]
            self.assertEqual(h_tiered["fc_status"], "UNSPECIALIZED_FC")
            self.assertEqual(h_tiered["pso_skipped_reason"], "UNSPECIALIZED_FC")
            self.assertTrue(h_tiered["air"]["unspecialized_fc"])
            self.assertEqual(h_clean["fc_status"], "NONE")
            self.assertEqual(m_pso.call_count, 1)
            self.assertEqual(m_pso.call_args.kwargs["function_name"], "k_clean_sibling")

            md = reporting.format_trace_analysis_report(rep, fmt="markdown")
            self.assertIn("UNSPECIALIZED_FC", md)
            self.assertIn("(unspec FC)", md)
            self.assertNotIn(">16 KiB = 1 TG/core", md)

            # 2) With --capture-fc manifest: pulls live MTLFunctionConstantValues, specializes to 4096 B,
            #    and reflects PSO on BOTH kernels!
            with mock.patch.object(trace_analyzer, "reflect_pso_local", return_value=fake_pso) as m_pso2:
                rep_cap = trace_analyzer.analyze_trace_hotspots(
                    trace_json, [root], chip_id="m2_max_38c", capture_fc=cap_json, reflect_pso=True, allow_remote=False, summary_only=True,
                )
            self.assertEqual(rep_cap["unspecialized_fc_count"], 0)
            h_tiered_cap = rep_cap["hotspots"][0]
            self.assertEqual(h_tiered_cap["fc_status"], "SPECIALIZED")
            self.assertEqual(h_tiered_cap["fc_source"], "capture")
            self.assertEqual(h_tiered_cap["air"]["static_tg_bytes"], 4096)
            self.assertEqual(h_tiered_cap["air"]["pso_static_tg_bytes"], 4096)
            self.assertEqual(m_pso2.call_count, 2)

    def test_cli_analyze_skips_unspecialized_pso_and_renders_note(self) -> None:
        if not _has_local_xcrun_metal():
            self.skipTest("local xcrun metal unavailable")

        with tempfile.TemporaryDirectory() as td:
            msl = Path(td) / "tiered.metal"
            msl.write_text(_TIERED_FC_MSL, encoding="utf-8")
            cap_json = Path(td) / "capture.json"
            cap_json.write_text(
                json.dumps({
                    "pipelines": [{"id": "p0", "function": "k_tiered_tg", "constants": [{"index": 0, "type": 33, "hex": struct.pack("<I", 2).hex()}]}]
                }),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with mock.patch.object(cli, "reflect_pso_local") as m_pso, contextlib.redirect_stdout(buf):
                rc = cli.main([
                    "analyze", str(msl), "--function", "k_tiered_tg", "--chip", "m2_max_38c",
                    "--reflect-pso", "--offline", "--format", "markdown",
                ])
            self.assertEqual(rc, 0)
            m_pso.assert_not_called()
            out = buf.getvalue()
            self.assertIn("UNSPECIALIZED_FC", out)
            self.assertIn("skipped (UNSPECIALIZED_FC", out)
            self.assertIn("--fc 0=<val>", out)

            buf2 = io.StringIO()
            fake_pso = {
                "ok": True,
                "device": {"name": "Apple M2 Max", "apple8": True},
                "results": [{
                    "ok": True,
                    "pso_max_threads_per_tg": 1024,
                    "pso_static_tg_bytes": 4096,
                    "evidence": [{"compile_options": {"metal_std": "metal3.1", "fast_math": True, "defines": []}}],
                }],
            }
            with mock.patch.object(cli, "reflect_pso_local", return_value=fake_pso) as m_pso2, contextlib.redirect_stdout(buf2):
                rc2 = cli.main([
                    "analyze", str(msl), "--function", "k_tiered_tg", "--chip", "m2_max_38c",
                    "--capture-fc", str(cap_json), "--reflect-pso", "--offline", "--summary",
                ])
            self.assertEqual(rc2, 0)
            m_pso2.assert_called_once()
            parsed2 = json.loads(buf2.getvalue())
            self.assertEqual(parsed2["summary"]["static_tg_bytes"], 4096)


if __name__ == "__main__":
    unittest.main()
