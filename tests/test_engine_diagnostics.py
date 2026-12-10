"""Compiler-grounded diagnostics stay bounded and never invent measurements."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from metal_xray import engine_diagnostics


def air(**overrides):
    values = dict(available=True, barriers_total=3, barriers_in_loop=0, device_barriers=0,
                  est_live_regs_32b=32, bank_conflict_arrays=[], max_loop_depth=1,
                  loop_vec_coalesced_loads=0, loop_scalar_coalesced_loads=2,
                  loop_strided_or_gather_loads=2, loop_uniform_bytes_per_iter=0,
                  loop_coalesced_bytes_per_iter=4, loop_gather_bytes_per_iter=4,
                  loop_store_bytes_per_iter=4, loop_fp32_ops=6, loop_fp16_bf16_ops=2,
                  loop_tg_loads=0, loop_tg_stores=0)
    values.update(overrides)
    return SimpleNamespace(**values)


class DigestTests(unittest.TestCase):
    def test_digest_reports_compiler_counts_and_is_bounded(self):
        lines = engine_diagnostics.digest_lines({"ok": True, "air": air()})
        self.assertEqual(len(lines), 9)
        self.assertIn("total=3", lines[1])
        self.assertIn("est_32b=32", lines[2])
        self.assertIn("arrays=0", lines[3])
        self.assertEqual(lines[-2], "Bottleneck: MEMORY_COALESCING_AND_SYNC "
                                    "(vec_coalesced=0, 4B/iter scalar loads, strided_or_gather=2, "
                                    "barriers=3, regs=32)")
        self.assertTrue(lines[-1].startswith("Directive: Vectorize hot-loop loads/stores to the natural per-thread width"))
        self.assertEqual(engine_diagnostics.digest_lines({"ok": True, "air": air()}, limit=2), lines[:2])

    def test_bottleneck_tag_follows_compiler_facts(self):
        vectorized = engine_diagnostics.digest_lines({"ok": True, "air": air(
            loop_vec_coalesced_loads=4, loop_scalar_coalesced_loads=0,
            loop_strided_or_gather_loads=0, barriers_total=0, est_live_regs_32b=52)})
        self.assertTrue(vectorized[-2].startswith("Bottleneck: REGISTER_PRESSURE"))
        sync = engine_diagnostics.digest_lines({"ok": True, "air": air(
            loop_vec_coalesced_loads=4, loop_scalar_coalesced_loads=0,
            loop_strided_or_gather_loads=0, barriers_total=2, est_live_regs_32b=24)})
        self.assertTrue(sync[-2].startswith("Bottleneck: SYNCHRONIZATION"))
        device = engine_diagnostics.digest_lines({"ok": True, "air": air(
            loop_vec_coalesced_loads=4, loop_scalar_coalesced_loads=0,
            loop_strided_or_gather_loads=0, barriers_total=1, device_barriers=1)})
        self.assertTrue(device[-2].startswith("Bottleneck: DEVICE_SYNCHRONIZATION"))
        self.assertNotIn("simd_sum", device[-1])
        self.assertIn("coalesced loads", device[-2])

    def test_unavailable_evidence_is_one_honest_line(self):
        self.assertEqual(engine_diagnostics.digest_lines({"ok": False, "error": "boom"}),
                         ["AIR unavailable: boom"])

    def test_bank_conflict_arrays_are_counted_not_claimed(self):
        lines = engine_diagnostics.digest_lines({"ok": True, "air": air(bank_conflict_arrays=[1, 2])})
        self.assertIn("arrays=2", lines[3])
        self.assertEqual(engine_diagnostics.air_facts({"ok": True, "air": air(bank_conflict_arrays=[1, 2])}),
                         {"bank_conflicts": 2, "barriers_total": 3, "barriers_in_loop": 0,
                          "device_barriers": 0, "threadgroup_barriers": 3})
        self.assertIsNone(engine_diagnostics.air_facts({"ok": False, "error": "boom"}))


class CompileTests(unittest.TestCase):
    def test_compiler_failure_surfaces_first_error(self):
        completed = SimpleNamespace(returncode=1, stdout="", stderr="file:1:9: error: expected ';'")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.metal"
            source.write_text("kernel void k() {}")
            with patch.object(engine_diagnostics.subprocess, "run", return_value=completed):
                result = engine_diagnostics.air_evidence(source, include_dirs=[directory],
                                                         function="k", metal_std="metal3.1")
        self.assertFalse(result["ok"])
        self.assertIn("expected ';'", result["error"])

    def test_parsed_air_is_returned_with_explicit_include_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.metal"
            source.write_text("kernel void k() {}")
            completed = SimpleNamespace(returncode=0, stdout="define void @k()", stderr="")
            with patch.object(engine_diagnostics.subprocess, "run", return_value=completed) as run, \
                    patch.object(engine_diagnostics, "parse_air_llvm_ir", return_value=air()):
                result = engine_diagnostics.air_evidence(source, include_dirs=[directory],
                                                         function="k", metal_std="metal3.1")
        self.assertTrue(result["ok"])
        command = run.call_args[0][0]
        self.assertIn("-std=metal3.1", command)
        self.assertIn("-I" + str(Path(directory).resolve()), command)

    def test_header_overlay_translation_unit_and_defines_are_passed_safely(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            header = root / "kernel.h"
            header.write_text("template<typename T> kernel void k() {}\n")
            tu = root / "kernel.metal"
            tu.write_text('#include "sub/kernel.h"\n')
            completed = SimpleNamespace(returncode=0, stdout="define void @k()", stderr="")
            with patch.object(engine_diagnostics.subprocess, "run", return_value=completed) as run, \
                    patch.object(engine_diagnostics, "parse_air_llvm_ir", return_value=air()):
                result = engine_diagnostics.air_evidence(
                    header, include_dirs=[directory], function="k", metal_std="metal3.1",
                    translation_unit=tu, target_file="sub/kernel.h", defines=["BM=16"])
                self.assertTrue(result["ok"])
                command = run.call_args[0][0]
                self.assertTrue(command[-1].endswith("/_tu/kernel.metal"))
                self.assertNotEqual(command[-1], str(tu.resolve()))
                self.assertIn("-DBM=16", command)
                inc = [arg for arg in command if arg.startswith("-I")]
                self.assertEqual(len(inc), 2)
                self.assertEqual(inc[1], "-I" + str(root.resolve()))

                header_direct = engine_diagnostics.air_evidence(
                    header, include_dirs=[directory], function="k", metal_std="metal3.1")
                self.assertTrue(header_direct["ok"])
                self.assertIn("-x", run.call_args[0][0])
                self.assertIn("metal", run.call_args[0][0])

            bad_pair = engine_diagnostics.air_evidence(
                header, include_dirs=[directory], function="k", metal_std="metal3.1",
                translation_unit=tu)
            self.assertFalse(bad_pair["ok"])
            bad_target = engine_diagnostics.air_evidence(
                header, include_dirs=[directory], function="k", metal_std="metal3.1",
                translation_unit=tu, target_file="../escape.h")
            self.assertFalse(bad_target["ok"])
            bad_define = engine_diagnostics.air_evidence(
                header, include_dirs=[directory], function="k", metal_std="metal3.1",
                defines=["FOO;rm -rf /"])
            self.assertFalse(bad_define["ok"])

if __name__ == "__main__":
    unittest.main()
