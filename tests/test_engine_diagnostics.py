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

    def test_dtype_conversion_bottleneck_and_compact_sibling_helpers_layout(self):
        conv_air = air(
            loop_vec_coalesced_loads=4, loop_scalar_coalesced_loads=0,
            loop_strided_or_gather_loads=0, barriers_total=0, est_live_regs_32b=24,
            loop_dtype_conversions=12,
        )
        lines = engine_diagnostics.digest_lines({"ok": True, "air": conv_air})
        self.assertEqual(len(lines), 9)
        self.assertIn("convs=12", lines[6])
        self.assertTrue(lines[-2].startswith("Bottleneck: DTYPE_CONVERSION_OVERHEAD"))
        self.assertIn("convs=12", lines[-2])
        self.assertTrue(lines[-1].startswith("Directive:"))

        with_helpers = engine_diagnostics.digest_lines({
            "ok": True,
            "air": conv_air,
            "sibling_helpers": [
                "template <typename T, int BM, int BK> struct Fp4HalfLoader",
                "METAL_FUNC bool use_fp4_half_loader(int k)",
            ],
        })
        self.assertEqual(len(with_helpers), 9)
        self.assertIn("Live registers: est_32b=24 | Bank conflict arrays: 0", with_helpers[2])
        self.assertTrue(any(line.startswith("Sibling helpers in TU: ") and "Fp4HalfLoader" in line for line in with_helpers))
        self.assertTrue(with_helpers[-2].startswith("Bottleneck: DTYPE_CONVERSION_OVERHEAD"))
        self.assertTrue(with_helpers[-1].startswith("Directive:"))

    def test_disjoint_branch_tg_aliasing_is_reported_within_line_budget(self):
        aliased_air = air(
            static_tg_bytes=24064,
            disjoint_tg_peak_bytes=15872,
            disjoint_tg_reclaimable_bytes=8192,
        )
        facts = engine_diagnostics.air_facts({"ok": True, "air": aliased_air})
        self.assertEqual(facts["disjoint_tg_reclaimable_bytes"], 8192)
        self.assertEqual(facts["disjoint_tg_peak_bytes"], 15872)
        lines = engine_diagnostics.digest_lines({"ok": True, "air": aliased_air})
        self.assertEqual(len(lines), 9)
        self.assertIn("Disjoint TG reclaimable: 8192B (24064B->15872B)", lines[3])
        self.assertTrue(lines[-2].startswith("Bottleneck: DISJOINT_BRANCH_TG_ALIASING"))
        self.assertIn("1->2 TGs/core", lines[-1])
        # If PSO reflection proves Metal already folded the dead branch, suppress disjoint-TG claims.
        folded_air = air(
            static_tg_bytes=24064,
            pso_static_tg_bytes=15872,
            disjoint_tg_peak_bytes=15872,
            disjoint_tg_reclaimable_bytes=8192,
        )
        self.assertNotIn("disjoint_tg_reclaimable_bytes", engine_diagnostics.air_facts({"ok": True, "air": folded_air}))
        folded_lines = engine_diagnostics.digest_lines({"ok": True, "air": folded_air})
        self.assertFalse(any("Disjoint TG" in ln or "DISJOINT_BRANCH_TG_ALIASING" in ln for ln in folded_lines))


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

    def test_fast_math_false_passes_fno_fast_math_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.metal"
            source.write_text("kernel void k() {}\n", encoding="utf-8")
            completed = SimpleNamespace(returncode=0, stdout="define void @k()", stderr="")
            with patch.object(engine_diagnostics.subprocess, "run", return_value=completed) as run, \
                    patch.object(engine_diagnostics, "parse_air_llvm_ir", return_value=air()):
                default_res = engine_diagnostics.air_evidence(
                    source, include_dirs=[directory], function="k", metal_std="metal3.1"
                )
                self.assertTrue(default_res["ok"])
                self.assertTrue(default_res["fast_math"])
                self.assertNotIn("-fno-fast-math", run.call_args[0][0])

                strict_res = engine_diagnostics.air_evidence(
                    source, include_dirs=[directory], function="k", metal_std="metal3.1",
                    fast_math=False,
                )
                self.assertTrue(strict_res["ok"])
                self.assertFalse(strict_res["fast_math"])
                self.assertIn("-fno-fast-math", run.call_args[0][0])

    def test_discover_sibling_helpers_handles_macro_splices_and_ranks_priority(self):
        header_src = """\
#define MLX_UNROLL_STEP(a, b) \\
    do { \\
        (a) += (b); \\
    } while (0)

// Comment decoy: struct CommentedLoader {};
/* Block comment decoy:
 * template <typename T> struct FakeBlockLoader {};
 * METAL_FUNC bool use_fake_loader() { return false; }
 */
namespace mlx::steel {

static inline int plain_clamp(int x) {
  return x;
}

template <typename T, int BM, int BK, int BN = (1 << 4)>
struct Fp4HalfLoader {
  METAL_FUNC void inner_member_should_not_appear() {}
};

template <typename T>
METAL_FUNC bool use_fp4_half_loader(int k) {
  return k >= 32;
}

template <typename T, int A, int B, int C, int D, int E>
static inline void dequant_very_long_signature_helper(device const T* input_buffer_alpha, device T* output_buffer_beta, int stride_gamma) {
  (void)stride_gamma;
}

METAL_FUNC void target_kernel_helper() {}

} // namespace mlx::steel
"""
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "quantized.h"
            header.write_text(header_src, encoding="utf-8")
            helpers = engine_diagnostics.discover_sibling_helpers(
                header, target_function_name="target_kernel_helper"
            )
        self.assertGreaterEqual(len(helpers), 4)
        self.assertIn("Fp4HalfLoader", helpers[0])
        self.assertIn("use_fp4_half_loader", helpers[1])
        self.assertIn("dequant_very_long_signature_helper", helpers[2])
        self.assertIn("plain_clamp", helpers[3])
        for sig in helpers:
            self.assertLessEqual(len(sig), 120)
            self.assertNotIn("\n", sig)
            self.assertNotIn("CommentedLoader", sig)
            self.assertNotIn("FakeBlockLoader", sig)
            self.assertNotIn("use_fake_loader", sig)
            self.assertNotIn("inner_member_should_not_appear", sig)
            self.assertNotIn("target_kernel_helper", sig)

    def test_discover_sibling_helpers_handles_preprocessor_guarded_opening_braces(self):
        header_src = """\
namespace mlx::steel {

#if defined(METAL_NAX)
template <typename T>
struct FastDequantLoader {
#elif defined(METAL_V3)
template <typename T>
struct MidDequantLoader {
#else
template <typename T>
struct FallbackDequantLoader {
#endif
  METAL_FUNC void inner_member_hidden() {}
#ifdef EXTRA_INNER_BRANCH
  void inner_branch_a() {
#else
  void inner_branch_b() {
#endif
    return;
  }
};

template <typename T>
METAL_FUNC void sibling_after_guarded_loader(device const T* src) {
  (void)src;
}

} // namespace mlx::steel
"""
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "guarded.h"
            header.write_text(header_src, encoding="utf-8")
            helpers = engine_diagnostics.discover_sibling_helpers(header, max_helpers=10)
        joined = "\n".join(helpers)
        self.assertIn("FastDequantLoader", joined)
        self.assertIn("MidDequantLoader", joined)
        self.assertIn("FallbackDequantLoader", joined)
        self.assertIn("sibling_after_guarded_loader", joined)
        for sig in helpers:
            self.assertNotIn("inner_member_hidden", sig)
            self.assertNotIn("inner_branch_a", sig)
            self.assertNotIn("inner_branch_b", sig)

    def test_air_evidence_forwards_local_xcrun_env_for_cryptex_toolchains(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.metal"
            source.write_text("kernel void k() {}\n", encoding="utf-8")
            completed = SimpleNamespace(returncode=0, stdout="define void @k()", stderr="")
            cryptex_env = {"PATH": "/usr/bin", "TOOLCHAINS": "Metal"}
            with patch.object(engine_diagnostics, "local_xcrun_env", return_value=cryptex_env) as env_fn, \
                    patch.object(engine_diagnostics.subprocess, "run", return_value=completed) as run, \
                    patch.object(engine_diagnostics, "parse_air_llvm_ir", return_value=air()):
                res = engine_diagnostics.air_evidence(
                    source, include_dirs=[directory], function="k", metal_std="metal3.1"
                )
            self.assertTrue(res["ok"])
            env_fn.assert_called_once_with()
            self.assertEqual(run.call_args.kwargs.get("env"), cryptex_env)


if __name__ == "__main__":
    unittest.main()
