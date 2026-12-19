"""Regression tests for multi-language seams across cpu-xray and metal-xray:
  1. ProjectCopy macOS symlink relocation (/tmp, /var/folders) + Go/Zig/ASM/ObjC++/Metal source snapshots & #import relocation
  2. Objective-C (.m) / Objective-C++ (.mm) CContext & analyze_source_function
  3. Standalone Assembly (.s / .S) analyze_source_function & ISA mismatch fail-closed check
  4. C++ / MLX embedded Metal headers (R"MLX(...)MLX", string concat, brace-init, raw .h passthrough, ambiguity & --cpp-symbol)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

from cpu_xray import autotuner as cx_auto
from cpu_xray import ir_asm_analyzer, project_copy
from cpu_xray.c_context import resolve_c_context
from metal_xray import air_analyzer, pick as mx_pick, source_loader


def _has_local_xcrun_metal() -> bool:
    if sys.platform != "darwin" or shutil.which("xcrun") is None:
        return False
    ident = air_analyzer._toolchain_identity()
    return bool(ident.get("compiler_path") and ident.get("compiler_version"))


class MultiLanguageSeamsTests(unittest.TestCase):
    def test_project_copy_symlinked_root_relocation_and_multilang_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as raw_base:
            real_src = Path(raw_base).resolve() / "real_proj"
            real_src.mkdir()
            alias_src = Path(raw_base) / "alias_proj"
            alias_src.symlink_to(real_src, target_is_directory=True)

            (real_src / "kern.go").write_text("package kern\n", encoding="utf-8")
            (real_src / "go.mod").write_text("module example.com/kern\n\ngo 1.22\n", encoding="utf-8")
            (real_src / "kern.zig").write_text("pub fn f() void {}\n", encoding="utf-8")
            (real_src / "kern.s").write_text(".text\n", encoding="utf-8")
            (real_src / "hdr.h").write_text("int x = 1;\n", encoding="utf-8")
            abs_hdr = str(real_src / "hdr.h")
            (real_src / "kern.mm").write_text(f'#import "{abs_hdr}"\nint mm() {{ return x; }}\n', encoding="utf-8")
            (real_src / "shader.metal").write_text("#include <metal_stdlib>\n", encoding="utf-8")

            dst = Path(raw_base).resolve() / "copied_dst"
            pc = project_copy.ProjectCopy(alias_src, dst)

            # Every language source file must be snapshotted
            snap_names = {Path(k).name for k in pc.snapshot}
            self.assertTrue({"kern.go", "go.mod", "kern.zig", "kern.s", "hdr.h", "kern.mm", "shader.metal"} <= snap_names)

            # Unresolved symlinked project path (/var/folders or alias_proj) must relocate into dst
            unresolved_exe = str(alias_src / "bench_cand")
            relocated = pc.command([unresolved_exe, f"--out={alias_src / 'out.bin'}"])
            self.assertEqual(relocated[0], str(pc.path(real_src / "bench_cand")))
            self.assertEqual(relocated[1], f"--out={pc.path(real_src / 'out.bin')}")

            # candidate_command with require_built=False succeeds inside copy
            cand_argv = pc.candidate_command([unresolved_exe, "bench"], require_built=False)
            self.assertTrue(Path(cand_argv[0]).is_relative_to(dst))

            # Objective-C++ #import "/abs/hdr.h" relocated inside copied kern.mm
            copied_mm = pc.path(real_src / "kern.mm").read_text(encoding="utf-8")
            self.assertIn(str(pc.path(real_src / "hdr.h")), copied_mm)

    def test_objcpp_and_standalone_asm_source_analysis(self) -> None:
        if not ir_asm_analyzer._find_llvm_tool("clang++"):
            self.skipTest("clang++ required")
        cpu = "m4_pro" if platform.machine() in ("arm64", "aarch64") else "intel_kabylake"
        with tempfile.TemporaryDirectory() as td:
            mmp = Path(td) / "kern.mm"
            mmp.write_text(
                "#include <cstdint>\n#include <cstddef>\n"
                'extern "C" uint64_t mm_reduce(const uint8_t* p, size_t n) {\n'
                "    uint64_t s = 0;\n"
                "    for (size_t i = 0; i < n; ++i) s += p[i];\n"
                "    return s;\n"
                "}\n",
                encoding="utf-8",
            )
            ctx = resolve_c_context(mmp, cpu=cpu)
            self.assertEqual(ctx.language, "objcpp")
            prof_mm = ir_asm_analyzer.analyze_source_function(mmp, "mm_reduce", cpu=cpu)
            self.assertTrue(prof_mm.available, prof_mm.unavailable_reason)
            self.assertGreater(prof_mm.asm_total_insns, 0)

            if platform.machine() in ("arm64", "aarch64"):
                sp = Path(td) / "kern.s"
                sym = "_asm_reduce" if platform.system() == "Darwin" else "asm_reduce"
                sp.write_text(
                    f".text\n.globl {sym}\n.p2align 2\n{sym}:\n"
                    "    mov x2, #0\n"
                    "    cbz x1, Ldone\n"
                    "Lloop:\n"
                    "    ldrb w3, [x0], #1\n"
                    "    add x2, x2, x3\n"
                    "    subs x1, x1, #1\n"
                    "    b.ne Lloop\n"
                    "Ldone:\n"
                    "    mov x0, x2\n"
                    "    ret\n",
                    encoding="utf-8",
                )
                prof_s = ir_asm_analyzer.analyze_source_function(sp, "asm_reduce", cpu="m4_pro")
                self.assertTrue(prof_s.available, prof_s.unavailable_reason)
                self.assertGreaterEqual(prof_s.asm_total_insns, 6)
                self.assertEqual(prof_s.compile_backend, "clang_asm_aarch64")

                # Fail-closed when assembly target ISA mismatches requested CPU profile
                prof_bad = ir_asm_analyzer.analyze_source_function(sp, "asm_reduce", cpu="intel_kabylake")
                self.assertFalse(prof_bad.available)

    def test_cpp_mlx_header_metal_source_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Single unambiguous C++ raw-string MLX Metal header
            hpp1 = root / "single_mlx.hpp"
            hpp1.write_text(
                """#pragma once
namespace mlx_ext {
inline constexpr const char* kOther = "not a metal shader";
inline constexpr const char* kScaleKernel = R"MLX(
#include <metal_stdlib>
using namespace metal;
kernel void scale2(device float* x [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    x[gid] = x[gid] * 2.0f;
}
)MLX";
}  // namespace mlx_ext
""",
                encoding="utf-8",
            )
            msl1 = source_loader.load_metal_source(hpp1)
            self.assertIn("kernel void scale2", msl1)
            self.assertNotIn("#pragma once", msl1)
            if _has_local_xcrun_metal():
                ir_txt, _be, err = air_analyzer.compile_msl_to_air(msl1, allow_remote=False)
                self.assertTrue(bool(ir_txt) and not err, str(err))
                raw_prof = air_analyzer.parse_air_llvm_ir(ir_txt)
                profs = raw_prof if isinstance(raw_prof, (list, tuple)) else [raw_prof]
                self.assertTrue(any(p.function_name == "scale2" for p in profs))

            # 2. Multi-kernel C++ header fails closed without --cpp-symbol and succeeds with cpp_symbol
            hpp2 = root / "multi_mlx.hpp"
            hpp2.write_text(
                """#pragma once
constexpr const char* kFirst = R"(
#include <metal_stdlib>
using namespace metal;
kernel void k1(device float* a [[buffer(0)]]) { a[0] = 1.0f; }
)";
static const char kSecond[] =
    "#include <metal_stdlib>\\n"
    "using namespace metal;\\n"
    "kernel void k2(device float* a [[buffer(0)]]) { a[0] = 2.0f; }\\n";
""",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"ambiguous C\+\+ Metal source constants"):
                source_loader.load_metal_source(hpp2)
            msl_k2 = source_loader.load_metal_source(hpp2, cpp_symbol="kSecond")
            self.assertIn("kernel void k2", msl_k2)

            # 3. Non-literal C++ expression fails closed
            hpp_expr = root / "expr.hpp"
            hpp_expr.write_text(
                'const char* kBad = get_prefix() + "kernel void k(device float* a [[buffer(0)]]) {}";\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "expressions are not evaluated"):
                source_loader.load_metal_source(hpp_expr, cpp_symbol="kBad")

            # 4. Raw Metal .h header (unquoted top-level kernel void) passes through untouched
            raw_h = root / "raw_metal.h"
            raw_text = "#include <metal_stdlib>\nusing namespace metal;\nkernel void raw_k(device float* x [[buffer(0)]]) { x[0] = 3.0f; }\n"
            raw_h.write_text(raw_text, encoding="utf-8")
            self.assertEqual(source_loader.load_metal_source(raw_h), raw_text)

            # 5. Reject conflicting zig_symbol + cpp_symbol
            with self.assertRaisesRegex(ValueError, "cannot combine"):
                source_loader.load_metal_source(hpp1, zig_symbol="A", cpp_symbol="B")

    def test_backward_compatibility_for_existing_metal_and_cpu_traces(self) -> None:
        """Guarantee zero prompt/flag/cache-key drift for pre-existing .metal, .zig, .c, and .cpp traces."""
        if not ir_asm_analyzer._find_llvm_tool("clang++"):
            self.skipTest("clang++ required")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            msl = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k0(device float* a [[buffer(0)]]) { a[0] = 1.0f; }\nkernel void k1(device float* a [[buffer(0)]]) { a[0] = 1.0f; }\n"
            mp = root / "legacy.metal"
            mp.write_text(msl, encoding="utf-8")
            self.assertEqual(source_loader.load_metal_source(mp), msl)

            spec = {
                "id": "legacy_pick_check",
                "source_file": str(mp),
                "variants": [
                    {"label": "v0", "function_name": "k0", "threads": [64, 1, 1], "grid": [1, 1, 1]},
                    {"label": "v1", "function_name": "k1", "threads": [64, 1, 1], "grid": [1, 1, 1]},
                ],
                "buffers": [{"binding_index": 0, "size_bytes": 256, "init": "zeros", "writable": True}],
                "checks": [{"buffer_index": 0, "elements": 64, "dtype": "f32"}],
            }
            doc, base = mx_pick.load_spec(spec)
            loaded_src = mx_pick._source(doc, base)
            self.assertEqual(loaded_src, msl)
            ident = {"name": "Apple Test GPU", "registry_id": 1, "families": ["apple9"], "verification_contract": mx_pick.PICK_VERIFICATION_CONTRACT}
            key_via_file = mx_pick.cache_key(doc, loaded_src, ident, mx_pick._variants(doc))
            key_via_inline = mx_pick.cache_key({**doc, "source": msl}, msl, ident, mx_pick._variants(doc))
            self.assertEqual(key_via_file, key_via_inline)

            cp = root / "legacy.c"
            cp.write_text("int add1(int x) { return x + 1; }\n", encoding="utf-8")
            cpp = root / "legacy.cpp"
            cpp.write_text("int add2(int x) { return x + 2; }\n", encoding="utf-8")
            c_ctx = resolve_c_context(cp, cpu="intel_kabylake")
            cpp_ctx = resolve_c_context(cpp, cpu="intel_kabylake")
            self.assertEqual(c_ctx.language, "c")
            self.assertEqual(cpp_ctx.language, "cpp")
            self.assertIn("-std=c++17", cpp_ctx.flags)
            prompt_c = cx_auto.build_llm_optimization_prompt(cp, "add1", target_cpus=["intel_kabylake"])
            self.assertIn("add1", prompt_c)

    def test_adversarial_round1_counterexamples(self) -> None:
        """Covers every counterexample from Round-1 adversarial review."""
        with tempfile.TemporaryDirectory() as raw_base:
            root = Path(raw_base).resolve()

            proj = root / "proj"
            proj.mkdir()
            (proj / "main.c").write_text("int main(){return 0;}\n", encoding="utf-8")
            ext_bin = root / "external_tool"
            ext_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            dst = root / "dst"
            pc = project_copy.ProjectCopy(proj, dst)
            dotdot_arg = f"{proj}/../external_tool"
            self.assertEqual(pc.command([dotdot_arg]), [dotdot_arg])
            self.assertEqual(pc.command([f"{proj}/.."]), [f"{proj}/.."])

            hpp_adv = root / "adv.hpp"
            hpp_adv.write_text(
                """  #define MACRO_FAKE constexpr const char* kMacro = "kernel void fake(device float* a [[buffer(0)]]) {}";
#define ATTR_MACRO [[kernel]]
constexpr int kSizeA = 1'024;
void register_fn(const char* kAttr = "");
inline const char* helper() {
    static constexpr const char* kAttr [[maybe_unused]] = R"MLX(
#include <metal_stdlib>
using namespace metal;
kernel void inner_k(device float* a [[buffer(0)]]) { a[0] = 4.0f; }
)MLX";
    return kAttr;
}
constexpr int kSizeB = 2'048;
""",
                encoding="utf-8",
            )
            extracted = source_loader.load_metal_source(hpp_adv, cpp_symbol="kAttr")
            self.assertIn("kernel void inner_k", extracted)

            hpp_inits = root / "inits.hpp"
            hpp_inits.write_text(
                """constexpr const char* kBrace{R"(kernel void kb(device float* a [[buffer(0)]]) {})"};
constexpr const char* kParen(R"(kernel void kp(device float* a [[buffer(0)]]) {})");
""",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"ambiguous C\+\+ Metal source constants"):
                source_loader.load_metal_source(hpp_inits)
            self.assertIn("kernel void kb", source_loader.load_metal_source(hpp_inits, cpp_symbol="kBrace"))
            self.assertIn("kernel void kp", source_loader.load_metal_source(hpp_inits, cpp_symbol="kParen"))

            hpp_esc = root / "esc.hpp"
            hpp_esc.write_text('const char* kOct = "kernel void ko(device float* a [[buffer(0)]]) {\\012}";\n', encoding="utf-8")
            self.assertIn("\n}", source_loader.load_metal_source(hpp_esc))

            hpp_bad_esc = root / "bad_esc.hpp"
            hpp_bad_esc.write_text('const char* kBad = "kernel void kb() {\\q}";\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"unsupported C\+\+ string escape"):
                source_loader.load_metal_source(hpp_bad_esc, cpp_symbol="kBad")

            hpp_wide = root / "wide.hpp"
            hpp_wide.write_text('const wchar_t* kWide = LR"(kernel void kw(device float* a [[buffer(0)]]) {})";\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"wide C/C\+\+ string literals"):
                source_loader.load_metal_source(hpp_wide, cpp_symbol="kWide")

            with self.assertRaisesRegex(ValueError, "cannot set both"):
                mx_pick._source({"source": "kernel void k(){}", "source_file": "x.metal"}, root)
            with self.assertRaisesRegex(ValueError, "require `source_file`"):
                mx_pick._source({"source": "kernel void k(){}", "cpp_symbol": "k"}, root)

            if platform.machine() in ("arm64", "aarch64") and ir_asm_analyzer._find_llvm_tool("clang"):
                sp = root / "guard.s"
                sym = "_guard_fn" if platform.system() == "Darwin" else "guard_fn"
                sp.write_text(f".text\n.globl {sym}\n.p2align 2\n{sym}:\n    mov x0, #0\n    ret\n", encoding="utf-8")

                p_hijack = ir_asm_analyzer.analyze_source_function(sp, "guard_fn", cpu="m4_pro", extra_cflags=["-x", "c"])
                self.assertFalse(p_hijack.available)
                self.assertIn("Unsupported language override", p_hijack.unavailable_reason)

                p_resp = ir_asm_analyzer.analyze_source_function(sp, "guard_fn", cpu="m4_pro", extra_cflags=["@evil.rsp"])
                self.assertFalse(p_resp.available)

                p_cc = ir_asm_analyzer.analyze_source_function(sp, "guard_fn", cpu="m4_pro", compile_commands=root)
                self.assertFalse(p_cc.available)

                cli_env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
                cli_res = subprocess.run(
                    [sys.executable, "-m", "cpu_xray.cli", "analyze", str(sp), "--function", "guard_fn", "--cpu", "m4_pro"],
                    capture_output=True, text=True, env=cli_env, timeout=30,
                )
                # Assembly analysis works without llvm-mca, but ranking requires it.
                has_mca = ir_asm_analyzer._find_llvm_tool("llvm-mca") is not None
                self.assertEqual(cli_res.returncode, 0 if has_mca else 2, cli_res.stderr + cli_res.stdout)
                result = json.loads(cli_res.stdout)
                profile = result["static_profile"]
                self.assertTrue(result["evidence_available"])
                self.assertTrue(profile["available"])
                self.assertEqual(profile["compile_backend"], "clang_asm_aarch64")
                self.assertEqual(profile["matched_symbol"], sym)
                self.assertEqual(profile["asm_total_insns"], 2)
                self.assertEqual(profile["mca"]["available"], has_mca)
                self.assertEqual(result["ranking_eligible"], has_mca)
                if has_mca:
                    self.assertGreater(result["est_cycles_per_iter"], 0)
                else:
                    self.assertIsNone(result["est_cycles_per_iter"])
                    self.assertIn("STATIC_CYCLE_ESTIMATE_UNAVAILABLE", result["bottleneck_flags"])
                    self.assertEqual(result["unavailable_reason"], "llvm-mca or assembly region unavailable")


if __name__ == "__main__":
    unittest.main()
