"""Regression tests for AIR compiler-cache, IR-parser, dispatch and planner correctness fixes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from metal_xray import air_analyzer as air
from metal_xray.cost_model import eval_grid_dim, render_compact_turn2_digest
from metal_xray.fusion_planner import OpNode, SubgraphDAG, TensorEdge, plan_subgraph_fusion

# A stand-in `xcrun` whose behaviour is steered by files next to it:
#   active          -> which compiler ("A"/"B") `xcrun --find metal` resolves to
#   need_toolchains -> fail with "missing Metal Toolchain" unless TOOLCHAINS=Metal
#   fail_compile    -> every AIR compile fails
#   sdk/            -> the SDK directory reported by --show-sdk-path
_FAKE_XCRUN = textwrap.dedent(
    """\
    import os, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    state = open(os.path.join(root, "active")).read().strip()
    args = sys.argv[1:]
    if args == ["-k"]:
        p = os.path.join(root, "poisoned_xcrun_db")
        if os.path.exists(p):
            os.remove(p)
        sys.exit(0)
    if os.path.exists(os.path.join(root, "poisoned_xcrun_db")) and args[:1] in (["metal"], ["--find"]):
        sys.stderr.write("error: cannot execute tool 'metal' due to missing Metal Toolchain\\n")
        sys.exit(1)
    if (os.path.exists(os.path.join(root, "need_toolchains")) and os.environ.get("TOOLCHAINS") != "Metal"
            and args[:1] in (["metal"], ["--find"])):
        sys.stderr.write("error: cannot execute tool 'metal' due to missing Metal Toolchain\\n")
        sys.exit(1)
    if os.path.exists(os.path.join(root, "no_metal")) and args[:1] in (["metal"], ["--find"]):
        sys.stderr.write("xcrun: error: unable to find utility metal\\n"); sys.exit(1)
    if args == ["--find", "metal"]:
        print(os.path.join(root, "metal_" + state)); sys.exit(0)
    if args == ["metal", "-v"]:
        sys.stderr.write("Apple metal version 1.0 (%s)\\n" % state); sys.exit(0)
    if args == ["--show-sdk-path"]:
        print(os.path.join(root, "sdk")); sys.exit(0)
    if args == ["--show-sdk-version"]:
        print("15.0"); sys.exit(0)
    if args == ["--show-sdk-build-version"]:
        print("X1"); sys.exit(0)
    if args and args[0] == "metal":
        code = sys.stdin.read()
        if "-E" in args:
            sys.stdout.write(code); sys.exit(0)
        if os.path.exists(os.path.join(root, "fail_compile")):
            sys.stderr.write("error: broken host toolchain\\n"); sys.exit(1)
        sys.stdout.write("; compiled_by=%s MDT=%s\\ndefine void @k() {\\nentry:\\n  ret void\\n}\\n"
                         % (state, os.environ.get("MACOSX_DEPLOYMENT_TARGET")))
        sys.exit(0)
    sys.exit(2)
    """
)


def _make_fake_toolchain(root: Path) -> Path:
    (root / "bin").mkdir(parents=True)
    (root / "sdk").mkdir()
    script = root / "bin" / "xcrun"
    script.write_text(f"#!{sys.executable}\n" + _FAKE_XCRUN, encoding="utf-8")
    script.chmod(0o755)
    (root / "active").write_text("A", encoding="utf-8")
    (root / "metal_A").write_bytes(b"compiler A")
    (root / "metal_B").write_bytes(b"compiler B")
    return root / "bin"


class _FakeToolchainCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        bin_dir = _make_fake_toolchain(self.root / "tc")
        self.cache = self.root / "cache"
        env = patch.dict(os.environ, {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "METAL_XRAY_CACHE_DIR": str(self.cache),
            "METAL_XRAY_NO_REMOTE": "1",
        })
        env.start()
        self.addCleanup(env.stop)
        for name in ("TOOLCHAINS", "MACOSX_DEPLOYMENT_TARGET", "DEVELOPER_DIR", "SDKROOT"):
            os.environ.pop(name, None)
        # Pin a private xcode-select link so the host's real one cannot leak into the test.
        self.xcode_link = self.root / "xcode_select_link"
        os.symlink(str(self.root / "Xcode-A.app"), self.xcode_link)
        link = patch.object(air, "_XCODE_SELECT_LINK", str(self.xcode_link), create=True)
        link.start()
        self.addCleanup(link.stop)
        air.clear_toolchain_caches()
        self.addCleanup(air.clear_toolchain_caches)
        self.addCleanup(self._tmp.cleanup)

    def activate(self, which: str) -> None:
        (self.root / "tc" / "active").write_text(which, encoding="utf-8")

    def compile(self, code: str):
        return air.compile_msl_batch_to_air([(code, "metal3.1")], allow_remote=False)[0]


class ToolchainMemoRegressionTests(_FakeToolchainCase):
    def test_switched_toolchain_is_never_labelled_or_cached_as_the_memoized_one(self) -> None:
        ir, backend, err = self.compile("kernel void k() {}")
        self.assertIsNone(err)
        self.assertIn("compiled_by=A", ir)
        self.assertTrue(backend.provenance["toolchain"]["compiler_path"].endswith("metal_A"))

        # `xcrun` now resolves another compiler (xcode-select / cryptex update) with an unchanged env.
        self.activate("B")
        ir, backend, err = self.compile("kernel void k() { }")
        self.assertIn("compiled_by=B", ir)
        self.assertTrue(backend.provenance["toolchain"]["compiler_path"].endswith("metal_B"))
        self.assertIn("(B)", backend.provenance["toolchain"]["compiler_version"])

        # A fresh process on compiler A must not be served B's IR from the disk cache.
        self.activate("A")
        air.clear_toolchain_caches()
        ir, backend, err = self.compile("kernel void k() { }")
        self.assertIn("compiled_by=A", ir)
        self.assertFalse(backend.provenance["cache_hit"])

    def test_identity_pin_covers_sdk_directory_and_xcode_select_link(self) -> None:
        _, from_memo = air._toolchain_identity_ex()
        self.assertFalse(from_memo)
        _, from_memo = air._toolchain_identity_ex()
        self.assertTrue(from_memo)

        (self.root / "tc" / "sdk" / "NewHeader.h").write_text("//", encoding="utf-8")
        self.assertFalse(air._toolchain_identity_ex()[1], "SDK change must invalidate the memo")
        self.assertTrue(air._toolchain_identity_ex()[1])

        self.xcode_link.unlink()
        os.symlink(str(self.root / "Xcode-B.app"), self.xcode_link)
        self.assertFalse(air._toolchain_identity_ex()[1], "xcode-select switch must invalidate the memo")

    def test_warm_cache_hit_still_spawns_zero_subprocesses(self) -> None:
        code = "kernel void k_warm() {}"
        ir1, _, err1 = self.compile(code)
        self.assertIsNone(err1)
        spawns = []
        real_popen = subprocess.Popen

        class CountingPopen(real_popen):
            def __init__(self, args, *pargs, **kwargs):
                spawns.append(args)
                super().__init__(args, *pargs, **kwargs)

        with patch.object(subprocess, "Popen", CountingPopen):
            ir2, backend2, err2 = self.compile(code)
        self.assertIsNone(err2)
        self.assertTrue(backend2.provenance["cache_hit"])
        self.assertEqual(ir1.splitlines()[1:], ir2.splitlines()[1:])
        self.assertEqual(spawns, [])

    def test_toolchains_metal_fallback_uses_the_live_environment_not_a_snapshot(self) -> None:
        (self.root / "tc" / "need_toolchains").write_text("1", encoding="utf-8")
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = "13.0"
        ir, backend, _ = self.compile("kernel void k() {}")
        self.assertIn("MDT=13.0", ir)
        self.assertEqual(backend.provenance["environment"]["TOOLCHAINS"], "Metal")

        os.environ["MACOSX_DEPLOYMENT_TARGET"] = "15.0"
        ir, backend, _ = self.compile("kernel void k() { }")
        self.assertEqual(backend.provenance["environment"]["MACOSX_DEPLOYMENT_TARGET"], "15.0")
        self.assertIn("MDT=15.0", ir, "compiler must see the environment the provenance records")
        self.assertEqual(air.local_xcrun_env().get("MACOSX_DEPLOYMENT_TARGET"), "15.0")

    def test_mixed_batch_after_switch_never_serves_hits_under_the_stale_identity(self) -> None:
        cached = "kernel void k_cached() {}"
        ir, _, _ = self.compile(cached)
        self.assertIn("compiled_by=A", ir)
        self.activate("B")
        outcomes = air.compile_msl_batch_to_air(
            [(cached, "metal3.1"), ("kernel void k_new() {}", "metal3.1")], allow_remote=False,
        )
        for ir, backend, err in outcomes:
            self.assertIsNone(err)
            self.assertIn("compiled_by=B", ir)
            self.assertTrue(backend.provenance["toolchain"]["compiler_path"].endswith("metal_B"))
        # The autotuner compares against the live identity, which now matches every item.
        live = air._toolchain_identity(refresh=True)
        self.assertTrue(all(backend.provenance["toolchain"] == live for _, backend, _ in outcomes))

    def test_duplicate_batch_items_do_not_share_backend_or_provenance(self) -> None:
        outcomes = air.compile_msl_batch_to_air(
            [("kernel void k() {}", "metal3.1"), ("kernel void k() {}", "metal3.1")], allow_remote=False,
        )
        (ir_a, be_a, _), (ir_b, be_b, _) = outcomes
        # The duplicate is served from the first item's compile: identical apart from
        # `cache_hit`, and its embedded IR provenance says the same as its backend.
        self.assertFalse(be_a.provenance["cache_hit"])
        self.assertTrue(be_b.provenance["cache_hit"])
        self.assertEqual({**be_a.provenance, "cache_hit": True}, be_b.provenance)
        self.assertEqual(ir_a.split("\n", 1)[1], ir_b.split("\n", 1)[1])
        self.assertIn('"cache_hit": true', ir_b.split("\n", 1)[0])
        self.assertIsNot(be_a, be_b)
        self.assertIsNot(be_a.provenance, be_b.provenance)
        be_a.provenance["toolchain"]["compiler_path"] = "mutated"
        self.assertNotEqual(be_b.provenance["toolchain"]["compiler_path"], "mutated")

    def test_cache_files_follow_the_process_umask_not_mkstemp_0600(self) -> None:
        self.compile("kernel void k() {}")
        files = list((self.cache / "air_ir").glob("*.json")) + list((self.cache / "air_ir").glob("*.prep"))
        self.assertTrue(files)
        current_umask = os.umask(0o022)
        os.umask(current_umask)
        expected = 0o666 & ~current_umask
        for path in files:
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), expected, path.name)


class UnpinnableToolchainRegressionTests(_FakeToolchainCase):
    def test_switch_to_an_unhashable_compiler_never_serves_the_old_identity(self) -> None:
        cached = "kernel void k_cached() {}"
        self.assertIn("compiled_by=A", self.compile(cached)[0])
        # Compiler B cannot be hashed (it is a directory), so its identity cannot be memoized.
        (self.root / "tc" / "metal_B").unlink()
        (self.root / "tc" / "metal_B").mkdir()
        self.activate("B")
        outcomes = air.compile_msl_batch_to_air(
            [(cached, "metal3.1"), ("kernel void k_new() {}", "metal3.1")], allow_remote=False,
        )
        for ir, backend, err in outcomes:
            self.assertIsNone(err)
            self.assertIn("compiled_by=B", ir)
            self.assertFalse(backend.provenance["cache_hit"])
            self.assertTrue(backend.provenance["toolchain"]["compiler_path"].endswith("metal_B"))


class MalformedRemoteReplyRegressionTests(unittest.TestCase):
    def test_malformed_reply_falls_through_to_the_next_host(self) -> None:
        contacted = []
        good = {"ir": "; ModuleID = 'x'\n", "err": None, "specialization_evidence": {},
                "toolchain": {"compiler_path": "/x/metal", "compiler_version": "1"}}

        def fake_run(argv, **kwargs):
            contacted.append(argv[5])
            reply = [{"ir": None, "err": "x", "toolchain": ["bad"], "specialization_evidence": {}}] \
                if argv[5] == "h1" else [good]
            return subprocess.CompletedProcess(argv, 0, json.dumps(reply), "")

        with patch.dict(os.environ, {"METAL_XRAY_NO_REMOTE": ""}), \
             patch.object(air, "_toolchain_identity", return_value={}), \
             patch.object(air, "_select_polite_remote_host", return_value=["h1", "h2"]), \
             patch.object(air.subprocess, "run", side_effect=fake_run):
            ir, backend, err = air.compile_msl_batch_to_air([("kernel void k(){}", "metal3.1")])[0]
        self.assertEqual(contacted, ["h1", "h2"])
        self.assertIsNone(err)
        self.assertIn("remote_xcrun_air:h2", str(backend))


class RemoteCompileRegressionTests(unittest.TestCase):
    """Run the real remote script locally through a fake `ssh`, one fake toolchain per host."""

    _PRELUDE = (
        "import os, subprocess\n"
        "_real = subprocess.run\n"
        "def _run(argv, *a, **kw):\n"
        "    if 'SLOW' in (kw.get('input') or '') and '-emit-llvm' in argv:\n"
        "        raise subprocess.TimeoutExpired(argv, 15)\n"
        "    return _real(argv, *a, **kw)\n"
        "subprocess.run = _run\n"
        "exec(compile(os.environ['XRAY_REMOTE_SCRIPT'], '<remote>', 'exec'))\n"
    )

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.hosts: dict[str, Path] = {}
        self.contacted: list[str] = []
        for host in ("h1", "h2"):
            root = Path(self._tmp.name) / host
            self.hosts[host] = _make_fake_toolchain(root)

    def _fake_ssh(self, real_run):
        def run(argv, **kwargs):
            if argv[0] != "ssh":
                return real_run(argv, **kwargs)
            host = argv[5]
            self.contacted.append(host)
            script = shlex.split(argv[-1])[2]
            env = {k: v for k, v in os.environ.items() if k != "TOOLCHAINS"}
            env.update(PATH=f"{self.hosts[host]}{os.pathsep}{os.environ.get('PATH', '')}", XRAY_REMOTE_SCRIPT=script)
            return real_run([sys.executable, "-c", self._PRELUDE], env=env, **kwargs)
        return run

    def _compile(self, items):
        real_run = subprocess.run
        with patch.object(air, "_toolchain_identity", return_value={}), \
             patch.object(air, "_select_polite_remote_host", return_value=["h1", "h2"]), \
             patch.object(air.subprocess, "run", side_effect=self._fake_ssh(real_run)), \
             patch.dict(os.environ, {}, clear=False):
            os.environ.pop("METAL_XRAY_NO_REMOTE", None)
            return air.compile_msl_batch_to_air(items, allow_remote=True)

    def test_falls_through_broken_host_and_retries_with_toolchains_metal(self) -> None:
        # h1 has no usable compiler at all (incomplete toolchain identity).
        (self.hosts["h1"].parent / "no_metal").write_text("1", encoding="utf-8")
        (self.hosts["h2"].parent / "need_toolchains").write_text("1", encoding="utf-8")
        outcomes = self._compile([("kernel void k() {}", "metal3.1"), ("kernel void k() { SLOW }", "metal3.1")])
        (ir, backend, err), (slow_ir, slow_backend, slow_err) = outcomes
        self.assertIsNone(err)
        self.assertEqual(str(backend), "remote_xcrun_air:h2")
        self.assertIn("compiled_by=A", ir)
        self.assertEqual(backend.provenance["toolchain"].get("toolchains_override"), "Metal")
        # One timed-out item must not discard the rest of the chunk.
        self.assertIsNone(slow_ir)
        self.assertEqual(str(slow_backend), "compile_failed")
        self.assertIn("timed out", slow_err)

    def test_genuine_compile_error_is_not_retried_on_the_next_host(self) -> None:
        # A working compiler's verdict stands; the next host may be a busy timing node.
        (self.hosts["h1"].parent / "fail_compile").write_text("1", encoding="utf-8")
        (ir, backend, err), = self._compile([("kernel void k() {}", "metal3.1")])
        self.assertIsNone(ir)
        self.assertEqual(str(backend), "compile_failed")
        self.assertIn("broken host toolchain", err)
        self.assertEqual(self.contacted, ["h1"])

    def test_all_hosts_failing_reports_compiler_verdict_not_unavailable(self) -> None:
        for bin_dir in self.hosts.values():
            (bin_dir.parent / "no_metal").write_text("1", encoding="utf-8")
        (ir, backend, err), = self._compile([("kernel void k() {}", "metal3.1")])
        self.assertIsNone(ir)
        self.assertEqual(str(backend), "compile_failed")
        self.assertIn("unable to find utility metal", err)
        self.assertEqual(self.contacted, ["h1", "h2"])


class ParserRegressionTests(unittest.TestCase):
    def test_tg_globals_are_attributed_by_exact_itanium_owner(self) -> None:
        ir = textwrap.dedent(
            """\
            @_ZZ4gemmE4tile = internal addrspace(3) global [1024 x float] undef, align 4
            @_ZZ10gemm_tiledE5tileA = internal addrspace(3) global [4096 x float] undef, align 4
            @_ZZ10gemm_tiledE5tileB = internal addrspace(3) global [4096 x float] undef, align 4
            @_ZZ4gemmIDhEvPU9MTLdevicefE3buf = internal addrspace(3) global [64 x half] undef, align 2
            define void @gemm(float addrspace(1)* %a) {
            entry:
              ret void
            }
            define void @gemm_tiled(float addrspace(1)* %a) {
            entry:
              ret void
            }
            define void @_Z4gemmIDhEvPU9MTLdevicef(float addrspace(1)* %a) {
            entry:
              ret void
            }
            """
        )
        plain = air.parse_air_llvm_ir(ir, function_name="gemm")
        self.assertEqual(plain.static_tg_bytes, 4096)
        self.assertEqual([a["name"] for a in plain.tg_arrays], ["4tile"])
        tiled = air.parse_air_llvm_ir(ir, function_name="gemm_tiled")
        self.assertEqual(tiled.static_tg_bytes, 32768)
        mangled = air.parse_air_llvm_ir(ir, function_name="_Z4gemmIDhEvPU9MTLdevicef")
        self.assertEqual(mangled.static_tg_bytes, 128)

    def test_extractelement_and_casts_count_their_result_width(self) -> None:
        lines = ["define void @k(<4 x float> addrspace(1)* %p, float addrspace(1)* %o) {", "entry:"]
        names = []
        for i in range(8):
            lines.append(f"  %v{i} = load <4 x float>, <4 x float> addrspace(1)* %p, align 16")
            for c in range(4):
                lines.append(f"  %e{i}_{c} = extractelement <4 x float> %v{i}, i64 {c}")
                names.append(f"%e{i}_{c}")
        acc = names[0]
        for j, name in enumerate(names[1:]):
            lines.append(f"  %s{j} = fadd float {acc}, {name}")
            acc = f"%s{j}"
        lines += [f"  store float {acc}, float addrspace(1)* %o, align 4", "  ret void", "}"]
        prof = air.parse_air_llvm_ir("\n".join(lines), function_name="k")
        # 32 live scalars + the two pointer params (+ the last vector while unpacking).
        self.assertLessEqual(prof.est_live_regs_32b, 40)
        self.assertGreaterEqual(prof.est_live_regs_32b, 32)
        self.assertEqual(air._reg_width_32b("trunc i64 %x to i32"), 1)
        self.assertEqual(air._reg_width_32b("icmp ult i64 %a, %b"), 1)
        self.assertEqual(air._reg_width_32b("load <4 x float>, ptr addrspace(1) %p, align 16"), 4)
        self.assertEqual(air._reg_width_32b("insertelement <4 x float> %v, float %s, i64 0"), 4)
        self.assertEqual(air._reg_width_32b("zext i32 %x to i64"), 2)

    def test_identified_struct_types_are_not_live_ssa_values(self) -> None:
        ir = textwrap.dedent(
            """\
            %struct.P = type { i32, i32 }
            %struct.Q = type { i32, i32 }
            %struct.R = type { i32, i32 }
            define void @k(%struct.P addrspace(2)* %p, %struct.Q addrspace(2)* %q, %struct.R addrspace(2)* %r) {
            entry:
              %a = getelementptr inbounds %struct.P, %struct.P addrspace(2)* %p, i64 0, i32 0
              %b = getelementptr inbounds %struct.Q, %struct.Q addrspace(2)* %q, i64 0, i32 0
              %c = getelementptr inbounds %struct.R, %struct.R addrspace(2)* %r, i64 0, i32 0
              ret void
            }
            """
        )
        self.assertEqual(air.parse_air_llvm_ir(ir, function_name="k").est_live_regs_32b, 3)

    def test_numbered_type_does_not_hide_the_matching_numbered_ssa_value(self) -> None:
        # LLVM types and values live in separate namespaces: `%0 = type` is not the value %0.
        body = textwrap.dedent(
            """            define void @k(<4 x float> addrspace(1)* %out) {
            entry:
              %0 = load <4 x float>, <4 x float> addrspace(1)* %out, align 16
              %1 = load <4 x float>, <4 x float> addrspace(1)* %out, align 16
              br label %body
            body:
              %2 = fadd <4 x float> %0, %1
              store <4 x float> %2, <4 x float> addrspace(1)* %out, align 16
              ret void
            }
            """
        )
        plain = air.parse_air_llvm_ir(body, function_name="k").est_live_regs_32b
        typed = air.parse_air_llvm_ir("%0 = type { float }\n" + body, function_name="k").est_live_regs_32b
        self.assertEqual(typed, plain)


class DispatchAndReportRegressionTests(unittest.TestCase):
    def test_chained_ternaries_are_right_associative_like_c(self) -> None:
        expr = "N >= 1024 ? 256 : N >= 256 ? 128 : 32"
        self.assertEqual([eval_grid_dim(expr, {"N": n}) for n in (4096, 512, 64)], [256, 128, 32])
        self.assertEqual(eval_grid_dim("1 ? 2 : 0 ? 3 : 4", {}), 2)
        self.assertEqual(eval_grid_dim("0 ? 2 : 0 ? 3 : 4", {}), 4)
        self.assertEqual(eval_grid_dim("max(1, N > 0 ? N : 1)", {"N": 7}), 7)
        self.assertEqual(eval_grid_dim("(N > 4 ? 2 : 3) * 4", {"N": 7}), 8)

    def test_turn2_digest_tolerates_missing_measured_timings(self) -> None:
        src = "kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 1; }"
        row = {"workloads": [
            {"workload": "s1", "cand_us": None, "base_us": 3.0, "speedup": None},
            {"workload": "s2", "cand_us": 2.0, "base_us": 3.0, "speedup": 1.5},
        ]}
        with patch.object(air, "_toolchain_identity", return_value={}), \
             patch.dict(os.environ, {"METAL_XRAY_NO_REMOTE": "1"}):
            text = render_compact_turn2_digest(src, {"threads": [32], "grid": [4]}, [{"N": 128}], "m1",
                                               measured_score_row=row)
        self.assertIn("s1:0.0us/3.0us (0.00x)", text)

    def test_fusion_planner_tolerates_undeclared_intermediate_outputs(self) -> None:
        dag = SubgraphDAG("t", 1, {"x": TensorEdge("x", [1, 2048])},
                          [OpNode("a", "elementwise", ["x"], ["y"], 1e3)])
        plan = plan_subgraph_fusion(dag, "m1")
        self.assertEqual(plan.launches_after, 1)


class PoisonedXcrunCacheTests(_FakeToolchainCase):
    def test_local_xcrun_env_self_heals_poisoned_xcrun_db_via_xcrun_k(self) -> None:
        poison = self.root / "tc" / "poisoned_xcrun_db"
        poison.write_text("1", encoding="utf-8")
        (self.root / "tc" / "need_toolchains").write_text("1", encoding="utf-8")
        env = air.local_xcrun_env()
        self.assertFalse(poison.exists())
        self.assertIsNotNone(env)
        self.assertEqual(env.get("TOOLCHAINS"), "Metal")


if __name__ == "__main__":
    unittest.main()
