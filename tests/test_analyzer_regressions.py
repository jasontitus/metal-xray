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


class DisjointBranchThreadgroupAliasingTests(unittest.TestCase):
    def test_tg_uniform_disjoint_branches_with_hoisted_geps_detect_reclaimable_sram(self) -> None:
        from metal_xray.cost_model import evaluate_kernel_cost

        ir_text = textwrap.dedent(
            """\
            @_ZZ4foldE7fz_tg_a = internal addrspace(3) global [2048 x float] undef, align 16
            @_ZZ4foldE7fz_tg_b = internal addrspace(3) global [3968 x float] undef, align 16

            define void @fold(float addrspace(1)* %out, i32 %tg_x, i32 %tid) {
            entry:
              %pa = getelementptr inbounds [2048 x float], [2048 x float] addrspace(3)* @_ZZ4foldE7fz_tg_a, i32 0, i32 %tid
              %pb = getelementptr inbounds [3968 x float], [3968 x float] addrspace(3)* @_ZZ4foldE7fz_tg_b, i32 0, i32 %tid
              %is_a = icmp ult i32 %tg_x, 8
              br i1 %is_a, label %part_a, label %part_b

            part_a:
              store float 1.000000e+00, float addrspace(3)* %pa, align 4
              %va = load float, float addrspace(3)* %pa, align 4
              store float %va, float addrspace(1)* %out, align 4
              br label %done

            part_b:
              store float 2.000000e+00, float addrspace(3)* %pb, align 4
              %vb = load float, float addrspace(3)* %pb, align 4
              store float %vb, float addrspace(1)* %out, align 4
              br label %done

            done:
              ret void
            }

            !air.kernel = !{!0}
            !0 = !{void (float addrspace(1)*, i32, i32)* @fold, !1, !2}
            !1 = !{}
            !2 = !{!3, !4, !5}
            !3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
            !4 = !{i32 1, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tg_x"}
            !5 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            """
        )
        prof = air.parse_air_llvm_ir(ir_text, function_name="fold")
        self.assertEqual(prof.static_tg_bytes, 24064)
        self.assertEqual(prof.disjoint_tg_peak_bytes, 15872)
        self.assertEqual(prof.disjoint_tg_reclaimable_bytes, 8192)
        self.assertEqual(prof.disjoint_tg_alias_groups, [["fz_tg_a", "fz_tg_b"]])

        est = evaluate_kernel_cost(prof, {"threads": [128, 1, 1], "grid": [64, 1, 1]}, [{"N": 1024}], "m2_max")
        self.assertTrue(
            any("DISJOINT_BRANCH_TG_ALIASING(static=24064B->peak=15872B,reclaim=8192B,tgs_per_core=1->2)" in f
                for f in est.bottleneck_flags),
            est.bottleneck_flags,
        )
        # If PSO reflection proves the compiler already specialized away the dead array, do not double-claim reclaim.
        prof.pso_static_tg_bytes = 15872
        est_folded = evaluate_kernel_cost(prof, {"threads": [128, 1, 1], "grid": [64, 1, 1]}, [{"N": 1024}], "m2_max")
        self.assertFalse(any("DISJOINT_BRANCH_TG_ALIASING" in f for f in est_folded.bottleneck_flags))

    def test_tg_uniform_pointer_select_and_multi_array_branch_packing(self) -> None:
        # Pattern 1: `(BK <= 16) ? KVs16 : KVs32` uniform pointer select (12288B + 20480B = 32768B -> 20480B).
        select_ir = textwrap.dedent(
            """\
            @_ZZ6qsplitE5KVs16 = internal addrspace(3) global [6144 x half] undef, align 16
            @_ZZ6qsplitE5KVs32 = internal addrspace(3) global [10240 x half] undef, align 16

            define void @qsplit(half addrspace(1)* %out, i32 %bk, i32 %tid) {
            entry:
              %p16 = getelementptr inbounds [6144 x half], [6144 x half] addrspace(3)* @_ZZ6qsplitE5KVs16, i32 0, i32 0
              %p32 = getelementptr inbounds [10240 x half], [10240 x half] addrspace(3)* @_ZZ6qsplitE5KVs32, i32 0, i32 0
              %le16 = icmp sle i32 %bk, 16
              %kvs = select i1 %le16, half addrspace(3)* %p16, half addrspace(3)* %p32
              %slot = getelementptr inbounds half, half addrspace(3)* %kvs, i32 %tid
              store half 0xH3C00, half addrspace(3)* %slot, align 2
              %v = load half, half addrspace(3)* %slot, align 2
              store half %v, half addrspace(1)* %out, align 2
              ret void
            }

            !air.kernel = !{!0}
            !0 = !{void (half addrspace(1)*, i32, i32)* @qsplit, !1, !2}
            !1 = !{}
            !2 = !{!3, !4, !5}
            !3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"out"}
            !4 = !{i32 1, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"bk"}
            !5 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            """
        )
        p_sel = air.parse_air_llvm_ir(select_ir, function_name="qsplit")
        self.assertEqual(p_sel.static_tg_bytes, 32768)
        self.assertEqual(p_sel.disjoint_tg_peak_bytes, 20480)
        self.assertEqual(p_sel.disjoint_tg_reclaimable_bytes, 12288)
        self.assertEqual(p_sel.disjoint_tg_alias_groups, [["KVs16", "KVs32"]])

        # Pattern 2: Branch A uses a1(4096B)+a2(4096B) together; Branch B uses b1(8192B). Constructive slab = 8192B!
        multi_ir = textwrap.dedent(
            """\
            @_ZZ5multiE2a1 = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZ5multiE2a2 = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZ5multiE2b1 = internal addrspace(3) global [2048 x float] undef, align 16

            define void @multi(float addrspace(1)* %out, i32 %tg_x, i32 %tid) {
            entry:
              %c = icmp eq i32 %tg_x, 0
              br i1 %c, label %br_a, label %br_b
            br_a:
              %pa1 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ5multiE2a1, i32 0, i32 %tid
              %pa2 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ5multiE2a2, i32 0, i32 %tid
              store float 1.000000e+00, float addrspace(3)* %pa1, align 4
              store float 2.000000e+00, float addrspace(3)* %pa2, align 4
              ret void
            br_b:
              %pb1 = getelementptr inbounds [2048 x float], [2048 x float] addrspace(3)* @_ZZ5multiE2b1, i32 0, i32 %tid
              store float 3.000000e+00, float addrspace(3)* %pb1, align 4
              ret void
            }

            !air.kernel = !{!0}
            !0 = !{void (float addrspace(1)*, i32, i32)* @multi, !1, !2}
            !1 = !{}
            !2 = !{!3, !4, !5}
            !3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
            !4 = !{i32 1, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tg_x"}
            !5 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            """
        )
        p_mul = air.parse_air_llvm_ir(multi_ir, function_name="multi")
        self.assertEqual(p_mul.static_tg_bytes, 16384)
        self.assertEqual(p_mul.disjoint_tg_peak_bytes, 8192)
        self.assertEqual(p_mul.disjoint_tg_reclaimable_bytes, 8192)
        self.assertEqual(p_mul.disjoint_tg_alias_groups, [["a1", "a2", "b1"]])

    def test_sequential_loop_and_thread_divergent_branches_are_never_falsely_aliased(self) -> None:
        # 1. Sequential two-phase usage in the same TG invocation -> NOT disjoint branches.
        seq_ir = textwrap.dedent(
            """\
            @_ZZ3seqE2s1 = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZ3seqE2s2 = internal addrspace(3) global [1024 x float] undef, align 16

            define void @seq(float addrspace(1)* %out, i32 %tid) {
            entry:
              %p1 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ3seqE2s1, i32 0, i32 %tid
              store float 1.000000e+00, float addrspace(3)* %p1, align 4
              br label %phase2
            phase2:
              %p2 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ3seqE2s2, i32 0, i32 %tid
              store float 2.000000e+00, float addrspace(3)* %p2, align 4
              ret void
            }
            """
        )
        p_seq = air.parse_air_llvm_ir(seq_ir, function_name="seq")
        self.assertEqual(p_seq.disjoint_tg_reclaimable_bytes, 0)
        self.assertEqual(p_seq.disjoint_tg_alias_groups, [])

        # 2. Loop-carried `if/else` on loop step -> both branches execute across iterations -> NOT disjoint.
        loop_ir = textwrap.dedent(
            """\
            @_ZZ4loopE2l1 = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZ4loopE2l2 = internal addrspace(3) global [1024 x float] undef, align 16

            define void @loop(float addrspace(1)* %out, i32 %tg_x) {
            entry:
              br label %hdr
            hdr:
              %i = phi i32 [ 0, %entry ], [ %next, %latch ]
              %even = icmp eq i32 %i, 0
              br i1 %even, label %b1, label %b2
            b1:
              %p1 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ4loopE2l1, i32 0, i32 0
              store float 1.000000e+00, float addrspace(3)* %p1, align 4
              br label %latch
            b2:
              %p2 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ4loopE2l2, i32 0, i32 0
              store float 2.000000e+00, float addrspace(3)* %p2, align 4
              br label %latch
            latch:
              %next = add i32 %i, 1
              %cont = icmp slt i32 %next, 4
              br i1 %cont, label %hdr, label %exit
            exit:
              ret void
            }
            """
        )
        p_loop = air.parse_air_llvm_ir(loop_ir, function_name="loop")
        self.assertEqual(p_loop.disjoint_tg_reclaimable_bytes, 0)

        # 3. Warp/thread-divergent `if (tid < 64)` routed through a control-dependent `phi` -> concurrent in one TG!
        div_ir = textwrap.dedent(
            """\
            @_ZZ3divE2w1 = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZ3divE2w2 = internal addrspace(3) global [1024 x float] undef, align 16

            define void @div(float addrspace(1)* %out, i32 %tid) {
            entry:
              %low = icmp ult i32 %tid, 64
              br i1 %low, label %set_true, label %merge
            set_true:
              br label %merge
            merge:
              %flag = phi i1 [ true, %set_true ], [ false, %entry ]
              br i1 %flag, label %warp_a, label %warp_b
            warp_a:
              %p1 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ3divE2w1, i32 0, i32 %tid
              store float 1.000000e+00, float addrspace(3)* %p1, align 4
              ret void
            warp_b:
              %p2 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ3divE2w2, i32 0, i32 %tid
              store float 2.000000e+00, float addrspace(3)* %p2, align 4
              ret void
            }

            !air.kernel = !{!0}
            !0 = !{void (float addrspace(1)*, i32)* @div, !1, !2}
            !1 = !{}
            !2 = !{!3, !4}
            !3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
            !4 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            """
        )
        p_div = air.parse_air_llvm_ir(div_ir, function_name="div")
        self.assertEqual(p_div.disjoint_tg_reclaimable_bytes, 0)
        self.assertEqual(p_div.disjoint_tg_alias_groups, [])

    def test_adversarial_loop_pingpong_select_divergent_alloca_const_escape_and_host_name(self) -> None:
        from metal_xray.cost_model import evaluate_kernel_cost

        # 1. Loop-varying ping-pong `select` (even/odd step) MUST NOT be aliased.
        pingpong_ir = textwrap.dedent(
            """\
            @_ZZ4kernE6cache0 = internal addrspace(3) global [2048 x float] undef, align 16
            @_ZZ4kernE6cache1 = internal addrspace(3) global [2048 x float] undef, align 16
            define void @kern(float addrspace(1)* %out, i32 %tid) {
            entry:
              %p0 = getelementptr inbounds [2048 x float], [2048 x float] addrspace(3)* @_ZZ4kernE6cache0, i32 0, i32 0
              %p1 = getelementptr inbounds [2048 x float], [2048 x float] addrspace(3)* @_ZZ4kernE6cache1, i32 0, i32 0
              br label %loop
            loop:
              %step = phi i32 [ 0, %entry ], [ %next, %loop ]
              %b = and i32 %step, 1
              %even = icmp eq i32 %b, 0
              %buf = select i1 %even, float addrspace(3)* %p0, float addrspace(3)* %p1
              %slot = getelementptr inbounds float, float addrspace(3)* %buf, i32 %tid
              %v = load float, float addrspace(3)* %slot, align 4
              %v2 = fadd float %v, 1.000000e+00
              store float %v2, float addrspace(3)* %slot, align 4
              %next = add i32 %step, 1
              %cont = icmp slt i32 %next, 4
              br i1 %cont, label %loop, label %exit
            exit:
              store float %v2, float addrspace(1)* %out, align 4
              ret void
            }
            !air.kernel = !{!0}
            !0 = !{void (float addrspace(1)*, i32)* @kern, !1, !2}
            !1 = !{}
            !2 = !{!3, !4}
            !3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
            !4 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            """
        )
        self.assertEqual(air.parse_air_llvm_ir(pingpong_ir, function_name="kern").disjoint_tg_reclaimable_bytes, 0)

        # 2. Divergent `alloca` written inside a loop (`if (tid >= 64) flag = 1`) and branched on after the loop.
        div_alloca_loop_ir = textwrap.dedent(
            """\
            @_ZZ4dlopE10TileA_Even = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZ4dlopE10TileB_Even = internal addrspace(3) global [1024 x float] undef, align 16
            define void @dlop(float addrspace(1)* %out, i32 %tid) {
            entry:
              %flag = alloca i8, align 1
              store i8 0, i8* %flag, align 1
              br label %hdr
            hdr:
              %i = phi i32 [ 0, %entry ], [ %ni, %latch ]
              %hi = icmp uge i32 %tid, 64
              br i1 %hi, label %set_f, label %latch
            set_f:
              store i8 1, i8* %flag, align 1
              br label %latch
            latch:
              %ni = add i32 %i, 1
              %c = icmp slt i32 %ni, 2
              br i1 %c, label %hdr, label %after
            after:
              %fv = load i8, i8* %flag, align 1
              %cond = icmp ne i8 %fv, 0
              br i1 %cond, label %use_b, label %use_a
            use_a:
              %pa = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ4dlopE10TileA_Even, i32 0, i32 %tid
              store float 1.000000e+00, float addrspace(3)* %pa, align 4
              ret void
            use_b:
              %pb = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ4dlopE10TileB_Even, i32 0, i32 %tid
              store float 2.000000e+00, float addrspace(3)* %pb, align 4
              ret void
            }
            !air.kernel = !{!0}
            !0 = !{void (float addrspace(1)*, i32)* @dlop, !1, !2}
            !1 = !{}
            !2 = !{!3, !4}
            !3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
            !4 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            """
        )
        self.assertEqual(air.parse_air_llvm_ir(div_alloca_loop_ir, function_name="dlop").disjoint_tg_reclaimable_bytes, 0)

        # 3. Module-level `@__const` pointer table escape + `[[host_name]]` template mangling + `'E'`/`_0` demangling.
        const_esc_ir = textwrap.dedent(
            """\
            @_ZZ4ptrsE4tg_a = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZ4ptrsE4tg_b = internal addrspace(3) global [1024 x float] undef, align 16
            @__const.ptrs.tbl = private unnamed_addr addrspace(2) constant [2 x [1024 x float] addrspace(3)*] [[1024 x float] addrspace(3)* @_ZZ4ptrsE4tg_a, [1024 x float] addrspace(3)* @_ZZ4ptrsE4tg_b]
            define void @ptrs(float addrspace(1)* %out, i32 %tid) {
            entry:
              %pp = getelementptr inbounds [2 x [1024 x float] addrspace(3)*], [2 x [1024 x float] addrspace(3)*] addrspace(2)* @__const.ptrs.tbl, i32 0, i32 0
              %arr = load [1024 x float] addrspace(3)*, [1024 x float] addrspace(3)* addrspace(2)* %pp, align 8
              %el = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* %arr, i32 0, i32 %tid
              store float 1.000000e+00, float addrspace(3)* %el, align 4
              ret void
            }
            """
        )
        self.assertEqual(air.parse_air_llvm_ir(const_esc_ir, function_name="ptrs").disjoint_tg_reclaimable_bytes, 0)

        # 4. `[[host_name]]` C++ template mangling (`@_ZZN4k_188entry_s0...E10TileA_Even` / `3buf_0`) in a multi-fn module,
        #    plus `pso_static_tg_bytes == 0` guard in `cost_model`.
        hostname_ir = textwrap.dedent(
            """\
            @_ZZN4k_188entry_s0IDF16bEEvE10TileA_Even = internal addrspace(3) global [2048 x float] undef, align 16
            @_ZZN4k_188entry_s0IDF16bEEvE3buf = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZN4k_188entry_s0IDF16bEEvE3buf_0 = internal addrspace(3) global [1024 x float] undef, align 16
            @_ZZ5otherE5other = internal addrspace(3) global [4096 x float] undef, align 16

            define void @other(float addrspace(1)* %out) {
            entry:
              ret void
            }

            define void @sushi_k_host_named(float addrspace(1)* %out, i32 %tg_x, i32 %tid) {
            entry:
              %c = icmp ult i32 %tg_x, 4
              br i1 %c, label %b0, label %b1
            b0:
              %p0 = getelementptr inbounds [2048 x float], [2048 x float] addrspace(3)* @_ZZN4k_188entry_s0IDF16bEEvE10TileA_Even, i32 0, i32 %tid
              store float 1.000000e+00, float addrspace(3)* %p0, align 4
              ret void
            b1:
              %p1 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZN4k_188entry_s0IDF16bEEvE3buf, i32 0, i32 %tid
              %p2 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZN4k_188entry_s0IDF16bEEvE3buf_0, i32 0, i32 %tid
              store float 2.000000e+00, float addrspace(3)* %p1, align 4
              store float 3.000000e+00, float addrspace(3)* %p2, align 4
              ret void
            }
            !air.kernel = !{!0}
            !0 = !{void (float addrspace(1)*, i32, i32)* @sushi_k_host_named, !1, !2}
            !1 = !{}
            !2 = !{!3, !4, !5}
            !3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
            !4 = !{i32 1, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tg_x"}
            !5 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            """
        )
        p_hn = air.parse_air_llvm_ir(hostname_ir, function_name="sushi_k_host_named")
        self.assertEqual(p_hn.static_tg_bytes, 16384)
        self.assertEqual(p_hn.disjoint_tg_peak_bytes, 8192)
        self.assertEqual(p_hn.disjoint_tg_reclaimable_bytes, 8192)
        self.assertEqual(p_hn.disjoint_tg_alias_groups, [["TileA_Even", "buf", "buf#2"]])
        p_hn.pso_static_tg_bytes = 0
        est_zero = evaluate_kernel_cost(p_hn, {"threads": [128, 1, 1], "grid": [64, 1, 1]}, [{"N": 1024}], "m2_max")
        self.assertFalse(any("DISJOINT_BRANCH_TG_ALIASING" in f for f in est_zero.bottleneck_flags))


if __name__ == "__main__":
    unittest.main()
