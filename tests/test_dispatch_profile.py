"""CPU-only unit tests and macOS clang++ compile smoke test for `metal_xray.dispatch_profile`."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from metal_xray.chip_profiles import _MODEL_TO_BASE_PROFILE, resolve_chip_profile, scale_chip_profile_cores
from metal_xray.cli import build_parser, main
from metal_xray.dispatch_profile import (
    DISPATCH_PROF_SRC,
    SCHEMA_VERSION,
    build_dispatch_profiler_dylib,
    compute_dylib_cache_key,
    describe_sram_occupancy,
    parse_dispatch_report,
    render_dispatch_markdown,
    run_dispatch_profile,
)


def _sample_raw_report() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "device_name": "Apple M1",
        "total_gpu_ms": 100.0,
        "total_dispatches": 150,
        "total_command_buffers": 155,
        "timed_command_buffers": 150,
        "skipped_command_buffers": 5,
        "kernels": [
            {
                "name": "rms_norm_f16",
                "gpu_ms": 12.5,
                "calls": 50,
                "exact_cb_calls": 50,
                "total_tgs": 200,
                "static_tg_bytes": 1024,
                "max_threads_per_tg": 1024,
                "simd_width": 32,
                "sample_grid": [4, 1, 1],
                "sample_tg": [256, 1, 1],
            },
            {
                "name": "qmv_q4_0_fast",
                "gpu_ms": 62.5,
                "calls": 80,
                "exact_cb_calls": 80,
                "total_tgs": 5120,
                "static_tg_bytes": 20480,
                "max_threads_per_tg": 512,
                "simd_width": 32,
                "sample_grid": [64, 1, 1],
                "sample_tg": [128, 1, 1],
            },
            {
                "name": "sdpa_decode_gqa",
                "gpu_ms": 25.0,
                "calls": 20,
                "exact_cb_calls": 20,
                "total_tgs": 160,
                "static_tg_bytes": 8256,
                "max_threads_per_tg": 1024,
                "simd_width": 32,
                "sample_grid": [8, 1, 1],
                "sample_tg": [256, 1, 1],
            },
        ],
    }


class TestDispatchProfileParsing(unittest.TestCase):
    def test_parse_sorts_and_enriches_v1_report(self) -> None:
        report = parse_dispatch_report(_sample_raw_report(), chip="m1_mini_8c", per_op=True, command=["python3", "bench.py"])
        self.assertEqual(report["schema_version"], SCHEMA_VERSION)
        self.assertEqual(report["attribution_mode"], "exact_per_op")
        self.assertEqual(report["exact_dispatch_ratio"], 1.0)
        self.assertEqual(report["total_dispatches"], 150)
        self.assertEqual(report["timed_command_buffers"], 150)
        self.assertEqual(report["skipped_command_buffers"], 5)
        self.assertEqual(report["chip"]["chip_id"], "m1_mini_8c")

        names = [k["name"] for k in report["kernels"]]
        self.assertEqual(names, ["qmv_q4_0_fast", "sdpa_decode_gqa", "rms_norm_f16"])

        top = report["kernels"][0]
        self.assertAlmostEqual(top["share_pct"], 62.5, places=2)
        self.assertAlmostEqual(top["avg_us"], 781.25, places=2)
        self.assertAlmostEqual(top["avg_tgs_per_call"], 64.0, places=2)
        self.assertFalse(top["low_grid_warning"])
        self.assertIn("1 TG/c", top["tg_occupancy_tier"])

        # rms_norm_f16 has 4 TGs/call < 8 GPU cores on M1 Mini and 12.5% share -> low_grid_warning
        rms = report["kernels"][2]
        self.assertTrue(rms["low_grid_warning"])

    def test_parse_legacy_prototype_schema_and_path_input(self) -> None:
        legacy = {
            "cb_count": 10,
            "dispatch_count": 40,
            "total_gpu_ms": 20.0,
            "kernels": [
                {
                    "name": "legacy_gemm",
                    "calls": 40,
                    "total_tgs": 640,
                    "static_tg_bytes": 16384,
                    "max_threads_per_tg": 1024,
                    "simd_width": 32,
                    "sample_grid": [16, 1, 1],
                    "sample_tg": [128, 1, 1],
                    "cb_weighted_gpu_ms": 20.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "legacy.json"
            p.write_text(json.dumps(legacy), encoding="utf-8")
            report = parse_dispatch_report(p, chip="m1_mini_8c")

        self.assertEqual(report["total_command_buffers"], 10)
        self.assertEqual(report["total_dispatches"], 40)
        self.assertEqual(report["attribution_mode"], "cb_weighted")
        self.assertEqual(report["kernels"][0]["gpu_ms"], 20.0)
        self.assertEqual(report["kernels"][0]["share_pct"], 100.0)

    def test_device_name_chip_inference(self) -> None:
        raw = _sample_raw_report()
        raw["device_name"] = "Apple M4 Pro"
        report = parse_dispatch_report(raw)
        self.assertEqual(report["chip"]["chip_id"], "m4_pro_16c")
        self.assertTrue(report["chip"]["has_dynamic_caching"])

    def test_every_chip_name_is_inferred_as_its_own_tier(self) -> None:
        for name, profile_id in _MODEL_TO_BASE_PROFILE.items():
            with self.subTest(name=name):
                raw = _sample_raw_report()
                raw["device_name"] = name.title()
                chip = parse_dispatch_report(raw)["chip"]
                self.assertEqual(re.sub(r"_\d+c$", "", chip["chip_id"]), re.sub(r"_\d+c$", "", profile_id))

    def test_m4_pro_defaults_name_a_gpu_that_exists(self) -> None:
        parser = build_parser()
        chips = [resolve_chip_profile("m4_pro"), resolve_chip_profile("apple9"),
                 *map(resolve_chip_profile, parser.parse_args(["dossier"]).chips.split(",")),
                 *map(resolve_chip_profile, parser.parse_args(["plan-fusion", "graph.json"]).chip.split(","))]
        for chip in chips:
            if "M4 Pro" in chip.display_name:
                self.assertIn(chip.gpu_cores, (16, 20))
        # The catalog entry matches what a 16-core M4 Pro detects for itself.
        scaled = scale_chip_profile_cores(resolve_chip_profile("m4_pro_20c"), 16)
        catalog = resolve_chip_profile("m4_pro_16c")
        for field in ("chip_id", "gpu_cores", "dram_bw_gbs", "slc_bw_gbs", "fp32_tflops", "fp16_tflops", "mma_tflops"):
            self.assertEqual(getattr(catalog, field), getattr(scaled, field), field)


class TestChipAwareSramNotes(unittest.TestCase):
    def test_apple7_fixed_32k_tiers(self) -> None:
        m1 = resolve_chip_profile("m1_mini_8c")
        self.assertFalse(m1.has_dynamic_caching)
        self.assertIn("32 KiB fixed pool", describe_sram_occupancy(0, m1))
        self.assertIn("4 TGs/core", describe_sram_occupancy(8192, m1))
        self.assertIn("+64 B over 8 KiB cliff", describe_sram_occupancy(8256, m1))
        self.assertIn("3 TGs/core", describe_sram_occupancy(10240, m1))
        self.assertIn("2 TGs/core", describe_sram_occupancy(16384, m1))
        self.assertIn("1 TG/core occupancy cliff", describe_sram_occupancy(20480, m1))
        self.assertIn("exceeds 32 KiB", describe_sram_occupancy(40960, m1))

    def test_apple9_and_apple10_dynamic_caching_notes(self) -> None:
        m4 = resolve_chip_profile("m4_pro_14c")
        m5 = resolve_chip_profile("m5_max_40c")
        self.assertTrue(m4.has_dynamic_caching)
        self.assertTrue(m5.has_dynamic_caching)

        note_m4_zero = describe_sram_occupancy(0, m4)
        self.assertIn("64 KiB Dynamic Caching", note_m4_zero)

        note_m4_heavy = describe_sram_occupancy(24576, m4)
        self.assertIn("Dynamic Caching", note_m4_heavy)
        self.assertIn("heavy SRAM pressure", note_m4_heavy)

        note_m5_mid = describe_sram_occupancy(12288, m5)
        self.assertIn("96 KiB Dynamic Caching", note_m5_mid)
        self.assertIn("registers & L1", note_m5_mid)


class TestMarkdownRendering(unittest.TestCase):
    def test_render_markdown_includes_table_and_sram_notes(self) -> None:
        report = parse_dispatch_report(_sample_raw_report(), chip="m1_mini_8c", per_op=False, command=["python3", "run.py"])
        md = render_dispatch_markdown(report, top_n=2)
        self.assertIn("# Metal X-Ray Dispatch Profile (Zero-Xcode)", md)
        self.assertIn("Apple M1 (8-core GPU, 8 GB)", md)
        self.assertIn("showing 2 of 3", md)
        table_section = md.split("## Chip-Aware SRAM")[0]
        self.assertIn("`qmv_q4_0_fast`", table_section)
        self.assertIn("`sdpa_decode_gqa`", table_section)
        self.assertNotIn("`rms_norm_f16`", table_section)
        self.assertIn("## Chip-Aware SRAM & Occupancy Notes", md)
        self.assertIn("under-fills GPU cores", md)
        self.assertIn("fixed 32 KiB", md)

    def test_render_markdown_cb_weighted_hint(self) -> None:
        raw = _sample_raw_report()
        for k in raw["kernels"]:
            k["exact_cb_calls"] = 0
        report = parse_dispatch_report(raw, chip="m4_pro_14c", per_op=False)
        md = render_dispatch_markdown(report)
        self.assertIn("Dynamic Caching", md)
        self.assertIn("--per-op", md)
        self.assertIn("MLX_MAX_OPS_PER_BUFFER=1", md)

    def test_render_markdown_empty_kernels(self) -> None:
        report = parse_dispatch_report({"total_gpu_ms": 0.0, "kernels": []}, chip="m1_mini_8c")
        md = render_dispatch_markdown(report)
        self.assertIn("No Metal compute dispatches were recorded", md)


class TestCacheKeyHashing(unittest.TestCase):
    def test_cache_key_deterministic_and_sensitive(self) -> None:
        base = compute_dylib_cache_key(b"source-v1", sdk_id="24A335", arch="arm64", compiler_version="clang 16")
        same = compute_dylib_cache_key(b"source-v1", sdk_id="24A335", arch="arm64", compiler_version="clang 16")
        self.assertEqual(base, same)
        self.assertEqual(len(base), 64)

        self.assertNotEqual(base, compute_dylib_cache_key(b"source-v2", sdk_id="24A335", arch="arm64", compiler_version="clang 16"))
        self.assertNotEqual(base, compute_dylib_cache_key(b"source-v1", sdk_id="24B999", arch="arm64", compiler_version="clang 16"))
        self.assertNotEqual(base, compute_dylib_cache_key(b"source-v1", sdk_id="24A335", arch="x86_64", compiler_version="clang 16"))
        self.assertNotEqual(base, compute_dylib_cache_key(b"source-v1", sdk_id="24A335", arch="arm64", compiler_version="clang 17"))


class TestRunDispatchProfileMocked(unittest.TestCase):
    def test_env_injection_per_op_and_keep_raw(self) -> None:
        captured_env: dict[str, str] = {}

        def fake_run(cmd, *, env=None, cwd=None, timeout=None, check=False):
            captured_env.update(env or {})
            out_path = Path(captured_env["METAL_XRAY_DISPATCH_OUT"] + ".4711")
            out_path.write_text(json.dumps(_sample_raw_report()), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as td:
            fake_dylib = Path(td) / "libmetal_dispatch_prof-deadbeef.dylib"
            fake_dylib.write_bytes(b"fake")
            with mock.patch("metal_xray.dispatch_profile.build_dispatch_profiler_dylib", return_value=fake_dylib), \
                 mock.patch("metal_xray.dispatch_profile.subprocess.run", side_effect=fake_run):
                report, rc = run_dispatch_profile(
                    ["python3", "bench.py", "--iters", "3"],
                    per_op=True,
                    chip="m1_mini_8c",
                    keep_raw=True,
                    env={"DYLD_INSERT_LIBRARIES": "/tmp/other.dylib"},
                )
            self.assertEqual(rc, 0)
            self.assertEqual(captured_env["MLX_MAX_OPS_PER_BUFFER"], "1")
            self.assertTrue(captured_env["DYLD_INSERT_LIBRARIES"].startswith(f"{fake_dylib}:/tmp/other.dylib"))
            self.assertIsNotNone(report["raw_path"])
            raw_file = Path(report["raw_path"])
            self.assertTrue(raw_file.is_file())
            raw_file.unlink(missing_ok=True)

    def test_every_process_of_the_command_is_counted(self) -> None:
        """A stand-in for the native library: each process writes its report when it exits, the launcher last."""
        worker = _sample_raw_report()
        other = json.loads(json.dumps(worker))
        other["kernels"][0].update(static_tg_bytes=2048, sample_grid=[2, 1, 1], total_tgs=None)
        other["kernels"][1]["name"] = "only_here"
        empty = {**worker, "device_name": "", "kernels": [], **{key: 0 for key in worker if key.startswith("total_")}}
        script = """import atexit, json, os, subprocess, sys
reports = json.loads(sys.argv[1])
def write():
    with open(f"{os.environ['METAL_XRAY_DISPATCH_OUT']}.{os.getpid()}", "w") as out:
        json.dump(reports[0], out)
atexit.register(write)
for child in reports[1:]:
    subprocess.run([sys.executable, __file__, json.dumps([child])], check=True)
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "launcher.py"
            path.write_text(script, encoding="utf-8")

            def profile(*reports: dict) -> dict:
                harmless = Path("/usr/lib/libSystem.B.dylib")  # macOS refuses to start with a missing library
                with mock.patch("metal_xray.dispatch_profile.build_dispatch_profiler_dylib", return_value=harmless):
                    report, code = run_dispatch_profile(
                        [sys.executable, str(path), json.dumps(reports)], env={**os.environ, "DYLD_INSERT_LIBRARIES": ""})
                self.assertEqual(code, 0)
                return report

            single = profile(empty, worker)
            self.assertEqual((single["total_dispatches"], single["gpu_processes"]), (150, 1))
            self.assertEqual(single["chip"]["chip_id"], "m1_mini_8c")
            both = profile(empty, worker, other)
            self.assertEqual((both["total_dispatches"], both["total_gpu_ms"], both["gpu_processes"]), (300, 200.0, 2))
            kernels = {row["name"]: row for row in both["kernels"]}
            self.assertEqual(len(kernels), 4)
            self.assertEqual(sum(row["share_pct"] for row in kernels.values()), 100.0)
            self.assertEqual((kernels["sdpa_decode_gqa"]["calls"], kernels["sdpa_decode_gqa"]["total_tgs"]), (40, 320))
            self.assertNotIn("mixed_pso", kernels["sdpa_decode_gqa"])
            mixed = kernels["rms_norm_f16"]
            self.assertEqual((mixed["mixed_pso"], mixed["mixed_geometry"], mixed["total_tgs"]), (True, True, None))
            self.assertIn("2 GPU processes", render_dispatch_markdown(both))
            self.assertIn("No Metal compute dispatches", render_dispatch_markdown(profile({**empty, "device_name": "Apple M1"})))

    def test_command_killed_by_a_signal_is_said_to_lack_its_own_work(self) -> None:
        # The stand-in worker writes its report; the launcher is killed before it can write one.
        script = """import json, os, signal, sys
with open(os.environ["METAL_XRAY_DISPATCH_OUT"] + ".4711", "w") as out:
    out.write(sys.argv[1])
if sys.argv[2] == "none":
    os.unlink(out.name)
if sys.argv[2] != "exit":
    os.kill(os.getpid(), signal.SIGTERM)
"""
        harmless = Path("/usr/lib/libSystem.B.dylib")  # macOS refuses to start with a missing library

        def profile(end: str) -> dict:
            with mock.patch("metal_xray.dispatch_profile.build_dispatch_profiler_dylib", return_value=harmless):
                return run_dispatch_profile([sys.executable, "-c", script, json.dumps(_sample_raw_report()), end],
                                            env={**os.environ, "DYLD_INSERT_LIBRARIES": ""})[0]

        killed = profile("kill")
        self.assertEqual((killed["exit_code"], killed["total_dispatches"]), (-15, 150))
        self.assertIn("ended by signal 15", killed["incomplete"])
        self.assertIn(killed["incomplete"], render_dispatch_markdown(killed))
        self.assertNotIn("incomplete", profile("exit"))
        with self.assertRaisesRegex(FileNotFoundError, "ended by signal 15"):
            profile("none")

    def test_missing_output_raises_file_not_found(self) -> None:
        def fake_run(cmd, *, env=None, cwd=None, timeout=None, check=False):
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as td:
            fake_dylib = Path(td) / "libmetal_dispatch_prof-deadbeef.dylib"
            fake_dylib.write_bytes(b"fake")
            with mock.patch("metal_xray.dispatch_profile.build_dispatch_profiler_dylib", return_value=fake_dylib), \
                 mock.patch("metal_xray.dispatch_profile.subprocess.run", side_effect=fake_run):
                with self.assertRaises(FileNotFoundError) as ctx:
                    run_dispatch_profile(["/usr/bin/python3", "-c", "pass"], chip="m1_mini_8c")
            self.assertIn("SIP", str(ctx.exception))


class TestDispatchProfileCLI(unittest.TestCase):
    def test_cli_arg_parsing(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "dispatch-profile",
                "--per-op",
                "--chip",
                "m4_pro_14c",
                "--json-out",
                "/tmp/out.json",
                "--md-out",
                "/tmp/out.md",
                "--keep-raw",
                "--top",
                "10",
                "--",
                "python3",
                "bench.py",
                "--iters",
                "5",
            ]
        )
        self.assertTrue(args.per_op)
        self.assertEqual(args.chip, "m4_pro_14c")
        self.assertEqual(args.json_out, "/tmp/out.json")
        self.assertEqual(args.md_out, "/tmp/out.md")
        self.assertTrue(args.keep_raw)
        self.assertEqual(args.top, 10)
        self.assertEqual(args.command, ["--", "python3", "bench.py", "--iters", "5"])

    def test_cli_main_writes_json_and_md_outputs(self) -> None:
        fake_report = parse_dispatch_report(_sample_raw_report(), chip="m1_mini_8c", per_op=True, command=["python3", "bench.py"])
        with tempfile.TemporaryDirectory() as td:
            json_out = Path(td) / "report.json"
            md_out = Path(td) / "report.md"
            with mock.patch("metal_xray.dispatch_profile.run_dispatch_profile", return_value=(fake_report, 0)) as m_run:
                rc = main(
                    [
                        "dispatch-profile",
                        "--per-op",
                        "--chip",
                        "m1_mini_8c",
                        "--json-out",
                        str(json_out),
                        "--md-out",
                        str(md_out),
                        "--",
                        "python3",
                        "bench.py",
                        "--flag",
                    ]
                )
            self.assertEqual(rc, 0)
            m_run.assert_called_once_with(
                ["python3", "bench.py", "--flag"],
                per_op=True,
                chip="m1_mini_8c",
                keep_raw=False,
            )
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())
            loaded = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], SCHEMA_VERSION)
            self.assertIn("qmv_q4_0_fast", md_out.read_text(encoding="utf-8"))

    def test_cli_missing_command_exits_2(self) -> None:
        rc = main(["dispatch-profile", "--per-op"])
        self.assertEqual(rc, 2)


class TestClangCompileSmoke(unittest.TestCase):
    @unittest.skipUnless(platform.system() == "Darwin", "macOS-only clang++ smoke test")
    def test_compile_dispatch_profiler_dylib_and_cache_hit(self) -> None:
        self.assertTrue(DISPATCH_PROF_SRC.is_file())
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            dylib1 = build_dispatch_profiler_dylib(cache_dir=cache_dir)
            self.assertTrue(dylib1.is_file())
            self.assertGreater(dylib1.stat().st_size, 1024)
            mtime1 = dylib1.stat().st_mtime_ns

            # Second call should hit the cache without recompiling
            dylib2 = build_dispatch_profiler_dylib(cache_dir=cache_dir)
            self.assertEqual(dylib1, dylib2)
            self.assertEqual(dylib2.stat().st_mtime_ns, mtime1)


if __name__ == "__main__":
    unittest.main()
