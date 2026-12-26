"""Unit tests for engine-agnostic `metal-xray llmprobe` runner and aggregation."""
from __future__ import annotations

import contextlib
import io
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import chip_profiles, cli, llmprobe_runner
from metal_xray.llmprobe_runner import (
    _assert_port_free,
    build_abba_schedule,
    extract_llmprobe_metrics,
    summarize_abba_passes,
)


class LlmprobeRunnerTests(unittest.TestCase):
    def test_build_abba_schedule_is_palindromic_per_round(self) -> None:
        s1 = build_abba_schedule(1)
        self.assertEqual(
            [arm for arm, _ in s1],
            ["baseline", "candidate", "candidate", "baseline"],
        )
        s2 = build_abba_schedule(2)
        self.assertEqual(
            [arm for arm, _ in s2],
            [
                "baseline", "candidate", "candidate", "baseline",
                "candidate", "baseline", "baseline", "candidate",
            ],
        )
        with self.assertRaises(ValueError):
            build_abba_schedule(0)

    def test_extract_metrics_and_fallback_from_context_scaling(self) -> None:
        report = {
            "bench": {
                "decodeTokPerSec": {"median": 124.5, "min": 122.0, "max": 126.1},
                "prefillTokPerSec": None,
                "ttftMs": {"median": 180.0, "min": 175.0, "max": 190.0},
                "speculative": {"tokensPerStep": 3.25},
                "contextScaling": [
                    {
                        "label": "4k",
                        "tokens": 4096,
                        "decodeTokPerSec": 123.0,
                        "prefillTokPerSec": 1410.0,
                        "ttftMs": 2900.0,
                        "speculative": {"tokensPerStep": 3.20},
                    },
                    {
                        "label": "16k",
                        "tokens": 16384,
                        "decodeTokPerSec": 118.4,
                        "prefillTokPerSec": 1350.0,
                        "ttftMs": 12100.0,
                        "speculative": {"tokensPerStep": 3.10},
                    },
                ],
            }
        }
        log_txt = "[spec-stats] mode=mtp attempts=20\n[spec-stats] mode=mtp attempts=22\n"
        m = extract_llmprobe_metrics(report, server_log_text=log_txt)
        self.assertEqual(m["decode_tok_per_sec"]["median"], 124.5)
        self.assertEqual(m["prefill_tok_per_sec"]["median"], 1410.0)
        self.assertEqual(m["tokens_per_step"], 3.25)
        self.assertEqual(m["engaged_spec_mode"], "mtp")
        self.assertEqual(len(m["context_scaling"]), 2)

    def test_extract_metrics_parses_real_llmprobe_v2_target_tokens_schema(self) -> None:
        v2_report = {
            "version": 2,
            "bench": {
                "decodeTokPerSec": {"median": 90.0, "min": 89.7, "max": 92.9},
                "prefillTokPerSec": {"median": 865.2, "min": 858.5, "max": 866.1},
                "ttftMs": {"median": 287.0, "min": 246.0, "max": 306.0},
                "speculative": {"predictableTokPerSec": 152.4, "novelTokPerSec": 75.1, "tokensPerStep": 5.82},
                "batching": {"streams": 4, "decodeSumTokPerSec": 540.2},
                "contextScaling": [
                    {
                        "targetTokens": 4096,
                        "inputTokens": 4161,
                        "decodeTokPerSec": 83.1,
                        "prefillTokPerSec": 903.0,
                        "ttftMs": 4618.0,
                        "speculative": {"predictableTokPerSec": 131.5, "tokensPerStep": 2.87},
                    },
                    {
                        "targetTokens": 16384,
                        "inputTokens": 16504,
                        "decodeTokPerSec": 92.3,
                        "prefillTokPerSec": 855.0,
                        "ttftMs": 19264.0,
                        "speculative": {"predictableTokPerSec": 135.8, "tokensPerStep": 3.25},
                    },
                ],
            },
        }
        m = extract_llmprobe_metrics(v2_report)
        self.assertEqual([r["label"] for r in m["context_scaling"]], ["4k", "16k"])
        self.assertEqual([r["tokens"] for r in m["context_scaling"]], [4096, 16384])
        self.assertEqual(m["predictable_tok_per_sec"], 152.4)
        self.assertEqual(m["batching_decode_sum_tok_per_sec"], 540.2)
        self.assertEqual(m["context_scaling"][0]["predictable_tok_per_sec"], 131.5)

    def test_summarize_abba_passes_computes_paired_medians_and_ttft_speedup(self) -> None:
        def _mk_pass(arm: str, dec: float, pref: float, ttft: float, r4_dec: float) -> dict:
            rep = {
                "bench": {
                    "decodeTokPerSec": {"median": dec},
                    "prefillTokPerSec": {"median": pref},
                    "ttftMs": {"median": ttft},
                    "speculative": {"tokensPerStep": 3.0},
                    "contextScaling": [
                        {"label": "4k", "tokens": 4096, "decodeTokPerSec": r4_dec, "prefillTokPerSec": pref, "ttftMs": ttft}
                    ],
                }
            }
            return {"arm": arm, "metrics": extract_llmprobe_metrics(rep, "[spec-stats] mode=mtp")}

        passes = [
            _mk_pass("baseline", 100.0, 800.0, 200.0, 98.0),
            _mk_pass("candidate", 125.0, 1000.0, 160.0, 122.5),
            _mk_pass("candidate", 127.0, 1020.0, 158.0, 124.5),
            _mk_pass("baseline", 102.0, 820.0, 198.0, 100.0),
        ]
        s = summarize_abba_passes(passes)
        self.assertAlmostEqual(s["decode_tok_per_sec"]["baseline_median"], 101.0)
        self.assertAlmostEqual(s["decode_tok_per_sec"]["candidate_median"], 126.0)
        self.assertGreater(s["decode_tok_per_sec"]["pct_gain"], 24.0)
        # Lower TTFT is faster (> 1.0x speedup)
        self.assertGreater(s["ttft_ms"]["speedup_x"], 1.24)
        self.assertEqual(s["candidate_spec_modes"], ["mtp"])
        self.assertGreater(s["context_scaling"]["4k"]["decode_tok_per_sec"]["pct_gain"], 24.0)

    def test_cli_validation_rejects_mixed_url_and_commands(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            rc = cli.main(["llmprobe", "--url", "127.0.0.1:8080", "--baseline-cmd", "a", "--output", "/tmp/x"])
            self.assertEqual(rc, 2)
            rc_missing = cli.main(["llmprobe", "--baseline-cmd", "a", "--output", "/tmp/x"])
            self.assertEqual(rc_missing, 2)

    def test_failed_thermal_gate_stops_before_the_timed_prompts(self) -> None:
        passed = {"available": True, "passed": True}
        hot = {"available": True, "passed": False, "gpu_temp_c": 71.0, "cpu_temp_c": 64.0, "waited_s": 180.0}
        missing = {"available": False, "passed": False, "reason": "macmon unavailable"}
        command = f'{sys.executable} -c "import time; time.sleep(60)" {{port}}'
        endpoint = ["--url", "127.0.0.1:8080"]
        abba = ["--baseline-cmd", command, "--candidate-cmd", command, "--port", "18251"]
        for arguments, gates, reason in ((endpoint, [missing], "macmon unavailable"), (endpoint, [hot], "71.0 C"),
                                         (abba, [missing], "macmon unavailable"), (abba, [passed, hot], "71.0 C")):
            with self.subTest(arguments=arguments[0], gates=gates), tempfile.TemporaryDirectory() as directory, \
                 patch.object(llmprobe_runner, "wait_thermal_gate", side_effect=gates), \
                 patch.object(llmprobe_runner, "_run_llmprobe_cli") as timed, \
                 patch.object(llmprobe_runner, "local_worker_hygiene", return_value={}), \
                 patch.object(llmprobe_runner, "_gpu_lock_context", return_value=contextlib.nullcontext()), \
                 patch.object(llmprobe_runner, "suppress_macos_app_nap", return_value=contextlib.nullcontext()), \
                 patch.object(llmprobe_runner, "_check_uncontended_local_gpu"), \
                 patch.object(llmprobe_runner, "_wait_http_ready", return_value="model"), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors:
                code = cli.main(["llmprobe", *arguments, "--thermal-gate", "50", "--output", f"{directory}/out"])
                self.assertEqual(code, 2)
                self.assertIn("Thermal gate of 50 C not reached", errors.getvalue())
                self.assertIn(reason, errors.getvalue())
                timed.assert_not_called()
                self.assertFalse(os.path.exists(f"{directory}/out/summary.json"))

    def test_assert_port_free_rejects_dual_stack_loopback_and_wildcard_listeners(self) -> None:
        for fam, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET, "0.0.0.0")):
            with socket.socket(fam, socket.SOCK_STREAM) as srv:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind((addr, 0))
                srv.listen(1)
                port = srv.getsockname()[1]
                with patch("metal_xray.llmprobe_runner._run_lsof_listeners", return_value=[]):
                    with self.assertRaisesRegex(ValueError, "already occupied"):
                        _assert_port_free(port)
        if socket.has_ipv6:
            for addr6 in ("::1", "::"):
                try:
                    srv6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
                except OSError:
                    break
                with srv6:
                    srv6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    if addr6 == "::":
                        try:
                            srv6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                        except OSError:
                            pass
                    srv6.bind((addr6, 0))
                    srv6.listen(1)
                    port6 = srv6.getsockname()[1]
                    with patch("metal_xray.llmprobe_runner._run_lsof_listeners", return_value=[]):
                        with self.assertRaisesRegex(ValueError, "already occupied"):
                            _assert_port_free(port6)

    def test_chip_profile_core_count_overrides_and_local_detection(self) -> None:
        p32 = chip_profiles.resolve_chip_profile("m5_max:32c")
        self.assertEqual(p32.gpu_family, "apple10")
        self.assertEqual(p32.gpu_cores, 32)
        self.assertAlmostEqual(p32.mma_tflops, 140.0 * (32.0 / 40.0), places=1)

        p80 = chip_profiles.resolve_chip_profile("m3_ultra_80c")
        self.assertEqual(p80.gpu_family, "apple9")
        self.assertEqual(p80.gpu_cores, 80)

        # M2 Ultra is dual-die Apple8 (24 simdgroups/core, not 32)
        m2u = chip_profiles.resolve_chip_profile("m2_ultra_76c")
        self.assertEqual(m2u.max_simdgroups_per_core, 24)

        # M4 Ultra uses metal3.2 and M4 per-core TFLOPS, not M3 fallback
        fake_m4u = '  |   "model" = "Apple M4 Ultra"\n  |   "gpu-core-count" = 80\n'
        with patch.object(
            chip_profiles.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["ioreg"], 0, fake_m4u, ""),
        ):
            m4u = chip_profiles.resolve_chip_profile("local")
            self.assertEqual(m4u.metal_std, "metal3.2")
            self.assertGreater(m4u.fp32_tflops, 50.0)

        # Base Apple M2 (10c) preserves 100 GB/s DRAM bus (no 4x Max DRAM distortion)
        fake_m2 = '  |   "model" = "Apple M2"\n  |   "gpu-core-count" = 8\n'
        with patch.object(
            chip_profiles.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["ioreg"], 0, fake_m2, ""),
        ):
            m2_8c = chip_profiles.resolve_chip_profile("local")
            self.assertEqual(m2_8c.chip_id, "m2_8c")
            self.assertEqual(m2_8c.dram_bw_gbs, 100.0)

        # Binned Max chips have a narrower memory bus, also when they detect themselves
        for name, bandwidth in (("m3_max:30c", 300.0), ("m3_max", 400.0), ("m4_max:32c", 410.0),
                                ("m4_max", 546.0), ("m5_max:32c", 460.0), ("m5_max", 614.0), ("m2_max:30c", 400.0), ("m4_pro:16c", 273.0)):
            with self.subTest(name=name):
                self.assertEqual(chip_profiles.resolve_chip_profile(name).dram_bw_gbs, bandwidth)
        for model, cores, bandwidth in (("Apple M3 Max", 30, 300.0), ("Apple M4 Max", 32, 410.0),
                                        ("Apple M5 Max", 32, 460.0)):
            fake = f'  |   "model" = "{model}"\n  |   "gpu-core-count" = {cores}\n'
            with self.subTest(model=model), patch.object(
                    chip_profiles.subprocess, "run",
                    return_value=subprocess.CompletedProcess(["ioreg"], 0, fake, "")):
                self.assertEqual(chip_profiles.resolve_chip_profile("local").dram_bw_gbs, bandwidth)

        # METAL_XRAY_HOST_CHIPS supports HOST_TO_CHIP aliases with :Nc overrides
        with patch.dict("os.environ", {"METAL_XRAY_HOST_CHIPS": "laptop.local=m5_max:32c"}):
            mapped = chip_profiles.resolve_chip_profile("laptop.local")
            self.assertEqual(mapped.gpu_cores, 32)
            self.assertEqual(mapped.gpu_family, "apple10")

    def test_metric_guards_reject_bool_nan_and_missing_decode(self) -> None:
        from metal_xray.llmprobe_runner import _expand_server_cmd
        argv = _expand_server_cmd("mlx-serve --model ~/models/m1 --cache=~/c --port {port}", "127.0.0.1", 18250, real_home="/real/home")
        self.assertIn("/real/home/models/m1", argv)
        self.assertIn("--cache=/real/home/c", argv)

        bad_rep = {
            "bench": {
                "decodeTokPerSec": {"median": True},
                "contextScaling": [{"tokens": True, "decodeTokPerSec": float("nan")}],
            }
        }
        m = extract_llmprobe_metrics(bad_rep, "[spec-stats] mode=none")
        self.assertIsNone(m["decode_tok_per_sec"]["median"])
        self.assertIsNone(m["engaged_spec_mode"])
        self.assertIsNone(m["context_scaling"][0]["tokens"])
        with self.assertRaisesRegex(ValueError, "missing valid decodeTokPerSec"):
            summarize_abba_passes([{"arm": "baseline", "metrics": m}, {"arm": "candidate", "metrics": m}])


if __name__ == "__main__":
    unittest.main()
