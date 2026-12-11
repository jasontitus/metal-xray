"""Unit tests for engine-agnostic `metal-xray llmprobe` runner and aggregation."""
from __future__ import annotations

import unittest

from unittest.mock import patch
import subprocess

from metal_xray import chip_profiles, cli
from metal_xray.llmprobe_runner import (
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
        rc = cli.main(["llmprobe", "--url", "127.0.0.1:8080", "--baseline-cmd", "a", "--output", "/tmp/x"])
        self.assertEqual(rc, 2)
        rc_missing = cli.main(["llmprobe", "--baseline-cmd", "a", "--output", "/tmp/x"])
        self.assertEqual(rc_missing, 2)

    def test_chip_profile_core_count_overrides_and_local_detection(self) -> None:
        p32 = chip_profiles.resolve_chip_profile("m5_max:32c")
        self.assertEqual(p32.gpu_family, "apple10")
        self.assertEqual(p32.gpu_cores, 32)
        self.assertAlmostEqual(p32.mma_tflops, 140.0 * (32.0 / 40.0), places=1)

        p80 = chip_profiles.resolve_chip_profile("m3_ultra_80c")
        self.assertEqual(p80.gpu_family, "apple9")
        self.assertEqual(p80.gpu_cores, 80)

        fake_ioreg = '  |   "model" = "Apple M5 Max"\n  |   "gpu-core-count" = 32\n'
        with patch.object(
            chip_profiles.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["ioreg"], 0, fake_ioreg, ""),
        ):
            auto = chip_profiles.resolve_chip_profile("local")
            self.assertEqual(auto.gpu_family, "apple10")
            self.assertEqual(auto.gpu_cores, 32)
            self.assertIn("32-core", auto.display_name)


if __name__ == "__main__":
    unittest.main()
