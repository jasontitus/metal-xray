"""Probe-and-pick: parity gate, device-scoped cache, and no guessing without evidence."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import pick as pick_mod


def spec(source="kernel void k() {}", **overrides):
    document = {
        "id": "demo.kernel",
        "source": source,
        "variants": [{"label": "unrolled", "function_name": "base"},
                     {"label": "no-unroll", "function_name": "opt"}],
        "grid": [1, 256, 1], "threads": [128, 1, 1],
        "buffers": [{"binding_index": 0, "size_bytes": 16, "init": "bf16_rand", "writable": False}],
        "check_buffer_index": 0, "check_elements": 4, "check_dtype": "bf16",
        "atol": 0.0, "rtol": 0.0,
    }
    document.update(overrides)
    return document


def rows(us=(100.0, 40.0), parity=True, diff=0.0):
    return {"ok": True, "results": [
        {"label": "unrolled", "samples_us": [us[0]] * 3, "parity_ok": True, "max_abs_diff": 0.0,
         "pso_max_threads_per_tg": 384, "pso_static_tg_bytes": 256},
        {"label": "no-unroll", "samples_us": [us[1]] * 3, "parity_ok": parity, "max_abs_diff": diff,
         "pso_max_threads_per_tg": 640, "pso_static_tg_bytes": 256},
    ]}


class PickTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name) / "picks.json"
        patcher = patch.object(pick_mod, "device_identity", return_value={"name": "Apple M2 Max", "families": ["apple8"]})
        self.identity = patcher.start()
        self.addCleanup(patcher.stop)

    def test_picks_the_faster_variant_and_reuses_the_cache(self):
        calls = []

        def probe(payload):
            calls.append(payload)
            return rows()

        first = pick_mod.pick(spec(), cache_path=self.cache, probe=probe)
        self.assertTrue(first["ok"])
        self.assertFalse(first["cached"])
        self.assertEqual(first["winner"], "no-unroll")
        self.assertAlmostEqual(first["speedup_vs_baseline"], 2.5)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["abba_rounds"], 5)
        self.assertNotIn("repeats", calls[0])

        second = pick_mod.pick(spec(), cache_path=self.cache, probe=probe)
        self.assertTrue(second["cached"])
        self.assertEqual(second["winner"], "no-unroll")
        self.assertEqual(len(calls), 1, "a cached pick must not re-time")

        forced = pick_mod.pick(spec(), cache_path=self.cache, force=True, probe=probe)
        self.assertFalse(forced["cached"])
        self.assertEqual(len(calls), 2)

    def test_refuses_variants_that_are_not_bit_identical(self):
        for broken in (rows(parity=False), rows(diff=1e-7)):
            with self.subTest(broken=broken), self.assertRaises(ValueError) as caught:
                pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload, r=broken: r)
            self.assertIn("not bit-identical", str(caught.exception))
            self.assertFalse(self.cache.exists(), "a rejected pick must not be cached")

    def test_cache_is_scoped_to_the_device_and_toolchain(self):
        calls = []

        def probe(payload):
            calls.append(payload)
            return rows()

        pick_mod.pick(spec(), cache_path=self.cache, probe=probe)
        self.identity.return_value = {"name": "Apple M4 Pro", "families": ["apple9"]}
        moved = pick_mod.pick(spec(), cache_path=self.cache, probe=probe)
        self.assertFalse(moved["cached"], "another device must not reuse this pick")
        self.assertEqual(len(calls), 2)
        self.identity.return_value = {"name": "Apple M2 Max", "families": ["apple8"],
                                      "compiler_sha256": "different-toolchain"}
        retooled = pick_mod.pick(spec(), cache_path=self.cache, probe=probe)
        self.assertFalse(retooled["cached"], "a toolchain change must invalidate the pick")
        self.assertEqual(len(calls), 3)

    def test_read_pick_returns_none_until_a_pick_exists(self):
        self.assertIsNone(pick_mod.read_pick(spec(), cache_path=self.cache))
        pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload: rows())
        stored = pick_mod.read_pick(spec(), cache_path=self.cache)
        self.assertIsNotNone(stored)
        self.assertEqual(stored["winner"], "no-unroll")

    def test_three_variants_use_interleaved_repeats(self):
        document = spec()
        document["variants"].append({"label": "third", "function_name": "third"})
        payloads = []

        def probe(payload):
            payloads.append(payload)
            result = rows()
            result["results"].append({"label": "third", "samples_us": [30.0] * 3, "parity_ok": True,
                                      "max_abs_diff": 0.0, "pso_max_threads_per_tg": 1024,
                                      "pso_static_tg_bytes": 256})
            return result

        result = pick_mod.pick(document, cache_path=self.cache, probe=probe)
        self.assertEqual(result["winner"], "third")
        self.assertEqual(payloads[0]["repeats"], 20)
        self.assertNotIn("abba_rounds", payloads[0])

    def test_spec_validation(self):
        with self.assertRaises(ValueError):
            pick_mod.pick(spec(variants=[{"label": "only", "function_name": "k"}]), cache_path=self.cache,
                          probe=lambda payload: rows())
        with self.assertRaises(ValueError):
            pick_mod.pick(spec(variants=[{"label": "same", "function_name": "a"},
                                         {"label": "same", "function_name": "b"}]),
                          cache_path=self.cache, probe=lambda payload: rows())
        with self.assertRaises(ValueError):
            pick_mod.pick(spec(source=None, source_file="missing.metal"), cache_path=self.cache,
                          probe=lambda payload: rows())

    def test_probe_failure_is_reported_without_caching(self):
        with self.assertRaises(ValueError) as caught:
            pick_mod.pick(spec(), cache_path=self.cache,
                          probe=lambda payload: {"ok": False, "error": "GPU timestamp variability exceeds noise gate"})
        self.assertIn("noise gate", str(caught.exception))
        self.assertFalse(self.cache.exists())

    def test_cache_file_is_written_atomically_and_merged(self):
        pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload: rows())
        other = spec(id="demo.other")
        pick_mod.pick(other, cache_path=self.cache, probe=lambda payload: rows())
        data = json.loads(self.cache.read_text())
        self.assertEqual(len(data["picks"]), 2)
        self.assertFalse(any(p.name.startswith(".pick-") for p in self.cache.parent.iterdir()))


if __name__ == "__main__":
    unittest.main()
