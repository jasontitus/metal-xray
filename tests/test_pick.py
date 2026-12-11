"""Probe-and-pick: parity gate, device-scoped cache, and no guessing without evidence."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import pick as pick_mod

_REAL_DEVICE_IDENTITY = pick_mod.device_identity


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

    def test_concurrent_picks_do_not_clobber_cache(self):
        other = spec(id="demo.concurrent")

        def slow_probe(payload):
            # Simulate a second `metal-xray pick` completing while this GPU probe is running.
            pick_mod.pick(other, cache_path=self.cache, probe=lambda inner: rows(us=(80.0, 20.0)))
            return rows(us=(40.0, 100.0))

        first = pick_mod.pick(spec(), cache_path=self.cache, probe=slow_probe)
        self.assertEqual(first["winner"], "unrolled")
        self.assertAlmostEqual(first["speedup_vs_baseline"], 1.0)
        self.assertAlmostEqual(first["speedup_vs_runner_up"], 2.5)
        data = json.loads(self.cache.read_text())
        self.assertEqual(len(data["picks"]), 2, "concurrent pick must merge rather than clobber")
        self.assertEqual({entry["id"] for entry in data["picks"].values()}, {"demo.kernel", "demo.concurrent"})

    def test_local_default_probe_queues_under_gpu_lock_and_refuses_unlocked_collision(self):
        seen = {}

        def fake_local(payload, **kwargs):
            seen["kwargs"] = kwargs
            return rows()

        # 1. Unlocked GPU job (lock_free=True, active_workloads nonempty) -> refused by default!
        with patch.object(pick_mod, "run_probe_local", side_effect=fake_local) as patched, \
             patch.object(pick_mod, "local_worker_hygiene", return_value={
                 "lock_free": True, "quiet_marker": None, "active_workloads": ["123 80.0 train_mlx.py"],
             }):
            with self.assertRaisesRegex(ValueError, "unlocked workload"):
                pick_mod.pick(spec(), cache_path=self.cache, probe=patched)
        self.assertEqual(seen, {}, "must not collide with unlocked GPU workload")

        # 2. Lock-aware job holding gpu-lock.sh (lock_free=False) -> queues under FIFO lock!
        with patch.object(pick_mod, "run_probe_local", side_effect=fake_local) as patched, \
             patch.object(pick_mod, "local_worker_hygiene", return_value={
                 "lock_free": False, "quiet_marker": None, "active_workloads": ["55980 0.0 eval_kbench.py"],
             }):
            entry = pick_mod.pick(spec(), cache_path=self.cache, lock_max_min=3, timeout_s=420, probe=patched)
        self.assertEqual(seen["kwargs"], {"require_free_lock": False, "max_lock_min": 3, "timeout_s": 420})
        self.assertTrue(entry["probe"]["hygiene"]["contended_unlocked_workloads"])

        # 3. Hardware AGX GPU busy (`gpu_busy=True`, e.g. 99% Device Utilization) with unlocked lock -> refuses to collide!
        seen.clear()
        with patch.object(pick_mod, "run_probe_on_remote_mac", side_effect=lambda *a, **kw: seen.update(ran=True)), \
             patch.object(pick_mod, "check_remote_worker_status", return_value={
                 "reachable": True, "lock_free": True, "lock_status": "free",
                 "quiet_marker": None, "active_workloads": [],
                 "gpu_utilization_pct": 99, "gpu_in_use_gib": 37.9, "gpu_busy": True, "contended": True,
             }):
            with self.assertRaisesRegex(ValueError, "device utilization 99%"):
                pick_mod.pick(spec(), cache_path=self.cache, host="m5-macbook", force=True)
        self.assertEqual(seen, {}, "must not collide with unlocked 99% GPU utilization")

    def test_multi_output_checks_reset_contract_and_legacy_key_stability(self):
        legacy = spec()
        legacy_key = pick_mod.cache_key(legacy, legacy["source"], {"name": "Apple M2 Max"}, legacy["variants"])
        multi = spec(
            buffers=[
                {"binding_index": 0, "size_bytes": 16, "init": "zeros", "writable": True},
                {"binding_index": 1, "size_bytes": 16, "init": "zeros", "writable": True},
            ],
            checks=[
                {"buffer_index": 0, "elements": 4, "dtype": "bf16"},
                {"buffer_index": 1, "elements": 4, "dtype": "f32"},
            ],
            reset="before_dispatch",
        )
        del multi["check_buffer_index"], multi["check_elements"], multi["check_dtype"]
        multi_key = pick_mod.cache_key(multi, multi["source"], {"name": "Apple M2 Max"}, multi["variants"])
        self.assertNotEqual(legacy_key, multi_key)

        captured = {}

        def probe(payload):
            captured.update(payload)
            out = rows(us=(100.0, 50.0))
            out["ordered_samples"] = [
                {"phase": "measurement", "round": 0, "position": 0, "candidate_index": 0, "gpu_us": 100.0},
                {"phase": "measurement", "round": 0, "position": 1, "candidate_index": 1, "gpu_us": 50.0},
                {"phase": "measurement", "round": 0, "position": 2, "candidate_index": 1, "gpu_us": 50.0},
                {"phase": "measurement", "round": 0, "position": 3, "candidate_index": 0, "gpu_us": 100.0},
            ]
            return out

        entry = pick_mod.pick(multi, cache_path=self.cache, rounds=1, probe=probe)
        self.assertTrue(captured["bit_exact"])
        self.assertTrue(captured["reset_between_repetitions"])
        self.assertFalse(captured["idempotent"])
        self.assertEqual(len(captured["checks"]), 2)
        self.assertEqual(entry["probe"]["abba"]["winner_vs_other_round_ratios"], [2.0])
        with self.assertRaises(ValueError):
            pick_mod.pick(spec(reset="invalid"), cache_path=self.cache, probe=probe)
        with self.assertRaises(ValueError):
            pick_mod.pick(spec(checks=[{"buffer_index": 0, "elements": 4, "dtype": "bf16"}]),
                          cache_path=self.cache, probe=probe)

    def test_device_identity_memoizes_across_reads_and_invalidates_on_toolchain_change(self):
        pick_mod.clear_device_identity_cache()
        receipt_state = [{
            "fingerprint": "fp-1",
            "compiler_sha256": "sha-1",
            "sdk_build": "25A1",
        }]
        probe_calls = []

        def fake_probe(payload, **kwargs):
            probe_calls.append(payload)
            return {
                "ok": True,
                "device": {
                    "name": "Apple M2 Max",
                    "registry_id": 42,
                    "apple8": True,
                    "max_threadgroup_memory_bytes": 32768,
                },
                "provenance": {
                    "compiler_sha256": receipt_state[0]["compiler_sha256"],
                    "sdk_build": receipt_state[0]["sdk_build"],
                },
            }

        with patch.object(pick_mod, "device_identity", side_effect=_REAL_DEVICE_IDENTITY), \
             patch.object(pick_mod._autotuner, "build_local_runner_binary", return_value=Path("/tmp/fake_runner")), \
             patch.object(pick_mod._autotuner, "_verified_runner_receipt", side_effect=lambda _: dict(receipt_state[0])), \
             patch.object(pick_mod, "run_probe_local", side_effect=fake_probe) as patched_probe, \
             patch.object(pick_mod, "_DEFAULT_RUN_PROBE_LOCAL", patched_probe):
            first = pick_mod.device_identity(None)
            first["families"].append("mutated")
            for _ in range(6):
                again = pick_mod.device_identity(None)
                self.assertEqual(again["families"], ["apple8"])
            self.assertEqual(len(probe_calls), 1, "repeated device_identity must reuse verified memo")

            receipt_state[0] = {
                "fingerprint": "fp-2",
                "compiler_sha256": "sha-2",
                "sdk_build": "25A2",
            }
            updated = pick_mod.device_identity(None)
            self.assertEqual(updated["compiler_sha256"], "sha-2")
            self.assertEqual(len(probe_calls), 2, "toolchain receipt change must invalidate device_identity memo")
        pick_mod.clear_device_identity_cache()

    def test_pick_across_hosts_runs_distinct_machines_in_parallel_and_isolates_busy_host(self):
        import threading

        barrier = threading.Barrier(2, timeout=3.0)
        host_threads: dict[str, list[int]] = {"local": [], "m1-box": []}
        lock = threading.Lock()

        def fake_identity(host=None):
            if host is None:
                return {"name": "Apple M2 Max", "families": ["apple8"]}
            if host == "m1-box":
                return {"name": "Apple M1", "families": ["apple7"]}
            return {"name": "Apple M5 Max", "families": ["apple10"]}

        def fake_local_probe(payload, **kwargs):
            with lock:
                host_threads["local"].append(threading.get_ident())
            if len(host_threads["local"]) == 1:
                barrier.wait()
            return rows(us=(100.0, 25.0))

        def fake_remote_probe(host, payload, **kwargs):
            if host == "busy-m5":
                raise ValueError("GPU on busy-m5 is busy with unlocked workload (device utilization 98%)")
            with lock:
                host_threads[host].append(threading.get_ident())
            if len(host_threads[host]) == 1:
                barrier.wait()
            return rows(us=(120.0, 40.0))

        s1 = spec(id="demo.k1", source="kernel void k1() {}")
        s2 = spec(id="demo.k2", source="kernel void k2() {}")

        with patch.object(pick_mod, "device_identity", side_effect=fake_identity), \
             patch.object(pick_mod, "local_worker_hygiene", return_value={"lock_free": True, "gpu_busy": False, "cpu_busy": False, "active_workloads": []}), \
             patch.object(pick_mod, "check_remote_worker_status", return_value={"reachable": True, "lock_free_before": True, "gpu_busy": False, "cpu_busy": False, "active_workloads": []}):
            report = pick_mod.pick_across_hosts(
                [s1, s2],
                ["local", None, "m1-box", "busy-m5"],
                cache_path=self.cache,
                probe=fake_local_probe,
                remote_probe=fake_remote_probe,
            )

        self.assertFalse(report["ok"], "one failed host should mark aggregate ok=False while keeping sibling results")
        self.assertEqual(report["hosts"], ["local", "m1-box", "busy-m5"])
        self.assertEqual(len(report["results"]), 6)
        ok_entries = [r for r in report["results"] if r.get("ok")]
        err_entries = [r for r in report["results"] if not r.get("ok")]
        self.assertEqual(len(ok_entries), 4)
        self.assertEqual(len(err_entries), 2)
        self.assertTrue(all(r["host"] == "busy-m5" for r in err_entries))
        # Specs on the same host ran sequentially on that host's worker thread, while distinct hosts ran on distinct threads
        self.assertEqual(len(set(host_threads["local"])), 1)
        self.assertEqual(len(set(host_threads["m1-box"])), 1)
        self.assertNotEqual(host_threads["local"][0], host_threads["m1-box"][0])
        cached_doc = json.loads(self.cache.read_text(encoding="utf-8"))
        self.assertEqual(len(cached_doc["picks"]), 4)

    def test_adversarial_mid_sweep_oob_and_null_check_dtype_and_metal_std_key(self):
        # C1: variant that passed parity_ok=True initially and produced partial samples_us
        # before corrupting guard bytes (ok=False / oob_write_count > 0) MUST be refused!
        corrupted = {
            "ok": False,
            "error": "guard corruption during timing",
            "results": [
                {"label": "unrolled", "ok": True, "timing_ok": True, "samples_us": [100.0, 100.0],
                 "parity_ok": True, "max_abs_diff": 0.0, "oob_write_count": 0},
                {"label": "no-unroll", "ok": False, "timing_ok": False, "samples_us": [40.0],
                 "parity_ok": True, "max_abs_diff": 0.0, "oob_write_count": 4},
            ],
        }
        with self.assertRaisesRegex(ValueError, "probe failed"):
            pick_mod.pick(spec(), cache_path=self.cache, probe=lambda _: corrupted)
        self.assertFalse(self.cache.exists())

        row_oob_only = {
            "ok": True,
            "results": [
                {"label": "unrolled", "ok": True, "timing_ok": True, "samples_us": [100.0, 100.0],
                 "parity_ok": True, "max_abs_diff": 0.0, "oob_write_count": 0},
                {"label": "no-unroll", "ok": True, "timing_ok": True, "samples_us": [40.0, 40.0],
                 "parity_ok": True, "max_abs_diff": 0.0, "oob_write_count": 1},
            ],
        }
        with self.assertRaisesRegex(ValueError, "corrupted memory"):
            pick_mod.pick(spec(), cache_path=self.cache, probe=lambda _: row_oob_only)
        self.assertFalse(self.cache.exists())

        # C2: omitted check_dtype defaults payload check_dtype to "f32" instead of JSON null
        no_dt = spec()
        del no_dt["check_dtype"]
        captured = {}
        pick_mod.pick(no_dt, cache_path=self.cache, probe=lambda p: (captured.update(p) or rows()))
        self.assertEqual(captured["check_dtype"], "f32")

        # H4: non-default metal_std changes cache_key while default metal3.2 matches legacy key
        s_def = spec()
        s_32 = spec(metal_std="metal3.2")
        s_40 = spec(metal_std="metal4.0")
        ident = {"name": "Apple M5 Max", "families": ["apple10"]}
        k_def = pick_mod.cache_key(s_def, s_def["source"], ident, s_def["variants"])
        k_32 = pick_mod.cache_key(s_32, s_32["source"], ident, s_32["variants"])
        k_40 = pick_mod.cache_key(s_40, s_40["source"], ident, s_40["variants"])
        self.assertEqual(k_def, k_32)
        self.assertNotEqual(k_def, k_40)

        # M1: --host local normalizes to local probe rather than SSH, and corrupt cache refuses blind overwrite
        ran_local = []
        pick_mod.pick(spec(id="demo.localnorm"), cache_path=self.cache, host="local",
                      probe=lambda p: (ran_local.append(True) or rows()))
        self.assertEqual(len(ran_local), 1)

        corrupt_cache = Path(self.directory.name) / "corrupt.json"
        corrupt_cache.write_text("{not valid json", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Corrupt pick cache"):
            pick_mod.pick(spec(id="demo.noclobber"), cache_path=corrupt_cache, probe=lambda _: rows())
        self.assertEqual(corrupt_cache.read_text(encoding="utf-8"), "{not valid json")


if __name__ == "__main__":
    unittest.main()
