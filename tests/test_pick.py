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
    return {"ok": True, "correctness_eligible": parity and diff == 0.0, "results": [
        {"label": "unrolled", "ok": True, "timing_ok": True,
         "samples_us": [us[0]] * 3, "parity_ok": True, "max_abs_diff": 0.0,
         "pso_max_threads_per_tg": 384, "pso_static_tg_bytes": 256},
        {"label": "no-unroll", "ok": True, "timing_ok": True,
         "samples_us": [us[1]] * 3, "parity_ok": parity, "max_abs_diff": diff,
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

    def test_runner_options_that_pick_does_not_forward_are_refused(self):
        calls = []

        def probe(payload):
            calls.append(payload)
            return rows()

        for name, value in (("fast_math", False), ("defines", ["ROWS=7"]), ("constants", {"0": 1}),
                            ("reference_index", 1)):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "unsupported keys: " + name):
                    pick_mod.pick(spec(**{name: value}), cache_path=self.cache, probe=probe)
                self.assertIsNone(pick_mod.read_pick(spec(**{name: value}), cache_path=self.cache))
        self.assertEqual(calls, [])
        # The values that every pick runs with anyway, and notes, change nothing.
        self.assertTrue(pick_mod.pick(spec(fast_math=True, defines=[], description="demo"), cache_path=self.cache,
                                      probe=probe)["ok"])
        self.assertTrue(pick_mod.read_pick(spec(), cache_path=self.cache)["cached"])
        # The runner spells "no constants" as an empty list, a hand-written spec can use either form.
        self.assertTrue(pick_mod.read_pick(spec(constants=[], defines={}), cache_path=self.cache)["cached"])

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
            for r_row, us_val in zip(result["results"], (100.0, 40.0)):
                r_row["samples_us"] = [us_val] * 10
            result["results"].append({"label": "third", "ok": True, "timing_ok": True,
                                      "samples_us": [30.0] * 10, "parity_ok": True,
                                      "max_abs_diff": 0.0, "pso_max_threads_per_tg": 1024,
                                      "pso_static_tg_bytes": 256})
            result["ordered_samples"] = [
                {"phase": "measurement", "round": r, "position": p, "candidate_index": ci,
                 "gpu_us": (100.0, 40.0, 30.0)[ci]}
                for r in range(5)
                for p, ci in enumerate([(r + j) % 3 for j in range(3)] + [(r + 2 - j) % 3 for j in range(3)])
            ]
            return result

        result = pick_mod.pick(document, cache_path=self.cache, probe=probe)
        self.assertEqual(result["winner"], "third")
        self.assertEqual(payloads[0]["abba_rounds"], 5)
        self.assertEqual(payloads[0]["repeats_per_cb"], 20)
        self.assertNotIn("repeats", payloads[0])
        self.assertNotIn("iters", payloads[0])
        self.assertEqual(result["probe"]["abba"]["winner_vs_other_round_ratios"], [round(40.0 / 30.0, 6)] * 5)

        # Five variants exceed the 4-candidate ABBA cap and fall back to 2*rounds alternating passes.
        five_doc = spec()
        for extra in ("v3", "v4", "v5"):
            five_doc["variants"].append({"label": extra, "function_name": extra})
        five_payloads = []

        def probe_five(payload):
            five_payloads.append(payload)
            res = rows()
            for idx, extra in enumerate(("v3", "v4", "v5"), start=2):
                res["results"].append({"label": extra, "ok": True, "timing_ok": True,
                                       "samples_us": [20.0 + idx] * 10, "parity_ok": True,
                                       "max_abs_diff": 0.0, "pso_max_threads_per_tg": 1024,
                                       "pso_static_tg_bytes": 256})
            return res

        five_res = pick_mod.pick(five_doc, cache_path=self.cache, force=True, probe=probe_five)
        self.assertEqual(five_res["winner"], "v3")
        self.assertEqual(five_payloads[0]["iters"], 10)
        self.assertNotIn("abba_rounds", five_payloads[0])

        # Malformed `_paired_abba_summary` inputs fail closed to `None` instead of raising.
        self.assertIsNone(pick_mod._paired_abba_summary([], 0, 0))
        self.assertIsNone(pick_mod._paired_abba_summary([
            {"phase": "measurement", "candidate_index": ci, "gpu_us": bad_us}
            for ci, bad_us in ((0, True), (1, 1.0), (1, 1.0), (0, 1.0))
        ], 1, 1))
        self.assertIsNone(pick_mod._paired_abba_summary([
            {"phase": "measurement", "candidate_index": ci, "gpu_us": bad_us}
            for ci, bad_us in ((0, float("nan")), (1, 1.0), (1, 1.0), (0, 1.0))
        ], 1, 1))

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

    def test_the_reason_of_a_failed_real_probe_is_reported(self):
        """A stand-in counts as the real runner, whose provenance and device are checked."""
        idle = {"lock_free": True, "gpu_busy": False, "cpu_busy": False, "active_workloads": []}
        for result, reason in (
                ({"error_kind": "timeout", "error": "probe timed out after 60s"}, "probe timed out after 60s"),
                ({"error_kind": "lock", "lock_status": "held by sushi"}, r"lock \(held by sushi\)"),
                ({"device": {"registry_id": "1"}, "compile_error": "program_source:3: error: unknown type 'foo'"},
                 "unknown type 'foo'"),
                ({}, "no results")):
            with self.subTest(reason=reason):
                fake = lambda payload, **kwargs: {"ok": False, **result}
                with patch.object(pick_mod, "run_probe_local", fake), \
                        patch.object(pick_mod, "_ORIG_AUTOTUNER_PROBE_LOCAL", fake), \
                        patch.object(pick_mod, "local_worker_hygiene", return_value=idle):
                    with self.assertRaisesRegex(ValueError, "probe failed: .*" + reason):
                        pick_mod.pick(spec(), cache_path=self.cache)
        self.assertFalse(self.cache.exists())

    def test_read_pick_without_a_device_identity_is_none(self):
        pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload: rows())
        self.assertIsNotNone(pick_mod.read_pick(spec(), cache_path=self.cache))
        self.identity.side_effect = ValueError("device identity unavailable: xcrun not found")
        self.assertIsNone(pick_mod.read_pick(spec(), cache_path=self.cache))
        with self.assertRaisesRegex(ValueError, "identity unavailable"):
            pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload: rows())
        self.identity.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            pick_mod.read_pick(spec(), cache_path=self.cache)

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

    def test_metal_std_scopes_the_cache_key_only_when_declared(self):
        base = spec()
        identity = {"name": "Apple M2 Max"}
        default_key = pick_mod.cache_key(base, base["source"], identity, base["variants"])
        older = spec(metal_std="metal3.1")
        newer = spec(metal_std="metal3.2")
        older_key = pick_mod.cache_key(older, older["source"], identity, older["variants"])
        newer_key = pick_mod.cache_key(newer, newer["source"], identity, newer["variants"])
        self.assertNotEqual(older_key, newer_key, "a pick under one Metal standard must not serve another")
        # The default standard, however spelled, keeps existing picks reachable.
        self.assertEqual(newer_key, default_key)
        loud = spec(metal_std=" Metal3.1 ")
        self.assertEqual(pick_mod.cache_key(loud, loud["source"], identity, loud["variants"]), older_key)
        # Specs without metal_std keep their previously recorded keys.
        self.assertEqual(default_key, pick_mod._digest({
            "id": base.get("id"), "source": base["source"],
            "variants": [{"label": v["label"], "function_name": v["function_name"], "constants": None,
                          "grid": None, "threads": None} for v in base["variants"]],
            "grid": base["grid"], "threads": base["threads"], "buffers": base["buffers"],
            "check": pick_mod._check_contract(base), "identity": identity}))

    def test_check_contract_must_verify_at_least_one_element(self):
        for broken in (spec(check_elements=0), spec(check_buffer_index=None),
                       spec(checks=[{"buffer_index": 0, "elements": 0}], check_buffer_index=None)):
            if broken.get("check_buffer_index") is None:
                broken.pop("check_buffer_index")
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                pick_mod.pick(broken, cache_path=self.cache, probe=lambda payload: rows())
        self.assertFalse(self.cache.exists())

    def test_result_rows_must_match_requested_variants(self):
        swapped = rows()
        swapped["results"].reverse()
        with self.assertRaisesRegex(ValueError, "do not match"):
            pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload: swapped)
        self.assertFalse(self.cache.exists())

    def test_local_host_name_means_this_machine(self):
        seen = {}

        def fake_local(payload, **kwargs):
            seen["local"] = True
            return rows()

        with patch.object(pick_mod, "run_probe_local", side_effect=fake_local), \
             patch.object(pick_mod, "run_probe_on_remote_mac", side_effect=AssertionError("ssh to 'local'")), \
             patch.object(pick_mod, "local_worker_hygiene", return_value={
                 "lock_free": True, "quiet_marker": None, "active_workloads": []}):
            entry = pick_mod.pick(spec(), cache_path=self.cache, host="local")
        self.assertTrue(seen["local"])
        self.assertEqual(entry["probe"]["host"], "local")
        self.assertEqual(self.identity.call_args.args, (None,))
        self.assertIsNotNone(pick_mod.read_pick(spec(), cache_path=self.cache, host=" Local "))

    def test_unreadable_remote_status_fails_closed_unless_contention_is_allowed(self):
        ran = []
        with patch.object(pick_mod, "run_probe_on_remote_mac",
                          side_effect=lambda *a, **kw: ran.append(kw) or rows()), \
             patch.object(pick_mod, "check_remote_worker_status", return_value={
                 "reachable": False, "lock_free": False, "error": "status exited 1"}):
            with self.assertRaisesRegex(ValueError, "cannot inspect GPU contention"):
                pick_mod.pick(spec(), cache_path=self.cache, host="m1-box")
            self.assertEqual(ran, [])
            entry = pick_mod.pick(spec(), cache_path=self.cache, host="m1-box", allow_contended=True)
        self.assertTrue(entry["ok"])
        self.assertEqual(len(ran), 1)

    def test_contended_measurement_is_recorded_as_contended(self):
        with patch.object(pick_mod, "run_probe_on_remote_mac", side_effect=lambda *a, **kw: rows()), \
             patch.object(pick_mod, "check_remote_worker_status", return_value={
                 "reachable": True, "lock_free": True, "lock_status": "free", "quiet_marker": None,
                 "active_workloads": [], "gpu_utilization_pct": 97, "gpu_busy": True,
                 "load_1m": 1.0, "cpu_busy": False}):
            entry = pick_mod.pick(spec(), cache_path=self.cache, host="m5-box", allow_contended=True)
        hygiene = entry["probe"]["hygiene"]
        self.assertTrue(hygiene["gpu_busy"])
        self.assertEqual(hygiene["gpu_utilization_pct"], 97)
        self.assertTrue(hygiene["allow_contended"])

    def test_timing_failure_after_parity_is_not_cached(self):
        # The runner keeps parity_ok and the samples taken before a later timing failure.
        for mutate in (
            lambda r: r["results"][1].update(ok=False, timing_ok=False,
                                             timing_error="guard corruption during timing"),
            lambda r: r["results"][1].update(timing_ok=False),
            lambda r: r.update(ok=False),
            lambda r: r.update(correctness_eligible=False),
        ):
            broken = rows()
            mutate(broken)
            with self.subTest(broken=broken), self.assertRaisesRegex(ValueError, "did not complete cleanly"):
                pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload, r=broken: r)
        self.assertFalse(self.cache.exists())

    def test_tolerances_and_missing_dtype_are_validated_before_the_runner(self):
        for bad in ({"atol": None}, {"rtol": "0"}, {"atol": -1.0}, {"atol": float("nan")}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pick_mod.pick(spec(**bad), cache_path=self.cache, probe=lambda payload: rows())
        captured = {}
        document = spec()
        del document["check_dtype"]
        pick_mod.pick(document, cache_path=self.cache,
                      probe=lambda payload: captured.update(payload) or rows())
        self.assertEqual(captured["check_dtype"], "f32", "an omitted check_dtype is the runner's f32 default")

    def test_invalid_contract_never_serves_a_cached_pick(self):
        # An entry recorded before zero-element contracts were refused must not be served.
        broken = spec(check_elements=0)
        legacy_contract = lambda s: [s.get("check_buffer_index"), s.get("check_elements"),  # noqa: E731
                                     s.get("check_dtype"), s.get("atol", 0.0), s.get("rtol", 0.0)]
        with patch.object(pick_mod, "_check_contract", side_effect=legacy_contract):
            key = pick_mod.cache_key(broken, broken["source"], self.identity.return_value, broken["variants"])
        self.cache.write_text(json.dumps({"version": 1, "picks": {key: {"winner": "no-unroll"}}}))
        with self.assertRaises(ValueError):
            pick_mod.pick(broken, cache_path=self.cache, probe=lambda payload: rows())
        self.assertIsNone(pick_mod.read_pick(broken, cache_path=self.cache))
        checks = spec(checks=[{"buffer_index": 0, "elements": 0}])
        del checks["check_buffer_index"]
        self.assertIsNone(pick_mod.read_pick(checks, cache_path=self.cache), "read_pick must not raise")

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
        with self.assertRaisesRegex(ValueError, "did not complete cleanly.*corrupted memory"):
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

    def test_interrupts_stay_interrupts(self):
        interrupted = {"ok": False, "error_kind": "interrupt", "error": "Probe interrupted"}
        with self.assertRaises(KeyboardInterrupt):
            pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload: interrupted)
        # A Ctrl-C during the remote status check is not "unreachable", even with --allow-contended.
        ran = []
        with patch.object(pick_mod, "check_remote_worker_status",
                          return_value={"reachable": False, "error_kind": "interrupt", "error": "interrupt"}), \
             patch.object(pick_mod, "run_probe_on_remote_mac", side_effect=lambda *a, **k: ran.append(1) or rows()):
            with self.assertRaises(KeyboardInterrupt):
                pick_mod.pick(spec(), cache_path=self.cache, host="m1", allow_contended=True)
        self.assertEqual(ran, [])
        # pick_across_hosts must not carry on with the next spec.
        calls = []
        with self.assertRaises(KeyboardInterrupt):
            pick_mod.pick_across_hosts([spec(id="a"), spec(id="b")], [None], cache_path=self.cache,
                                       probe=lambda payload: calls.append(1) or interrupted)
        self.assertEqual(len(calls), 1)
        self.assertFalse(self.cache.exists())

    def test_multi_host_interrupt_kills_worker_probes_and_starts_no_more(self):
        import os
        import signal
        import threading
        import time
        from metal_xray import autotuner

        started = []

        def slow_remote(host, payload, **kwargs):
            started.append(host)
            autotuner._run_owned(["sleep", "30"], timeout=60)
            return rows()

        with patch.object(pick_mod, "check_remote_worker_status", return_value={
                "reachable": True, "lock_free": True, "lock_script": True}):
            timer = threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT))
            timer.start()
            began = time.monotonic()
            with self.assertRaises(KeyboardInterrupt):
                pick_mod.pick_across_hosts([spec(id="a"), spec(id="b")], ["h1", "h2"],
                                           cache_path=self.cache, remote_probe=slow_remote)
            timer.cancel()
        self.assertLess(time.monotonic() - began, 10, "Ctrl-C must not wait out the probes")
        self.assertEqual(sorted(started), ["h1", "h2"], "no spec may start after the interrupt")
        self.assertFalse(self.cache.exists())

    def test_held_lock_without_a_lock_script_is_a_collision_not_a_queue(self):
        held = {"lock_free": False, "lock_status": "held (/tmp/sushi-gpu.lock.d)", "lock_script": False,
                "quiet_marker": None, "active_workloads": [], "gpu_busy": True, "cpu_busy": False}
        ran = []
        with patch.object(pick_mod, "local_worker_hygiene", return_value=held), \
             patch.object(pick_mod, "run_probe_local", side_effect=lambda payload, **k: ran.append(1) or rows()):
            with self.assertRaisesRegex(ValueError, "no gpu-lock.sh was found to queue on"):
                pick_mod.pick(spec(), cache_path=self.cache)
            self.assertEqual(ran, [])
        # With a lock script, a held lock still means "queue behind it".
        queued = dict(held, lock_script=True, lock_status="held by sushi")
        with patch.object(pick_mod, "local_worker_hygiene", return_value=queued), \
             patch.object(pick_mod, "run_probe_local", side_effect=lambda payload, **k: ran.append(1) or rows()):
            self.assertTrue(pick_mod.pick(spec(), cache_path=self.cache)["ok"])
        self.assertEqual(ran, [1])

    def test_runner_faithful_failures_are_not_reported_as_parity(self):
        # The runner clears parity_ok on any failure while running, and on every row when
        # the reference fails; the real cause must still be the reported one.
        def result(row_b, row_a=None, ok=False):
            row_a = row_a or {"label": "unrolled", "ok": True, "timing_ok": True, "samples_us": [1.0] * 10,
                              "parity_ok": True, "max_abs_diff": 0.0, "error": None}
            return {"ok": ok, "correctness_eligible": False, "results": [row_a, row_b]}
        missing = result({"label": "no-unroll", "ok": False, "timing_ok": False, "samples_us": [],
                          "parity_ok": False, "error": "missing function opt"})
        guard = result({"label": "no-unroll", "ok": False, "timing_ok": False, "samples_us": [],
                        "parity_ok": False, "oob_write_count": 4,
                        "error": "guard corruption during timing",
                        "timing_error": "guard corruption during timing"})
        reference = result(
            {"label": "no-unroll", "ok": False, "timing_ok": False, "samples_us": [], "parity_ok": False,
             "error": "reference failed: guard corruption during timing"},
            {"label": "unrolled", "ok": False, "timing_ok": False, "samples_us": [], "parity_ok": False,
             "oob_write_count": 8, "error": "guard corruption during timing"})
        for broken, expected in ((missing, "missing function opt"),
                                 (guard, "no-unroll: guard corruption during timing; corrupted memory"),
                                 (reference, "unrolled: guard corruption")):
            with self.subTest(expected=expected), self.assertRaises(ValueError) as caught:
                pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload, r=broken: r)
            self.assertIn("did not complete cleanly", str(caught.exception))
            self.assertIn(expected, str(caught.exception))
            self.assertNotIn("bit-identical", str(caught.exception))
        # A plain value mismatch (never timed, row still ok) is a parity refusal.
        mismatch = rows(parity=False)
        mismatch["results"][1].update(timing_ok=False, samples_us=[])
        with self.assertRaisesRegex(ValueError, "not bit-identical"):
            pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload: mismatch)
        self.assertFalse(self.cache.exists())

    def test_read_pick_serves_non_idempotent_specs(self):
        document = spec(idempotent=False)
        pick_mod.pick(document, cache_path=self.cache, repeats=1, probe=lambda payload: rows())
        self.assertIsNotNone(pick_mod.read_pick(document, cache_path=self.cache))

    def test_symlinked_cache_is_updated_in_place(self):
        target = Path(self.directory.name) / "dotfiles" / "picks.json"
        target.parent.mkdir()
        self.cache.symlink_to(target)
        pick_mod.pick(spec(), cache_path=self.cache, probe=lambda payload: rows())
        self.assertTrue(self.cache.is_symlink(), "the cache link must not be replaced by a plain file")
        self.assertEqual(len(json.loads(target.read_text(encoding="utf-8"))["picks"]), 1)
        self.assertTrue((target.parent / ".picks.json.lock").exists())

    def test_contended_measurement_is_never_served_as_a_clean_pick(self):
        busy = {"lock_free": True, "quiet_marker": "training", "active_workloads": ["1 90.0 train_x_mlx.py"],
                "gpu_busy": True, "cpu_busy": False, "lock_script": True}
        calls = []

        def probe(payload, **kwargs):
            calls.append(1)
            return rows()

        with patch.object(pick_mod, "local_worker_hygiene", return_value=busy), \
             patch.object(pick_mod, "run_probe_local", side_effect=probe):
            entry = pick_mod.pick(spec(), cache_path=self.cache, allow_contended=True)
            self.assertTrue(entry["contended"])
            self.assertIsNone(pick_mod.read_pick(spec(), cache_path=self.cache))
            self.assertTrue(pick_mod.pick(spec(), cache_path=self.cache, allow_contended=True)["cached"])
        quiet = {"lock_free": True, "quiet_marker": None, "active_workloads": [], "gpu_busy": False,
                 "cpu_busy": False, "lock_script": True}
        with patch.object(pick_mod, "local_worker_hygiene", return_value=quiet), \
             patch.object(pick_mod, "run_probe_local", side_effect=probe):
            clean = pick_mod.pick(spec(), cache_path=self.cache)
        self.assertFalse(clean["cached"], "a clean caller must re-measure a contended pick")
        self.assertNotIn("contended", clean)
        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(pick_mod.read_pick(spec(), cache_path=self.cache))

    def test_equivalent_specs_share_a_cache_key(self):
        identity = {"name": "Apple M2 Max"}

        def key(document):
            return pick_mod.cache_key(document, document["source"], identity, document["variants"])

        self.assertEqual(key(spec(atol=0, rtol=0)), key(spec()))
        self.assertEqual(key(spec(idempotent=True)), key(spec()))
        self.assertNotEqual(key(spec(idempotent=False)), key(spec()))
        self.assertNotEqual(key(spec(reset="before_dispatch")), key(spec()))


if __name__ == "__main__":
    unittest.main()
