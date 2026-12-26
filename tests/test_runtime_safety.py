"""CPU-only safety coverage; no Metal device execution."""
import json
import os
from pathlib import Path
import shlex
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from metal_xray import autotuner, diff_tester


SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void copy_values(device const uint *src [[buffer(2)]],
                        device uint *dst [[buffer(7)]],
                        uint tid [[thread_position_in_grid]]) { dst[tid] = src[tid]; }
"""
DISPATCH = {"threads": [1], "grid": ["N"]}


def parity_response(payload, hosts):
    return {"ok": True, "results": [
        {"ok": True, "parity_ok": True, "timing_ok": False} for _ in payload["candidates"]
    ]}, hosts[0]


class DifferentialSafetyTests(unittest.TestCase):
    def fuzz(self, **kwargs):
        options = dict(function_name="copy_values", sample_workload={"N": 4},
                       preferred_hosts=("local",), output_elements="N", buffer_elements={2: "N"})
        options.update(kwargs)
        return diff_tester.run_differential_micro_fuzz(
            SOURCE, DISPATCH, [{"label": "candidate", "code": SOURCE, "dispatch": DISPATCH}], **options)

    def test_sparse_integer_binding_and_exact_extent(self):
        for dtype, check, width in (("uint", "u32", 4), ("int", "i32", 4),
                                    ("ulong", "u64", 8), ("short", "i16", 2), ("uchar", "u8", 1)):
            with self.subTest(dtype=dtype):
                source = SOURCE.replace("uint", dtype)
                with patch.object(diff_tester, "_execute_probe_any_worker", side_effect=parity_response) as probe:
                    verdict = diff_tester.run_differential_micro_fuzz(
                        source, DISPATCH, [{"code": source, "dispatch": DISPATCH}],
                        function_name="copy_values", sample_workload={"N": 4}, output_elements="N",
                        buffer_elements={2: "N"}, preferred_hosts=("local",))
                payload = probe.call_args.args[0]
                self.assertTrue(verdict.parity_passed)
                self.assertEqual(payload["check_dtype"], check)
                self.assertEqual(payload["check_buffer_index"], 7)
                self.assertEqual(payload["check_elements"], 4)
                self.assertEqual([b["binding_index"] for b in payload["buffers"]], [2, 7])
                self.assertEqual([b["size_bytes"] for b in payload["buffers"]], [4 * width, 4 * width])
                self.assertIsNone(verdict.winning_variant_label)

    def test_runtime_probe_receives_lazy_bitwise_dispatch_results(self):
        dispatch = {"threads": ["(M + 31) & ~31"], "grid": ["(N == 0 || 32 / N > 0) ? 1 : 2"]}
        with patch.object(diff_tester, "_execute_probe_any_worker", side_effect=parity_response) as probe:
            verdict = diff_tester.run_differential_micro_fuzz(
                SOURCE, dispatch, [{"code": SOURCE, "dispatch": dispatch}],
                function_name="copy_values", sample_workload={"N": 0, "M": 65},
                output_elements=96, buffer_elements={2: 96}, preferred_hosts=("local",),
            )
        self.assertTrue(verdict.parity_passed)
        for candidate in probe.call_args.args[0]["candidates"]:
            self.assertEqual(candidate["threads"], [96, 1, 1])
            self.assertEqual(candidate["grid"], [1, 1, 1])

    def test_invalid_shift_never_reaches_runtime_probe(self):
        for count in (-1, 64, 1 << 128):
            dispatch = {"threads": ["1 << COUNT"], "grid": [1]}
            with self.subTest(count=count), patch.object(diff_tester, "_execute_probe_any_worker") as probe:
                verdict = diff_tester.run_differential_micro_fuzz(
                    SOURCE, dispatch, [{"code": SOURCE, "dispatch": dispatch}],
                    function_name="copy_values", sample_workload={"COUNT": count},
                    output_elements=1, buffer_elements={2: 1}, preferred_hosts=("local",),
                )
                self.assertEqual(verdict.bug_category, "UNAVAILABLE")
                probe.assert_not_called()

    def test_missing_extents_never_execute_or_claim_parity(self):
        with patch.object(diff_tester, "_execute_probe_any_worker") as probe:
            verdict = self.fuzz(output_elements=None)
        self.assertEqual(verdict.bug_category, "UNAVAILABLE")
        self.assertFalse(verdict.parity_passed)
        self.assertIsNone(verdict.winning_variant_label)
        probe.assert_not_called()

    def test_unknown_input_extent_rejects_without_execution(self):
        with patch.object(diff_tester, "_execute_probe_any_worker") as probe:
            verdict = self.fuzz(buffer_elements={2: "MISSING"})
        self.assertEqual(verdict.bug_category, "UNAVAILABLE")
        probe.assert_not_called()

    def test_boundary_cases_include_empty_short_and_vector_tail(self):
        with patch.object(diff_tester, "_execute_probe_any_worker", side_effect=parity_response) as probe:
            verdict = self.fuzz(dims=["N"])
        self.assertTrue(verdict.parity_passed)
        extents = {call.args[0]["check_elements"] for call in probe.call_args_list}
        self.assertTrue({0, 1, 3, 5, 31, 32, 33}.issubset(extents))
        self.assertIsNone(verdict.measured_speedup_vs_baseline)

    def test_worker_execution_failure_is_not_relabelled(self):
        failure = {"ok": False, "error_kind": "timeout", "error": "dispatch deadline"}
        with patch.object(diff_tester, "local_worker_hygiene",
                          return_value={"lock_free": True, "lock_status": "free", "contended": False}), \
             patch.object(diff_tester, "run_probe_local", return_value=failure):
            response, host = diff_tester._execute_probe_any_worker({}, ("local", "other"))
        self.assertIs(response, failure)
        self.assertEqual(host, "local")
        with patch.object(diff_tester, "_execute_probe_any_worker", return_value=(failure, "local")):
            verdict = self.fuzz()
        self.assertFalse(verdict.ok)
        self.assertIn("dispatch deadline", verdict.diagnostic_summary)

    def test_contended_local_worker_is_skipped_like_a_remote_one(self):
        busy = {"lock_free": True, "lock_status": "free", "contended": True, "gpu_busy": True,
                "gpu_utilization_pct": 95}
        with patch.object(diff_tester, "local_worker_hygiene", return_value=busy), \
             patch.object(diff_tester, "run_probe_local") as local_probe:
            response, host = diff_tester._execute_probe_any_worker({}, ("local",))
        local_probe.assert_not_called()
        self.assertEqual(host, "none")
        self.assertEqual(response["error_kind"], "unavailable")
        self.assertEqual(response["workers"][0]["gpu_utilization_pct"], 95)

    def test_load_left_by_our_own_probe_is_waited_out(self):
        """Readings are scripted; what a real reading shows after a probe can only be seen on a Mac."""
        from metal_xray import pick

        idle = {"reachable": True, "lock_free": True, "lock_status": "free", "quiet_marker": None,
                "active_workloads": [], "gpu_busy": False, "gpu_utilization_pct": 0, "contended": False}
        busy = {**idle, "gpu_busy": True, "gpu_utilization_pct": 60, "contended": True}
        spec = {"id": "s", "source": SOURCE, "function": "copy_values"}
        done = subprocess.CompletedProcess([], 0, json.dumps({"ok": True, "results": []}), "")
        probe = {"ok": True, "results": []}

        def fuzz(host):
            return diff_tester._execute_probe_any_worker({}, (host or "local",))[0]

        def remote(host):
            return autotuner.run_probe_on_remote_mac(host, {})

        def hygiene_of_pick(host):
            with patch.object(pick, "_variants"), patch.object(pick, "_source"), patch.object(pick, "_metal_std"), \
                 patch.object(pick, "_payload", return_value={}), patch.object(pick, "device_identity"), \
                 patch.object(pick, "cache_key", return_value="k"), \
                 patch.object(pick, "_load_cache", return_value={"picks": {}}):
                try:
                    pick.pick(spec)
                except ValueError as exc:
                    return {"ok": "busy with unlocked workload" not in str(exc)}

        def local_probe(*args, **kwargs):
            return probe

        for run, host in ((fuzz, None), (hygiene_of_pick, None), (remote, "worker")):
            for age, readings, ok, sleeps in ((1.0, [busy, busy, idle, idle], True, 2),
                                              (1.0, [busy] * 20, False, 8),
                                              (5.0, [busy, idle], False, 0),
                                              (None, [busy, idle], False, 0),
                                              (1.0, [{**busy, "active_workloads": ["train.py"]}, idle], False, 0)):
                ends = {} if age is None else {host: time.monotonic() - age, "another": time.monotonic()}
                with self.subTest(run=run.__name__, age=age, readings=len(readings)), \
                        patch.dict(autotuner._LAST_OWNED_GPU_PROBE_END, ends, clear=True), \
                        patch.object(autotuner.time, "sleep") as sleep, \
                        patch.object(autotuner, "check_remote_worker_status", side_effect=list(readings)), \
                        patch.object(diff_tester, "local_worker_hygiene", side_effect=list(readings)), \
                        patch.object(pick, "local_worker_hygiene", side_effect=list(readings)), \
                        patch.object(diff_tester, "run_probe_local", side_effect=local_probe), \
                        patch.object(pick, "run_probe_local", autotuner.run_probe_local), \
                        patch.object(autotuner, "build_local_runner_binary",
                                     side_effect=autotuner._ProbeFailure("setup", "no runner here")), \
                        patch.object(autotuner, "_run_owned", return_value=done):
                    self.assertEqual(run(host)["ok"], ok)
                    self.assertEqual(sleep.call_count, sleeps)
                    if run is remote and ok:
                        self.assertLess(time.monotonic() - autotuner._LAST_OWNED_GPU_PROBE_END[host], 1)

    def test_candidate_execution_error_cannot_pass(self):
        response = {"ok": True, "results": [{"ok": True, "parity_ok": True},
                    {"ok": False, "error": "command buffer failed", "parity_ok": True}]}
        with patch.object(diff_tester, "_execute_probe_any_worker", return_value=(response, "local")):
            verdict = self.fuzz()
        self.assertFalse(verdict.parity_passed)
        self.assertEqual(verdict.bug_category, "EXECUTION_ERROR")
        self.assertIsNone(verdict.winning_variant_label)

    def test_failed_fresh_confirmation_cannot_report_winner(self):
        good = {"eligible": True, "gpu_speedup": 1.2, "uncertainty": {"lower": 1.1},
                "verdict": "GPU_TIMESTAMP_VERIFIED_FASTER", "measurement": {
                    "provenance": {"fingerprint": "stable"}, "device": {"registry_id": "1"}}}
        failed = {"eligible": False, "gpu_speedup": None, "verdict": "INCONCLUSIVE"}
        with patch.object(diff_tester, "_execute_probe_any_worker", side_effect=parity_response), \
             patch("metal_xray.measurement.controlled_compare", side_effect=[good, failed]) as compare:
            verdict = self.fuzz(representative_cases=[{"N": 4}], work_contract={
                "work": {"fixed": True, "operations": "N"},
                "execution": {"idempotent": True, "reset": "before_sample"}})
        self.assertEqual(compare.call_count, 2)
        self.assertIsNone(verdict.winning_variant_label)
        self.assertEqual(verdict.per_host_winners, {})
        for call in compare.call_args_list:
            payload = call.args[0]
            self.assertEqual(payload["check_elements"], 4)
            self.assertEqual(payload["check_buffer_index"], 7)
            self.assertEqual(len(payload["candidates"]), 2)

    def test_interruption_stops_matrix_and_confirmation_immediately(self):
        good = {"eligible": True, "gpu_speedup": 1.2, "uncertainty": {"lower": 1.1},
                "verdict": "GPU_TIMESTAMP_VERIFIED_FASTER", "measurement": {
                    "provenance": {"fingerprint": "stable"}, "device": {"registry_id": "1"}}}
        interrupted = {"eligible": False, "verdict": "INTERRUPTED"}
        for responses in ([interrupted], [good, good, interrupted]):
            with self.subTest(calls=len(responses)), \
                 patch.object(diff_tester, "_execute_probe_any_worker", side_effect=parity_response), \
                 patch("metal_xray.measurement.controlled_compare", side_effect=responses) as compare:
                verdict = self.fuzz(representative_cases=[{"N": 4}, {"N": 5}], work_contract={
                    "work": {"fixed": True, "operations": "N"},
                    "execution": {"idempotent": True, "reset": "before_sample"}})
            self.assertEqual(compare.call_count, len(responses))
            self.assertEqual(verdict.bug_category, "INTERRUPTED")
            self.assertIsNone(verdict.winning_variant_label)
            self.assertEqual(verdict.per_host_winners, {})

    def test_first_tail_failure_retains_passing_aligned_evidence(self):
        def response(payload, hosts):
            result, host = parity_response(payload, hosts)
            count = payload["check_elements"]
            if count == 1:
                result["results"][1].update(parity_ok=False, unwritten_poison_count=1, total_checked_elems=1)
            elif count == 3:
                result["results"][1].update(parity_ok=False, oob_write_count=8)
            return result, host
        with patch.object(diff_tester, "_execute_probe_any_worker", side_effect=response):
            verdict = self.fuzz(sample_workload={"N": 32}, dims=["N"])
        self.assertEqual(verdict.bug_category, "TAIL_BOUNDS_MASK_BUG")
        self.assertEqual(verdict.odd_shape, {"N": 1})

    def test_abi_rejects_missing_fields_and_preserves_eight_byte_alignment(self):
        abi = [{"name": "big", "metal_type": "ulong"}, {"name": "small", "metal_type": "uint"}]
        packed = bytes.fromhex(diff_tester.pack_params_struct_hex(abi, {"big": 2**63 + 1, "small": 7}))
        self.assertEqual(len(packed), 16)
        self.assertEqual(int.from_bytes(packed[:8], "little"), 2**63 + 1)
        with self.assertRaises(ValueError):
            diff_tester.pack_params_struct_hex(abi, {"small": 7})


class AcquisitionSafetyTests(unittest.TestCase):
    def test_failed_acquisition_never_enters_or_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock.sh"
            lock.write_text("# lock interface", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(autotuner, "_run_owned", side_effect=autotuner._ProbeFailure("exit", "busy")) as run:
                with self.assertRaises(autotuner._ProbeFailure):
                    with autotuner.acquire_local_gpu_lock_if_needed(lock_sh=lock):
                        self.fail("Acquisition failure must stop execution")
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][2], "acquire")

    def test_release_failure_does_not_replace_original_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock.sh"
            lock.write_text("# lock interface", encoding="utf-8")
            success = subprocess.CompletedProcess([], 0, "", "")
            original = autotuner._ProbeFailure("timeout", "original failure")
            with patch.dict(os.environ, {}, clear=True), patch.object(autotuner, "_run_owned", side_effect=[
                    success, autotuner._ProbeFailure("exit", "release failed")]):
                with self.assertRaises(autotuner._ProbeFailure) as caught:
                    with autotuner.acquire_local_gpu_lock_if_needed(lock_sh=lock):
                        raise original
            self.assertIs(caught.exception, original)

    def test_expired_deadline_prevents_lock_acquisition(self):
        with patch.object(autotuner.time, "monotonic", return_value=10), \
             patch.object(autotuner, "_run_owned") as run:
            with self.assertRaises(TimeoutError):
                with autotuner.acquire_local_gpu_lock_if_needed(deadline=10):
                    self.fail("Expired operation must not execute")
            run.assert_not_called()

    def test_acquisition_budget_exhaustion_still_releases_owned_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock.sh"
            lock.write_text("# lock interface", encoding="utf-8")
            clock = [10.0]
            def execute(command, **options):
                if command[2] == "acquire":
                    self.assertEqual(options["timeout"], 2)
                    clock[0] += 2
                return subprocess.CompletedProcess(command, 0, "", "")
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(autotuner.time, "monotonic", side_effect=lambda: clock[0]), \
                 patch.object(autotuner, "_run_owned", side_effect=execute) as run:
                with self.assertRaises(TimeoutError):
                    with autotuner.acquire_local_gpu_lock_if_needed(lock_sh=lock, deadline=12):
                        self.fail("Expired acquisition must not execute GPU work")
            self.assertEqual([call.args[0][2] for call in run.call_args_list], ["acquire", "release"])

    def test_release_cleanup_cannot_turn_expired_execution_into_success(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock.sh"
            lock.write_text("# lock interface", encoding="utf-8")
            clock = [10.0]
            def execute(command, **options):
                if command[2] == "release":
                    clock[0] = 13
                return subprocess.CompletedProcess(command, 0, "", "")
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(autotuner.time, "monotonic", side_effect=lambda: clock[0]), \
                 patch.object(autotuner, "_run_owned", side_effect=execute):
                with self.assertRaises(TimeoutError):
                    with autotuner.acquire_local_gpu_lock_if_needed(lock_sh=lock, deadline=12):
                        clock[0] = 11

    def test_remote_lock_status_failure_stops_before_staging(self):
        with patch.object(autotuner, "check_remote_worker_status", return_value={
                "reachable": False, "lock_free": False, "error_kind": "exit", "error": "lock status failed"}), \
             patch.object(autotuner, "_run_owned") as run:
            result = autotuner.run_probe_on_remote_mac("worker", {})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "lock status failed")
        run.assert_not_called()

    def test_remote_acquisition_exit_preserves_error(self):
        with patch.object(autotuner, "check_remote_worker_status", return_value={"reachable": True, "lock_free": True}), \
             patch.object(autotuner, "_run_owned", side_effect=autotuner._ProbeFailure("exit", "lock acquired by another owner", returncode=17)):
            result = autotuner.run_probe_on_remote_mac("worker", {})
        self.assertEqual(result["error_kind"], "exit")
        self.assertEqual(result["returncode"], 17)
        self.assertIn("another owner", result["error"])

    def test_a_worker_that_could_not_start_the_runner_says_nothing_about_a_kernel(self):
        def remote(error):
            with patch.object(autotuner, "_run_owned",
                              side_effect=autotuner._ProbeFailure("exit", error, returncode=1)):
                return autotuner.run_probe_on_remote_mac("worker", {}, require_free_lock=False)

        self.assertIn("developer path", autotuner.host_failure(remote("xcrun: error: invalid active developer path")))
        self.assertIsNone(autotuner.host_failure(remote("XRAY_RUNNER=" + "a" * 64 + "\nmetal_runner: assertion failed")))
        for kind in ("exit", "timeout"):
            with patch.object(autotuner, "build_local_runner_binary",
                              side_effect=autotuner._ProbeFailure(kind, "clang++ failed", returncode=1)):
                self.assertIn("clang++ failed", autotuner.host_failure(autotuner.run_probe_local({})))

    def test_timeout_and_interrupt_kill_only_owned_process_group(self):
        for failure, kind in ((subprocess.TimeoutExpired("runner", .01), "timeout"), (KeyboardInterrupt(), "interrupt")):
            with self.subTest(kind=kind):
                proc = Mock(pid=54321, returncode=-15)
                proc.communicate.side_effect = [failure, ("", ""), ("", "")]
                with patch.object(subprocess, "Popen", return_value=proc) as spawn, patch.object(os, "killpg") as kill:
                    with self.assertRaises(autotuner._ProbeFailure) as caught:
                        autotuner._run_owned(["owned-runner"], timeout=.01)
                self.assertEqual(caught.exception.result["error_kind"], kind)
                self.assertTrue(spawn.call_args.kwargs["start_new_session"])
                self.assertEqual(kill.call_args_list[0].args, (54321, signal.SIGTERM))
                self.assertEqual(kill.call_args_list[1].args, (54321, signal.SIGKILL))

    def test_invalid_json_is_structured(self):
        result = autotuner._decode_probe(subprocess.CompletedProcess([], 0, "not JSON", "diagnostic"))
        self.assertEqual(result["error_kind"], "parse")
        self.assertFalse(result["ok"])

    def test_compiler_identity_invalidates_cache_without_mtime_change(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "runner.mm"
            source.write_text("source", encoding="utf-8")
            compiler = Path(directory) / "compiler"
            compiler.write_bytes(b"compiler executable")
            version = ["compiler A"]
            sdk_build = ["SDK-build-A"]
            compiled = []
            def run(command, **kwargs):
                stdout = ""
                if command[-2:] == ["--find", "clang++"]:
                    stdout = str(compiler)
                elif command[-1] == "--show-sdk-path":
                    stdout = "/sdk"
                elif command[-1] == "--show-sdk-version":
                    stdout = "1.0"
                elif command[-1] == "--show-sdk-build-version":
                    stdout = sdk_build[0]
                elif command[-1] == "--version":
                    stdout = version[0]
                elif "-o" in command:
                    Path(command[command.index("-o") + 1]).write_bytes(version[0].encode())
                    compiled.append(command)
                return subprocess.CompletedProcess(command, 0, stdout, "")
            with patch.object(autotuner, "RUNNER_SRC", source), patch.object(autotuner, "_run_owned", side_effect=run):
                first = autotuner.build_local_runner_binary(Path(directory) / "runner")
                same = autotuner.build_local_runner_binary(Path(directory) / "runner")
                version[0] = "compiler B"
                second = autotuner.build_local_runner_binary(Path(directory) / "runner")
                compiler.write_bytes(b"changed compiler with same version")
                third = autotuner.build_local_runner_binary(Path(directory) / "runner")
                sdk_build[0] = "SDK-build-B"
                fourth = autotuner.build_local_runner_binary(Path(directory) / "runner")
                compiler.write_bytes(b"compiler executable")
                sdk_build[0] = "SDK-build-A"
                first.write_bytes(b"corrupted executable")
                with self.assertRaises(autotuner._ProbeFailure) as caught:
                    autotuner._local_result(first, {"mode": "device_info"}, 1)
                self.assertEqual(caught.exception.result["error_kind"], "cache_integrity")
                version[0] = "compiler A"
                with self.assertRaises(autotuner._ProbeFailure):
                    autotuner.build_local_runner_binary(Path(directory) / "runner")
            self.assertEqual(first, same)
            self.assertNotEqual(first, second)
            self.assertEqual(len({first, second, third, fourth}), 4)
            self.assertEqual(len(compiled), 4)
            self.assertEqual(first.read_bytes(), b"corrupted executable")
            self.assertEqual(second.read_bytes(), b"compiler B")
            self.assertIn("runner_sha256", json.loads(second.with_suffix(".json").read_text()))

    def test_remote_watchdog_tracks_the_requested_timeout(self):
        captured = {}

        def fake(command, **kwargs):
            captured["argv"] = command
            captured["timeout"] = kwargs.get("timeout")
            raise autotuner._ProbeFailure("interrupt", "stop after staging")

        with patch.object(autotuner, "_run_owned", side_effect=fake):
            autotuner.run_probe_on_remote_mac("host", {"mode": "device_info"},
                                              require_free_lock=False, timeout_s=600)
        remote = captured["argv"][-1]
        self.assertIn("sleep 595;", remote)
        self.assertEqual(captured["timeout"], 600)

    def test_remote_status_probe_runs_under_bash_and_avoids_zsh_reserved_names(self):
        class Done:
            stdout = "CHIP=Apple M5 Max\nMEM=137438953472\nLOCK=free\n"

        seen = {}

        def fake(command, **kwargs):
            seen["argv"] = command
            return Done()

        with patch.object(autotuner, "_run_owned", side_effect=fake):
            status = autotuner.check_remote_worker_status("host")
        self.assertTrue(status["lock_free"])
        self.assertEqual(status["chip"], "Apple M5 Max")
        remote = seen["argv"][-1]
        self.assertTrue(remote.startswith("/bin/bash -c "), remote)
        self.assertNotIn("status=$(", remote)
        self.assertIn("lock_state=$(", remote)

    def test_remote_status_preserves_multiline_lock_quiet_and_unlocked_workloads(self):
        class Done:
            stdout = (
                "CHIP=Apple M5 Max\n"
                "MEM=137438953472\n"
                "LOCK=free\\nqueue: ticket-649 pid=999\n"
                "QUIET=bench in progress\n"
                "WORKLOADS=33094 77.3 python train_qwen4_loop_mlx.py --max-updates 40\n"
            )

        with patch.object(autotuner, "_run_owned", return_value=Done()):
            status = autotuner.check_remote_worker_status("host")
        self.assertTrue(status["lock_free"])
        self.assertEqual(status["lock_status"], "free\nqueue: ticket-649 pid=999")
        self.assertEqual(status["quiet_marker"], "bench in progress")
        self.assertEqual(len(status["active_workloads"]), 1)
        self.assertTrue(status["contended"], "unlocked training or QUIET marker must flag host as contended")

    def test_hardware_gpu_utilization_and_serve_variants_flag_contention(self):
        class BusyGpuOnly:
            stdout = (
                "CHIP=Apple M3 Ultra\n"
                "MEM=274877906944\n"
                "LOCK=no_lock_script\n"
                "NCPU=32\n"
                "LOAD1=18.50\n"
                "GPU_UTIL=98\n"
                "GPU_IN_USE=43349721088\n"
            )

        with patch.object(autotuner, "_run_owned", return_value=BusyGpuOnly()):
            status = autotuner.check_remote_worker_status("mac-studio.local")
        self.assertTrue(status["lock_free"])
        self.assertEqual(status["gpu_utilization_pct"], 98)
        self.assertEqual(status["gpu_in_use_gib"], 40.37)
        self.assertTrue(status["gpu_busy"])
        self.assertTrue(status["contended"], "98% hardware AGX utilization must mark host contended even without lock")

        # run_probe_on_remote_mac with require_free_lock=True must refuse a contended host even if lock_free=True
        with patch.object(autotuner, "check_remote_worker_status", return_value=status), \
             patch.object(autotuner, "_run_owned") as run_ssh:
            skipped = autotuner.run_probe_on_remote_mac("mac-studio.local", {"mode": "sweep"}, require_free_lock=True)
        self.assertFalse(skipped["ok"])
        self.assertTrue(skipped["skipped_busy_lock"])
        self.assertEqual(skipped["gpu_utilization_pct"], 98)
        run_ssh.assert_not_called()

        # Verify renamed `sushi-193 serve` at >=2.0% CPU matches local_worker_hygiene workload filter
        ps_out = subprocess.CompletedProcess(
            [], 0,
            "67039   7.5 /Users/u/runs/bin/sushi-193 serve --model /m/Qwen4 --port 64776\n"
            "  4510   0.0 /Users/u/sushi --serve --port 12345\n",
            "",
        )
        with tempfile.TemporaryDirectory() as d:
            fake_lock = Path(d) / "gpu-lock.sh"
            fake_lock.write_text("echo free\n", encoding="utf-8")
            with patch.object(autotuner, "_run_owned", side_effect=[
                subprocess.CompletedProcess([], 0, "free\n", ""),
                ps_out,
            ]):
                hyg = autotuner.local_worker_hygiene(lock_sh=fake_lock)
        self.assertEqual(len(hyg["active_workloads"]), 1)
        self.assertIn("sushi-193 serve", hyg["active_workloads"][0])
        self.assertTrue(hyg["contended"])

    def test_air_analyzer_falls_back_to_toolchains_metal_on_cryptex_macos(self):
        from metal_xray import air_analyzer

        calls = []

        class Res:
            def __init__(self, rc, out="", err=""):
                self.returncode = rc
                self.stdout = out
                self.stderr = err

        def fake_run(argv, **kwargs):
            env = kwargs.get("env")
            calls.append((argv, None if env is None else env.get("TOOLCHAINS")))
            if env and env.get("TOOLCHAINS") == "Metal":
                return Res(0, err="Apple metal version 32023.922")
            return Res(1, err="error: cannot execute tool 'metal' due to missing Metal Toolchain")

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TOOLCHAINS", None)
            with patch.object(air_analyzer.subprocess, "run", side_effect=fake_run):
                xcrun_env = air_analyzer._local_xcrun_env()
                self.assertIsNotNone(xcrun_env)
                self.assertEqual(xcrun_env.get("TOOLCHAINS"), "Metal")
                ident = air_analyzer._toolchain_identity(xcrun_env)
                self.assertEqual(ident.get("toolchains_override"), "Metal")
                self.assertIn("32023.922", ident.get("compiler_version") or "")
        self.assertGreaterEqual(len(calls), 2)

    def test_gpu_lock_env_skips_model_ram_settle_sleep_unless_explicitly_requested(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GPU_LOCK_SETTLE_MAX_S", None)
            os.environ.pop("GPU_LOCK_POLL_S", None)
            default_env = autotuner._gpu_lock_env()
            self.assertEqual(default_env["GPU_LOCK_SETTLE_MAX_S"], "0")
            self.assertEqual(default_env["GPU_LOCK_POLL_S"], "1")
        with patch.dict(os.environ, {"GPU_LOCK_SETTLE_MAX_S": "12", "GPU_LOCK_POLL_S": "3"}, clear=False):
            custom_env = autotuner._gpu_lock_env()
            self.assertEqual(custom_env["GPU_LOCK_SETTLE_MAX_S"], "12")
            self.assertEqual(custom_env["GPU_LOCK_POLL_S"], "3")

        captured = {}

        def fake_remote(command, **kwargs):
            captured["script"] = command[-1]
            raise autotuner._ProbeFailure("interrupt", "stop after staging")

        with patch.object(autotuner, "_run_owned", side_effect=fake_remote):
            autotuner.run_probe_on_remote_mac("host", {"mode": "sweep"}, require_free_lock=False)
        self.assertIn('GPU_LOCK_SETTLE_MAX_S="${GPU_LOCK_SETTLE_MAX_S:-0}"', captured["script"])
        self.assertIn(".compiler_sha256", captured["script"])

    @unittest.skipUnless(shutil.which("ps") and os.path.exists("/usr/bin/awk"),
                         "needs ps and /usr/bin/awk")
    def test_workload_scan_ignores_itself_and_idle_name_matches(self):
        ps_bin = shutil.which("ps") or "/bin/ps"
        try:
            probe = subprocess.run([ps_bin, "axww", "-o", "pid="], capture_output=True, text=True, timeout=4)
        except OSError as exc:
            self.skipTest(f"ps execution blocked by sandbox: {exc}")
        if probe.returncode != 0 or str(os.getpid()) not in probe.stdout.split():
            self.skipTest("ps process listing unavailable in this sandbox")
        other_pre_pids = set(probe.stdout.split()) - {str(os.getpid())}
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "train_qwen_mlx.log"
            log.write_text("", encoding="utf-8")
            # A pager on a training log matches a GPU-job name but runs nothing.
            pager = subprocess.Popen(["tail", "-f", str(log)])
            self.addCleanup(lambda: (pager.kill(), pager.wait()))
            busy = subprocess.Popen(["/bin/bash", "-c", "exec -a kbench.py /bin/bash -c 'while :; do :; done'"])
            self.addCleanup(lambda: (busy.kill(), busy.wait()))
            deadline = time.monotonic() + 10
            while True:
                remote = subprocess.run(["/bin/bash", "-c", autotuner._WORKLOAD_INSPECT_SH],
                                        capture_output=True, text=True, timeout=20).stdout
                with patch.object(autotuner, "_sample_local_gpu_stats", return_value=(None, None)):
                    local = autotuner.local_worker_hygiene()["active_workloads"]
                if (str(busy.pid) in remote and any(line.split()[0] == str(busy.pid) for line in local)) \
                        or time.monotonic() > deadline:
                    break
                time.sleep(0.3)
        flagged = [line for line in remote.splitlines() if line.startswith("WORKLOADS=")]
        self.assertEqual(len(flagged), 1, remote)
        # Exactly the busy job (excluding any pre-existing unrelated server on the developer host):
        # not this process, not this scan's own shell or subshells, and not the idle pager.
        remote_pids = [
            entry.split()[0]
            for entry in flagged[0][len("WORKLOADS="):].split("\\n")
            if entry.split()[0] not in other_pre_pids
        ]
        local_pids = [entry.split()[0] for entry in local if entry.split()[0] not in other_pre_pids]
        self.assertEqual(remote_pids, [str(busy.pid)])
        self.assertEqual(local_pids, [str(busy.pid)])

    def test_lock_script_presence_is_reported_locally_and_remotely(self):
        class Status:
            stdout = "CHIP=x\nMEM=0\nLOCK=held (/tmp/sushi-gpu.lock.d)\n"

        with patch.object(autotuner, "_run_owned", return_value=Status()):
            status = autotuner.check_remote_worker_status("host")
        self.assertFalse(status["lock_free"])
        self.assertFalse(status["lock_script"])
        Status.stdout = "CHIP=x\nMEM=0\nLOCK_SCRIPT=1\nLOCK=held by sushi\n"
        with patch.object(autotuner, "_run_owned", return_value=Status()):
            self.assertTrue(autotuner.check_remote_worker_status("host")["lock_script"])
        with tempfile.TemporaryDirectory() as directory:
            held = Path(directory) / "lock.d"
            held.mkdir()
            with patch.dict(os.environ, {"GPU_LOCK_DIR": str(held)}), \
                 patch.object(autotuner, "_resolve_default_lock_sh", return_value=Path(directory) / "none.sh"), \
                 patch.object(autotuner, "_sample_local_gpu_stats", return_value=(None, None)):
                hygiene = autotuner.local_worker_hygiene()
        self.assertFalse(hygiene["lock_free"])
        self.assertFalse(hygiene["lock_script"])
        self.assertTrue(hygiene["contended"])

    def test_remote_work_dir_fallback_must_be_an_owned_private_directory(self):
        captured = {}

        def fake_remote(command, **kwargs):
            captured["script"] = command[-1]
            raise autotuner._ProbeFailure("interrupt", "stop after staging")

        with tempfile.TemporaryDirectory() as directory:
            planted = Path(directory) / "elsewhere"
            planted.mkdir()
            work = Path(directory) / "worker"
            # Both the configured name and its predictable per-uid fallback are planted links.
            work.symlink_to(planted)
            Path(f"{work}_{os.getuid()}").symlink_to(planted)
            with patch.object(autotuner, "_run_owned", side_effect=fake_remote):
                autotuner.run_probe_on_remote_mac("host", {"mode": "sweep"}, require_free_lock=False,
                                                  remote_dir=str(work))
            script = captured["script"]
            start = script.index("WORK_DIR=")
            fragment = "set -eu\numask 077\n" + script[start:script.index("stage=$(mktemp", start)] + "echo staged\n"
            refused = subprocess.run(["/bin/bash", "-c", fragment], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("unsafe work directory", refused.stderr)
            self.assertEqual(list(planted.iterdir()), [])

            fresh = Path(directory) / "fresh"
            fragment = fragment.replace(shlex.quote(str(work)), shlex.quote(str(fresh)))
            accepted = subprocess.run(["/bin/bash", "-c", fragment], capture_output=True, text=True, timeout=10)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            self.assertEqual(fresh.stat().st_mode & 0o777, 0o700)

    @unittest.skipUnless(sys.platform == "darwin", "macOS Metal runner and capture caches")
    def test_warm_air_runner_and_capture_caches_spawn_zero_subprocesses_and_detect_tampering(self):
        from metal_xray import air_analyzer, capture

        pure_msl = (
            "kernel void k_zero_spawn(device const float* a [[buffer(0)]], "
            "device float* b [[buffer(1)]], uint tid [[thread_position_in_grid]]) { b[tid] = a[tid] * 2.0f; }"
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"METAL_XRAY_CACHE_DIR": tmp}, clear=False):
                os.environ.pop("TOOLCHAINS", None)
                air_analyzer.clear_toolchain_caches()
                autotuner.clear_runner_caches()
                capture.clear_capture_caches()

                ir1, backend1, err1 = air_analyzer.compile_msl_to_air(pure_msl, allow_remote=False)
                if ir1 is None:
                    self.skipTest(f"local xcrun metal unavailable: {err1}")
                runner1 = autotuner.build_local_runner_binary()
                tools1 = capture.build_capture_tools()
                self.assertTrue(runner1.is_file())
                self.assertTrue(tools1["replay"].is_file())

                spawns = []
                real_popen = subprocess.Popen

                class CountingPopen(real_popen):
                    def __init__(self, args, *pargs, **kwargs):
                        spawns.append(args)
                        super().__init__(args, *pargs, **kwargs)

                with patch.object(subprocess, "Popen", CountingPopen):
                    ir2, backend2, err2 = air_analyzer.compile_msl_to_air(pure_msl, allow_remote=False)
                    runner2 = autotuner.build_local_runner_binary()
                    tools2 = capture.build_capture_tools()

                self.assertIsNone(err2)
                self.assertTrue(backend2.provenance["cache_hit"])
                self.assertEqual(ir1.splitlines()[1:], ir2.splitlines()[1:])
                self.assertEqual(runner1, runner2)
                self.assertEqual(tools1, tools2)
                self.assertEqual(spawns, [], f"warm cache paths must spawn 0 subprocesses, got: {spawns}")

                # Live executable tamper detection must still fire even when toolchain caches are warm!
                runner2.write_bytes(b"tampered binary")
                with self.assertRaises(autotuner._ProbeFailure) as caught:
                    autotuner.build_local_runner_binary()
                self.assertEqual(caught.exception.result["error_kind"], "cache_integrity")
                tools2["replay"].write_bytes(b"tampered replay")
                with self.assertRaisesRegex(ValueError, "integrity"):
                    capture.build_capture_tools()


    def test_already_held_lock_env_skips_lock_file_stat(self):
        class ForbiddenPath:
            def is_file(self):
                raise PermissionError("sandbox blocked lock stat")

        with patch.dict(os.environ, {"INKLING_GPU_LOCK_HELD": "1"}, clear=False):
            with autotuner.acquire_local_gpu_lock_if_needed(lock_sh=ForbiddenPath()):
                pass

    def test_ssh_options_are_never_interpreted_as_hosts(self):
        for target in ("", "-oProxyCommand=anything", " worker", "host\nother"):
            with self.subTest(target=target), patch.object(autotuner, "_run_owned") as run:
                status = autotuner.check_remote_worker_status(target)
                result = autotuner.run_probe_on_remote_mac(target, {"mode": "device_info"}, require_free_lock=False)
            self.assertEqual(status["error_kind"], "validation")
            self.assertEqual(result["error_kind"], "validation")
            run.assert_not_called()

    def test_remote_cleanup_preserves_primary_failure_and_reports_release_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock.sh"
            marker = Path(directory) / "released"
            lock.write_text('printf "%s" "$2" > "$MARKER"\nexit 7\n', encoding="utf-8")
            for primary, owned, expected in ((0, 1, 123), (17, 1, 17), (0, 0, 0)):
                with self.subTest(primary=primary, owned=owned):
                    if marker.exists():
                        marker.unlink()
                    script = (f"set -eu\nstage=''\nchild=''\nwatchdog=''\nowned={owned}\nowner='ours'\n" +
                              autotuner._REMOTE_CLEANUP + "\ntrap cleanup EXIT\nexit " + str(primary))
                    result = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True,
                                            env={**os.environ, "LOCK_SH": str(lock), "MARKER": str(marker)}, timeout=8)
                    self.assertEqual(result.returncode, expected, result.stderr)
                    self.assertEqual(marker.exists(), bool(owned))
                    if owned:
                        self.assertEqual(marker.read_text(), "ours")

    def test_remote_cache_receipt_and_binary_are_both_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            stage = Path(directory) / "stage"
            cache.mkdir()
            stage.mkdir()
            binary = cache / "metal_runner"
            binary.write_bytes(b"compiled executable")
            binary.chmod(0o700)
            expected_hash = autotuner._file_sha256(binary)
            (cache / "runner.sha256").write_text(expected_hash + "\n")
            (cache / "provenance").write_text("source/compiler/SDK identity")
            (stage / "provenance").write_text("source/compiler/SDK identity")
            environment = {**os.environ, "cache": str(cache), "stage": str(stage)}
            script = "set -eu\n" + autotuner._REMOTE_VERIFY_CACHE
            result = subprocess.run(["/bin/bash", "-c", script], env=environment,
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((stage / "run").read_bytes(), b"compiled executable")
            binary.write_bytes(b"replaced executable")
            result = subprocess.run(["/bin/bash", "-c", script], env=environment,
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 126)
            self.assertIn("hash mismatch", result.stderr)
            binary.write_bytes(b"compiled executable")
            (cache / "provenance").write_text("different compilation")
            result = subprocess.run(["/bin/bash", "-c", script], env=environment,
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 126)
            self.assertIn("receipt mismatch", result.stderr)


class ConstantSafetyTests(unittest.TestCase):
    SOURCE = "constant uint WIDTH [[function_constant(3)]];\nconstant bool FAST [[function_constant(4)]];\nbool x = is_function_constant_defined(WIDTH);\nbool y = is_function_constant_defined(FAST);"

    def test_unknown_mismatched_and_out_of_range_constants_are_rejected(self):
        valid = {"index": 3, "name": "WIDTH", "type": "uint", "value": 4}
        for changes in ({"index": 8}, {"name": "FAST"}, {"type": "int"}, {"value": -1}, {"value": True}, {"value": 2**32}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                autotuner.specialize_msl_function_constants(self.SOURCE, [{**valid, **changes}])

    def test_absent_constants_stay_undefined(self):
        result = autotuner.specialize_msl_function_constants(self.SOURCE, [{"index": 3, "name": "WIDTH", "type": "uint", "value": 4}])
        self.assertIn("constant constexpr uint WIDTH = 4u;", result)
        self.assertIn("constant bool FAST [[function_constant(4)]];", result)
        self.assertIn("bool y = false;", result)
        self.assertNotIn("FAST = false", result)

    def test_comments_and_literals_are_not_specialized(self):
        decoy = "constant uint WIDTH [[function_constant(3)]]; is_function_constant_defined(UNKNOWN)"
        decorations = (
            f"// {decoy}\n", f"/* {decoy} */\n",
            f'const char *quoted = "{decoy}";\n',
            f'const char *raw = R"tag(" {decoy} ")tag";\n',
        )
        source = "".join(decorations) + self.SOURCE.replace("constant uint", "constant /* gap */ uint", 1)
        result = autotuner.specialize_msl_function_constants(
            source, [{"index": 3, "name": "WIDTH", "type": "uint", "value": 4}],
        )
        for decoration in decorations:
            self.assertIn(decoration, result)
        self.assertIn("constant constexpr uint WIDTH = 4u;", result)
        self.assertIn("bool x = true;", result)
        self.assertIn("bool y = false;", result)

    def test_only_active_preprocessed_declarations_are_specialized(self):
        source = """
#define INDEX 3
#if __METAL_VERSION__ >= 320
constant uint WIDTH [[function_constant(INDEX)]];
#else
constant ushort WIDTH [[function_constant(INDEX)]];
bool unused = is_function_constant_defined(INACTIVE);
#endif
constant bool OPTIONAL [[function_constant(4)]];
bool present = is_function_constant_defined(OPTIONAL);
"""
        active = "constant uint WIDTH [[function_constant(3)]];\nconstant bool OPTIONAL [[function_constant(4)]];\nbool present = is_function_constant_defined(OPTIONAL);"
        with patch.object(autotuner.air_analyzer, "_run_single_local_preprocess", return_value=(active, None)) as preprocess:
            result = autotuner.specialize_msl_function_constants(
                source, [{"index": 3, "name": "WIDTH", "type": "uint", "value": 8}], metal_std="metal3.2",
            )
        preprocess.assert_called_once_with(source, "metal3.2")
        self.assertIn("constant constexpr uint WIDTH = 8u;", result)
        self.assertIn("constant bool OPTIONAL [[function_constant(4)]];", result)
        self.assertIn("bool present = false;", result)
        self.assertNotIn("INACTIVE", result)
        with patch.object(autotuner.air_analyzer, "_run_single_local_preprocess", return_value=(active, None)):
            with self.assertRaisesRegex(ValueError, "name/type/value"):
                autotuner.specialize_msl_function_constants(
                    source, [{"index": 3, "name": "WIDTH", "type": "ushort", "value": 8}],
                )

    def test_real_duplicate_declarations_are_rejected(self):
        for declaration in ("constant uint OTHER [[function_constant(3)]];",
                            "constant uint WIDTH [[function_constant(9)]];"):
            with self.subTest(declaration=declaration), self.assertRaisesRegex(ValueError, "Duplicate"):
                autotuner.specialize_msl_function_constants(self.SOURCE + declaration, [])
            source = "#if 1\n" + self.SOURCE + declaration + "\n#endif\n"
            with patch.object(autotuner.air_analyzer, "_run_single_local_preprocess",
                              return_value=(self.SOURCE + declaration, None)):
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    autotuner.specialize_msl_function_constants(source, [])

    def test_preprocessing_failure_does_not_specialize_inactive_source(self):
        source = "#if 0\n" + self.SOURCE + "\n#endif\n"
        with patch.object(autotuner.air_analyzer, "_run_single_local_preprocess", return_value=(None, "unavailable")):
            with self.assertRaisesRegex(ValueError, "matching local Metal"):
                autotuner.specialize_msl_function_constants(source, [])

    def test_specialization_ranking_uses_each_chips_preprocessor_standard(self):
        source = "#if __METAL_VERSION__ >= 400\nconstant uint WIDTH [[function_constant(3)]];\n#endif\n"
        active = "constant uint WIDTH [[function_constant(3)]];"
        candidate = {"label": "one", "constants": [{"index": 3, "name": "WIDTH", "type": "uint", "value": 4}],
                     "threads": [32], "grid": [1]}
        def preprocess(code, standard):
            return (active if standard == "metal4.0" else ""), None
        with patch.object(autotuner.air_analyzer, "_toolchain_identity", return_value={"compiler_path": "/metal", "compiler_version": "one"}), \
             patch.object(autotuner.air_analyzer, "_run_single_local_preprocess", side_effect=preprocess), \
             patch.object(autotuner, "compile_msl_batch_to_air", side_effect=lambda items, **kwargs: [(None, "compile_failed", "fixture compile error") for _ in items]):
            ranked = autotuner.rank_specializations_analytical(
                source, [candidate], [{"N": 32}], ["m5_max_40c", "m1_mini_8c"],
            )
        self.assertEqual(ranked["m5_max_40c"]["rejected"][0]["reason"], "fixture compile error")
        self.assertIn("Unknown", ranked["m1_mini_8c"]["rejected"][0]["reason"])

    def test_preexpanded_specialization_cannot_rank_on_another_toolchain(self):
        source = "#define WIDTH 32\nkernel void selected() {}"
        candidate = {"label": "one", "constants": [], "threads": [32], "grid": [1]}
        identity = {"compiler_path": "/metal", "compiler_version": "one"}
        backend = autotuner.air_analyzer._CompileBackend("local_xcrun_air", {
            "host": "local", "toolchain": {**identity, "compiler_version": "two"}, "effective_metal_std": "metal3.1",
        })
        with patch.object(autotuner.air_analyzer, "_toolchain_identity", return_value=identity), \
             patch.object(autotuner.air_analyzer, "_run_single_local_preprocess", return_value=("kernel void selected() {}", None)), \
             patch.object(autotuner, "compile_msl_batch_to_air", return_value=[("IR", backend, None)]):
            ranked = autotuner.rank_specializations_analytical(source, [candidate], [{"N": 32}], ["m1_mini_8c"])
        self.assertIsNone(ranked["m1_mini_8c"]["best"])
        self.assertIn("toolchain mismatch", ranked["m1_mini_8c"]["rejected"][0]["reason"])

    def test_dispatch_preserves_lazy_and_bitwise_results(self):
        dispatch = {"threads": ["1 << 5"], "grid": ["(N == 0 || 32 / N > 0) ? 1 : 2", "(M + 31) >> 5", "(M | 3) ^ 1"]}
        self.assertEqual(autotuner._strict_dispatch(dispatch, {"N": 0, "M": 65}), ([32, 1, 1], [1, 3, 66]))
        for count in (-1, 64, 1 << 128):
            with self.subTest(count=count), self.assertRaises(ValueError):
                autotuner._strict_dispatch({"threads": [1], "grid": ["1 << COUNT"]}, {"COUNT": count})

    def test_failed_compilation_cannot_produce_analytical_winner(self):
        candidates = [{"label": "one", "constants": [], "threads": [32], "grid": [1]}]
        with patch.object(autotuner, "compile_msl_batch_to_air", return_value=[(None, "source_fallback", "compiler failed")]):
            ranked = autotuner.rank_specializations_analytical("bad MSL", candidates, [{"N": 32}], ["m1_mini_8c"])
        winner = next(iter(ranked.values()))
        self.assertIsNone(winner["best"])
        self.assertEqual(winner["rejected"][0]["reason"], "compiler failed")

    def test_unresolved_dispatch_cannot_produce_analytical_winner(self):
        candidates = [{"label": "one", "constants": [], "threads": [32], "grid": ["UNDECLARED"]}]
        with patch.object(autotuner, "compile_msl_batch_to_air", return_value=[("IR", "xcrun_air", None)]), \
             patch.object(autotuner, "parse_air_llvm_ir") as parse:
            ranked = autotuner.rank_specializations_analytical("source", candidates, [{"N": 32}], ["m1_mini_8c"])
        winner = next(iter(ranked.values()))
        self.assertIsNone(winner["best"])
        self.assertTrue(winner["rejected"])
        parse.assert_not_called()


class ExportSafetyTests(unittest.TestCase):
    def test_exact_chip_specializations_preserve_full_identity(self):
        specs = {
            "m1_mini_8c": {"label": "quoted \"variant\"", "threads": [32], "grid": ["ceil_div(N,32)"],
                           "constants": [{"index": 3, "name": "FAST", "type": "bool", "value": True}],
                           "defines": {"FAST_PATH": False}},
            "m1_ultra_64c": {"label": "other", "threads": [64], "grid": ["ceil_div(N,64)"],
                             "constants": [], "defines": {}},
        }
        exported = diff_tester.emit_multi_silicon_dispatch_table("copy_values", specs)
        namespace = {}
        exec(compile(exported["python"], "<dispatch>", "exec"), namespace)
        table = namespace["DISPATCH_TABLE_COPY_VALUES"]
        self.assertEqual(table["m1_mini_8c"]["constants"], specs["m1_mini_8c"]["constants"])
        self.assertIs(table["m1_mini_8c"]["defines"]["FAST_PATH"], False)
        self.assertEqual(table["m1_ultra_64c"]["threads"], [64])
        self.assertEqual(table["m1_mini_8c"]["grid"], ["ceil_div(N,32)"])
        self.assertEqual(table["m1_mini_8c"]["function_name"], "copy_values")
        self.assertEqual(table["m1_ultra_64c"]["constants"], [])

    @unittest.skipUnless(shutil.which("zig"), "Zig compiler unavailable")
    def test_generated_zig_selects_exact_chip_and_parses_specialization(self):
        specs = {
            "m1_mini_8c": {"label": "quote \" and unicode λ", "threads": [32], "grid": ["ceil_div(N,32)"],
                           "constants": [{"index": 3, "type": "bool", "value": True}],
                           "defines": {"FAST_PATH": False}},
            "m1_ultra_64c": {"label": "ultra", "threads": [64], "grid": [2],
                             "constants": [], "defines": {}},
        }
        generated = diff_tester.emit_multi_silicon_dispatch_table("copy_values", specs)["zig"]
        assertions = r'''
test "exact chip specialization identity" {
    try std.testing.expect(selectSpecialization("unknown") == null);
    const mini = try std.json.parseFromSlice(std.json.Value, std.testing.allocator,
        selectSpecialization("m1_mini_8c").?, .{});
    defer mini.deinit();
    const ultra = try std.json.parseFromSlice(std.json.Value, std.testing.allocator,
        selectSpecialization("m1_ultra_64c").?, .{});
    defer ultra.deinit();
    try std.testing.expectEqual(@as(i64, 32), mini.value.object.get("threads").?.array.items[0].integer);
    try std.testing.expectEqual(@as(i64, 64), ultra.value.object.get("threads").?.array.items[0].integer);
    try std.testing.expect(mini.value.object.get("constants").?.array.items[0].object.get("value").?.bool);
    try std.testing.expect(!mini.value.object.get("defines").?.object.get("FAST_PATH").?.bool);
    try std.testing.expectEqual(@as(usize, 0), ultra.value.object.get("constants").?.array.items.len);
    try std.testing.expectEqualStrings("ceil_div(N,32)", mini.value.object.get("grid").?.array.items[0].string);
    try std.testing.expectEqualStrings("copy_values", mini.value.object.get("function_name").?.string);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dispatch.zig"
            source.write_text(generated + "\n" + assertions, encoding="utf-8")
            result = subprocess.run([shutil.which("zig"), "test", str(source),
                                     "--cache-dir", str(Path(directory) / "cache"),
                                     "--global-cache-dir", str(Path(directory) / "global")],
                                    capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unknown_chip_and_missing_dispatch_are_rejected(self):
        with self.assertRaises(ValueError):
            diff_tester.emit_multi_silicon_dispatch_table("copy_values", {"unknown": {"label": "bad", "threads": [32], "grid": [1]}})
        with self.assertRaises(ValueError):
            diff_tester.emit_multi_silicon_dispatch_table("copy_values", {"m1_mini_8c": {"label": "bad", "threads": [32]}})

    def test_tg_sram_occupancy_cliff_flagged_across_fixed_and_dynamic_caching_chips(self):
        from metal_xray import air_analyzer, cost_model

        bloated = air_analyzer.AIRKernelProfile(
            function_name="fused_fold",
            compile_backend="local_xcrun_air",
            metal_std="metal3.1",
            static_tg_bytes=24064,
            pso_static_tg_bytes=24064,
            pso_max_threads_per_tg=1024,
            tg_arrays=[
                {"name": "partial", "bytes": 512},
                {"name": "prepared", "bytes": 15360},
                {"name": "tgm", "bytes": 8192},
            ],
            est_live_regs_32b=36,
            available=True,
            eligible_for_ranking=True,
            evidence_kind="compiler_ir",
        )
        aliased = air_analyzer.AIRKernelProfile(
            function_name="fused_fold",
            compile_backend="local_xcrun_air",
            metal_std="metal3.1",
            static_tg_bytes=8192,
            pso_static_tg_bytes=8192,
            pso_max_threads_per_tg=1024,
            tg_arrays=[{"name": "fz_tg_slab", "bytes": 8192}],
            est_live_regs_32b=36,
            available=True,
            eligible_for_ranking=True,
            evidence_kind="compiler_ir",
        )
        dispatch = {"threads": [128, 1, 1], "grid": [384, 1, 1]}
        workloads = [{"M": 1, "N": 1024, "K": 2048}]
        for chip in ("m2_max_38c", "m5_max_40c"):
            est_bloated = cost_model.evaluate_kernel_cost(bloated, dispatch, workloads, chip, family="moe")
            est_aliased = cost_model.evaluate_kernel_cost(aliased, dispatch, workloads, chip, family="moe")
            self.assertTrue(
                any("TG_SRAM_OCCUPANCY_CLIFF(24064B_caps_core_to_1x128=128t,tg_arrays=3_check_branch_aliasing)" in f
                    for f in est_bloated.bottleneck_flags),
                (chip, est_bloated.bottleneck_flags),
            )
            self.assertFalse(
                any("TG_SRAM_OCCUPANCY_CLIFF" in f for f in est_aliased.bottleneck_flags),
                (chip, est_aliased.bottleneck_flags),
            )
            self.assertLess(
                est_bloated.workload_costs[0].occupancy_factor,
                est_aliased.workload_costs[0].occupancy_factor,
            )


if __name__ == "__main__":
    unittest.main()
