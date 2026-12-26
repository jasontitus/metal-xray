"""`metal-xray optimize` with its real harness; only the model, the native runner and the AIR compiler are stand-ins."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import cli, diff_tester, llm_optimizer, measurement


def kernel(body, name="my_kernel"):
    return f"""#include <metal_stdlib>
using namespace metal;
kernel void {name}(device const float* a [[buffer(0)]], device const float* s [[buffer(1)]],
                      device float* out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {{
    {body}
}}
"""


BASELINE = kernel("out[tid] = a[tid] * s[0];")
FASTER = kernel("float scale = s[0]; out[tid] = scale * a[tid];")
WORK = {"work": {"fixed": True, "operations": "M*N"}, "execution": {"idempotent": True, "reset": "before_sample"}}


def native_sweep(payload, host):
    """Raw native result of a controlled comparison in which FASTER takes half the time."""
    times = [5.0 if "float scale" in candidate["source"] else 10.0 for candidate in payload["candidates"]]
    ordered, samples = [], [[], []]
    for number in range(payload["abba_rounds"]):
        for position, index in enumerate((0, 1, 1, 0) if number % 2 == 0 else (1, 0, 0, 1)):
            ordered.append({"phase": "measurement", "ok": True, "gpu_us": times[index], "round": number,
                            "position": position, "candidate_index": index})
            samples[index].append(times[index])
    return {
        "ok": True, "ordered_samples": ordered,
        "provenance": {"runner_sha256": "a" * 64, "runner_source_sha256": "b" * 64, "compiler": "c", "sdk": "s"},
        "device": {"name": "stand-in", "registry_id": 1, "low_power_mode": False,
                   "thermal_state_before": "nominal", "thermal_state_after": "nominal"},
        "results": [{"ok": True, "timing_ok": True, "parity_ok": True, "samples_us": row,
                     "total_checked_elems": payload["check_elements"]} for row in samples],
    }


class OptimizeRequestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "baseline.metal").write_text(BASELINE, encoding="utf-8")
        self.replies = [f"```metal\n{FASTER}\n```"]
        self.chats = []
        self.shapes = []
        self.sweep = native_sweep

    def chat(self, messages, **options):
        self.chats.append(messages)
        reply = self.replies[min(len(self.chats), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def probe(self, payload, hosts):
        self.shapes.append(payload["check_elements"])
        return {"ok": True, "results": [{"ok": True, "parity_ok": True} for _ in payload["candidates"]]}, hosts[0]

    def run_cli(self, *arguments):
        """Exit code, report and stderr of one real CLI call."""
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(llm_optimizer, "query_chat_completion", self.chat), \
             patch.object(llm_optimizer, "compile_msl_to_air", return_value=(None, "none", "xcrun not found")), \
             patch.object(diff_tester, "_execute_probe_any_worker", side_effect=self.probe), \
             patch.object(measurement, "_execute", side_effect=self.sweep), \
             contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = cli.main(["optimize", str(self.root / "baseline.metal"), *arguments])
        return code, json.loads(output.getvalue() or "null"), errors.getvalue()

    def optimize(self, *extra, workload=None, work=WORK, output="M*N", buffers=None):
        arguments = ["--function", "my_kernel", "--model", "m", "--api-base", "http://127.0.0.1:1/v1", "--k", "1",
                     "--chip", "m2_max_38c", "--hosts", "local", "--output-elements", output,
                     "--workload", json.dumps(workload or {"M": 64, "N": 128}),
                     "--buffer-elements", json.dumps(buffers or {"0": "M*N", "1": "N"})]
        if work is not None:
            arguments += ["--work", json.dumps(work)]
        return self.run_cli(*arguments, *extra)

    def test_untimeable_request_is_refused_before_any_model_call(self):
        for work, message in (
            (None, "--work"),
            ({"work": {"operations": "M*N"}, "execution": WORK["execution"]}, "fixed:true"),
            ({"work": WORK["work"], "execution": {}}, "idempotent"),
            ({"work": {"fixed": True, "operations": "M*Q"}, "execution": WORK["execution"]}, "Q"),
        ):
            with self.subTest(work=work):
                code, report, errors = self.optimize("--dims", "M,N", work=work)
                self.assertEqual((code, report, self.chats, self.shapes), (2, None, [], []))
                self.assertIn(message, errors)
        code, _, errors = self.optimize("--dims", "M,N", buffers={"0": "M*N"})
        self.assertEqual((code, self.chats), (2, []))
        self.assertIn("buffer_elements", errors)

    def test_valid_request_finds_the_faster_kernel(self):
        code, report, errors = self.optimize("--dims", "M,N")
        self.assertEqual((code, errors), (0, ""))
        self.assertAlmostEqual(report["best_winner"]["speedup_x"], 2.0)

    def test_refused_timing_is_named_and_not_called_slow(self):
        self.sweep = lambda payload, host: {"ok": False, "error": "GPU is busy"}
        code, report, _ = self.optimize("--dims", "M,N", "--turns", "1")
        self.assertEqual(code, 2)
        rollout = report["turns"][0]["rollouts"][0]
        self.assertIsNone(rollout["speedup_x"])
        self.assertIn("GPU is busy", rollout["diagnostic_summary"])
        self.assertIn("NOT_PROVEN_FASTER", rollout["feedback"])
        self.assertNotIn("SLOW", rollout["feedback"])


if __name__ == "__main__":
    unittest.main()
