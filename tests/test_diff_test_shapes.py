"""What `diff-test` and `optimize` say about the shapes that really ran (stand-in for the native runner)."""
import unittest
from unittest.mock import patch

from metal_xray import diff_tester


SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void copy_values(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                        uint tid [[thread_position_in_grid]]) { dst[tid] = src[tid]; }
"""
DISPATCH = {"threads": [32], "grid": ["ceil_div(N, 32)"]}


def passing_probe(payload, hosts):
    return {"ok": True, "results": [{"ok": True, "parity_ok": True} for _ in payload["candidates"]]}, hosts[0]


class TailCoverageTests(unittest.TestCase):
    def fuzz(self, workload, **options):
        with patch.object(diff_tester, "_execute_probe_any_worker", side_effect=passing_probe):
            return diff_tester.run_differential_micro_fuzz(
                SOURCE, DISPATCH, [{"label": "candidate", "code": SOURCE, "dispatch": DISPATCH}],
                function_name="copy_values", sample_workload=workload, preferred_hosts=("local",),
                output_elements="N", buffer_elements={0: "N"}, **options)

    def test_untested_tails_are_reported(self):
        coupled = {"N": 128, "group_size": 32}
        for workload, options in (
            (coupled, {"dims": ["N"]}),
            (coupled, {"dims": ["N"], "representative_cases": [coupled]}),
            (coupled, {"representative_cases": [{**coupled, "N": 256}]}),   # another aligned shape is no tail
            ({"N": 128, "flag": 0}, {"representative_cases": [{"N": 128, "flag": 1}]}),
            ({"N": 128}, {}),
        ):
            with self.subTest(workload=workload, options=options):
                verdict = self.fuzz(workload, **options)
                self.assertTrue(verdict.parity_passed)
                self.assertFalse(verdict.odd_ok)
                self.assertEqual(verdict.odd_shape, {})
                self.assertIn("Ragged tails were NOT tested", verdict.diagnostic_summary)
                for speedup in (None, 2.0):
                    text = diff_tester.format_diff_test_llm_feedback(verdict, measured_speedup=speedup)
                    self.assertIn("tail handling is untested", text)
                    self.assertNotIn("odd-tail, and guard", text)
        self.assertIn("stride, group or block", self.fuzz(coupled, dims=["N"]).diagnostic_summary)

    def test_tails_that_ran_are_reported(self):
        for workload, options, shape in (
            ({"N": 128}, {"dims": ["N"]}, {"N": 33}),
            ({"N": 128, "group_size": 32}, {"representative_cases": [{"N": 37, "group_size": 32}]},
             {"N": 37, "group_size": 32}),
        ):
            with self.subTest(workload=workload):
                verdict = self.fuzz(workload, **options)
                self.assertTrue(verdict.odd_ok)
                self.assertEqual(verdict.odd_shape, shape)
                self.assertNotIn("NOT tested", verdict.diagnostic_summary)
                self.assertIn("odd-tail, and guard", diff_tester.format_diff_test_llm_feedback(verdict))


if __name__ == "__main__":
    unittest.main()
