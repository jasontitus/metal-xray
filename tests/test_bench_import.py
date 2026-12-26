from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from cpu_xray.bench_import import compare_results, load_results, render_comparison


class ImportBenchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name, payload):
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
        return path

    def test_hyperfine(self):
        path = self.write("h.json", {"results": [{"command": "./tool a", "mean": 0.011, "median": 0.010,
                                                  "times": [0.010, 0.011, 0.009]}]})
        entry = load_results(path)["./tool a"]
        self.assertEqual(entry["source"], "hyperfine")
        self.assertAlmostEqual(entry["point_ns"], 1e7)
        self.assertEqual(len(entry["samples_ns"]), 3)

    def test_google_benchmark_skips_aggregates_and_normalizes_units(self):
        path = self.write("g.json", {"context": {}, "benchmarks": [
            {"name": "BM_x", "run_name": "BM_x", "run_type": "iteration", "cpu_time": 2.0, "real_time": 2.1,
             "time_unit": "us"},
            {"name": "BM_x", "run_name": "BM_x", "run_type": "iteration", "cpu_time": 4.0, "time_unit": "us"},
            {"name": "BM_x_mean", "run_name": "BM_x", "run_type": "aggregate", "cpu_time": 3.0, "time_unit": "us"}]})
        entry = load_results(path)["BM_x"]
        self.assertEqual(entry["samples_ns"], [2000.0, 4000.0])
        self.assertEqual(entry["point_ns"], 3000.0)

    def test_google_benchmark_uses_the_time_the_benchmark_asked_for(self):
        path = self.write("g.json", {"context": {}, "benchmarks": [
            {"name": name, "run_name": name, "run_type": "iteration", "cpu_time": 1.0, "real_time": 50.0}
            for name in ("BM_x", "BM_x/8/real_time", "BM_x/manual_time/threads:4", "BM_real_time_clock")]})
        results = load_results(path)
        self.assertEqual({name: entry["point_ns"] for name, entry in results.items()},
                         {"BM_x": 1.0, "BM_x/8/real_time": 50.0, "BM_x/manual_time/threads:4": 50.0,
                          "BM_real_time_clock": 1.0})
        self.assertIn("real_time", results["BM_x/8/real_time"]["statistic"])
        self.assertIn("cpu_time", results["BM_x"]["statistic"])

    def test_pytest_benchmark(self):
        path = self.write("p.json", {"machine_info": {}, "benchmarks": [
            {"name": "test_a", "fullname": "t.py::test_a", "stats": {"median": 1e-6, "data": [1e-6, 2e-6]}}]})
        self.assertEqual(load_results(path)["t.py::test_a"]["samples_ns"], [1000.0, 2000.0])

    def test_criterion_directory(self):
        self.write("crit/group/bench/new/estimates.json",
                   {"mean": {"point_estimate": 10.0, "confidence_interval": {"lower_bound": 9, "upper_bound": 11}},
                    "median": {"point_estimate": 9.5}})
        self.write("crit/group/bench/new/sample.json", {"iters": [10, 20], "times": [100.0, 180.0]})
        results = load_results(self.tmp / "crit")
        entry = results["group/bench"]
        self.assertEqual(entry["point_ns"], 9.5)
        self.assertEqual(entry["samples_ns"], [10.0, 9.0])

    def test_criterion_benchmark_loaded_directly_keeps_its_name(self):
        for baseline in ("new", "main"):
            self.write(f"crit/my_bench/{baseline}/estimates.json",
                       {"mean": {"point_estimate": 10.0}, "median": {"point_estimate": 9.5}})
        bench = self.tmp / "crit" / "my_bench"
        for path in (bench, bench / "new" / "estimates.json", bench / "main" / "estimates.json"):
            with self.subTest(path=path):
                self.assertEqual(list(load_results(path)), ["my_bench"])
        estimates = {"mean": {"point_estimate": 10.0}, "median": {"point_estimate": 9.5}}
        before, after = (load_results(self.write(name, estimates)) for name in ("a/x/before.json", "b/x/after.json"))
        self.assertEqual(len(compare_results(before, after)["rows"]), 1)  # renamed copies stay comparable

    def test_go_bench_text(self):
        text = ("goos: linux\nBenchmarkParse-8   \t 1000\t 1200 ns/op\t 64 B/op\t 2 allocs/op\n"
                "BenchmarkParse-8   \t 1000\t 1000 ns/op\nPASS\n")
        entry = load_results(self.write("go.txt", text))["BenchmarkParse"]
        self.assertEqual(entry["samples_ns"], [1200.0, 1000.0])

    def test_go_bench_keeps_different_configurations_apart(self):
        for names in (("BenchmarkX/size-1024", "BenchmarkX/size-2048"),              # GOMAXPROCS=1
                      ("BenchmarkX/size-1024", "BenchmarkY")):
            with self.subTest(names=names):
                text = "".join(f"{name} \t 1000\t {i + 1} ns/op\n" for i, name in enumerate(names))
                results = load_results(self.write("go.txt", text * 2))
                self.assertEqual({name: entry["samples_ns"] for name, entry in results.items()},
                                 {name: [i + 1.0] * 2 for i, name in enumerate(names)})
        per_cpu = load_results(self.write("cpu.txt", "BenchmarkP 10 100 ns/op\nBenchmarkP-8 10 20 ns/op\n" * 3))
        self.assertEqual({name: entry["samples_ns"] for name, entry in per_cpu.items()},
                         {"BenchmarkP-1": [100.0] * 3, "BenchmarkP-8": [20.0] * 3})  # -cpu 1,8
        # One capture on a single setting has the plain name; it is not the GOMAXPROCS=1 row of the other.
        plain = load_results(self.write("plain.txt", "BenchmarkP-8 10 20 ns/op\n" * 3))
        self.assertEqual(compare_results(per_cpu, plain)["rows"], [])
        text = "BenchmarkX/size-1024-8 10 1 ns/op\nBenchmarkX/size-2048-8 10 2 ns/op\n"
        self.assertEqual(set(load_results(self.write("go.txt", text))), {"BenchmarkX/size-1024", "BenchmarkX/size-2048"})

    def test_unrecognized(self):
        with self.assertRaises(ValueError):
            load_results(self.write("x.json", {"foo": 1}))

    def test_compare_verdicts(self):
        base = {"a": {"point_ns": 100.0, "samples_ns": [99.0, 100.0, 101.0, 100.0]},
                "b": {"point_ns": 100.0, "samples_ns": [100.0]},
                "c": {"point_ns": 100.0, "samples_ns": [99.0, 100.0, 101.0, 100.0]},
                "gone": {"point_ns": 1.0, "samples_ns": []}}
        cand = {"a": {"point_ns": 80.0, "samples_ns": [79.0, 80.0, 81.0, 80.0]},
                "b": {"point_ns": 50.0, "samples_ns": [50.0]},
                "c": {"point_ns": 120.0, "samples_ns": [119.0, 120.0, 121.0, 120.0]}}
        result = compare_results(base, cand)
        verdicts = {row["name"]: row["verdict"] for row in result["rows"]}
        self.assertEqual(verdicts, {"a": "FASTER", "b": "NO_INTERVAL", "c": "SLOWER"})
        self.assertEqual(result["only_in_baseline"], ["gone"])
        self.assertIn("Diagnostic", render_comparison(result))


if __name__ == "__main__":
    unittest.main()
