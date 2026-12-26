"""Sampling windows and whole-workload leverage must remain honest."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from cpu_xray import cli
from cpu_xray.hotspot import discover_hotspots_live, parse_macos_sample_output


SAMPLE = """
Call graph:
    100 start (in dyld) + 0
      100 caller (in bench) + 0
        90 memcpy (in libsystem_c.dylib) + 0
        10 compute (in bench) + 0
Total number in stack:
"""


class TestSampling(unittest.TestCase):
    def test_hidden_system_work_does_not_inflate_amdahl(self):
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            hidden = parse_macos_sample_output(SAMPLE)
            shown = parse_macos_sample_output(SAMPLE, include_system=True)
        for report in (hidden, shown):
            self.assertEqual(report.total_weight, 100)
            compute = next(h for h in report.hotspots if h.symbol == "compute")
            self.assertEqual(compute.exclusive_pct, 10)
            self.assertEqual(compute.amdahl_speedup_if_2_0x, 1.053)
        self.assertNotIn("memcpy", [h.symbol for h in hidden.hotspots])

    def test_library_attribution_conserves_nested_samples_and_call_site(self):
        tree = SAMPLE.replace("caller (in bench) + 0", "caller (in bench) + 4 bench.c:17").replace(
            "        10 compute", "          70 copy (in libsystem_platform.dylib) + 0\n        10 compute")
        report = parse_macos_sample_output(tree, attribute_library=True)
        caller, compute = report.hotspots
        self.assertEqual(caller.symbol, "caller")
        self.assertEqual(caller.source_location, "bench.c:17")
        self.assertEqual(caller.exclusive_pct, 90)
        self.assertEqual(caller.inclusive_pct, 100)
        self.assertEqual(caller.amdahl_speedup_if_2_0x, 1.818)
        self.assertEqual(compute.top_caller, "caller")
        self.assertEqual(sum(h.exclusive_weight for h in report.hotspots), report.total_weight)
        self.assertEqual(caller.inlined_library_helpers, [
            {"function": "copy", "exclusive_pct": 70}, {"function": "memcpy", "exclusive_pct": 20}])
        shown = parse_macos_sample_output(tree, attribute_library=True, include_system=True)
        self.assertEqual(sum(h.exclusive_weight for h in shown.hotspots), report.total_weight)
        self.assertEqual(shown.hotspots[0].symbol, "copy")
        blocked = parse_macos_sample_output(tree.replace("copy", "wait"), attribute_library=True)
        self.assertIsNone(blocked.hotspots[0].amdahl_max_ceiling)

    def merged_leaf(self, addresses, chains):
        """Rows for `sample` output with one 80-sample leaf line, with a stand-in for atos."""
        tree = f"""
Load Address:    0x100000000
Call graph:
    100 main (in bench) + 4  [0x100000004]  bench.c:90
      80 outer (in bench) + 8,12  [{addresses}]  bench.c:7
      20 other (in bench) + 4  [0x100000300]  bench.c:50
Total number in stack:
"""
        with TemporaryDirectory() as d:
            binary, atos = Path(d) / "bench", Path(d) / "atos"
            binary.write_bytes(b"")
            cases = "".join(f"{address}) printf '%s\\n' {' '.join(repr(line) for line in chain)};;\n"
                            for address, chain in chains.items())
            atos.write_text(f'#!/bin/sh\nfor last; do :; done\ncase "$last" in\n{cases}*) exit 1;;\nesac\n')
            atos.chmod(0o755)
            with patch("cpu_xray.hotspot._ATOS", str(atos)):
                report = parse_macos_sample_output(tree, binary_path=binary)
        return {h.symbol: h for h in report.hotspots}

    helper = ["helper (in bench) (bench.c:7)", "outer (in bench) (bench.c:31)"]
    tail = ["tail (in bench) (bench.c:9)", "outer (in bench) (bench.c:33)"]

    def test_merged_addresses_are_not_credited_to_one_inlined_helper(self):
        chains = {"0x100000008": self.helper, "0x10000000c": self.tail}
        for addresses, probable in (("0x100000008,0x10000000c", 0), ("0x100000008,0x10000000c,...", 80),
                                    ("0x100000008,0x10000000c,0x1000000ff", 80)):
            with self.subTest(addresses=addresses):
                rows = self.merged_leaf(addresses, chains)
                self.assertNotIn("helper", rows)
                self.assertEqual(rows["outer"].exclusive_pct, 80)
                self.assertEqual(rows["outer"].source_location, "bench.c:31")
                self.assertEqual(rows["outer"].probable_pct, probable)

    def test_unknown_addresses_beside_the_enclosing_function_are_marked(self):
        chains = {"0x100000008": ["outer (in bench) (bench.c:31)"], "0x10000000c": ["outer (in bench) (bench.c:31)"]}
        for addresses, probable in (("0x100000008,0x10000000c", 0), ("0x100000008,0x10000000c,...", 80),
                                    ("0x100000008,0x1000000ff", 80)):
            with self.subTest(addresses=addresses):
                row = self.merged_leaf(addresses, chains)["outer"]
                self.assertEqual((row.exclusive_pct, row.probable_pct), (80, probable))

    def test_helper_with_unknown_addresses_is_named_as_probable(self):
        chains = {"0x100000008": self.helper}
        for addresses in ("0x100000008,...", "0x100000008,0x1000000ff", "0x1000000ff,0x100000008"):
            with self.subTest(addresses=addresses):
                rows = self.merged_leaf(addresses, chains)
                self.assertNotIn("outer", rows)
                self.assertEqual((rows["helper"].exclusive_pct, rows["helper"].probable_pct), (80, 80))
                self.assertEqual(rows["helper"].top_caller, "outer")
                self.assertEqual(rows["other"].probable_pct, 0)

    def test_code_inlined_into_the_helper_belongs_to_it(self):
        nested = ["rotate (in bench) (bits.h:3)", *self.helper]
        rows = self.merged_leaf("0x100000008,0x10000000c", {"0x100000008": nested, "0x10000000c": self.helper})
        self.assertEqual((rows["helper"].exclusive_pct, rows["helper"].probable_pct), (80, 0))
        self.assertEqual((rows["helper"].top_caller, rows["helper"].source_location), ("outer", "bench.c:7"))

    def test_helper_inlined_in_several_places_keeps_its_name(self):
        via_step = [self.helper[0], "step (in bench) (bench.c:20)", self.helper[1]]
        for chains in ((self.helper, via_step), (via_step, self.helper)):
            with self.subTest(chains=chains):
                rows = self.merged_leaf("0x100000008,0x10000000c", dict(zip(("0x100000008", "0x10000000c"), chains)))
                self.assertEqual((rows["helper"].exclusive_pct, rows["helper"].probable_pct), (80, 0))
                self.assertEqual(rows["helper"].top_caller, "outer")

    def test_innermost_helper_of_all_addresses_gets_the_name(self):
        def chain(*names):
            return [f"{name} (in bench) (bench.c:{line})" for line, name in enumerate((*names, "outer"), 1)]

        for name, first, second in (
                ("deeper in one place", chain("x", "h", "s1"), chain("h", "s2")),
                ("deeper in the other", chain("h", "s2"), chain("x", "h", "s1")),
                ("in one middle function", chain("h", "s1", "m"), chain("h", "s2", "m"))):
            with self.subTest(name):
                rows = self.merged_leaf("0x100000008,0x10000000c", {"0x100000008": first, "0x10000000c": second})
                self.assertEqual(set(rows), {"h", "other"})
                self.assertEqual((rows["h"].exclusive_pct, rows["h"].probable_pct, rows["h"].top_caller), (80, 0, "outer"))

    def test_answer_of_atos_that_is_not_text_does_not_stop_the_report(self):
        with TemporaryDirectory() as d:
            binary, atos = Path(d) / "bench", Path(d) / "atos"
            binary.write_bytes(b"")
            atos.write_text("#!/bin/sh\nprintf 'h\\377 (in bench) (bench.c:7)\\nouter (in bench) (bench.c:31)\\n'\n")
            atos.chmod(0o755)
            with patch("cpu_xray.hotspot._ATOS", str(atos)):
                report = parse_macos_sample_output("""
Load Address:    0x100000000
Call graph:
    100 outer (in bench) + 8  [0x100000008]  bench.c:7
Total number in stack:
""", binary_path=binary)
        self.assertEqual([(h.symbol, h.exclusive_pct) for h in report.hotspots], [("h\ufffd", 100)])

    def test_leaf_inside_one_inlined_helper_is_still_named_after_it(self):
        same = ["helper (in bench) (bench.c:8)", "outer (in bench) (bench.c:32)"]
        chains = {"0x100000008": self.helper, "0x10000000c": same}
        for addresses in ("0x100000008", "0x100000008,0x10000000c"):
            with self.subTest(addresses=addresses):
                row = self.merged_leaf(addresses, chains)["helper"]
                self.assertEqual((row.exclusive_pct, row.source_location, row.top_caller), (80, "bench.c:7", "outer"))
                self.assertEqual(row.probable_pct, 0)

    def test_macos_stdin_reopened_for_profile_and_sample(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "input"
            path.write_bytes(b"frozen input")
            def launch(*args, **kwargs):
                self.assertEqual(kwargs["stdin"].read(), b"frozen input")
                return Mock(pid=123, poll=Mock(return_value=None))
            with patch("cpu_xray.hotspot.platform.system", return_value="Darwin"), \
                 patch("cpu_xray.hotspot.exec_with_counters", return_value=SimpleNamespace(
                     exit_code=0, wall_ms=3000)) as probe, \
                 patch("cpu_xray.hotspot.shutil.which", return_value=str(path)), \
                 patch("cpu_xray.hotspot.subprocess.Popen", side_effect=launch), \
                 patch("cpu_xray.hotspot.subprocess.run", return_value=SimpleNamespace(
                     returncode=0, stdout=SAMPLE)):
                report = discover_hotspots_live(["bench"], stdin_path=path, attribute_library=True)
            self.assertEqual(probe.call_args.kwargs["stdin_path"], path)
            self.assertEqual(report.hotspots[0].symbol, "caller")

    def test_wrapper_leverage_uses_own_work_not_callee_work(self):
        sample = SAMPLE.replace("90 memcpy", "85 memcpy")
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            report = parse_macos_sample_output(sample)
        caller = next(h for h in report.hotspots if h.symbol == "caller")
        self.assertEqual(caller.exclusive_pct, 5)
        self.assertEqual(caller.inclusive_pct, 100)
        self.assertEqual(caller.amdahl_speedup_if_2_0x, 1.026)

    def test_all_system_samples_still_have_a_denominator(self):
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            report = parse_macos_sample_output("Call graph:\n    90 memcpy (in libsystem_c.dylib) + 0\nTotal number in stack:\n")
        self.assertEqual(report.total_weight, 90)
        self.assertEqual(report.hotspots, [])

    def test_blocked_and_multiple_threads_have_no_cpu_amdahl(self):
        samples = [
            SAMPLE.replace("memcpy", "__psynch_cvwait"),
            SAMPLE.replace("Total number in stack:", "    100 worker (in bench) + 0\nTotal number in stack:"),
        ]
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            for sample in samples:
                report = parse_macos_sample_output(sample)
                self.assertTrue(report.hotspots)
                self.assertTrue(all(h.amdahl_speedup_if_2_0x is None for h in report.hotspots))
                self.assertTrue(any("AMDAHL_UNAVAILABLE" in warning for warning in report.warnings))

    def inline_report(self, sample, frames):
        """Parse with an `atos -i` stand-in: frames maps an address to its lines, innermost first."""
        self.lookups = []

        def atos(argv, **kwargs):
            addresses = argv[argv.index("-l") + 2:]
            self.lookups.append(addresses)
            text = "\n\n".join("\n".join(frames.get(a, [a])) for a in addresses)
            return SimpleNamespace(returncode=0, stdout=text, stderr="")
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}), \
                patch("cpu_xray.hotspot.Path.is_file", return_value=True), \
                patch("cpu_xray.hotspot.subprocess.run", side_effect=atos):
            return parse_macos_sample_output("Load Address:  0x100000000\n" + sample, binary_path="/x/bench", top_k=30)

    def test_inline_names_are_looked_up_for_the_hottest_addresses(self):
        # The hottest function has the highest address.
        rows = [(f"f{i}", f"0x10000{i:04x}", 10 * (i + 1)) for i in range(12)]
        total = sum(count for _, _, count in rows)
        sample = f"Call graph:\n    {total} main  (in bench) + 4  [0x100000004]\n" + "".join(
            f"      {count} {name}  (in bench) + 8  [{addr}]\n" for name, addr, count in rows) + "Total number in stack:\n"
        with patch("cpu_xray.hotspot._MAX_INLINE_LOOKUPS", 8):
            report = self.inline_report(sample, {
                addr: [f"{name}_inlined (in bench) (a.c:{i + 1})", f"{name} (in bench) (a.c:99)"]
                for i, (name, addr, _) in enumerate(rows)})
        inlined = {h.symbol for h in report.hotspots if h.symbol.endswith("_inlined")}
        self.assertEqual(inlined, {f"f{i}_inlined" for i in range(4, 12)})
        warning, = [w for w in report.warnings if w.startswith("INLINE_NAMES_PARTIAL")]
        self.assertIn("12.8% of the samples in bench, at 4 colder", warning)  # (10+20+30+40) / 780
        few = self.inline_report(SAMPLE.replace("compute (in bench) + 0", "compute  (in bench) + 0  [0x100000010]"), {})
        self.assertFalse([w for w in few.warnings if w.startswith("INLINE_NAMES_PARTIAL")])

    def test_inlined_loop_still_counts_for_the_function_around_it(self):
        sample = """
Call graph:
    100 main  (in bench) + 4  [0x100000004]
      60 encode  (in bench) + 20  [0x100000010]  enc.c:50
      40 encode  (in bench) + 48  [0x100000020]  enc.c:60
Total number in stack:
"""
        report = self.inline_report(sample, {
            "0x100000010": ["hash (in bench) (hash.h:7)", "encode (in bench) (enc.c:50)"],
            "0x100000020": ["encode (in bench) (enc.c:60)"]})
        self.assertEqual({h.symbol: (h.exclusive_pct, h.inclusive_pct) for h in report.hotspots},
                         {"hash": (60.0, 60.0), "encode": (40.0, 100.0)})

    # The next graph is made up: runs on a real Mac had no line with both samples of its own and callees.
    def test_inlined_function_does_not_take_over_the_callees(self):
        sample = """
Call graph:
    100 main  (in bench) + 4  [0x100000004]
      100 encode  (in bench) + 8  [0x100000010]  enc.c:50
        70 write_block  (in bench) + 0  [0x100000020]  enc.c:80
Total number in stack:
"""
        report = self.inline_report(sample, {
            "0x100000010": ["hash (in bench) (hash.h:7)", "encode (in bench) (enc.c:51)", "main (in bench) (enc.c:9)"],
            "0x100000020": ["write_block (in bench) (enc.c:81)"]})
        rows = {h.symbol: h for h in report.hotspots}
        self.assertEqual({name: (h.exclusive_pct, h.inclusive_pct, h.top_caller) for name, h in rows.items()},
                         {"write_block": (70.0, 70.0, "encode"), "hash": (30.0, 30.0, "encode")})
        self.assertEqual((rows["hash"].source_location, rows["write_block"].source_location), ("hash.h:7", "enc.c:81"))

    def test_call_graph_of_a_real_sample_run(self):
        # Copied from a run of tests/test_macos_tools.py on macOS 15.8.3; only the thread number and the name of the
        # program are changed. That run did not ask atos about 0x100138720, so its answer is not known.
        sample = """
Call graph:
    714 Thread_1   DispatchQueue_1: com.apple.main-thread  (serial)
      714 start  (in dyld) + 6076  [0x187dbab98]
        147 main  (in bench) + 168  [0x100138550]  mixed.c:89
        + 74 encode_outer  (in bench) + 20  [0x10013861c]  mixed.c:35
        + 73 encode_outer  (in bench) + 32  [0x100138628]  mixed.c:36
        +   73 write_outline  (in bench) + 16  [0x10013875c]  mixed.c:31
        141 main  (in bench) + 184  [0x100138560]  mixed.c:90
        + 72 pair_outer  (in bench) + 32  [0x100138660]  mixed.c:48
        + 69 pair_outer  (in bench) + 24  [0x100138658]  mixed.c:47
        140 main  (in bench) + 200  [0x100138570]  mixed.c:91
        + 140 line_outer  (in bench) + 24,36  [0x100138694,0x1001386a0]  mixed.c:59
        139 main  (in bench) + 216  [0x100138580]  mixed.c:92
        + 70 beside_outer  (in bench) + 36  [0x1001386dc]  mixed.c:70
        + ! 70 beside_call  (in bench) + 16  [0x100138780]  mixed.c:66
        + 69 beside_outer  (in bench) + 20  [0x1001386cc]  mixed.c:70
        79 main  (in bench) + 232  [0x100138590]  mixed.c:93
        + 79 hash_outer  (in bench) + 44,48,...  [0x10013871c,0x100138720,...]  mixed.c:82
        68 main  (in bench) + 152  [0x100138540]  mixed.c:88
          68 scan_outer  (in bench) + 16  [0x1001385f0]  mixed.c:24
Total number in stack (recursive counted multiple, when >=5):
"""
        report = self.inline_report(sample, {
            "0x100138694": ["line_first (in bench) (mixed.c:51)", "line_outer (in bench) (mixed.c:59)"],
            "0x1001386a0": ["line_second (in bench) (mixed.c:55)", "line_outer (in bench) (mixed.c:59)"],
            "0x10013871c": ["hash_helper (in bench) (mixed.c:74)", "hash_outer (in bench) (mixed.c:82)"],
            "0x10013861c": ["encode_helper (in bench) (mixed.c:27)", "encode_outer (in bench) (mixed.c:35)"],
            "0x10013875c": ["write_outline (in bench) (mixed.c:31)"],
            "0x100138660": ["pair_second (in bench) (mixed.c:43)", "pair_outer (in bench) (mixed.c:48)"],
            "0x100138780": ["beside_call (in bench) (mixed.c:66)"],
            "0x100138658": ["pair_first (in bench) (mixed.c:39)", "pair_outer (in bench) (mixed.c:47)"],
            "0x1001386cc": ["beside_helper (in bench) (mixed.c:62)", "beside_outer (in bench) (mixed.c:70)"],
            "0x1001385f0": ["scan_helper (in bench) (mixed.c:20)", "scan_outer (in bench) (mixed.c:24)"]})
        self.assertEqual(
            {h.symbol: (h.exclusive_weight, h.probable_pct, h.top_caller) for h in report.hotspots},
            {"line_outer": (140, 0, "main"), "hash_helper": (79, 11.06, "hash_outer"),
             "encode_helper": (74, 0, "encode_outer"), "write_outline": (73, 0, "encode_outer"),
             "pair_second": (72, 0, "pair_outer"), "pair_first": (69, 0, "pair_outer"),
             "beside_call": (70, 0, "beside_outer"), "beside_helper": (69, 0, "beside_outer"),
             "scan_helper": (68, 0, "scan_outer")})
        warning, = [w for w in report.warnings if w.startswith("INLINE_NAMES_PROBABLE")]
        self.assertIn("hash_helper", warning)
        self.assertNotIn("encode_helper", warning)

        output = io.StringIO()
        with patch("cpu_xray.cli.discover_hotspots_live", return_value=report), redirect_stdout(output):
            self.assertEqual(cli.main(["discover", "--", "bench"]), 0)
        text = output.getvalue()
        self.assertIn("`hash_helper`<br>probable: up to 11.1% may belong to a function inlined there or around it", text)
        self.assertEqual(text.count("<br>probable"), 1)

    def test_merged_line_with_callees_keeps_them_and_moves_only_its_own_samples(self):
        sample = """
Call graph:
    100 encode  (in bench) + 8,12  [0x100000010,0x100000014]  enc.c:50
      70 write_block  (in bench) + 0  [0x100000020]  enc.c:80
Total number in stack:
"""
        for second, expected in (("hash", ("hash", 30.0, "encode")), ("copy", ("encode", 100.0, "(root)"))):
            with self.subTest(second=second):
                report = self.inline_report(sample, {
                    "0x100000010": ["hash (in bench) (hash.h:7)", "encode (in bench) (enc.c:51)"],
                    "0x100000014": [f"{second} (in bench) (hash.h:9)", "encode (in bench) (enc.c:52)"],
                    "0x100000020": ["write_block (in bench) (enc.c:81)"]})
                rows = {h.symbol: h for h in report.hotspots}
                self.assertEqual(rows.pop("write_block").top_caller, "encode")
                (name, row), = rows.items()
                self.assertEqual((name, row.inclusive_pct, row.top_caller), expected)
                self.assertEqual(row.exclusive_pct, 30.0)

    def test_unreadable_frames_are_reported(self):
        frame = "10 ???  (in bench)  load address 0x100000000 + 0x3f2c  [0x100003f2c]"
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            report = parse_macos_sample_output(SAMPLE.replace("10 compute (in bench) + 0", frame))
            clean = parse_macos_sample_output(SAMPLE.replace(
                "Call graph:\n", "Call graph:\n    100 Thread_1   DispatchQueue_1: com.apple.main-thread  (serial)\n"))
        warning, = [w for w in report.warnings if w.startswith("CALL_GRAPH_LINES_UNREAD(1)")]
        self.assertIn("load address", warning)
        self.assertFalse([w for w in clean.warnings if "UNREAD" in w])

    def _discover(self, *, exited=False, wall_ms=3000, warmup=0.5, sampler_exit=0):
        events = []
        child = Mock(pid=12345)
        child.poll.return_value = 0 if exited else None
        child.wait.return_value = 0
        counter = SimpleNamespace(exit_code=0, wall_ms=wall_ms)
        def sample(argv, **kwargs):
            events.append(("sample", argv))
            return SimpleNamespace(returncode=sampler_exit, stdout=SAMPLE, stderr="sample failed" if sampler_exit else "")
        with TemporaryDirectory() as d:
            sampler = Path(d) / "sample"
            sampler.touch()
            with patch("cpu_xray.hotspot.platform.system", return_value="Darwin"), \
                 patch("cpu_xray.hotspot.exec_with_counters", return_value=counter), \
                 patch("cpu_xray.hotspot.shutil.which", return_value=str(sampler)), \
                 patch("cpu_xray.hotspot.subprocess.Popen", return_value=child) as launch, \
                 patch("cpu_xray.hotspot.subprocess.run", side_effect=sample), \
                 patch("cpu_xray.hotspot.time.sleep", side_effect=lambda seconds: events.append(("sleep", seconds))), \
                 patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
                report = discover_hotspots_live(["/nonexistent/bench", "spin"], warmup_seconds=warmup)
            return report, events, launch.call_args.args[0]

    def test_sampling_delays_attachment_and_never_substitutes_a_shell(self):
        report, events, argv = self._discover(wall_ms=100)
        self.assertEqual(argv, ["/nonexistent/bench", "spin"])
        self.assertEqual(events[0], ("sleep", 0.51))
        self.assertEqual(events[1][0], "sample")
        self.assertEqual(events[1][1][1], "12345")
        self.assertTrue(any("SHORT_WORKLOAD" in w for w in report.warnings))
        self.assertTrue(any("INSUFFICIENT_SAMPLES" in w for w in report.warnings))
        self.assertTrue(any("COUNTER_SCOPE" in w for w in report.warnings))
        self.assertEqual(report.total_weight, 100)

    def test_early_exit_and_sampler_failure_are_not_silent_success(self):
        report, events, _ = self._discover(exited=True)
        self.assertEqual(report.mode, "counters_only")
        self.assertEqual(report.hotspots, [])
        self.assertEqual([event[0] for event in events], ["sleep"])
        self.assertTrue(any("TARGET_EXITED_BEFORE_SAMPLING" in w for w in report.warnings))
        report, _, _ = self._discover(sampler_exit=1)
        self.assertTrue(any("SAMPLER_FAILED" in w for w in report.warnings))

    def test_invalid_warmup_cannot_launch_a_target(self):
        with patch("cpu_xray.hotspot.exec_with_counters") as execute:
            for delay in [-1, float("inf"), float("nan")]:
                with self.subTest(delay=delay), self.assertRaises(ValueError):
                    discover_hotspots_live(["bench"], warmup_seconds=delay)
            execute.assert_not_called()
