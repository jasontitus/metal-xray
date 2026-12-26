"""Which profile `hunt` ranks by, and which source file it shows for the top row."""
from collections import namedtuple
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

from cpu_xray import autopilot, linux_perf, trace_instructions
from cpu_xray.hotspot import HotspotEntry, HotspotReport


def row(rank, name, share, binary="prog", **fields):
    fields = {"top_caller": "main", **fields}
    return HotspotEntry(rank=rank, symbol=name, demangled=name, bare_name=name, binary=binary,
                        exclusive_pct=share, inclusive_pct=share, exclusive_weight=share, inclusive_weight=share,
                        **fields)


@unittest.skipUnless(shutil.which("cc"), "needs a C compiler")
class InstructionCaptureRankingTests(unittest.TestCase):
    """`hunt --instructions` keeps the ranking that charges library time to its caller."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        source = self.root / "prog.c"
        source.write_text("int main(void) { return 0; }\n")
        subprocess.run(["cc", "-g", "-o", str(self.root / "prog"), str(source)], check=True, capture_output=True)

    def hunt(self, sampled, captured, mode="perf:cycles",
             warning="LIBRARY_TIME_ATTRIBUTED: 60.0% of samples were in libc/loader/kernel code", **options):
        first = HotspotReport(mode=mode, total_weight=100, weight_unit="samples", hotspots=sampled, warnings=[warning])
        capture = HotspotReport(mode="perf:instructions", total_weight=100, weight_unit="samples", hotspots=captured)
        with patch.object(autopilot, "discover_hotspots_live", return_value=first), \
                patch.object(trace_instructions, "discover_hot_instructions_live", return_value=capture):
            return autopilot.hunt_command([str(self.root / "prog")], output=self.root / "session", cwd=self.root,
                                          use_instructions=True, sample_seconds=1, **options)["session"]

    captured = (("memcmp", 60.0, "libc.so.6"), ("parse", 9.0, "prog"), ("compare", 5.0, "prog"))

    def capture(self):
        return [row(rank, name, share, binary) for rank, (name, share, binary) in enumerate(self.captured, 1)]

    def test_library_time_stays_with_the_calling_function(self):
        session = self.hunt([row(1, "compare", 65.0, amdahl_speedup_if_2_0x=1.481), row(2, "parse", 9.0)], self.capture())
        self.assertEqual((session["target"]["function"], session["target"]["exclusive_pct"]), ("compare", 65.0))
        self.assertEqual([item["function"] for item in session["hotspots"]], ["compare", "parse"])
        self.assertEqual(session["profile_mode"], "perf:cycles")
        self.assertTrue(any(w.startswith("LIBRARY_TIME_ATTRIBUTED") for w in session["warnings"]))
        self.assertTrue((self.root / "session" / "baseline" / "profile.json").is_file())

    def test_brief_says_which_share_is_only_probable(self):
        session = self.hunt([row(1, "compare", 65.0, probable_pct=40.0), row(2, "parse", 9.0)], self.capture())
        self.assertEqual([item["probable_pct"] for item in session["hotspots"]], [40.0, 0.0])
        brief = (self.root / "session" / "turn1_brief.md").read_text()
        self.assertIn("| `compare` (probable: up to 40.0% may belong to a function inlined there or around it) |", brief)
        self.assertIn("| `parse` |", brief)

    def test_capture_ranks_when_the_first_profile_cannot(self):
        for options, sampled in (({}, [row(1, "[unknown]", 90.0, "?")]),
                                 ({"target_function": "parse"}, [row(1, "compare", 65.0)]),
                                 # macOS `sample` counts a blocked thread like a busy one.
                                 ({"mode": "live_sample", "warning": "AMDAHL_UNAVAILABLE: blocked"},
                                  [row(1, "wait_for_input", 90.0)])):
            with self.subTest(options=options):
                session = self.hunt(sampled, self.capture(), **options)
                self.assertEqual(session["target"]["function"], "parse")
                self.assertEqual(session["profile_mode"], "perf:instructions")
                self.assertFalse(any(w.startswith("LIBRARY_TIME_ATTRIBUTED") for w in session["warnings"]))
                shutil.rmtree(self.root / "session")


class ActionableNameTests(unittest.TestCase):
    def test_generic_rust_method_is_not_a_placeholder(self):
        for name, actionable in (("<foo::S as foo::Tr>::run::<u32>", True), ("<foo::S as foo::Tr>::run", True),
                                 ("<foo::S>::run::<alloc::vec::Vec<u8>>", True), ("<unknown>", False),
                                 ("<deduplicated_symbol>", False), ("<redacted name>", False)):
            with self.subTest(name=name):
                self.assertIs(autopilot._is_actionable_hotspot(row(1, name, 50.0)), actionable)


class RequestedFunctionTests(unittest.TestCase):
    """`--target-function parse` means parse, not a hotter function whose name contains it."""

    def target(self, names, wanted):
        rows = [row(rank, name, 100.0 - rank) for rank, name in enumerate(names, 1)]
        return autopilot._extract_target_brief(rows, None, Path("prog"), wanted, 1)

    def test_exact_name_wins_over_a_hotter_partial_match(self):
        for names, wanted, expected in (
                (["parse_header", "sparse_mul", "parse"], "parse", "parse"),
                (["app::parse_header(int)", "app::parse(char const*)"], "parse", "app::parse(char const*)"),
                (["lib::io::parse_header", "lib::io::parse::<u32>"], "io::parse", "lib::io::parse::<u32>"),
                (["parse_header(int)", "(anonymous namespace)::parse(int)"], "parse", "(anonymous namespace)::parse(int)"),
                (["parse_header(int)", "void parse<int>(int)"], "parse", "void parse<int>(int)"),
                (["parse_header", "parse.constprop.0"], "parse", "parse.constprop.0"),
                (["parse_header", "main"], "parse", "parse_header")):
            with self.subTest(names=names):
                target = self.target(names, wanted)
                self.assertEqual(target["function"], expected)
                self.assertFalse([n for n in target["notes"] if "matches several" in n])

    def test_ambiguous_name_is_said_to_be_ambiguous(self):
        for names, wanted in ((["parse_header", "parse_body"], "parse"), (["a::parse", "b::parse", "c::parsed"], "parse")):
            with self.subTest(names=names):
                target = self.target(names, wanted)
                self.assertEqual(target["function"], names[0])
                note, = [n for n in target["notes"] if "matches several" in n]
                self.assertIn(names[1], note)
                self.assertNotIn("c::parsed", note)


class HotSourceFileTests(unittest.TestCase):
    """The brief shows the file debug info names, not one that shares its basename."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.repo = self.root / "proj"
        self.project_file = self.write("proj/src/lib.rs", "pub fn mine() -> u32 { 1 }\npub fn finder() -> u32 { 2 }\n")
        self.write("proj/Cargo.toml", "[package]\nname = 'proj'\nversion = '0.1.0'\n")

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def brief(self, function, source_path, line=1):
        hot = row(1, function, 80.0, source_location=f"{Path(source_path).name}:{line}", source_path=str(source_path))
        return autopilot._extract_target_brief([hot], self.repo, self.root / "prog", None, 1)

    def test_dependency_with_the_same_basename_is_shown_as_itself(self):
        dependency = self.write("deps/find-1.0/src/lib.rs", "pub fn find() -> u32 {\n    7\n}\n")
        target = self.brief("find", dependency, 2)
        self.assertEqual((target["source_file"], target["source_line"]), (str(dependency), 2))
        self.assertIn("7", target["snippet"])
        self.assertNotIn("mine", target["snippet"])
        self.assertNotIn("source_function", target)
        self.assertTrue(any("outside the repository" in note for note in target["notes"]))

    def test_dependency_source_that_is_not_here_is_not_guessed(self):
        # The function-name search would also accept the project's `finder` for `find`.
        for recorded in ("/home/ci/.cargo/registry/src/index-1/find-1.0/src/lib.rs", "/rustc/0123456789/library/lib.rs",
                         "/usr/include/c++/13/src/lib.rs", "/usr/src/debug/find-1.0/src/lib.rs"):
            with self.subTest(recorded=recorded):
                target = self.brief("find", recorded)
                self.assertEqual(target["source_file"], recorded)
                self.assertFalse(target["snippet"])
                self.assertTrue(any("not found locally" in note for note in target["notes"]))

    def test_file_in_a_subdirectory_wins_over_one_at_the_root(self):
        self.write("proj/util.c", "int other(void) { return 0; }\n")
        nested = self.write("proj/src/x/util.c", "int hot(void) { return 1; }\n")
        for recorded in (str(nested), "/build/proj/src/x/util.c", "src/x/util.c", "./src/x/util.c"):
            with self.subTest(recorded=recorded):
                self.assertEqual(self.brief("hot", recorded)["source_file"], str(nested))

    def test_binary_built_elsewhere_needs_more_than_a_basename(self):
        self.write("proj/util.c", "int hot(void) { return 1; }\n")
        hot = row(1, "hot", 80.0, source_location="util.c:1")
        for recorded, expected in (("/build/proj/util.c", True), ("/build/libfoo/util.c", False),
                                   ("/build/other/src/lib.rs", False)):
            with self.subTest(recorded=recorded):
                hot.source_path = recorded
                self.assertEqual(autopilot._locate_recorded_source(hot, self.repo) is not None, expected)

    def test_project_built_in_a_container_is_found_here(self):
        for recorded in ("/usr/src/app/src/lib.rs", "/usr/local/src/proj/src/lib.rs", "/app/src/lib.rs"):
            with self.subTest(recorded=recorded):
                self.assertEqual(self.brief("mine", recorded)["source_file"], str(self.project_file))

    def test_source_directory_finds_the_repository_of_an_installed_binary(self):
        installed = self.root / "bin" / "prog"
        hot = row(1, "mine", 80.0, source_location="lib.rs:1", source_path=str(self.project_file))
        repo, _, _ = autopilot._detect_repo_and_build(installed, [hot], None, None)
        self.assertEqual(repo, self.repo)

    def test_perf_rows_keep_the_directory(self):
        frames = [SimpleNamespace(function="hot", file="/w/proj/src/x/util.c", line=12)]
        script = ("   1/1      1.000000:     100 cpu-clock: \n\t    7010 hot (/w/prog)\n\n"
                  "   2/2      1.000000:     100 cpu-clock: \n\t    7010 py::load:/w/app/main.py (/tmp/perf-2.map)\n\n")
        samples, _ = linux_perf.parse_perf_script(script)
        Mapping = namedtuple("Mapping", "path")
        with patch.object(linux_perf._MappingIndex, "find", side_effect=lambda pid, ip, when: (
                Mapping("/w/prog") if pid == 1 else None)), \
                patch.object(linux_perf, "_read_image", return_value=SimpleNamespace(image_uuid="id")), \
                patch.object(linux_perf, "_object_address", return_value=0x10), \
                patch.object(linux_perf, "_is_file_backed", return_value=True), \
                patch("builtins.open", mock_open(read_data=b"\x7fELF")), \
                patch.object(linux_perf, "_symbolize", return_value={0x10: frames}), \
                patch.object(linux_perf, "demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            entries, _, _ = linux_perf.hotspots_from_samples(samples, [])
        rows = {entry.bare_name: (entry.source_location, entry.source_path) for entry in entries}
        self.assertEqual(rows["hot"], ("util.c:12", "/w/proj/src/x/util.c"))
        self.assertEqual(rows["load"], ("main.py", "/w/app/main.py"))


if __name__ == "__main__":
    unittest.main()
