"""Which profile `hunt` ranks by, and which source file it shows for the top row."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import autopilot, trace_instructions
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


if __name__ == "__main__":
    unittest.main()
