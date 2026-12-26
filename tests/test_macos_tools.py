"""The macOS profilers with the real clang, sample, atos, Metal and xctrace.

Everywhere else these tools are stand-ins, so the shape of their output is an assumption there. These
tests meet the real ones. They run only on a Mac, need no particular GPU, and print what the tools said
when a claim does not hold, because the log of a shared runner is all that is left of it.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from cpu_xray import cli as cpu_cli
from cpu_xray import hotspot
from metal_xray import dispatch_profile
from metal_xray.dispatch_profile import run_dispatch_profile


def _skip(reason: str) -> unittest.SkipTest:
    """unittest prints no reasons without -v; a check that did not run must be visible in the log."""
    print(f"\n[macOS tools] SKIPPED: {reason}", file=sys.stderr)
    return unittest.SkipTest(reason)


def _show(name: str, evidence: str) -> None:
    """For the first runs on a shared Mac: what the tools really said, also when the test passes."""
    print(f"\n[macOS tools] {time.strftime('%H:%M:%S')} {name}{evidence}", file=sys.stderr)


def _need(*tools: str) -> None:
    for tool in tools:
        if shutil.which(tool) is None:
            raise _skip(f"{tool} is missing")


def _shorten(text: str, lines: int = 45, width: int = 220) -> str:
    rows = [row[:width] for row in (text or "").splitlines() if row.strip()]
    return "\n".join(rows[:lines] + ([f"... {len(rows) - lines} more lines"] if len(rows) > lines else []))


def _run(argv: list, timeout: float = 60, **kwargs) -> subprocess.CompletedProcess:
    result = subprocess.run([str(arg) for arg in argv], capture_output=True, text=True, timeout=timeout, **kwargs)
    if result.returncode:
        raise AssertionError(f"{argv[0]} failed with {result.returncode}:\n{_shorten(result.stdout + result.stderr)}")
    return result


# A loop of two instructions keeps the sampled addresses few, so that `sample` need not cut their list short.
C_HEAD = r"""
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#if defined(__aarch64__)
#define SPIN(n) __asm__ volatile("1: subs %0, %0, #1\n\tb.ne 1b" : "+r"(n) : : "cc")
#else
#define SPIN(n) __asm__ volatile("1: dec %0\n\tjnz 1b" : "+r"(n) : : "cc")
#endif
#define INLINED static inline __attribute__((always_inline)) uint64_t
#define OUTLINED static __attribute__((noinline)) uint64_t
static volatile uint64_t sink;
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
"""

MIXED_C = C_HEAD + r"""
INLINED scan_helper(uint64_t n) {
    SPIN(n);
    return n + 1;
}
OUTLINED scan_outer(uint64_t n) {
    return scan_helper(n) * 3;
}
INLINED encode_helper(uint64_t n) {
    SPIN(n);
    return n + 2;
}
OUTLINED write_outline(uint64_t n) {
    SPIN(n);
    return n + 3;
}
OUTLINED encode_outer(uint64_t n) {
    uint64_t r = encode_helper(n);
    return write_outline(n) * 5 + r;
}
INLINED pair_first(uint64_t n) {
    SPIN(n);
    return n + 4;
}
INLINED pair_second(uint64_t n) {
    SPIN(n);
    return n + 5;
}
OUTLINED pair_outer(uint64_t n) {
    uint64_t r = pair_first(n);
    return pair_second(n) * 7 + r;
}
INLINED line_first(uint64_t n) {
    SPIN(n);
    return n + 6;
}
INLINED line_second(uint64_t n) {
    SPIN(n);
    return n + 7;
}
OUTLINED line_outer(uint64_t n) {
    return line_first(n) * 11 + line_second(n);
}
INLINED beside_helper(uint64_t n) {
    SPIN(n);
    return n + 8;
}
OUTLINED beside_call(uint64_t n) {
    SPIN(n);
    return n + 9;
}
OUTLINED beside_outer(uint64_t n) {
    return beside_helper(n) * 13 + beside_call(n);
}
INLINED hash_helper(uint64_t h, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        h ^= h << 13;
        h ^= h >> 7;
        h ^= h << 17;
        h = h * 0x9E3779B97F4A7C15ull + i;
    }
    return h;
}
OUTLINED hash_outer(uint64_t n) {
    return hash_helper(n | 1, n / 8) | 1;
}
int main(int argc, char **argv) {
    const double end = now() + atof(argv[1]);
    const uint64_t n = 4000000;
    while (now() < end) {
        sink += scan_outer(n);
        sink += encode_outer(n);
        sink += pair_outer(n);
        sink += line_outer(n);
        sink += beside_outer(n);
        sink += hash_outer(n);
    }
    return argc == 2 ? 0 : 2;
}
"""

COLD = 40
HOTTEST_C = C_HEAD + "".join(f"""
INLINED cold_helper_{i}(uint64_t n) {{ SPIN(n); return n + {i + 10}; }}
OUTLINED cold_outer_{i}(uint64_t n) {{ return cold_helper_{i}(n) * {2 * i + 3}; }}
""" for i in range(COLD)) + r"""
INLINED hot_helper(uint64_t n) { SPIN(n); return n + 1; }
OUTLINED hot_outer(uint64_t n) { return hot_helper(n) * 3; }
int main(int argc, char **argv) {
    const double end = now() + atof(argv[1]);
    const uint64_t n = 60000;
    while (now() < end) {
""" + "".join(f"        sink += cold_outer_{i}(n);\n" for i in range(COLD)) + f"""
        sink += hot_outer(n * {COLD + COLD // 2});
    }}
    return argc == 2 ? 0 : 2;
}}
"""


@unittest.skipUnless(platform.system() == "Darwin", "sample and atos are macOS tools")
class TestDiscoverWithRealTools(unittest.TestCase):
    """`cpu-xray discover` on small programs whose true profile is known."""

    @classmethod
    def setUpClass(cls) -> None:
        _need("clang", "sample", "atos", "strip")
        directory = tempfile.TemporaryDirectory(prefix="xray-macos-tools-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)

    def build(self, name: str, source: str, *flags: str) -> Path:
        path = self.root / f"{name}.c"
        path.write_text(source, encoding="utf-8")
        # With a frame of its own, a leaf function cannot hide its caller from the stack walk.
        _run(["clang", "-O2", "-fno-omit-frame-pointer", "-mno-omit-leaf-frame-pointer", *flags,
              path, "-o", self.root / name], cwd=self.root)
        return self.root / name

    def discover(self, binary: Path, *, seconds: int = 1, run_for: float = 3.0) -> tuple[dict, dict, str]:
        """The report, its rows by name, and what `sample` and `atos` said during this very run."""
        real_run = subprocess.run
        self.sample_text, atos_log = "", []

        def recording_run(argv, *args, **kwargs):
            result = real_run(argv, *args, **kwargs)
            tool = Path(str(argv[0])).name
            if tool == "sample":
                self.sample_text = result.stdout
            elif tool == "atos":
                atos_log.append(f"{argv[-1]} (rc={result.returncode}) "
                                + " <- ".join((result.stdout + result.stderr).split("\n")).strip(" <-"))
            return result

        out = io.StringIO()
        with patch.object(hotspot.subprocess, "run", side_effect=recording_run), redirect_stdout(out):
            code = cpu_cli.main(["discover", "--seconds", str(seconds), "--warmup-seconds", "0.2", "--top", "60",
                                 "--json", "--", str(binary), str(run_for)])
        self.assertEqual(code, 0, out.getvalue())
        report = json.loads(out.getvalue())
        rows = {row["symbol"]: row for row in report["hotspots"]}
        start = max(0, self.sample_text.find("Call graph:"))
        end = self.sample_text.find("Total number in stack", start)
        table = "\n".join(f"{r['exclusive_pct']:6.2f}% {r['inclusive_pct']:6.2f}%  {r['symbol']}  <- {r['top_caller']}  "
                          f"{r['source_location']}" for r in report["hotspots"])
        evidence = (f"\n--- rows (exclusive, inclusive, caller, location) ---\n{_shorten(table, 25)}"
                    f"\n--- warnings ---\n" + "\n".join(w[:300] for w in report["warnings"])
                    + f"\n--- sample ---\n{_shorten(self.sample_text[start:end if end > 0 else None], 60)}"
                    f"\n--- atos ---\n{_shorten(chr(10).join(atos_log), 30)}\n")
        _show(self._testMethodName, evidence)
        self.assertGreaterEqual(report["total_weight"], 100, "too few samples to judge" + evidence)
        return report, rows, evidence

    def report_problems(self, problems: list[str], evidence: str) -> None:
        if problems:
            self.fail("\n".join(["the report does not match the program:", *problems]) + evidence)

    def lines(self, name: str) -> list[tuple[int, list[str]]]:
        """Samples and addresses of each line of one function in the call graph."""
        graph = self.sample_text[self.sample_text.find("Call graph:"):self.sample_text.find("Total number in stack")]
        found = re.findall(rf"^[\s+!:|]*(\d+)\s+{name}\s+\(in [^)]+\)[^\[\n]*\[([^\]]+)\]", graph, flags=re.MULTILINE)
        return [(int(count), addresses.split(",")) for count, addresses in found]

    def test_samples_go_to_the_function_that_ran(self) -> None:
        binary = self.build("mixed", MIXED_C, "-g")
        report, rows, evidence = self.discover(binary)
        problems = []

        def check(ok: object, claim: str) -> None:
            if not ok:
                problems.append("- " + claim)

        def share(name: str) -> float:
            return rows[name]["exclusive_pct"] if name in rows else 0.0

        check(not [w for w in report["warnings"] if "CALL_GRAPH_LINES_UNREAD" in w],
              "every line of the call graph of a program with symbols can be read")
        total = sum(row["exclusive_pct"] for row in rows.values())
        check(90 <= total <= 100.5, f"the shares add up to nearly all samples, not {total:.1f}%")

        # One inlined loop and nothing else: the inlined function gets the name.
        check(3 <= share("scan_helper") <= 30, "scan_helper is listed with its share")
        check(rows.get("scan_helper", {}).get("top_caller") == "scan_outer", "scan_helper is called by scan_outer")
        check(share("scan_outer") < 2, "scan_outer has next to no samples of its own")

        # An inlined loop beside a call: the call belongs to the function around both.
        check(3 <= share("write_outline") <= 30, "write_outline is listed with its share")
        check(rows.get("write_outline", {}).get("top_caller") == "encode_outer", "write_outline is called by encode_outer")
        check(3 <= share("encode_helper") + share("encode_outer") <= 30,
              "the own samples of encode_outer are listed under it or its inlined helper")
        if "encode_helper" in rows:
            helper = rows["encode_helper"]
            check(helper["inclusive_pct"] == helper["exclusive_pct"], "encode_helper does not include write_outline")
            check(helper["top_caller"] == "encode_outer", "encode_helper is called by encode_outer")
        else:
            check(rows.get("encode_outer", {}).get("inclusive_pct", 0) >= share("encode_outer") + share("write_outline") - 0.1,
                  "the inclusive share of encode_outer contains write_outline")

        # Two inlined loops, each called on a source line of its own: `sample` keeps them apart, and so does the report.
        for name in ("pair_first", "pair_second"):
            check(3 <= share(name) <= 30, f"{name} is listed with its share")
            check(rows.get(name, {}).get("top_caller") == "pair_outer", f"{name} is called by pair_outer")

        # Both called on one source line: `sample` merges their addresses, and neither may get the whole.
        merged = [addresses for _, addresses in self.lines("line_outer") if len(addresses) > 1]
        check(merged, "sample merges the addresses of one source line (otherwise this checks nothing)")
        check("line_first" not in rows and "line_second" not in rows,
              "a line with addresses in two inlined functions is not credited to one of them")
        check(6 <= share("line_outer") <= 50, "line_outer keeps the samples of both")
        expected = MIXED_C.split("\n").index("    return line_first(n) * 11 + line_second(n);") + 1
        location = rows.get("line_outer", {}).get("source_location") or ""
        check(location.endswith(f"mixed.c:{expected}"), f"line_outer is at line {expected}, not at {location or 'none'}")

        # An inlined loop and a call on one source line: own samples and a callee on one line of the call graph.
        check(any(len(addresses) > 1 for _, addresses in self.lines("beside_outer")),
              "sample merges the loop and the call of beside_outer (otherwise this checks nothing)")
        check(rows.get("beside_call", {}).get("top_caller") == "beside_outer", "beside_call is called by beside_outer")
        check(3 <= share("beside_helper") + share("beside_outer") <= 30, "the own samples of beside_outer are listed")
        if "beside_helper" in rows:
            check(rows["beside_helper"]["inclusive_pct"] == rows["beside_helper"]["exclusive_pct"],
                  "beside_helper does not include beside_call")

        # An ordinary loop has many addresses. Cut short, the list does not prove where the samples were.
        check(3 <= share("hash_helper") + share("hash_outer") <= 50, "the ordinary loop is listed")
        cut_short = any("..." in addresses for _, addresses in self.lines("hash_outer"))
        check(not (cut_short and "hash_helper" in rows),
              "a line whose addresses were cut short keeps the enclosing function")

        # The report against the call graph itself.
        for name, own in (("write_outline", ["write_outline"]), ("line_outer", ["line_outer"]),
                          ("pair_outer", ["pair_outer", "pair_first", "pair_second"]),
                          ("scan_outer", ["scan_outer", "scan_helper"]), ("hash_outer", ["hash_outer", "hash_helper"])):
            samples = float(sum(count for count, _ in self.lines(name)))
            listed = sum(rows[key]["exclusive_weight"] for key in own if key in rows)
            check(samples > 0 and abs(samples - listed) <= 1, f"{name}: {samples:g} samples taken, {listed:g} listed")
        self.report_problems(problems, evidence)

    def test_the_hottest_address_gets_its_inlined_name(self) -> None:
        report, rows, evidence = self.discover(self.build("hottest", HOTTEST_C, "-g"), seconds=2, run_for=3.5)
        problems = []
        top = report["hotspots"][0] if report["hotspots"] else {}
        if (top.get("symbol"), top.get("top_caller")) != ("hot_helper", "hot_outer"):
            problems.append("- the hottest function, at the highest address, is hot_helper inlined in hot_outer")
        if not 35 <= top.get("exclusive_pct", 0) <= 85:
            problems.append("- the hottest function has about 60% of the samples")
        partial = [w for w in report["warnings"] if w.startswith("INLINE_NAMES_PARTIAL")]
        if len(partial) != 1:
            problems.append(f"- with {COLD + 1} sampled functions, a warning says that some addresses were not looked up")
        cold = [name for name in rows if name.startswith("cold_")]
        if len(cold) < COLD // 2:
            problems.append(f"- most of the {COLD} cold functions are listed under one name or the other, not {len(cold)}")
        self.report_problems(problems, evidence)

    def test_frames_of_a_stripped_program_are_reported_as_unread(self) -> None:
        binary = self.build("stripped", MIXED_C)
        _run(["strip", binary])
        report, rows, evidence = self.discover(binary, run_for=2.0)
        problems = []
        if re.search(r"\b(?:scan|encode|pair|line|beside|hash)_outer\b|\bwrite_outline\b", self.sample_text):
            problems.append("- the names are gone after strip (otherwise this test checks nothing)")
        unread = [w for w in report["warnings"] if w.startswith("CALL_GRAPH_LINES_UNREAD(")]
        if len(unread) != 1 or "stripped" not in unread[0].split("First:")[-1]:
            problems.append("- a warning quotes a line of the stripped program that could not be read")
        self.report_problems(problems, evidence)


METAL_M = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;

static int fail(const char *what, NSError *error) {
    fprintf(stderr, "%s: %s\n", what, error ? error.description.UTF8String : "nil");
    return 70;
}

static int work(id<MTLDevice> device, const char *kernel, int count) {
    NSError *error = nil;
    NSString *name = [NSString stringWithUTF8String:kernel];
    NSString *source = [NSString stringWithFormat:
        @"kernel void %@(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i; }", name];
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    if (!library) return fail("newLibraryWithSource", error);
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
    if (!pso) return fail("newComputePipelineState", error);
    id<MTLBuffer> buffer = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    for (int i = 0; i < count; i++) {
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return fail("command buffer", commands.error);
    }
    return ((uint32_t *)buffer.contents)[1023] == 1023 ? 0 : fail("wrong result", nil);
}

static int finish(pid_t child) {
    int status = 0;
    if (waitpid(child, &status, 0) != child) return 71;
    if (status) fprintf(stderr, "child ended with status 0x%x\n", status);
    return status ? 72 : 0;
}

// device | work <kernel> <count> | both <count> <count> | fork <count>
int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        if (argc == 2 && !strcmp(argv[1], "device")) {
            puts(device.name.UTF8String);
            return 0;
        }
        if (argc == 4 && !strcmp(argv[1], "work")) return work(device, argv[2], atoi(argv[3]));
        if (argc == 4 && !strcmp(argv[1], "both")) {
            char *next[] = {argv[0], "work", "mx_child", argv[3], NULL};
            pid_t child = 0;
            int rc = work(device, "mx_parent", atoi(argv[2]));
            if (rc) return rc;
            if (posix_spawn(&child, argv[0], NULL, NULL, next, environ)) return 73;
            return finish(child);
        }
        if (argc == 3 && !strcmp(argv[1], "fork")) {
            int rc = work(device, "mx_parent", atoi(argv[2]));
            if (rc) return rc;
            pid_t child = fork();
            if (child < 0) return 73;
            if (child == 0) exit(0);  // a normal exit, which runs the exit handler of the profiler
            return finish(child);
        }
    }
    return 64;
}
"""


@unittest.skipUnless(platform.system() == "Darwin", "Metal requires macOS")
class TestDispatchProfileOfSeveralProcesses(unittest.TestCase):
    """`metal-xray dispatch-profile` with the compiled profiler library, on whatever Metal device there is."""

    @classmethod
    def setUpClass(cls) -> None:
        _need("clang", "xcrun")
        directory = tempfile.TemporaryDirectory(prefix="xray-macos-dispatch-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        source = cls.root / "gpuwork.m"
        source.write_text(METAL_M, encoding="utf-8")
        cls.program = cls.root / "gpuwork"
        _run(["clang", "-O1", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", source, "-o", cls.program])
        device = subprocess.run([str(cls.program), "device"], capture_output=True, text=True, timeout=60)
        if device.returncode == 77:
            raise _skip("this machine has no Metal device")
        if device.returncode:
            raise AssertionError(f"device query failed with {device.returncode}: {device.stderr}")
        cls.device = device.stdout.strip()
        plain = subprocess.run([str(cls.program), "work", "mx_probe", "1"], capture_output=True, text=True, timeout=60)
        if plain.returncode:
            raise _skip(f"{cls.device} cannot run a compute kernel, also without the profiler: {_shorten(plain.stderr, 5)}")

    def profile(self, *command: object) -> tuple[dict, dict, str]:
        raw = self.root / f"{self._testMethodName}.json"
        report, code = run_dispatch_profile([str(part) for part in command], chip="m1_mini_8c",
                                            cache_dir=self.root / "cache", raw_out_path=raw, timeout=60)
        evidence = f"\nexit status {code} on {self.device}\n--- merged raw report ---\n{_shorten(raw.read_text(encoding='utf-8'), width=1200)}"
        _show(self._testMethodName, evidence)
        self.assertEqual(code, 0, evidence)
        return report, {row["name"]: row["calls"] for row in report["kernels"]}, evidence

    def test_the_worker_of_a_python_launcher_is_profiled(self) -> None:
        launcher = self.root / "launcher.py"
        launcher.write_text("import subprocess, sys\nsys.exit(subprocess.run(sys.argv[1:]).returncode)\n", encoding="utf-8")
        report, kernels, evidence = self.profile(sys.executable, launcher, self.program, "work", "mx_child", 3)
        self.assertEqual((report["total_dispatches"], report["gpu_processes"], kernels), (3, 1, {"mx_child": 3}), evidence)

    def test_the_work_of_parent_and_child_is_added_up(self) -> None:
        report, kernels, evidence = self.profile(self.program, "both", 2, 3)
        self.assertEqual((report["total_dispatches"], report["gpu_processes"], kernels),
                         (5, 2, {"mx_parent": 2, "mx_child": 3}), evidence)

    def test_a_forked_copy_does_not_count_the_work_again(self) -> None:
        report, kernels, evidence = self.profile(self.program, "fork", 4)
        self.assertEqual((report["total_dispatches"], report["gpu_processes"], kernels), (4, 1, {"mx_parent": 4}), evidence)
        # The same program with a profiler that lets the copy report: without the rule it does count twice.
        source, rule = dispatch_profile.DISPATCH_PROF_SRC.read_text(encoding="utf-8"), " || getpid() != g_owner_pid"
        self.assertEqual(source.count(rule), 1)
        changed = self.root / "without_rule.mm"
        changed.write_text(source.replace(rule, ""), encoding="utf-8")
        with patch.object(dispatch_profile, "DISPATCH_PROF_SRC", changed):
            report, kernels, evidence = self.profile(self.program, "fork", 4)
        self.assertEqual((report["total_dispatches"], report["gpu_processes"], kernels), (8, 2, {"mx_parent": 8}), evidence)


ENGINE_M = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static int option(int argc, char **argv, const char *name) {
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], name)) return atoi(argv[i + 1]);
    return 0;
}

// Dispatches that finished; 0 without a Metal device.
static int gpu_work(int count) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return 0;
    id<MTLLibrary> library = [device newLibraryWithSource:
        @"kernel void burn(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
         "  float x = o[i]; for (int k = 0; k < 2000; k++) x = x * 0.999f + 0.5f; o[i] = x; }" options:nil error:NULL];
    id<MTLFunction> function = [library newFunctionWithName:@"burn"];
    id<MTLComputePipelineState> pso = function ? [device newComputePipelineStateWithFunction:function error:NULL] : nil;
    id<MTLBuffer> buffer = [device newBufferWithLength:4 * 64 * 1024 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    int done = 0;
    for (int i = 0; pso && i < count; i++) {
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        done += commands.status == MTLCommandBufferStatusCompleted;
    }
    return done;
}

int main(int argc, char **argv) {
    static char data[4096];
    @autoreleasepool {
        int file = open(argv[0], O_RDONLY);
        if (file < 0) return 99;
        for (int i = 0; i < 50; i++) {
            struct timespec pause = {0, 10000000};
            if (pread(file, data, sizeof data, 0) != sizeof data) return 98;
            nanosleep(&pause, NULL);
        }
        int count = option(argc, argv, "--gpu");
        if (count) {
            NSString *path = [[NSString stringWithUTF8String:argv[0]] stringByAppendingString:@".gpu"];
            NSString *text = [NSString stringWithFormat:@"%d", gpu_work(count)];
            [text writeToFile:path atomically:NO encoding:NSUTF8StringEncoding error:NULL];
        }
        sleep((unsigned)option(argc, argv, "--pause"));
        if (option(argc, argv, "--crash")) raise(SIGSEGV);
    }
    return option(argc, argv, "--exit");
}
"""


def _table(path: Path, wanted: str, limit: int = 3) -> tuple[int, str]:
    """Rows of an exported trace table that contain `wanted`, and the columns with the first of these rows, resolved."""
    root = ET.fromstring(path.read_text(encoding="utf-8"))
    known = {node.get("id"): node for node in root.iter() if node.get("id")}
    columns = [col.findtext("mnemonic") for col in root.iter("col")]
    rows = []
    for row in root.iter("row"):
        cells = [known.get(cell.get("ref"), cell) for cell in row]
        if any(re.search(wanted, f"{cell.get('fmt')} {cell.text}") for cell in cells):
            rows.append(cells)
    shown = [f"columns ({len(columns)}): {', '.join(map(str, columns))}"]
    for cells in rows[:limit]:
        names = columns if len(columns) == len(cells) else ["?"] * len(cells)
        shown.append(f"row ({len(cells)}): " + "; ".join(
            f"{name}=<{cell.tag}> {cell.get('fmt')} | {(cell.text or '').strip()}"[:90] for name, cell in zip(names, cells)))
    return len(rows), "\n".join(shown)


@unittest.skipUnless(platform.system() == "Darwin", "xctrace is a macOS tool")
class TestStreamProfileWithRealXctrace(unittest.TestCase):
    """`metal-xray stream-profile --xctrace` on an engine that reads a file and can use the GPU, fail or crash."""

    @classmethod
    def setUpClass(cls) -> None:
        _need("clang", "xcrun")
        if subprocess.run(["xcrun", "--find", "xctrace"], capture_output=True, timeout=60).returncode:
            raise _skip("xctrace is missing (it comes with Xcode, not with the command-line tools)")
        directory = tempfile.TemporaryDirectory(prefix="xray-macos-stream-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        source = cls.root / "engine.m"
        source.write_text(ENGINE_M, encoding="utf-8")
        _run(["clang", "-O1", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", source, "-o", cls.root / "engine"])

    def record(self, *options: str, seconds: int = 10) -> tuple[int, dict, Path, str]:
        """Exit status, report or error, evidence directory and a digest of both for the log."""
        manifest = self.root / f"{self._testMethodName}.json"
        manifest.write_text(json.dumps({
            "version": 1, "engine": "mlx-serve", "backend": "mlx", "model": "none",
            "base_url": "http://127.0.0.1:9", "launch": {"argv": [str(self.root / "engine"), *options]},
            "request": {"model": "none", "max_tokens": 1, "messages": [{"role": "user", "content": "x"}]}}), encoding="utf-8")
        out = self.root / self._testMethodName
        source_dir = str(Path(__file__).resolve().parents[1] / "src")
        process = subprocess.Popen(
            [sys.executable, "-m", "metal_xray.cli", "stream-profile", str(manifest), "--output", str(out),
             "--xctrace", "--prompt", "x", "--seconds", str(seconds)],
            env={**os.environ, "PYTHONPATH": source_dir}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        started = time.monotonic()
        try:
            stdout, stderr = process.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGINT)  # the command stops xctrace itself
            try:
                stdout, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
            stderr += "\n(the test stopped it after 90 s)"
        try:
            answer = json.loads(stdout if stdout.strip() else stderr.strip().splitlines()[-1])
        except (ValueError, IndexError):
            answer = None
        brief = {key: answer.get(key) for key in ("ok", "error", "event_count", "critical_path", "ssd", "findings",
                                                  "recording_note") if key in answer} if answer else {}
        parts = [f"\nstream-profile {' '.join(options)} ended with {process.returncode} after {time.monotonic() - started:.0f} s",
                 json.dumps(brief)[:2500], "--- stderr ---", _shorten(stderr, 15)]
        if (out / "toc.xml").is_file():
            info = (out / "toc.xml").read_text(encoding="utf-8").split("<data>")[0]
            parts += ["--- toc.xml ---", *re.findall(r"<process [^>]*type=\"launched\"[^>]*>|<(?:duration|end-reason)>.*", info)]
        for name in ("run.log", "export.log", "gpu-intervals-export.log", "file-activity-export.log"):
            if (out / name).is_file():
                parts += [f"--- {name} ---", _shorten((out / name).read_text(encoding="utf-8", errors="replace"), 10)]
        for name, wanted in (("gpu-intervals.xml", r"\bengine\b"), ("file-activity.xml", r"\bpread\b")):
            if (out / name).is_file():
                count, rows = _table(out / name, wanted)
                parts += [f"--- {name}: {count} rows with {wanted} ---", rows]
        evidence = "\n".join(parts) + "\n"
        _show(self._testMethodName, evidence)
        if answer is None:
            self.fail("no JSON answer" + evidence + _shorten(stdout))
        return process.returncode, answer, out, evidence

    def test_an_engine_that_exits_with_1_is_an_error(self) -> None:
        code, answer, out, evidence = self.record("--exit", "1")
        self.assertEqual(code, 2, evidence)
        self.assertRegex(answer.get("error", ""), r"did not exit cleanly \(exit\(1\)\)", evidence)
        self.assertRegex((out / "toc.xml").read_text(encoding="utf-8"), r'return-exit-status="1"', evidence)

    def test_an_engine_that_crashes_is_an_error(self) -> None:
        code, answer, _, evidence = self.record("--crash", "1")
        self.assertEqual(code, 2, evidence)
        self.assertRegex(answer.get("error", ""), r"did not exit cleanly \(", evidence)

    def test_an_engine_stopped_at_the_time_limit_gives_a_report(self) -> None:
        code, answer, _, evidence = self.record("--pause", "40", seconds=3)
        self.assertEqual((code, answer.get("ok")), (0, True), evidence)
        self.assertGreater(answer["ssd"]["reads"], 0, evidence)

    def test_a_clean_run_reports_what_the_trace_has(self) -> None:
        code, answer, out, evidence = self.record("--gpu", "20")
        tables = set(re.findall(r'schema="([^"]+)"', (out / "toc.xml").read_text(encoding="utf-8")
                                if (out / "toc.xml").is_file() else ""))
        self.assertTrue(tables, "no table of contents" + evidence)

        # stream-profile takes a table that is not there from the missing schema element.
        export = subprocess.run(["xcrun", "xctrace", "export", "--input", str(out / "stream.trace"), "--xpath",
                                 '/trace-toc/run[1]/data/table[@schema="no-such-table"]'],
                                capture_output=True, text=True, timeout=60)
        self.assertTrue(export.returncode or "<schema" not in export.stdout,
                        f"rc={export.returncode}\n{_shorten(export.stdout + export.stderr)}{evidence}")

        if "metal-gpu-intervals" not in tables:
            self.assertEqual(code, 2, evidence)
            self.assertIn("gave no metal-gpu-intervals table", answer.get("error", ""), evidence)
            return
        self.assertEqual((code, answer.get("ok")), (0, True), evidence)
        dispatched = int((self.root / "engine.gpu").read_text(encoding="utf-8"))
        recorded = _table(out / "gpu-intervals.xml", r"\bengine\b")[0]
        if dispatched and recorded:
            self.assertGreater(answer["critical_path"]["gpu_busy_ms"], 0, evidence)
        else:
            print(f"\n[macOS tools] NOT CHECKED: GPU activity in a trace ({dispatched} dispatches done, "
                  f"{recorded} intervals recorded)", file=sys.stderr)
            self.assertEqual(answer["critical_path"]["gpu_busy_ms"], 0, evidence)

        found = {finding.get("category") for finding in answer["findings"]}
        self.assertEqual("ssd_unavailable" in found, "syscall" not in tables, evidence)
        if "syscall" in tables:
            self.assertGreaterEqual(answer["ssd"]["reads"], 50, "the engine reads a file 50 times" + evidence)
            # Until the sizes are read from the real table, the report has to say that they are missing.
            self.assertEqual("ssd_sizes_unavailable" in found, not answer["ssd"]["read_mb"], evidence)


if __name__ == "__main__":
    unittest.main()
