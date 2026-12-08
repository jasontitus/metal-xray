"""Behavioral producer tests; real Zig/Metal integration is explicitly opt-in.

METAL_XRAY_TEST_SUSHI_ROOT=/path/to/sushi enables the bounded real-engine fixture.
It imports the transformed Metal boundary, not a replacement backend, and never
builds or changes the installed engine. No model, daemon, or full metallib needed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from metal_xray.capture_cooler import instrumentation
from metal_xray.capture import NATIVE, build_capture_tools, capture_command, replay_capture, validate_capture


# This is an ABI observation sink for tests, not a capture implementation. GPU
# results below still come from the unmodified Cooler dispatches on real Metal.
_SINK = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int metal_xray_capture_needs_host_quiesce(void) { return 0; }
void metal_xray_capture_event(const char *event, const void *object, const void *related,
                              const char *json, const void *bytes, size_t length) {
    printf("{\"event\":\"%s\",\"object\":\"%p\",\"related\":\"%p\",\"json\":%s,\"hex\":\"",
           event, object, related, json ? json : "{}");
    for (size_t i = 0; i < length; ++i) printf("%02x", ((const unsigned char *)bytes)[i]);
    puts("\"}");
}
'''


class TestCoolerRevisionGate(unittest.TestCase):
    def test_unknown_revision_refuses_without_writing_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            boundary = root / "src/metal.zig"
            boundary.write_text("pub fn dispatch() void {}\n")
            before = boundary.read_bytes()
            with self.assertRaisesRegex(ValueError, "unsupported Cooler source revision"):
                instrumentation(root, str(root / "capture_hook.h"))
            self.assertEqual(before, boundary.read_bytes())
            self.assertFalse((root / "lib").exists())

    def test_relative_or_multiline_hook_path_refuses(self) -> None:
        for header in ("capture_hook.h", "/tmp/a\nheader.h", "/tmp/a\x00header.h"):
            with self.subTest(header=header):
                with self.assertRaisesRegex(ValueError, "absolute single-line"):
                    instrumentation(Path("unused"), header)


@unittest.skipUnless(shutil.which("clang"), "C compiler is absent")
class TestCoolerABIEncoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory(prefix="cooler-abi-")
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        cls.binary = root / "events"
        source = root / "events.c"
        source.write_text(_SINK + '\n#define mxray_event metal_xray_capture_event\n' +
                          '#include ' + json.dumps(str(NATIVE / "capture_cooler_hook.h")) + '\n' + r'''
int main(int argc, char **argv) {
    void *encoder = (void *)(uintptr_t)1, *buffer = (void *)(uintptr_t)2;
    mxray_cooler_library(buffer, argv[1]);
    mxray_cooler_buffer(encoder, buffer, (size_t)1 << 40, 3);
    mxray_cooler_buffer(encoder, NULL, 0, 3);
    unsigned char bytes[] = {0, 255, 34, 10};
    mxray_cooler_bytes(encoder, bytes, sizeof(bytes), 4);
    bytes[1] = 0;
    mxray_cooler_threadgroup(encoder, 4096, 2);
    mxray_cooler_dispatch(encoder, "threads", 17, 2, 3, 8, 1, 1);
    mxray_cooler_dispatch(encoder, "threadgroups", 3, 2, 1, 8, 1, 1);
    if (mxray_cooler_enabled()) {
        mxray_cooler_json j = mxray_cooler_pipeline_begin("quoted\"\\\nfunction", 2);
        unsigned char flag = 1;
        int32_t integer = -17;
        mxray_cooler_constant(&j, 7, 53, &flag, sizeof(flag));
        mxray_cooler_constant(&j, 8, 29, &integer, sizeof(integer));
        mxray_cooler_pipeline_end(&j, encoder, buffer);
    }
    return 0;
}
''')
        subprocess.run([shutil.which("clang"), "-std=c11", "-D_DARWIN_C_SOURCE", "-D_XOPEN_SOURCE=700",
                        str(source), "-o", str(cls.binary)], check=True, capture_output=True, timeout=20)
        cls.library = root / 'library "quoted".metallib'
        cls.library.write_bytes(b"path fixture")

    def run_events(self, enabled: bool = True) -> list[dict]:
        env = os.environ.copy()
        env.pop("METAL_XRAY_CAPTURE_LIBRARY", None)
        if enabled:
            env["METAL_XRAY_CAPTURE_LIBRARY"] = "test-observation-sink"
        result = subprocess.run([str(self.binary), str(self.library)], env=env,
                                check=True, text=True, capture_output=True, timeout=5)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_exact_constants_alias_offsets_inline_bytes_and_dispatch_kinds(self) -> None:
        rows = self.run_events()
        self.assertEqual(rows[0]["json"]["path"], str(self.library.resolve()))
        bindings = [r for r in rows if r["event"] == "set_buffer"]
        self.assertEqual(bindings[0]["json"], {"index": 3, "offset": 1 << 40})
        self.assertNotEqual(bindings[0]["related"], bindings[1]["related"])
        inline = next(r for r in rows if r["event"] == "set_bytes")
        self.assertEqual(inline["hex"], "00ff220a")
        tg = next(r for r in rows if r["event"] == "set_threadgroup")
        self.assertEqual(tg["json"], {"index": 2, "length": 4096})
        dispatches = [r["json"] for r in rows if r["event"] == "dispatch_begin"]
        self.assertEqual(dispatches, [
            {"kind": "threads", "grid": [17, 2, 3], "threads": [8, 1, 1]},
            {"kind": "threadgroups", "grid": [3, 2, 1], "threads": [8, 1, 1]},
        ])
        pipeline = next(r["json"] for r in rows if r["event"] == "pipeline")
        self.assertEqual(pipeline["function"], 'quoted"\\\nfunction')
        self.assertEqual(pipeline["constants"], [
            {"index": 7, "type": 53, "hex": "01"},
            {"index": 8, "type": 29, "hex": (-17).to_bytes(4, os.sys.byteorder, signed=True).hex()},
        ])

    def test_disabled_capture_emits_nothing(self) -> None:
        self.assertEqual(self.run_events(False), [])


@unittest.skipUnless(platform.system() == "Darwin" and os.environ.get("METAL_XRAY_TEST_SUSHI_ROOT"),
                     "set METAL_XRAY_TEST_SUSHI_ROOT for real Cooler/Metal fixture")
class TestRealCoolerInstrumentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source_root = Path(os.environ["METAL_XRAY_TEST_SUSHI_ROOT"]).resolve()
        zig = cls.source_root / ".zig-toolchain/zig"
        if not zig.is_file() or not shutil.which("xcrun"):
            raise unittest.SkipTest("Sushi pinned Zig or Xcode is absent")
        cls.temp = tempfile.TemporaryDirectory(prefix="cooler-metal-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        replacements = instrumentation(cls.source_root, str(NATIVE / "capture_hook.h"))
        cls.original_hashes = {
            name: hashlib.sha256((cls.source_root / name).read_bytes()).hexdigest()
            for name in replacements if (cls.source_root / name).is_file()
        }
        for name, source in replacements.items():
            target = cls.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source)
        for relative in ("src/metallib_path.zig", "src/tensor/metallib_spec.zig", "src/tensor/chains.zig"):
            destination = cls.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cls.source_root / relative, destination)
        fixture = cls.root / "fixture.zig"
        shutil.copyfile(NATIVE / "capture_cooler_fixture.zig", fixture)
        air = cls.root / "fixture.air"
        cls.metallib = cls.root / "fixture.metallib"
        sdk = subprocess.run(["xcrun", "--show-sdk-path"], check=True, text=True,
                             capture_output=True, timeout=5).stdout.strip()
        commands = [
            ["xcrun", "-sdk", "macosx", "metal", "-c", str(NATIVE / "capture_cooler_fixture.metal"), "-o", str(air)],
            ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(cls.metallib)],
        ]
        for command in commands:
            subprocess.run(command, check=True, stdout=subprocess.PIPE, timeout=30)
        (cls.root / "capture_fixture_options.zig").write_text(
            "pub const metallib: [:0]const u8 = " + json.dumps(str(cls.metallib)) + ";\n")
        cls.binary = cls.root / "fixture"
        subprocess.run([str(zig), "build-exe", str(fixture),
                        str(cls.root / "lib/metal_xray_capture_cooler.c"),
                        "-O", "ReleaseFast", "-lc", "-lobjc",
                        "-framework", "Foundation", "-framework", "Metal", "--sysroot", sdk,
                        "-F", "/System/Library/Frameworks", "-L", "/usr/lib",
                        "-I", str(cls.root / "lib"), "-femit-bin=" + str(cls.binary)],
                       check=True, stdout=subprocess.PIPE, timeout=60)
        sink = cls.root / "sink.c"
        sink.write_text(_SINK)
        cls.sink = cls.root / "sink.dylib"
        subprocess.run(["xcrun", "clang", "-dynamiclib", str(sink), "-o", str(cls.sink)],
                       check=True, stdout=subprocess.PIPE, timeout=20)

    def events(self, mode: str) -> list[dict]:
        env = os.environ.copy()
        env.update(METAL_XRAY_CAPTURE_LIBRARY=str(self.sink), METAL_XRAY_COOLER_FIXTURE_MODE=mode)
        result = subprocess.run([str(self.binary)], env=env, check=True, text=True,
                                capture_output=True, timeout=15)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_real_metallib_specialization_and_persistent_bindings(self) -> None:
        for mode in ("serial", "concurrent", "archive", "fence"):
            with self.subTest(mode=mode):
                all_rows = self.events(mode)
                encoder = [r for r in all_rows if r["event"] == "encoder"][-1]
                start = all_rows.index(encoder)
                rows = [r for i, r in enumerate(all_rows) if r["object"] == encoder["object"]
                        or r["event"] in ("pipeline", "library_file")
                        or (r["event"] == "unsupported" and i >= start)]
                self.assertEqual(encoder["json"].get("concurrent", False), mode in ("concurrent", "fence"))
                self.assertEqual(encoder["json"]["backend"], "sushi-cooler")
                self.assertFalse([r for r in rows if r["event"] == "unsupported"])
                pipeline = next(r for r in rows if r["event"] == "pipeline")
                self.assertEqual(pipeline["json"]["constants"], [
                    {"index": 7, "type": 53, "hex": "01"}, {"index": 8, "type": 29, "hex": "07000000"}])
                library = next(r for r in rows if r["event"] == "library_file")
                self.assertEqual(library["object"], pipeline["related"])
                self.assertEqual(library["json"]["path"], str(self.metallib.resolve()))
                dispatches = [r for r in rows if r["event"] == "dispatch_begin"]
                self.assertEqual([r["json"]["kind"] for r in dispatches], ["threads", "threadgroups"])
                self.assertEqual([r["json"]["grid"] for r in dispatches], [[4, 1, 1], [1, 1, 1]])
                bindings = [r for r in rows if r["event"] == "set_buffer"]
                self.assertEqual(len({r["related"] for r in bindings}), 1)
                self.assertEqual([r["json"]["offset"] for r in bindings], [0, 16, 16, 32])
                self.assertEqual([r["hex"] for r in rows if r["event"] == "set_bytes"], ["03000000", "05000000"])
                self.assertEqual(len([r for r in rows if r["event"] == "set_pipeline"]), 1)
                sequence = [r["event"] for r in rows if r["event"] in ("dispatch_begin", "dispatch_end", "encoder_end")]
                self.assertEqual(sequence, ["dispatch_begin", "dispatch_end", "dispatch_begin", "dispatch_end", "encoder_end"])
                if mode == "fence":
                    update = next(r for r in all_rows if r["event"] == "fence_update")
                    wait = next(r for r in rows if r["event"] == "fence_wait")
                    self.assertEqual(update["related"], wait["related"])
                    self.assertNotEqual(update["object"], wait["object"])
                    self.assertGreater(rows.index(wait), max(
                        i for i, r in enumerate(rows) if r["event"] == "dispatch_end"))
        for name, digest in self.original_hashes.items():
            self.assertEqual(hashlib.sha256((self.source_root / name).read_bytes()).hexdigest(), digest)

    def test_deferred_recorder_retains_hosted_request_and_rejects_mixed_owners(self) -> None:
        rows = self.events("request")
        contexts = [row["json"] for row in rows
                    if row["event"] in ("request_context", "request_context_encoder")]
        self.assertTrue(contexts)
        self.assertTrue(all(context == {
            "verified": True, "id": "hosted", "phase": "decode",
            "token_position": 7, "batch_size": 1, "cache": {"cached_tokens": 12},
        } for context in contexts))
        self.assertEqual(len([row for row in rows if row["event"] == "dispatch_begin"]), 2)
        mixed = self.events("mixed-request")
        self.assertTrue(any(row["event"] == "unsupported" and
                            "mixed request scopes" in row["json"]["reason"] for row in mixed))
        self.assertTrue(all(row["json"] == {"verified": False} for row in mixed
                            if row["event"] in ("request_context", "request_context_encoder")))

    def test_real_capture_and_replay_serial_concurrent_and_fenced_chain(self) -> None:
        expected = b"".join(n.to_bytes(4, "little") for n in
                            (*range(1, 5), *range(11, 15), *range(23, 27)))
        initial = b"".join(n.to_bytes(4, "little") for n in range(1, 5)) + bytes(32)
        with patch.dict(os.environ, {"METAL_XRAY_CACHE_DIR": str(self.root / "capture-tools")}):
            build_capture_tools()
            for mode in ("serial", "concurrent", "archive", "fence", "touch", "filled"):
                with self.subTest(mode=mode), patch.dict(
                    os.environ, {"METAL_XRAY_COOLER_FIXTURE_MODE": mode}
                ):
                    report = capture_command(
                        [str(self.binary)], self.root / ("real-" + mode),
                        backend="sushi-cooler", match="capture_cooler_fixture",
                        dispatches=2, max_bytes=1 << 20, timeout=15,
                    )
                    self.assertTrue(report["ok"], report)
                    bundle = Path(report["bundle"])
                    capture = validate_capture(bundle)
                    self.assertEqual(capture["backend"], "sushi-cooler")
                    self.assertEqual(capture["scope"]["scheduling"], "serialized_single_encoder")
                    self.assertEqual([step["kind"] for step in capture["steps"]],
                                     ["threads", "threadgroups"])
                    self.assertEqual(len(capture["buffers"]), 1)
                    buffer = capture["buffers"][0]
                    self.assertEqual(buffer["size_bytes"], 48)
                    self.assertEqual((bundle.parent / buffer["initial"]["path"]).read_bytes(), initial)
                    self.assertEqual((bundle.parent / buffer["expected"]["path"]).read_bytes(), expected)
                    replay = replay_capture(bundle)
                    self.assertTrue(replay["ok"], replay)
                    self.assertTrue(replay["correctness_eligible"], replay)
                    self.assertEqual(replay["steps_replayed"], 2)
                    self.assertEqual(replay["bytes_checked"], 48)
                    self.assertEqual(replay["mismatch_count"], 0)

    def test_host_fill_admission_rejects_preexisting_and_mid_window_fills(self) -> None:
        with patch.dict(os.environ, {"METAL_XRAY_CACHE_DIR": str(self.root / "capture-tools")}):
            for mode in ("fill", "mid-fill"):
                with self.subTest(mode=mode), patch.dict(
                    os.environ, {"METAL_XRAY_COOLER_FIXTURE_MODE": mode}
                ):
                    output = self.root / ("rejected-" + mode)
                    report = capture_command(
                        [str(self.binary)], output, backend="sushi-cooler",
                        match="capture_cooler_fixture", dispatches=2,
                        max_bytes=1 << 20, timeout=15,
                    )
                    self.assertFalse(report["ok"], report)
                    self.assertFalse((output / "capture/capture.json").exists())
                    failure = json.loads((output / "capture/failure.json").read_text())
                    self.assertIn("fill", json.dumps(failure).lower())

    def test_external_event_dependency_and_discard_are_not_silently_omitted(self) -> None:
        rows = self.events("event")
        encoder = next(r for r in rows if r["event"] == "encoder")
        unsupported = [r for r in rows if r["event"] == "unsupported"
                       and "host buffer access" not in r["json"]["reason"]]
        self.assertEqual(len(unsupported), 3)
        self.assertEqual([r["object"] for r in unsupported[1:]], [encoder["related"], encoder["related"]])
        rows = self.events("discard")
        unsupported = [r for r in rows if r["event"] == "unsupported"
                       and "host buffer access" not in r["json"]["reason"]]
        self.assertEqual(len(unsupported), 1)
        self.assertIn("discarded", unsupported[0]["json"]["reason"])




@unittest.skipUnless(platform.system() == "Darwin" and os.environ.get("METAL_XRAY_TEST_COOLER_CORE_FIXTURE"),
                     "set METAL_XRAY_TEST_COOLER_CORE_FIXTURE to the isolated actual-core test binary")
class TestCoolerCachedHostWrites(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.binary = Path(os.environ["METAL_XRAY_TEST_COOLER_CORE_FIXTURE"]).resolve()
        cls.temp = tempfile.TemporaryDirectory(prefix="cooler-host-write-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.metallib = cls.root / "fixture.metallib"
        air = cls.root / "fixture.air"
        subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-c",
                        str(NATIVE / "capture_cooler_fixture.metal"), "-o", str(air)],
                       check=True, stdout=subprocess.PIPE, timeout=30)
        subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(cls.metallib)],
                       check=True, stdout=subprocess.PIPE, timeout=30)

    def test_unconfigured_actual_from_host_preserves_engine_values(self) -> None:
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("METAL_XRAY_CAPTURE_")}
        env["METAL_XRAY_COOLER_CORE_METALLIB"] = str(self.metallib)
        subprocess.run([str(self.binary)], env=env, check=True, capture_output=True, timeout=15)

    def test_actual_from_host_quiesces_pending_whole_arena_capture(self) -> None:
        with patch.dict(os.environ, {"METAL_XRAY_COOLER_CORE_METALLIB": str(self.metallib),
                                     "METAL_XRAY_CACHE_DIR": str(self.root / "tools")}):
            report = capture_command([str(self.binary)], self.root / "complete",
                                     backend="sushi-cooler", match="capture_cooler_fixture",
                                     dispatches=1, max_bytes=1 << 20, timeout=15)
            self.assertTrue(report["ok"], report)
            capture = validate_capture(Path(report["bundle"]))
            self.assertEqual(len(capture["buffers"]), 1)
            replay = replay_capture(Path(report["bundle"]))
            self.assertTrue(replay["ok"], replay)
            self.assertTrue(replay["correctness_eligible"], replay)
            self.assertEqual(replay["mismatch_count"], 0)
            self.assertEqual(replay["bytes_checked"], capture["buffers"][0]["size_bytes"])

    def test_actual_from_host_rejects_window_crossing_cpu_write(self) -> None:
        output = self.root / "incomplete"
        with patch.dict(os.environ, {"METAL_XRAY_COOLER_CORE_METALLIB": str(self.metallib),
                                     "METAL_XRAY_CACHE_DIR": str(self.root / "tools")}):
            report = capture_command([str(self.binary)], output,
                                     backend="sushi-cooler", match="capture_cooler_fixture",
                                     dispatches=2, max_bytes=1 << 20, timeout=15)
        self.assertFalse(report["ok"], report)
        self.assertFalse((output / "capture/capture.json").exists())
        failure = json.loads((output / "capture/failure.json").read_text())
        self.assertIn("incomplete", failure["error"])


if __name__ == "__main__":
    unittest.main()
