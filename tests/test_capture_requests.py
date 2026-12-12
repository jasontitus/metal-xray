"""Compile the production admission helper against the production C context ABI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from metal_xray import capture_requests


class TestRequestAdmissionABI(unittest.TestCase):
    def test_json_identity_owned_across_nested_phase_and_background_scopes(self) -> None:
        zig_env = os.environ.get("METAL_XRAY_TEST_ZIG", "").strip()
        has_zig = False
        if zig_env:
            try:
                has_zig = Path(zig_env).is_file()
            except OSError:
                has_zig = False
        compiler = zig_env if has_zig else shutil.which("zig")
        if not compiler:
            self.skipTest("Zig compiler unavailable")
        native = Path(capture_requests.__file__).parent / "native"
        with tempfile.TemporaryDirectory(prefix="request-admission-") as temp:
            root = Path(temp)
            (root / "request.zig").write_text(capture_requests._ZIG)
            (root / "events.c").write_text(r'''
#include <stdio.h>
#include <stddef.h>
void mxray_event(const char *event, const void *object, const void *related,
                 const char *json, const void *bytes, size_t length) {
    (void)object; (void)related; (void)bytes; (void)length;
    printf("{\"event\":\"%s\",\"context\":%s}\n", event, json);
}
#define MXRAY_REQUEST_IMPLEMENTATION
#include ''' + json.dumps(str(native / "capture_request.h"), ensure_ascii=False) + '\n')
            (root / "fixture.zig").write_text(r'''
const std = @import("std");
const request = @import("request.zig");
extern fn mxray_request_bind(object: ?*const anyopaque, encoder: c_int) void;
pub fn main() !void {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.heap.page_allocator,
        "{\"metal_xray_request_id\":\"客户-\\\"\\\\\\n\"}", .{});
    const id = request.parse(parsed.value.object);
    parsed.deinit(); // The admitted identity must not borrow the JSON arena.
    const Gen = struct { spec_disabled_runtime: bool, mtp_attempted: u64, mtp_accepted_tokens: u64 };
    var slot = .{ .sampling = .{ .metal_xray_request = id }, .completion_tokens = @as(u64, 9),
        .cached_tokens = @as(u64, 17), .enable_mtp = true, .enable_drafter = false,
        .legacy_gen = @as(?Gen, .{ .spec_disabled_runtime = false, .mtp_attempted = 8, .mtp_accepted_tokens = 5 }) };
    request.begin(&slot, "decode", 1);
    mxray_request_bind(null, 0);
    request.begin(&slot, "prefill", 1);
    mxray_request_bind(null, 0);
    request.end();
    mxray_request_bind(null, 0);
    request.begin(&slot, "decode", 2); // A batch cannot be attributed to its first row.
    mxray_request_bind(null, 0);
    request.end();
    request.end();
    mxray_request_bind(null, 0);
}
''')
            binary = root / "fixture"
            result = subprocess.run([compiler, "build-exe", str(root / "fixture.zig"),
                                     str(root / "events.c"), "-lc", "-O", "ReleaseFast",
                                     "--cache-dir", str(root / "zig-cache"),
                                     "--global-cache-dir", str(root / "zig-global-cache"),
                                     "-femit-bin=" + str(binary)], capture_output=True, text=True, timeout=40)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            env = dict(os.environ, METAL_XRAY_CAPTURE_LIBRARY="observation-sink")
            result = subprocess.run([str(binary)], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line)["context"] for line in result.stdout.splitlines()]
            expected = {"verified": True, "id": '客户-"\\\n', "phase": "decode",
                        "token_position": 9, "batch_size": 1, "cache": {"cached_tokens": 17},
                        "speculation": {"admitted_mtp": True, "admitted_drafter": False,
                                        "runtime_disabled": False, "mtp_attempted_before_tick": 8,
                                        "mtp_accepted_tokens_before_tick": 5}}
            self.assertEqual(rows, [expected, {"verified": True, "id": expected["id"],
                                              "phase": "prefill", "batch_size": 1},
                                    expected, {"verified": False}, {"verified": False}])
            env.pop("METAL_XRAY_CAPTURE_LIBRARY")
            result = subprocess.run([str(binary)], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual((result.returncode, result.stdout), (0, ""))
