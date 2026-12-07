// Install as capture_host_fixture.zig in the isolated instrumented Sushi tree.
// Compile as a Zig test root with that tree's ordinary linked module dependencies.
const std = @import("std");
const core = @import("src/tensor/core.zig");
const metal = @import("src/metal.zig");
const mxray = @import("src/metal_xray_capture_cooler.zig");
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "capture cached host write drains the actual Cooler arena" {
    const path = getenv("METAL_XRAY_COOLER_CORE_METALLIB") orelse return error.MissingFixtureMetallib;
    const dev = try metal.device();
    const lib = try dev.load(std.mem.span(path));
    defer lib.release();
    const pipe = try dev.pipelineOfConstants(lib, "capture_cooler_fixture",
        &.{.{ .index = 7, .value = true }}, &.{.{ .index = 8, .value = 7 }});
    defer pipe.release();
    try core.arenaFor(.{ .g = 4096, .h = 4096, .replicas = 2, .alignment = 256, .guard = 0 });
    try core.beginNarrow();
    defer core.abortNarrow();
    const input = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 1, 2, 3, 4 }), .uint32, &.{4});
    defer core.release(input);
    const output = try core.fresh(.uint32, &.{4});
    defer core.release(output);
    const p = try core.pass();
    p.pipeline(pipe);
    core.bind(p, input, 0);
    core.bindOut(p, output, 1);
    p.constant(@as(u32, 3), 2);
    core.dispatch(p, .{ .x = 4 }, .{ .x = 4 });
    // Encode the real scheduler's recorder without submitting: pending capture
    // is deterministic, and only fromHost's engine-owned drain can complete it.
    const state = try core.test_hooks.getState();
    _ = state.sched.pass.?.replay();
    if (mxray.mxray_cooler_enabled() != 0)
        try std.testing.expectEqual(@as(c_int, 1), mxray.mxray_cooler_needs_host_quiesce());
    const host = try core.fromHost(std.mem.asBytes(&@as(u32, 99)), .uint32, &.{});
    defer core.release(host);
    try std.testing.expectEqual(input.store.buffer.raw, host.store.buffer.raw);
    core.close();
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13, 14 },
        @alignCast(std.mem.bytesAsSlice(u32, try core.hostRead(output))));
    try std.testing.expectEqual(@as(u32, 99),
        @as(*align(1) const u32, @ptrCast(host.store.ptr)).*);
}
