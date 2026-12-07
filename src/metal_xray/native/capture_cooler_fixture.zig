const std = @import("std");
const metal = @import("src/metal.zig");
const fills = @import("src/fill_marks.zig");
const options = @import("capture_fixture_options.zig");
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn modeIs(expected: []const u8) bool {
    const mode = getenv("METAL_XRAY_COOLER_FIXTURE_MODE") orelse return false;
    return std.mem.eql(u8, std.mem.span(mode), expected);
}

pub fn main() !void {
    const dev = try metal.device();
    if (modeIs("touch")) dev.touchSync();
    const lib = try dev.load(options.metallib);
    defer lib.release();
    const flags = [_]metal.Flag{.{ .index = 7, .value = true }};
    const ints = [_]metal.IntConstant{.{ .index = 8, .value = 7 }};
    const archive = try dev.newBinaryArchive(null);
    defer archive.release();
    const pipe = if (modeIs("archive")) blk: {
        try dev.addComputeToArchive(archive, lib, "capture_cooler_fixture", &flags, &ints);
        break :blk try dev.pipelineFromArchive(archive, lib, "capture_cooler_fixture", &flags, &ints, false);
    } else try dev.pipelineOfConstants(lib, "capture_cooler_fixture", &flags, &ints);
    defer pipe.release();
    const buffer = try dev.alloc(48);
    defer buffer.release();
    const data: []u32 = @alignCast(std.mem.bytesAsSlice(u32, buffer.bytes()));
    @memset(data, 0);
    for (0..4) |i| data[i] = @intCast(i + 1);
    const fill_base = @intFromPtr(data.ptr);
    if (modeIs("fill") or modeIs("filled")) {
        fills.add(fill_base, 48);
        if (modeIs("filled")) {
            fills.remove(fill_base);
            fills.remove(fill_base); // An unmatched removal must not end another fill.
        }
    }
    defer if (modeIs("fill") or modeIs("mid-fill")) fills.remove(fill_base);

    var recorder: metal.Recorder = .{};
    defer recorder.cmds.deinit(std.heap.c_allocator);
    defer recorder.binds.deinit(std.heap.c_allocator);
    defer recorder.byte_recs.deinit(std.heap.c_allocator);
    defer recorder.arena.deinit(std.heap.c_allocator);
    defer recorder.order.deinit(std.heap.c_allocator);
    defer recorder.counts.deinit(std.heap.c_allocator);
    const fence = try dev.fence();
    defer fence.release();
    var producer: ?metal.Committed = null;
    defer if (producer) |p| p.release();
    if (modeIs("fence")) {
        @memset(data[0..4], 0);
        const initialize = try dev.pipelineOf(lib, "capture_cooler_initialize");
        defer initialize.release();
        const before = dev.begin();
        before.pipeline(initialize);
        before.buffer(buffer, 0, 0);
        before.dispatch(.{ .x = 4 }, .{ .x = 4 });
        before.updateFence(fence);
        producer = before.commit();
    }
    var pass = if (modeIs("concurrent") or modeIs("event") or modeIs("fence")) dev.beginConcurrent(&recorder) else dev.begin();
    const event = try dev.sharedEvent();
    defer event.release();
    if (modeIs("event")) {
        event.setSignaledValue(1);
        pass.waitSharedEvent(event, 1);
    }
    pass.pipeline(pipe);
    pass.buffer(buffer, 0, 0);
    pass.buffer(buffer, 16, 1);
    pass.constant(@as(u32, 3), 2);
    pass.dispatch(.{ .x = 4 }, .{ .x = 4 });
    if (modeIs("mid-fill")) fills.add(fill_base, 48);
    recorder.next_level = 1;
    pass.buffer(buffer, 16, 0);
    pass.buffer(buffer, 32, 1);
    pass.constant(@as(u32, 5), 2);
    pass.dispatchGroups(.{ .x = 1 }, .{ .x = 4 });
    _ = pass.replay();
    // Cooler applies its same-queue fence waits after Recorder.replay, too.
    if (modeIs("fence")) pass.waitFence(fence);
    if (modeIs("discard")) {
        pass.discard();
        return;
    }
    const committed = if (modeIs("event")) pass.commitSignal(.{ .ev = event, .val = 2 }) else pass.commit();
    try committed.wait();
    for (0..4) |i| {
        if (data[i] != i + 1 or data[4 + i] != i + 11 or data[8 + i] != i + 23)
            return error.WrongCoolerResult;
    }
}
