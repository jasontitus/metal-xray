"""Version-checked instrumentation of Sushi Cooler's actual Zig/Metal boundary.

The returned files belong in an isolated Sushi source copy. The reviewed build
overlay links the generated C shim into the engine and its affected test modules.
No MLX routing, shader source, or original dispatch calls are changed.
Concurrent encoders are identified for the runtime's diagnostic barriers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from . import capture_requests


# A boundary revision is audited as a unit, including its RDMA and host-fill paths.
# Unknown revisions must be reviewed, not patched by best-effort string matching.
_SUPPORTED_LEGACY = {
    "src/metal.zig": "eb8e7ea59ff43c540c558d6d3f0f64eea0a0bc3fba3e9d344a68b05ea9740963",
    "src/tensor/pass.zig": "9bbc2d9ad6d1bff9f4c683a32c94540971c8af818fb11c07a8a41bb1f6259593",
    "src/fill_marks.zig": "0bf54ac21246f646450d4d3b9805fb477dc79a1254bdbcc82fbac1388fa8a7c5",
    "src/tensor/core.zig": "3efe501628d253018711cc8f235e8b2e6045bb27f101f7218051997da33ca969",
}
_SUPPORTED_MAIN_475C = {
    "src/metal.zig": "2fddbd5d6f67feebe939ef8d0466c54ad7b7860480b14120fe360f80bb6620f4",
    "src/tensor/pass.zig": "8653cc653236c635666a39061787fd568caaa1ede3666a837e7e51ec6a38d4be",
    "src/fill_marks.zig": "0bf54ac21246f646450d4d3b9805fb477dc79a1254bdbcc82fbac1388fa8a7c5",
    "src/tensor/core.zig": "c4900e6406f962a4f170f2e123e4b7656c871748594042d40a0b41728d69ec33",
}
_SUPPORTED = _SUPPORTED_LEGACY
_SUPPORTED_REVISIONS = (
    ("legacy", _SUPPORTED_LEGACY, {
        "9f7a8cab1307aae541b39a4300c7234abd1e53749fd3263e5cb7f4311f982350",
        "0810c2750b0e58a995e4709a88ab6e94175becac9c436ca1a08fa2d7eeb2a501",
    }),
    ("main-475c41c6", _SUPPORTED_MAIN_475C, {
        "99e227bbab857608182cfbd4544f37af30eb219a62a5f854917af9ee808fc2c6",
    }),
)
_BUILD_HASHES = {h for _, _, hashes in _SUPPORTED_REVISIONS for h in hashes}
_IMPORT = 'const mxray = @import("metal_xray_capture_cooler.zig");\n'

_C_ABI = r'''
#define MXRAY_COOLER_API
#include "metal_xray_capture_cooler.h"
#define MXRAY_REQUEST_IMPLEMENTATION
#include "capture_request.h"
void mxray_cooler_event(const char *event, const void *object, const void *related,
                        const char *json, const void *bytes, size_t length) {
    mxray_event(event, object, related, json, bytes, length);
}
int mxray_cooler_needs_host_quiesce(void) {
    return mxray_capture_needs_host_quiesce();
}
'''

_ZIG_ABI = r'''
pub const mxray_cooler_json = extern struct {
    text: ?[*]u8,
    used: usize,
    capacity: usize,
};
pub extern fn mxray_cooler_event(event: [*:0]const u8, object: ?*const anyopaque,
    related: ?*const anyopaque, json: ?[*:0]const u8, bytes: ?*const anyopaque, length: usize) void;
pub const mxray_event = mxray_cooler_event;
pub extern fn mxray_cooler_enabled() c_int;
pub extern fn mxray_cooler_needs_host_quiesce() c_int;
pub extern fn mxray_request_bind(object: ?*const anyopaque, encoder: c_int) void;
pub extern fn mxray_request_current() [*:0]const u8;
pub extern fn mxray_request_set(json: [*:0]const u8) void;
pub extern fn mxray_cooler_unsupported(encoder: ?*const anyopaque, reason: [*:0]const u8) void;
pub extern fn mxray_cooler_library(library: ?*const anyopaque, path: [*:0]const u8) void;
pub extern fn mxray_cooler_pipeline_begin(name: [*:0]const u8, constants: usize) mxray_cooler_json;
pub extern fn mxray_cooler_constant(json: *mxray_cooler_json, index: usize, kind: c_uint,
    value: *const anyopaque, size: usize) void;
pub extern fn mxray_cooler_pipeline_end(json: *mxray_cooler_json, pipeline: ?*const anyopaque,
    library: ?*const anyopaque) void;
pub extern fn mxray_cooler_buffer(encoder: ?*const anyopaque, buffer: ?*const anyopaque,
    offset: usize, index: usize) void;
pub extern fn mxray_cooler_bytes(encoder: ?*const anyopaque, bytes: *const anyopaque,
    length: usize, index: usize) void;
pub extern fn mxray_cooler_threadgroup(encoder: ?*const anyopaque, length: usize, index: usize) void;
pub extern fn mxray_cooler_dispatch(encoder: ?*const anyopaque, kind: [*:0]const u8,
    gx: usize, gy: usize, gz: usize, tx: usize, ty: usize, tz: usize) void;
'''


def _replace(source: str, old: str, new: str, count: int = 1) -> str:
    if source.count(old) != count:
        raise ValueError("unsupported Cooler source structure: " + old.splitlines()[0])
    return source.replace(old, new)


_HOOKS = r'''
// Diagnostic capture observes the actual objc_msgSend boundary, including Recorder.replay.
pub fn mxrayCaptureUnsupported(encoder: id, reason: [:0]const u8) void {
    if (mxray.mxray_cooler_enabled() == 0) return;
    mxray.mxray_cooler_unsupported(encoder, reason.ptr);
}

fn mxrayBefore(target: id, comptime name: [:0]const u8, args: anytype) void {
    if (mxray.mxray_cooler_enabled() == 0) return;
    if (comptime std.mem.eql(u8, name, "setComputePipelineState:")) {
        mxray.mxray_event("set_pipeline", target, args[0], null, null, 0);
    } else if (comptime std.mem.eql(u8, name, "setBuffer:offset:atIndex:")) {
        mxray.mxray_cooler_buffer(target, args[0], args[1], args[2]);
    } else if (comptime std.mem.eql(u8, name, "setBytes:length:atIndex:")) {
        mxray.mxray_cooler_bytes(target, args[0], args[1], args[2]);
    } else if (comptime std.mem.eql(u8, name, "setThreadgroupMemoryLength:atIndex:")) {
        mxray.mxray_cooler_threadgroup(target, args[0], args[1]);
    } else if (comptime std.mem.eql(u8, name, "dispatchThreads:threadsPerThreadgroup:") or
        std.mem.eql(u8, name, "dispatchThreadgroups:threadsPerThreadgroup:")) {
        const kind = if (comptime std.mem.eql(u8, name, "dispatchThreads:threadsPerThreadgroup:")) "threads" else "threadgroups";
        mxray.mxray_request_bind(target, 1);
        mxray.mxray_cooler_dispatch(target, kind, args[0].x, args[0].y, args[0].z, args[1].x, args[1].y, args[1].z);
    } else if (comptime std.mem.eql(u8, name, "waitForFence:")) {
        mxray.mxray_event("fence_wait", target, args[0], null, null, 0);
    } else if (comptime std.mem.eql(u8, name, "updateFence:")) {
        mxray.mxray_event("fence_update", target, args[0], null, null, 0);
    } else if (comptime std.mem.eql(u8, name, "encodeWaitForEvent:value:") or std.mem.eql(u8, name, "encodeSignalEvent:value:")) {
        // Command-buffer dependencies can precede encoder creation or follow encoder_end.
        mxrayCaptureUnsupported(target, "{\"reason\":\"Cooler command-buffer shared-event dependency\"}");
    } else if (comptime std.mem.eql(u8, name, "setSignaledValue:")) {
        mxrayCaptureUnsupported(null, "{\"reason\":\"Cooler CPU shared-event signal\"}");
    } else if (comptime std.mem.eql(u8, name, "waitUntilSignaledValue:timeoutMS:")) {
        mxrayCaptureUnsupported(null, "{\"reason\":\"Cooler CPU shared-event wait\"}");
    } else if (comptime std.mem.eql(u8, name, "contents")) {
        mxrayCaptureUnsupported(null, "{\"reason\":\"Cooler host buffer access during capture\",\"scope\":\"active\"}");
    } else if (comptime std.mem.eql(u8, name, "blitCommandEncoder")) {
        mxray.mxray_event("external_command", target, null, null, null, 0);
    } else if (comptime std.mem.eql(u8, name, "setAddress:atIndex:") or
        std.mem.eql(u8, name, "setArgumentTable:") or
        std.mem.eql(u8, name, "waitForEvent:value:") or
        std.mem.eql(u8, name, "signalEvent:value:") or
        std.mem.eql(u8, name, "commit:count:") or
        std.mem.eql(u8, name, "commit:count:options:") or
        std.mem.eql(u8, name, "newMTL4CommandQueueWithDescriptor:error:") or
        std.mem.eql(u8, name, "beginCommandBufferWithAllocator:") or
        std.mem.eql(u8, name, "waitForFence:beforeEncoderStages:") or
        std.mem.eql(u8, name, "updateFence:afterEncoderStages:") or
        std.mem.eql(u8, name, "barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:") or
        std.mem.eql(u8, name, "barrierAfterQueueStages:beforeStages:visibilityOptions:")) {
        mxrayCaptureUnsupported(null, "{\"reason\":\"Cooler Metal 4 command path unsupported during capture\"}");
    }
}

fn mxrayAfter(target: id, comptime name: [:0]const u8, result: anytype) void {
    if (mxray.mxray_cooler_enabled() == 0) return;
    if (comptime std.mem.eql(u8, name, "computeCommandEncoder")) {
        mxray.mxray_request_bind(target, 0);
        mxrayCapabilities();
        mxray.mxray_event("encoder", result, target, "{\"backend\":\"sushi-cooler\"}", null, 0);
    } else if (comptime std.mem.eql(u8, name, "computeCommandEncoderWithDispatchType:")) {
        mxray.mxray_request_bind(target, 0);
        mxrayCapabilities();
        mxray.mxray_event("encoder", result, target, "{\"backend\":\"sushi-cooler\",\"concurrent\":true}", null, 0);
    } else if (comptime std.mem.eql(u8, name, "dispatchThreads:threadsPerThreadgroup:") or
        std.mem.eql(u8, name, "dispatchThreadgroups:threadsPerThreadgroup:")) {
        mxray.mxray_event("dispatch_end", target, null, null, null, 0);
    }
}

fn mxrayCapabilities() void {
    mxray.mxray_event("producer_capabilities", null, null,
        "{\"producer\":\"sushi-cooler\",\"protocol\":1,\"request_attribution\":true,\"coverage\":\"reviewed-source-only\",\"limitations\":[\"external-plugins-uncovered\",\"private-kernels-unknown\",\"shared-batches-unattributed\",\"captured-speculation-work-unknown\",\"non-chat-completion-endpoints-unattributed\"],\"request_id_max_bytes\":256}", null, 0);
}

fn mxrayPipeline(state: id, lib: Library, function: [:0]const u8, flags: []const Flag, ints: []const IntConstant) void {
    if (mxray.mxray_cooler_enabled() == 0) return;
    var j = mxray.mxray_cooler_pipeline_begin(function.ptr, flags.len + ints.len);
    // Metal keeps only the last assignment to each index, including int-over-bool.
    for (flags, 0..) |f, i| {
        var superseded = false;
        for (flags[i + 1..]) |later| if (later.index == f.index) { superseded = true; };
        for (ints) |later| if (later.index == f.index) { superseded = true; };
        if (!superseded) {
            const value: u8 = @intFromBool(f.value);
            mxray.mxray_cooler_constant(&j, f.index, 53, &value, 1);
        }
    }
    for (ints, 0..) |c, i| {
        var superseded = false;
        for (ints[i + 1..]) |later| if (later.index == c.index) { superseded = true; };
        if (!superseded) {
            const value = c.value;
            mxray.mxray_cooler_constant(&j, c.index, 29, &value, @sizeOf(i32));
        }
    }
    mxray.mxray_cooler_pipeline_end(&j, state, lib.raw);
}
'''


def instrumentation(source_root: Path, hook_header: str) -> dict[str, str]:
    """Return isolated-copy replacements; refuse unreviewed boundary revisions.

    Build with Sushi's pinned Zig 0.17.1 and the returned build.zig overlay.
    It links ``lib/metal_xray_capture_cooler.c`` using the existing module setup.
    Standalone fixtures need that C source, ``-I <copy>/lib -lc -lobjc
    -framework Foundation -framework Metal`` and the xcrun SDK sysroot.
    The C shim dynamically resolves the runtime; no capture-library link is
    needed. No files in source_root are written.
    """
    header = Path(hook_header)
    if not header.is_absolute() or any(c in hook_header for c in ('\x00', '\n', '\r')):
        raise ValueError("capture hook header must be an absolute single-line path")
    root = Path(source_root)
    metal_data = (root / "src/metal.zig").read_bytes()
    metal_hash = hashlib.sha256(metal_data).hexdigest()
    revision = None
    expected_map = None
    build_hashes = None
    for name, rev_map, rev_builds in _SUPPORTED_REVISIONS:
        if metal_hash == rev_map["src/metal.zig"]:
            revision = name
            expected_map = rev_map
            build_hashes = rev_builds
            break
    if revision is None:
        raise ValueError(f"unsupported Cooler source revision: src/metal.zig SHA256 {metal_hash}")
    files = {"src/metal.zig": metal_data.decode("utf-8")}
    for relative, expected in expected_map.items():
        if relative == "src/metal.zig":
            continue
        data = (root / relative).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"unsupported Cooler source revision: {relative} SHA256 {actual}")
        files[relative] = data.decode("utf-8")
    is_main_475c = revision == "main-475c41c6"
    metal = _replace(files["src/metal.zig"], 'const std = @import("std");\n',
                     'const std = @import("std");\n' + _IMPORT)
    original_send = '    return @call(.auto, f, .{ target, sel(name) } ++ args);'
    metal = _replace(metal, original_send,
                     '    mxrayBefore(target, name, args);\n'
                     '    const result = @call(.auto, f, .{ target, sel(name) } ++ args);\n'
                     '    mxrayAfter(target, name, result);\n'
                     '    return result;')
    metal = _replace(metal, 'pub const Error = error{', _HOOKS + '\npub const Error = error{')
    load_return = '        return .{ .raw = raw };\n    }\n\n    /// The compute pipeline of'
    metal = _replace(metal, load_return,
                     '        mxray.mxray_cooler_library(raw, path.ptr);\n' + load_return)
    pipeline_return = '        return .{ .raw = state, .max_threads = send(usize, state, "maxTotalThreadsPerThreadgroup", .{}) };'
    metal = _replace(metal, pipeline_return,
                     '        mxrayPipeline(state, lib, function, flags, ints);\n' + pipeline_return, 2)
    discard = '    pub fn discard(p: Pass) void {\n'
    metal = _replace(metal, discard, discard +
                     '        mxrayCaptureUnsupported(p.cmd, "{\\"reason\\":\\"Cooler command buffer discarded\\"}");\n')
    discard_release = ('        objc_autoreleasePoolPop(p.pool);\n    }\n\n'
                       '    /// Hands the command buffer to the GPU.')
    metal = _replace(metal, discard_release,
                     '        mxray.mxray_event("command_discard", p.cmd, null, null, null, 0);\n' +
                     discard_release)
    # Device.touchInner ends a blit encoder, which was never registered as compute.
    # Observe only the two actual Pass compute-encoder teardown paths.
    end_compute = '        if (p.encoder) |enc| send(void, enc, "endEncoding", .{});'
    metal = _replace(metal, end_compute,
                     '        if (p.encoder) |enc| {\n'
                     '            mxray.mxray_event("encoder_end", enc, null, null, null, 0);\n'
                     '            send(void, enc, "endEncoding", .{});\n'
                     '        }', 3 if is_main_475c else 2)
    if is_main_475c:
        # Keep diagnostic capture on Metal 3 MTLComputeCommandEncoder while leaving non-capture Metal 4 intact.
        m4_probe = '        const m4: ?*M4State = if (m4_env != .force_off) probeMetal4(raw) else null;'
        metal = _replace(metal, m4_probe,
                         '        const m4: ?*M4State = if (m4_env != .force_off and mxray.mxray_cooler_enabled() == 0) probeMetal4(raw) else null;')
        # Observe Cooler's Metal 3 same-buffer offset reuse shortcut with its exact buffer + offset.
        offset_reuse = '                        send(void, p.encoder, "setBufferOffset:atIndex:", .{ b.offset, idx });'
        metal = _replace(metal, offset_reuse,
                         '                        mxray.mxray_cooler_buffer(p.encoder, b.raw, b.offset, idx);\n' + offset_reuse)
        # encodePassWaitFences opens p.encoder before Pass.replay(); bind r.mxray_owner before creating it.
        ensure_enc = (
            '            p.encoder = if (p.rec != null)\n'
            '                send(id, p.cmd, "computeCommandEncoderWithDispatchType:", .{@as(usize, 1)})\n'
            '            else\n'
            '                send(id, p.cmd, "computeCommandEncoder", .{});'
        )
        metal = _replace(metal, ensure_enc, r'''            const bind_owner = mxray.mxray_cooler_enabled() != 0 and p.rec != null and p.rec.?.cmds.items.len != 0;
            var prev_owner: [2048:0]u8 = undefined;
            if (bind_owner) {
                const rec = p.rec.?;
                const context = std.mem.span(mxray.mxray_request_current());
                @memcpy(prev_owner[0..context.len], context);
                prev_owner[context.len] = 0;
                mxray.mxray_request_set(if (rec.mxray_mixed or rec.mxray_owner[0] == 0)
                    "{\"verified\":false}" else &rec.mxray_owner);
                mxray.mxray_request_bind(p.cmd, 0);
                if (rec.mxray_mixed) mxrayCaptureUnsupported(p.cmd,
                    "{\"reason\":\"mixed request scopes in Cooler recorder\"}");
            }
            defer if (bind_owner) mxray.mxray_request_set(&prev_owner);
''' + ensure_enc)
    # turn's return. Bind that immutable owner during the real deferred replay.
    metal = _replace(metal, "    pipe: id = null,\n",
                     "    mxray_owner: [2048:0]u8 = @splat(0),\n"
                     "    mxray_mixed: bool = false,\n    pipe: id = null,\n")
    record = "    fn record(r: *Recorder, grid: Size, group: Size, groups: bool) void {\n"
    metal = _replace(metal, record, record + r'''
        if (mxray.mxray_cooler_enabled() != 0) {
            const context = std.mem.span(mxray.mxray_request_current());
            if (r.cmds.items.len == 0) {
                @memcpy(r.mxray_owner[0..context.len], context);
                r.mxray_owner[context.len] = 0;
            } else if (!std.mem.eql(u8, std.mem.sliceTo(&r.mxray_owner, 0), context)) {
                r.mxray_mixed = true;
            }
        }
''')
    clear = "    pub fn clear(r: *Recorder) void {\n"
    metal = _replace(metal, clear, clear +
                     "        r.mxray_owner[0] = 0;\n        r.mxray_mixed = false;\n")
    replay = "        const r = p.rec orelse return 0;\n        p.ensureEncoder();"
    metal = _replace(metal, replay, r'''
        const r = p.rec orelse return 0;
        const capture = mxray.mxray_cooler_enabled() != 0 and r.cmds.items.len != 0;
        var previous: [2048:0]u8 = undefined;
        if (capture) {
            const context = std.mem.span(mxray.mxray_request_current());
            @memcpy(previous[0..context.len], context);
            previous[context.len] = 0;
            mxray.mxray_request_set(if (r.mxray_mixed or r.mxray_owner[0] == 0)
                "{\"verified\":false}" else &r.mxray_owner);
            mxray.mxray_request_bind(p.cmd, 0);
            if (r.mxray_mixed) mxrayCaptureUnsupported(p.cmd,
                "{\"reason\":\"mixed request scopes in Cooler recorder\"}");
        }
        defer if (capture) mxray.mxray_request_set(&previous);
        p.ensureEncoder();''')
    files["src/metal.zig"] = metal

    # These dispatches poll or update memory shared with an external RDMA worker;
    # barriers cannot turn them into a standalone replayable compute window.
    rdma_open = '                    open_pass.ensureEncoder();\n'
    scheduler = _replace(files["src/tensor/pass.zig"], rdma_open, rdma_open +
                         '                    metal.mxrayCaptureUnsupported(open_pass.encoder, "{\\"reason\\":\\"Cooler RDMA GPU spin wait\\"}");\n')
    rdma_signal = '        open_pass.ensureEncoder();\n'
    # Match only the signal path, not the more deeply indented wait above.
    scheduler = _replace(scheduler, '\n' + rdma_signal,
                         '\n' + rdma_signal +
                         '        metal.mxrayCaptureUnsupported(open_pass.encoder, "{\\"reason\\":\\"Cooler RDMA external-memory signal\\"}");\n')
    if is_main_475c:
        rdma_host = '    pub fn recordHostSyncedRdma(self: *Scheduler, src: *const Tensor, dst: *Tensor, rdma_seq: u64) void {\n'
        scheduler = _replace(scheduler, rdma_host, rdma_host +
                             '        metal.mxrayCaptureUnsupported(null, "{\\"reason\\":\\"Cooler host-synced RDMA external-memory operation\\"}");\n')
    files["src/tensor/pass.zig"] = scheduler

    marks = _replace(files["src/fill_marks.zig"], 'const std = @import("std");\n',
                     'const std = @import("std");\n' + _IMPORT)
    # Runtime admission retains begin/end state under its selection mutex, rather
    # than racing a one-shot notification against Cooler's separate live atomic.
    begin_fill = '    begin[count] = base;\n'
    marks = _replace(marks, begin_fill,
                     '    mxray.mxray_event("host_fill_begin", null, null, null, null, 0);\n' + begin_fill)
    end_fill = '        _ = live.fetchSub(1, .release);\n'
    marks = _replace(marks, end_fill, end_fill +
                     '        mxray.mxray_event("host_fill_end", null, null, null, null, 0);\n')
    files["src/fill_marks.zig"] = marks

    core = _replace(files["src/tensor/core.zig"], 'const std = @import("std");\n',
                    'const std = @import("std");\n'
                    'const mxray = @import("../metal_xray_capture_cooler.zig");\n')
    host_boundary = '// ── Host, mapped, slab, view, and MLX-import constructors ──\n'
    core = _replace(core, host_boundary, host_boundary + '''

// Whole-allocation snapshots include the host ring, not just bound tensor slices.
// Only the engine may submit its open pass before a cached-pointer CPU write.
fn mxrayQuiesceHost() Error!void {
    if (mxray.mxray_cooler_needs_host_quiesce() != 0) {
        const s = try st();
        try s.sched.syncState(execEnv(s));
    }
}
''')
    for signature in (
        'pub fn fromHost(bytes: []const u8, dtype: Dtype, shape: []const c_int) Error!*Tensor {',
        'pub fn freshHost(dtype: Dtype, shape: []const c_int) Error!*Tensor {',
        'pub fn freshForHost(dtype: Dtype, shape: []const c_int) Error!*Tensor {',
        'pub fn hostBytes(t: *const Tensor) Error![]u8 {',
    ):
        core = _replace(core, signature + '\n',
                        signature + '\n    try mxrayQuiesceHost();\n')
    # Balance actual known writes, not pointer accessors. Accessor quiescence
    # protects the current window only; later writes through retained pointers
    # remain outside the supported producer contract.
    host_copy = '    @memcpy(t.store.ptr[0..bytes.len], bytes);\n'
    core = _replace(core, host_copy,
                    '    mxray.mxray_event("host_fill_begin", null, null, null, null, 0);\n' +
                    host_copy +
                    '    mxray.mxray_event("host_fill_end", null, null, null, null, 0);\n')
    files["src/tensor/core.zig"] = core

    here = Path(__file__).resolve().parent
    helper = here / "native" / "capture_cooler_hook.h"
    files["lib/metal_xray_capture_cooler.h"] = (
        '#include ' + json.dumps(str(header), ensure_ascii=False) + '\n' + helper.read_text()
    )
    build_data = (root / "build.zig").read_bytes()
    build_hash = hashlib.sha256(build_data).hexdigest()
    if build_hash not in build_hashes:
        raise ValueError(f"unsupported Cooler build revision: build.zig SHA256 {build_hash}")
    build = build_data.decode("utf-8")
    link_sites = (
        ("linkApple(mod, macos_sdk_frameworks);", "linkApple(b, mod, macos_sdk_frameworks);", 2),
        ("linkApple(host_mod, macos_sdk_frameworks);", "linkApple(b, host_mod, macos_sdk_frameworks);", 1),
        ("linkApple(policy_host_mod, macos_sdk_frameworks);", "linkApple(b, policy_host_mod, macos_sdk_frameworks);", 1),
        (("linkApple(device_test_mod, macos_sdk_frameworks);", "linkApple(b, device_test_mod, macos_sdk_frameworks);", 1)
         if is_main_475c else
         ("linkApple(m, env.macos_sdk_frameworks);", "linkApple(b, m, env.macos_sdk_frameworks);", 1)),
    )
    for old, new, count in link_sites:
        build = _replace(build, old, new, count)
    link_apple = "fn linkApple(module: *std.Build.Module, macos_sdk_frameworks: ?[]const u8) void {\n"
    build = _replace(build, link_apple,
                     "fn linkApple(b: *std.Build, module: *std.Build.Module, macos_sdk_frameworks: ?[]const u8) void {\n"
                     '    module.addCSourceFile(.{ .file = b.path("lib/metal_xray_capture_cooler.c"), .flags = &.{"-O2"} });\n'
                     "    module.link_libc = true;\n"
                     "    if (macos_sdk_frameworks) |fw_path|\n"
                     '        module.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/../../../usr/include", .{fw_path}) });\n')
    if is_main_475c:
        metallib_install = '    const install_metallib = b.addInstallFileWithDir(sushi_metallibs.ship, .lib, "sushi.metallib");'
        build = _replace(build, metallib_install, metallib_install +
                         '\n    const capture_install = b.addInstallArtifact(exe, .{});\n'
                         '    const capture_step = b.step("capture-sushi", "Build instrumented server and metallib");\n'
                         '    capture_step.dependOn(&capture_install.step);\n'
                         '    capture_step.dependOn(&install_metallib.step);')
    else:
        executable = '    const exe = b.addExecutable(.{\n        .name = "sushi",\n        .root_module = mod,\n    });'
        build = _replace(build, executable, executable +
                         '\n    const capture_install = b.addInstallArtifact(exe, .{});\n'
                         '    b.step("capture-sushi", "Build instrumented server only").dependOn(&capture_install.step);')
    files["build.zig"] = build
    files["lib/metal_xray_capture_cooler.c"] = _C_ABI
    files["src/metal_xray_capture_cooler.zig"] = _ZIG_ABI
    files["lib/capture_request.h"] = (here / "native" / "capture_request.h").read_text()
    files.update(capture_requests.instrumentation(root, "cooler"))
    return files
