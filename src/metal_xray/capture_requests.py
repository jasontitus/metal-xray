"""Reviewed admission-to-execution overlays; request identity is owned slot data."""
from __future__ import annotations

import hashlib
from pathlib import Path

_ZIG = r'''
const std = @import("std");
pub const Id = struct { bytes: [256]u8 = @splat(0), len: usize = 0 };
pub fn parse(root: std.json.ObjectMap) Id {
    const value = root.get("metal_xray_request_id") orelse return .{};
    if (value != .string or value.string.len == 0 or value.string.len > 256) return .{};
    var result: Id = .{};
    @memcpy(result.bytes[0..value.string.len], value.string);
    result.len = value.string.len;
    return result;
}
extern fn mxray_request_begin(id: [*]const u8, length: usize, phase: [*:0]const u8,
    position: u64, cached: u64, batch: usize) void;
extern fn mxray_request_end() void;
extern fn mxray_request_speculation(mtp: c_int, drafter: c_int, disabled: c_int,
    attempted: u64, accepted: u64) void;
pub fn begin(slot: anytype, phase: [:0]const u8, batch: usize) void {
    const id = &slot.sampling.metal_xray_request;
    const position = if (std.mem.eql(u8, phase, "decode")) slot.completion_tokens else slot.cached_tokens;
    mxray_request_begin(&id.bytes, id.len, phase.ptr, position, slot.cached_tokens, batch);
    if (std.mem.eql(u8, phase, "decode")) {
        if (slot.legacy_gen) |*gen| mxray_request_speculation(
            @intFromBool(slot.enable_mtp), @intFromBool(slot.enable_drafter),
            @intFromBool(gen.spec_disabled_runtime), gen.mtp_attempted, gen.mtp_accepted_tokens);
    }
}
pub const end = mxray_request_end;
'''

_MLX = {
    "src/sdk/request/sampling.zig": "775cce9b0efb40a8243878cf3587de4dc1aa86200d6caf61e2e1c6dea9a3ab36",
    "src/host/api/chat_completions.zig": "a93291a29a4a690b7f44735be68591af1701e24f138961ca6e7140ce58085204",
    "src/host/api/completions.zig": "269a7a9183a94c108f1eaf5bbab2c56fc399806ba6d870b15a8c8e2b74247d53",
    "src/engines/mlx/step.zig": "7b65a7266593b0ae033625e2de7c37c21f11e9f967a585f167c0f229081e83cd",
    "src/engines/mlx/slot.zig": "d04dae5969c8a52e6571f3cbc6a82f1d4d4c3a0e41e955ea8909e1daecffd25f",
    "src/host/gpu_thread/params.zig": "bbb349895a946575d17247ba71783dc5d251629a24f1bf9c978d194f412b141c",
    "src/engines/mlx/decode.zig": "4c435f29697dfdf4f6283a497bcd36d11f58942779b338d5b6bde13b0727d89c",
    "src/engines/mlx/prefill.zig": "c69a53f614c239f359cacaa41954d65db43300b2286695d56e6b4e1edd28b6f3",
    "src/engines/mlx/generate/generator.zig": "47c0913481074afcaafb1a8214383f13a9cefb1a2e392ea2d68e5d7c7c00416c",
}
_COOLER = {
    "src/sampler.zig": "6e679e2551e0c3378187156de956ddbd2bb59c99c215dd16dd687520847b6c9c",
    "src/chat_completions.zig": "9d2ac89f4f50cc7898d951fa1693fabf010a5018b110ac31ad4c37f85df443f1",
    "src/completions.zig": "5df11b86c765b63c3dadee68192d8ea5f41fb97fabfc3c689041899e37813ccf",
    "src/scheduler.zig": "d9ad6aeae3983a301d5ea00010fd41134041fd31a7b25ddf21928caa22c27b31",
    "src/scheduler/slot.zig": "3b8190f4263497bd8b198e5c557242f15c41de75b26773e6f8403e3588aaae1c",
    "src/request_fields.zig": "3b5b67077ba37d902630418991f772c2e509a6eec1f4ab22e114cd16083a1a7a",
    "src/generate.zig": "771d633651f59c0faedcc7b0f9ca650bb7f1b3ea377301989168a9c09af804b0",
}
_COOLER_RELEASE = {
    **_COOLER,
    "src/chat_completions.zig": "25e74eb0c19a533b5a71c89e4be9afa9c0a5204a0f48c148665edc07bd388539",
    "src/completions.zig": "dce359c492fc9ab49a7aed086ddcf5a0e9ee1a8d73b126515388d5eb7b595b5b",
    "src/scheduler.zig": "4694440cf76eb61916bab8639d0e1e1afde3b3c0ba3f6c2f5e8ab357b102a3e7",
    "src/scheduler/slot.zig": "e675de4c8a566bada88c9d62c45f80065d433747baab3847c8c62c5d8f378faa",
    "src/scheduler/decode_tick.zig": "4f02100c461c0f02ba71abd0111bf03d395ee1cc9403a633ed4e7b29bb0728a5",
    "src/scheduler/inference_loop.zig": "18f71f7c246bc444514eec3798b1235d1bfef28930d6a090563aba9f83f72f54",
    "src/generate.zig": "c388218abc2b84b021f6887730fdf471990905eef205af4a340b127540bd3cf4",
}
_COOLER_MAIN_475C = {
    "src/sampler.zig": "98438bce59a2a55da9fd2167ce8f4217f5112e29be1530e8c9995268d8f85a19",
    "src/chat_completions.zig": "5d27a0d949dfbfdca7fe94207b4dfdaa114766614732c2bf430fda5c4bdccbe1",
    "src/completions.zig": "a24846af4a4f452d4349900dafc17e16a96a3e64310bc5ec2e8c3c3a92de2e52",
    "src/scheduler.zig": "bd7153ad37aa2d87a21eaf4437d806ddc250100d8ed0d1cb36303a7a8698cf8d",
    "src/scheduler/slot.zig": "36c1ace38d06ea53fd2be33f2f0f6adc2685efdbbc797775edc8ff1e5e0a34bb",
    "src/scheduler/decode_tick.zig": "0d44835346db26d7441ee39b7927714bbed04f4eba9b25716351817f7bf493ad",
    "src/scheduler/inference_loop.zig": "9b08f119f5b13d30c6aca694ed81f19a0dd87015707018b74db336c57f6bd33e",
    "src/request_fields.zig": "e158246f1adda422eadfaf0e69785dac6236d5b93b2e19244a18c218d60cc551",
    "src/generate.zig": "ddd951ab82b2673fd673d6f1cd8ede661a4b61d1fb85a8868a332975262b7cf4",
}


def _replace(text: str, anchor: str, replacement: str) -> str:
    if text.count(anchor) != 1:
        raise ValueError(f"Unsupported request propagation anchor: {anchor!r}")
    return text.replace(anchor, replacement, 1)


def instrumentation(root: Path, engine: str) -> dict[str, str]:
    mode = "mlx" if engine == "mlx" else "cooler_legacy"
    fingerprints = _MLX if engine == "mlx" else _COOLER
    if engine == "cooler":
        sched_hash = hashlib.sha256((root / "src/scheduler.zig").read_bytes()).hexdigest()
        if sched_hash == _COOLER_RELEASE["src/scheduler.zig"]:
            mode = "cooler_release"
            fingerprints = _COOLER_RELEASE
        elif sched_hash == _COOLER_MAIN_475C["src/scheduler.zig"]:
            mode = "cooler_main_475c"
            fingerprints = _COOLER_MAIN_475C
    files = {}
    for name, expected in fingerprints.items():
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unsupported {engine} request source fingerprint: {name}")
        files[name] = data.decode()
    mlx = engine == "mlx"
    sampling = "src/sdk/request/sampling.zig" if mlx else "src/sampler.zig"
    relative = "../../metal_xray_request.zig" if mlx else "metal_xray_request.zig"
    files[sampling] = _replace(files[sampling], "pub const SamplingParams = struct {",
        'pub const SamplingParams = struct {\n    metal_xray_request: @import("' + relative + '").Id = .{},')
    prefix = "src/host/api/" if mlx else "src/"
    import_path = "../../metal_xray_request.zig" if mlx else "metal_xray_request.zig"
    for endpoint in ("chat_completions.zig", "completions.zig"):
        name = prefix + endpoint
        text = _replace(files[name], 'const std = @import("std");',
                        'const std = @import("std");\nconst mxray_request = @import("' + import_path + '");')
        if mlx:
            anchor = "request_mod.SamplingParams{"
            text = _replace(text, anchor, anchor + "\n        .metal_xray_request = mxray_request.parse(root),")
        elif endpoint == "chat_completions.zig":
            anchor = "        .sampling = .{\n"
            text = _replace(text, anchor, anchor + "            .metal_xray_request = mxray_request.parse(root),\n")
        else:
            # Checked request exposes the validated original JSON object.
            anchor = "fn requestSampling(config: *const model_mod.ModelConfig, req: request_fields.Checked(.completions)) sampler.SamplingParams {\n    return .{"
            text = _replace(text, anchor, anchor + "\n        .metal_xray_request = mxray_request.parse(req.root),")
        files[name] = text
    def scope(name: str, import_path: str, anchor: str, call: str, *, before: bool = False) -> None:
        text = files[name]
        declaration = 'const mxray_request = @import("' + import_path + '");'
        if declaration not in text:
            text = _replace(text, 'const std = @import("std");',
                            'const std = @import("std");\n' + declaration)
        replacement = call + "\n" + anchor if before else anchor + "\n" + call
        files[name] = _replace(text, anchor, replacement)

    if mlx:
        scope("src/engines/mlx/prefill.zig", "../../metal_xray_request.zig",
              "pub fn runPrefill(sch: *Scheduler, slot: *Slot) !void {",
              '    mxray_request.begin(slot, "prefill", 1);\n    defer mxray_request.end();')
        scope("src/engines/mlx/decode.zig", "../../metal_xray_request.zig",
              "pub fn runDecodeTick(sch: *Scheduler, active: []*Slot) !void {\n    if (active.len == 0) return;",
              '    mxray_request.begin(active[0], "decode", active.len);\n    defer mxray_request.end();')
    elif mode == "cooler_release":
        scope("src/scheduler/inference_loop.zig", "../metal_xray_request.zig",
              "            const sp = try SlotPrefill.of(&host, &sv);",
              '            mxray_request.begin(slot, "prefill", 1);\n            defer mxray_request.end();', before=True)
        scope("src/scheduler/decode_tick.zig", "../metal_xray_request.zig",
              "        pub fn runSideTick(sch: *Scheduler, all: []*Slot, own: bool) anyerror!void {",
              '            if (all.len > 0) mxray_request.begin(all[0], "decode", all.len);\n            defer if (all.len > 0) mxray_request.end();')
    elif mode == "cooler_main_475c":
        scope("src/scheduler/inference_loop.zig", "../metal_xray_request.zig",
              "    const sp = try SlotPrefill.of(&host, &sv);",
              '    mxray_request.begin(slot, "prefill", 1);\n    defer mxray_request.end();', before=True)
        scope("src/scheduler/decode_tick.zig", "../metal_xray_request.zig",
              "pub fn runSideTick(sch: *Scheduler, all: []*Slot, own: bool) anyerror!void {",
              '    if (all.len > 0) mxray_request.begin(all[0], "decode", all.len);\n    defer if (all.len > 0) mxray_request.end();')
    else:
        scope("src/scheduler.zig", "metal_xray_request.zig",
              "    const sp = try SlotPrefill.of(sch, slot);",
              '    mxray_request.begin(slot, "prefill", 1);\n    defer mxray_request.end();', before=True)
        scope("src/scheduler.zig", "metal_xray_request.zig",
              "fn runSideTick(sch: *Scheduler, all: []*Slot, own: bool) anyerror!void {",
              '    if (all.len > 0) mxray_request.begin(all[0], "decode", all.len);\n    defer if (all.len > 0) mxray_request.end();')
    files["src/metal_xray_request.zig"] = _ZIG
    return files
