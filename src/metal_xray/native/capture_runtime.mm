#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <tuple>
#include <thread>
#include <vector>

namespace {
using Failure = std::runtime_error;
static NSString *text(const std::string &s) { return [NSString stringWithUTF8String:s.c_str()]; }
static std::string str(NSString *s) { return s ? std::string(s.UTF8String) : std::string(); }
static void require(bool condition, const char *message) { if (!condition) throw Failure(message); }
static uint64_t number(id value, uint64_t maximum = UINT64_MAX) {
    require([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID(), "expected unsigned integer");
    const char *s = [value stringValue].UTF8String;
    require(s && *s && *s != '-', "expected unsigned integer");
    char *end = nullptr; errno = 0;
    unsigned long long n = strtoull(s, &end, 10);
    require(!errno && end && !*end && n <= maximum, "integer outside supported range");
    return n;
}
static NSString *string(id value) {
    require([value isKindOfClass:NSString.class] && [value length], "expected nonempty string");
    return value;
}
static NSDictionary *dictionary(const char *json) {
    if (!json) return @{};
    NSData *data = [NSData dataWithBytes:json length:strlen(json)];
    id result = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    require([result isKindOfClass:NSDictionary.class], "invalid capture event JSON");
    return result;
}
static NSString *hex(const void *bytes, size_t size) {
    static const char digits[] = "0123456789abcdef";
    std::string output(size * 2, '0');
    const uint8_t *p = static_cast<const uint8_t *>(bytes);
    for (size_t i = 0; i < size; ++i) { output[2*i] = digits[p[i] >> 4]; output[2*i+1] = digits[p[i] & 15]; }
    return text(output);
}
static NSString *sha256(NSData *data) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX context; CC_SHA256_Init(&context);
    const uint8_t *p = static_cast<const uint8_t *>(data.bytes);
    size_t remaining = data.length;
    while (remaining) { CC_LONG n = static_cast<CC_LONG>(std::min<size_t>(remaining, UINT32_MAX)); CC_SHA256_Update(&context, p, n); p += n; remaining -= n; }
    CC_SHA256_Final(digest, &context);
    return hex(digest, sizeof(digest));
}
static uint64_t environment_number(const char *name, uint64_t fallback, uint64_t maximum) {
    const char *s = getenv(name);
    if (!s) return fallback;
    require(*s && *s != '-', "invalid capture limit");
    char *end = nullptr; errno = 0;
    uint64_t n = strtoull(s, &end, 10);
    require(!errno && end && !*end && n && n <= maximum, "invalid capture limit");
    return n;
}
static NSData *constant_bytes(NSDictionary *constant) {
    NSUInteger type = number(constant[@"type"], UINT32_MAX);
    size_t size = 0;
    switch ((MTLDataType)type) {
        case MTLDataTypeBool: case MTLDataTypeChar: case MTLDataTypeUChar: size = 1; break;
        case MTLDataTypeBool2: case MTLDataTypeChar2: case MTLDataTypeUChar2: size = 2; break;
        case MTLDataTypeBool3: case MTLDataTypeBool4: case MTLDataTypeChar3: case MTLDataTypeChar4: case MTLDataTypeUChar3: case MTLDataTypeUChar4: size = 4; break;
        case MTLDataTypeHalf: case MTLDataTypeShort: case MTLDataTypeUShort: size = 2; break;
        case MTLDataTypeHalf2: case MTLDataTypeShort2: case MTLDataTypeUShort2: size = 4; break;
        case MTLDataTypeHalf3: case MTLDataTypeHalf4: case MTLDataTypeShort3: case MTLDataTypeShort4: case MTLDataTypeUShort3: case MTLDataTypeUShort4: size = 8; break;
        case MTLDataTypeFloat: case MTLDataTypeInt: case MTLDataTypeUInt: size = 4; break;
        case MTLDataTypeFloat2: case MTLDataTypeInt2: case MTLDataTypeUInt2: size = 8; break;
        case MTLDataTypeFloat3: case MTLDataTypeFloat4: case MTLDataTypeInt3: case MTLDataTypeInt4: case MTLDataTypeUInt3: case MTLDataTypeUInt4: size = 16; break;
        case MTLDataTypeLong: case MTLDataTypeULong: size = 8; break;
        case MTLDataTypeLong2: case MTLDataTypeULong2: size = 16; break;
        case MTLDataTypeLong3: case MTLDataTypeLong4: case MTLDataTypeULong3: case MTLDataTypeULong4: size = 32; break;
        default: throw Failure("unsupported function constant Metal type");
    }
    NSString *value = string(constant[@"hex"]);
    require(value.length == 2 * size, "function constant size mismatch");
    NSMutableData *data = [NSMutableData dataWithLength:size];
    const char *input = value.UTF8String; uint8_t *output = static_cast<uint8_t *>(data.mutableBytes);
    auto digit = [](char c) -> unsigned { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; };
    for (size_t i = 0; i < size; ++i) output[i] = (digit(input[2*i]) << 4) | digit(input[2*i+1]);
    return data;
}
struct Library {
    id<MTLLibrary> object;
    id<MTLLibrary> reflection_object;
    NSData *data;
    NSDictionary *options;
    NSString *kind;
    std::string error;
    NSString *identifier;
};
struct Pipeline {
    id<MTLComputePipelineState> object;
    std::shared_ptr<Library> library;
    NSDictionary *description;
    std::string error;
    NSString *identifier;
    NSArray *arguments;
    NSUInteger modern_count = NSNotFound, legacy_count = NSNotFound;
};
struct Binding {
    id<MTLBuffer> buffer = nil;
    NSData *bytes = nil;
    NSUInteger offset = 0;
};
struct Encoder {
    id<MTLComputeCommandEncoder> object;
    id<MTLCommandBuffer> command;
    std::string backend;
    NSDictionary *request;
    std::string error;
    std::shared_ptr<Pipeline> pipeline;
    std::map<NSUInteger, Binding> bindings;
    std::map<NSUInteger, NSUInteger> memory;
    uint64_t serial = 0;
    std::map<const void *, id<MTLBuffer>> resources;
    std::set<uint64_t> waited_passes;
};
struct Allocation {
    id<MTLBuffer> object;
    id<MTLBuffer> initial;
    id<MTLBuffer> expected;
    NSString *identifier;
    std::map<NSUInteger, id<MTLBuffer>> checkpoints;
};
struct CommandFailure {
    id<MTLCommandBuffer> command;
    std::string reason;
};
struct FenceOwner {
    id<MTLFence> fence;
    id<MTLCommandQueue> queue;
    uint64_t pass;
    std::set<uint64_t> predecessors;
    bool completed = false;
};
struct Copier {
    id<MTLComputePipelineState> pipeline;
    id<MTLArgumentEncoder> arguments;
};
struct TerminalSignal {
    id<MTLEvent> event;
    uint64_t value;
};
using CpuDependencyKey = std::tuple<uintptr_t, uint64_t, bool>;
struct State {
    std::mutex mutex;
    std::map<const void *, std::shared_ptr<Library>> libraries;
    std::map<const void *, std::shared_ptr<Pipeline>> pipelines;
    std::map<const void *, std::shared_ptr<Encoder>> encoders;
    std::map<const void *, std::shared_ptr<Encoder>> outstanding;
    std::map<const void *, id<MTLCommandBuffer>> commands;
    std::map<const void *, NSDictionary *> contexts;
    std::vector<id<MTLCommandBuffer>> pending_registration;
    NSDictionary *producer_capabilities;
    std::set<const void *> external_commands;
    std::map<uint64_t, std::shared_ptr<Encoder>> required_predecessors;
    std::map<const void *, CommandFailure> unsafe_commands;
    std::map<const void *, FenceOwner> fences;
    std::map<const void *, TerminalSignal> terminal_signals;
    std::map<CpuDependencyKey, uint64_t> cpu_dependencies;
    id<MTLFence> continuation_fence;
    std::shared_ptr<Encoder> selected;
    std::vector<std::shared_ptr<Library>> used_libraries;
    std::vector<std::shared_ptr<Pipeline>> used_pipelines;
    std::map<const void *, Allocation> allocations;
    NSMutableArray *steps = [NSMutableArray array];
    std::map<NSUInteger, Copier> copiers;
    std::vector<id<MTLBuffer>> staging_arguments;
    std::string output;
    std::string match;
    std::string arm;
    std::string failure;
    NSDictionary *failure_context;
    std::string expected_request;
    std::string expected_phase;
    std::string process_error;
    uint64_t next_pass = 0;
    uint64_t budget = 0, spent = 0, count = 0, retained_provenance = 0;
    uint64_t replay_resident = 0;
    bool checkpoints = false;
    uint64_t active_host_fills = 0;
    uint64_t active_cpu_dependencies = 0;
    std::chrono::steady_clock::time_point quiescence_deadline{};
    bool configured = false, directory = false, emitted = false;
    bool pending_dispatch = false, finished = false, ended = false;
};
static State &state() { static State *s = new State; return *s; }
struct ThreadContext { NSDictionary *value = nil; };
static thread_local ThreadContext request_context;
static NSDictionary *validated_context(NSDictionary *json) {
    if (json[@"verified"] == (__bridge id)kCFBooleanFalse) {
        require(json.count == 1, "unattributed context cannot carry request facts");
        return @{@"attribution":@"unattributed"};
    }
    NSString *identifier = string(json[@"id"]);
    require(identifier.length <= 256 && [identifier rangeOfString:@"\0"].location == NSNotFound, "invalid request identity");
    require(json[@"verified"] == (__bridge id)kCFBooleanTrue ||
            [json[@"attribution"] isEqual:@"verified"] || [json[@"attribution"] isEqual:@"engine_command_buffer"],
            "request context must carry verified causal attribution");
    NSMutableDictionary *result = [@{@"id":identifier, @"attribution":@"verified"} mutableCopy];
    if (json[@"phase"]) {
        require([@[@"prefill", @"decode"] containsObject:string(json[@"phase"])], "unsupported request phase; omit unknown phase");
        result[@"phase"] = json[@"phase"];
    }
    for (NSString *key in @[@"token_position", @"batch_size"])
        if (json[key]) { number(json[key]); result[key] = json[key]; }
    for (NSString *key in @[@"cache", @"speculation"])
        if (json[key]) { require([json[key] isKindOfClass:NSDictionary.class], "request facts must be objects"); result[key] = json[key]; }
    return [result copy];
}
static void reserve_replay(State &s, uint64_t bytes) {
    constexpr uint64_t maximum = 2ull * 1024 * 1024 * 1024;
    require(bytes <= maximum - s.replay_resident, "replay aggregate allocation byte budget exceeds 2 GiB");
    s.replay_resident += bytes;
}
static void release_terminal(State &s) {
    if ((!s.emitted && s.failure.empty()) || !s.commands.empty()) return;
    s.libraries.clear(); s.pipelines.clear(); s.encoders.clear(); s.outstanding.clear();
    s.unsafe_commands.clear(); s.fences.clear(); s.required_predecessors.clear();
    s.external_commands.clear();
    s.contexts.clear();
    s.terminal_signals.clear(); s.cpu_dependencies.clear(); s.active_cpu_dependencies = 0;
    s.used_libraries.clear(); s.used_pipelines.clear(); s.allocations.clear();
    s.continuation_fence = nil;
    s.copiers.clear(); s.staging_arguments.clear(); s.selected.reset(); s.steps = nil;
}
static void write_file(State &s, NSString *name, NSData *data) {
    std::string path = s.output + "/" + str(name);
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    require(fd >= 0, "cannot create private capture artifact");
    size_t left = data.length;
    const uint8_t *p = static_cast<const uint8_t *>(data.bytes);
    while (left) {
        ssize_t n = write(fd, p, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { close(fd); throw Failure("cannot write capture artifact"); }
        left -= static_cast<size_t>(n); p += n;
    }
    int sync_result = fsync(fd); int close_result = close(fd);
    require(sync_result == 0 && close_result == 0, "cannot finish capture artifact");
}
static void ensure_directory(State &s) {
    if (s.directory) return;
    require(!s.output.empty(), "METAL_XRAY_CAPTURE_DIR is required");
    require(mkdir(s.output.c_str(), 0700) == 0, "capture directory must not exist and parent must be writable");
    s.directory = true;
}
static void fail(State &s, const std::string &reason) {
    if (s.emitted || !s.failure.empty()) return;
    s.failure = reason;
    fprintf(stderr, "metal-xray capture: %s\n", reason.c_str());
    try {
        ensure_directory(s);
        NSMutableDictionary *failure = [@{@"version":@1, @"complete":@NO, @"error":text(reason)} mutableCopy];
        if (s.failure_context) failure[@"context"] = s.failure_context;
        NSData *data = [NSJSONSerialization dataWithJSONObject:failure options:NSJSONWritingPrettyPrinted error:nil];
        write_file(s, @"failure.json", data);
    } catch (const std::exception &error) {
        fprintf(stderr, "metal-xray capture output: %s\n", error.what());
    }
    release_terminal(s);
}
static void at_exit() {
    State &s = state(); std::lock_guard<std::mutex> lock(s.mutex);
    if (s.selected && !s.emitted && s.failure.empty()) fail(s, "process exited before capture command buffer completed");
}
static void configure(State &s) {
    if (s.configured) return;
    s.configured = true;
    const char *directory = getenv("METAL_XRAY_CAPTURE_DIR");
    if (directory) s.output = directory;
    const char *match = getenv("METAL_XRAY_CAPTURE_MATCH"); if (match) s.match = match;
    const char *arm = getenv("METAL_XRAY_CAPTURE_ARM_FILE"); if (arm) s.arm = arm;
    const char *request = getenv("METAL_XRAY_CAPTURE_REQUEST_ID");
    if (request) { require(*request && strlen(request) <= 256, "invalid expected request identity"); s.expected_request = request; }
    const char *phase = getenv("METAL_XRAY_CAPTURE_PHASE");
    if (phase) {
        require(strcmp(phase, "prefill") == 0 || strcmp(phase, "decode") == 0, "invalid capture phase selector");
        s.expected_phase = phase;
    }
    const char *checkpoints = getenv("METAL_XRAY_CAPTURE_CHECKPOINTS");
    if (checkpoints) { require(strcmp(checkpoints, "per-step") == 0, "unsupported capture checkpoint mode"); s.checkpoints = true; }
    s.budget = environment_number("METAL_XRAY_CAPTURE_MAX_BYTES", 64ull * 1024 * 1024, SIZE_MAX);
    s.count = environment_number("METAL_XRAY_CAPTURE_DISPATCHES", 1, 1024);
    require(!s.output.empty() && s.output.front() == '/', "capture output must be an absolute new directory");
    atexit(at_exit);
}
static void reserve(State &s, uint64_t bytes) {
    require(bytes <= s.budget - s.spent, "capture snapshot byte budget exhausted");
    s.spent += bytes;
}
static NSDictionary *artifact(State &s, NSString *name, NSData *data) {
    write_file(s, name, data);
    return @{@"path":name, @"sha256":sha256(data), @"size_bytes":@(data.length)};
}
static void require_quiescence_deadline(const State &s) {
    require(s.quiescence_deadline == std::chrono::steady_clock::time_point{} ||
        std::chrono::steady_clock::now() < s.quiescence_deadline,
        "selected command quiescence exceeded 2 seconds");
}
static void emit(State &s) {
    NSMutableArray *libraries = [NSMutableArray array], *pipelines = [NSMutableArray array], *buffers = [NSMutableArray array];
    for (const auto &library : s.used_libraries) {
        NSString *suffix = [library->kind isEqual:@"source"] ? @"metal" : @"metallib";
        NSString *name = [NSString stringWithFormat:@"%@.%@", library->identifier, suffix];
        NSMutableDictionary *row = [@{@"id":library->identifier, @"kind":library->kind, @"artifact":artifact(s, name, library->data)} mutableCopy];
        [row addEntriesFromDictionary:library->options]; [libraries addObject:row];
    }
    for (const auto &pipeline : s.used_pipelines) {
        [pipelines addObject:@{@"id":pipeline->identifier, @"library":pipeline->library->identifier,
            @"function":pipeline->description[@"function"], @"constants":pipeline->description[@"constants"]}];
    }
    for (const auto &entry : s.allocations) {
        const Allocation &a = entry.second;
        NSData *initial = [NSData dataWithBytesNoCopy:a.initial.contents length:a.object.length freeWhenDone:NO];
        NSData *expected = [NSData dataWithBytesNoCopy:a.expected.contents length:a.object.length freeWhenDone:NO];
        [buffers addObject:@{@"id":a.identifier, @"size_bytes":@(a.object.length),
            @"initial":artifact(s, [a.identifier stringByAppendingString:@".initial.bin"], initial),
            @"expected":artifact(s, [a.identifier stringByAppendingString:@".expected.bin"], expected)}];
    }
    NSMutableArray *checkpoints = [NSMutableArray array];
    if (s.checkpoints) for (NSUInteger step = 0; step < s.steps.count; ++step) {
        NSMutableArray *images = [NSMutableArray array];
        for (const auto &entry : s.allocations) {
            const Allocation &a = entry.second;
            auto found = a.checkpoints.find(step);
            if (found == a.checkpoints.end()) continue;
            NSDictionary *description;
            if (step + 1 == s.steps.count) {
                description = @{@"path":[a.identifier stringByAppendingString:@".expected.bin"],
                    @"sha256":sha256([NSData dataWithBytesNoCopy:a.expected.contents length:a.object.length freeWhenDone:NO]),
                    @"size_bytes":@(a.object.length)};
            } else {
                NSData *data = [NSData dataWithBytesNoCopy:found->second.contents length:a.object.length freeWhenDone:NO];
                description = artifact(s, [NSString stringWithFormat:@"%@.step_%lu.bin", a.identifier, (unsigned long)step], data);
            }
            [images addObject:@{@"buffer":a.identifier, @"expected":description}];
        }
        [checkpoints addObject:@{@"step":@(step), @"buffers":images}];
    }
    id<MTLDevice> device = s.selected->command.device;
    NSDictionary *bundle_base = @{@"version":@1, @"kind":@"metal_dispatch_capture", @"complete":@YES,
        @"backend":text(s.selected->backend), @"device":@{@"name":device.name, @"registry_id":@(device.registryID)},
        @"process":@{@"pid":@(getpid()), @"executable":NSProcessInfo.processInfo.arguments.firstObject ?: @"unknown"},
        @"scope":@{@"dispatches":@(s.steps.count), @"scheduling":@"serialized_single_encoder", @"instrumented":@YES,
            @"oracle":s.checkpoints ? @"per-step-known-allocations" : @"final-window",
            @"request":s.selected->request ?: @{@"attribution":@"unattributed"},
            @"producer_capabilities":s.producer_capabilities ?: @{},
            @"replay_resident_bytes":@(s.replay_resident)},
        @"libraries":libraries, @"pipelines":pipelines, @"buffers":buffers, @"steps":s.steps,
        @"limitations":@[@"Instrumented serialized execution, including concurrent-type encoders; not production timing.", @"A diagnostic fence orders later same-queue compute encoders after capture postimages; original engine fences remain intact.", @"Exact whole-allocation byte oracle, including padding; no tensor semantics inferred.", @"Known same-queue fence predecessors are materialized in entry snapshots; external scheduling is not replayed.", @"Unknown/cross-queue fences, unresolved shared-event dependencies, spin waits, indirect resources, aliasable/placement heaps and textures are unsupported.", @"Automatic nonaliasable shared-heap allocations are retained; allocator reuse invalidates a pending capture.", @"Synchronous CPU accessor notifications are capture-scoped; mutations through previously cached pointers remain unsupported and untracked.", @"Unmodeled external GPU commands must complete or be discarded before capture selection.", @"Only recorded terminal signals on the selected command buffer permit matching read-only CPU event observation before completion."]};
    NSMutableDictionary *bundle = [bundle_base mutableCopy];
    if (s.checkpoints) bundle[@"checkpoints"] = checkpoints;
    NSData *json = [NSJSONSerialization dataWithJSONObject:bundle options:NSJSONWritingPrettyPrinted error:nil];
    require(json != nil, "cannot serialize capture bundle");
    write_file(s, @"capture.pending", json);
    require_quiescence_deadline(s);
    require(rename((s.output + "/capture.pending").c_str(), (s.output + "/capture.json").c_str()) == 0, "cannot publish complete capture");
    s.emitted = true;
}
static void complete_command(State &s, id<MTLCommandBuffer> command) {
    if (s.selected && s.selected->command == command && s.failure.empty() && !s.emitted) {
        @try {
            try {
                require_quiescence_deadline(s);
                require(command.status == MTLCommandBufferStatusCompleted, "captured command buffer failed");
                require(s.finished && s.ended && !s.pending_dispatch && s.steps.count == s.count, "capture dispatch window incomplete");
                for (const auto &entry : s.allocations) require(!entry.second.object.isAliasable, "captured allocation became aliasable");
                emit(s);
            } catch (const std::exception &error) { fail(s, error.what()); }
        } @catch (NSException *exception) { fail(s, str(exception.reason)); }
    }
    for (auto entry = s.outstanding.begin(); entry != s.outstanding.end();) {
        if (entry->second->command == command) {
            if (command.status == MTLCommandBufferStatusCompleted) {
                const uint64_t serial = entry->second->serial;
                for (auto &fence : s.fences) {
                    if (fence.second.pass == serial) fence.second.completed = true;
                    fence.second.predecessors.erase(serial);
                }
                for (auto &pending : s.outstanding) pending.second->waited_passes.erase(serial);
            }
            entry = s.outstanding.erase(entry);
        }
        else ++entry;
    }
    s.commands.erase((__bridge const void *)command);
    s.unsafe_commands.erase((__bridge const void *)command);
    s.external_commands.erase((__bridge const void *)command);
    s.contexts.erase((__bridge const void *)command);
    release_terminal(s);
}
static void completion(State &s, id<MTLCommandBuffer> command) {
    std::lock_guard<std::mutex> lock(s.mutex);
    complete_command(s, command);
}
static void register_command(State &s, id<MTLCommandBuffer> command) {
    const void *key = (__bridge const void *)command;
    if (s.commands.count(key)) return;
    require(command.status <= MTLCommandBufferStatusEnqueued, "command completion registration must precede commit");
    s.commands[key] = command;
    s.pending_registration.push_back(command);
}
static void restore(Encoder &e) {
    [e.object setComputePipelineState:e.pipeline->object];
    // Only a known slot is borrowed: unknown inactive bindings must remain untouched.
    const auto &entry = *e.bindings.begin();
    const Binding &binding = entry.second;
    if (binding.bytes) [e.object setBytes:binding.bytes.bytes length:binding.bytes.length atIndex:entry.first];
    else [e.object setBuffer:binding.buffer offset:binding.offset atIndex:entry.first];
}
static Copier &make_copier(State &s, id<MTLDevice> device, NSUInteger index) {
    auto existing = s.copiers.find(index);
    if (existing != s.copiers.end()) return existing->second;
    NSString *source = [NSString stringWithFormat:
        @"#include <metal_stdlib>\nusing namespace metal;\nstruct Args { device const uchar *src [[id(0)]]; device uchar *dst [[id(1)]]; };\nkernel void mxray_copy(constant Args &args [[buffer(%lu)]], uint i [[thread_position_in_grid]]) { args.dst[i] = args.src[i]; }\n", (unsigned long)index];
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    require(library != nil, "cannot compile GPU snapshot copier");
    id<MTLFunction> function = [library newFunctionWithName:@"mxray_copy"];
    Copier copier;
    copier.pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    copier.arguments = [function newArgumentEncoderWithBufferIndex:index];
    require(copier.pipeline && copier.arguments, "cannot create GPU snapshot pipeline");
    return s.copiers.emplace(index, copier).first->second;
}
static void copy_buffer(State &s, Encoder &e, id<MTLBuffer> source, id<MTLBuffer> destination) {
    NSUInteger index = e.bindings.begin()->first;
    Copier &copier = make_copier(s, e.command.device, index);
    id<MTLBuffer> arguments = [e.command.device newBufferWithLength:copier.arguments.encodedLength options:MTLResourceStorageModeShared];
    require(arguments != nil, "cannot allocate GPU snapshot arguments");
    [copier.arguments setArgumentBuffer:arguments offset:0];
    [copier.arguments setBuffer:source offset:0 atIndex:0];
    [copier.arguments setBuffer:destination offset:0 atIndex:1];
    s.staging_arguments.push_back(arguments);
    @try {
        [e.object setComputePipelineState:copier.pipeline];
        [e.object setBuffer:arguments offset:0 atIndex:index];
        [e.object useResource:source usage:MTLResourceUsageRead];
        [e.object useResource:destination usage:MTLResourceUsageWrite];
        NSUInteger width = std::min<NSUInteger>(256, copier.pipeline.maxTotalThreadsPerThreadgroup);
        [e.object dispatchThreads:MTLSizeMake(source.length, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    } @finally {
        // A later staging allocation can fail; every already-encoded read must
        // still finish before the application's next concurrent dispatch writes.
        @try { [e.object memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
        @finally { restore(e); }
    }
}
static void plain_buffer_type(MTLDataType type, MTLStructType *structure, MTLArrayType *array) {
    if (type == MTLDataTypeStruct) {
        require(structure != nil, "buffer struct reflection unavailable");
        for (MTLStructMember *member in structure.members) plain_buffer_type(member.dataType, member.structType, member.arrayType);
    } else if (type == MTLDataTypeArray) {
        require(array != nil, "buffer array reflection unavailable");
        plain_buffer_type(array.elementType, array.elementStructType, array.elementArrayType);
    } else {
        bool plain = (type >= MTLDataTypeFloat && type <= MTLDataTypeBool4) ||
                     (type >= MTLDataTypeLong && type <= MTLDataTypeULong4);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *))
            plain = plain || (type >= MTLDataTypeBFloat && type <= MTLDataTypeBFloat4);
#endif
        if (!plain) throw Failure("indirect or unsupported buffer resource type (MTLDataType=" + std::to_string((NSUInteger)type) + ")");
    }
}
static void validate_bindings(Encoder &encoder) {
    Pipeline &pipeline = *encoder.pipeline;
    if (!pipeline.arguments) {
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        for (NSDictionary *constant in pipeline.description[@"constants"]) {
            NSData *bytes = constant_bytes(constant);
            [values setConstantValue:bytes.bytes type:(MTLDataType)number(constant[@"type"]) atIndex:number(constant[@"index"])];
        }
        NSError *error = nil;
        // Archive-hit PSOs can leave the engine's file-backed library with empty
        // reflection. Build an independent ABI view from our frozen exact bytes,
        // as replay does; never alter the engine's library or pipeline.
        Library &library = *pipeline.library;
        if ([library.kind isEqual:@"metallib"] && !library.reflection_object) {
            NSData *owner = library.data;
            dispatch_data_t data = dispatch_data_create(owner.bytes, owner.length,
                dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{ (void)owner; });
            library.reflection_object = [encoder.command.device newLibraryWithData:data error:&error];
            if (!library.reflection_object)
                throw Failure("cannot load frozen metallib for capture reflection: " + str(error.localizedDescription));
        }
        id<MTLLibrary> reflection_library = library.reflection_object ?: library.object;
        id<MTLFunction> function = [reflection_library newFunctionWithName:pipeline.description[@"function"] constantValues:values error:&error];
        auto context = [&]() {
            return str([NSString stringWithFormat:@"function=%@ pipeline=%@ library=%@ kind=%@ constants=%@ NSError=%@/%ld: %@",
                pipeline.description[@"function"], pipeline.identifier, pipeline.library->identifier, pipeline.library->kind,
                pipeline.description[@"constants"], error.domain, (long)error.code, error.localizedDescription]);
        };
        if (!function) throw Failure("cannot specialize pipeline for capture reflection: " + context());
        MTLComputePipelineReflection *reflection = nil;
        error = nil;
        id<MTLComputePipelineState> reflected = [encoder.command.device newComputePipelineStateWithFunction:function options:MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo reflection:&reflection error:&error];
        NSArray *modern = nil;
        if (@available(macOS 13.0, *)) modern = reflection.bindings;
        NSArray *legacy = reflection.arguments;
        if (!reflected || (!modern && !legacy))
            throw Failure("cannot reflect pipeline capture bindings: " + context() +
                str([NSString stringWithFormat:@" PSO=%d reflection=%d arguments=%@ bindings=%@",
                    reflected != nil, reflection != nil, legacy ? @(legacy.count) : @"nil", modern ? @(modern.count) : @"nil"]));
        pipeline.arguments = modern ?: legacy;
        pipeline.modern_count = modern ? modern.count : NSNotFound;
        pipeline.legacy_count = legacy ? legacy.count : NSNotFound;
    }
    // Usage flags are not a sufficient resource ABI guarantee for offline code.
    // Require every reflected declaration, even if marked unused. Shadow slots
    // absent from this ABI remain uncaptured.
    for (id<MTLBufferBinding, MTLThreadgroupBinding> argument in pipeline.arguments) {
        if (argument.type == MTLBindingTypeBuffer) {
            require(encoder.bindings.count(argument.index), "missing active buffer binding hook");
            const Binding &binding = encoder.bindings.at(argument.index);
            require(binding.bytes || binding.buffer, "active buffer binding is unbound");
            NSUInteger required = std::max<NSUInteger>(argument.bufferDataSize, 1);
            if (binding.bytes) require(binding.bytes.length >= required, "inline bytes shorter than reflected argument");
            else require(binding.offset < binding.buffer.length && binding.buffer.length - binding.offset >= required, "buffer shorter than reflected argument");
            try { plain_buffer_type(argument.bufferDataType, argument.bufferStructType, nil); }
            catch (const Failure &error) {
                throw Failure("function '" + str(pipeline.description[@"function"]) + "' buffer[" +
                    std::to_string(argument.index) + "] MTLDataType=" +
                    std::to_string((NSUInteger)argument.bufferDataType) + ": " + error.what());
            }
        } else if (argument.type == MTLBindingTypeThreadgroupMemory) {
            require(encoder.memory.count(argument.index) && encoder.memory.at(argument.index) >= std::max<NSUInteger>(argument.threadgroupMemoryDataSize, 1), "missing active threadgroup memory binding hook");
        } else throw Failure("unsupported active texture, sampler or indirect pipeline resource");
    }
}
static bool overlaps(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
    return a <= b ? b - a < an : a - b < bn;
}
static bool allocations_overlap(id<MTLBuffer> a, id<MTLBuffer> b) {
    if (a == b) return true;
    if (a.device != b.device) return false;
    if (a.storageMode != MTLStorageModePrivate && b.storageMode != MTLStorageModePrivate &&
        overlaps((uintptr_t)a.contents, a.length, (uintptr_t)b.contents, b.length)) return true;
    if (@available(macOS 13.0, *)) return overlaps(a.gpuAddress, a.length, b.gpuAddress, b.length);
    return false;
}
static void add_allocation(State &s, id<MTLBuffer> buffer) {
    const void *key = (__bridge const void *)buffer;
    if (s.allocations.count(key)) return;
    require(buffer.length && buffer.length <= UINT32_MAX, "buffer length unsupported by snapshot copier");
    if (buffer.heap) require(buffer.heap.type == MTLHeapTypeAutomatic && buffer.storageMode == MTLStorageModeShared && !buffer.isAliasable, "only automatic nonaliasable shared-heap buffers are supported");
    require(buffer.storageMode != MTLStorageModeMemoryless, "memoryless buffers are unsupported");
    for (const auto &entry : s.outstanding) {
        const auto &prior = entry.second;
        if (prior == s.selected || prior->command.status == MTLCommandBufferStatusCompleted) continue;
        for (const auto &resource : prior->resources) {
            if (!allocations_overlap(buffer, resource.second)) continue;
            require(prior->command.commandQueue == s.selected->command.commandQueue, "unordered cross-queue outstanding allocation use");
            s.required_predecessors[prior->serial] = prior;
        }
    }
    for (const auto &entry : s.allocations) {
        id<MTLBuffer> other = entry.second.object;
        if (buffer.storageMode != MTLStorageModePrivate && other.storageMode != MTLStorageModePrivate) {
            require(!overlaps((uintptr_t)buffer.contents, buffer.length, (uintptr_t)other.contents, other.length), "overlapping distinct Metal buffer allocations are unsupported");
        }
        if (@available(macOS 13.0, *)) {
            require(!overlaps(buffer.gpuAddress, buffer.length, other.gpuAddress, other.length), "overlapping GPU buffer allocations are unsupported");
        }
    }
    uint64_t extra = s.checkpoints ? s.count - s.steps.count - 1 : 0;
    require(buffer.length <= (s.budget - s.spent) / (2 + extra), "capture snapshot byte budget exhausted");
    reserve_replay(s, (3 + extra) * buffer.length);
    reserve(s, (2 + extra) * buffer.length);
    Copier &copier = make_copier(s, buffer.device, s.selected->bindings.begin()->first);
    require(copier.arguments.encodedLength <= (s.budget - s.spent) / (2 + extra), "capture snapshot argument byte budget exhausted");
    reserve(s, (2 + extra) * copier.arguments.encodedLength);
    Allocation a;
    a.object = buffer;
    a.initial = [buffer.device newBufferWithLength:buffer.length options:MTLResourceStorageModeShared];
    a.expected = [buffer.device newBufferWithLength:buffer.length options:MTLResourceStorageModeShared];
    require(a.initial && a.expected, "cannot allocate GPU snapshot staging buffers");
    if (s.checkpoints) for (NSUInteger step = s.steps.count; step < s.count; ++step) {
        id<MTLBuffer> image = step + 1 == s.count ? a.expected :
            [buffer.device newBufferWithLength:buffer.length options:MTLResourceStorageModeShared];
        require(image != nil, "cannot allocate checkpoint staging buffer");
        a.checkpoints.emplace(step, image);
    }
    a.identifier = [NSString stringWithFormat:@"buffer_%lu", (unsigned long)s.allocations.size()];
    s.allocations.emplace(key, a);
}
static void use_pipeline(State &s, const std::shared_ptr<Pipeline> &pipeline) {
    require(pipeline != nullptr, "dispatch pipeline has no provenance registration");
    require(pipeline->error.empty(), pipeline->error.c_str());
    require(pipeline->library != nullptr, "pipeline library has no provenance registration");
    auto library = pipeline->library;
    require(library->error.empty(), library->error.c_str());
    if (!library->identifier) {
        reserve_replay(s, library->data.length);
        library->identifier = [NSString stringWithFormat:@"library_%lu", (unsigned long)s.used_libraries.size()];
        s.used_libraries.push_back(library);
    }
    if (!pipeline->identifier) {
        for (NSDictionary *constant in pipeline->description[@"constants"]) {
            uint64_t size = constant_bytes(constant).length;
            reserve(s, size); reserve_replay(s, size);
        }
        pipeline->identifier = [NSString stringWithFormat:@"pipeline_%lu", (unsigned long)s.used_pipelines.size()];
        s.used_pipelines.push_back(pipeline);
    }
}
static void start(State &s, const std::shared_ptr<Encoder> &encoder) {
    require(s.encoders.size() == 1, "overlapping compute encoders are unsupported");
    require(s.active_host_fills == 0, "active host fill overlaps capture selection");
    require(s.active_cpu_dependencies == 0, "active CPU dependency overlaps capture selection");
    require(s.external_commands.empty(), "outstanding external GPU command blocks capture selection");
    require(s.process_error.empty(), s.process_error.c_str());
    require(encoder->error.empty(), encoder->error.c_str());
    ensure_directory(s); s.selected = encoder;
}
static void dispatch_begin(State &s, const std::shared_ptr<Encoder> &encoder, NSDictionary *json) {
    for (const auto &binding : encoder->bindings)
        if (binding.second.buffer) encoder->resources[(__bridge const void *)binding.second.buffer] = binding.second.buffer;
    if (s.finished) return;
    if (!s.selected) {
        if (!s.arm.empty() && access(s.arm.c_str(), F_OK) != 0) return;
        if (!s.expected_request.empty() && (!encoder->request ||
            str(encoder->request[@"id"]) != s.expected_request)) return;
        if (!s.expected_phase.empty() && (!encoder->request ||
            ![encoder->request[@"attribution"] isEqual:@"verified"] ||
            str(encoder->request[@"phase"]) != s.expected_phase)) return;
        if (!s.match.empty() && (!encoder->pipeline || str(encoder->pipeline->description[@"function"]).find(s.match) == std::string::npos)) return;
        start(s, encoder);
    }
    require(s.selected == encoder, "capture crosses compute encoders");
    require(!s.pending_dispatch, "nested dispatch_begin event");
    use_pipeline(s, encoder->pipeline);
    validate_bindings(*encoder);
    NSString *kind = string(json[@"kind"]);
    require([kind isEqual:@"threads"] || [kind isEqual:@"threadgroups"], "unsupported dispatch kind");
    for (NSString *key in @[@"grid", @"threads"]) {
        NSArray *dimensions = json[key];
        require([dimensions isKindOfClass:NSArray.class] && dimensions.count == 3, "dispatch dimensions must have three axes");
        for (id axis in dimensions) require(number(axis, UINT32_MAX) > 0, "zero dispatch dimension");
    }
    NSMutableArray *bindings = [NSMutableArray array], *memory = [NSMutableArray array];
    std::vector<const void *> fresh;
    // Shadow state remains complete for restoration and future pipelines. The
    // bundle contains only this pipeline's reflected resource declarations.
    for (id<MTLBufferBinding, MTLThreadgroupBinding> argument in encoder->pipeline->arguments) {
        NSUInteger index = argument.index;
        if (argument.type == MTLBindingTypeThreadgroupMemory) {
            [memory addObject:@{@"index":@(index), @"length":@(encoder->memory.at(index))}];
            continue;
        }
        const Binding &b = encoder->bindings.at(index);
        if (b.bytes) {
            reserve(s, b.bytes.length);
            reserve_replay(s, b.bytes.length);
            [bindings addObject:@{@"index":@(index), @"hex":hex(b.bytes.bytes, b.bytes.length)}];
        } else {
            const void *key = (__bridge const void *)b.buffer;
            if (!s.allocations.count(key)) {
                try { add_allocation(s, b.buffer); }
                catch (const Failure &error) {
                    throw Failure(std::string(error.what()) + ": function=" + str(encoder->pipeline->description[@"function"]) +
                        " slot=" + std::to_string(index) + " buffer_length=" + std::to_string(b.buffer.length) +
                        " snapshot_required=" + std::to_string((2 + (s.checkpoints ? s.count - s.steps.count - 1 : 0)) * (uint64_t)b.buffer.length) +
                        " spent=" + std::to_string(s.spent) + " budget=" + std::to_string(s.budget));
                }
                fresh.push_back(key);
            }
            [bindings addObject:@{@"index":@(index), @"buffer":s.allocations.at(key).identifier, @"offset":@(b.offset)}];
        }
    }
    [encoder->object memoryBarrierWithScope:MTLBarrierScopeBuffers];
    for (const void *key : fresh) { const Allocation &a = s.allocations.at(key); copy_buffer(s, *encoder, a.object, a.initial); }
    [s.steps addObject:@{@"pipeline":encoder->pipeline->identifier, @"kind":kind, @"grid":json[@"grid"], @"threads":json[@"threads"], @"bindings":bindings, @"threadgroup_memory":memory}];
    s.pending_dispatch = true;
}
// A foreign signal is not part of the capture. Publish before the engine encodes
// it only when every pending dependency is already immutable and submitted.
static id<MTLCommandBuffer> signal_quiescence(State &s, const void *object,
        const void *related, NSDictionary *json, const char *&blocker) {
    if (!s.selected || (__bridge const void *)s.selected->command == object) return nil;
    require(object && related, "GPU event signal requires command buffer and event");
    id<MTLCommandBuffer> incoming = (__bridge id<MTLCommandBuffer>)object;
    require([incoming conformsToProtocol:@protocol(MTLCommandBuffer)] &&
        [(__bridge id)related conformsToProtocol:@protocol(MTLEvent)], "invalid GPU signal objects");
    number(json[@"value"]);
    auto reject = [&](const char *reason) -> id<MTLCommandBuffer> { blocker = reason; return nil; };
    if (!s.finished || !s.ended || s.pending_dispatch || s.steps.count != s.count)
        return reject("capture window is not complete and closed");
    id<MTLCommandBuffer> selected = s.selected->command;
    if (selected.status < MTLCommandBufferStatusCommitted)
        return reject("selected command has not been submitted");
    if (selected.status == MTLCommandBufferStatusError)
        return reject("selected command failed");
    if (incoming.status > MTLCommandBufferStatusEnqueued)
        return reject("incoming signal command is already submitted");
    if (incoming.commandQueue == selected.commandQueue && incoming.status == MTLCommandBufferStatusEnqueued)
        return reject("incoming same-queue signal command is enqueued but unsubmitted");
    if (!s.external_commands.empty() || s.active_host_fills || s.active_cpu_dependencies ||
        !s.process_error.empty() || !s.selected->error.empty())
        return reject("unresolved external or host dependency");
    for (const auto &entry : s.commands) {
        id<MTLCommandBuffer> command = entry.second;
        if (command.commandQueue != selected.commandQueue) continue;
        // enqueue reserves queue order even before commit: waiting here could
        // prevent the calling engine thread from ever committing its predecessor.
        if (command.status == MTLCommandBufferStatusEnqueued)
            return reject("same-queue command is enqueued but unsubmitted");
        if (command.status == MTLCommandBufferStatusError || s.unsafe_commands.count(entry.first))
            return reject("same-queue command has an unresolved error");
    }
    for (const auto &entry : s.outstanding) {
        const Encoder &encoder = *entry.second;
        if (encoder.command.commandQueue != selected.commandQueue ||
            encoder.command.status == MTLCommandBufferStatusCompleted) continue;
        // A not-yet-enqueued command cannot precede our already committed
        // selection. Dependencies of submitted passes are checked separately
        // below; an unsubmitted ancestor is never discarded as unrelated.
        if (encoder.command.status == MTLCommandBufferStatusNotEnqueued) continue;
        if (encoder.command == incoming || encoder.command.status < MTLCommandBufferStatusCommitted ||
            encoder.command.status == MTLCommandBufferStatusError || !encoder.error.empty())
            return reject("same-queue encoder is not safely submitted");
        for (uint64_t serial : encoder.waited_passes) {
            const Encoder *dependency = nullptr;
            for (const auto &prior : s.outstanding)
                if (prior.second->serial == serial) { dependency = prior.second.get(); break; }
            if (!dependency) return reject("fence dependency has no proved completion");
            if (dependency->serial >= encoder.serial)
                return reject("fence dependency is not an earlier encoder pass");
            if (dependency->command == incoming ||
                dependency->command.commandQueue != selected.commandQueue ||
                dependency->command.status < MTLCommandBufferStatusCommitted ||
                dependency->command.status == MTLCommandBufferStatusError || !dependency->error.empty())
                return reject("fence dependency is not safely submitted");
        }
    }
    return selected;
}
static void event(State &s, const char *name, const void *object, const void *related, NSDictionary *json, const void *bytes, size_t length, const char *quiescence_blocker) {
    std::string event_name(name ?: "");
    if (event_name == "request_begin") {
        require(!request_context.value, "nested request context");
        request_context.value = validated_context(json); return;
    }
    if (event_name == "request_end") {
        require(request_context.value != nil, "request_end without request_begin");
        request_context.value = nil; return;
    }
    if (event_name == "producer_capabilities") {
        string(json[@"producer"]);
        require(json[@"request_attribution"] == (__bridge id)kCFBooleanTrue, "producer cannot claim unverified request attribution");
        require([string(json[@"coverage"]) isEqual:@"reviewed-source-only"], "unknown producer coverage");
        require([json[@"limitations"] isKindOfClass:NSArray.class], "producer limitations must be explicit");
        for (id limitation in json[@"limitations"]) string(limitation);
        require(!s.producer_capabilities || [s.producer_capabilities isEqual:json], "producer capabilities changed");
        s.producer_capabilities = json; return;
    }
    if (event_name == "request_context" || event_name == "request_context_encoder" || event_name == "command_buffer_new") {
        if (event_name == "request_context_encoder") {
            require(s.encoders.count(object), "request context references unregistered encoder");
            object = (__bridge const void *)s.encoders.at(object)->command;
        }
        require(object && [(__bridge id)object conformsToProtocol:@protocol(MTLCommandBuffer)], "request context requires command buffer");
        NSDictionary *context = event_name == "command_buffer_new" ?
            (request_context.value ?: @{@"attribution":@"unattributed"}) : validated_context(json);
        auto existing = s.contexts.find(object);
        if (existing != s.contexts.end()) {
            if (![existing->second isEqual:context]) {
                std::string reason = "command-buffer request context changed";
                s.unsafe_commands[object] = {(__bridge id<MTLCommandBuffer>)object, reason};
                for (const auto &entry : s.encoders)
                    if ((__bridge const void *)entry.second->command == object) entry.second->error = reason;
                require(!s.selected || (__bridge const void *)s.selected->command != object, reason.c_str());
            }
            return;
        }
        require(!s.commands.count(object), "late command-buffer context");
        s.contexts[object] = context;
        register_command(s, (__bridge id<MTLCommandBuffer>)object);
        return;
    }
    if (event_name == "gpu_event_signal") {
        require(object && related, "GPU event signal requires command buffer and event");
        id<MTLCommandBuffer> command = (__bridge id<MTLCommandBuffer>)object;
        id<MTLEvent> signal = (__bridge id<MTLEvent>)related;
        require([command conformsToProtocol:@protocol(MTLCommandBuffer)] && [signal conformsToProtocol:@protocol(MTLEvent)], "invalid GPU signal objects");
        uint64_t value = number(json[@"value"]);
        register_command(s, command);
        if (s.selected && s.selected->command == command && s.finished && s.ended) {
            auto known = s.terminal_signals.find(related);
            if (known == s.terminal_signals.end()) s.terminal_signals[related] = {signal, value};
            else known->second.value = std::max(known->second.value, value);
        } else {
            s.external_commands.insert(object);
            if (s.selected) {
                NSMutableDictionary *context = [@{@"operation":@"gpu_event_signal",
                    @"selected_command_matches":@(s.selected->command == command),
                    @"same_queue":@(s.selected->command.commandQueue == command.commandQueue),
                    @"selected_command_completed":@(s.selected->command.status == MTLCommandBufferStatusCompleted),
                    @"captured_dispatches":@(s.steps.count), @"requested_dispatches":@(s.count),
                    @"encoder_closed":@(s.ended), @"window_finished":@(s.finished),
                    @"pending_dispatch":@(s.pending_dispatch)} mutableCopy];
                if (s.selected->request[@"phase"]) context[@"selected_phase"] = s.selected->request[@"phase"];
                if (quiescence_blocker) context[@"quiescence_blocker"] = text(quiescence_blocker);
                s.failure_context = context;
            }
            require(!s.selected, "GPU event signal is not terminal to the selected capture");
        }
        return;
    }
    if (event_name == "cpu_dependency_begin" || event_name == "cpu_dependency_end") {
        require(object && [(__bridge id)object conformsToProtocol:@protocol(MTLSharedEvent)], "CPU dependency requires a shared event");
        NSString *kind = string(json[@"kind"]);
        require([kind isEqual:@"wait"] || [kind isEqual:@"signal"], "unknown CPU dependency kind");
        bool wait = [kind isEqual:@"wait"];
        uint64_t value = number(json[@"value"]);
        CpuDependencyKey key{(uintptr_t)object, value, wait};
        if (event_name == "cpu_dependency_begin") {
            ++s.cpu_dependencies[key]; ++s.active_cpu_dependencies;
            if (s.selected) {
                auto signal = s.terminal_signals.find(object);
                bool observation = wait && s.finished && s.ended &&
                    signal != s.terminal_signals.end() && signal->second.value >= value;
                require(observation, "CPU dependency lacks a matching terminal GPU signal for this capture");
            }
        } else {
            auto pending = s.cpu_dependencies.find(key);
            require(pending != s.cpu_dependencies.end() && pending->second, "cpu_dependency_end without matching begin");
            if (--pending->second == 0) s.cpu_dependencies.erase(pending);
            --s.active_cpu_dependencies;
        }
        return;
    }
    if (event_name == "external_command") {
        require(object != nullptr, "missing external command buffer");
        id<MTLCommandBuffer> command = (__bridge id<MTLCommandBuffer>)object;
        require([command conformsToProtocol:@protocol(MTLCommandBuffer)], "external command is not a Metal command buffer");
        register_command(s, command);
        s.external_commands.insert(object);
        require(!s.selected, "external GPU command overlaps pending capture");
        return;
    }
    if (event_name == "command_discard") {
        require(object != nullptr, "missing discarded command buffer");
        auto found = s.commands.find(object);
        if (found == s.commands.end()) {
            s.unsafe_commands.erase(object);
            release_terminal(s);
            return;
        }
        id<MTLCommandBuffer> command = found->second;
        require(command.status <= MTLCommandBufferStatusEnqueued, "cannot discard a committed command buffer");
        if (s.selected && s.selected->command == command) fail(s, "captured command buffer discarded");
        for (const auto &prior : s.required_predecessors)
            if (prior.second->command == command) fail(s, "captured allocation predecessor discarded");
        std::set<uint64_t> discarded;
        for (auto entry = s.outstanding.begin(); entry != s.outstanding.end();) {
            if (entry->second->command == command) {
                discarded.insert(entry->second->serial);
                s.encoders.erase(entry->first);
                entry = s.outstanding.erase(entry);
            } else ++entry;
        }
        for (auto entry = s.fences.begin(); entry != s.fences.end();) {
            if (discarded.count(entry->second.pass)) entry = s.fences.erase(entry);
            else ++entry;
        }
        s.unsafe_commands.erase(object); s.commands.erase(found);
        s.external_commands.erase(object);
        s.contexts.erase(object);
        release_terminal(s);
        return;
    }
    if (event_name == "host_fill_begin") {
        ++s.active_host_fills;
        require(!s.selected, "host fill overlaps pending capture");
        return;
    }
    if (event_name == "host_fill_end") {
        require(s.active_host_fills != 0, "host_fill_end without host_fill_begin");
        --s.active_host_fills;
        return;
    }
    if (event_name == "allocation_reuse") {
        require(object != nullptr, "missing reused allocation");
        require(!s.allocations.count(object), "captured allocation reused before command-buffer completion");
        return;
    }
    if (event_name == "library_source" || event_name == "library_file") {
        require(object != nullptr, "missing library object");
        auto library = std::make_shared<Library>(); library->object = (__bridge id<MTLLibrary>)object;
        library->options = @{};
        try {
            if (event_name == "library_source") {
                require(length && bytes && length <= s.budget, "source provenance exceeds capture byte budget or is empty");
                number(json[@"language_version"]);
                NSString *mode = string(json[@"math_mode"]);
                require([@[@"safe", @"relaxed", @"fast"] containsObject:mode], "unsupported source math mode");
                require(length <= s.budget - s.retained_provenance, "retained source provenance byte budget exhausted");
                reserve(s, length);
                library->data = [NSData dataWithBytes:bytes length:length]; library->kind = @"source";
                require([[NSString alloc] initWithData:library->data encoding:NSUTF8StringEncoding] != nil, "source provenance is not UTF-8");
                library->options = @{@"language_version":json[@"language_version"], @"math_mode":mode};
            } else {
                NSString *path = string(json[@"path"]); require(path.isAbsolutePath, "metallib provenance path must be absolute");
                struct stat info; require(stat(path.fileSystemRepresentation, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0 && (uint64_t)info.st_size <= s.budget, "metallib provenance missing or exceeds capture byte budget");
                require((uint64_t)info.st_size <= s.budget - s.retained_provenance, "retained metallib provenance byte budget exhausted");
                reserve(s, (uint64_t)info.st_size);
                library->data = [NSData dataWithContentsOfFile:path options:0 error:nil]; library->kind = @"metallib";
                require(library->data && library->data.length == (NSUInteger)info.st_size, "cannot freeze metallib provenance");
            }
            s.retained_provenance += library->data.length;
        } catch (const std::exception &error) { library->error = error.what(); library->data = nil; }
        s.libraries[object] = library; return;
    }
    if (event_name == "pipeline") {
        require(object != nullptr, "missing pipeline object");
        auto pipeline = std::make_shared<Pipeline>(); pipeline->object = (__bridge id<MTLComputePipelineState>)object;
        if (s.libraries.count(related)) pipeline->library = s.libraries.at(related);
        pipeline->description = json;
        try {
            string(json[@"function"]); require([json[@"constants"] isKindOfClass:NSArray.class], "pipeline constants must be explicit");
            std::set<uint64_t> indices;
            for (id constant in json[@"constants"]) {
                require([constant isKindOfClass:NSDictionary.class], "invalid function constant");
                uint64_t index = number(constant[@"index"], 65535); number(constant[@"type"], UINT32_MAX);
                require(indices.insert(index).second, "duplicate function constant");
                NSString *value = string(constant[@"hex"]);
                require(value.length % 2 == 0 && [value rangeOfCharacterFromSet:[[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdefABCDEF"] invertedSet]].location == NSNotFound, "invalid function constant bytes");
            }
            if (json[@"unsupported"]) throw Failure(str(string(json[@"unsupported"])));
        } catch (const std::exception &error) { pipeline->error = error.what(); }
        s.pipelines[object] = pipeline; return;
    }
    if (event_name == "encoder") {
        require(object && related && !s.encoders.count(object), "invalid encoder registration");
        auto encoder = std::make_shared<Encoder>(); encoder->object = (__bridge id<MTLComputeCommandEncoder>)object;
        encoder->command = (__bridge id<MTLCommandBuffer>)related; encoder->backend = str(string(json[@"backend"]));
        if (s.contexts.count(related)) encoder->request = s.contexts.at(related);
        require(encoder->backend == "mlx" || encoder->backend == "sushi-cooler", "unsupported capture backend");
        if (s.unsafe_commands.count(related)) encoder->error = s.unsafe_commands.at(related).reason;
        if (s.selected) {
            require(s.finished && s.ended, "overlapping compute encoder during active capture window");
            require(encoder->command.commandQueue == s.selected->command.commandQueue, "cross-queue compute encoder during capture completion");
            require(encoder->command == s.selected->command ||
                    encoder->command.status == MTLCommandBufferStatusNotEnqueued,
                    "already-enqueued successor command has unproven queue order");
            require(encoder->command == s.selected->command ||
                    s.selected->command.status >= MTLCommandBufferStatusCommitted,
                    "successor command buffer precedes uncommitted capture command");
            require(s.selected->command.status != MTLCommandBufferStatusError, "captured command buffer failed");
            require(s.continuation_fence != nil, "capture continuation fence unavailable");
            [encoder->object waitForFence:s.continuation_fence];
        }
        encoder->serial = ++s.next_pass;
        s.encoders[object] = encoder;
        s.outstanding[object] = encoder;
        register_command(s, encoder->command);
        return;
    }
    if (event_name == "unsupported") {
        std::string reason = str(string(json[@"reason"]));
        NSString *scope = json[@"scope"] ? string(json[@"scope"]) : @"process";
        require([scope isEqual:@"process"] || [scope isEqual:@"active"], "unsupported notification scope");
        bool active_only = [scope isEqual:@"active"];
        require(!active_only || !object, "active-only notification requires a NULL object");
        if (!object && !active_only) s.process_error = reason;
        if (s.selected && (!object || object == (__bridge const void *)s.selected->object ||
                           object == (__bridge const void *)s.selected->command)) throw Failure(reason);
        if (s.encoders.count(object)) s.encoders.at(object)->error = reason;
        else if (object) {
            id candidate = (__bridge id)object;
            require([candidate conformsToProtocol:@protocol(MTLCommandBuffer)], "unsupported event references unknown object");
            s.unsafe_commands[object] = {candidate, reason};
            for (const auto &entry : s.encoders)
                if (related == nullptr && (__bridge const void *)entry.second->command == object) entry.second->error = reason;
        }
        return;
    }
    require(s.encoders.count(object) != 0, "event references unregistered encoder");
    auto encoder = s.encoders.at(object);
    if (event_name == "set_pipeline") {
        encoder->pipeline = s.pipelines.count(related) ? s.pipelines.at(related) : nullptr;
    } else if (event_name == "set_buffer") {
        NSUInteger index = number(json[@"index"], 30), offset = number(json[@"offset"]);
        Binding b; b.buffer = (__bridge id<MTLBuffer>)related; b.offset = offset;
        encoder->bindings[index] = b;
    } else if (event_name == "set_bytes") {
        NSUInteger index = number(json[@"index"], 30);
        require(length <= 4096 && (bytes || !length), "inline Metal bytes exceed supported size");
        Binding b; b.bytes = [NSData dataWithBytes:bytes length:length]; encoder->bindings[index] = b;
    } else if (event_name == "set_threadgroup") {
        NSUInteger index = number(json[@"index"], 30), length = number(json[@"length"]);
        require(length % 16 == 0, "dynamic threadgroup memory must be 16-byte aligned");
        encoder->memory[index] = length;
    } else if (event_name == "fence_update" || event_name == "fence_wait") {
        require(related != nullptr, "missing fence object");
        id<MTLFence> fence = (__bridge id<MTLFence>)related;
        id<MTLCommandQueue> queue = encoder->command.commandQueue;
        if (event_name == "fence_update") {
            std::set<uint64_t> pending;
            for (const auto &entry : s.outstanding)
                if (encoder->waited_passes.count(entry.second->serial)) pending.insert(entry.second->serial);
            s.fences[related] = {fence, queue, encoder->serial, std::move(pending)};
        }
        else if (!s.fences.count(related) || s.fences.at(related).queue != queue) {
            encoder->error = "unknown or cross-queue fence dependency is unsupported";
            if (s.selected == encoder) throw Failure(encoder->error);
        }
        else {
            const FenceOwner &owner = s.fences.at(related);
            if (!owner.completed) encoder->waited_passes.insert(owner.pass);
            encoder->waited_passes.insert(owner.predecessors.begin(), owner.predecessors.end());
        }
    } else if (event_name == "dispatch_begin") {
        dispatch_begin(s, encoder, json);
    } else if (event_name == "dispatch_end") {
        if (s.selected != encoder || s.finished) return;
        require(s.pending_dispatch, "dispatch_end without dispatch_begin"); s.pending_dispatch = false;
        [encoder->object memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (s.checkpoints && s.steps.count < s.count)
            for (const auto &entry : s.allocations)
                copy_buffer(s, *encoder, entry.second.object, entry.second.checkpoints.at(s.steps.count - 1));
        if (s.steps.count == s.count) {
            if (s.allocations.empty()) {
                std::string details;
                for (const auto &pipeline : s.used_pipelines) {
                    details += " function=" + str(pipeline->description[@"function"]) +
                        " reflected_resources=" + std::to_string(pipeline->arguments.count) +
                        " modern_count=" + (pipeline->modern_count == NSNotFound ? "nil" : std::to_string(pipeline->modern_count)) +
                        " legacy_count=" + (pipeline->legacy_count == NSNotFound ? "nil" : std::to_string(pipeline->legacy_count));
                    for (id<MTLBinding> argument in pipeline->arguments) {
                        details += str([NSString stringWithFormat:@" [slot=%lu type=%ld used=%@ argument=%@ active=%@]",
                            (unsigned long)argument.index, (long)argument.type,
                            [argument respondsToSelector:@selector(isUsed)] ? @(argument.used) : @"unavailable",
                            [argument respondsToSelector:@selector(isArgument)] ? @(argument.argument) : @"unavailable",
                            [argument respondsToSelector:@selector(isActive)] ? @([(MTLArgument *)argument isActive]) : @"unavailable"]);
                    }
                }
                throw Failure("capture has no buffer allocation oracle:" + details);
            }
            for (const auto &entry : s.allocations) copy_buffer(s, *encoder, entry.second.object, entry.second.expected);
            s.finished = true;
        }
    } else if (event_name == "encoder_end") {
        if (s.selected == encoder) {
            require(s.finished && !s.pending_dispatch, "capture dispatch window incomplete at encoder end"); s.ended = true;
            for (const auto &prior : s.required_predecessors)
                require(prior.second->command.status == MTLCommandBufferStatusCompleted || encoder->waited_passes.count(prior.first), "outstanding allocation predecessor lacks a same-queue fence wait");
            s.continuation_fence = [encoder->command.device newFence];
            require(s.continuation_fence != nil, "cannot allocate capture continuation fence");
            [encoder->object updateFence:s.continuation_fence];
        }
        s.encoders.erase(object);
    } else throw Failure("unknown capture event");
}
} // namespace

extern "C" __attribute__((visibility("default")))
void metal_xray_capture_event(const char *name, const void *object, const void *related,
                             const char *json, const void *bytes, size_t length) {
    @autoreleasepool {
        State &s = state(); std::unique_lock<std::mutex> lock(s.mutex);
        const bool discard = name && strcmp(name, "command_discard") == 0;
        if ((s.emitted || !s.failure.empty()) && !discard) return;
        @try {
            try {
                configure(s);
                NSDictionary *description = dictionary(json);
                const char *blocker = nullptr;
                id<MTLCommandBuffer> quiesce = name && strcmp(name, "gpu_event_signal") == 0 ?
                    signal_quiescence(s, object, related, description, blocker) : nil;
                if (quiesce) {
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                    if (s.quiescence_deadline == std::chrono::steady_clock::time_point{})
                        s.quiescence_deadline = deadline;
                    lock.unlock();
                    bool expired = false;
                    @try {
                        // Never hold the runtime mutex across GPU progress:
                        // Metal completion handlers need it to retire commands.
                        while (quiesce.status < MTLCommandBufferStatusCompleted) {
                            if (std::chrono::steady_clock::now() >= deadline) { expired = true; break; }
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                    } @finally { lock.lock(); }
                    if (expired) fail(s, "selected command quiescence exceeded 2 seconds");
                    else complete_command(s, quiesce);
                    return;
                }
                event(s, name, object, related, description, bytes, length, blocker);
            }
            catch (const std::exception &error) { fail(s, error.what()); }
        } @catch (NSException *exception) { fail(s, str(exception.reason)); }
        std::vector<id<MTLCommandBuffer>> pending;
        pending.swap(s.pending_registration);
        lock.unlock();
        // Metal may invoke completion during registration. Never hold our lock.
        for (id<MTLCommandBuffer> command : pending) {
            @try {
                [command addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                    @autoreleasepool { completion(state(), completed); }
                }];
            } @catch (NSException *exception) {
                std::lock_guard<std::mutex> failure_lock(s.mutex);
                fail(s, str(exception.reason));
            }
        }
    }
}

extern "C" __attribute__((visibility("default")))
int metal_xray_capture_needs_host_quiesce(void) {
    @autoreleasepool {
        State &s = state(); std::lock_guard<std::mutex> lock(s.mutex);
        if (s.emitted || !s.failure.empty()) return 0;
        @try {
            try {
                configure(s);
                return s.selected ? 1 : 0;
            } catch (const std::exception &error) { fail(s, error.what()); }
        } @catch (NSException *exception) { fail(s, str(exception.reason)); }
        return 0;
    }
}
