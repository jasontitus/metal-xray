#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits.h>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {
using Failure = std::runtime_error;
static void require(bool condition, const char *message) { if (!condition) throw Failure(message); }
static std::string str(NSString *s) { return s ? std::string(s.UTF8String) : std::string(); }
static NSString *text(const std::string &s) { return [NSString stringWithUTF8String:s.c_str()]; }
static NSString *string(id value) {
    require([value isKindOfClass:NSString.class] && [value length], "expected nonempty string");
    require([value rangeOfString:@"\0"].location == NSNotFound, "NUL in string");
    return value;
}
static NSDictionary *object(id value) { require([value isKindOfClass:NSDictionary.class], "expected JSON object"); return value; }
static NSArray *array(id value) { require([value isKindOfClass:NSArray.class], "expected JSON array"); return value; }
static uint64_t number(id value, uint64_t maximum = UINT64_MAX) {
    require([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID(), "expected unsigned integer");
    const char *s = [value stringValue].UTF8String;
    require(s && *s && *s != '-', "expected unsigned integer");
    char *end = nullptr; errno = 0; uint64_t n = strtoull(s, &end, 10);
    require(!errno && end && !*end && n <= maximum, "integer outside supported range");
    return n;
}
static NSString *hex(const void *bytes, size_t size) {
    static const char digits[] = "0123456789abcdef";
    std::string output(size * 2, '0'); const uint8_t *p = static_cast<const uint8_t *>(bytes);
    for (size_t i = 0; i < size; ++i) { output[2*i] = digits[p[i] >> 4]; output[2*i+1] = digits[p[i] & 15]; }
    return text(output);
}
static NSData *unhex(id value) {
    require([value isKindOfClass:NSString.class], "expected hex byte string");
    NSString *s = value;
    require(s.length % 2 == 0 && [s rangeOfCharacterFromSet:[[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdefABCDEF"] invertedSet]].location == NSNotFound, "invalid hex byte string");
    const char *p = s.UTF8String; NSMutableData *data = [NSMutableData dataWithLength:s.length / 2];
    uint8_t *out = static_cast<uint8_t *>(data.mutableBytes);
    auto digit = [](char c) -> unsigned { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; };
    for (NSUInteger i = 0; i < data.length; ++i) out[i] = (digit(p[2*i]) << 4) | digit(p[2*i+1]);
    return data;
}
static NSString *sha256(NSData *data) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_CTX context; CC_SHA256_Init(&context);
    const uint8_t *p = static_cast<const uint8_t *>(data.bytes); size_t remaining = data.length;
    while (remaining) { CC_LONG n = static_cast<CC_LONG>(std::min<size_t>(remaining, UINT32_MAX)); CC_SHA256_Update(&context, p, n); p += n; remaining -= n; }
    CC_SHA256_Final(digest, &context); return hex(digest, sizeof(digest));
}
static std::string canonical(NSString *path) {
    char resolved[PATH_MAX]; require(realpath(path.fileSystemRepresentation, resolved) != nullptr, "capture file does not exist");
    return resolved;
}
static constexpr uint64_t MAX_RESIDENT_BYTES = 2ull * 1024 * 1024 * 1024;
static void account_bytes(uint64_t &total, uint64_t size) {
    require(size <= MAX_RESIDENT_BYTES - total, "replay aggregate allocation byte budget exceeds 2 GiB");
    total += size;
}
static NSData *load_file(NSString *path, uint64_t size = UINT64_MAX) {
    struct stat info;
    require(stat(path.fileSystemRepresentation, &info) == 0 && S_ISREG(info.st_mode) && info.st_size >= 0, "capture path is not a regular file");
    require((uint64_t)info.st_size <= MAX_RESIDENT_BYTES, "replay file byte budget exceeds 2 GiB");
    require(size == UINT64_MAX || (uint64_t)info.st_size == size, "artifact size mismatch");
    NSData *data = [NSData dataWithContentsOfFile:path options:0 error:nil];
    require(data && data.length == (NSUInteger)info.st_size, "cannot read complete capture artifact"); return data;
}
static NSData *artifact(const std::string &root, id value) {
    NSDictionary *description = object(value); NSString *path = string(description[@"path"]);
    require(!path.isAbsolutePath, "artifact path must be relative");
    for (NSString *part in path.pathComponents) require(![part isEqual:@".."], "artifact path escapes capture directory");
    std::string resolved = canonical([text(root) stringByAppendingPathComponent:path]);
    require(resolved.compare(0, root.size() + 1, root + "/") == 0, "artifact path escapes capture directory");
    uint64_t size = number(description[@"size_bytes"], SIZE_MAX);
    NSData *data = load_file(text(resolved), size);
    NSString *expected = string(description[@"sha256"]);
    require(expected.length == 64 && [sha256(data) isEqual:expected.lowercaseString], "artifact SHA-256 mismatch");
    return data;
}
static size_t constant_size(MTLDataType type) {
    switch (type) {
        case MTLDataTypeBool: case MTLDataTypeChar: case MTLDataTypeUChar: return 1;
        case MTLDataTypeBool2: case MTLDataTypeChar2: case MTLDataTypeUChar2: return 2;
        case MTLDataTypeBool3: case MTLDataTypeBool4: case MTLDataTypeChar3: case MTLDataTypeChar4: case MTLDataTypeUChar3: case MTLDataTypeUChar4: return 4;
        case MTLDataTypeHalf: case MTLDataTypeShort: case MTLDataTypeUShort: return 2;
        case MTLDataTypeHalf2: case MTLDataTypeShort2: case MTLDataTypeUShort2: return 4;
        case MTLDataTypeHalf3: case MTLDataTypeHalf4: case MTLDataTypeShort3: case MTLDataTypeShort4: case MTLDataTypeUShort3: case MTLDataTypeUShort4: return 8;
        case MTLDataTypeFloat: case MTLDataTypeInt: case MTLDataTypeUInt: return 4;
        case MTLDataTypeFloat2: case MTLDataTypeInt2: case MTLDataTypeUInt2: return 8;
        case MTLDataTypeFloat3: case MTLDataTypeFloat4: case MTLDataTypeInt3: case MTLDataTypeInt4: case MTLDataTypeUInt3: case MTLDataTypeUInt4: return 16;
        case MTLDataTypeLong: case MTLDataTypeULong: return 8;
        case MTLDataTypeLong2: case MTLDataTypeULong2: return 16;
        case MTLDataTypeLong3: case MTLDataTypeLong4: case MTLDataTypeULong3: case MTLDataTypeULong4: return 32;
        default: throw Failure("unsupported function constant Metal type");
    }
}
struct Constant { NSUInteger index; MTLDataType type; NSData *bytes; };
struct Library { NSDictionary *description; NSData *bytes; id<MTLLibrary> object; };
struct Pipeline { NSDictionary *description; std::vector<Constant> constants; id<MTLComputePipelineState> object; NSArray *arguments; };
struct Buffer { NSData *initial; NSData *expected; id<MTLBuffer> object; };
struct Binding { NSUInteger index; std::string buffer; NSUInteger offset; NSData *bytes; };
struct Step {
    std::string pipeline;
    bool threads;
    MTLSize grid, group;
    std::vector<Binding> bindings;
    std::map<NSUInteger, NSUInteger> memory;
};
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
static MTLSize dimensions(id value) {
    NSArray *axes = array(value); require(axes.count == 3, "dispatch dimensions must have three axes");
    uint64_t x = number(axes[0], UINT32_MAX), y = number(axes[1], UINT32_MAX), z = number(axes[2], UINT32_MAX);
    require(x && y && z, "zero dispatch dimension"); return MTLSizeMake(x, y, z);
}
static void validate_options(NSDictionary *description) {
    number(description[@"language_version"]);
    require([@[@"safe", @"relaxed", @"fast"] containsObject:string(description[@"math_mode"])], "unsupported math mode");
}
static id<MTLLibrary> compile_source(id<MTLDevice> device, NSData *bytes, NSDictionary *description) {
    NSString *source = [[NSString alloc] initWithData:bytes encoding:NSUTF8StringEncoding]; require(source != nil, "source artifact is not UTF-8");
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)number(description[@"language_version"]);
    NSString *mode = description[@"math_mode"];
    if (@available(macOS 15.0, *)) {
        options.mathMode = [mode isEqual:@"safe"] ? MTLMathModeSafe : [mode isEqual:@"relaxed"] ? MTLMathModeRelaxed : MTLMathModeFast;
    } else {
        require(![mode isEqual:@"relaxed"], "relaxed math mode requires macOS 15 or later");
        options.fastMathEnabled = [mode isEqual:@"fast"];
    }
    NSError *error = nil; id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    if (!library) throw Failure("Metal source compilation failed: " + str(error.localizedDescription));
    return library;
}
static NSDictionary *replay(NSDictionary *request) {
    NSString *bundle_path = string(request[@"bundle"]); require(bundle_path.isAbsolutePath, "bundle path must be absolute");
    std::string resolved = canonical(bundle_path);
    std::string root = resolved.substr(0, resolved.find_last_of('/'));
    NSDictionary *bundle = object([NSJSONSerialization JSONObjectWithData:load_file(text(resolved)) options:0 error:nil]);
    require(number(bundle[@"version"]) == 1 && [string(bundle[@"kind"]) isEqual:@"metal_dispatch_capture"], "unsupported capture schema");
    require(bundle[@"complete"] == (__bridge id)kCFBooleanTrue, "capture is incomplete");
    NSString *backend = string(bundle[@"backend"]);
    require([@[@"mlx", @"sushi-cooler"] containsObject:backend], "unsupported capture backend");
    NSDictionary *scope = object(bundle[@"scope"]);
    require([string(scope[@"scheduling"]) isEqual:@"serialized_single_encoder"] && scope[@"instrumented"] == (__bridge id)kCFBooleanTrue, "unsupported capture scheduling");
    uint64_t count = number(scope[@"dispatches"], 1024); require(count > 0, "empty capture window");
    uint64_t repeats = request[@"repeats"] ? number(request[@"repeats"], 1024) : 1; require(repeats > 0, "repeats must be positive");
    NSDictionary *device_description = object(bundle[@"device"]);
    uint64_t registry_id = number(device_description[@"registry_id"]); string(device_description[@"name"]);
    NSArray *limitations = array(bundle[@"limitations"]); for (id limitation in limitations) string(limitation);
    std::map<std::string, Library> libraries;
    std::map<std::string, Pipeline> pipelines;
    std::map<std::string, Buffer> buffers;
    std::vector<Step> steps;
    uint64_t bytes_checked = 0;
    uint64_t resident_bytes = 0;
    require(array(bundle[@"buffers"]).count != 0, "capture has no buffer allocation oracle");
    // Account logical uses, not unique filenames: aliases in the manifest still allocate.
    for (id value in array(bundle[@"libraries"]))
        account_bytes(resident_bytes, number(object(object(value)[@"artifact"])[@"size_bytes"]));
    for (id value in array(bundle[@"buffers"])) {
        NSDictionary *description = object(value);
        uint64_t size = number(description[@"size_bytes"]);
        require(size <= MAX_RESIDENT_BYTES / 3, "replay aggregate allocation byte budget exceeds 2 GiB");
        account_bytes(resident_bytes, 3 * size); // Initial image, final oracle, GPU allocation.
        require(number(object(description[@"initial"])[@"size_bytes"]) == size &&
                number(object(description[@"expected"])[@"size_bytes"]) == size, "buffer artifact size mismatch");
    }
    for (id value in array(bundle[@"libraries"])) {
        NSDictionary *description = object(value); std::string identifier = str(string(description[@"id"]));
        NSString *kind = string(description[@"kind"]);
        require([kind isEqual:@"source"] || [kind isEqual:@"metallib"], "unsupported library kind");
        if ([kind isEqual:@"source"]) validate_options(description);
        Library library; library.description = description; library.bytes = artifact(root, description[@"artifact"]);
        require(library.bytes.length && libraries.emplace(identifier, library).second, "duplicate or empty library");
    }
    for (id value in array(bundle[@"pipelines"])) {
        NSDictionary *description = object(value); std::string identifier = str(string(description[@"id"]));
        require(libraries.count(str(string(description[@"library"]))) == 1, "pipeline references missing library");
        string(description[@"function"]); Pipeline pipeline; pipeline.description = description;
        std::set<NSUInteger> indices;
        for (id item in array(description[@"constants"])) {
            NSDictionary *constant = object(item); Constant c;
            c.index = number(constant[@"index"], 65535); c.type = (MTLDataType)number(constant[@"type"], UINT32_MAX);
            require(string(constant[@"hex"]).length == 2 * constant_size(c.type), "function constant size mismatch");
            c.bytes = unhex(constant[@"hex"]);
            account_bytes(resident_bytes, c.bytes.length);
            require(indices.insert(c.index).second, "duplicate function constant index"); pipeline.constants.push_back(c);
        }
        require(pipelines.emplace(identifier, pipeline).second, "duplicate pipeline id");
    }
    for (id value in array(bundle[@"buffers"])) {
        NSDictionary *description = object(value); std::string identifier = str(string(description[@"id"]));
        uint64_t size = number(description[@"size_bytes"], SIZE_MAX); require(size && size <= UINT64_MAX - bytes_checked, "invalid allocation size");
        Buffer b; b.initial = artifact(root, description[@"initial"]); b.expected = artifact(root, description[@"expected"]);
        require(b.initial.length == size && b.expected.length == size, "buffer allocation size mismatch");
        require(buffers.emplace(identifier, b).second, "duplicate buffer id"); bytes_checked += size;
    }
    for (id value in array(bundle[@"steps"])) {
        NSDictionary *description = object(value); Step step;
        step.pipeline = str(string(description[@"pipeline"])); require(pipelines.count(step.pipeline) == 1, "step references missing pipeline");
        NSString *kind = string(description[@"kind"]); require([kind isEqual:@"threads"] || [kind isEqual:@"threadgroups"], "unsupported dispatch kind");
        step.threads = [kind isEqual:@"threads"]; step.grid = dimensions(description[@"grid"]); step.group = dimensions(description[@"threads"]);
        require(step.group.width <= 1024 && step.group.height <= 1024 && step.group.depth <= 1024 && step.group.width * step.group.height * step.group.depth <= 1024, "unsupported threadgroup size");
        std::set<NSUInteger> indices;
        for (id item in array(description[@"bindings"])) {
            NSDictionary *binding = object(item); Binding b; b.index = number(binding[@"index"], 30); b.offset = 0; b.bytes = nil;
            require(indices.insert(b.index).second, "duplicate buffer binding index");
            if (binding[@"buffer"]) {
                require(!binding[@"hex"], "ambiguous buffer binding");
                b.buffer = str(string(binding[@"buffer"])); require(buffers.count(b.buffer) == 1, "binding references missing buffer");
                b.offset = number(binding[@"offset"]); require(b.offset < buffers.at(b.buffer).initial.length, "buffer offset outside allocation");
            } else {
                require([binding[@"hex"] isKindOfClass:NSString.class] && [binding[@"hex"] length] <= 8192, "inline bytes exceed Metal limit");
                b.bytes = unhex(binding[@"hex"]);
                account_bytes(resident_bytes, b.bytes.length);
            }
            step.bindings.push_back(b);
        }
        for (id item in array(description[@"threadgroup_memory"])) {
            NSDictionary *memory = object(item); NSUInteger index = number(memory[@"index"], 30), length = number(memory[@"length"]);
            require(length % 16 == 0, "dynamic threadgroup memory must be 16-byte aligned");
            require(step.memory.emplace(index, length).second, "duplicate threadgroup memory index");
        }
        steps.push_back(step);
    }
    require(steps.size() == count, "capture dispatch count mismatch");
    std::string candidate_pipeline; NSData *candidate_source = nil;
    if (request[@"candidate"]) {
        NSDictionary *candidate = object(request[@"candidate"]);
        candidate_pipeline = str(string(candidate[@"pipeline"])); require(pipelines.count(candidate_pipeline) == 1, "candidate references missing pipeline");
        require(std::any_of(steps.begin(), steps.end(), [&](const Step &step) { return step.pipeline == candidate_pipeline; }), "candidate pipeline is not used by any captured step");
        NSString *source_path = string(candidate[@"source"]); require(source_path.isAbsolutePath, "candidate source path must be absolute");
        struct stat candidate_info;
        require(stat(source_path.fileSystemRepresentation, &candidate_info) == 0 && candidate_info.st_size >= 0, "candidate source is unavailable");
        account_bytes(resident_bytes, (uint64_t)candidate_info.st_size);
        candidate_source = load_file(source_path);
        NSString *digest = string(candidate[@"sha256"]);
        require(digest.length == 64 && [sha256(candidate_source) isEqual:digest.lowercaseString], "candidate SHA-256 mismatch");
        NSDictionary *original = libraries.at(str(pipelines.at(candidate_pipeline).description[@"library"])).description;
        require([original[@"kind"] isEqual:@"source"], "metallib candidate replacement requires unavailable explicit compile options");
    }
    // No Metal work occurs until every referenced blob, candidate and step is verified.
    id<MTLDevice> device = nil;
    for (id<MTLDevice> available in MTLCopyAllDevices()) if (available.registryID == registry_id) { device = available; break; }
    require(device != nil, "captured Metal device is unavailable");
    for (auto &entry : libraries) {
        Library &library = entry.second;
        if ([library.description[@"kind"] isEqual:@"source"]) library.object = compile_source(device, library.bytes, library.description);
        else {
            NSData *owner = library.bytes;
            dispatch_data_t data = dispatch_data_create(owner.bytes, owner.length, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{ (void)owner; });
            NSError *error = nil; library.object = [device newLibraryWithData:data error:&error];
            if (!library.object) throw Failure("Metal library loading failed: " + str(error.localizedDescription));
        }
    }
    for (auto &entry : pipelines) {
        Pipeline &pipeline = entry.second; Library &original = libraries.at(str(pipeline.description[@"library"]));
        id<MTLLibrary> library = entry.first == candidate_pipeline ? compile_source(device, candidate_source, original.description) : original.object;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        for (const Constant &c : pipeline.constants) [values setConstantValue:c.bytes.bytes type:c.type atIndex:c.index];
        NSError *error = nil;
        id<MTLFunction> function = [library newFunctionWithName:pipeline.description[@"function"] constantValues:values error:&error];
        auto context = [&]() {
            return str([NSString stringWithFormat:@"function=%@ pipeline=%@ library=%@ constants=%@ NSError=%@/%ld: %@",
                pipeline.description[@"function"], text(entry.first), pipeline.description[@"library"],
                pipeline.description[@"constants"], error.domain, (long)error.code, error.localizedDescription]);
        };
        if (!function) throw Failure("Metal function specialization failed: " + context());
        MTLComputePipelineReflection *reflection = nil;
        error = nil;
        pipeline.object = [device newComputePipelineStateWithFunction:function options:MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo reflection:&reflection error:&error];
        NSArray *modern = nil;
        if (@available(macOS 13.0, *)) modern = reflection.bindings;
        NSArray *legacy = reflection.arguments;
        if (!pipeline.object || (!modern && !legacy))
            throw Failure("pipeline resource reflection unavailable: " + context() +
                str([NSString stringWithFormat:@" PSO=%d reflection=%d arguments=%@ bindings=%@",
                    pipeline.object != nil, reflection != nil, legacy ? @(legacy.count) : @"nil", modern ? @(modern.count) : @"nil"]));
        pipeline.arguments = modern ?: legacy;
    }
    for (auto &entry : buffers) {
        Buffer &b = entry.second; b.object = [device newBufferWithLength:b.initial.length options:MTLResourceStorageModeShared];
        require(b.object != nil, "cannot allocate replay buffer");
    }
    for (const Step &step : steps) {
        id<MTLComputePipelineState> pipeline = pipelines.at(step.pipeline).object;
        for (id<MTLBufferBinding, MTLThreadgroupBinding> argument in pipelines.at(step.pipeline).arguments) {
            // Match capture's conservative reflected resource ABI, including unused declarations.
            if (argument.type == MTLBindingTypeBuffer) {
                auto binding = std::find_if(step.bindings.begin(), step.bindings.end(), [&](const Binding &b) { return b.index == argument.index; });
                require(binding != step.bindings.end(), "missing active replay buffer binding");
                NSUInteger required = std::max<NSUInteger>(argument.bufferDataSize, 1);
                if (binding->bytes) require(binding->bytes.length >= required, "inline bytes shorter than reflected argument");
                else require(buffers.at(binding->buffer).initial.length - binding->offset >= required, "buffer shorter than reflected argument");
                try { plain_buffer_type(argument.bufferDataType, argument.bufferStructType, nil); }
                catch (const Failure &error) {
                    throw Failure("function '" + str(pipelines.at(step.pipeline).description[@"function"]) + "' buffer[" +
                        std::to_string(argument.index) + "] MTLDataType=" +
                        std::to_string((NSUInteger)argument.bufferDataType) + ": " + error.what());
                }
            } else if (argument.type == MTLBindingTypeThreadgroupMemory) {
                require(step.memory.count(argument.index) && step.memory.at(argument.index) >= std::max<NSUInteger>(argument.threadgroupMemoryDataSize, 1), "missing active replay threadgroup memory binding");
            } else throw Failure("unsupported active texture, sampler or indirect replay resource");
        }
        require(step.group.width * step.group.height * step.group.depth <= pipeline.maxTotalThreadsPerThreadgroup, "threadgroup exceeds pipeline limit");
        MTLSize maximum = device.maxThreadsPerThreadgroup;
        require(step.group.width <= maximum.width && step.group.height <= maximum.height && step.group.depth <= maximum.depth, "threadgroup exceeds device axes");
        uint64_t memory = pipeline.staticThreadgroupMemoryLength;
        for (const auto &entry : step.memory) { require(entry.second <= device.maxThreadgroupMemoryLength - std::min<uint64_t>(memory, device.maxThreadgroupMemoryLength), "threadgroup memory exceeds device limit"); memory += entry.second; }
        require(memory <= device.maxThreadgroupMemoryLength, "threadgroup memory exceeds device limit");
    }
    id<MTLCommandQueue> queue = [device newCommandQueue]; require(queue != nil, "cannot create replay command queue");
    uint64_t mismatch_count = 0, steps_replayed = 0;
    NSMutableArray *mismatches = nil;
    for (uint64_t repeat = 0; repeat < repeats; ++repeat) {
        for (auto &entry : buffers) memcpy(entry.second.object.contents, entry.second.initial.bytes, entry.second.initial.length);
        id<MTLCommandBuffer> command = [queue commandBuffer]; require(command != nil, "cannot create replay command buffer");
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder]; require(encoder != nil, "cannot create replay encoder");
        std::set<NSUInteger> previous_bindings, previous_memory;
        for (const Step &step : steps) {
            [encoder setComputePipelineState:pipelines.at(step.pipeline).object];
            for (NSUInteger index : previous_bindings) [encoder setBuffer:nil offset:0 atIndex:index];
            for (NSUInteger index : previous_memory) [encoder setThreadgroupMemoryLength:0 atIndex:index];
            previous_bindings.clear(); previous_memory.clear();
            for (const Binding &binding : step.bindings) {
                if (binding.bytes) [encoder setBytes:binding.bytes.bytes length:binding.bytes.length atIndex:binding.index];
                else [encoder setBuffer:buffers.at(binding.buffer).object offset:binding.offset atIndex:binding.index];
                previous_bindings.insert(binding.index);
            }
            for (const auto &entry : step.memory) { [encoder setThreadgroupMemoryLength:entry.second atIndex:entry.first]; previous_memory.insert(entry.first); }
            if (step.threads) [encoder dispatchThreads:step.grid threadsPerThreadgroup:step.group];
            else [encoder dispatchThreadgroups:step.grid threadsPerThreadgroup:step.group];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) throw Failure("replay command buffer failed: " + str(command.error.localizedDescription));
        steps_replayed += steps.size();
        for (const auto &entry : buffers) {
            const Buffer &b = entry.second;
            const uint8_t *actual = static_cast<const uint8_t *>(b.object.contents), *expected = static_cast<const uint8_t *>(b.expected.bytes);
            uint64_t buffer_mismatches = 0;
            for (NSUInteger i = 0; i < b.expected.length; ++i) buffer_mismatches += actual[i] != expected[i];
            mismatch_count += buffer_mismatches;
            if (buffer_mismatches && mismatches.count < 16) {
                if (!mismatches) mismatches = [NSMutableArray array];
                for (NSUInteger i = 0; i < b.expected.length && mismatches.count < 16; ++i)
                    if (actual[i] != expected[i])
                        [mismatches addObject:@{@"repeat":@(repeat), @"buffer":text(entry.first), @"offset":@(i),
                            @"expected":@(expected[i]), @"actual":@(actual[i])}];
            }
        }
    }
    NSMutableDictionary *result = [@{@"ok":@(mismatch_count == 0), @"correctness_eligible":@(mismatch_count == 0), @"backend":backend,
        @"device":@{@"name":device.name, @"registry_id":@(device.registryID)}, @"steps_replayed":@(steps_replayed),
        @"bytes_checked":@(bytes_checked * repeats), @"mismatch_count":@(mismatch_count), @"limitations":limitations} mutableCopy];
    if (mismatch_count) {
        result[@"error"] = @"final allocation bytes differ from capture oracle";
        result[@"mismatches"] = mismatches;
    }
    return result;
}
static NSDictionary *failed(NSString *message) {
    return @{@"ok":@NO, @"correctness_eligible":@NO, @"backend":[NSNull null], @"device":[NSNull null],
        @"steps_replayed":@0, @"bytes_checked":@0, @"mismatch_count":@0, @"error":message,
        @"limitations":@[@"No correctness claim is made for an invalid or unsupported capture."]};
}
} // namespace
int main() {
    @autoreleasepool {
        NSDictionary *result = nil;
        @try {
            try {
                NSData *input = [[NSFileHandle fileHandleWithStandardInput] readDataToEndOfFile];
                result = replay(object([NSJSONSerialization JSONObjectWithData:input options:0 error:nil]));
            } catch (const std::exception &error) { result = failed(text(error.what())); }
        } @catch (NSException *exception) { result = failed(exception.reason ?: @"native replay exception"); }
        NSData *json = [NSJSONSerialization dataWithJSONObject:result options:0 error:nil];
        if (!json) return 2;
        fwrite(json.bytes, 1, json.length, stdout); fputc('\n', stdout); return 0;
    }
}
