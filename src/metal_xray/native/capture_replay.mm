#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <dispatch/dispatch.h>
#include <cmath>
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
static double finite_double(id value) {
    require([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID(), "expected finite number");
    double d = [value doubleValue];
    require(std::isfinite(d), "expected finite number");
    return d;
}
static uint64_t integer_strict(id value, uint64_t maximum = UINT64_MAX) {
    require([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID(), "expected unsigned integer");
    require(!CFNumberIsFloatType((__bridge CFNumberRef)value), "expected integer");
    return number(value, maximum);
}
enum class ToleranceDtype { BF16, F16, F32 };
struct BufferTolerance {
    ToleranceDtype dtype = ToleranceDtype::F32;
    size_t elem_size = 4;
    double atol = 0.0;
    double rtol = 0.0;
    bool has_max_ulp = false;
    uint64_t max_ulp = 0;
};
struct ObservedError {
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    uint64_t max_ulp_err = 0;
    uint64_t elements_differing = 0;
    void merge(const ObservedError &other) {
        if (std::isfinite(other.max_abs_err) && other.max_abs_err > max_abs_err) max_abs_err = other.max_abs_err;
        if (std::isfinite(other.max_rel_err) && other.max_rel_err > max_rel_err) max_rel_err = other.max_rel_err;
        if (other.max_ulp_err > max_ulp_err) max_ulp_err = other.max_ulp_err;
        elements_differing += other.elements_differing;
    }
    NSDictionary *to_json() const {
        return @{
            @"max_abs_err": @(std::isfinite(max_abs_err) ? max_abs_err : 0.0),
            @"max_rel_err": @(std::isfinite(max_rel_err) ? max_rel_err : 0.0),
            @"max_ulp_err": @(max_ulp_err),
            @"elements_differing": @(elements_differing)
        };
    }
};
struct DecodedFloat {
    double value;
    int64_t ordered;
    bool is_nan;
    bool is_inf;
    bool sign;
};
static DecodedFloat decode_bf16(uint16_t b) {
    bool sign = (b >> 15) != 0;
    uint32_t exp = (b >> 7) & 0xFFu;
    uint32_t frac = b & 0x7Fu;
    bool is_nan = (exp == 0xFFu && frac != 0);
    bool is_inf = (exp == 0xFFu && frac == 0);
    double val = 0.0;
    if (!is_nan && !is_inf) {
        if (exp == 0) {
            val = std::ldexp((double)frac, -133);
            if (sign) val = -val;
        } else {
            uint32_t u = ((uint32_t)b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            val = (double)f;
        }
    }
    int64_t mag = (int64_t)(b & 0x7FFFu);
    int64_t ordered = sign ? -mag : mag;
    return {val, ordered, is_nan, is_inf, sign};
}
static DecodedFloat decode_f16(uint16_t b) {
    bool sign = (b >> 15) != 0;
    uint32_t exp = (b >> 10) & 0x1Fu;
    uint32_t frac = b & 0x3FFu;
    bool is_nan = (exp == 0x1Fu && frac != 0);
    bool is_inf = (exp == 0x1Fu && frac == 0);
    double val = 0.0;
    if (!is_nan && !is_inf) {
        if (exp == 0) val = std::ldexp((double)frac, -24);
        else val = std::ldexp((double)(1024u + frac), (int)exp - 25);
        if (sign) val = -val;
    }
    int64_t mag = (int64_t)(b & 0x7FFFu);
    int64_t ordered = sign ? -mag : mag;
    return {val, ordered, is_nan, is_inf, sign};
}
static DecodedFloat decode_f32(uint32_t b) {
    bool sign = (b >> 31) != 0;
    uint32_t exp = (b >> 23) & 0xFFu;
    uint32_t frac = b & 0x7FFFFFu;
    bool is_nan = (exp == 0xFFu && frac != 0);
    bool is_inf = (exp == 0xFFu && frac == 0);
    double val = 0.0;
    if (!is_nan && !is_inf) {
        if (exp == 0) {
            val = std::ldexp((double)frac, -149);
            if (sign) val = -val;
        } else {
            float f = 0.0f;
            std::memcpy(&f, &b, sizeof(f));
            val = (double)f;
        }
    }
    int64_t mag = (int64_t)(b & 0x7FFFFFFFu);
    int64_t ordered = sign ? -mag : mag;
    return {val, ordered, is_nan, is_inf, sign};
}
static id format_decoded_for_json(const DecodedFloat &d) {
    if (d.is_nan) return @"nan";
    if (d.is_inf) return d.sign ? @"-inf" : @"inf";
    return std::isfinite(d.value) ? (id)@(d.value) : (id)@"nonfinite";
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
    NSData *data = [[NSData alloc] initWithContentsOfFile:path options:0 error:nil];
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
static NSString *verify_fingerprint(id value) {
    NSDictionary *description = object(value);
    NSString *path = string(description[@"path"]), *expected = string(description[@"sha256"]);
    require(path.isAbsolutePath && expected.length == 64, "invalid provenance file fingerprint");
    struct stat info;
    require(stat(path.fileSystemRepresentation, &info) == 0 && S_ISREG(info.st_mode) && info.st_size >= 0 &&
            (uint64_t)info.st_size == number(description[@"bytes"]), "provenance file extent mismatch");
    std::ifstream input(path.fileSystemRepresentation, std::ios::binary);
    require(input.good(), "cannot read provenance file");
    CC_SHA256_CTX context; CC_SHA256_Init(&context);
    char chunk[65536];
    while (input) {
        input.read(chunk, sizeof(chunk));
        if (input.gcount()) CC_SHA256_Update(&context, chunk, (CC_LONG)input.gcount());
    }
    require(input.eof(), "cannot read complete provenance file");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(digest, &context);
    require([hex(digest, sizeof(digest)) isEqual:expected], "provenance file SHA-256 mismatch");
    return path;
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
static bool constants_equal(id left_value, id right_value) {
    NSArray *left = array(left_value), *right = array(right_value);
    require(left.count <= 65536 && right.count <= 65536, "too many function constants");
    if (left.count != right.count) return false;
    auto index = [](id value) -> NSUInteger {
        NSDictionary *constant = object(value);
        NSUInteger slot = number(constant[@"index"], 65535);
        MTLDataType type = (MTLDataType)number(constant[@"type"], UINT32_MAX);
        NSString *bytes = string(constant[@"hex"]);
        require(bytes.length == 2 * constant_size(type) &&
                [bytes rangeOfCharacterFromSet:[[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdefABCDEF"] invertedSet]].location == NSNotFound,
                "invalid function constant bytes");
        return slot;
    };
    // Compare indexed views, not rewritten JSON: the hashed proof remains intact.
    std::map<NSUInteger, NSDictionary *> remaining;
    for (id constant in left)
        require(remaining.emplace(index(constant), constant).second, "duplicate function constant index");
    for (id constant in right) {
        auto found = remaining.find(index(constant));
        if (found == remaining.end() || ![found->second isEqual:constant]) return false;
        remaining.erase(found);
    }
    return remaining.empty();
}
struct Constant { NSUInteger index; MTLDataType type; NSData *bytes; };
struct Library { NSDictionary *description; NSDictionary *effective_description; NSData *bytes; id<MTLLibrary> object; };
struct Pipeline { NSDictionary *description; std::vector<Constant> constants; id<MTLComputePipelineState> object[2]; NSArray *arguments[2]; };
struct Candidate {
    std::string pipeline;
    NSData *bytes = nil;
    NSString *digest = nil;
    NSString *kind = @"source";
    id<MTLComputePipelineState> object = nil;
    NSArray *arguments = nil;
    NSMutableDictionary *result = nil;
};
struct CandidateArtifact { NSData *bytes; size_t pending; };
struct Buffer {
    NSData *initial;
    id<MTLBuffer> expected_object;
    NSData *expected;
    id<MTLBuffer> object;
    bool initial_equals_expected = false;
    bool matches_initial = false;
};
struct Binding { NSUInteger index; std::string buffer; NSUInteger offset; NSData *bytes; };

static bool equal_bytes(const uint8_t *a, const uint8_t *b, size_t length) {
    if (length < (1u << 20)) return memcmp(a, b, length) == 0;
    const size_t chunks = 8;
    const size_t step = (length + chunks - 1) / chunks;
    std::atomic<bool> mismatch{false};
    std::atomic<bool> *mismatch_ptr = &mismatch;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t chunk) {
        if (mismatch_ptr->load(std::memory_order_relaxed)) return;
        size_t offset = chunk * step;
        if (offset >= length) return;
        size_t count = std::min(step, length - offset);
        if (memcmp(a + offset, b + offset, count) != 0) mismatch_ptr->store(true, std::memory_order_relaxed);
    });
    return !mismatch.load(std::memory_order_relaxed);
}
struct Step {
    std::string pipeline;
    bool threads;
    MTLSize grid, group;
    std::vector<Binding> bindings;
    std::map<NSUInteger, NSUInteger> memory;
};
using Checkpoint = std::map<std::string, NSData *>;
static NSString *thermal_state() {
    switch (NSProcessInfo.processInfo.thermalState) {
        case NSProcessInfoThermalStateNominal: return @"nominal";
        case NSProcessInfoThermalStateFair: return @"fair";
        case NSProcessInfoThermalStateSerious: return @"serious";
        case NSProcessInfoThermalStateCritical: return @"critical";
    }
    return @"unknown";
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
    NSDictionary *search = request[@"search"] ? object(request[@"search"]) : nil;
    uint64_t search_rounds = 0;
    NSArray *candidate_requests = nil;
    if (search) {
        require(!request[@"candidate"] && !request[@"benchmark"] && !request[@"repeats"],
                "search is mutually exclusive with candidate, benchmark and repeats");
        search_rounds = number(search[@"rounds"], 5);
        require(!CFNumberIsFloatType((__bridge CFNumberRef)search[@"rounds"]), "search rounds must be an integer");
        require(search_rounds > 0, "search requires 1..5 rounds");
        candidate_requests = array(search[@"candidates"]);
        require(candidate_requests.count > 0 && candidate_requests.count <= 64, "search requires 1..64 candidates");
        std::set<std::string> ids;
        for (id value in candidate_requests) {
            NSString *identifier = string(object(value)[@"id"]);
            require(identifier.length <= 64 &&
                    [identifier rangeOfCharacterFromSet:[[NSCharacterSet characterSetWithCharactersInString:
                        @"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"] invertedSet]].location == NSNotFound,
                    "search candidate id must be safe ASCII");
            require(ids.insert(str(identifier)).second, "duplicate search candidate id");
        }
    }
    NSDictionary *compile_options = nil;
    NSString *override_math_mode = nil;
    NSNumber *override_language_version = nil;
    if (request[@"compile_options"] && request[@"compile_options"] != [NSNull null]) {
        compile_options = object(request[@"compile_options"]);
        require(compile_options.count > 0, "compile_options must specify math_mode or language_version");
        for (id key in compile_options) {
            require([key isKindOfClass:NSString.class] &&
                    ([key isEqual:@"math_mode"] || [key isEqual:@"language_version"]),
                    "unknown compile_options key");
        }
        if (compile_options[@"math_mode"]) {
            override_math_mode = string(compile_options[@"math_mode"]);
            require([@[@"safe", @"relaxed", @"fast"] containsObject:override_math_mode], "unsupported compile_options math_mode");
        }
        if (compile_options[@"language_version"]) {
            uint64_t lv = integer_strict(compile_options[@"language_version"], UINT32_MAX);
            require(lv >= 1, "compile_options language_version must be positive");
            override_language_version = @(lv);
        }
    }
    uint64_t capture_loads = 0, buffer_allocations = 0, baseline_compilations = 0;
    uint64_t candidate_compilations = 0, candidate_cache_hits = 0;
    uint64_t candidate_artifact_cache_hits = 0, retained_candidate_bytes = 0, retained_candidate_bytes_peak = 0;
    NSString *bundle_path = string(request[@"bundle"]); require(bundle_path.isAbsolutePath, "bundle path must be absolute");
    std::string resolved = canonical(bundle_path);
    std::string root = resolved.substr(0, resolved.find_last_of('/'));
    struct stat bundle_info;
    require(stat(bundle_path.fileSystemRepresentation, &bundle_info) == 0 && bundle_info.st_size >= 0 &&
            bundle_info.st_size <= 16 * 1024 * 1024, "capture manifest exceeds JSON byte budget");
    NSData *bundle_data = load_file(text(resolved));
    ++capture_loads;
    if (request[@"bundle_sha256"])
        require([sha256(bundle_data) isEqual:string(request[@"bundle_sha256"])], "capture manifest SHA-256 mismatch");
    NSDictionary *bundle = object([NSJSONSerialization JSONObjectWithData:bundle_data options:0 error:nil]);
    require(number(bundle[@"version"]) == 1 && [string(bundle[@"kind"]) isEqual:@"metal_dispatch_capture"], "unsupported capture schema");
    require(bundle[@"complete"] == (__bridge id)kCFBooleanTrue, "capture is incomplete");
    NSString *backend = string(bundle[@"backend"]);
    require([@[@"mlx", @"sushi-cooler"] containsObject:backend], "unsupported capture backend");
    NSDictionary *scope = object(bundle[@"scope"]);
    require([string(scope[@"scheduling"]) isEqual:@"serialized_single_encoder"] && scope[@"instrumented"] == (__bridge id)kCFBooleanTrue, "unsupported capture scheduling");
    uint64_t count = number(scope[@"dispatches"], 1024); require(count > 0, "empty capture window");
    uint64_t repeats = request[@"repeats"] ? number(request[@"repeats"], 1024) : 1; require(repeats > 0, "repeats must be positive");
    uint64_t rounds = 0;
    if (request[@"benchmark"]) {
        rounds = number(object(request[@"benchmark"])[@"rounds"], 100);
        require(rounds >= 5 && repeats == 1, "benchmark requires 5..100 rounds and one execution per sample");
    }
    NSDictionary *device_description = object(bundle[@"device"]);
    uint64_t registry_id = number(device_description[@"registry_id"]); string(device_description[@"name"]);
    NSArray *limitations = array(bundle[@"limitations"]); for (id limitation in limitations) string(limitation);
    std::map<std::string, Library> libraries;
    std::map<std::string, Pipeline> pipelines;
    std::map<std::string, Buffer> buffers;
    std::vector<Step> steps;
    std::vector<Checkpoint> checkpoints;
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
    if (bundle[@"checkpoints"]) {
        NSArray *rows = array(bundle[@"checkpoints"]);
        require(rows.count == count && [scope[@"oracle"] isEqual:@"per-step-known-allocations"], "checkpoint oracle coverage mismatch");
        for (NSUInteger i = 0; i < rows.count; ++i) {
            NSDictionary *row = object(rows[i]);
            require(number(row[@"step"]) == i, "checkpoint order mismatch");
            for (id image in array(row[@"buffers"]))
                if (i + 1 != count) account_bytes(resident_bytes, number(object(object(image)[@"expected"])[@"size_bytes"]));
        }
    } else require(!scope[@"oracle"] || [scope[@"oracle"] isEqual:@"final-window"], "missing per-step checkpoints");
    bool has_source_library = false;
    bool has_metallib_library = false;
    for (id value in array(bundle[@"libraries"])) {
        NSDictionary *description = object(value); std::string identifier = str(string(description[@"id"]));
        NSString *kind = string(description[@"kind"]);
        require([kind isEqual:@"source"] || [kind isEqual:@"metallib"], "unsupported library kind");
        NSDictionary *effective = description;
        if ([kind isEqual:@"source"]) {
            has_source_library = true;
            validate_options(description);
            if (compile_options) {
                NSMutableDictionary *merged = [description mutableCopy];
                if (override_math_mode) merged[@"math_mode"] = override_math_mode;
                if (override_language_version) merged[@"language_version"] = override_language_version;
                validate_options(merged);
                effective = merged;
            }
        } else {
            has_metallib_library = true;
        }
        Library library; library.description = description; library.effective_description = effective; library.bytes = artifact(root, description[@"artifact"]);
        require(library.bytes.length && libraries.emplace(identifier, library).second, "duplicate or empty library");
    }
    if (compile_options) {
        require(!has_metallib_library, "compile_options override is unsupported for metallib captures");
        require(has_source_library, "compile_options override requires at least one source library");
    }
    id effective_compile_options = [NSNull null];
    if (has_source_library) {
        NSMutableDictionary *per_lib = [NSMutableDictionary dictionary];
        NSString *common_mode = nil;
        NSNumber *common_ver = nil;
        bool same_mode = true, same_ver = true;
        for (const auto &entry : libraries) {
            if (![entry.second.effective_description[@"kind"] isEqual:@"source"]) continue;
            NSString *m = entry.second.effective_description[@"math_mode"];
            NSNumber *v = @(number(entry.second.effective_description[@"language_version"]));
            per_lib[text(entry.first)] = @{@"math_mode": m, @"language_version": v};
            if (!common_mode) { common_mode = m; common_ver = v; }
            else {
                if (![common_mode isEqual:m]) same_mode = false;
                if (![common_ver isEqual:v]) same_ver = false;
            }
        }
        if (same_mode && same_ver) {
            effective_compile_options = @{@"math_mode": common_mode, @"language_version": common_ver};
        } else {
            effective_compile_options = @{
                @"math_mode": same_mode ? (id)common_mode : (id)[NSNull null],
                @"language_version": same_ver ? (id)common_ver : (id)[NSNull null],
                @"libraries": per_lib
            };
        }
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
        uint64_t size = number(description[@"size_bytes"], SIZE_MAX); require(size > 0, "invalid allocation size");
        Buffer b; b.initial = artifact(root, description[@"initial"]); b.expected = artifact(root, description[@"expected"]);
        require(b.initial.length == size && b.expected.length == size, "buffer allocation size mismatch");
        NSString *init_sha = string(object(description[@"initial"])[@"sha256"]).lowercaseString;
        NSString *exp_sha = string(object(description[@"expected"])[@"sha256"]).lowercaseString;
        b.initial_equals_expected = [init_sha isEqual:exp_sha] &&
            equal_bytes(static_cast<const uint8_t *>(b.initial.bytes), static_cast<const uint8_t *>(b.expected.bytes), size);
        require(buffers.emplace(identifier, b).second, "duplicate buffer id");
    }
    std::map<std::string, BufferTolerance> tolerances;
    id normalized_tolerance = [NSNull null];
    NSString *correctness_mode = @"byte_exact";
    if (request[@"tolerance"] && request[@"tolerance"] != [NSNull null]) {
        NSDictionary *tol_obj = object(request[@"tolerance"]);
        require(tol_obj.count == 1 && tol_obj[@"buffers"] != nil, "tolerance must contain only 'buffers'");
        NSDictionary *tol_buffers = object(tol_obj[@"buffers"]);
        require(tol_buffers.count > 0, "tolerance.buffers must be non-empty");
        NSMutableDictionary *norm_buffers = [NSMutableDictionary dictionary];
        for (id key in tol_buffers) {
            NSString *buf_name = string(key);
            std::string buf_id = str(buf_name);
            require(buffers.count(buf_id) == 1, "tolerance buffer does not exist in capture");
            NSDictionary *spec = object(tol_buffers[buf_name]);
            for (id skey in spec) {
                require([skey isKindOfClass:NSString.class] &&
                        ([skey isEqual:@"dtype"] || [skey isEqual:@"atol"] || [skey isEqual:@"rtol"] || [skey isEqual:@"max_ulp"]),
                        "unknown tolerance buffer spec key");
            }
            NSString *dtype_str = string(spec[@"dtype"]);
            BufferTolerance bt;
            if ([dtype_str isEqual:@"bf16"]) { bt.dtype = ToleranceDtype::BF16; bt.elem_size = 2; }
            else if ([dtype_str isEqual:@"f16"]) { bt.dtype = ToleranceDtype::F16; bt.elem_size = 2; }
            else if ([dtype_str isEqual:@"f32"]) { bt.dtype = ToleranceDtype::F32; bt.elem_size = 4; }
            else throw Failure("unsupported tolerance dtype");
            require(buffers.at(buf_id).initial.length % bt.elem_size == 0, "tolerance buffer size is not divisible by element size");
            if (spec[@"atol"]) {
                bt.atol = finite_double(spec[@"atol"]);
                require(bt.atol >= 0.0 && bt.atol <= 1.0, "tolerance atol must be in [0.0, 1.0]");
            }
            if (spec[@"rtol"]) {
                bt.rtol = finite_double(spec[@"rtol"]);
                require(bt.rtol >= 0.0 && bt.rtol <= 1.0, "tolerance rtol must be in [0.0, 1.0]");
            }
            if (spec[@"max_ulp"] && spec[@"max_ulp"] != [NSNull null]) {
                bt.max_ulp = integer_strict(spec[@"max_ulp"], 16);
                bt.has_max_ulp = true;
            }
            require(bt.atol > 0.0 || bt.rtol > 0.0 || bt.has_max_ulp,
                    "tolerance buffer spec must specify atol > 0, rtol > 0, or max_ulp");
            tolerances.emplace(buf_id, bt);
            NSMutableDictionary *norm_spec = [@{@"dtype": dtype_str, @"atol": @(bt.atol), @"rtol": @(bt.rtol)} mutableCopy];
            if (bt.has_max_ulp) norm_spec[@"max_ulp"] = @(bt.max_ulp);
            norm_buffers[buf_name] = norm_spec;
        }
        normalized_tolerance = @{@"buffers": norm_buffers};
        correctness_mode = @"typed_tolerance";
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
    if (bundle[@"checkpoints"]) {
        std::set<std::string> known;
        NSArray *rows = bundle[@"checkpoints"];
        for (NSUInteger i = 0; i < steps.size(); ++i) {
            for (const Binding &binding : steps[i].bindings) if (!binding.buffer.empty()) known.insert(binding.buffer);
            Checkpoint checkpoint;
            for (id value in array(object(rows[i])[@"buffers"])) {
                NSDictionary *image = object(value);
                std::string identifier = str(string(image[@"buffer"]));
                require(known.count(identifier), "checkpoint references allocation before first use");
                NSDictionary *description = object(image[@"expected"]);
                const Buffer &buffer = buffers.at(identifier);
                require(number(description[@"size_bytes"]) == buffer.initial.length, "checkpoint allocation size mismatch");
                NSData *expected;
                if (i + 1 == steps.size()) {
                    NSDictionary *final_description = nil;
                    for (NSDictionary *row in bundle[@"buffers"])
                        if ([row[@"id"] isEqual:text(identifier)]) { final_description = row[@"expected"]; break; }
                    require([description isEqual:final_description], "final checkpoint must reference final oracle");
                    expected = buffer.expected;
                } else expected = artifact(root, description);
                require(checkpoint.emplace(identifier, expected).second, "duplicate checkpoint allocation");
            }
            require(checkpoint.size() == known.size(), "incomplete checkpoint allocation coverage");
            checkpoints.push_back(std::move(checkpoint));
        }
        require(checkpoints.back().size() == buffers.size(), "final checkpoint must cover every declared allocation");
    }
    if (search) require(!checkpoints.empty(), "search requires per-step checkpoints");
    auto load_candidate = [&](NSDictionary *candidate) -> Candidate {
        uint64_t retained_before = resident_bytes;
        Candidate admitted;
        std::string &candidate_pipeline = admitted.pipeline;
        NSData *__strong &candidate_bytes = admitted.bytes;
        NSString *__strong &candidate_kind = admitted.kind;
        candidate_pipeline = str(string(candidate[@"pipeline"])); require(pipelines.count(candidate_pipeline) == 1, "candidate references missing pipeline");
        require(std::any_of(steps.begin(), steps.end(), [&](const Step &step) { return step.pipeline == candidate_pipeline; }), "candidate pipeline is not used by any captured step");
        if (candidate[@"library_kind"]) candidate_kind = string(candidate[@"library_kind"]);
        require([@[@"source", @"metallib"] containsObject:candidate_kind], "unsupported candidate library kind");
        NSString *path = string(candidate[[candidate_kind isEqual:@"metallib"] ? @"artifact" : @"source"]);
        require(path.isAbsolutePath, "candidate artifact path must be absolute");
        struct stat info;
        require(stat(path.fileSystemRepresentation, &info) == 0 && info.st_size > 0, "candidate artifact is unavailable");
        account_bytes(resident_bytes, (uint64_t)info.st_size);
        candidate_bytes = load_file(path);
        NSString *digest = string(candidate[@"sha256"]);
        admitted.digest = sha256(candidate_bytes);
        require(digest.length == 64 && [admitted.digest isEqual:digest.lowercaseString], "candidate SHA-256 mismatch");
        Pipeline &pipeline = pipelines.at(candidate_pipeline);
        Library &original = libraries.at(str(pipeline.description[@"library"]));
        if ([candidate_kind isEqual:@"source"])
            require([original.description[@"kind"] isEqual:@"source"], "metallib candidate replacement requires explicit compile options and verified provenance");
        else {
            require([original.description[@"kind"] isEqual:@"metallib"], "metallib candidate requires captured metallib baseline");
            NSDictionary *metadata = object(candidate[@"metadata"]);
            require([sha256(original.bytes) isEqual:string(metadata[@"baseline_sha256"])], "candidate baseline SHA-256 mismatch");
            require([pipeline.description[@"function"] isEqual:string(metadata[@"entrypoint"])] &&
                    constants_equal(pipeline.description[@"constants"], metadata[@"constants"]), "candidate specialization provenance mismatch");
            NSString *manifest_path = string(metadata[@"provenance_manifest"]);
            require(manifest_path.isAbsolutePath, "provenance manifest path must be absolute");
            struct stat manifest_info;
            require(stat(manifest_path.fileSystemRepresentation, &manifest_info) == 0 && manifest_info.st_size > 0 &&
                    manifest_info.st_size <= 16 * 1024 * 1024, "provenance manifest unavailable or exceeds JSON byte budget");
            account_bytes(resident_bytes, (uint64_t)manifest_info.st_size);
            NSData *manifest = load_file(manifest_path);
            require([sha256(manifest) isEqual:string(metadata[@"provenance_sha256"])], "candidate provenance SHA-256 mismatch");
            NSDictionary *proof = object([NSJSONSerialization JSONObjectWithData:manifest options:0 error:nil]);
            require(number(proof[@"version"]) == 1 && [string(proof[@"kind"]) isEqual:@"metal-candidate"], "unsupported candidate provenance proof");
            for (NSString *key in @[@"baseline_sha256", @"entrypoint"])
                require([proof[key] isEqual:metadata[key]], "candidate metadata contradicts provenance proof");
            require(constants_equal(proof[@"constants"], metadata[@"constants"]), "candidate metadata contradicts provenance proof");
            NSDictionary *artifact_description = object(proof[@"artifact"]);
            require([artifact_description[@"path"] isEqual:path] && [artifact_description[@"sha256"] isEqual:digest] &&
                    number(artifact_description[@"bytes"]) == candidate_bytes.length, "candidate artifact contradicts provenance proof");
            NSDictionary *baseline_description = object(proof[@"baseline_rebuild"]);
            require([baseline_description[@"sha256"] isEqual:metadata[@"baseline_sha256"]], "candidate baseline rebuild identity mismatch");
            verify_fingerprint(baseline_description);
            verify_fingerprint(proof[@"candidate_source"]);
            NSString *compilation_path = verify_fingerprint(proof[@"compilation_manifest"]);
            uint64_t compilation_size = number(object(proof[@"compilation_manifest"])[@"bytes"]);
            require(compilation_size <= 16 * 1024 * 1024, "compilation manifest exceeds JSON byte budget");
            account_bytes(resident_bytes, compilation_size);
            NSDictionary *compilation = object([NSJSONSerialization JSONObjectWithData:load_file(compilation_path) options:0 error:nil]);
            require(number(compilation[@"version"]) == 1 && [string(compilation[@"kind"]) isEqual:@"metal-compilation"], "unsupported compilation provenance");
            require([object(compilation[@"captured_library"])[@"sha256"] isEqual:metadata[@"baseline_sha256"]] &&
                    [compilation[@"entrypoint"] isEqual:metadata[@"entrypoint"]] &&
                    constants_equal(compilation[@"constants"], metadata[@"constants"]), "candidate compilation identity mismatch");
            for (NSString *key in @[@"compiler", @"linker", @"captured_library", @"baseline"])
                verify_fingerprint(compilation[key]);
            verify_fingerprint(object(compilation[@"sdk"])[@"settings"]);
            for (id record in object(compilation[@"files"]).allValues) verify_fingerprint(record);
            for (NSString *key in @[@"system_dependencies", @"library_inputs"])
                for (id record in array(compilation[key])) verify_fingerprint(record);
        }
        // Proof documents are temporary; only the verified candidate artifact is
        // retained after this admission's autorelease pool drains.
        resident_bytes = retained_before + admitted.bytes.length;
        return admitted;
    };
    std::vector<Candidate> candidates;
    std::map<std::string, CandidateArtifact> candidate_artifacts;
    NSMutableArray *candidate_results = [NSMutableArray array];
    if (search) {
        for (NSDictionary *row in candidate_requests) {
            @autoreleasepool {
                Candidate candidate;
                NSMutableDictionary *result = [@{@"id":row[@"id"], @"ok":@NO,
                    @"correctness":[NSNull null], @"ordered_samples":[NSMutableArray array]} mutableCopy];
                uint64_t before = resident_bytes;
                try {
                    candidate = load_candidate(object(row[@"candidate"]));
                    // Intern only after this path's bytes and complete provenance
                    // have independently passed. Admission still budgets the
                    // transient duplicate image before the old image is reused.
                    auto retained = candidate_artifacts.find(str(candidate.digest));
                    if (retained == candidate_artifacts.end()) {
                        candidate_artifacts.emplace(str(candidate.digest), CandidateArtifact{candidate.bytes, 1});
                        retained_candidate_bytes += candidate.bytes.length;
                        retained_candidate_bytes_peak = std::max(retained_candidate_bytes_peak, retained_candidate_bytes);
                    } else {
                        resident_bytes -= candidate.bytes.length;
                        candidate.bytes = retained->second.bytes;
                        ++retained->second.pending;
                        ++candidate_artifact_cache_hits;
                    }
                }
                catch (const std::exception &error) {
                    resident_bytes = before;
                    result[@"error"] = text(error.what());
                }
                candidate.result = result;
                candidates.push_back(std::move(candidate));
                [candidate_results addObject:result];
            }
        }
    } else if (request[@"candidate"]) candidates.push_back(load_candidate(object(request[@"candidate"])));
    // No Metal work occurs until every admitted candidate and capture blob is verified.
    id<MTLDevice> device = nil;
    for (id<MTLDevice> available in MTLCopyAllDevices()) if (available.registryID == registry_id) { device = available; break; }
    require(device != nil, "captured Metal device is unavailable");
    for (auto &entry : libraries) {
        Library &library = entry.second;
        if ([library.effective_description[@"kind"] isEqual:@"source"]) library.object = compile_source(device, library.bytes, library.effective_description);
        else {
            NSData *owner = library.bytes;
            dispatch_data_t data = dispatch_data_create(owner.bytes, owner.length, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{ (void)owner; });
            NSError *error = nil; library.object = [device newLibraryWithData:data error:&error];
            if (!library.object) throw Failure("Metal library loading failed: " + str(error.localizedDescription));
        }
    }
    auto compile_pipeline = [&](Pipeline &pipeline, const std::string &identifier, id<MTLLibrary> library,
                                id<MTLComputePipelineState> __strong &state, NSArray *__strong &arguments,
                                uint64_t &compilations) {
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        for (const Constant &c : pipeline.constants) [values setConstantValue:c.bytes.bytes type:c.type atIndex:c.index];
        NSError *error = nil;
        id<MTLFunction> function = [library newFunctionWithName:pipeline.description[@"function"] constantValues:values error:&error];
        auto context = [&]() {
            return str([NSString stringWithFormat:@"function=%@ pipeline=%@ library=%@ constants=%@ NSError=%@/%ld: %@",
                pipeline.description[@"function"], text(identifier), pipeline.description[@"library"],
                pipeline.description[@"constants"], error.domain, (long)error.code, error.localizedDescription]);
        };
        if (!function) throw Failure("Metal function specialization failed: " + context());
        MTLComputePipelineReflection *reflection = nil;
        error = nil;
        ++compilations;
        state = [device newComputePipelineStateWithFunction:function options:MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo reflection:&reflection error:&error];
        NSArray *modern = nil;
        if (@available(macOS 13.0, *)) modern = reflection.bindings;
        NSArray *legacy = reflection.arguments;
        if (!state || (!modern && !legacy))
            throw Failure("pipeline resource reflection unavailable: " + context() +
                str([NSString stringWithFormat:@" PSO=%d reflection=%d arguments=%@ bindings=%@",
                    state != nil, reflection != nil, legacy ? @(legacy.count) : @"nil", modern ? @(modern.count) : @"nil"]));
        arguments = modern ?: legacy;
    };
    for (auto &entry : pipelines) {
        Pipeline &pipeline = entry.second;
        compile_pipeline(pipeline, entry.first, libraries.at(str(pipeline.description[@"library"])).object,
                         pipeline.object[0], pipeline.arguments[0], baseline_compilations);
        pipeline.object[1] = pipeline.object[0]; pipeline.arguments[1] = pipeline.arguments[0];
    }
    for (auto &entry : buffers) {
        Buffer &b = entry.second; b.object = [device newBufferWithLength:b.initial.length options:MTLResourceStorageModeShared];
        require(b.object != nil, "cannot allocate replay buffer");
        ++buffer_allocations;
    }
    auto validate_pipeline = [&](const std::string &identifier, id<MTLComputePipelineState> pipeline, NSArray *arguments) {
        for (const Step &step : steps) {
        if (step.pipeline != identifier) continue;
        for (id<MTLBufferBinding, MTLThreadgroupBinding> argument in arguments) {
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
    };
    for (const auto &entry : pipelines)
        validate_pipeline(entry.first, entry.second.object[0], entry.second.arguments[0]);
    // Cache only successfully compiled/reflected states. Every row still undergoes
    // independent artifact/proof verification and validation against its captured steps.
    std::map<std::string, size_t> candidate_cache;
    for (size_t i = 0; i < candidates.size(); ++i) {
        Candidate &candidate = candidates[i];
        if (!candidate.bytes) continue;
        @autoreleasepool {
            try {
                Pipeline &pipeline = pipelines.at(candidate.pipeline);
                Library &original = libraries.at(str(pipeline.description[@"library"]));
                NSMutableArray *constants = [NSMutableArray array];
                std::map<NSUInteger, const Constant *> indexed;
                for (const Constant &constant : pipeline.constants) indexed.emplace(constant.index, &constant);
                for (const auto &entry : indexed) {
                    const Constant &constant = *entry.second;
                    [constants addObject:@{@"index":@(constant.index), @"type":@(constant.type),
                        @"hex":hex(constant.bytes.bytes, constant.bytes.length)}];
                }
                NSDictionary *identity = @{@"kind":candidate.kind, @"sha256":candidate.digest,
                    @"device":@(device.registryID), @"function":pipeline.description[@"function"],
                    @"constants":constants,
                    @"language_version":original.effective_description[@"language_version"] ?: [NSNull null],
                    @"math_mode":original.effective_description[@"math_mode"] ?: [NSNull null]};
                std::string key = str(sha256([NSJSONSerialization dataWithJSONObject:identity options:NSJSONWritingSortedKeys error:nil]));
                auto cached = candidate_cache.find(key);
                if (cached != candidate_cache.end()) {
                    const Candidate &previous = candidates[cached->second];
                    candidate.object = previous.object; candidate.arguments = previous.arguments;
                    ++candidate_cache_hits;
                } else {
                    id<MTLLibrary> replacement;
                    if ([candidate.kind isEqual:@"source"]) replacement = compile_source(device, candidate.bytes, original.effective_description);
                    else {
                        NSData *owner = candidate.bytes;
                        dispatch_data_t data = dispatch_data_create(owner.bytes, owner.length, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{ (void)owner; });
                        NSError *error = nil; replacement = [device newLibraryWithData:data error:&error];
                        if (!replacement) throw Failure("candidate Metal library loading failed: " + str(error.localizedDescription));
                    }
                    compile_pipeline(pipeline, candidate.pipeline, replacement, candidate.object, candidate.arguments, candidate_compilations);
                    candidate_cache.emplace(key, i);
                }
                validate_pipeline(candidate.pipeline, candidate.object, candidate.arguments);
            } catch (const std::exception &error) {
                if (!search) throw;
                candidate.result[@"error"] = text(error.what());
            }
        }
        if (search) {
            auto retained = candidate_artifacts.find(str(candidate.digest));
            candidate.bytes = nil;
            if (--retained->second.pending == 0) {
                resident_bytes -= retained->second.bytes.length;
                retained_candidate_bytes -= retained->second.bytes.length;
                candidate_artifacts.erase(retained);
            }
        }
    }
    auto select_candidate = [&](const Candidate &candidate) {
        for (auto &entry : pipelines) {
            Pipeline &pipeline = entry.second;
            pipeline.object[1] = entry.first == candidate.pipeline ? candidate.object : pipeline.object[0];
        }
    };
    if (!search && !candidates.empty()) select_candidate(candidates.front());
    id<MTLCommandQueue> queue = [device newCommandQueue]; require(queue != nil, "cannot create replay command queue");
    static NSString *const kVerifySource =
        @"#include <metal_stdlib>\n"
         "using namespace metal;\n"
         "kernel void mxray_check_bytes(\n"
         "    device const uint4 *actual [[buffer(0)]],\n"
         "    device const uint4 *expected [[buffer(1)]],\n"
         "    device atomic_uint *mismatch [[buffer(2)]],\n"
         "    constant uint &count16 [[buffer(3)]],\n"
         "    uint gid [[thread_position_in_grid]],\n"
         "    uint stride [[threads_per_grid]]) {\n"
         "  for (uint i = gid; i < count16; i += stride) {\n"
         "    if (any(actual[i] != expected[i])) {\n"
         "      atomic_store_explicit(mismatch, 1u, memory_order_relaxed);\n"
         "      return;\n"
         "    }\n"
         "  }\n"
         "}\n";
    NSError *verify_err = nil;
    id<MTLLibrary> verify_lib = [device newLibraryWithSource:kVerifySource options:[MTLCompileOptions new] error:&verify_err];
    require(verify_lib != nil, "cannot compile internal byte verifier");
    id<MTLFunction> verify_fn = [verify_lib newFunctionWithName:@"mxray_check_bytes"];
    require(verify_fn != nil, "missing internal byte verifier function");
    id<MTLComputePipelineState> verify_pso = [device newComputePipelineStateWithFunction:verify_fn error:&verify_err];
    require(verify_pso != nil, "cannot build internal byte verifier pipeline");
    id<MTLBuffer> verify_flags = [device newBufferWithLength:std::max<size_t>(buffers.size(), 1) * sizeof(uint32_t)
                                                     options:MTLResourceStorageModeShared];
    require(verify_flags != nil, "cannot allocate internal byte verifier flags");
    std::map<const void *, id<MTLBuffer>> expected_mtls;
    for (auto &entry : buffers) {
        @autoreleasepool {
            if (entry.second.expected.length >= 65536 &&
                entry.second.expected.length <= MAX_RESIDENT_BYTES - resident_bytes) {
                id<MTLBuffer> mtl = [device newBufferWithBytes:entry.second.expected.bytes
                                                        length:entry.second.expected.length
                                                       options:MTLResourceStorageModeShared];
                require(mtl != nil, "cannot create shared expected buffer");
                NSData *wrapped = [[NSData alloc] initWithBytesNoCopy:mtl.contents
                                                               length:mtl.length
                                                          deallocator:^(void *, NSUInteger) { (void)mtl; }];
                entry.second.expected_object = mtl;
                if (!checkpoints.empty()) {
                    auto it = checkpoints.back().find(entry.first);
                    if (it != checkpoints.back().end() && it->second == entry.second.expected) {
                        it->second = wrapped;
                    }
                }
                entry.second.expected = wrapped;
                expected_mtls[wrapped.bytes] = mtl;
            }
        }
    }
    uint64_t mismatch_count = 0, steps_replayed = 0, total_checked = 0;
    ObservedError total_observed_error;
    NSMutableArray *mismatches = [NSMutableArray array], *executions = [NSMutableArray array];
    auto reset_buffers = [&]() {
        for (auto &entry : buffers) {
            if (!entry.second.matches_initial) {
                memcpy(entry.second.object.contents, entry.second.initial.bytes, entry.second.initial.length);
                entry.second.matches_initial = true;
            }
        }
    };
    auto mark_dirty = [&]() {
        for (auto &entry : buffers) entry.second.matches_initial = false;
    };
    auto verify_readonly_buffers = [&]() {
        std::vector<std::string> ro_gpu;
        for (auto &entry : buffers) {
            if (!entry.second.initial_equals_expected) continue;
            if (entry.second.expected_object != nil && entry.second.initial.length >= 65536) {
                ro_gpu.push_back(entry.first);
            } else if (equal_bytes(static_cast<const uint8_t *>(entry.second.object.contents),
                                   static_cast<const uint8_t *>(entry.second.initial.bytes), entry.second.initial.length)) {
                entry.second.matches_initial = true;
            }
        }
        if (!ro_gpu.empty()) {
            uint32_t *flags = static_cast<uint32_t *>(verify_flags.contents);
            memset(flags, 0, ro_gpu.size() * sizeof(uint32_t));
            id<MTLCommandBuffer> vcmd = [queue commandBuffer]; require(vcmd != nil, "cannot create verify command buffer");
            id<MTLComputeCommandEncoder> venc = [vcmd computeCommandEncoder]; require(venc != nil, "cannot create verify encoder");
            [venc setComputePipelineState:verify_pso];
            for (size_t idx = 0; idx < ro_gpu.size(); ++idx) {
                Buffer &buffer = buffers.at(ro_gpu[idx]);
                uint32_t count16 = static_cast<uint32_t>(buffer.initial.length / 16);
                [venc setBuffer:buffer.object offset:0 atIndex:0];
                [venc setBuffer:buffer.expected_object offset:0 atIndex:1];
                [venc setBuffer:verify_flags offset:idx * sizeof(uint32_t) atIndex:2];
                [venc setBytes:&count16 length:sizeof(count16) atIndex:3];
                uint32_t threads = std::min<uint32_t>(count16, 65536u);
                [venc dispatchThreads:MTLSizeMake(threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(threads, 256u), 1, 1)];
            }
            [venc endEncoding]; [vcmd commit]; [vcmd waitUntilCompleted];
            if (vcmd.status != MTLCommandBufferStatusCompleted)
                throw Failure("replay verify command buffer failed: " + str(vcmd.error.localizedDescription));
            for (size_t idx = 0; idx < ro_gpu.size(); ++idx) {
                Buffer &buffer = buffers.at(ro_gpu[idx]);
                NSUInteger len = buffer.initial.length;
                NSUInteger tail_off = (len / 16) * 16;
                bool tail_ok = (tail_off == len) || (memcmp(static_cast<const uint8_t *>(buffer.object.contents) + tail_off,
                                                            static_cast<const uint8_t *>(buffer.initial.bytes) + tail_off,
                                                            len - tail_off) == 0);
                if (flags[idx] == 0 && tail_ok) buffer.matches_initial = true;
            }
        }
    };
    auto warmup_gpu = [&](unsigned runs, bool baseline_verified) {
        // Ramp AGX DVFS out of idle P-state with deterministic back-to-back
        // baseline dispatches without CPU idle gaps; does not touch
        // steps_replayed, bytes_checked, or correctness accounting.
        reset_buffers();
        mark_dirty();
        std::set<std::string> ro_verified;
        if (baseline_verified) {
            for (const auto &entry : buffers) {
                if (entry.second.initial_equals_expected) ro_verified.insert(entry.first);
            }
        }
        for (unsigned w = 0; w < runs; ++w) {
            if (w > 0) {
                for (auto &entry : buffers) {
                    if (ro_verified.count(entry.first) == 0) {
                        memcpy(entry.second.object.contents, entry.second.initial.bytes, entry.second.initial.length);
                    }
                }
                mark_dirty();
            }
            id<MTLCommandBuffer> command = [queue commandBuffer]; require(command != nil, "cannot create replay command buffer");
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder]; require(encoder != nil, "cannot create replay encoder");
            std::set<NSUInteger> prev_bindings, prev_memory;
            for (NSUInteger i = 0; i < steps.size(); ++i) {
                const Step &step = steps[i];
                [encoder setComputePipelineState:pipelines.at(step.pipeline).object[0]];
                for (NSUInteger index : prev_bindings) [encoder setBuffer:nil offset:0 atIndex:index];
                for (NSUInteger index : prev_memory) [encoder setThreadgroupMemoryLength:0 atIndex:index];
                prev_bindings.clear(); prev_memory.clear();
                for (const Binding &binding : step.bindings) {
                    if (binding.bytes) [encoder setBytes:binding.bytes.bytes length:binding.bytes.length atIndex:binding.index];
                    else [encoder setBuffer:buffers.at(binding.buffer).object offset:binding.offset atIndex:binding.index];
                    prev_bindings.insert(binding.index);
                }
                for (const auto &entry : step.memory) { [encoder setThreadgroupMemoryLength:entry.second atIndex:entry.first]; prev_memory.insert(entry.first); }
                if (step.threads) [encoder dispatchThreads:step.grid threadsPerThreadgroup:step.group];
                else [encoder dispatchThreadgroups:step.grid threadsPerThreadgroup:step.group];
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted)
                throw Failure("replay command buffer failed: " + str(command.error.localizedDescription));
            if (w == 0 && !baseline_verified) {
                verify_readonly_buffers();
                for (const auto &entry : buffers) {
                    if (entry.second.matches_initial) ro_verified.insert(entry.first);
                }
            }
        }
        mark_dirty();
        // Verify unchanged read-only buffers right before sample 0 so sample 0
        // skips redundant memcpy while keeping the GPU busy.
        verify_readonly_buffers();
    };
    auto execute = [&](unsigned variant, uint64_t repeat) -> NSDictionary * {
        reset_buffers();
        mark_dirty();
        uint64_t sample_mismatches = 0, checked = 0;
        ObservedError sample_obs;
        uint64_t executed_steps = 0;
        double gpu_us = 0;
        double previous_gpu_end = 0;
        bool timing_ok = true;
        NSString *thermal_before = thermal_state();
        NSMutableArray *step_results = [NSMutableArray array];
        NSMutableArray *command_times = [NSMutableArray array];
        auto compare = [&](const Checkpoint &oracle, NSUInteger step) {
            uint64_t errors = 0, extent = 0;
            const bool final_step = (step + 1 == steps.size());
            // Batch GPU byte-exact comparison for all large oracle buffers in one
            // untimed command buffer to keep AGX clocks steady and avoid CPU idle gaps.
            std::vector<std::pair<std::string, NSData *>> gpu_checked;
            std::vector<std::pair<std::string, NSData *>> cpu_checked;
            for (const auto &entry : oracle) {
                auto it = expected_mtls.find(entry.second.bytes);
                if (it != expected_mtls.end() && entry.second.length >= 65536) {
                    gpu_checked.push_back(entry);
                } else {
                    cpu_checked.push_back(entry);
                }
            }
            uint32_t *flags = static_cast<uint32_t *>(verify_flags.contents);
            if (!gpu_checked.empty()) {
                memset(flags, 0, gpu_checked.size() * sizeof(uint32_t));
                id<MTLCommandBuffer> vcmd = [queue commandBuffer]; require(vcmd != nil, "cannot create verify command buffer");
                id<MTLComputeCommandEncoder> venc = [vcmd computeCommandEncoder]; require(venc != nil, "cannot create verify encoder");
                [venc setComputePipelineState:verify_pso];
                for (size_t idx = 0; idx < gpu_checked.size(); ++idx) {
                    const auto &entry = gpu_checked[idx];
                    Buffer &buffer = buffers.at(entry.first);
                    id<MTLBuffer> exp_buf = expected_mtls.at(entry.second.bytes);
                    uint32_t count16 = static_cast<uint32_t>(entry.second.length / 16);
                    [venc setBuffer:buffer.object offset:0 atIndex:0];
                    [venc setBuffer:exp_buf offset:0 atIndex:1];
                    [venc setBuffer:verify_flags offset:idx * sizeof(uint32_t) atIndex:2];
                    [venc setBytes:&count16 length:sizeof(count16) atIndex:3];
                    uint32_t threads = std::min<uint32_t>(count16, 65536u);
                    [venc dispatchThreads:MTLSizeMake(threads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(threads, 256u), 1, 1)];
                }
                [venc endEncoding]; [vcmd commit]; [vcmd waitUntilCompleted];
                if (vcmd.status != MTLCommandBufferStatusCompleted)
                    throw Failure("replay verify command buffer failed: " + str(vcmd.error.localizedDescription));
            }
            auto record_mismatches = [&](const std::string &name, const uint8_t *actual, const uint8_t *expected, NSUInteger length) {
                for (NSUInteger i = 0; i < length; ++i) if (actual[i] != expected[i]) {
                    ++errors;
                    if (mismatches.count < 16) {
                        NSMutableDictionary *row = [@{@"repeat":@(repeat), @"buffer":text(name), @"offset":@(i),
                            @"expected":@(expected[i]), @"actual":@(actual[i])} mutableCopy];
                        if (!checkpoints.empty()) row[@"step"] = @(step);
                        [mismatches addObject:row];
                    }
                }
            };
            auto compare_tolerant = [&](const std::string &name, const uint8_t *actual, const uint8_t *expected,
                                        NSUInteger length, const BufferTolerance &tol) {
                const size_t count = length / tol.elem_size;
                for (size_t idx = 0; idx < count; ++idx) {
                    DecodedFloat da, de;
                    if (tol.dtype == ToleranceDtype::F32) {
                        uint32_t ba = 0, be = 0;
                        std::memcpy(&ba, actual + idx * 4, 4);
                        std::memcpy(&be, expected + idx * 4, 4);
                        if (ba == be) continue;
                        da = decode_f32(ba);
                        de = decode_f32(be);
                    } else if (tol.dtype == ToleranceDtype::F16) {
                        uint16_t ba = 0, be = 0;
                        std::memcpy(&ba, actual + idx * 2, 2);
                        std::memcpy(&be, expected + idx * 2, 2);
                        if (ba == be) continue;
                        da = decode_f16(ba);
                        de = decode_f16(be);
                    } else {
                        uint16_t ba = 0, be = 0;
                        std::memcpy(&ba, actual + idx * 2, 2);
                        std::memcpy(&be, expected + idx * 2, 2);
                        if (ba == be) continue;
                        da = decode_bf16(ba);
                        de = decode_bf16(be);
                    }
                    ++sample_obs.elements_differing;
                    bool ok = false;
                    uint64_t ulp = 0;
                    if (da.is_nan || de.is_nan) {
                        ok = (da.is_nan && de.is_nan);
                    } else if (da.is_inf || de.is_inf) {
                        ok = (da.is_inf && de.is_inf && da.sign == de.sign);
                    } else {
                        ulp = (uint64_t)std::llabs(da.ordered - de.ordered);
                        if (ulp > sample_obs.max_ulp_err) sample_obs.max_ulp_err = ulp;
                        double abs_err = std::fabs(da.value - de.value);
                        if (std::isfinite(abs_err) && abs_err > sample_obs.max_abs_err) sample_obs.max_abs_err = abs_err;
                        if (de.value != 0.0) {
                            double rel_err = abs_err / std::fabs(de.value);
                            if (std::isfinite(rel_err) && rel_err > sample_obs.max_rel_err) sample_obs.max_rel_err = rel_err;
                        }
                        double bound = tol.atol + tol.rtol * std::fabs(de.value);
                        if (tol.atol == 0.0 && tol.rtol == 0.0 && tol.has_max_ulp) {
                            ok = (ulp <= tol.max_ulp);
                        } else if (!tol.has_max_ulp) {
                            ok = std::isfinite(abs_err) && (abs_err <= bound);
                        } else {
                            ok = std::isfinite(abs_err) && ((std::fabs(de.value) <= tol.atol && abs_err <= tol.atol) || (abs_err <= bound && ulp <= tol.max_ulp));
                        }
                    }
                    if (!ok) {
                        ++errors;
                        if (mismatches.count < 16) {
                            NSMutableDictionary *row = [@{@"repeat":@(repeat), @"buffer":text(name),
                                @"offset":@(idx * tol.elem_size), @"element_index":@(idx),
                                @"expected":format_decoded_for_json(de), @"actual":format_decoded_for_json(da),
                                @"ulp":@(ulp)} mutableCopy];
                            if (!checkpoints.empty()) row[@"step"] = @(step);
                            [mismatches addObject:row];
                        }
                    }
                }
            };
            for (size_t idx = 0; idx < gpu_checked.size(); ++idx) {
                const auto &entry = gpu_checked[idx];
                Buffer &buffer = buffers.at(entry.first);
                const uint8_t *actual = static_cast<const uint8_t *>(buffer.object.contents);
                const uint8_t *expected = static_cast<const uint8_t *>(entry.second.bytes);
                NSUInteger len = entry.second.length;
                extent += len;
                NSUInteger tail_off = (len / 16) * 16;
                bool tail_ok = (tail_off == len) || (memcmp(actual + tail_off, expected + tail_off, len - tail_off) == 0);
                if (flags[idx] == 0 && tail_ok) {
                    if (final_step && buffer.initial_equals_expected && entry.second == buffer.expected) {
                        buffer.matches_initial = true;
                    }
                    continue;
                }
                auto tol_it = tolerances.find(entry.first);
                if (tol_it != tolerances.end()) compare_tolerant(entry.first, actual, expected, len, tol_it->second);
                else record_mismatches(entry.first, actual, expected, len);
            }
            for (const auto &entry : cpu_checked) {
                Buffer &buffer = buffers.at(entry.first);
                const uint8_t *actual = static_cast<const uint8_t *>(buffer.object.contents);
                const uint8_t *expected = static_cast<const uint8_t *>(entry.second.bytes);
                extent += entry.second.length;
                if (equal_bytes(actual, expected, entry.second.length)) {
                    if (final_step && buffer.initial_equals_expected && entry.second == buffer.expected) {
                        buffer.matches_initial = true;
                    }
                    continue;
                }
                auto tol_it = tolerances.find(entry.first);
                if (tol_it != tolerances.end()) compare_tolerant(entry.first, actual, expected, entry.second.length, tol_it->second);
                else record_mismatches(entry.first, actual, expected, entry.second.length);
            }
            sample_mismatches += errors; checked += extent;
            [step_results addObject:@{@"step":@(step), @"ok":@(errors == 0), @"bytes_checked":@(extent), @"mismatch_count":@(errors)}];
        };
        id<MTLCommandBuffer> command = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        std::set<NSUInteger> previous_bindings, previous_memory;
        for (NSUInteger i = 0; i < steps.size(); ++i) {
            const Step &step = steps[i];
            if (!encoder) {
                command = [queue commandBuffer]; require(command != nil, "cannot create replay command buffer");
                encoder = [command computeCommandEncoder]; require(encoder != nil, "cannot create replay encoder");
                previous_bindings.clear(); previous_memory.clear();
            }
            [encoder setComputePipelineState:pipelines.at(step.pipeline).object[variant]];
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
            if (!checkpoints.empty() || i + 1 == steps.size()) {
                [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
                if (command.status != MTLCommandBufferStatusCompleted) throw Failure("replay command buffer failed: " + str(command.error.localizedDescription));
                double start = command.GPUStartTime, end = command.GPUEndTime;
                [command_times addObject:@{@"step":@(i),
                    @"gpu_start_time":std::isfinite(start) ? (id)@(start) : (id)[NSNull null],
                    @"gpu_end_time":std::isfinite(end) ? (id)@(end) : (id)[NSNull null]}];
                double duration = (end - start) * 1e6;
                timing_ok = timing_ok && std::isfinite(start) && std::isfinite(end) &&
                    std::isfinite(duration) && duration > 0 && start > 0 && start >= previous_gpu_end;
                previous_gpu_end = end;
                if (std::isfinite(duration) && duration > 0) gpu_us += duration;
                encoder = nil;
                if (!checkpoints.empty()) compare(checkpoints[i], i);
                executed_steps = i + 1;
                if (search && (sample_mismatches || !timing_ok)) break;
            }
        }
        if (checkpoints.empty()) {
            Checkpoint oracle;
            for (const auto &entry : buffers) oracle.emplace(entry.first, entry.second.expected);
            compare(oracle, steps.size() - 1);
        }
        steps_replayed += executed_steps; mismatch_count += sample_mismatches; total_checked += checked;
        if (!search || sample_mismatches == 0) total_observed_error.merge(sample_obs);
        return @{@"ok":@(sample_mismatches == 0), @"correctness_eligible":@(sample_mismatches == 0),
            @"timing_ok":@(timing_ok), @"gpu_us":@(gpu_us), @"bytes_checked":@(checked),
            @"mismatch_count":@(sample_mismatches), @"step_results":step_results,
            @"reset_before_execute":@YES, @"command_times":command_times,
            @"thermal_state_before":thermal_before, @"thermal_state_after":thermal_state(),
            @"observed_error":sample_obs.to_json()};
    };
    NSMutableDictionary *phases = [NSMutableDictionary dictionary];
    NSDictionary *baseline_correctness = nil;
    NSString *session_error = nil;
    NSString *search_thermal_before = search ? thermal_state() : nil;
    bool search_low_power_before = search && NSProcessInfo.processInfo.lowPowerModeEnabled;
    if (search) {
        try {
            baseline_correctness = execute(0, 0);
            if (![baseline_correctness[@"ok"] boolValue] || ![baseline_correctness[@"timing_ok"] boolValue])
                session_error = @"baseline correctness or timing failed";
        } catch (const std::exception &error) { session_error = text(error.what()); }
        bool has_runnable = std::any_of(candidates.begin(), candidates.end(),
                                        [](const Candidate &c) { return c.result[@"error"] == nil; });
        if (!session_error && has_runnable) {
            try { warmup_gpu(8, true); }
            catch (const std::exception &error) { session_error = text(error.what()); }
        }
        for (Candidate &candidate : candidates) {
            NSMutableDictionary *row = candidate.result;
            if (row[@"error"]) continue;
            if (session_error) { row[@"error"] = session_error; continue; }
            select_candidate(candidate);
            @autoreleasepool {
                try {
                    NSDictionary *correctness = execute(1, 0);
                    row[@"correctness"] = correctness;
                    if (![correctness[@"ok"] boolValue] || ![correctness[@"timing_ok"] boolValue]) {
                        row[@"error"] = @"candidate correctness or timing failed";
                        continue;
                    }
                    NSMutableArray *ordered = row[@"ordered_samples"];
                    bool eligible = true;
                    for (uint64_t round = 0; round < search_rounds && eligible; ++round) {
                        for (unsigned position = 0; position < 4; ++position) {
                            unsigned index = (position == 1 || position == 2) ^ (round % 2);
                            NSMutableDictionary *sample = [execute(index, ordered.count) mutableCopy];
                            sample[@"round"] = @(round); sample[@"position"] = @(position);
                            sample[@"candidate_index"] = @(index); sample[@"phase"] = @"measurement";
                            [ordered addObject:sample];
                            if (![sample[@"ok"] boolValue] || ![sample[@"timing_ok"] boolValue]) {
                                eligible = false;
                                if (index == 0) {
                                    session_error = @"screening baseline correctness or timing failed";
                                    row[@"error"] = session_error;
                                } else row[@"error"] = @"screening correctness or timing failed";
                                break;
                            }
                        }
                    }
                    row[@"ok"] = @(eligible);
                } catch (const std::exception &error) {
                    // An execution exception can mean a poisoned GPU session: never
                    // run subsequent candidates on a queue whose completion failed.
                    session_error = text(error.what());
                    row[@"error"] = session_error;
                }
            }
        }
    } else if (rounds) {
        warmup_gpu(8, false);
        for (NSString *phase in @[@"before", @"measurement", @"after"]) {
            NSMutableArray *ordered = [NSMutableArray array];
            NSString *thermal_before = thermal_state();
            for (uint64_t round = 0; round < rounds; ++round) for (unsigned position = 0; position < 4; ++position) {
                unsigned index = (position == 1 || position == 2) ^ (round % 2);
                unsigned variant = [phase isEqual:@"measurement"] ? index : 0;
                NSMutableDictionary *sample = [execute(variant, ordered.count) mutableCopy];
                sample[@"round"] = @(round); sample[@"position"] = @(position); sample[@"candidate_index"] = @(index);
                sample[@"phase"] = @"measurement";
                [ordered addObject:sample];
            }
            phases[phase] = @{@"ordered_samples":ordered, @"device":@{@"name":device.name, @"registry_id":@(device.registryID),
                @"thermal_state_before":thermal_before, @"thermal_state_after":thermal_state(),
                @"low_power_mode":@(NSProcessInfo.processInfo.lowPowerModeEnabled)}};
        }
    } else for (uint64_t repeat = 0; repeat < repeats; ++repeat) [executions addObject:execute(1, repeat)];
    NSMutableDictionary *result = [@{@"ok":@(mismatch_count == 0), @"correctness_eligible":@(mismatch_count == 0), @"backend":backend,
        @"device":@{@"name":device.name, @"registry_id":@(device.registryID)}, @"steps_replayed":@(steps_replayed),
        @"bytes_checked":@(total_checked), @"mismatch_count":@(mismatch_count), @"limitations":limitations,
        @"oracle":checkpoints.empty() ? @"final-window" : @"per-step-known-allocations",
        @"executions":executions, @"timing_scope":checkpoints.empty() ? @"whole-window-command-buffer" : @"sum-of-per-step-command-buffers",
        @"correctness_mode":correctness_mode, @"tolerance":normalized_tolerance,
        @"observed_error":total_observed_error.to_json(),
        @"effective_compile_options":effective_compile_options} mutableCopy];
    if (rounds) result[@"benchmark"] = @{@"rounds":@(rounds), @"phases":phases, @"candidate_supplied":@(!candidates.empty())};
    if (mismatch_count) {
        result[@"error"] = [correctness_mode isEqual:@"typed_tolerance"]
            ? @"allocation values exceed typed tolerance against capture oracle"
            : @"allocation bytes differ from capture oracle";
        result[@"mismatches"] = mismatches;
    }
    if (search) {
        result[@"device"] = @{@"name":device.name, @"registry_id":@(device.registryID),
            @"thermal_state_before":search_thermal_before, @"thermal_state_after":thermal_state(),
            @"low_power_mode":@(search_low_power_before || NSProcessInfo.processInfo.lowPowerModeEnabled)};
        result[@"ok"] = @(session_error == nil);
        result[@"correctness_eligible"] = @(session_error == nil);
        if (session_error) result[@"error"] = session_error;
        else [result removeObjectForKey:@"error"];
        result[@"search"] = @{@"rounds":@(search_rounds), @"candidates":candidate_results,
            @"baseline_correctness":baseline_correctness ?: (id)[NSNull null],
            @"resources":@{@"capture_loads":@(capture_loads), @"buffer_allocations":@(buffer_allocations),
                @"baseline_pipeline_compilations":@(baseline_compilations),
                @"candidate_pipeline_compilations":@(candidate_compilations),
                @"candidate_cache_hits":@(candidate_cache_hits),
                @"candidate_artifact_cache_hits":@(candidate_artifact_cache_hits),
                @"retained_candidate_artifact_bytes_peak":@(retained_candidate_bytes_peak)}};
    }
    return result;
}
static NSDictionary *failed(NSString *message) {
    return @{@"ok":@NO, @"correctness_eligible":@NO, @"backend":[NSNull null], @"device":[NSNull null],
        @"steps_replayed":@0, @"bytes_checked":@0, @"mismatch_count":@0, @"error":message,
        @"correctness_mode":@"byte_exact", @"tolerance":[NSNull null],
        @"observed_error":@{@"max_abs_err":@0.0, @"max_rel_err":@0.0, @"max_ulp_err":@0, @"elements_differing":@0},
        @"effective_compile_options":[NSNull null],
        @"limitations":@[@"No correctness claim is made for an invalid or unsupported capture."]};
}
} // namespace
int main() {
    @autoreleasepool {
        NSDictionary *result = nil;
        @try {
            try {
                NSMutableData *input = [NSMutableData data];
                uint8_t chunk[4096]; size_t n;
                while ((n = fread(chunk, 1, sizeof(chunk), stdin)) != 0) {
                    require(input.length + n <= 16 * 1024 * 1024, "replay request exceeds JSON byte budget");
                    [input appendBytes:chunk length:n];
                }
                require(!ferror(stdin), "cannot read replay request");
                result = replay(object([NSJSONSerialization JSONObjectWithData:input options:0 error:nil]));
            } catch (const std::exception &error) { result = failed(text(error.what())); }
        } @catch (NSException *exception) { result = failed(exception.reason ?: @"native replay exception"); }
        NSData *json = [NSJSONSerialization dataWithJSONObject:result options:0 error:nil];
        if (!json) return 2;
        fwrite(json.bytes, 1, json.length, stdout); fputc('\n', stdout); return 0;
    }
}
