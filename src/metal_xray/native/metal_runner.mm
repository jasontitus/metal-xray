// Metal X-Ray: reflected pipelines, guarded differential checks, and raw GPU timings.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#if !__has_feature(objc_arc)
#error "metal_runner.mm must be compiled with -fobjc-arc"
#endif
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <limits>
#include <map>
#include <set>
#include <cerrno>
#include <cstdlib>
#include <climits>
#include <utility>

static constexpr NSUInteger GUARD_BYTES = 256; // Also a safe Metal buffer offset alignment.
static constexpr uint8_t GUARD_VALUE = 0xD3;

static id nonnull_json(id value) {
    return (value == nil || value == (id)[NSNull null]) ? nil : value;
}

static bool json_bool(id value, bool default_val, bool& out) {
    id v = nonnull_json(value);
    if (!v) {
        out = default_val;
        return true;
    }
    if (![v isKindOfClass:[NSNumber class]]) return false;
    out = [v boolValue];
    return true;
}

static bool json_double(id value, double default_val, double& out) {
    id v = nonnull_json(value);
    if (!v) {
        out = default_val;
        return true;
    }
    if (![v isKindOfClass:[NSNumber class]] ||
        CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID()) return false;
    out = [v doubleValue];
    return true;
}

// Correctness thresholds: only an omitted key (nil) takes the default. JSON null,
// booleans, strings and other non-numbers are rejected rather than defaulted.
static bool json_strict_double(id value, double default_val, double& out) {
    if (value == nil) {
        out = default_val;
        return true;
    }
    if (![value isKindOfClass:[NSNumber class]] ||
        CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) return false;
    out = [value doubleValue];
    return true;
}

static bool unsigned_number(id value, uint64_t& out) {
    value = nonnull_json(value);
    if (![value isKindOfClass:[NSNumber class]] ||
        CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) return false;
    const char* text = [[value stringValue] UTF8String];
    if (!text || !*text || *text == '-') return false;
    char* end = nullptr;
    errno = 0;
    unsigned long long n = std::strtoull(text, &end, 10);
    if (errno || !end || *end) return false;
    out = n;
    return true;
}

static bool u32_number(id value, uint32_t& out) {
    uint64_t n = 0;
    if (!unsigned_number(value, n) || n > UINT32_MAX) return false;
    out = (uint32_t)n;
    return true;
}

static NSString* thermal_state() {
    switch (NSProcessInfo.processInfo.thermalState) {
        case NSProcessInfoThermalStateNominal: return @"nominal";
        case NSProcessInfoThermalStateFair: return @"fair";
        case NSProcessInfoThermalStateSerious: return @"serious";
        case NSProcessInfoThermalStateCritical: return @"critical";
    }
    return @"unknown";
}

static uint16_t f32_to_f16(float f) {
    if (std::isnan(f)) return 0x7E00u;
    __fp16 h = (__fp16)f;
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
}

static float f16_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(uint16_t));
    return (float)h;
}

static uint16_t f32_to_bf16(float f) {
    if (std::isnan(f)) return 0x7FC0u;
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static id<NSObject> g_bench_activity = nil;

static void emit_json_and_exit(NSDictionary* dict, int code) {
    if (g_bench_activity != nil) {
        [NSProcessInfo.processInfo endActivity:g_bench_activity];
        g_bench_activity = nil;
    }
    NSData* out_d = [NSJSONSerialization dataWithJSONObject:dict options:0 error:nil];
    if (out_d) {
        fwrite(out_d.bytes, 1, out_d.length, stdout);
        fputc('\n', stdout);
    }
    std::exit(code);
}

struct BuiltStep {
    id<MTLComputePipelineState> pso;
    MTLSize grid_tgs;
    MTLSize tg_threads;
    std::vector<std::pair<NSUInteger, size_t>> bindings; // Metal slot -> request buffer.
    uint32_t dyn_tg_bytes;
};

struct BufferState {
    id<MTLBuffer> buffer;
    NSUInteger pre_guard = GUARD_BYTES;
    NSUInteger size = 0;
    NSUInteger extent = 0;
    bool writable = false;
    std::vector<uint8_t> initial;
};

struct OutputType {
    NSUInteger bytes = 0;
    bool floating = false;
    bool signed_integer = false;
};

static OutputType output_type(NSString* name) {
    if ([name isEqual:@"f32"]) return {4, true, false};
    if ([name isEqual:@"f16"] || [name isEqual:@"bf16"]) return {2, true, false};
    for (NSUInteger bytes : {1u, 2u, 4u, 8u}) {
        if ([name isEqual:[NSString stringWithFormat:@"i%lu", bytes * 8]]) return {bytes, false, true};
        if ([name isEqual:[NSString stringWithFormat:@"u%lu", bytes * 8]]) return {bytes, false, false};
    }
    return {};
}

static double float_value(const uint8_t* p, NSString* dtype) {
    if ([dtype isEqual:@"f32"]) {
        float f;
        std::memcpy(&f, p, 4);
        return f;
    }
    uint16_t h;
    std::memcpy(&h, p, 2);
    return [dtype isEqual:@"f16"] ? f16_to_f32(h) : bf16_to_f32(h);
}

static NSString* nonfinite_tag(const uint8_t* p, OutputType type, NSString* dtype) {
    if (!type.floating) return nil;
    double f = float_value(p, dtype);
    if (std::isnan(f)) return @"NaN";
    if (std::isinf(f)) return std::signbit(f) ? @"-Inf" : @"+Inf";
    return nil;
}

static id output_value(const uint8_t* p, OutputType type, NSString* dtype) {
    if (type.floating) {
        double f = float_value(p, dtype);
        return std::isfinite(f) ? (id)@(f) : (id)[NSNull null];
    }
    uint64_t u = 0;
    std::memcpy(&u, p, type.bytes);
    if (!type.signed_integer) return @(u);
    if (type.bytes < 8 && (u & (1ULL << (type.bytes * 8 - 1))))
        u |= ~((1ULL << (type.bytes * 8)) - 1);
    int64_t s;
    std::memcpy(&s, &u, 8);
    return @(s);
}

struct CandidatePlan {
    NSString* label;
    bool valid = false;
    NSString* error_msg = nil;
    std::vector<BuiltStep> steps;
    NSUInteger min_max_threads = 1024;
    NSUInteger thread_exec_width = 32;
    NSUInteger total_static_tg = 0;
    bool parity_ok = false;
    double max_abs_diff = 0.0;
    double max_rel_diff = 0.0;
    size_t mismatch_count = 0;
    size_t nan_count = 0;
    size_t unwritten_poison_count = 0;
    size_t oob_write_count = 0;
    size_t input_mutated_bytes = 0;
    size_t sg0_mismatches = 0;
    size_t sg_later_mismatches = 0;
    size_t total_checked_elems = 0;
    NSMutableArray* first_mismatches = [NSMutableArray array];
    NSMutableArray* evidence = [NSMutableArray array];
    bool timing_failed = false;
    NSString* timing_error = nil;
    std::vector<double> samples_us;
};

int main(int argc, const char* argv[]) {
    @autoreleasepool {
#if defined(__APPLE__)
        // Prevent XNU CLPC from demoting sustained waitUntilCompleted threads to E-cores.
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        std::string input_str = ss.str();
        if (input_str.empty()) {
            std::cerr << "{\"ok\": false, \"error\": \"empty stdin JSON\"}\n";
            return 1;
        }

        NSData* json_data = [NSData dataWithBytes:input_str.data() length:input_str.size()];
        NSError* json_err = nil;
        id parsed = [NSJSONSerialization JSONObjectWithData:json_data options:0 error:&json_err];
        if (![parsed isKindOfClass:[NSDictionary class]] || json_err) {
            return 1;
        }
        NSDictionary* req = parsed;

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            emit_json_and_exit(@{@"ok": @NO, @"error": @"no Metal device available"}, 0);
        }

        // Non-string modes cannot match the allowlist below and are rejected there.
        NSString* mode = nonnull_json(req[@"mode"]) ?: @"sweep";
        auto fail = [&](NSString* error) {
            emit_json_and_exit(@{@"ok": @NO, @"error": error}, 0);
        };
        if (![@[@"sweep", @"parity_only", @"reflect", @"device_info", @"counters"] containsObject:mode])
            fail(@"unsupported mode");
        uint64_t rec_ws = device.recommendedMaxWorkingSetSize > 0
            ? device.recommendedMaxWorkingSetSize
            : (2ULL * 1024ULL * 1024ULL * 1024ULL);

        // Enumerate available hardware counter sets (`MTLCounterSet`)
        NSMutableArray* counter_set_names = [NSMutableArray array];
        if ([device respondsToSelector:@selector(counterSets)] && device.counterSets) {
            for (id<MTLCounterSet> cs in device.counterSets) {
                if (cs.name) [counter_set_names addObject:cs.name];
            }
        }

        NSMutableDictionary* dev_info = [NSMutableDictionary dictionary];
        dev_info[@"name"] = device.name ?: @"unknown";
        dev_info[@"recommended_max_working_set_mb"] = @((double)rec_ws / (1024.0 * 1024.0));
        dev_info[@"max_threadgroup_memory_bytes"] = @(device.maxThreadgroupMemoryLength);
        dev_info[@"apple7"] = @([device supportsFamily:MTLGPUFamilyApple7]);
        dev_info[@"apple8"] = @([device supportsFamily:MTLGPUFamilyApple8]);
        dev_info[@"apple9"] = @([device supportsFamily:MTLGPUFamilyApple9]);
        dev_info[@"apple10"] = @([device supportsFamily:(MTLGPUFamily)1010]);
        dev_info[@"counter_sets"] = counter_set_names;
        dev_info[@"registry_id"] = [NSString stringWithFormat:@"%llu", (unsigned long long)device.registryID];
        dev_info[@"registry_id_hex"] = [NSString stringWithFormat:@"0x%016llx", (unsigned long long)device.registryID];
        dev_info[@"thermal_state_before"] = thermal_state();
        dev_info[@"low_power_mode"] = @(NSProcessInfo.processInfo.lowPowerModeEnabled);
        dev_info[@"os_version"] = NSProcessInfo.processInfo.operatingSystemVersionString;

        if ([mode isEqualToString:@"device_info"]) {
            emit_json_and_exit(@{@"ok": @YES, @"device": dev_info}, 0);
        }
        if (![mode isEqualToString:@"reflect"]) {
            g_bench_activity = [NSProcessInfo.processInfo beginActivityWithOptions:
                (NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                reason:@"metal-xray GPU benchmark"];
        }

        MTLCompileOptions* comp_opts = [[MTLCompileOptions alloc] init];
        bool fast_math_val = true;
        if (!json_bool(req[@"fast_math"], true, fast_math_val))
            fail(@"fast_math must be a boolean");
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        comp_opts.fastMathEnabled = fast_math_val;
#pragma clang diagnostic pop
        NSString* requested_std_name = nil;
        if (nonnull_json(req[@"metal_std"])) {
            if (![nonnull_json(req[@"metal_std"]) isKindOfClass:[NSString class]])
                fail(@"metal_std must be a string");
            NSString* std_name = [(NSString*)nonnull_json(req[@"metal_std"]) lowercaseString];
            requested_std_name = std_name;
            MTLLanguageVersion lang_ver;
            if ([std_name isEqual:@"metal2.4"]) lang_ver = (MTLLanguageVersion)((2 << 16) + 4);
            else if ([std_name isEqual:@"metal3.0"]) lang_ver = (MTLLanguageVersion)((3 << 16) + 0);
            else if ([std_name isEqual:@"metal3.1"]) lang_ver = (MTLLanguageVersion)((3 << 16) + 1);
            else if ([std_name isEqual:@"metal3.2"]) lang_ver = (MTLLanguageVersion)((3 << 16) + 2);
            else if ([std_name isEqual:@"metal4.0"]) lang_ver = (MTLLanguageVersion)((4 << 16) + 0);
            else if ([std_name isEqual:@"metal4.1"]) lang_ver = (MTLLanguageVersion)((4 << 16) + 1);
            else fail(@"unsupported metal_std");
            @try {
                comp_opts.languageVersion = lang_ver;
            } @catch (NSException* ex) {
                emit_json_and_exit(@{
                    @"ok": @NO,
                    @"device": dev_info,
                    @"compile_error": ex.reason ?: @"unsupported MTLLanguageVersion on this macOS runtime"
                }, 0);
            }
        }
        NSMutableArray<NSString*>* applied_defines = [NSMutableArray array];
        if (nonnull_json(req[@"defines"])) {
            id raw_defs = nonnull_json(req[@"defines"]);
            if (![raw_defs isKindOfClass:[NSArray class]]) fail(@"defines must be an array of strings");
            NSMutableDictionary<NSString*, NSObject*>* macros = [NSMutableDictionary dictionary];
            for (id entry in (NSArray*)raw_defs) {
                if (![entry isKindOfClass:[NSString class]]) fail(@"each define must be a string");
                NSString* s = (NSString*)entry;
                NSRange eq = [s rangeOfString:@"="];
                NSString* mname = (eq.location == NSNotFound) ? s : [s substringToIndex:eq.location];
                if (mname.length == 0) fail(@"define macro name must not be empty");
                for (NSUInteger ci_m = 0; ci_m < mname.length; ++ci_m) {
                    unichar ch = [mname characterAtIndex:ci_m];
                    bool ok_ch = (ch == '_') || (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                                 (ci_m > 0 && ch >= '0' && ch <= '9');
                    if (!ok_ch) fail([NSString stringWithFormat:@"invalid define macro name: %@", mname]);
                }
                if (eq.location == NSNotFound) {
                    macros[mname] = @1;
                } else {
                    macros[mname] = [s substringFromIndex:eq.location + 1];
                }
                [applied_defines addObject:s];
            }
            comp_opts.preprocessorMacros = macros;
        }

        id raw_src = nonnull_json(req[@"source"]) ?: @"";
        if (![raw_src isKindOfClass:[NSString class]]) fail(@"source must be a string");
        NSString* src = (NSString*)raw_src;
        id<MTLLibrary> default_lib = nil;
        if (src.length > 0) {
            NSError* lib_err = nil;
            NSString* exc_err = nil;
            @try {
                default_lib = [device newLibraryWithSource:src options:comp_opts error:&lib_err];
            } @catch (NSException* ex) {
                default_lib = nil;
                exc_err = ex.reason ?: @"Metal compiler NSException";
            }
            if (!default_lib) {
                emit_json_and_exit(@{
                    @"ok": @NO,
                    @"device": dev_info,
                    @"compile_error": exc_err ?: (lib_err ? lib_err.localizedDescription : @"unknown Metal compile error")
                }, 0);
            }
        }

        NSMutableDictionary<NSString*, id<MTLLibrary>>* lib_cache = [NSMutableDictionary dictionary];
        NSArray* candidates = nonnull_json(req[@"candidates"]) ?: @[];
        if (![candidates isKindOfClass:[NSArray class]] || candidates.count == 0)
            fail(@"candidates must be a nonempty array");
        std::vector<CandidatePlan> plans(candidates.count);
        NSArray* buf_specs = nonnull_json(req[@"buffers"]) ?: @[];
        if (![buf_specs isKindOfClass:[NSArray class]]) fail(@"buffers must be an array");
        std::map<NSUInteger, size_t> buffer_slots;
        for (NSUInteger bi = 0; bi < buf_specs.count; ++bi) {
            NSDictionary* spec = buf_specs[bi];
            uint64_t slot;
            if (![spec isKindOfClass:[NSDictionary class]] ||
                !unsigned_number(nonnull_json(spec[@"binding_index"]) ?: @(bi), slot) || slot >= 31)
                fail(@"buffer binding_index must be an integer in [0, 30]");
            if (nonnull_json(spec[@"byte_offset"]) != nil) {
                uint64_t boff = 0;
                if (!unsigned_number(spec[@"byte_offset"], boff) || boff > 64)
                    fail(@"buffer byte_offset must be an integer in [0, 64]");
            }
            if (!buffer_slots.emplace((NSUInteger)slot, bi).second) fail(@"duplicate buffer binding_index");
        }

        for (NSUInteger ci = 0; ci < candidates.count; ci++) {
            NSDictionary* cand = candidates[ci];
            if (![cand isKindOfClass:[NSDictionary class]]) fail(@"candidate must be an object");
            CandidatePlan& plan = plans[ci];
            id raw_label = nonnull_json(cand[@"label"]);
            plan.label = [raw_label isKindOfClass:[NSString class]]
                ? (NSString*)raw_label
                : [NSString stringWithFormat:@"cand_%lu", (unsigned long)ci];

            id<MTLLibrary> cand_default_lib = default_lib;
            id raw_cand_src = nonnull_json(cand[@"source"]);
            NSString* cand_src = [raw_cand_src isKindOfClass:[NSString class]] ? (NSString*)raw_cand_src : nil;
            if (raw_cand_src && !cand_src) {
                plan.valid = false;
                plan.error_msg = @"candidate source must be a string";
                continue;
            }
            if (cand_src && cand_src.length > 0) {
                cand_default_lib = lib_cache[cand_src];
                if (!cand_default_lib) {
                    NSError* clib_err = nil;
                    cand_default_lib = [device newLibraryWithSource:cand_src options:comp_opts error:&clib_err];
                    if (!cand_default_lib) {
                        plan.valid = false;
                        plan.error_msg = clib_err ? clib_err.localizedDescription : @"candidate Metal compile error";
                        continue;
                    }
                    lib_cache[cand_src] = cand_default_lib;
                }
            }

            NSArray* steps = nonnull_json(cand[@"steps"]) ?: @[cand];
            if (![steps isKindOfClass:[NSArray class]] || steps.count == 0) {
                plan.error_msg = @"candidate steps must be a nonempty array";
                continue;
            }
            bool ok = true;

            for (NSDictionary* st in steps) {
                if (![st isKindOfClass:[NSDictionary class]]) {
                    plan.error_msg = @"step must be an object"; ok = false; break;
                }
                id<MTLLibrary> lib = cand_default_lib;
                id raw_step_src = nonnull_json(st[@"source"]);
                NSString* step_src = [raw_step_src isKindOfClass:[NSString class]] ? (NSString*)raw_step_src : nil;
                if (raw_step_src && !step_src) {
                    plan.error_msg = @"step source must be a string"; ok = false; break;
                }
                if (step_src && step_src.length > 0) {
                    lib = lib_cache[step_src];
                    if (!lib) {
                        NSError* slib_err = nil;
                        lib = [device newLibraryWithSource:step_src options:comp_opts error:&slib_err];
                        if (!lib) {
                            plan.error_msg = slib_err ? slib_err.localizedDescription : @"step Metal compile error";
                            ok = false;
                            break;
                        }
                        lib_cache[step_src] = lib;
                    }
                }
                if (!lib) {
                    plan.error_msg = @"no Metal source provided for candidate or root request";
                    ok = false;
                    break;
                }
                id raw_fn = nonnull_json(st[@"function_name"]) ?: nonnull_json(req[@"function_name"]) ?: @"kernel_main";
                if (![raw_fn isKindOfClass:[NSString class]]) {
                    plan.error_msg = @"function_name must be a string"; ok = false; break;
                }
                NSString* fn_name = (NSString*)raw_fn;
                id<MTLFunction> base_fn = [lib newFunctionWithName:fn_name];
                if (!base_fn) {
                    // Report the missing entry point before any constant validation can mask it.
                    plan.error_msg = [NSString stringWithFormat:@"missing function %@", fn_name];
                    ok = false;
                    break;
                }
                MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
                NSArray* consts = nonnull_json(st[@"constants"]) ?: @[];
                std::set<NSUInteger> supplied_constants;
                if (![consts isKindOfClass:[NSArray class]]) {
                    plan.error_msg = @"constants must be an array";
                    ok = false;
                    break;
                }
                for (NSDictionary* c in consts) {
                    uint64_t index;
                    if (![c isKindOfClass:[NSDictionary class]] || !unsigned_number(c[@"index"], index) ||
                        index > 65535 || !supplied_constants.insert((NSUInteger)index).second) {
                        plan.error_msg = @"invalid or duplicate function constant index"; ok = false; break;
                    }
                    MTLFunctionConstant* declared = nil;
                    for (MTLFunctionConstant* fc in base_fn.functionConstantsDictionary.allValues)
                        if (fc.index == index) declared = fc;
                    NSString* type = c[@"type"];
                    NSNumber* value = c[@"value"];
                    if (!declared || ![type isKindOfClass:[NSString class]] ||
                        ![value isKindOfClass:[NSNumber class]]) {
                        plan.error_msg = @"function constants require a declared index, explicit type and numeric value";
                        ok = false; break;
                    }
                    MTLDataType data_type = MTLDataTypeNone;
                    if ([type isEqual:@"bool"]) data_type = MTLDataTypeBool;
                    else if ([type isEqual:@"int"]) data_type = MTLDataTypeInt;
                    else if ([type isEqual:@"uint"]) data_type = MTLDataTypeUInt;
                    else if ([type isEqual:@"float"]) data_type = MTLDataTypeFloat;
                    else if ([type isEqual:@"half"]) data_type = MTLDataTypeHalf;
                    else if ([type isEqual:@"short"]) data_type = MTLDataTypeShort;
                    else if ([type isEqual:@"ushort"]) data_type = MTLDataTypeUShort;
                    else if ([type isEqual:@"char"]) data_type = MTLDataTypeChar;
                    else if ([type isEqual:@"uchar"]) data_type = MTLDataTypeUChar;
                    double v = value.doubleValue;
                    if (data_type == MTLDataTypeNone || data_type != declared.type || !std::isfinite(v)) {
                        plan.error_msg = @"unsupported or mismatched function constant type/value"; ok = false; break;
                    }
                    double lo = 0, hi = 0;
                    switch (data_type) {
                        case MTLDataTypeBool: hi = 1; break;
                        case MTLDataTypeInt: lo = INT32_MIN; hi = INT32_MAX; break;
                        case MTLDataTypeUInt: hi = UINT32_MAX; break;
                        case MTLDataTypeShort: lo = INT16_MIN; hi = INT16_MAX; break;
                        case MTLDataTypeUShort: hi = UINT16_MAX; break;
                        case MTLDataTypeChar: lo = INT8_MIN; hi = INT8_MAX; break;
                        case MTLDataTypeUChar: hi = UINT8_MAX; break;
                        default: break;
                    }
                    if (data_type != MTLDataTypeFloat && data_type != MTLDataTypeHalf &&
                        (std::floor(v) != v || v < lo || v > hi)) {
                        plan.error_msg = @"function constant value is out of range"; ok = false; break;
                    }
                    if ((data_type == MTLDataTypeFloat && !std::isfinite((float)v)) ||
                        (data_type == MTLDataTypeHalf && std::abs(v) > 65504)) {
                        plan.error_msg = @"floating function constant is out of range"; ok = false; break;
                    }
                    switch (data_type) {
                        case MTLDataTypeBool: { bool x = v != 0; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        case MTLDataTypeInt: { int32_t x = v; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        case MTLDataTypeUInt: { uint32_t x = v; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        case MTLDataTypeShort: { int16_t x = v; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        case MTLDataTypeUShort: { uint16_t x = v; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        case MTLDataTypeChar: { int8_t x = v; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        case MTLDataTypeUChar: { uint8_t x = v; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        case MTLDataTypeFloat: { float x = v; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        case MTLDataTypeHalf: { __fp16 x = v; [fcv setConstantValue:&x type:data_type atIndex:index]; break; }
                        default: break;
                    }
                }
                if (ok) {
                    for (MTLFunctionConstant* fc in base_fn.functionConstantsDictionary.allValues) {
                        if (fc.required && !supplied_constants.count(fc.index)) {
                            plan.error_msg = [NSString stringWithFormat:@"missing required function constant %lu", fc.index];
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok) break;
                // Unprovided optional constants stay undefined, including definedness branches.
                bool needs_fcv = consts.count > 0 || base_fn.functionConstantsDictionary.count > 0;

                NSError* fn_err = nil;
                id<MTLFunction> fn = needs_fcv
                    ? [lib newFunctionWithName:fn_name constantValues:fcv error:&fn_err]
                    : base_fn;
                if (!fn) {
                    plan.error_msg = fn_err ? fn_err.localizedDescription : [NSString stringWithFormat:@"missing function %@", fn_name];
                    ok = false;
                    break;
                }

                NSError* pso_err = nil;
                MTLComputePipelineReflection* reflection = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn
                    options:MTLPipelineOptionArgumentInfo reflection:&reflection error:&pso_err];
                if (!pso) {
                    plan.error_msg = pso_err ? pso_err.localizedDescription : @"PSO creation failed";
                    ok = false;
                    break;
                }

                plan.min_max_threads = std::min(plan.min_max_threads, pso.maxTotalThreadsPerThreadgroup);
                plan.thread_exec_width = pso.threadExecutionWidth;
                plan.total_static_tg += pso.staticThreadgroupMemoryLength;

                // JSON null means absent, exactly like an omitted key.
                NSArray* g_arr = nonnull_json(st[@"grid"]) ?: @[@1, @1, @1];
                NSArray* t_arr = nonnull_json(st[@"threads"]) ?: @[@32, @1, @1];
                uint64_t gd[3] = {1, 1, 1}, td[3] = {1, 1, 1};
                if (![mode isEqual:@"reflect"]) {
                    for (int kind = 0; kind < 2 && ok; ++kind) {
                        NSArray* dims = kind ? t_arr : g_arr;
                        if (![dims isKindOfClass:[NSArray class]] || dims.count < 1 || dims.count > 3) {
                            plan.error_msg = @"grid and threads must have one to three dimensions"; ok = false; break;
                        }
                        for (NSUInteger d = 0; d < dims.count; ++d) {
                            uint64_t n;
                            if (!unsigned_number(dims[d], n) || n > UINT32_MAX || (kind && n == 0)) {
                                plan.error_msg = @"invalid launch dimension"; ok = false; break;
                            }
                            (kind ? td : gd)[d] = n;
                        }
                    }
                    if (!ok) break;
                }
                NSUInteger tx = td[0], ty = td[1], tz = td[2];

                if (![mode isEqual:@"reflect"] &&
                    (tx > device.maxThreadsPerThreadgroup.width || ty > device.maxThreadsPerThreadgroup.height ||
                     tz > device.maxThreadsPerThreadgroup.depth || tx > pso.maxTotalThreadsPerThreadgroup / ty / tz)) {
                    plan.error_msg = [NSString stringWithFormat:@"threads %lu exceeds PSO maxTotalThreadsPerThreadgroup %lu",
                                      (unsigned long)(tx * ty * tz), (unsigned long)pso.maxTotalThreadsPerThreadgroup];
                    ok = false;
                    break;
                }

                uint64_t dyn_tg_value;
                if (!unsigned_number(nonnull_json(st[@"dynamic_tg_bytes"]) ?: @0, dyn_tg_value) || dyn_tg_value > UINT32_MAX ||
                    dyn_tg_value % 16 != 0) {
                    plan.error_msg = @"dynamic_tg_bytes must be a nonnegative multiple of 16"; ok = false; break;
                }
                uint32_t dyn_tg = (uint32_t)dyn_tg_value;
                if (pso.staticThreadgroupMemoryLength + dyn_tg > device.maxThreadgroupMemoryLength) {
                    plan.error_msg = [NSString stringWithFormat:@"threadgroup bytes %lu exceeds device limit %lu",
                                      (unsigned long)(pso.staticThreadgroupMemoryLength + dyn_tg),
                                      (unsigned long)device.maxThreadgroupMemoryLength];
                    ok = false;
                    break;
                }

                BuiltStep bs_item;
                bs_item.pso = pso;
                bs_item.grid_tgs = MTLSizeMake(gd[0], gd[1], gd[2]);
                bs_item.tg_threads = MTLSizeMake(tx, ty, tz);
                bs_item.dyn_tg_bytes = dyn_tg;

                id bmap = nonnull_json(st[@"buffer_indices"]);
                std::map<NSUInteger, size_t> bindings = buffer_slots;
                if (bmap) {
                    bindings.clear();
                    if ([bmap isKindOfClass:[NSArray class]]) {
                        // Legacy array maps consecutive shader slots to request buffer ordinals.
                        for (NSUInteger slot = 0; slot < [bmap count]; ++slot) {
                            uint64_t bi;
                            if (slot >= 31 || !unsigned_number(bmap[slot], bi) || bi >= buf_specs.count) {
                                plan.error_msg = @"invalid buffer_indices entry"; ok = false; break;
                            }
                            bindings[slot] = (size_t)bi;
                        }
                    } else if ([bmap isKindOfClass:[NSDictionary class]]) {
                        // Explicit map maps shader slot strings to declared binding indices.
                        for (NSString* key in bmap) {
                            NSScanner* scanner = [NSScanner scannerWithString:key];
                            unsigned long long slot;
                            uint64_t source_slot;
                            if (![scanner scanUnsignedLongLong:&slot] || !scanner.isAtEnd || slot >= 31 ||
                                !unsigned_number(bmap[key], source_slot) || !buffer_slots.count(source_slot) ||
                                bindings.count((NSUInteger)slot)) {
                                plan.error_msg = @"invalid or duplicate buffer_indices mapping"; ok = false; break;
                            }
                            bindings[(NSUInteger)slot] = buffer_slots.at(source_slot);
                        }
                    } else {
                        plan.error_msg = @"buffer_indices must be an array or object"; ok = false;
                    }
                }
                if (!ok) break;
                if (![mode isEqual:@"reflect"]) {
                    for (MTLArgument* arg in reflection.arguments) {
                        if (!arg.active) continue;
                        if (arg.type == MTLArgumentTypeBuffer && !bindings.count(arg.index)) {
                            plan.error_msg = [NSString stringWithFormat:@"missing used buffer binding %lu", arg.index];
                            ok = false; break;
                        }
                        if (arg.type == MTLArgumentTypeBuffer) {
                            // A nonempty binding must hold at least one reflected data element
                            // (the pointee for pointers, the whole struct for references), or the
                            // kernel reads deterministic guard bytes that every candidate agrees on.
                            // Zero-byte bindings stay legal: they are the empty-extent diagnostics.
                            size_t ordinal = bindings.at(arg.index);
                            NSDictionary* bound_spec = buf_specs[ordinal];
                            uint64_t bound_bytes = 0;
                            if (unsigned_number(bound_spec[@"size_bytes"], bound_bytes) && bound_bytes > 0 &&
                                bound_bytes < (uint64_t)arg.bufferDataSize) {
                                plan.error_msg = [NSString stringWithFormat:
                                    @"buffer binding %lu has %llu bytes, shorter than its reflected %lu-byte argument",
                                    (unsigned long)arg.index, (unsigned long long)bound_bytes,
                                    (unsigned long)arg.bufferDataSize];
                                ok = false; break;
                            }
                            uint64_t bound_off = 0;
                            if (nonnull_json(bound_spec[@"byte_offset"]) != nil)
                                unsigned_number(bound_spec[@"byte_offset"], bound_off);
                            NSUInteger req_align = std::max<NSUInteger>(arg.bufferAlignment, 1);
                            if (((GUARD_BYTES + (NSUInteger)bound_off) % req_align) != 0) {
                                plan.error_msg = [NSString stringWithFormat:
                                    @"buffer binding %lu byte_offset %llu does not satisfy %lu-byte argument alignment",
                                    (unsigned long)arg.index, (unsigned long long)bound_off,
                                    (unsigned long)req_align];
                                ok = false; break;
                            }
                        }
                        if (arg.type == MTLArgumentTypeThreadgroupMemory) {
                            // Dynamic threadgroup memory is only ever set at index 0.
                            NSUInteger required_tg = std::max<NSUInteger>(arg.threadgroupMemoryDataSize, 1);
                            if (arg.index != 0 || dyn_tg < required_tg) {
                                plan.error_msg = [NSString stringWithFormat:
                                    @"threadgroup memory argument %lu requires index 0 and dynamic_tg_bytes >= %lu (got %u)",
                                    (unsigned long)arg.index, (unsigned long)required_tg, dyn_tg];
                                ok = false; break;
                            }
                        }
                        if (arg.type == MTLArgumentTypeTexture || arg.type == MTLArgumentTypeSampler) {
                            plan.error_msg = @"texture and sampler arguments are not supported"; ok = false; break;
                        }
                    }
                }
                if (!ok) break;
                for (const auto& binding : bindings) bs_item.bindings.push_back(binding);
                [plan.evidence addObject:@{
                    @"source": step_src.length ? step_src : (cand_src.length ? cand_src : src),
                    @"library_function_names": lib.functionNames,
                    @"function_name": fn_name, @"constants": consts,
                    @"grid": @[@(gd[0]), @(gd[1]), @(gd[2])],
                    @"threads": @[@(tx), @(ty), @(tz)], @"dynamic_tg_bytes": @(dyn_tg),
                    @"compile_options": @{
                        @"fast_math": @(fast_math_val),
                        @"language_version": @(comp_opts.languageVersion),
                        @"metal_std": requested_std_name ?: (id)[NSNull null],
                        @"defines": applied_defines
                    },
                    @"buffer_indices": bmap ?: (id)[NSNull null]
                }];
                plan.steps.push_back(bs_item);
            }
            plan.valid = ok;
        }

        if ([mode isEqualToString:@"reflect"]) {
            NSMutableArray* ref_res = [NSMutableArray arrayWithCapacity:plans.size()];
            for (const auto& pl : plans) {
                if (!pl.valid) {
                    [ref_res addObject:@{@"label": pl.label, @"ok": @NO, @"error": pl.error_msg ?: @"invalid"}];
                } else {
                    [ref_res addObject:@{
                        @"label": pl.label,
                        @"ok": @YES,
                        @"pso_max_threads_per_tg": @(pl.min_max_threads),
                        @"pso_thread_execution_width": @(pl.thread_exec_width),
                        @"pso_static_tg_bytes": @(pl.total_static_tg)
                        , @"evidence": pl.evidence
                    }];
                }
            }
            emit_json_and_exit(@{@"ok": @YES, @"mode": @"reflect", @"device": dev_info, @"results": ref_res}, 0);
        }

        uint64_t hard_cap_bytes = (uint64_t)((double)rec_ws * 0.65);
        uint64_t default_cap_bytes = (uint64_t)((double)rec_ws * 0.50);
        uint64_t max_alloc_mb = 0;
        uint64_t max_alloc_bytes = default_cap_bytes;
        if (nonnull_json(req[@"max_alloc_mb"])) {
            if (!unsigned_number(req[@"max_alloc_mb"], max_alloc_mb))
                fail(@"max_alloc_mb must be a nonnegative integer");
            // Clamp before multiplying: a huge mb count must not wrap to a tiny cap.
            const uint64_t mib = 1024ULL * 1024ULL;
            max_alloc_bytes = max_alloc_mb > hard_cap_bytes / mib
                ? hard_cap_bytes
                : std::min(hard_cap_bytes, max_alloc_mb * mib);
        }

        double atol = 1e-2, rtol = 1e-2;
        if (!json_strict_double(req[@"atol"], 1e-2, atol)) fail(@"atol must be a number");
        if (!json_strict_double(req[@"rtol"], 1e-2, rtol)) fail(@"rtol must be a number");
        if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0)
            fail(@"tolerances must be finite and nonnegative");
        bool bit_exact = false;
        if (!json_bool(req[@"bit_exact"], false, bit_exact))
            fail(@"bit_exact must be a boolean");
        bool allow_nonfinite = false;
        if (!json_bool(req[@"allow_nonfinite"], false, allow_nonfinite))
            fail(@"allow_nonfinite must be a boolean");

        struct CheckTarget {
            NSUInteger binding_slot = 0;
            size_t buffer_ordinal = 0;
            uint64_t elements = 0;
            NSString* dtype_name = nil;
            OutputType type;
            double atol = 0.0;
            double rtol = 0.0;
        };
        std::vector<CheckTarget> check_targets;
        std::map<size_t, size_t> checked_ordinals;
        id raw_check_dt = nonnull_json(req[@"check_dtype"]) ?: @"f32";
        if (![raw_check_dt isKindOfClass:[NSString class]]) fail(@"unsupported check_dtype");
        NSString* check_dtype = (NSString*)raw_check_dt;
        uint64_t ref_idx = 0;
        if (nonnull_json(req[@"checks"]) != nil) {
            if (nonnull_json(req[@"check_buffer_index"]) != nil)
                fail(@"cannot specify both checks and check_buffer_index");
            NSArray* raw_checks = nonnull_json(req[@"checks"]);
            if (![raw_checks isKindOfClass:[NSArray class]] || raw_checks.count == 0)
                fail(@"checks must be a nonempty array");
            std::set<uint64_t> seen_slots;
            for (id item in raw_checks) {
                if (![item isKindOfClass:[NSDictionary class]])
                    fail(@"each entry in checks must be an object");
                NSDictionary* cdict = item;
                uint64_t slot = 0, elems = 0;
                if (!unsigned_number(cdict[@"buffer_index"], slot) || !buffer_slots.count(slot) ||
                    !seen_slots.insert(slot).second)
                    fail(@"checks buffer_index must name a unique allocated binding");
                id dt_obj = nonnull_json(cdict[@"dtype"]) ?: check_dtype;
                if (![dt_obj isKindOfClass:[NSString class]]) fail(@"unsupported check dtype");
                NSString* dt_name = (NSString*)dt_obj;
                OutputType dt = output_type(dt_name);
                if (!dt.bytes) fail(@"unsupported check dtype");
                if (!unsigned_number(cdict[@"elements"], elems))
                    fail(@"correctness requires explicit nonnegative elements");
                double catol = atol, crtol = rtol;
                if (!json_strict_double(cdict[@"atol"], atol, catol)) fail(@"checks atol must be a number");
                if (!json_strict_double(cdict[@"rtol"], rtol, crtol)) fail(@"checks rtol must be a number");
                if (!std::isfinite(catol) || !std::isfinite(crtol) || catol < 0 || crtol < 0)
                    fail(@"tolerances must be finite and nonnegative");
                size_t ord = buffer_slots.at(slot);
                checked_ordinals[ord] = check_targets.size();
                check_targets.push_back({(NSUInteger)slot, ord, elems, dt_name, dt, catol, crtol});
            }
            if (!unsigned_number(nonnull_json(req[@"reference_index"]) ?: @0, ref_idx) || ref_idx >= plans.size())
                fail(@"reference_index is out of range");
        } else if (nonnull_json(req[@"check_buffer_index"]) != nil) {
            uint64_t slot = 0, check_elements = 0;
            if (!unsigned_number(req[@"check_buffer_index"], slot) || !buffer_slots.count(slot))
                fail(@"check_buffer_index does not name an allocated binding");
            OutputType dtype = output_type(check_dtype);
            if (!dtype.bytes) fail(@"unsupported check_dtype");
            if (!unsigned_number(req[@"check_elements"], check_elements))
                fail(@"correctness requires explicit nonnegative check_elements");
            if (!unsigned_number(nonnull_json(req[@"reference_index"]) ?: @0, ref_idx) || ref_idx >= plans.size())
                fail(@"reference_index is out of range");
            size_t ord = buffer_slots.at(slot);
            checked_ordinals[ord] = 0;
            check_targets.push_back({(NSUInteger)slot, ord, check_elements, check_dtype, dtype, atol, rtol});
        } else if ([mode isEqual:@"parity_only"]) {
            fail(@"parity_only requires check_buffer_index and check_elements");
        }
        bool checking = !check_targets.empty();
        bool any_floating_check = false;
        uint64_t total_requested_check_elems = 0;
        for (const auto& ct : check_targets) {
            any_floating_check |= ct.type.floating;
            total_requested_check_elems += ct.elements;
        }

        uint64_t total_alloc_bytes = 0;
        std::vector<BufferState> buffers(buf_specs.count);
        uint64_t warmup, rounds, repeats, abba_rounds = 0;
        // Only "iters" sets rounds: "repeats" means repeats-per-command-buffer elsewhere.
        id raw_iters = nonnull_json(req[@"iters"]) ?: @12;
        if (!unsigned_number(nonnull_json(req[@"warmup"]) ?: @4, warmup) ||
            !unsigned_number(raw_iters, rounds) || rounds == 0 ||
            !unsigned_number(nonnull_json(req[@"repeats_per_cb"]) ?: @1, repeats) || repeats == 0 ||
            warmup > INT_MAX || rounds > INT_MAX || repeats > INT_MAX)
            fail(@"invalid warmup, iters, or repeats_per_cb");
        bool explicit_abba = nonnull_json(req[@"abba_rounds"]) != nil;
        if (explicit_abba && (!unsigned_number(req[@"abba_rounds"], abba_rounds) ||
            abba_rounds == 0 || abba_rounds > INT_MAX || plans.size() < 2 || plans.size() > 4))
            fail(@"abba_rounds requires a positive integer and two to four candidates");
        if (!explicit_abba && [mode isEqual:@"sweep"] &&
            plans.size() >= 2 && plans.size() <= 4 && (rounds % 2 == 0)) {
            abba_rounds = rounds / 2;
        }
        bool reset_repetitions = false, idempotent = false;
        if (!json_bool(req[@"reset_between_repetitions"], false, reset_repetitions) ||
            !json_bool(req[@"idempotent"], false, idempotent))
            fail(@"reset_between_repetitions and idempotent must be booleans");
        // Validate diagnostic flags before any GPU work: they are read only after timing.
        bool diagnostic_counters = false;
        if (!json_bool(req[@"diagnostic_counters"], false, diagnostic_counters))
            fail(@"diagnostic_counters must be a boolean");
        id raw_counter_set = nonnull_json(req[@"counter_set"]);
        if (raw_counter_set && ![raw_counter_set isKindOfClass:[NSString class]])
            fail(@"counter_set must be a string");
        NSString* counter_set_filter = (NSString*)raw_counter_set;
        if (repeats > 1 && !idempotent && !reset_repetitions)
            fail(@"repetitions require idempotent:true or reset_between_repetitions:true");

        uint32_t rng_state = 1337u;
        auto next_rand = [&]() -> float {
            rng_state = rng_state * 1664525u + 1013904223u;
            return ((float)((rng_state >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
        };

        for (NSUInteger bi = 0; bi < buf_specs.count; bi++) {
            NSDictionary* bs = buf_specs[bi];
            uint64_t sz;
            uint64_t byte_off = 0;
            if (nonnull_json(bs[@"byte_offset"]) != nil &&
                (!unsigned_number(bs[@"byte_offset"], byte_off) || byte_off > 64))
                fail(@"buffer byte_offset must be an integer in [0, 64]");
            NSUInteger pre_guard = GUARD_BYTES + (NSUInteger)byte_off;
            uint64_t guard_total = (uint64_t)pre_guard + (uint64_t)GUARD_BYTES;
            if (!unsigned_number(bs[@"size_bytes"], sz) || device.maxBufferLength < guard_total ||
                sz > device.maxBufferLength - guard_total ||
                sz + guard_total > max_alloc_bytes - std::min(max_alloc_bytes, total_alloc_bytes))
                fail(@"invalid buffer size or safe allocation cap exceeded");
            BufferState& state = buffers[bi];
            state.pre_guard = pre_guard;
            state.size = (NSUInteger)sz;
            state.extent = state.size;
            auto checked_it = checked_ordinals.find(bi);
            bool is_checked = checked_it != checked_ordinals.end();
            bool writable = is_checked;
            if (!json_bool(bs[@"writable"], is_checked, writable))
                fail(@"buffer writable must be a boolean");
            state.writable = writable;
            if (is_checked) {
                const CheckTarget& ct = check_targets[checked_it->second];
                if (!state.writable) fail(@"checked output must be writable");
                if (ct.elements > sz / ct.type.bytes) fail(@"check_elements exceeds output buffer size");
                state.extent = (NSUInteger)ct.elements * ct.type.bytes;
            }
            total_alloc_bytes += sz + guard_total;
            state.buffer = [device newBufferWithLength:sz + (NSUInteger)guard_total options:MTLResourceStorageModeShared];
            if (!state.buffer) fail(@"Metal buffer allocation failed");
            id raw_init = nonnull_json(bs[@"init"]) ?: @"zeros";
            if (![raw_init isKindOfClass:[NSString class]]) fail(@"buffer init must be a string");
            NSString* init_kind = (NSString*)raw_init;
            uint8_t* ptr = (uint8_t*)state.buffer.contents + state.pre_guard;
            std::memset(ptr, 0, (size_t)sz);

            auto canary_nonfinite_val = [&](size_t i) -> float {
                switch (i % 8) {
                    case 0: return std::numeric_limits<float>::quiet_NaN();
                    case 1: return std::numeric_limits<float>::infinity();
                    case 2: return -std::numeric_limits<float>::infinity();
                    case 3: return -0.0f;
                    case 4: return 0.0f;
                    default: return 0.25f * next_rand();
                }
            };
            auto store_f32_unaligned = [&](size_t idx, float val) {
                std::memcpy(ptr + idx * sizeof(float), &val, sizeof(float));
            };
            auto store_u16_unaligned = [&](size_t idx, uint16_t val) {
                std::memcpy(ptr + idx * sizeof(uint16_t), &val, sizeof(uint16_t));
            };
            auto store_u32_unaligned = [&](size_t idx, uint32_t val) {
                std::memcpy(ptr + idx * sizeof(uint32_t), &val, sizeof(uint32_t));
            };

            bool has_custom_seed = nonnull_json(bs[@"seed"]) != nil;
            uint32_t custom_seed = 0;
            if (bs[@"seed"] != nil && (!has_custom_seed || !u32_number(bs[@"seed"], custom_seed)))
                fail(@"buffer seed must be an unsigned 32-bit integer");
            if (has_custom_seed && custom_seed == 0) custom_seed = 1u;
            uint32_t local_rng = custom_seed;
            uint32_t& active_rng = has_custom_seed ? local_rng : rng_state;
            auto next_buf_u32 = [&]() -> uint32_t {
                active_rng = active_rng * 1664525u + 1013904223u;
                return active_rng;
            };
            auto next_buf_rand = [&]() -> float {
                return ((float)((next_buf_u32() >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
            };
            double rand_scale_d = 0.25;
            if (bs[@"scale"] != nil) {
                if (!json_strict_double(bs[@"scale"], 0.25, rand_scale_d) ||
                    !std::isfinite(rand_scale_d) || rand_scale_d < 0.0)
                    fail(@"buffer scale must be a finite nonnegative number");
                if (![@[@"f32_rand", @"f16_rand", @"bf16_rand"] containsObject:init_kind])
                    fail(@"buffer scale is only supported on f32_rand, f16_rand, and bf16_rand");
            }
            float rand_scale = (float)rand_scale_d;

            if ([init_kind isEqualToString:@"f32_rand"]) {
                size_t n = (size_t)sz / sizeof(float);
                for (size_t i = 0; i < n; i++) store_f32_unaligned(i, rand_scale * next_buf_rand());
            } else if ([init_kind isEqualToString:@"f32_nonfinite"]) {
                size_t n = (size_t)sz / sizeof(float);
                for (size_t i = 0; i < n; i++) store_f32_unaligned(i, canary_nonfinite_val(i));
            } else if ([init_kind isEqualToString:@"f32_neg_inf"]) {
                size_t n = (size_t)sz / sizeof(float);
                float neg_inf_f = -std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < n; i++) store_f32_unaligned(i, neg_inf_f);
            } else if ([init_kind isEqualToString:@"f16_rand"]) {
                size_t n = (size_t)sz / sizeof(uint16_t);
                for (size_t i = 0; i < n; i++) store_u16_unaligned(i, f32_to_f16(rand_scale * next_buf_rand()));
            } else if ([init_kind isEqualToString:@"f16_nonfinite"]) {
                size_t n = (size_t)sz / sizeof(uint16_t);
                for (size_t i = 0; i < n; i++) store_u16_unaligned(i, f32_to_f16(canary_nonfinite_val(i)));
            } else if ([init_kind isEqualToString:@"f16_neg_inf"]) {
                size_t n = (size_t)sz / sizeof(uint16_t);
                uint16_t neg_inf_h = f32_to_f16(-std::numeric_limits<float>::infinity());
                for (size_t i = 0; i < n; i++) store_u16_unaligned(i, neg_inf_h);
            } else if ([init_kind isEqualToString:@"bf16_rand"]) {
                size_t n = (size_t)sz / sizeof(uint16_t);
                for (size_t i = 0; i < n; i++) store_u16_unaligned(i, f32_to_bf16(rand_scale * next_buf_rand()));
            } else if ([init_kind isEqualToString:@"bf16_nonfinite"]) {
                size_t n = (size_t)sz / sizeof(uint16_t);
                for (size_t i = 0; i < n; i++) store_u16_unaligned(i, f32_to_bf16(canary_nonfinite_val(i)));
            } else if ([init_kind isEqualToString:@"bf16_neg_inf"]) {
                size_t n = (size_t)sz / sizeof(uint16_t);
                uint16_t neg_inf_b = f32_to_bf16(-std::numeric_limits<float>::infinity());
                for (size_t i = 0; i < n; i++) store_u16_unaligned(i, neg_inf_b);
            } else if ([init_kind isEqualToString:@"u8_quant"]) {
                for (size_t i = 0; i < (size_t)sz; i++) {
                    ptr[i] = (uint8_t)((next_buf_u32() >> 16) & 0xFF);
                }
            } else if ([init_kind isEqualToString:@"i8_rand"] || [init_kind isEqualToString:@"i8_quant"]) {
                for (size_t i = 0; i < (size_t)sz; i++) {
                    int8_t sv = (int8_t)(((int)((next_buf_u32() >> 16) & 0x7Fu)) - 64);
                    std::memcpy(ptr + i, &sv, 1);
                }
            } else if ([init_kind isEqualToString:@"i8_array"]) {
                id raw_vals = nonnull_json(bs[@"values"]);
                if (![raw_vals isKindOfClass:[NSArray class]]) fail(@"i8_array requires values array");
                NSArray* vals = (NSArray*)raw_vals;
                size_t lim = std::min((size_t)vals.count, (size_t)sz);
                for (size_t i = 0; i < (size_t)vals.count; i++) {
                    double dv = 0.0;
                    if (!nonnull_json(vals[i]) || !json_double(vals[i], 0.0, dv) ||
                        std::floor(dv) != dv || dv < -128.0 || dv > 127.0)
                        fail(@"i8_array values must be integers in [-128, 127]");
                    if (i < lim) {
                        int8_t sv = (int8_t)dv;
                        std::memcpy(ptr + i, &sv, 1);
                    }
                }
            } else if ([init_kind isEqualToString:@"hex_bytes"]) {
                id raw_hex = nonnull_json(bs[@"hex"]) ?: @"";
                if (![raw_hex isKindOfClass:[NSString class]]) fail(@"hex_bytes hex must be a string");
                NSString* hex_s = (NSString*)raw_hex;
                if (hex_s.length % 2 || hex_s.length / 2 > sz ||
                    [hex_s rangeOfCharacterFromSet:[[NSCharacterSet characterSetWithCharactersInString:
                        @"0123456789abcdefABCDEF"] invertedSet]].location != NSNotFound)
                    fail(@"hex_bytes must contain complete hexadecimal bytes within buffer size");
                size_t nhex = [hex_s length] / 2;
                size_t lim = std::min(nhex, (size_t)sz);
                const char* cstr = [hex_s UTF8String];
                for (size_t i = 0; i < lim; i++) {
                    char byte_str[3] = {cstr[2 * i], cstr[2 * i + 1], '\0'};
                    ptr[i] = (uint8_t)std::strtoul(byte_str, nullptr, 16);
                }
            } else if ([init_kind isEqualToString:@"scalar_u32"]) {
                if (sz < 4) fail(@"scalar_u32 requires four bytes");
                uint32_t v = 0;
                if (!u32_number(nonnull_json(bs[@"value"]) ?: @0, v))
                    fail(@"scalar_u32 value must be an unsigned 32-bit integer");
                std::memcpy(ptr, &v, sizeof(uint32_t));
            } else if ([init_kind isEqualToString:@"scalar_f32"]) {
                if (sz < 4) fail(@"scalar_f32 requires four bytes");
                double dv = 0.0;
                if (!json_double(bs[@"value"], 0.0, dv)) fail(@"scalar_f32 value must be a number");
                float v = (float)dv;
                std::memcpy(ptr, &v, sizeof(float));
            } else if ([init_kind isEqualToString:@"u32_array"]) {
                id raw_vals = nonnull_json(bs[@"values"]) ?: @[];
                if (![raw_vals isKindOfClass:[NSArray class]]) fail(@"u32_array values must be an array");
                NSArray* vals = (NSArray*)raw_vals;
                size_t lim = std::min((size_t)vals.count, (size_t)sz / sizeof(uint32_t));
                for (size_t i = 0; i < (size_t)vals.count; i++) {
                    uint32_t v = 0;
                    if (!u32_number(vals[i], v)) fail(@"u32_array values must be unsigned 32-bit integers");
                    if (i < lim) store_u32_unaligned(i, v);
                }
            } else if ([init_kind isEqualToString:@"f32_array"]) {
                id raw_vals = nonnull_json(bs[@"values"]) ?: @[];
                if (![raw_vals isKindOfClass:[NSArray class]]) fail(@"f32_array values must be an array");
                NSArray* vals = (NSArray*)raw_vals;
                size_t lim = std::min((size_t)vals.count, (size_t)sz / sizeof(float));
                for (size_t i = 0; i < (size_t)vals.count; i++) {
                    double dv = 0.0;
                    if (!nonnull_json(vals[i]) || !json_double(vals[i], 0.0, dv))
                        fail(@"f32_array values must be numbers");
                    if (i < lim) store_f32_unaligned(i, (float)dv);
                }
            } else if ([init_kind isEqual:@"poison"]) {
                std::memset(ptr, 0xA5, (size_t)sz);
            } else if (![init_kind isEqual:@"zeros"]) {
                fail(@"unsupported buffer initializer");
            }
            state.initial.assign(ptr, ptr + state.extent);
        }

        auto restore = [&]() {
            for (auto& b : buffers) {
                uint8_t* base = (uint8_t*)b.buffer.contents;
                if (!b.initial.empty())
                    std::memcpy(base + b.pre_guard, b.initial.data(), b.initial.size());
                std::memset(base, GUARD_VALUE, b.pre_guard);
                std::memset(base + b.pre_guard + b.extent, GUARD_VALUE,
                    b.buffer.length - b.pre_guard - b.extent);
            }
        };
        auto corrupt_guard_bytes = [&]() -> size_t {
            size_t count = 0;
            for (const auto& b : buffers) {
                const uint8_t* base = (const uint8_t*)b.buffer.contents;
                for (NSUInteger i = 0; i < b.pre_guard; ++i) count += base[i] != GUARD_VALUE;
                for (NSUInteger i = b.pre_guard + b.extent; i < b.buffer.length; ++i)
                    count += base[i] != GUARD_VALUE;
            }
            return count;
        };
        auto mutated_input_bytes = [&]() -> size_t {
            size_t count = 0;
            for (const auto& b : buffers) {
                if (b.writable || b.initial.empty()) continue;
                const uint8_t* current = (const uint8_t*)b.buffer.contents + b.pre_guard;
                if (std::memcmp(current, b.initial.data(), b.initial.size()) == 0) continue;
                for (size_t i = 0; i < b.initial.size(); ++i)
                    count += current[i] != b.initial[i];
            }
            return count;
        };

        // Reflection returned above: no queue, buffers, or command submission in reflect mode.
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) fail(@"Metal command queue allocation failed");
        struct Execution {
            bool ok = false;
            double gpu_us = 0;
            NSString* error = nil;
        };
        auto execute = [&](CandidatePlan& pl, NSUInteger count,
                           id<MTLCounterSampleBuffer> counter_buffer, bool stage_sampling) -> Execution {
            @autoreleasepool {
            @try {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!cb) return {false, 0, @"command buffer allocation failed"};
                NSUInteger sample = 0;
                bool has_work = false;
                for (NSUInteger r = 0; r < count; ++r) {
                    for (const auto& step : pl.steps) {
                        if (!step.grid_tgs.width || !step.grid_tgs.height || !step.grid_tgs.depth) {
                            if (counter_buffer) return {false, 0, @"zero-sized dispatch has no counter samples"};
                            continue;
                        }
                        has_work = true;
                        id<MTLComputeCommandEncoder> enc;
                        if (counter_buffer && stage_sampling) {
                            MTLComputePassDescriptor* desc = [MTLComputePassDescriptor computePassDescriptor];
                            desc.sampleBufferAttachments[0].sampleBuffer = counter_buffer;
                            desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = sample;
                            desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = sample + 1;
                            enc = [cb computeCommandEncoderWithDescriptor:desc];
                        } else {
                            enc = [cb computeCommandEncoder];
                        }
                        if (!enc) return {false, 0, @"compute encoder allocation failed"};
                        [enc setComputePipelineState:step.pso];
                        for (const auto& binding : step.bindings)
                            [enc setBuffer:buffers[binding.second].buffer offset:buffers[binding.second].pre_guard atIndex:binding.first];
                        if (step.dyn_tg_bytes)
                            [enc setThreadgroupMemoryLength:step.dyn_tg_bytes atIndex:0];
                        if (counter_buffer && !stage_sampling)
                            [enc sampleCountersInBuffer:counter_buffer atSampleIndex:sample withBarrier:YES];
                        [enc dispatchThreadgroups:step.grid_tgs threadsPerThreadgroup:step.tg_threads];
                        if (counter_buffer && !stage_sampling)
                            [enc sampleCountersInBuffer:counter_buffer atSampleIndex:sample + 1 withBarrier:YES];
                        [enc endEncoding];
                        sample += 2;
                    }
                }
                [cb commit];
                [cb waitUntilCompleted];
                size_t mutated = mutated_input_bytes();
                if (mutated) {
                    pl.input_mutated_bytes += mutated;
                    pl.parity_ok = false;
                    pl.timing_failed = true;
                    pl.error_msg = pl.timing_error = @"declared read-only input was modified by GPU execution";
                    return {false, 0, pl.error_msg};
                }
                if (cb.status != MTLCommandBufferStatusCompleted || cb.error)
                    return {false, 0, cb.error.localizedDescription ?: @"GPU command buffer did not complete"};
                double us = has_work ? (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / count : 0;
                // Counter collection and correctness do not require a timestamp, but timing does.
                return {true, us, nil};
            } @catch (NSException* ex) {
                return {false, 0, ex.reason ?: @"Metal command encoding exception"};
            }
            }
        };
        auto record_failure = [&](CandidatePlan& pl, NSString* error) {
            pl.timing_failed = true;
            pl.timing_error = error;
            pl.error_msg = error;
            pl.samples_us.clear();
        };
        auto record_mismatch = [&](CandidatePlan& pl, const CheckTarget& ct, size_t index,
                                   const uint8_t* cur, const uint8_t* ref, NSString* kind, double difference) {
            ++pl.mismatch_count;
            if (index < pl.thread_exec_width) ++pl.sg0_mismatches;
            else ++pl.sg_later_mismatches;
            if (pl.first_mismatches.count < 4) {
                NSMutableDictionary* entry = [@{
                    @"flat_idx": @(index), @"cand_val": output_value(cur, ct.type, ct.dtype_name),
                    @"ref_val": ref ? output_value(ref, ct.type, ct.dtype_name) : (id)[NSNull null],
                    @"abs_diff": std::isfinite(difference) ? (id)@(difference) : (id)[NSNull null],
                    @"kind": kind
                } mutableCopy];
                if (NSString* c_nf = nonfinite_tag(cur, ct.type, ct.dtype_name)) entry[@"cand_nonfinite"] = c_nf;
                if (ref) {
                    if (NSString* r_nf = nonfinite_tag(ref, ct.type, ct.dtype_name)) entry[@"ref_nonfinite"] = r_nf;
                }
                if (nonnull_json(req[@"checks"]) != nil) entry[@"buffer_index"] = @(ct.binding_slot);
                [pl.first_mismatches addObject:entry];
            }
        };
        auto equal_value = [&](const CheckTarget& ct, const uint8_t* a, const uint8_t* b, double& difference) {
            if (!ct.type.floating) {
                // No float conversion, including u64 values beyond the exact double range.
                difference = 0;
                return std::memcmp(a, b, ct.type.bytes) == 0;
            }
            double av = float_value(a, ct.dtype_name), bv = float_value(b, ct.dtype_name);
            if (!std::isfinite(av) || !std::isfinite(bv)) {
                if (!allow_nonfinite) {
                    difference = std::abs(av - bv);
                    return false;
                }
                if (std::isnan(av) && std::isnan(bv)) {
                    difference = 0.0;
                    return !bit_exact || std::memcmp(a, b, ct.type.bytes) == 0;
                }
                if (std::isinf(av) && std::isinf(bv) && std::signbit(av) == std::signbit(bv)) {
                    difference = 0.0;
                    return true;
                }
                difference = INFINITY;
                return false;
            }
            difference = std::abs(av - bv);
            if (bit_exact && std::memcmp(a, b, ct.type.bytes) != 0) return false;
            return difference <= ct.atol + ct.rtol * std::abs(bv);
        };
        auto compare_target = [&](CandidatePlan& pl, const CheckTarget& ct, const uint8_t* data,
                                  const std::vector<uint8_t>& expected, NSString* kind, bool count_nonfinite) {
            bool matches = true;
            for (size_t i = 0; i < ct.elements; ++i) {
                const uint8_t* cur = data + i * ct.type.bytes;
                const uint8_t* ref = expected.data() + i * ct.type.bytes;
                double difference;
                bool equal = equal_value(ct, cur, ref, difference);
                if (ct.type.floating) {
                    if (count_nonfinite && !equal && !std::isfinite(float_value(cur, ct.dtype_name))) ++pl.nan_count;
                    if (std::isfinite(difference)) {
                        pl.max_abs_diff = std::max(pl.max_abs_diff, difference);
                        double denominator = std::abs(float_value(ref, ct.dtype_name));
                        double relative = denominator ? difference / denominator : (difference ? INFINITY : 0);
                        pl.max_rel_diff = std::max(pl.max_rel_diff, relative);
                    } else if (!equal) {
                        pl.max_abs_diff = INFINITY;
                        pl.max_rel_diff = INFINITY;
                    }
                }
                if (!equal) {
                    matches = false;
                    pl.parity_ok = false;
                    record_mismatch(pl, ct, i, cur, ref, kind, difference);
                }
            }
            return matches;
        };
        auto compare_live_outputs = [&](CandidatePlan& pl, const std::vector<std::vector<uint8_t>>& expected,
                                        NSString* kind) {
            bool matches = true;
            for (size_t ti = 0; ti < check_targets.size(); ++ti) {
                const CheckTarget& ct = check_targets[ti];
                const BufferState& out_b = buffers[ct.buffer_ordinal];
                const uint8_t* data = (const uint8_t*)out_b.buffer.contents + out_b.pre_guard;
                if (!compare_target(pl, ct, data, expected[ti], kind, true)) matches = false;
            }
            return matches;
        };

        std::vector<std::vector<uint8_t>> references;
        bool reference_ok = !checking;
        // A failed reference invalidates every comparison. Rows that have not failed on
        // their own get an explicit failure state instead of ok:true with no explanation.
        auto record_reference_failure = [&](size_t ref) {
            reference_ok = false;
            NSString* reason = [NSString stringWithFormat:@"reference failed: %@",
                plans[ref].timing_error ?: plans[ref].error_msg ?: @"unknown error"];
            for (size_t oi = 0; oi < plans.size(); ++oi) {
                CandidatePlan& other = plans[oi];
                other.parity_ok = false;
                other.samples_us.clear();
                if (oi == ref || !other.valid || other.timing_failed || other.error_msg) continue;
                other.timing_failed = true;
                other.timing_error = reason;
                other.error_msg = reason;
            }
        };
        if (checking) {
            std::vector<size_t> order{(size_t)ref_idx};
            for (size_t ci = 0; ci < plans.size(); ++ci) if (ci != ref_idx) order.push_back(ci);
            for (size_t ci : order) {
                CandidatePlan& pl = plans[ci];
                if (!pl.valid) continue;
                std::vector<std::vector<uint8_t>> first(check_targets.size());
                std::vector<std::vector<uint8_t>> nan_seen(check_targets.size());
                for (size_t ti = 0; ti < check_targets.size(); ++ti)
                    nan_seen[ti].assign((size_t)check_targets[ti].elements, 0);
                bool passes_ok = true;
                // First execute the declared initializer used by timing, then
                // independently require both poison passes to reproduce it.
                for (int pass = 0; pass < 3; ++pass) {
                    restore();
                    if (pass) {
                        for (const auto& ct : check_targets) {
                            BufferState& out = buffers[ct.buffer_ordinal];
                            uint8_t* data = (uint8_t*)out.buffer.contents + out.pre_guard;
                            std::memset(data, pass == 1 ? 0xA5 : 0x5A, out.extent);
                        }
                    }
                    Execution ex = execute(pl, 1, nil, false);
                    if (!ex.ok) {
                        record_failure(pl, ex.error);
                        passes_ok = false;
                        break;
                    }
                    size_t damaged = corrupt_guard_bytes();
                    if (damaged) {
                        pl.oob_write_count += damaged;
                        pl.error_msg = @"guard corruption during correctness check";
                        passes_ok = false;
                    }
                    if (!pass) {
                        pl.total_checked_elems = (size_t)total_requested_check_elems;
                        for (size_t ti = 0; ti < check_targets.size(); ++ti) {
                            const CheckTarget& ct = check_targets[ti];
                            const BufferState& out = buffers[ct.buffer_ordinal];
                            const uint8_t* data = (const uint8_t*)out.buffer.contents + out.pre_guard;
                            first[ti].assign(data, data + out.extent);
                            if (ct.type.floating) {
                                for (size_t i = 0; i < ct.elements; ++i) {
                                    if (!std::isfinite(float_value(data + i * ct.type.bytes, ct.dtype_name))) {
                                        if (!nan_seen[ti][i]) {
                                            nan_seen[ti][i] = 1;
                                            ++pl.nan_count;
                                        }
                                        if (!allow_nonfinite) passes_ok = false;
                                    }
                                }
                            }
                        }
                    } else {
                        pl.total_checked_elems = (size_t)total_requested_check_elems;
                        for (size_t ti = 0; ti < check_targets.size(); ++ti) {
                            const CheckTarget& ct = check_targets[ti];
                            const BufferState& out = buffers[ct.buffer_ordinal];
                            const uint8_t* data = (const uint8_t*)out.buffer.contents + out.pre_guard;
                            for (size_t i = 0; i < ct.elements; ++i) {
                                const uint8_t* a = first[ti].data() + i * ct.type.bytes;
                                const uint8_t* b = data + i * ct.type.bytes;
                                double va = ct.type.floating ? float_value(a, ct.dtype_name) : 0.0;
                                double vb = ct.type.floating ? float_value(b, ct.dtype_name) : 0.0;
                                double difference = ct.type.floating ? std::abs(va - vb) : 0.0;
                                // Coverage must not be weakened by numerical parity tolerances or NaN payload bits:
                                // a deterministic kernel on identical restored inputs must never leak output poison bytes.
                                bool same_poison_pass = std::memcmp(a, b, ct.type.bytes) == 0;
                                if (!same_poison_pass) {
                                    ++pl.unwritten_poison_count;
                                    record_mismatch(pl, ct, i, b, a, @"unwritten_or_initial_value_dependent", difference);
                                    passes_ok = false;
                                }
                                if (ct.type.floating && (!std::isfinite(va) || !std::isfinite(vb))) {
                                    if (!nan_seen[ti][i]) {
                                        nan_seen[ti][i] = 1;
                                        ++pl.nan_count;
                                    }
                                    if (!allow_nonfinite) passes_ok = false;
                                }
                            }
                        }
                    }
                }
                if (ci == ref_idx) {
                    reference_ok = passes_ok;
                    if (reference_ok) references = std::move(first);
                    else if (!pl.error_msg) pl.error_msg = @"reference output is unwritten, initial-value-dependent, or nonfinite";
                    pl.parity_ok = reference_ok;
                    continue;
                }
                if (!passes_ok || !reference_ok) {
                    if (!pl.error_msg) pl.error_msg = reference_ok ? @"output coverage check failed" : @"reference correctness failed";
                    continue;
                }
                pl.parity_ok = true;
                for (size_t ti = 0; ti < check_targets.size(); ++ti)
                    compare_target(pl, check_targets[ti], first[ti].data(), references[ti], @"value_mismatch", false);
            }
            if (repeats > 1 && !reset_repetitions) {
                // An idempotence attestation is not proof: inspect every prefix,
                // since an alternating output can match again at the final repeat.
                // Keep these CPU checks outside the timed command buffer.
                for (size_t ci : order) {
                    CandidatePlan& pl = plans[ci];
                    if (!reference_ok || !pl.parity_ok) continue;
                    restore();
                    for (NSUInteger r = 0; r < repeats; ++r) {
                        Execution ex = execute(pl, 1, nil, false);
                        size_t damaged = corrupt_guard_bytes();
                        if (damaged) {
                            pl.oob_write_count += damaged;
                            ex = {false, 0, @"guard corruption during repetition correctness check"};
                        }
                        if (ex.ok && !compare_live_outputs(pl, references, @"repetition_value_mismatch"))
                            ex = {false, 0, @"output changed during repetition correctness check"};
                        if (!ex.ok) {
                            pl.parity_ok = false;
                            record_failure(pl, ex.error);
                            if (ci == ref_idx) record_reference_failure(ci);
                            break;
                        }
                    }
                }
            }
        }

        bool skip_timing = [mode isEqual:@"parity_only"] || [mode isEqual:@"counters"];
        NSMutableArray* ordered_samples = [NSMutableArray array];
        auto sample_plan = [&](size_t ci, NSUInteger round, NSUInteger position, NSString* phase) {
            CandidatePlan& pl = plans[ci];
            Execution ex;
            if (!pl.valid || pl.timing_failed || (checking && (!reference_ok || !pl.parity_ok || total_requested_check_elems == 0))) {
                ex.error = pl.timing_error ?: pl.error_msg ?: (checking && total_requested_check_elems == 0
                    ? @"empty correctness extent is diagnostic only" : @"candidate is not eligible for timing");
            } else {
                restore();
                if (reset_repetitions) {
                    ex.ok = true;
                    for (NSUInteger r = 0; r < repeats; ++r) {
                        restore();
                        Execution part = execute(pl, 1, nil, false);
                        if (!part.ok || !std::isfinite(part.gpu_us) || part.gpu_us <= 0) {
                            ex = {false, 0, part.error ?: @"invalid GPU timestamp"};
                            break;
                        }
                        size_t damaged = corrupt_guard_bytes();
                        if (damaged) {
                            pl.oob_write_count += damaged;
                            pl.parity_ok = false;
                            ex = {false, 0, @"guard corruption during timing"};
                            break;
                        }
                        if (checking && !compare_live_outputs(pl, references, @"timed_value_mismatch")) {
                            pl.parity_ok = false;
                            ex = {false, 0, @"output mismatch during timing"};
                            break;
                        }
                        ex.gpu_us += part.gpu_us / repeats;
                    }
                } else {
                    ex = execute(pl, repeats, nil, false);
                    size_t damaged = corrupt_guard_bytes();
                    if (damaged) {
                        pl.oob_write_count += damaged;
                        pl.parity_ok = false;
                        ex = {false, 0, @"guard corruption during timing"};
                    }
                    if (ex.ok && checking && !compare_live_outputs(pl, references, @"timed_value_mismatch")) {
                        pl.parity_ok = false;
                        ex = {false, 0, @"output mismatch during timing"};
                    }
                }
                if (ex.ok && (!std::isfinite(ex.gpu_us) || ex.gpu_us <= 0))
                    ex = {false, 0, @"invalid GPU timestamp"};
                if (!ex.ok) {
                    record_failure(pl, ex.error);
                    if (checking && ci == ref_idx) record_reference_failure(ci);
                }
            }
            [ordered_samples addObject:@{
                @"round": @(round), @"position": @(position), @"candidate_index": @(ci),
                @"gpu_us": ex.ok ? (id)@(ex.gpu_us) : (id)[NSNull null],
                @"ok": @(ex.ok), @"error": ex.error ?: (id)[NSNull null], @"phase": phase
            }];
            if (ex.ok && [phase isEqual:@"measurement"]) pl.samples_us.push_back(ex.gpu_us);
        };
        if (!skip_timing) {
            const size_t nplans = plans.size();
            for (NSUInteger w = 0; w < warmup; ++w)
                for (size_t p = 0; p < nplans; ++p)
                    sample_plan((w + p) % nplans, w, p, @"warmup");
            if (abba_rounds) {
                for (NSUInteger r = 0; r < abba_rounds; ++r) {
                    for (size_t p = 0; p < nplans; ++p)
                        sample_plan((r + p) % nplans, r, p, @"measurement");
                    for (size_t p = 0; p < nplans; ++p)
                        sample_plan((r + nplans - 1 - p) % nplans, r, nplans + p, @"measurement");
                }
            } else {
                for (NSUInteger r = 0; r < rounds; ++r) {
                    size_t rot = nplans ? (r / 2) % nplans : 0;
                    for (size_t p = 0; p < nplans; ++p) {
                        size_t idx = (r % 2) ? (rot + nplans - 1 - p) % nplans : (rot + p) % nplans;
                        sample_plan(idx, r, p, @"measurement");
                    }
                }
            }
        }
        dev_info[@"thermal_state_after"] = thermal_state();

        // Diagnostic submissions are isolated after all acceptance timestamp samples.
        bool counters_requested = diagnostic_counters || [mode isEqual:@"counters"];
        NSMutableArray* counter_results = [NSMutableArray array];
        bool counters_available = false;
        NSString* counter_reason = counters_requested ? @"no supported counter set available" : @"not requested";
        if (counters_requested) {
            bool dispatch_sampling = [device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
            bool stage_sampling = [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
            if (!dispatch_sampling && !stage_sampling) counter_reason = @"device supports neither dispatch nor stage boundary sampling";
            else for (id<MTLCounterSet> set in device.counterSets) {
                if (counter_set_filter && ![set.name isEqual:counter_set_filter]) continue;
                bool timestamp = [set.name isEqual:MTLCommonCounterSetTimestamp];
                bool statistic = [set.name isEqual:MTLCommonCounterSetStatistic];
                if (!timestamp && !statistic) {
                    [counter_results addObject:@{@"set": set.name, @"available": @NO,
                        @"values": [NSNull null], @"reason": @"counter set has no supported decoder"}];
                    continue;
                }
                for (size_t ci = 0; ci < plans.size(); ++ci) {
                    CandidatePlan& pl = plans[ci];
                    NSMutableDictionary* row = [@{@"set": set.name, @"candidate_index": @(ci),
                        @"available": @NO, @"values": [NSNull null],
                        @"scope": @"separate diagnostic dispatch; not an acceptance timing or CPU PMU measurement",
                        @"sampling_point": dispatch_sampling ? @"dispatch_boundary" : @"stage_boundary"} mutableCopy];
                    if (!pl.valid || pl.timing_failed || (checking && (!reference_ok || !pl.parity_ok))) {
                        row[@"reason"] = @"candidate failed validation, correctness, or timing";
                        [counter_results addObject:row]; continue;
                    }
                    @try {
                    MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
                    desc.counterSet = set;
                    desc.storageMode = MTLStorageModeShared;
                    desc.sampleCount = pl.steps.size() * 2;
                    NSError* error = nil;
                    id<MTLCounterSampleBuffer> samples = [device newCounterSampleBufferWithDescriptor:desc error:&error];
                    if (!samples) {
                        row[@"reason"] = error.localizedDescription ?: @"counter sample buffer allocation failed";
                        [counter_results addObject:row]; continue;
                    }
                    restore();
                    Execution ex = execute(pl, 1, samples, !dispatch_sampling);
                    if (!ex.ok || corrupt_guard_bytes()) {
                        row[@"reason"] = ex.error ?: @"diagnostic dispatch corrupted guards";
                        [counter_results addObject:row]; continue;
                    }
                    NSData* data = [samples resolveCounterRange:NSMakeRange(0, desc.sampleCount)];
                    NSUInteger stride = timestamp ? sizeof(MTLCounterResultTimestamp) : sizeof(MTLCounterResultStatistic);
                    if (!data || data.length != desc.sampleCount * stride) {
                        row[@"reason"] = @"counter resolve returned missing or malformed samples";
                        [counter_results addObject:row]; continue;
                    }
                    NSArray* names = timestamp ? @[MTLCommonCounterTimestamp] : @[
                        MTLCommonCounterTessellationInputPatches, MTLCommonCounterVertexInvocations,
                        MTLCommonCounterPostTessellationVertexInvocations, MTLCommonCounterClipperInvocations,
                        MTLCommonCounterClipperPrimitivesOut, MTLCommonCounterFragmentInvocations,
                        MTLCommonCounterFragmentsPassed, MTLCommonCounterComputeKernelInvocations];
                    NSMutableSet* exposed = [NSMutableSet set];
                    for (id<MTLCounter> counter in set.counters) [exposed addObject:counter.name];
                    NSMutableArray* values = [NSMutableArray array];
                    bool any = false;
                    for (NSUInteger step = 0; step < pl.steps.size(); ++step) {
                        for (NSUInteger field = 0; field < names.count; ++field) {
                            uint64_t before, after;
                            const uint8_t* bytes = (const uint8_t*)data.bytes;
                            std::memcpy(&before, bytes + (step * 2) * stride + field * 8, 8);
                            std::memcpy(&after, bytes + (step * 2 + 1) * stride + field * 8, 8);
                            bool valid = [exposed containsObject:names[field]] && before != MTLCounterErrorValue &&
                                after != MTLCounterErrorValue && after >= before;
                            any |= valid;
                            [values addObject:@{
                                @"step": @(step), @"counter": names[field],
                                @"unit": timestamp ? @"gpu_timestamp_ticks" :
                                    (field == 0 ? @"patches" : (field == 4 ? @"primitives" :
                                    (field == 6 ? @"fragments" : @"invocations"))),
                                @"before": valid ? (id)@(before) : (id)[NSNull null],
                                @"after": valid ? (id)@(after) : (id)[NSNull null],
                                @"value": valid ? (id)@(after - before) : (id)[NSNull null],
                                @"reason": valid ? (id)[NSNull null] : @"counter absent, invalid, or nonmonotonic"
                            }];
                        }
                    }
                    row[@"values"] = values;
                    row[@"available"] = @(any);
                    row[@"reason"] = any ? (id)[NSNull null] : @"no valid resolved counters";
                    counters_available |= any;
                    [counter_results addObject:row];
                    } @catch (NSException* exception) {
                        row[@"reason"] = exception.reason ?: @"counter collection exception";
                        [counter_results addObject:row];
                    }
                }
            }
        }
        NSMutableArray* cand_results = [NSMutableArray arrayWithCapacity:plans.size()];
        bool all_built = true;
        bool all_execution_ok = true;
        bool all_correct = checking && reference_ok;
        for (const auto& pl : plans) {
            all_built &= pl.valid;
            all_execution_ok &= !pl.timing_failed;
            all_correct &= pl.parity_ok;
            NSMutableArray* samples = [NSMutableArray arrayWithCapacity:pl.samples_us.size()];
            for (double us : pl.samples_us) [samples addObject:@(us)];
            bool timing_ok = pl.valid && !pl.timing_failed && !pl.samples_us.empty();
            [cand_results addObject:@{
                @"label": pl.label, @"ok": @(pl.valid && !pl.timing_failed),
                @"error": pl.error_msg ?: (id)[NSNull null],
                @"parity_ok": @(pl.parity_ok), @"correctness_checked": @(checking),
                @"timing_ok": @(timing_ok), @"timing_error": pl.timing_error ?: (id)[NSNull null],
                @"max_abs_diff": any_floating_check && std::isfinite(pl.max_abs_diff) ? (id)@(pl.max_abs_diff) : (id)[NSNull null],
                @"max_rel_diff": any_floating_check && std::isfinite(pl.max_rel_diff) ? (id)@(pl.max_rel_diff) : (id)[NSNull null],
                @"mismatch_count": @(pl.mismatch_count), @"total_checked_elems": @(pl.total_checked_elems),
                @"nan_count": @(pl.nan_count), @"unwritten_poison_count": @(pl.unwritten_poison_count),
                @"oob_write_count": @(pl.oob_write_count), @"guard_corrupted_bytes": @(pl.oob_write_count),
                @"input_mutated_bytes": @(pl.input_mutated_bytes),
                @"sg0_mismatches": @(pl.sg0_mismatches), @"sg_later_mismatches": @(pl.sg_later_mismatches),
                @"first_mismatches": pl.first_mismatches,
                @"median_gpu_us": timing_ok ? (id)@(median_of(pl.samples_us)) : (id)[NSNull null],
                @"min_gpu_us": timing_ok ? (id)@(*std::min_element(pl.samples_us.begin(), pl.samples_us.end())) : (id)[NSNull null],
                @"samples_count": @(pl.samples_us.size()), @"samples_us": samples,
                @"pso_max_threads_per_tg": @(pl.min_max_threads),
                @"pso_thread_execution_width": @(pl.thread_exec_width),
                @"pso_static_tg_bytes": @(pl.total_static_tg), @"evidence": pl.evidence
            }];
        }
        emit_json_and_exit(@{
            @"ok": @(all_built && reference_ok && all_execution_ok), @"mode": mode, @"device": dev_info,
            @"allocated_bytes": @(total_alloc_bytes), @"repeats_per_cb": @(repeats),
            @"reset_semantics": reset_repetitions ? @"before_each_repetition" : @"before_each_sample",
            @"idempotent_attested": @(idempotent), @"correctness_eligible": @(all_correct),
            @"guard_bytes": @(GUARD_BYTES), @"poison_passes": checking ? @2 : @0,
            @"ordered_samples": ordered_samples, @"results": cand_results,
            @"evidence": @{@"source": src, @"buffers": buf_specs,
                @"compile_options": @{@"fast_math": @(fast_math_val),
                    @"language_version": @(comp_opts.languageVersion),
                    @"metal_std": requested_std_name ?: (id)[NSNull null],
                    @"defines": applied_defines},
                @"check_dtype": check_dtype, @"check_elements": checking ? (id)@(total_requested_check_elems) : (id)[NSNull null],
                @"check_buffer_index": req[@"check_buffer_index"] ?: (id)[NSNull null],
                @"checks": req[@"checks"] ?: (id)[NSNull null],
                @"allow_nonfinite": @(allow_nonfinite), @"bit_exact": @(bit_exact)},
            @"counters": @{@"requested": @(counters_requested), @"available": @(counters_available),
                @"sets": counter_results, @"reason": counters_available ? (id)[NSNull null] : counter_reason}
        }, 0);
    }
    return 0;
}
