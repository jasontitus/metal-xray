// Metal X-Ray v0.2 Native Runner (`metal_runner.mm`)
// Multi-Generation Apple Silicon PSO Reflector, Poison-Canary Differential Parity Localizer,
// Counter-Set Telemetry Probe, and Symmetric Interleaved ABBA GPU Timer.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static constexpr float POISON_SENTINEL_F32 = -123.5f; // Bit-exact in f32, f16, and bf16 (7 mantissa bits)

static uint16_t f32_to_f16(float f) {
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

static void emit_json_and_exit(NSDictionary* dict, int code) {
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
    std::vector<int> buf_map;
    uint32_t dyn_tg_bytes;
};

struct MismatchSample {
    size_t flat_idx;
    float cand_val;
    float ref_val;
    double abs_diff;
    NSString* kind;
};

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
    size_t sg0_mismatches = 0;
    size_t sg_later_mismatches = 0;
    size_t total_checked_elems = 0;
    std::vector<MismatchSample> first_mismatches;
    std::vector<double> samples_us;
};

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        std::string input_str = ss.str();
        if (input_str.empty()) {
            std::cerr << "{\"ok\": false, \"error\": \"empty stdin JSON\"}\n";
            return 1;
        }

        NSData* json_data = [NSData dataWithBytes:input_str.data() length:input_str.size()];
        NSError* json_err = nil;
        NSDictionary* req = [NSJSONSerialization JSONObjectWithData:json_data options:0 error:&json_err];
        if (!req || json_err) {
            std::cerr << "{\"ok\": false, \"error\": \"invalid JSON input\"}\n";
            return 1;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            emit_json_and_exit(@{@"ok": @NO, @"error": @"no Metal device available"}, 0);
        }

        NSString* mode = req[@"mode"] ?: @"sweep";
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

        if ([mode isEqualToString:@"device_info"]) {
            emit_json_and_exit(@{@"ok": @YES, @"device": dev_info}, 0);
        }

        MTLCompileOptions* comp_opts = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        comp_opts.fastMathEnabled = [req[@"fast_math"] ?: @YES boolValue];
#pragma clang diagnostic pop

        NSString* src = req[@"source"] ?: @"";
        id<MTLLibrary> default_lib = nil;
        if (src.length > 0) {
            NSError* lib_err = nil;
            default_lib = [device newLibraryWithSource:src options:comp_opts error:&lib_err];
            if (!default_lib) {
                emit_json_and_exit(@{
                    @"ok": @NO,
                    @"device": dev_info,
                    @"compile_error": lib_err ? lib_err.localizedDescription : @"unknown Metal compile error"
                }, 0);
            }
        }

        NSMutableDictionary<NSString*, id<MTLLibrary>>* lib_cache = [NSMutableDictionary dictionary];
        NSArray* candidates = req[@"candidates"] ?: @[];
        std::vector<CandidatePlan> plans(candidates.count);
        NSArray* buf_specs = req[@"buffers"] ?: @[];

        for (NSUInteger ci = 0; ci < candidates.count; ci++) {
            NSDictionary* cand = candidates[ci];
            CandidatePlan& plan = plans[ci];
            plan.label = cand[@"label"] ?: [NSString stringWithFormat:@"cand_%lu", (unsigned long)ci];

            id<MTLLibrary> cand_default_lib = default_lib;
            NSString* cand_src = cand[@"source"];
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

            NSArray* steps = cand[@"steps"] ?: @[cand];
            bool ok = true;

            for (NSDictionary* st in steps) {
                id<MTLLibrary> lib = cand_default_lib;
                NSString* step_src = st[@"source"];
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
                NSString* fn_name = st[@"function_name"] ?: req[@"function_name"] ?: @"kernel_main";
                MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
                NSArray* consts = st[@"constants"] ?: @[];
                for (NSDictionary* c in consts) {
                    NSUInteger cidx = [c[@"index"] unsignedIntegerValue];
                    NSString* ctype = c[@"type"] ?: @"uint";
                    if ([ctype isEqualToString:@"bool"]) {
                        bool bv = [c[@"value"] boolValue];
                        [fcv setConstantValue:&bv type:MTLDataTypeBool atIndex:cidx];
                    } else if ([ctype isEqualToString:@"int"]) {
                        int32_t iv = [c[@"value"] intValue];
                        [fcv setConstantValue:&iv type:MTLDataTypeInt atIndex:cidx];
                    } else if ([ctype isEqualToString:@"float"]) {
                        float fv = [c[@"value"] floatValue];
                        [fcv setConstantValue:&fv type:MTLDataTypeFloat atIndex:cidx];
                    } else {
                        uint32_t uv = [c[@"value"] unsignedIntValue];
                        [fcv setConstantValue:&uv type:MTLDataTypeUInt atIndex:cidx];
                    }
                }

                // Check unspecialized function first to auto-populate any unset `[[function_constant]]` defaults!
                id<MTLFunction> base_fn = [lib newFunctionWithName:fn_name];
                bool needs_fcv = (consts.count > 0) || (base_fn && base_fn.functionConstantsDictionary.count > 0);
                if (base_fn && base_fn.functionConstantsDictionary.count > 0 && consts.count == 0) {
                    for (NSString* key in base_fn.functionConstantsDictionary) {
                        MTLFunctionConstant* fc = base_fn.functionConstantsDictionary[key];
                        uint32_t def_u = 1u;
                        bool def_b = false;
                        float def_f = 1.0f;
                        if (fc.type == MTLDataTypeBool) [fcv setConstantValue:&def_b type:MTLDataTypeBool atIndex:fc.index];
                        else if (fc.type == MTLDataTypeFloat) [fcv setConstantValue:&def_f type:MTLDataTypeFloat atIndex:fc.index];
                        else if (fc.type == MTLDataTypeInt) [fcv setConstantValue:(int32_t*)&def_u type:MTLDataTypeInt atIndex:fc.index];
                        else [fcv setConstantValue:&def_u type:MTLDataTypeUInt atIndex:fc.index];
                    }
                }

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
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&pso_err];
                if (!pso) {
                    plan.error_msg = pso_err ? pso_err.localizedDescription : @"PSO creation failed";
                    ok = false;
                    break;
                }

                plan.min_max_threads = std::min(plan.min_max_threads, pso.maxTotalThreadsPerThreadgroup);
                plan.thread_exec_width = pso.threadExecutionWidth;
                plan.total_static_tg += pso.staticThreadgroupMemoryLength;

                NSArray* g_arr = st[@"grid"] ?: @[@(1), @(1), @(1)];
                NSArray* t_arr = st[@"threads"] ?: @[@(32), @(1), @(1)];
                NSUInteger tx = std::max<NSUInteger>(1, [t_arr[0] unsignedIntegerValue]);
                NSUInteger ty = (t_arr.count > 1) ? std::max<NSUInteger>(1, [t_arr[1] unsignedIntegerValue]) : 1;
                NSUInteger tz = (t_arr.count > 2) ? std::max<NSUInteger>(1, [t_arr[2] unsignedIntegerValue]) : 1;

                if (![mode isEqualToString:@"reflect"] && (tx * ty * tz > pso.maxTotalThreadsPerThreadgroup)) {
                    plan.error_msg = [NSString stringWithFormat:@"threads %lu exceeds PSO maxTotalThreadsPerThreadgroup %lu",
                                      (unsigned long)(tx * ty * tz), (unsigned long)pso.maxTotalThreadsPerThreadgroup];
                    ok = false;
                    break;
                }

                uint32_t dyn_tg = [st[@"dynamic_tg_bytes"] ?: @(0) unsignedIntValue];
                if (pso.staticThreadgroupMemoryLength + dyn_tg > device.maxThreadgroupMemoryLength) {
                    plan.error_msg = [NSString stringWithFormat:@"threadgroup bytes %lu exceeds device limit %lu",
                                      (unsigned long)(pso.staticThreadgroupMemoryLength + dyn_tg),
                                      (unsigned long)device.maxThreadgroupMemoryLength];
                    ok = false;
                    break;
                }

                BuiltStep bs_item;
                bs_item.pso = pso;
                bs_item.grid_tgs = MTLSizeMake(
                    std::max<NSUInteger>(1, [g_arr[0] unsignedIntegerValue]),
                    (g_arr.count > 1) ? std::max<NSUInteger>(1, [g_arr[1] unsignedIntegerValue]) : 1,
                    (g_arr.count > 2) ? std::max<NSUInteger>(1, [g_arr[2] unsignedIntegerValue]) : 1
                );
                bs_item.tg_threads = MTLSizeMake(tx, ty, tz);
                bs_item.dyn_tg_bytes = dyn_tg;

                NSArray* bmap = st[@"buffer_indices"];
                if (bmap) {
                    for (NSNumber* bi in bmap) bs_item.buf_map.push_back([bi intValue]);
                } else {
                    for (NSUInteger bi = 0; bi < buf_specs.count; bi++) bs_item.buf_map.push_back((int)bi);
                }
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
                    }];
                }
            }
            emit_json_and_exit(@{@"ok": @YES, @"mode": @"reflect", @"device": dev_info, @"results": ref_res}, 0);
        }

        uint64_t hard_cap_bytes = (uint64_t)((double)rec_ws * 0.65);
        uint64_t default_cap_bytes = (uint64_t)((double)rec_ws * 0.50);
        uint64_t max_alloc_bytes = req[@"max_alloc_mb"]
            ? std::min(hard_cap_bytes, (uint64_t)[req[@"max_alloc_mb"] unsignedLongLongValue] * 1024ULL * 1024ULL)
            : default_cap_bytes;

        uint64_t total_alloc_bytes = 0;
        std::vector<id<MTLBuffer>> buffers;
        std::vector<bool> buf_writable;
        std::vector<std::vector<uint8_t>> writable_snapshots;
        buffers.reserve(buf_specs.count);
        buf_writable.reserve(buf_specs.count);
        writable_snapshots.resize(buf_specs.count);

        int check_buf_idx = req[@"check_buffer_index"] ? [req[@"check_buffer_index"] intValue] : -1;
        NSString* check_dtype = req[@"check_dtype"] ?: @"f32";
        bool poison_outputs = [req[@"poison_outputs"] ?: @NO boolValue];

        uint32_t rng_state = 1337u;
        auto next_rand = [&]() -> float {
            rng_state = rng_state * 1664525u + 1013904223u;
            return ((float)((rng_state >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
        };

        for (NSUInteger bi = 0; bi < buf_specs.count; bi++) {
            NSDictionary* bs = buf_specs[bi];
            uint64_t sz = std::max<uint64_t>(4ULL, [bs[@"size_bytes"] ?: @(4) unsignedLongLongValue]);
            total_alloc_bytes += sz;
            if (total_alloc_bytes > max_alloc_bytes) {
                emit_json_and_exit(@{
                    @"ok": @NO,
                    @"device": dev_info,
                    @"error": [NSString stringWithFormat:@"buffer allocation %llu MB exceeds safe device cap (%llu MB)",
                               total_alloc_bytes / (1024ULL * 1024ULL), max_alloc_bytes / (1024ULL * 1024ULL)]
                }, 0);
            }
            id<MTLBuffer> buf = [device newBufferWithLength:(NSUInteger)sz options:MTLResourceStorageModeShared];
            NSString* init_kind = bs[@"init"] ?: @"zeros";
            uint8_t* ptr = (uint8_t*)buf.contents;
            std::memset(ptr, 0, (size_t)sz);

            if ([init_kind isEqualToString:@"f32_rand"]) {
                float* fp = (float*)ptr;
                size_t n = (size_t)sz / sizeof(float);
                for (size_t i = 0; i < n; i++) fp[i] = 0.25f * next_rand();
            } else if ([init_kind isEqualToString:@"f16_rand"]) {
                uint16_t* hp = (uint16_t*)ptr;
                size_t n = (size_t)sz / sizeof(uint16_t);
                for (size_t i = 0; i < n; i++) hp[i] = f32_to_f16(0.25f * next_rand());
            } else if ([init_kind isEqualToString:@"bf16_rand"]) {
                uint16_t* bp = (uint16_t*)ptr;
                size_t n = (size_t)sz / sizeof(uint16_t);
                for (size_t i = 0; i < n; i++) bp[i] = f32_to_bf16(0.25f * next_rand());
            } else if ([init_kind isEqualToString:@"u8_quant"]) {
                for (size_t i = 0; i < (size_t)sz; i++) {
                    rng_state = rng_state * 1664525u + 1013904223u;
                    ptr[i] = (uint8_t)((rng_state >> 16) & 0xFF);
                }
            } else if ([init_kind isEqualToString:@"hex_bytes"]) {
                NSString* hex_s = bs[@"hex"] ?: @"";
                size_t nhex = [hex_s length] / 2;
                size_t lim = std::min(nhex, (size_t)sz);
                const char* cstr = [hex_s UTF8String];
                for (size_t i = 0; i < lim; i++) {
                    char byte_str[3] = {cstr[2 * i], cstr[2 * i + 1], '\0'};
                    ptr[i] = (uint8_t)std::strtoul(byte_str, nullptr, 16);
                }
            } else if ([init_kind isEqualToString:@"scalar_u32"]) {
                uint32_t v = [bs[@"value"] ?: @(0) unsignedIntValue];
                std::memcpy(ptr, &v, sizeof(uint32_t));
            } else if ([init_kind isEqualToString:@"scalar_f32"]) {
                float v = [bs[@"value"] ?: @(0.0) floatValue];
                std::memcpy(ptr, &v, sizeof(float));
            } else if ([init_kind isEqualToString:@"u32_array"]) {
                NSArray* vals = bs[@"values"] ?: @[];
                uint32_t* up = (uint32_t*)ptr;
                size_t lim = std::min((size_t)vals.count, (size_t)sz / sizeof(uint32_t));
                for (size_t i = 0; i < lim; i++) up[i] = [vals[i] unsignedIntValue];
            } else if ([init_kind isEqualToString:@"f32_array"]) {
                NSArray* vals = bs[@"values"] ?: @[];
                float* fp = (float*)ptr;
                size_t lim = std::min((size_t)vals.count, (size_t)sz / sizeof(float));
                for (size_t i = 0; i < lim; i++) fp[i] = [vals[i] floatValue];
            } else if ([init_kind isEqualToString:@"poison"] || (poison_outputs && (int)bi == check_buf_idx)) {
                if ([check_dtype isEqualToString:@"f16"]) {
                    uint16_t pv = f32_to_f16(POISON_SENTINEL_F32);
                    uint16_t* hp = (uint16_t*)ptr;
                    for (size_t i = 0; i < (size_t)sz / 2; i++) hp[i] = pv;
                } else if ([check_dtype isEqualToString:@"bf16"]) {
                    uint16_t pv = f32_to_bf16(POISON_SENTINEL_F32);
                    uint16_t* bp = (uint16_t*)ptr;
                    for (size_t i = 0; i < (size_t)sz / 2; i++) bp[i] = pv;
                } else {
                    float* fp = (float*)ptr;
                    for (size_t i = 0; i < (size_t)sz / 4; i++) fp[i] = POISON_SENTINEL_F32;
                }
            }

            bool is_wr = [bs[@"writable"] ?: @((int)bi == check_buf_idx) boolValue];
            buf_writable.push_back(is_wr);
            if (is_wr) {
                writable_snapshots[bi].assign(ptr, ptr + sz);
            }
            buffers.push_back(buf);
        }

        auto restore_writable_buffers = [&]() {
            for (size_t bi = 0; bi < buffers.size(); bi++) {
                if (buf_writable[bi] && !writable_snapshots[bi].empty()) {
                    std::memcpy(buffers[bi].contents, writable_snapshots[bi].data(), writable_snapshots[bi].size());
                }
            }
        };

        id<MTLCommandQueue> queue = [device newCommandQueue];
        auto run_plan_cb = [&](const CandidatePlan& pl, int repeats) -> double {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            for (int r = 0; r < repeats; r++) {
                for (const auto& bs_item : pl.steps) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:bs_item.pso];
                    for (size_t slot = 0; slot < bs_item.buf_map.size(); slot++) {
                        int bidx = bs_item.buf_map[slot];
                        if (bidx >= 0 && bidx < (int)buffers.size()) {
                            [enc setBuffer:buffers[bidx] offset:0 atIndex:slot];
                        }
                    }
                    if (bs_item.dyn_tg_bytes > 0) {
                        [enc setThreadgroupMemoryLength:bs_item.dyn_tg_bytes atIndex:0];
                    }
                    [enc dispatchThreadgroups:bs_item.grid_tgs threadsPerThreadgroup:bs_item.tg_threads];
                    [enc endEncoding];
                }
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                return -1.0;
            }
            return ((cb.GPUEndTime - cb.GPUStartTime) * 1e6) / std::max(1, repeats);
        };

        auto decode_output_buffer = [&](int bidx, NSString* dtype) -> std::vector<float> {
            std::vector<float> out;
            if (bidx < 0 || bidx >= (int)buffers.size()) return out;
            id<MTLBuffer> b = buffers[bidx];
            if ([dtype isEqualToString:@"f16"]) {
                const uint16_t* hp = (const uint16_t*)b.contents;
                size_t n = b.length / sizeof(uint16_t);
                out.resize(n);
                for (size_t i = 0; i < n; i++) out[i] = f16_to_f32(hp[i]);
            } else if ([dtype isEqualToString:@"bf16"]) {
                const uint16_t* bp = (const uint16_t*)b.contents;
                size_t n = b.length / sizeof(uint16_t);
                out.resize(n);
                for (size_t i = 0; i < n; i++) out[i] = bf16_to_f32(bp[i]);
            } else {
                const float* fp = (const float*)b.contents;
                size_t n = b.length / sizeof(float);
                out.resize(n);
                for (size_t i = 0; i < n; i++) out[i] = fp[i];
            }
            return out;
        };

        int ref_idx = [req[@"reference_index"] ?: @(0) intValue];
        double atol = [req[@"atol"] ?: @(1e-2) doubleValue];
        double rtol = [req[@"rtol"] ?: @(1e-2) doubleValue];
        float poison_ref_val = [check_dtype isEqualToString:@"f16"]
            ? f16_to_f32(f32_to_f16(POISON_SENTINEL_F32))
            : ([check_dtype isEqualToString:@"bf16"] ? bf16_to_f32(f32_to_bf16(POISON_SENTINEL_F32)) : POISON_SENTINEL_F32);

        std::vector<float> ref_output;
        if (check_buf_idx >= 0 && check_buf_idx < (int)buffers.size()) {
            if (ref_idx < 0 || ref_idx >= (int)plans.size() || !plans[ref_idx].valid) {
                emit_json_and_exit(@{
                    @"ok": @NO,
                    @"device": dev_info,
                    @"error": [NSString stringWithFormat:@"designated reference_index %d failed to compile/build PSO: %@",
                               ref_idx, (ref_idx >= 0 && ref_idx < (int)plans.size()) ? plans[ref_idx].error_msg : @"out_of_range"]
                }, 0);
            }

            restore_writable_buffers();
            double ref_us = run_plan_cb(plans[ref_idx], 1);
            if (ref_us < 0.0) {
                emit_json_and_exit(@{@"ok": @NO, @"device": dev_info, @"error": @"reference candidate failed GPU execution"}, 0);
            }
            ref_output = decode_output_buffer(check_buf_idx, check_dtype);
            for (float v : ref_output) {
                if (std::isnan(v) || std::isinf(v)) {
                    emit_json_and_exit(@{@"ok": @NO, @"device": dev_info, @"error": @"reference candidate produced NaN or Inf"}, 0);
                }
            }
            plans[ref_idx].parity_ok = true;
            plans[ref_idx].total_checked_elems = ref_output.size();

            for (size_t ci = 0; ci < plans.size(); ci++) {
                if ((int)ci == ref_idx || !plans[ci].valid) continue;
                restore_writable_buffers();
                double u = run_plan_cb(plans[ci], 1);
                if (u < 0.0) {
                    plans[ci].valid = false;
                    plans[ci].error_msg = @"GPU command buffer execution error";
                    continue;
                }
                std::vector<float> cur = decode_output_buffer(check_buf_idx, check_dtype);
                bool ok_par = (cur.size() == ref_output.size());
                size_t n = std::min(cur.size(), ref_output.size());
                plans[ci].total_checked_elems = n;

                for (size_t i = 0; i < n; i++) {
                    if (std::isnan(cur[i]) || std::isinf(cur[i])) {
                        ok_par = false;
                        plans[ci].nan_count++;
                        plans[ci].mismatch_count++;
                        plans[ci].max_abs_diff = 1e9;
                        if (plans[ci].first_mismatches.size() < 4) {
                            plans[ci].first_mismatches.push_back({i, cur[i], ref_output[i], 1e9, @"nan_or_inf"});
                        }
                        continue;
                    }
                    double d = std::abs((double)cur[i] - (double)ref_output[i]);
                    double r = d / std::max(1e-6, std::abs((double)ref_output[i]));
                    if (d > plans[ci].max_abs_diff) plans[ci].max_abs_diff = d;
                    if (r > plans[ci].max_rel_diff) plans[ci].max_rel_diff = r;

                    if (d > atol + rtol * std::abs((double)ref_output[i])) {
                        ok_par = false;
                        plans[ci].mismatch_count++;
                        if (i < 32) plans[ci].sg0_mismatches++;
                        else plans[ci].sg_later_mismatches++;

                        bool is_poison = poison_outputs && (std::abs(cur[i] - poison_ref_val) < 0.25f) && (std::abs(ref_output[i] - poison_ref_val) > 0.25f);
                        bool is_oob = poison_outputs && (std::abs(ref_output[i] - poison_ref_val) < 0.25f) && (std::abs(cur[i] - poison_ref_val) > 0.25f);
                        if (is_poison) plans[ci].unwritten_poison_count++;
                        if (is_oob) plans[ci].oob_write_count++;

                        if (plans[ci].first_mismatches.size() < 4) {
                            NSString* mkind = is_poison ? @"unwritten_poison_tail"
                                : (is_oob ? @"oob_write_past_end"
                                : ((std::abs(cur[i]) < 1e-7f && std::abs(ref_output[i]) > 1e-3f) ? @"zero_where_nonzero" : @"value_mismatch"));
                            plans[ci].first_mismatches.push_back({i, cur[i], ref_output[i], d, mkind});
                        }
                    }
                }
                plans[ci].parity_ok = ok_par;
            }
        } else {
            for (auto& pl : plans) {
                if (pl.valid) pl.parity_ok = true;
            }
        }

        // Skip timing rounds when `mode == "parity_only"` (ultra-fast <25ms differential fuzz check!)
        bool skip_timing = [mode isEqualToString:@"parity_only"];
        int warmup = std::max(1, [req[@"warmup"] ?: @(4) intValue]);
        int rounds = std::max(1, [req[@"iters"] ?: @(12) intValue]);
        int repeats_per_cb = std::max(1, [req[@"repeats_per_cb"] ?: @(4) intValue]);

        std::vector<size_t> runnable;
        if (!skip_timing) {
            for (size_t ci = 0; ci < plans.size(); ci++) {
                if (plans[ci].valid) runnable.push_back(ci);
            }
        }

        if (!runnable.empty()) {
            for (int w = 0; w < warmup; w++) {
                for (size_t ci : runnable) {
                    (void)run_plan_cb(plans[ci], repeats_per_cb);
                }
            }
            int half_rounds = std::max(1, (rounds + 1) / 2);
            for (int r = 0; r < half_rounds; r++) {
                for (size_t idx = 0; idx < runnable.size(); idx++) {
                    size_t ci = runnable[idx];
                    double us = run_plan_cb(plans[ci], repeats_per_cb);
                    if (us > 0.0) plans[ci].samples_us.push_back(us);
                }
                for (size_t idx = runnable.size(); idx-- > 0;) {
                    size_t ci = runnable[idx];
                    double us = run_plan_cb(plans[ci], repeats_per_cb);
                    if (us > 0.0) plans[ci].samples_us.push_back(us);
                }
            }
        }

        NSMutableArray* cand_results = [NSMutableArray arrayWithCapacity:plans.size()];
        for (const auto& pl : plans) {
            if (!pl.valid) {
                [cand_results addObject:@{@"label": pl.label, @"ok": @NO, @"error": pl.error_msg ?: @"invalid"}];
                continue;
            }
            NSMutableArray* mm_arr = [NSMutableArray arrayWithCapacity:pl.first_mismatches.size()];
            for (const auto& m : pl.first_mismatches) {
                [mm_arr addObject:@{
                    @"flat_idx": @(m.flat_idx),
                    @"cand_val": @(std::isnan(m.cand_val) || std::isinf(m.cand_val) ? -999999.0 : (double)m.cand_val),
                    @"ref_val": @((double)m.ref_val),
                    @"abs_diff": @(m.abs_diff),
                    @"kind": m.kind
                }];
            }
            double med_us = median_of(pl.samples_us);
            double min_us = pl.samples_us.empty() ? 0.0 : *std::min_element(pl.samples_us.begin(), pl.samples_us.end());
            [cand_results addObject:@{
                @"label": pl.label,
                @"ok": @YES,
                @"parity_ok": @(pl.parity_ok),
                @"max_abs_diff": @(pl.max_abs_diff),
                @"max_rel_diff": @(pl.max_rel_diff),
                @"mismatch_count": @(pl.mismatch_count),
                @"total_checked_elems": @(pl.total_checked_elems),
                @"nan_count": @(pl.nan_count),
                @"unwritten_poison_count": @(pl.unwritten_poison_count),
                @"oob_write_count": @(pl.oob_write_count),
                @"sg0_mismatches": @(pl.sg0_mismatches),
                @"sg_later_mismatches": @(pl.sg_later_mismatches),
                @"first_mismatches": mm_arr,
                @"median_gpu_us": @(med_us),
                @"min_gpu_us": @(min_us),
                @"samples_count": @(pl.samples_us.size()),
                @"pso_max_threads_per_tg": @(pl.min_max_threads),
                @"pso_thread_execution_width": @(pl.thread_exec_width),
                @"pso_static_tg_bytes": @(pl.total_static_tg)
            }];
        }

        emit_json_and_exit(@{
            @"ok": @YES,
            @"mode": mode,
            @"device": dev_info,
            @"allocated_bytes": @(total_alloc_bytes),
            @"repeats_per_cb": @(repeats_per_cb),
            @"results": cand_results
        }, 0);
    }
    return 0;
}
