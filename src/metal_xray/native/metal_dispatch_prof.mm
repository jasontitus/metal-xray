// Zero-Xcode Metal compute dispatch profiler (`libmetal_dispatch_prof.dylib`).
//
// Injected via `DYLD_INSERT_LIBRARIES` on macOS (CommandLineTools only; no Xcode
// `xctrace` required). Swizzles concrete `MTLDevice`, `MTLCommandBuffer`, and
// `MTLComputeCommandEncoder` classes to capture:
//   - Per-kernel hardware GPU time (`GPUEndTime - GPUStartTime`) via command-buffer
//     completion handlers (exact when `MLX_MAX_OPS_PER_BUFFER=1` or 1 dispatch/CB,
//     evenly attributed across dispatches in multi-dispatch CBs).
//   - Dispatch call counts, total threadgroups, and sample grid/threadgroup shapes.
//   - Pipeline metadata: `staticThreadgroupMemoryLength`,
//     `maxTotalThreadsPerThreadgroup`, and `threadExecutionWidth`.
//
// Writes an atomic JSON report on process exit to `METAL_XRAY_DISPATCH_OUT` + "." + process ID.
// Optional env vars:
//   - `METAL_XRAY_DISPATCH_OUT`: Start of the output JSON path (enables profiling by default).
//   - `METAL_XRAY_DISPATCH_ACTIVE`: `"0"` starts inactive (for manual C API control);
//     `"1"` forces active even if `METAL_XRAY_DISPATCH_OUT` is unset.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct PsoInfo {
    std::string name;
    NSUInteger max_threads = 0;
    NSUInteger static_tg = 0;
    NSUInteger simd_width = 0;
};

struct DispatchStat {
    uint64_t calls = 0;
    uint64_t total_tgs = 0;
    bool has_indirect = false;
    uint64_t exact_cb_calls = 0;
    NSUInteger max_threads = 0;
    NSUInteger static_tg = 0;
    NSUInteger simd_width = 0;
    NSUInteger sample_grid[3] = {0, 0, 0};
    NSUInteger sample_tg[3] = {0, 0, 0};
    bool mixed_pso = false;
    bool mixed_geometry = false;
    double gpu_ms = 0.0;
};

struct EncState {
    void *cb_ptr = nullptr;
    std::string cur_kernel;
    PsoInfo cur_pso;
    std::vector<std::string> kernels;
};

struct CbState {
    std::vector<std::string> kernels;
};

// Heap-allocated immortal state avoids static destruction order crashes when
// Metal GCD completion handlers fire concurrently with process exit.
struct ProfState {
    std::mutex mu;
    std::unordered_map<void *, PsoInfo> psos;
    std::unordered_map<void *, EncState> encs;
    std::unordered_map<void *, CbState> cbs;
    std::unordered_map<std::string, DispatchStat> stats;
    std::atomic<uint64_t> cb_count{0};
    std::atomic<uint64_t> timed_cb_count{0};
    std::atomic<uint64_t> skipped_cb_count{0};
    std::atomic<uint64_t> dispatch_count{0};
    std::atomic<bool> active{false};
    double total_gpu_ms = 0.0;
    std::string device_name;
    std::string out_path;
};

static ProfState *g_state = nullptr;
static pid_t g_owner_pid = 0;  // The process that loaded this library; differs in a fork without exec.

static IMP g_orig_new_pso_fn = nullptr;
static IMP g_orig_new_pso_fn_opts = nullptr;
static IMP g_orig_new_pso_desc = nullptr;
static IMP g_orig_new_enc = nullptr;
static IMP g_orig_new_enc_disp = nullptr;
static IMP g_orig_new_enc_desc = nullptr;
static IMP g_orig_set_pso = nullptr;
static IMP g_orig_disp_tg = nullptr;
static IMP g_orig_disp_thr = nullptr;
static IMP g_orig_disp_ind = nullptr;
static IMP g_orig_end_enc = nullptr;
static IMP g_orig_commit = nullptr;

static ProfState *get_state() {
    static std::once_flag once;
    std::call_once(once, []() { g_state = new ProfState(); });
    return g_state;
}

static std::string json_escape(const std::string &in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

static void record_pso(id<MTLComputePipelineState> pso, id<MTLFunction> fn) {
    if (!pso) return;
    ProfState *st = get_state();
    PsoInfo info;
    if (fn && fn.name) {
        info.name = std::string(fn.name.UTF8String);
    } else if (pso.label) {
        info.name = std::string(pso.label.UTF8String);
    } else {
        info.name = "<unnamed>";
    }
    info.max_threads = pso.maxTotalThreadsPerThreadgroup;
    info.static_tg = pso.staticThreadgroupMemoryLength;
    info.simd_width = pso.threadExecutionWidth;
    std::lock_guard<std::mutex> lk(st->mu);
    st->psos[(__bridge void *)pso] = std::move(info);
}

static id<MTLComputePipelineState> hook_new_pso_fn(
    id self, SEL _cmd, id<MTLFunction> fn, NSError **err) {
    auto orig = (id<MTLComputePipelineState>(*)(id, SEL, id<MTLFunction>, NSError **))g_orig_new_pso_fn;
    id<MTLComputePipelineState> pso = orig(self, _cmd, fn, err);
    record_pso(pso, fn);
    return pso;
}

static id<MTLComputePipelineState> hook_new_pso_fn_opts(
    id self, SEL _cmd, id<MTLFunction> fn, MTLPipelineOption opts,
    MTLComputePipelineReflection **refl, NSError **err) {
    auto orig = (id<MTLComputePipelineState>(*)(
        id, SEL, id<MTLFunction>, MTLPipelineOption,
        MTLComputePipelineReflection **, NSError **))g_orig_new_pso_fn_opts;
    id<MTLComputePipelineState> pso = orig(self, _cmd, fn, opts, refl, err);
    record_pso(pso, fn);
    return pso;
}

static id<MTLComputePipelineState> hook_new_pso_desc(
    id self, SEL _cmd, MTLComputePipelineDescriptor *desc, MTLPipelineOption opts,
    MTLComputePipelineReflection **refl, NSError **err) {
    auto orig = (id<MTLComputePipelineState>(*)(
        id, SEL, MTLComputePipelineDescriptor *, MTLPipelineOption,
        MTLComputePipelineReflection **, NSError **))g_orig_new_pso_desc;
    id<MTLComputePipelineState> pso = orig(self, _cmd, desc, opts, refl, err);
    if (desc) {
        record_pso(pso, desc.computeFunction);
    }
    return pso;
}

static void register_enc(id cb, id enc) {
    if (!cb || !enc) return;
    ProfState *st = get_state();
    std::lock_guard<std::mutex> lk(st->mu);
    EncState es;
    es.cb_ptr = (__bridge void *)cb;
    st->encs[(__bridge void *)enc] = std::move(es);
}

static id<MTLComputeCommandEncoder> hook_new_enc(id self, SEL _cmd) {
    auto orig = (id<MTLComputeCommandEncoder>(*)(id, SEL))g_orig_new_enc;
    id<MTLComputeCommandEncoder> enc = orig(self, _cmd);
    register_enc(self, enc);
    return enc;
}

static id<MTLComputeCommandEncoder> hook_new_enc_disp(id self, SEL _cmd, MTLDispatchType dt) {
    auto orig = (id<MTLComputeCommandEncoder>(*)(id, SEL, MTLDispatchType))g_orig_new_enc_disp;
    id<MTLComputeCommandEncoder> enc = orig(self, _cmd, dt);
    register_enc(self, enc);
    return enc;
}

static id<MTLComputeCommandEncoder> hook_new_enc_desc(
    id self, SEL _cmd, MTLComputePassDescriptor *desc) {
    auto orig = (id<MTLComputeCommandEncoder>(*)(
        id, SEL, MTLComputePassDescriptor *))g_orig_new_enc_desc;
    id<MTLComputeCommandEncoder> enc = orig(self, _cmd, desc);
    register_enc(self, enc);
    return enc;
}

static void hook_set_pso(id self, SEL _cmd, id<MTLComputePipelineState> pso) {
    auto orig = (void (*)(id, SEL, id<MTLComputePipelineState>))g_orig_set_pso;
    orig(self, _cmd, pso);
    if (!pso) return;
    ProfState *st = get_state();
    std::lock_guard<std::mutex> lk(st->mu);
    auto pit = st->psos.find((__bridge void *)pso);
    auto eit = st->encs.find((__bridge void *)self);
    if (eit != st->encs.end()) {
        if (pit != st->psos.end()) {
            eit->second.cur_kernel = pit->second.name;
            eit->second.cur_pso = pit->second;
        } else {
            std::string fallback = pso.label ? std::string(pso.label.UTF8String) : "<unknown_pso>";
            eit->second.cur_kernel = fallback;
            eit->second.cur_pso = PsoInfo{
                fallback,
                pso.maxTotalThreadsPerThreadgroup,
                pso.staticThreadgroupMemoryLength,
                pso.threadExecutionWidth,
            };
        }
    }
}

static void record_dispatch(id enc, MTLSize grid, MTLSize tg, bool is_threads, bool indirect = false) {
    ProfState *st = get_state();
    if (!st->active.load(std::memory_order_relaxed)) return;
    st->dispatch_count.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(st->mu);
    auto eit = st->encs.find((__bridge void *)enc);
    if (eit == st->encs.end()) return;
    const std::string &kname =
        eit->second.cur_kernel.empty() ? std::string("<unset>") : eit->second.cur_kernel;
    eit->second.kernels.push_back(kname);
    auto &ds = st->stats[kname];
    ds.calls += 1;
    ds.has_indirect |= indirect;
    uint64_t gx = is_threads ? (tg.width ? (grid.width + tg.width - 1) / tg.width : 1) : grid.width;
    uint64_t gy = is_threads ? (tg.height ? (grid.height + tg.height - 1) / tg.height : 1) : grid.height;
    uint64_t gz = is_threads ? (tg.depth ? (grid.depth + tg.depth - 1) / tg.depth : 1) : grid.depth;
    ds.total_tgs += gx * gy * gz;
    if (ds.calls == 1) {
        ds.max_threads = eit->second.cur_pso.max_threads;
        ds.static_tg = eit->second.cur_pso.static_tg;
        ds.simd_width = eit->second.cur_pso.simd_width;
        ds.sample_grid[0] = (NSUInteger)gx;
        ds.sample_grid[1] = (NSUInteger)gy;
        ds.sample_grid[2] = (NSUInteger)gz;
        ds.sample_tg[0] = tg.width;
        ds.sample_tg[1] = tg.height;
        ds.sample_tg[2] = tg.depth;
    } else {
        // Different specializations can share a function name. Retain the
        // first sample, but do not present its limits as common to them all.
        const auto &pso = eit->second.cur_pso;
        ds.mixed_pso |= ds.max_threads != pso.max_threads || ds.static_tg != pso.static_tg ||
                        ds.simd_width != pso.simd_width;
        ds.mixed_geometry |= ds.sample_grid[0] != gx || ds.sample_grid[1] != gy || ds.sample_grid[2] != gz ||
                             ds.sample_tg[0] != tg.width || ds.sample_tg[1] != tg.height || ds.sample_tg[2] != tg.depth;
    }
}

static void hook_disp_tg(id self, SEL _cmd, MTLSize grid, MTLSize tg) {
    auto orig = (void (*)(id, SEL, MTLSize, MTLSize))g_orig_disp_tg;
    record_dispatch(self, grid, tg, false);
    orig(self, _cmd, grid, tg);
}

static void hook_disp_thr(id self, SEL _cmd, MTLSize thr, MTLSize tg) {
    auto orig = (void (*)(id, SEL, MTLSize, MTLSize))g_orig_disp_thr;
    record_dispatch(self, thr, tg, true);
    orig(self, _cmd, thr, tg);
}

static void hook_disp_ind(id self, SEL _cmd, id<MTLBuffer> buf, NSUInteger off, MTLSize tg) {
    auto orig = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize))g_orig_disp_ind;
    // The GPU can populate the indirect buffer after encoding. Its grid is unknown here.
    record_dispatch(self, MTLSizeMake(0, 0, 0), tg, false, true);
    orig(self, _cmd, buf, off, tg);
}

static void hook_end_enc(id self, SEL _cmd) {
    auto orig = (void (*)(id, SEL))g_orig_end_enc;
    ProfState *st = get_state();
    {
        std::lock_guard<std::mutex> lk(st->mu);
        auto eit = st->encs.find((__bridge void *)self);
        if (eit != st->encs.end()) {
            if (eit->second.cb_ptr && !eit->second.kernels.empty()) {
                auto &cbk = st->cbs[eit->second.cb_ptr].kernels;
                cbk.insert(cbk.end(), eit->second.kernels.begin(), eit->second.kernels.end());
            }
            st->encs.erase(eit);
        }
    }
    orig(self, _cmd);
}

static void hook_commit(id self, SEL _cmd) {
    auto orig = (void (*)(id, SEL))g_orig_commit;
    ProfState *st = get_state();
    if (st->active.load(std::memory_order_relaxed)) {
        std::vector<std::string> cb_kernels;
        {
            std::lock_guard<std::mutex> lk(st->mu);
            auto cit = st->cbs.find((__bridge void *)self);
            if (cit != st->cbs.end()) {
                cb_kernels = std::move(cit->second.kernels);
                st->cbs.erase(cit);
            }
        }
        st->cb_count.fetch_add(1, std::memory_order_relaxed);
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)self;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            const double start_s = (double)done.GPUStartTime;
            const double end_s = (double)done.GPUEndTime;
            if (!std::isfinite(start_s) || !std::isfinite(end_s) || start_s <= 0.0 || end_s <= start_s) {
                st->skipped_cb_count.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            const double dt_ms = (end_s - start_s) * 1000.0;
            st->timed_cb_count.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(st->mu);
            st->total_gpu_ms += dt_ms;
            if (!cb_kernels.empty()) {
                const bool exact = (cb_kernels.size() == 1);
                const double per = dt_ms / (double)cb_kernels.size();
                for (const auto &kn : cb_kernels) {
                    auto &ds = st->stats[kn];
                    ds.gpu_ms += per;
                    if (exact) {
                        ds.exact_cb_calls += 1;
                    }
                }
            }
        }];
    } else {
        std::lock_guard<std::mutex> lk(st->mu);
        st->cbs.erase((__bridge void *)self);
    }
    orig(self, _cmd);
}

static void swizzle(Class cls, SEL sel, IMP repl, IMP *out_orig) {
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;
    IMP current = method_getImplementation(m);
    if (current == repl) return;
    *out_orig = method_setImplementation(m, repl);
}

static bool write_json_report_locked(ProfState *st, const char *path) {
    std::vector<std::pair<std::string, DispatchStat>> rows;
    rows.reserve(st->stats.size());
    for (const auto &kv : st->stats) {
        rows.emplace_back(kv.first, kv.second);
    }
    std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) {
        if (a.second.gpu_ms != b.second.gpu_ms) {
            return a.second.gpu_ms > b.second.gpu_ms;
        }
        if (a.second.calls != b.second.calls) {
            return a.second.calls > b.second.calls;
        }
        return a.first < b.first;
    });

    std::string tmp_path;
    FILE *f = nullptr;
    const bool to_file = (path && path[0] != '\0');
    if (to_file) {
        tmp_path = std::string(path) + ".tmp." + std::to_string((long)getpid());
        f = std::fopen(tmp_path.c_str(), "w");
        if (!f) {
            return false;
        }
    } else {
        f = stderr;
    }

    const unsigned long long cb_count = (unsigned long long)st->cb_count.load(std::memory_order_relaxed);
    const unsigned long long timed_cb = (unsigned long long)st->timed_cb_count.load(std::memory_order_relaxed);
    const unsigned long long skipped_cb = (unsigned long long)st->skipped_cb_count.load(std::memory_order_relaxed);
    const unsigned long long total_dispatches = (unsigned long long)st->dispatch_count.load(std::memory_order_relaxed);

    std::fprintf(
        f,
        "{\n"
        "  \"schema_version\": \"metal_xray.dispatch_profile.v1\",\n"
        "  \"device_name\": \"%s\",\n"
        "  \"total_gpu_ms\": %.6f,\n"
        "  \"total_dispatches\": %llu,\n"
        "  \"total_command_buffers\": %llu,\n"
        "  \"timed_command_buffers\": %llu,\n"
        "  \"skipped_command_buffers\": %llu,\n"
        "  \"kernels\": [\n",
        json_escape(st->device_name).c_str(),
        st->total_gpu_ms,
        total_dispatches,
        cb_count,
        timed_cb,
        skipped_cb);

    for (size_t i = 0; i < rows.size(); ++i) {
        const auto &name = rows[i].first;
        const auto &s = rows[i].second;
        const double share_pct = (st->total_gpu_ms > 0.0) ? (100.0 * s.gpu_ms / st->total_gpu_ms) : 0.0;
        const double avg_us = (s.calls > 0) ? (s.gpu_ms * 1000.0 / (double)s.calls) : 0.0;
        std::fprintf(
            f,
            "    {\"name\": \"%s\", \"gpu_ms\": %.6f, \"share_pct\": %.3f, \"avg_us\": %.3f, "
            "\"calls\": %llu, \"exact_cb_calls\": %llu, \"total_tgs\": %s, "
            "\"static_tg_bytes\": %lu, \"max_threads_per_tg\": %lu, \"simd_width\": %lu, "
            "\"mixed_pso\": %s, \"mixed_geometry\": %s, "
            "\"sample_grid\": [%lu, %lu, %lu], \"sample_tg\": [%lu, %lu, %lu]}%s\n",
            json_escape(name).c_str(),
            s.gpu_ms,
            share_pct,
            avg_us,
            (unsigned long long)s.calls,
            (unsigned long long)s.exact_cb_calls,
            s.has_indirect ? "null" : std::to_string(s.total_tgs).c_str(),
            (unsigned long)s.static_tg,
            (unsigned long)s.max_threads,
            (unsigned long)s.simd_width,
            s.mixed_pso ? "true" : "false",
            s.mixed_geometry ? "true" : "false",
            (unsigned long)s.sample_grid[0],
            (unsigned long)s.sample_grid[1],
            (unsigned long)s.sample_grid[2],
            (unsigned long)s.sample_tg[0],
            (unsigned long)s.sample_tg[1],
            (unsigned long)s.sample_tg[2],
            (i + 1 < rows.size()) ? "," : "");
    }

    std::fprintf(f, "  ]\n}\n");
    std::fflush(f);

    if (to_file) {
        const int close_rc = std::fclose(f);
        if (close_rc != 0) {
            std::remove(tmp_path.c_str());
            return false;
        }
        if (std::rename(tmp_path.c_str(), path) != 0) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

extern "C" {

void metal_xray_dispatch_reset(void) {
    ProfState *st = get_state();
    std::lock_guard<std::mutex> lk(st->mu);
    st->stats.clear();
    st->cbs.clear();
    st->total_gpu_ms = 0.0;
    st->cb_count.store(0, std::memory_order_relaxed);
    st->timed_cb_count.store(0, std::memory_order_relaxed);
    st->skipped_cb_count.store(0, std::memory_order_relaxed);
    st->dispatch_count.store(0, std::memory_order_relaxed);
}

void metal_xray_dispatch_set_active(int on) {
    ProfState *st = get_state();
    st->active.store(on != 0, std::memory_order_relaxed);
}

int metal_xray_dispatch_dump(const char *path) {
    ProfState *st = get_state();
    std::lock_guard<std::mutex> lk(st->mu);
    return write_json_report_locked(st, path) ? 0 : -1;
}

}  // extern "C"

__attribute__((constructor))
static void metal_xray_dispatch_init(void) {
    @autoreleasepool {
        ProfState *st = get_state();
        g_owner_pid = getpid();
        const char *out_env = std::getenv("METAL_XRAY_DISPATCH_OUT");
        if (out_env && out_env[0] != '\0') {
            st->out_path = out_env;
        }
        const char *active_env = std::getenv("METAL_XRAY_DISPATCH_ACTIVE");
        if (active_env && active_env[0] != '\0') {
            st->active.store(active_env[0] != '0', std::memory_order_relaxed);
        } else if (!st->out_path.empty()) {
            st->active.store(true, std::memory_order_relaxed);
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return;
        if (dev.name) {
            st->device_name = std::string(dev.name.UTF8String);
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) return;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return;
        [enc endEncoding];

        Class devCls = [dev class];
        Class cbCls = [cb class];
        Class encCls = [enc class];

        swizzle(devCls, @selector(newComputePipelineStateWithFunction:error:),
                (IMP)hook_new_pso_fn, &g_orig_new_pso_fn);
        swizzle(devCls, @selector(newComputePipelineStateWithFunction:options:reflection:error:),
                (IMP)hook_new_pso_fn_opts, &g_orig_new_pso_fn_opts);
        swizzle(devCls, @selector(newComputePipelineStateWithDescriptor:options:reflection:error:),
                (IMP)hook_new_pso_desc, &g_orig_new_pso_desc);

        swizzle(cbCls, @selector(computeCommandEncoder),
                (IMP)hook_new_enc, &g_orig_new_enc);
        swizzle(cbCls, @selector(computeCommandEncoderWithDispatchType:),
                (IMP)hook_new_enc_disp, &g_orig_new_enc_disp);
        swizzle(cbCls, @selector(computeCommandEncoderWithDescriptor:),
                (IMP)hook_new_enc_desc, &g_orig_new_enc_desc);
        swizzle(cbCls, @selector(commit),
                (IMP)hook_commit, &g_orig_commit);

        swizzle(encCls, @selector(setComputePipelineState:),
                (IMP)hook_set_pso, &g_orig_set_pso);
        swizzle(encCls, @selector(dispatchThreadgroups:threadsPerThreadgroup:),
                (IMP)hook_disp_tg, &g_orig_disp_tg);
        swizzle(encCls, @selector(dispatchThreads:threadsPerThreadgroup:),
                (IMP)hook_disp_thr, &g_orig_disp_thr);
        swizzle(encCls, @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:),
                (IMP)hook_disp_ind, &g_orig_disp_ind);
        swizzle(encCls, @selector(endEncoding),
                (IMP)hook_end_enc, &g_orig_end_enc);
    }
}

__attribute__((destructor))
static void metal_xray_dispatch_fini(void) {
    // A forked copy holds the counts of its parent, which reports them itself.
    if (!g_state || getpid() != g_owner_pid) return;
    std::lock_guard<std::mutex> lk(g_state->mu);
    if (!g_state->out_path.empty()) {
        // The environment, and with it this path, is inherited by child processes: one file for each.
        const std::string own_path = g_state->out_path + "." + std::to_string((long)getpid());
        write_json_report_locked(g_state, own_path.c_str());
    }
}
