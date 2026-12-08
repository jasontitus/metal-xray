#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include "capture_hook.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <thread>

// Fault injection is confined to this test process, never the capture library.
typedef id<MTLBuffer> (*AllocateBuffer)(id, SEL, NSUInteger, MTLResourceOptions) NS_RETURNS_RETAINED;
static AllocateBuffer original_allocate;
static NSUInteger small_allocations = 0, fail_allocation = 0;
static __weak id<MTLBuffer> lifetime_probe;
static id<MTLBuffer> fault_allocate(id self, SEL selector, NSUInteger length, MTLResourceOptions options) NS_RETURNS_RETAINED;
static id<MTLBuffer> fault_allocate(id self, SEL selector, NSUInteger length, MTLResourceOptions options) {
    if (length < 256 && ++small_allocations == fail_allocation) return nil;
    return original_allocate(self, selector, length, options);
}
static id missing_reflection(id, SEL) { return nil; }
static BOOL unused_reflection(id, SEL) { return NO; }
static NSUInteger inflated_length(id, SEL) { return 800ull * 1024 * 1024; }
static void synchronous_completion(id self, SEL, MTLCommandBufferHandler handler) {
    id<MTLCommandBuffer> command = self;
    [command commit]; [command waitUntilCompleted];
    handler(command);
}
typedef void (*RegisterCompletion)(id, SEL, MTLCommandBufferHandler);
typedef MTLCommandBufferStatus (*ReadStatus)(id, SEL);
static RegisterCompletion original_completion;
static ReadStatus original_status;
static id<MTLCommandBuffer> deferred_command;
static MTLCommandBufferHandler deferred_completion;
static bool force_scheduled = false;
static bool force_error = false;
static bool force_committed = false, race_completion = false, race_fired = false;
static std::chrono::steady_clock::time_point race_started;
static std::atomic<bool> race_poll_ready{false};
static std::thread race_probe;
static void defer_completion(id self, SEL selector, MTLCommandBufferHandler handler) {
    if (self == deferred_command) deferred_completion = [handler copy];
    else original_completion(self, selector, handler);
}
static MTLCommandBufferStatus pending_status(id self, SEL selector) {
    if (self == deferred_command && race_completion) {
        if (!race_probe.joinable()) {
            // Started by the admission proof's first status read while it owns
            // the runtime mutex. The query cannot return until proof unlocks.
            race_probe = std::thread([] { @autoreleasepool {
                mxray_capture_needs_host_quiesce();
                race_started = std::chrono::steady_clock::now();
                race_poll_ready.store(true, std::memory_order_release);
            } });
        }
        if (race_poll_ready.load(std::memory_order_acquire)) {
            // Hold the unlocked polling getter across the shared deadline;
            // completion gets the mutex before the waiter can reacquire it.
            std::this_thread::sleep_until(race_started + std::chrono::milliseconds(2200));
            race_completion = false; force_scheduled = false; race_fired = true;
            deferred_completion(deferred_command);
        }
    }
    if (self == deferred_command && force_committed) return MTLCommandBufferStatusCommitted;
    if (self == deferred_command && force_error) return MTLCommandBufferStatusError;
    return self == deferred_command && force_scheduled ? MTLCommandBufferStatusScheduled :
        original_status(self, selector);
}
static uint16_t bfloat_bits(float value) {
    uint32_t bits; memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void initialize(device uint *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 1u; }\n"
    "constant uint factor [[function_constant(7)]];\n"
    "kernel void producer(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]], constant uint &add [[buffer(2)]], threadgroup uint *scratch [[threadgroup(3)]], uint i [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) { scratch[lid] = i * factor + add; threadgroup_barrier(mem_flags::mem_threadgroup); a[i] += scratch[lid]; }\n"
    "kernel void consumer(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]], constant uint &add [[buffer(2)]], uint i [[thread_position_in_grid]]) { b[i] = a[i] * factor + add; }\n";
static void emit(const char *event, id object = nil, id related = nil, NSDictionary *json = nil, const void *bytes = nullptr, size_t length = 0) {
    NSData *encoded = json ? [NSJSONSerialization dataWithJSONObject:json options:0 error:nil] : nil;
    std::string payload;
    if (encoded) payload.assign(static_cast<const char *>(encoded.bytes), encoded.length);
    mxray_event(event, (__bridge const void *)object, (__bridge const void *)related, encoded ? payload.c_str() : nullptr, bytes, length);
}
static void result(NSDictionary *value) {
    NSData *json = [NSJSONSerialization dataWithJSONObject:value options:0 error:nil];
    fwrite(json.bytes, 1, json.length, stdout); fputc('\n', stdout);
}
static id<MTLCommandBuffer> external_fill(id<MTLCommandQueue> queue, id<MTLBuffer> buffer) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    emit("external_command", command);
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    [blit fillBuffer:buffer range:NSMakeRange(768, 116) value:0];
    [blit endEncoding];
    return command;
}
static void cpu_signal(id<MTLSharedEvent> event, uint64_t value) {
    NSDictionary *description = @{@"kind":@"signal", @"value":@(value)};
    emit("cpu_dependency_begin", event, nil, description);
    event.signaledValue = value;
    emit("cpu_dependency_end", event, nil, description);
}
static bool cpu_wait(id<MTLSharedEvent> event, uint64_t value, dispatch_semaphore_t entered = nullptr, uint64_t timeout = UINT64_MAX) {
    NSDictionary *description = @{@"kind":@"wait", @"value":@(value)};
    emit("cpu_dependency_begin", event, nil, description);
    if (entered) dispatch_semaphore_signal(entered);
    BOOL signaled = [event waitUntilSignaledValue:value timeoutMS:timeout];
    emit("cpu_dependency_end", event, nil, description);
    return signaled;
}
static int run_fixture(int argc, char **argv) {
    @autoreleasepool {
        std::string mode = argc > 1 ? argv[1] : "valid";
        if (mxray_capture_needs_host_quiesce() != 0) return 2;
        bool host_quiesce = mode == "host_quiesce" || mode == "host_quiesce_incomplete";
        unsigned bfloat_lanes = mode == "bfloat" ? 1 : mode == "bfloat2" ? 2 : mode == "bfloat3" ? 3 : mode == "bfloat4" ? 4 : 0;
        if (bfloat_lanes) {
            NSString *output_type = bfloat_lanes == 1 ? @"bfloat" : [NSString stringWithFormat:@"bfloat%u", bfloat_lanes];
            NSString *padding = bfloat_lanes == 3 ? @"reinterpret_cast<device ushort*>(b)[4*i+3] = 0x1234u;" : @"";
            source = [NSString stringWithFormat:
                @"#include <metal_stdlib>\nusing namespace metal;\nconstant uint factor [[function_constant(7)]];\n"
                "kernel void producer(device bfloat *a [[buffer(0)]], device %@ *b [[buffer(1)]], constant uint &add [[buffer(2)]], threadgroup uint *scratch [[threadgroup(3)]], uint i [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) { scratch[lid] = i * factor + add; threadgroup_barrier(mem_flags::mem_threadgroup); a[i] = bfloat(float(a[i]) + float(scratch[lid])); }\n"
                "kernel void consumer(device bfloat *a [[buffer(0)]], device %@ *b [[buffer(1)]], constant uint &add [[buffer(2)]], uint i [[thread_position_in_grid]]) { b[i] = %@(bfloat(float(a[i]) * float(factor) + float(add))); %@ }\n",
                output_type, output_type, output_type, padding];
        } else if (mode == "indirect") {
            source = [source stringByReplacingOccurrencesOfString:@"using namespace metal;" withString:@"using namespace metal;\nstruct Args { device uint *a [[id(0)]]; };"];
            source = [source stringByReplacingOccurrencesOfString:@"device uint *a [[buffer(0)]]" withString:@"constant Args &args [[buffer(0)]]"];
            source = [source stringByReplacingOccurrencesOfString:@"a[i]" withString:@"args.a[i]"];
        }
        if (mode == "activate_large") {
            source = [source stringByReplacingOccurrencesOfString:@"kernel void consumer(device uint *a" withString:@"kernel void consumer(device uint *large [[buffer(9)]], device uint *a"];
            source = [source stringByReplacingOccurrencesOfString:@"b[i] = a[i] * factor + add;" withString:@"large[i] += 1u; b[i] = a[i] * factor + add;"];
        }
        if (mode == "masked")
            source = [source stringByReplacingOccurrencesOfString:@"b[i] = a[i] * factor + add;"
                withString:@"a[i] = 8u + 3u*i; b[i] = a[i] * factor + add;"];
        if (mode == "zero_oracle") source = @"#include <metal_stdlib>\nusing namespace metal;\nkernel void producer() {}\nkernel void consumer() {}\n";
        if (mode == "source") { fputs(source.UTF8String, stdout); return 0; }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { result(@{@"ok":@NO, @"error":@"no Metal device available"}); return 0; }
        if (mode == "device") { result(@{@"ok":@YES, @"device":device.name}); return 0; }
        NSError *error = nil; MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else options.fastMathEnabled = NO;
        id<MTLLibrary> library;
        if (mode == "metallib" || mode == "metallib_constants" || mode == "metallib_archive" || mode == "archive_seed") {
            NSString *path = [NSString stringWithUTF8String:argv[2]];
            library = [device newLibraryWithFile:path error:&error];
            if (library) emit("library_file", library, nil, @{@"path":path});
        } else {
            library = [device newLibraryWithSource:source options:options error:&error];
            if (library) emit("library_source", library, nil, @{@"language_version":@(options.languageVersion), @"math_mode":@"safe"}, source.UTF8String, strlen(source.UTF8String));
        }
        if (mode == "provenance_budget") {
            for (int i = 0; i < 2; ++i) {
                library = [device newLibraryWithSource:source options:options error:&error];
                if (!library) return 2;
                emit("library_source", library, nil, @{@"language_version":@(options.languageVersion), @"math_mode":@"safe"}, source.UTF8String, strlen(source.UTF8String));
            }
        }
        if (!library) { result(@{@"ok":@NO, @"error":error.localizedDescription ?: @"library failed"}); return 1; }
        uint32_t factor = 3;
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&factor type:MTLDataTypeUInt atIndex:7];
        uint32_t bias = 0;
        if (mode == "metallib_constants") [constants setConstantValue:&bias type:MTLDataTypeUInt atIndex:8];
        id<MTLBinaryArchive> archive = nil;
        if (mode == "metallib_archive" || mode == "archive_seed") {
            NSURL *archive_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[3]]];
            MTLBinaryArchiveDescriptor *description = [MTLBinaryArchiveDescriptor new];
            if (mode == "metallib_archive") description.url = archive_url;
            archive = [device newBinaryArchiveWithDescriptor:description error:&error];
            if (!archive) { result(@{@"ok":@NO, @"error":error.localizedDescription ?: @"archive load failed"}); return 1; }
            if (mode == "archive_seed") {
                for (NSString *name in @[@"producer", @"consumer"]) {
                    MTLComputePipelineDescriptor *pipeline = [MTLComputePipelineDescriptor new];
                    pipeline.computeFunction = [library newFunctionWithName:name constantValues:constants error:&error];
                    if (!pipeline.computeFunction || ![archive addComputePipelineFunctionsWithDescriptor:pipeline error:&error]) {
                        result(@{@"ok":@NO, @"error":error.localizedDescription ?: @"archive compilation failed"}); return 1;
                    }
                }
                BOOL ok = [archive serializeToURL:archive_url error:&error];
                result(@{@"ok":@(ok), @"error":error.localizedDescription ?: @""});
                return ok ? 0 : 1;
            }
        }
        auto create_pipeline = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> function = [library newFunctionWithName:name constantValues:constants error:&error];
            if (!archive) return [device newComputePipelineStateWithFunction:function error:&error];
            MTLComputePipelineDescriptor *description = [MTLComputePipelineDescriptor new];
            description.computeFunction = function; description.binaryArchives = @[archive];
            return [device newComputePipelineStateWithDescriptor:description options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
        };
        id<MTLComputePipelineState> producer = create_pipeline(@"producer");
        id<MTLComputePipelineState> consumer = create_pipeline(@"consumer");
        if (!producer || !consumer) { result(@{@"ok":@NO, @"error":error.localizedDescription ?: @"pipeline failed"}); return 1; }
        if (mode == "modern_reflection" || mode == "missing_reflection" || mode.find("unused_flags") == 0) {
            MTLComputePipelineReflection *reflection = nil;
            id<MTLComputePipelineState> probe = [device newComputePipelineStateWithFunction:
                [library newFunctionWithName:@"producer" constantValues:constants error:&error]
                options:MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo reflection:&reflection error:&error];
            if (!probe || !reflection.bindings) return 2;
            Method legacy = class_getInstanceMethod(object_getClass(reflection), @selector(arguments));
            if (!legacy) return 2;
            method_setImplementation(legacy, reinterpret_cast<IMP>(missing_reflection));
            if (mode.find("unused_flags") == 0) {
                for (id<MTLBinding> binding in reflection.bindings) {
                    Method used = class_getInstanceMethod(object_getClass(binding), @selector(isUsed));
                    if (!used) return 2;
                    method_setImplementation(used, reinterpret_cast<IMP>(unused_reflection));
                }
            }
            if (mode == "missing_reflection") {
                Method modern = class_getInstanceMethod(object_getClass(reflection), @selector(bindings));
                if (!modern) return 2;
                method_setImplementation(modern, reinterpret_cast<IMP>(missing_reflection));
            }
        }
        NSArray *values = @[@{@"index":@7, @"type":@(MTLDataTypeUInt), @"hex":@"03000000"}];
        if (mode == "metallib_constants")
            values = @[values[0], @{@"index":@8, @"type":@(MTLDataTypeUInt), @"hex":@"00000000"}];
        emit("pipeline", producer, library, @{@"function":@"producer", @"constants":values});
        emit("pipeline", consumer, library, @{@"function":@"consumer", @"constants":values});
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (mode == "completion_registration") {
            id<MTLCommandBuffer> completed = [queue commandBuffer];
            Method method = class_getInstanceMethod(object_getClass(completed), @selector(addCompletedHandler:));
            IMP original = method_setImplementation(method, reinterpret_cast<IMP>(synchronous_completion));
            emit("external_command", completed);
            method_setImplementation(method, original);
        }
        id<MTLBuffer> allocation = [device newBufferWithLength:1024 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        id<MTLHeap> heap = nil;
        if (mode == "heap" || mode == "reuse") {
            MTLHeapDescriptor *descriptor = [MTLHeapDescriptor new];
            descriptor.type = MTLHeapTypeAutomatic;
            descriptor.storageMode = MTLStorageModeShared;
            descriptor.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            MTLSizeAndAlign size = [device heapBufferSizeAndAlignWithLength:1024 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            descriptor.size = size.size;
            heap = [device newHeapWithDescriptor:descriptor];
            allocation = [heap newBufferWithLength:1024 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        }
        id<MTLBuffer> alias = allocation;
        if (mode == "fault_preimage" || mode == "fault_postimage")
            alias = [device newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        void *external = nullptr;
        if (mode == "overlap") {
            size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
            if (posix_memalign(&external, page, page)) return 2;
            allocation = [device newBufferWithBytesNoCopy:external length:page options:MTLResourceStorageModeShared deallocator:nil];
            alias = [device newBufferWithBytesNoCopy:external length:page options:MTLResourceStorageModeShared deallocator:nil];
        }
        if (!allocation || !alias) return 2;
        if (mode.find("release") == 0) lifetime_probe = allocation;
        if (mode == "access_before") emit("unsupported", nil, nil, @{@"scope":@"active", @"reason":@"fixture synchronous host access"});
        uint32_t *cpu = static_cast<uint32_t *>(allocation.contents);
        for (NSUInteger i = 0; i < allocation.length / 4; ++i) cpu[i] = 0x10203040u;
        for (NSUInteger i = 64; i < 64 + 29; ++i) cpu[i] = 1;
        if (bfloat_lanes)
            for (NSUInteger i = 0; i < 29; ++i) reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(allocation.contents) + 256)[i] = bfloat_bits(1.0f);
        if (alias != allocation && mode != "overlap")
            for (NSUInteger i = 0; i < alias.length / 4; ++i) static_cast<uint32_t *>(alias.contents)[i] = 0x10203040u;
        if (mode == "host_fill_before" || mode == "host_fill_completed") {
            emit("host_fill_begin");
            for (NSUInteger i = 64; i < 93; ++i) cpu[i] = 2;
            if (mode == "host_fill_completed") emit("host_fill_end");
        }
        id<MTLSharedEvent> cpu_event = nil;
        std::thread dependency_waiter;
        if (mode.find("cpu_dependency_") == 0 || mode.find("gpu_") == 0) {
            cpu_event = [device newSharedEvent];
            if (!cpu_event) return 2;
            if (mode == "cpu_dependency_before") {
                dispatch_semaphore_t entered = dispatch_semaphore_create(0);
                dependency_waiter = std::thread([cpu_event, entered] { @autoreleasepool { cpu_wait(cpu_event, 1, entered); } });
                dispatch_semaphore_wait(entered, DISPATCH_TIME_FOREVER);
            } else if (mode == "cpu_dependency_completed") {
                cpu_signal(cpu_event, 1);
                if (!cpu_wait(cpu_event, 1)) return 2;
            } else if (mode == "cpu_dependency_unknown_after" || mode == "cpu_dependency_wait_during") cpu_signal(cpu_event, 1);
        }
        if (mode == "private") {
            id<MTLBuffer> private_buffer = [device newBufferWithLength:allocation.length options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> upload = [queue commandBuffer]; id<MTLBlitCommandEncoder> blit = [upload blitCommandEncoder];
            [blit copyFromBuffer:allocation sourceOffset:0 toBuffer:private_buffer destinationOffset:0 size:allocation.length];
            [blit endEncoding]; [upload commit]; [upload waitUntilCompleted];
            allocation = private_buffer; alias = allocation;
        }
        id<MTLFence> fence = nil;
        id<MTLCommandBuffer> delayed = nil;
        if (mode == "gpu_signal_completed" || mode == "gpu_signal_pending") {
            delayed = [queue commandBuffer];
            emit("gpu_event_signal", delayed, cpu_event, @{@"value":@1});
            [delayed encodeSignalEvent:cpu_event value:1];
            if (mode == "gpu_signal_completed") { [delayed commit]; [delayed waitUntilCompleted]; delayed = nil; }
        }
        if (mode == "external_completed" || mode == "external_pending" || mode == "external_discard") {
            delayed = external_fill(queue, allocation);
            if (mode == "external_completed") { [delayed commit]; [delayed waitUntilCompleted]; delayed = nil; }
            else if (mode == "external_discard") { emit("command_discard", delayed); delayed = nil; }
        }
        if (mode == "fence" || mode == "fence_transitive" || mode == "fence_reused" || mode == "crossqueue" || mode == "unordered_samequeue" || mode == "gpu_quiesce_cycle" || mode == "gpu_quiesce_ancestor") {
            bool fenced = mode.find("fence") == 0 || mode == "gpu_quiesce_cycle" || mode == "gpu_quiesce_ancestor";
            if (fenced) for (NSUInteger i = 64; i < 93; ++i) cpu[i] = 0;
            id<MTLComputePipelineState> initializer = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"initialize"] error:&error];
            if (!initializer) return 2;
            emit("pipeline", initializer, library, @{@"function":@"initialize", @"constants":@[]});
            if (fenced) fence = [device newFence];
            id<MTLCommandQueue> prior_queue = mode == "crossqueue" ? [device newCommandQueue] : queue;
            id<MTLCommandBuffer> prior = [prior_queue commandBuffer];
            id<MTLComputeCommandEncoder> prior_encoder = [prior computeCommandEncoder];
            emit("encoder", prior_encoder, prior, @{@"backend":@"mlx"});
            [prior_encoder setComputePipelineState:initializer]; emit("set_pipeline", prior_encoder, initializer);
            NSUInteger prior_offset = fenced ? 256 : 768;
            [prior_encoder setBuffer:allocation offset:prior_offset atIndex:0]; emit("set_buffer", prior_encoder, allocation, @{@"index":@0, @"offset":@(prior_offset)});
            emit("dispatch_begin", prior_encoder, nil, @{@"kind":@"threads", @"grid":@[@29,@1,@1], @"threads":@[@8,@1,@1]});
            [prior_encoder dispatchThreads:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)]; emit("dispatch_end", prior_encoder);
            if (fence) { emit("fence_update", prior_encoder, fence); [prior_encoder updateFence:fence]; }
            emit("encoder_end", prior_encoder); [prior_encoder endEncoding];
            if (mode == "fence_transitive" || mode == "fence_reused") {
                id<MTLFence> next = mode == "fence_reused" ? fence : [device newFence];
                id<MTLComputeCommandEncoder> middle = [prior computeCommandEncoder];
                emit("encoder", middle, prior, @{@"backend":@"mlx"});
                emit("fence_wait", middle, fence); [middle waitForFence:fence];
                emit("fence_update", middle, next); [middle updateFence:next];
                emit("encoder_end", middle); [middle endEncoding];
                fence = next;
            }
            if (mode == "gpu_quiesce_cycle") { [prior enqueue]; delayed = prior; }
            else if (mode == "gpu_quiesce_ancestor") delayed = prior;
            else if (fenced) [prior commit]; else delayed = prior;
        }
        id<MTLCommandBuffer> command = [queue commandBuffer];
        Method completion_method = nullptr, status_method = nullptr;
        if (mode.find("gpu_quiesce_") == 0) {
            deferred_command = command;
            completion_method = class_getInstanceMethod([command class], @selector(addCompletedHandler:));
            original_completion = reinterpret_cast<RegisterCompletion>(method_setImplementation(
                completion_method, reinterpret_cast<IMP>(defer_completion)));
            if (mode == "gpu_quiesce_timeout" || mode == "gpu_quiesce_error" ||
                mode == "gpu_quiesce_deadline_race" || mode == "gpu_quiesce_ancestor") {
                status_method = class_getInstanceMethod([command class], @selector(status));
                original_status = reinterpret_cast<ReadStatus>(method_setImplementation(
                    status_method, reinterpret_cast<IMP>(pending_status)));
            }
        }
        if (mode.find("request") == 0 || mode == "release_background" || mode == "release_prefill" || mode == "gpu_foreign_signal") {
            NSDictionary *context = @{@"id":mode == "release_background" ? @"background" : @"target", @"verified":@YES,
                                     @"phase":mode == "release_prefill" ? @"prefill" : @"decode",
                                     @"token_position":@3, @"batch_size":@1};
            if (mode == "request_unknown") context = @{@"id":@"target", @"verified":@YES};
            if (mode == "request_unattributed") context = @{@"verified":@NO};
            if (mode == "request_tls") {
                emit("request_begin", nil, nil, context);
                emit("command_buffer_new", command);
                emit("request_end");
            } else emit("request_context", command, nil, context);
        }
        if (mode == "command_wait") emit("unsupported", command, nil, @{@"reason":@"fixture external command-buffer wait"});
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        emit("encoder", encoder, command, @{@"backend":@"mlx", @"concurrent":@YES});
        if (mode == "request_phase_mixed")
            emit("request_context_encoder", encoder, nil, @{@"id":@"target", @"verified":@YES,
                @"phase":@"prefill", @"token_position":@3, @"batch_size":@1});
        if (mode == "request_repeat")
            emit("request_context_encoder", encoder, nil, @{@"id":@"target", @"verified":@YES,
                @"phase":@"decode", @"token_position":@3, @"batch_size":@1});
        [encoder setComputePipelineState:producer]; emit("set_pipeline", encoder, producer);
        id<MTLBuffer> binding_zero = allocation;
        NSUInteger binding_offset = 256;
        if (mode == "indirect") {
            id<MTLFunction> function = [library newFunctionWithName:@"producer" constantValues:constants error:&error];
            id<MTLArgumentEncoder> arguments = [function newArgumentEncoderWithBufferIndex:0];
            binding_zero = [device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
            if (!binding_zero) return 2;
            [arguments setArgumentBuffer:binding_zero offset:0];
            [arguments setBuffer:allocation offset:256 atIndex:0];
            binding_offset = 0;
            [encoder useResource:allocation usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
        [encoder setBuffer:binding_zero offset:binding_offset atIndex:0];
        emit("set_buffer", encoder, binding_zero, @{@"index":@0, @"offset":@(binding_offset)});
        [encoder setBuffer:alias offset:512 atIndex:1];
        if (mode != "missing_later_binding" && mode != "unused_flags_missing") emit("set_buffer", encoder, alias, @{@"index":@1, @"offset":@512});
        uint32_t add = 7; [encoder setBytes:&add length:sizeof(add) atIndex:2];
        if (mode != "missing_binding") emit("set_bytes", encoder, nil, @{@"index":@2}, &add, sizeof(add));
        [encoder setThreadgroupMemoryLength:32 atIndex:3]; emit("set_threadgroup", encoder, nil, @{@"index":@3, @"length":@32});
        id<MTLBuffer> large = nil;
        if (mode == "inactive_large" || mode == "activate_large") {
            large = [device newBufferWithLength:4 << 20 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            if (!large) return 2;
            memset(large.contents, 0x5a, large.length);
            [encoder setBuffer:large offset:0 atIndex:9]; emit("set_buffer", encoder, large, @{@"index":@9, @"offset":@0});
            [encoder setBytes:&add length:sizeof(add) atIndex:10]; emit("set_bytes", encoder, nil, @{@"index":@10}, &add, sizeof(add));
            [encoder setThreadgroupMemoryLength:16 atIndex:4]; emit("set_threadgroup", encoder, nil, @{@"index":@4, @"length":@16});
        }
        bool grouped = mode == "threadgroups";
        NSDictionary *dispatch = @{@"kind":grouped ? @"threadgroups" : @"threads", @"grid":@[@29,@1,@1], @"threads":grouped ? @[@1,@1,@1] : @[@8,@1,@1]};
        Method allocation_method = nullptr;
        if (mode == "fault_preimage" || mode == "fault_postimage") {
            fail_allocation = mode == "fault_preimage" ? 2 : 4;
            allocation_method = class_getInstanceMethod(object_getClass(device), @selector(newBufferWithLength:options:));
            original_allocate = reinterpret_cast<AllocateBuffer>(method_setImplementation(allocation_method, reinterpret_cast<IMP>(fault_allocate)));
        }
        if (mode == "unsafe_process") emit("unsupported", nil, nil, @{@"reason":@"fixture process dependency before dispatch"});
        if (mode == "arm") {
            emit("dispatch_begin", encoder, nil, dispatch);
            [encoder dispatchThreads:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)]; emit("dispatch_end", encoder);
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const char *path = getenv("METAL_XRAY_CAPTURE_ARM_FILE");
            if (!path || ![@"armed" writeToFile:[NSString stringWithUTF8String:path] atomically:YES encoding:NSUTF8StringEncoding error:&error]) return 2;
        }
        Method length_method = nullptr; IMP original_length = nullptr;
        if (mode == "residency_budget") {
            length_method = class_getInstanceMethod(object_getClass(allocation), @selector(length));
            original_length = method_setImplementation(length_method, reinterpret_cast<IMP>(inflated_length));
        }
        emit("dispatch_begin", encoder, nil, dispatch);
        if (length_method) method_setImplementation(length_method, original_length);
        if (grouped) [encoder dispatchThreadgroups:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        else [encoder dispatchThreads:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
        emit("dispatch_end", encoder);
        if (mode == "gpu_foreign_signal") {
            id<MTLCommandBuffer> foreign = [queue commandBuffer];
            emit("gpu_event_signal", foreign, cpu_event, @{@"value":@1});
            [foreign encodeSignalEvent:cpu_event value:1];
            [foreign commit]; [foreign waitUntilCompleted];
        }
        if (mode == "request_change")
            emit("request_context_encoder", encoder, nil, @{@"verified":@NO});
        if (mode == "request_phase_change")
            emit("request_context_encoder", encoder, nil, @{@"id":@"target", @"verified":@YES,
                @"phase":@"prefill", @"token_position":@3, @"batch_size":@1});
        if (mode == "cpu_dependency_before") {
            cpu_signal(cpu_event, 1);
            dependency_waiter.join();
        } else if (mode == "cpu_dependency_during") cpu_signal(cpu_event, 1);
        else if (mode == "cpu_dependency_wait_during") cpu_wait(cpu_event, 1);
        if (mode == "access_during") {
            emit("unsupported", nil, nil, @{@"scope":@"active", @"reason":@"fixture synchronous host access"});
            volatile uint32_t observed = cpu[0]; (void)observed;
        }
        if (mode == "external_during") delayed = external_fill([device newCommandQueue], allocation);
        if (mode == "reuse") {
            emit("allocation_reuse", allocation);
            for (NSUInteger i = 64; i < 93; ++i) cpu[i] = 2;
        }
        if (mode == "host_fill_before") emit("host_fill_end");
        if (mode == "host_fill_during") {
            emit("host_fill_begin");
            for (NSUInteger i = 64; i < 93; ++i) cpu[i] = 2;
            emit("host_fill_end");
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Bindings, inline bytes and dynamic threadgroup memory deliberately persist.
        [encoder setComputePipelineState:consumer]; emit("set_pipeline", encoder, consumer);
        emit("dispatch_begin", encoder, nil, dispatch);
        if (grouped) [encoder dispatchThreadgroups:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        else [encoder dispatchThreads:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
        emit("dispatch_end", encoder);
        if (mode == "fault_postimage") {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            add = 11;
            [encoder setBytes:&add length:sizeof(add) atIndex:2]; emit("set_bytes", encoder, nil, @{@"index":@2}, &add, sizeof(add));
            // Do not rebind the pipeline: restoration is observable in this dispatch.
            emit("dispatch_begin", encoder, nil, dispatch);
            [encoder dispatchThreads:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)]; emit("dispatch_end", encoder);
        }
        if (mode == "unsupported") emit("unsupported", encoder, nil, @{@"reason":@"fixture unsupported indirect resource"});
        if (fence) { emit("fence_wait", encoder, fence); [encoder waitForFence:fence]; }
        if (host_quiesce && mxray_capture_needs_host_quiesce() != 1) return 2;
        emit("encoder_end", encoder); [encoder endEncoding];
        bool already_committed = false;
        if (mode.find("gpu_quiesce_") == 0) {
            if (!deferred_completion) return 2;
            id<MTLCommandQueue> foreign_queue = mode == "gpu_quiesce_crossqueue" ? [device newCommandQueue] : queue;
            id<MTLCommandBuffer> foreign = [foreign_queue commandBuffer];
            if (mode == "gpu_quiesce_incoming_enqueued") [foreign enqueue];
            if (mode != "gpu_quiesce_unsubmitted" && mode != "gpu_quiesce_ancestor") {
                [command commit]; already_committed = true;
            }
            if (mode == "gpu_quiesce_later") {
                id<MTLComputeCommandEncoder> later = [foreign computeCommandEncoder];
                emit("encoder", later, foreign, @{@"backend":@"mlx"});
                [later setComputePipelineState:consumer]; emit("set_pipeline", later, consumer);
                [later setBuffer:allocation offset:256 atIndex:0]; emit("set_buffer", later, allocation, @{@"index":@0, @"offset":@256});
                [later setBuffer:alias offset:512 atIndex:1]; emit("set_buffer", later, alias, @{@"index":@1, @"offset":@512});
                add = 11;
                [later setBytes:&add length:sizeof(add) atIndex:2]; emit("set_bytes", later, nil, @{@"index":@2}, &add, sizeof(add));
                emit("dispatch_begin", later, nil, dispatch);
                [later dispatchThreads:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
                emit("dispatch_end", later); emit("encoder_end", later); [later endEncoding];
            }
            force_scheduled = mode == "gpu_quiesce_timeout" || mode == "gpu_quiesce_deadline_race";
            force_error = mode == "gpu_quiesce_error";
            force_committed = mode == "gpu_quiesce_ancestor";
            race_completion = mode == "gpu_quiesce_deadline_race";
            race_poll_ready.store(false, std::memory_order_relaxed);
            emit("gpu_event_signal", foreign, cpu_event, @{@"value":@1});
            if (race_probe.joinable()) race_probe.join();
            if (mode == "gpu_quiesce_deadline_race" && !race_fired) return 2;
            // The runtime must publish before this new signal can execute,
            // despite deliberately delayed Metal completion notification.
            bool expected = mode == "gpu_quiesce_success" || mode == "gpu_quiesce_crossqueue" || mode == "gpu_quiesce_later";
            std::string manifest = std::string(getenv("METAL_XRAY_CAPTURE_DIR")) + "/capture.json";
            if ((access(manifest.c_str(), F_OK) == 0) != expected) return 2;
            force_scheduled = false; force_error = false; force_committed = false;
            if (status_method) method_setImplementation(status_method, reinterpret_cast<IMP>(original_status));
            method_setImplementation(completion_method, reinterpret_cast<IMP>(original_completion));
            if (delayed) [delayed commit];
            [foreign encodeSignalEvent:cpu_event value:1];
            [foreign commit]; [foreign waitUntilCompleted];
            if (delayed) delayed = nil;
        }
        if (host_quiesce) {
            // These are the application's own close/submit/wait operations,
            // never performed by the runtime query while holding its lock.
            [command commit]; [command waitUntilCompleted]; already_committed = true;
            if (mxray_capture_needs_host_quiesce() != 0) return 2;
            emit("host_fill_begin");
            cpu[0] = 0xabcdef01u;
            emit("host_fill_end");
        }
        id<MTLCommandBuffer> continuation = nil;
        if (mode.find("continuation_") == 0) {
            id<MTLCommandQueue> continuation_queue = mode == "continuation_crossqueue" ? [device newCommandQueue] : queue;
            continuation = mode == "continuation_same" ? command : [continuation_queue commandBuffer];
            if (mode == "continuation_preenqueued") [continuation enqueue];
            if (mode == "continuation_committed" || mode == "continuation_preenqueued") {
                [command commit]; already_committed = true;
            }
            id<MTLComputeCommandEncoder> later = [continuation computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            emit("encoder", later, continuation, @{@"backend":@"mlx", @"concurrent":@YES});
            if (mode != "continuation_preenqueued") {
                [later setComputePipelineState:consumer]; emit("set_pipeline", later, consumer);
                [later setBuffer:allocation offset:256 atIndex:0]; emit("set_buffer", later, allocation, @{@"index":@0, @"offset":@256});
                [later setBuffer:alias offset:512 atIndex:1]; emit("set_buffer", later, alias, @{@"index":@1, @"offset":@512});
                add = 11;
                [later setBytes:&add length:sizeof(add) atIndex:2]; emit("set_bytes", later, nil, @{@"index":@2}, &add, sizeof(add));
                emit("dispatch_begin", later, nil, dispatch);
                [later dispatchThreads:MTLSizeMake(29,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
                emit("dispatch_end", later);
            }
            emit("encoder_end", later); [later endEncoding];
            // Queue order is reserved by enqueue(), not commit(). This empty
            // earlier pass must submit before waiting for the captured command.
            if (mode == "continuation_preenqueued") { [continuation commit]; continuation = nil; }
        }
        if (mode == "gpu_terminal" || mode == "gpu_terminal_wrong_value") {
            emit("gpu_event_signal", command, cpu_event, @{@"value":@1});
            [command encodeSignalEvent:cpu_event value:1];
            if (mode == "gpu_terminal") {
                dispatch_semaphore_t entered = dispatch_semaphore_create(0);
                dependency_waiter = std::thread([cpu_event, entered] { @autoreleasepool { cpu_wait(cpu_event, 1, entered); } });
                dispatch_semaphore_wait(entered, DISPATCH_TIME_FOREVER);
            } else cpu_wait(cpu_event, 2, nullptr, 0);
        } else if (mode == "cpu_dependency_unknown_after") cpu_wait(cpu_event, 1);
        if (mode == "external_same_command") {
            emit("external_command", command);
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit fillBuffer:allocation range:NSMakeRange(768, 116) value:0];
            [blit endEncoding];
        }
        if (mode == "command_signal") emit("unsupported", command, nil, @{@"reason":@"fixture external command-buffer signal"});
        if (delayed) [delayed commit];
        if (mode == "release_discard") {
            emit("unsupported", command, nil, @{@"reason":@"fixture discarding uncommitted command"});
            emit("command_discard", command);
        } else {
            if (!already_committed) [command commit];
            [command waitUntilCompleted];
        }
        // Rejected successors still run safely: commit only after the original
        // completes, so failure assertions never depend on a real GPU race.
        if (continuation && continuation != command) { [continuation commit]; [continuation waitUntilCompleted]; }
        if (delayed) [delayed waitUntilCompleted];
        if (deferred_completion) {
            deferred_completion(command);
            deferred_completion = nil; deferred_command = nil;
        }
        if (dependency_waiter.joinable()) dependency_waiter.join();
        if (allocation_method) method_setImplementation(allocation_method, reinterpret_cast<IMP>(original_allocate));
        bool ok = mode == "release_discard" || command.status == MTLCommandBufferStatusCompleted;
        if (host_quiesce) ok = ok && cpu[0] == 0xabcdef01u;
        if (large) {
            const uint32_t *contents = static_cast<const uint32_t *>(large.contents);
            for (NSUInteger i = 0; i < large.length / sizeof(uint32_t); ++i)
                ok = ok && contents[i] == 0x5a5a5a5au + (mode == "activate_large" && i < 29 ? 1u : 0u);
        }
        if (bfloat_lanes) {
            NSUInteger stride = bfloat_lanes == 3 ? 4 : bfloat_lanes;
            const uint16_t *a = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(allocation.contents) + 256);
            const uint16_t *b = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(allocation.contents) + 512);
            for (NSUInteger i = 0; i < 29; ++i) {
                ok = ok && a[i] == bfloat_bits(float(8 + 3 * i));
                for (NSUInteger lane = 0; lane < bfloat_lanes; ++lane)
                    ok = ok && b[stride * i + lane] == bfloat_bits(float((8 + 3 * i) * 3 + 7));
                if (bfloat_lanes == 3) ok = ok && b[stride * i + 3] == 0x1234u;
            }
        }
        if (mode == "release_discard" || mode == "zero_oracle") {
            for (NSUInteger i = 64; i < 93; ++i) ok = ok && cpu[i] == 1;
            for (NSUInteger i = 128; i < 157; ++i) ok = ok && cpu[i] == 0x10203040u;
        } else if (mode != "private" && !bfloat_lanes) {
            cpu = static_cast<uint32_t *>(allocation.contents);
            for (uint32_t i = 0; i < 29; ++i) {
                uint32_t produced = ((mode == "reuse" || mode.find("host_fill_") == 0) ? 2 : 1) + (mode == "arm" ? 2 : 1) * (i * factor + 7u);
                ok = ok && cpu[64+i] == produced && static_cast<uint32_t *>(alias.contents)[128+i] == produced * factor + add;
            }
            ok = ok && cpu[63] == 0x10203040u && cpu[93] == 0x10203040u && cpu[157] == 0x10203040u;
        }
        if (mode.find("release") != 0) result(@{@"ok":@(ok), @"device":device.name});
        // no-copy buffers retain these bytes until their final GPU use and runtime completion.
        if (external) { alias = nil; allocation = nil; free(external); }
        return ok ? 0 : 1;
    }
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc > 1 && std::string(argv[1]) == "request_select") {
            char background[] = "release_background"; char *args[] = {argv[0], background};
            if (run_fixture(2, args)) return 2;
            char target[] = "request"; args[1] = target;
            return run_fixture(2, args);
        }
        if (argc > 1 && std::string(argv[1]) == "request_phase_select") {
            char prefill[] = "release_prefill"; char *args[] = {argv[0], prefill};
            if (run_fixture(2, args)) return 2;
            char target[] = "request"; args[1] = target;
            return run_fixture(2, args);
        }
        if (argc > 1 && std::string(argv[1]) == "prearm_release") {
            const char *arm = getenv("METAL_XRAY_CAPTURE_ARM_FILE");
            if (!arm || access(arm, F_OK) == 0) return 2;
            char warm_mode[] = "release_warmup";
            char *warm_args[] = {argv[0], warm_mode};
            for (int i = 0; i < 4; ++i) {
                int status = run_fixture(2, warm_args);
                if (status || lifetime_probe != nil) {
                    result(@{@"ok":@NO, @"error":@"completed prearm allocation remains retained"});
                    return 1;
                }
            }
            if (![@"armed" writeToFile:[NSString stringWithUTF8String:arm] atomically:YES encoding:NSUTF8StringEncoding error:nil]) return 2;
            char capture_mode[] = "release";
            char *capture_args[] = {argv[0], capture_mode};
            int status = run_fixture(2, capture_args);
            bool released = lifetime_probe == nil;
            result(@{@"ok":@(status == 0 && released), @"allocation_released":@(released)});
            return status || !released ? 1 : 0;
        }
        int status = run_fixture(argc, argv);
        if (argc > 1 && std::string(argv[1]).find("release") == 0) {
            bool released = lifetime_probe == nil;
            result(@{@"ok":@(status == 0 && released), @"allocation_released":@(released)});
            if (!released) return 1;
        }
        return status;
    }
}
