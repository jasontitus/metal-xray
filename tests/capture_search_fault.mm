#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <cstdlib>
#include <cstring>

// Test-process-only faults in an otherwise real Metal execution. No capture or
// replay production code reads these environment variables or installs hooks.
namespace {
using Commit = void (*)(id, SEL);
using Start = CFTimeInterval (*)(id, SEL);
using MakeEncoder = id (*)(id, SEL);
using SetBuffer = void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger);
Commit original_commit;
Start original_start;
MakeEncoder original_make_encoder;
SetBuffer original_set_buffer;
NSUInteger submissions = 0, target = 0;
bool corrupt_bytes = false;
char submission_key, injected_key, owner_command_key, bound_buffer_key;

id make_encoder(id self, SEL selector) {
    id encoder = original_make_encoder(self, selector);
    if (encoder) {
        objc_setAssociatedObject(encoder, &owner_command_key, self, OBJC_ASSOCIATION_ASSIGN);
    }
    return encoder;
}

void commit(id self, SEL selector) {
    // Only count replay compute command buffers that bound buffer(0); paravirtualized
    // macOS CI GPUs submit internal driver command buffers during pipeline setup.
    if (objc_getAssociatedObject(self, &bound_buffer_key) != nil) {
        objc_setAssociatedObject(self, &submission_key, @(++submissions), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    original_commit(self, selector);
}

void set_buffer(id self, SEL selector, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
    if (buffer && index == 0) {
        id command = objc_getAssociatedObject(self, &owner_command_key);
        if (command) {
            objc_setAssociatedObject(command, &bound_buffer_key, buffer, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
    }
    original_set_buffer(self, selector, buffer, offset, index);
}

CFTimeInterval start(id self, SEL selector) {
    CFTimeInterval actual = original_start(self, selector);
    if ([objc_getAssociatedObject(self, &submission_key) unsignedIntegerValue] != target) return actual;
    if (!corrupt_bytes) return 0;
    if (!objc_getAssociatedObject(self, &injected_key)) {
        id<MTLBuffer> target_buffer = objc_getAssociatedObject(self, &bound_buffer_key);
        if (!target_buffer || !target_buffer.contents || !target_buffer.length) abort();
        static_cast<uint8_t *>(target_buffer.contents)[0] ^= 1;
        objc_setAssociatedObject(self, &injected_key, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return actual;
}
}

__attribute__((constructor)) static void install_search_fault() {
    @autoreleasepool {
        const char *position = getenv("METAL_XRAY_TEST_FAULT_SUBMISSION");
        if (!position) return;
        target = strtoul(position, nullptr, 10);
        const char *kind = getenv("METAL_XRAY_TEST_FAULT_KIND");
        corrupt_bytes = kind && strcmp(kind, "mismatch") == 0;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        Method commit_method = class_getInstanceMethod(object_getClass(command), @selector(commit));
        Method start_method = class_getInstanceMethod(object_getClass(command), @selector(GPUStartTime));
        Method encoder_method = class_getInstanceMethod(object_getClass(command), @selector(computeCommandEncoder));
        Method buffer_method = class_getInstanceMethod(object_getClass(encoder), @selector(setBuffer:offset:atIndex:));
        if (!target || !commit_method || !start_method || !encoder_method || !buffer_method) abort();
        original_commit = reinterpret_cast<Commit>(method_setImplementation(commit_method, reinterpret_cast<IMP>(commit)));
        original_start = reinterpret_cast<Start>(method_setImplementation(start_method, reinterpret_cast<IMP>(start)));
        original_make_encoder = reinterpret_cast<MakeEncoder>(method_setImplementation(encoder_method, reinterpret_cast<IMP>(make_encoder)));
        original_set_buffer = reinterpret_cast<SetBuffer>(method_setImplementation(buffer_method, reinterpret_cast<IMP>(set_buffer)));
        [encoder endEncoding];
    }
}
