#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ >= 320
#define COUNT 1024
#else
#define COUNT 128
#endif
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float a[COUNT];
    a[t]=o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i]=a[(t+1)%128];
}
