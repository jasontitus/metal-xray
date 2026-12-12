#include <metal_stdlib>
using namespace metal;
constant bool flag [[function_constant(0)]];
kernel void k(device float* o [[buffer(0)]], device float* a [[buffer(1),function_constant(flag)]],uint i [[thread_position_in_grid]]) {
 o[i]=flag?a[i]:1.0f;
}
