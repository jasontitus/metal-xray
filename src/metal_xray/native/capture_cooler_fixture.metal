#include <metal_stdlib>
using namespace metal;
constant bool enabled [[function_constant(7)]];
constant int fixture_bias [[function_constant(8)]];
kernel void capture_cooler_fixture(device const uint *input [[buffer(0)]],
                                   device uint *output [[buffer(1)]],
                                   constant uint &increment [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid < 4) output[gid] = enabled ? input[gid] + uint(fixture_bias) + increment : 0;
}

kernel void capture_cooler_initialize(device uint *output [[buffer(0)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid < 4) output[gid] = gid + 1;
}
