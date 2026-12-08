// Real MLX backend integration, including completed warmup event dependencies
// and terminal GPU signal/CPU observation after a bounded capture window.
// Build the isolated source copy in Release, MLX_METAL_JIT=ON. Link this program
// to that build's mlx target (add_executable + target_link_libraries(... mlx)).
// Capture: METAL_XRAY_CAPTURE_MATCH=mxray_mlx_add
//          METAL_XRAY_CAPTURE_DISPATCHES=2, plus runtime library/output env vars.
// A preceding encoder adds 10, with its original same-queue fence retained.
// Two captured kernels then mutate an offset view of an allocator-backed MLX
// array inside ConcurrentContext (serialized diagnostic, not production timing).
// The 64-byte allocation uses MLX's small-buffer heap on non-VM devices. Untouched
// bytes and dependencies are part of the full-allocation oracle.
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#ifdef MXRAY_REQUEST_STANDALONE
#define MXRAY_REQUEST_IMPLEMENTATION
#endif
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/event.h"

int main(int argc, char** argv) {
  using namespace mlx::core;
  auto pool = metal::new_scoped_memory_pool();
  auto& device = metal::device(mlx::core::Device::gpu);
  {
    // Exercise a cache reuse before capture, which must remain supported.
    array recycled(allocator::malloc(16 * sizeof(uint32_t)), Shape{16}, uint32);
  }
  array allocation(allocator::malloc(16 * sizeof(uint32_t)), Shape{16}, uint32);
  array view(Shape{8}, uint32, nullptr, {});
  view.copy_shared_buffer(allocation, Strides{1}, allocation.flags(), 8, 1);
  auto* values = allocation.data<uint32_t>();
  for (uint32_t i = 0; i < 16; ++i) values[i] = 100 + i;
  std::string shader_source = R"MSL(
#include <metal_stdlib>
using namespace metal;
// Non-ASCII input bytes interpreted by MLX's NSString conversion: café / π / ≥.
kernel void mxray_mlx_seed(device uint* values [[buffer(0)]],
                          uint gid [[thread_position_in_grid]]) {
  values[gid] += 10;
}
constant uint delta [[function_constant(7)]];
kernel void mxray_mlx_add(device uint* values [[buffer(0)]],
                         constant uint& count [[buffer(1)]],
                         threadgroup uint* scratch [[threadgroup(2)]],
                         uint gid [[thread_position_in_grid]]) {
  if (gid < count) {
    scratch[0] = values[gid] + delta;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    values[gid] = scratch[0];
  }
}
)MSL";
  // MLX passes c_str() to NSString, so this invalid suffix must never compile.
  shader_source.push_back('\0');
  shader_source += "#error suffix_after_nul_must_not_reach_metal\n";
  auto library = device.get_library("mxray_mlx_fixture", [&] { return shader_source; });
  auto effective_source = NS::String::string(shader_source.c_str(), NS::ASCIIStringEncoding);
  std::cout << "effective-source-hex=";
  constexpr char digits[] = "0123456789abcdef";
  for (auto p = reinterpret_cast<const unsigned char*>(effective_source->utf8String()); *p; ++p) {
    std::cout << digits[*p >> 4] << digits[*p & 15];
  }
  std::cout << '\n';
  auto seed = device.get_kernel("mxray_mlx_seed", library);
  uint32_t one = 1, two = 2;
  auto first = device.get_kernel("mxray_mlx_add", library, "mxray_mlx_add_one",
                                {{&one, MTL::DataType::DataTypeUInt, 7}});
  auto second = device.get_kernel("mxray_mlx_add", library, "mxray_mlx_add_two",
                                 {{&two, MTL::DataType::DataTypeUInt, 7}});
  Event completion(Stream(0, mlx::core::Device::gpu));
  completion.cast<metal::EventImpl>().signal(1);
  completion.set_value(1);
  completion.wait();
  {
    metal::CommandEncoder warmup(device, 0, device.residency_sets());
    warmup.wait_event(completion, 1);
    warmup.signal_event(completion, 2);
    warmup.synchronize();
  }
  completion.set_value(2);
  completion.wait();
  metal::CommandEncoder encoder(device, 0, device.residency_sets());
  encoder.set_compute_pipeline_state(seed);
  encoder.set_output_array(allocation, 0);
  encoder.dispatch_threads(MTL::Size(16, 1, 1), MTL::Size(1, 1, 1));
  encoder.end_encoding();
  {
    auto concurrent = encoder.start_concurrent();
    encoder.set_compute_pipeline_state(first);
    encoder.set_output_array(view, 0, sizeof(uint32_t));
    encoder.set_vector_bytes(std::vector<uint32_t>{8}, 1);
    encoder.set_threadgroup_memory_length(16, 2);
    if (argc == 2 && std::strcmp(argv[1], "late-unsafe") == 0) {
      mxray_mlx::unsafe_process("fixture late CPU dependency");
    }
    encoder.dispatch_threads(MTL::Size(8, 1, 1), MTL::Size(1, 1, 1));
    if (argc == 2 && std::strcmp(argv[1], "midwindow-wait") == 0) {
      completion.wait();
    }
    encoder.barrier();
    encoder.set_compute_pipeline_state(second);
    uint32_t count = 8;
    encoder.set_bytes(&count, 1, 1);
    encoder.dispatch_threadgroups(MTL::Size(8, 1, 1), MTL::Size(1, 1, 1));
  }
  const bool continue_after_capture =
      argc == 2 && std::strcmp(argv[1], "continuations") == 0;
  if (continue_after_capture) {
    // A later encoder on the SAME command buffer must wait on the captured
    // encoder's output fence. Its writes are outside the captured postimage.
    encoder.end_encoding();
    encoder.set_compute_pipeline_state(seed);
    encoder.set_output_array(allocation, 0);
    encoder.dispatch_threads(MTL::Size(16, 1, 1), MTL::Size(1, 1, 1));
    encoder.end_encoding();
  }
  encoder.signal_event(completion, 3);
  encoder.commit();
  if (continue_after_capture) {
    // commit() creates a new command buffer on this encoder's existing queue.
    // MLX preserves the output-fence map, including transitive predecessors.
    encoder.set_compute_pipeline_state(seed);
    encoder.set_output_array(allocation, 0);
    encoder.dispatch_threads(MTL::Size(16, 1, 1), MTL::Size(1, 1, 1));
    encoder.end_encoding();
  }
  completion.set_value(3);
  completion.wait();
  encoder.synchronize();
  for (uint32_t i = 0; i < 16; ++i) {
    auto expected = 110 + i + (i >= 2 && i < 10 ? 3 : 0) +
        (continue_after_capture ? 20 : 0);
    if (values[i] != expected) {
      std::cerr << "MLX fixture mismatch at " << i << '\n';
      return 3;
    }
  }
  auto* metal_buffer = static_cast<const MTL::Buffer*>(allocation.buffer().ptr());
  std::cout << "MLX two-dispatch allocation result verified; heap-backed="
            << (metal_buffer->heap() != nullptr) << '\n';
  return 0;
}
