// Source-instrumented MLX capture adapter. This is not an interposer.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <tuple>
#include <unordered_set>

// The generated copy includes capture_hook.h before this file.
namespace mxray_mlx {
inline bool enabled() {
  static const bool value = std::getenv("METAL_XRAY_CAPTURE_LIBRARY") != nullptr;
  return value;
}
inline std::atomic<const char*> unsafe_reason{nullptr};
inline std::string quote(const std::string& value) {
  std::string result = "\"";
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') {
      result += '\\';
      result += char(c);
    } else if (c < 32) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 15];
    } else {
      result += char(c);
    }
  }
  result += '"';
  return result;
}
inline void event(const char* name, const void* object,
                  const void* related = nullptr, const char* json = nullptr,
                  const void* bytes = nullptr, size_t length = 0) {
  if (enabled()) mxray_event(name, object, related, json, bytes, length);
}
// Synchronous CPU event operations have bounded lifetime, unlike unknown writers.
// The runtime validates event/value provenance for read-only terminal observers.
class CpuDependencyScope {
 public:
  CpuDependencyScope(const void* object, const char* kind, uint64_t value)
      : object_(object) {
    if (!enabled()) return;
    payload_ = "{\"kind\":" + quote(kind) +
        ",\"value\":" + std::to_string(value) + "}";
    event("cpu_dependency_begin", object_, nullptr, payload_.c_str());
  }
  ~CpuDependencyScope() {
    if (enabled()) event("cpu_dependency_end", object_, nullptr, payload_.c_str());
  }
  CpuDependencyScope(const CpuDependencyScope&) = delete;
  CpuDependencyScope& operator=(const CpuDependencyScope&) = delete;
 private:
  const void* object_;
  std::string payload_;
};
inline void gpu_event_signal(const void* command, const void* shared_event,
                             uint64_t value) {
  if (!enabled()) return;
  auto json = "{\"value\":" + std::to_string(value) + "}";
  event("gpu_event_signal", command, shared_event, json.c_str());
}
inline void unsupported(const void* encoder, const char* reason) {
  if (!enabled()) return;
  auto json = "{\"reason\":" + quote(reason) + "}";
  event("unsupported", encoder, nullptr, json.c_str());
}
// Dependencies which may precede encoder creation poison subsequent encoders too.
inline void unsafe_process(const char* reason) {
  if (!enabled()) return;
  unsafe_reason.store(reason, std::memory_order_relaxed);
  unsupported(nullptr, reason);
}
inline void encoder(const void* enc, const void* buffer) {
  if (!enabled()) return;
  event("encoder", enc, buffer, "{\"backend\":\"mlx\"}");
  if (auto reason = unsafe_reason.load(std::memory_order_relaxed)) {
    unsupported(enc, reason);
  }
}
inline void buffer(const void* enc, const void* buf, long long offset, int index) {
  if (!enabled()) return;
  auto json = "{\"index\":" + std::to_string(index) +
      ",\"offset\":" + std::to_string(offset) + "}";
  event("set_buffer", enc, buf, json.c_str());
}
inline void bytes(const void* enc, const void* data, size_t size, int index) {
  if (!enabled()) return;
  auto json = "{\"index\":" + std::to_string(index) + "}";
  event("set_bytes", enc, nullptr, json.c_str(), data, size);
}
inline void threadgroup(const void* enc, size_t size, int index) {
  if (!enabled()) return;
  auto json = "{\"index\":" + std::to_string(index) +
      ",\"length\":" + std::to_string(size) + "}";
  event("set_threadgroup", enc, nullptr, json.c_str());
}
template <class Size>
inline void dispatch(const void* enc, const char* kind, Size grid, Size threads) {
  if (!enabled()) return;
  if (auto reason = unsafe_reason.load(std::memory_order_relaxed)) {
    unsupported(enc, reason);
  }
  auto triple = [](Size value) {
    return "[" + std::to_string(value.width) + "," +
        std::to_string(value.height) + "," + std::to_string(value.depth) + "]";
  };
  auto json = "{\"kind\":" + quote(kind) + ",\"grid\":" + triple(grid) +
      ",\"threads\":" + triple(threads) + "}";
  event("dispatch_begin", enc, nullptr, json.c_str());
}
inline void library_file(const void* lib, const char* path) {
  if (!enabled() || !lib) return;
  auto json = "{\"path\":" +
      quote(std::filesystem::absolute(path).lexically_normal().string()) + "}";
  event("library_file", lib, nullptr, json.c_str());
}
inline void library_source(const void* lib, const char* effective_utf8,
                           unsigned long version, int math_mode) {
  if (!enabled()) return;
  // These are the UTF-8 bytes of the NSString actually passed to Metal, after
  // MLX's original ASCII/C-string conversion (including its NUL truncation).
  if (!effective_utf8) {
    unsafe_process("MLX effective Metal library source has no UTF-8 representation");
    return;
  }
  const char* mode = math_mode == 0 ? "safe" : math_mode == 1 ? "relaxed" : "fast";
  auto json = "{\"language_version\":" + std::to_string(version) +
      ",\"math_mode\":" + quote(mode) + "}";
  event("library_source", lib, nullptr, json.c_str(), effective_utf8,
        std::strlen(effective_utf8));
}
// Metal MTLDataType scalar ABI. Vectors/matrices/aggregates are intentionally
// unsupported: do not guess their host padding or read beyond the supplied value.
inline size_t constant_size(unsigned long type) {
  switch (type) {
    case 3: case 29: case 33: return 4; // float, int, uint
    case 16: case 37: case 41: return 2; // half, short, ushort
    case 45: case 49: case 53: return 1; // char, uchar, bool
    case 81: case 85: return 8; // long, ulong
    default: return 0;
  }
}
template <class Constants>
inline void pipeline(const void* state, const void* lib, const std::string& name,
                     const Constants& constants, bool linked) {
  if (!enabled()) return;
  std::string json = "{\"function\":" + quote(name) + ",\"constants\":[";
  const char* unsupported_reason = linked ? "MLX linked functions are unsupported" : nullptr;
  std::unordered_set<unsigned long> indices;
  bool first = true;
  constexpr char hex[] = "0123456789abcdef";
  for (auto [value, type, index] : constants) {
    auto size = constant_size(static_cast<unsigned long>(type));
    if (!size || !value || !indices.insert(index).second) {
      unsupported_reason = "MLX function constant type, pointer or duplicate index unsupported";
      break;
    }
    if (!first) json += ',';
    first = false;
    json += "{\"index\":" + std::to_string(index) + ",\"type\":" +
        std::to_string(static_cast<unsigned long>(type)) + ",\"hex\":\"";
    auto data = static_cast<const unsigned char*>(value);
    for (size_t i = 0; i < size; ++i) {
      json += hex[data[i] >> 4];
      json += hex[data[i] & 15];
    }
    json += "\"}";
  }
  json += ']';
  if (unsupported_reason) json += ",\"unsupported\":" + quote(unsupported_reason);
  json += '}';
  event("pipeline", state, lib, json.c_str());
}
} // namespace mxray_mlx
