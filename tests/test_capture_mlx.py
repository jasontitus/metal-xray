"""Host ABI regressions and an opt-in source-only, real-Metal MLX integration.

Set MLX_CAPTURE_SOURCE_ROOT for reviewed source (the local checkout is detected).
METAL_XRAY_TEST_MLX_GPU=1 enables the bounded 14-TU dead-stripped fixture, not an
engine/model build. MLX_CAPTURE_METAL_CPP selects metal-cpp headers;
MLX_CAPTURE_FMT_INCLUDE selects fmt 12 headers (otherwise pkg-config is used).
Unchanged source is read-only; transformed files, objects and bundles are private.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest

from metal_xray import capture_mlx, capture_mlx_serve


_SOURCE_ENV = os.environ.get("MLX_CAPTURE_SOURCE_ROOT", "").strip()
_SOURCE = Path(_SOURCE_ENV) if _SOURCE_ENV else Path("/nonexistent/mlx-capture-source-root")
_SUPPORT = Path(capture_mlx.__file__).parent / "native" / "capture_mlx_support.h"


def _body(text: str, signature: str) -> str:
    start = text.index("{", text.index(signature))
    depth = 1
    end = start + 1
    while depth:
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
        end += 1
    return text[start:end]


_PREAMBLE = r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <unordered_set>
static int gpu_value = 0;
static int byte_calls = 0;
static int buffer_calls = 0;
static int pipeline_calls = 0;
static int threadgroup_calls = 0;
void mxray_event(const char*, const void*, const void*, const char*, const void*, size_t);
'''
_SINK = r'''
void mxray_event(const char* event, const void* object, const void* related,
                 const char* json, const void* bytes, size_t length) {
  std::string hex;
  constexpr char digits[] = "0123456789abcdef";
  for (size_t i = 0; i < length; ++i) {
    auto c = static_cast<const unsigned char*>(bytes)[i];
    hex += digits[c >> 4]; hex += digits[c & 15];
  }
  std::printf("{\"event\":%s,\"object\":%llu,\"related\":%llu,\"json\":%s,"
              "\"hex\":%s,\"gpu\":%d}\n",
              mxray_mlx::quote(event).c_str(),
              (unsigned long long)(uintptr_t)object,
              (unsigned long long)(uintptr_t)related,
              json ? json : "null", mxray_mlx::quote(hex).c_str(), gpu_value);
}
'''


class _HostCompiler(unittest.TestCase):
    def compile(self, source: str, directory: Path) -> Path:
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("C++ host compiler is unavailable")
        cpp = directory / "fixture.cpp"
        cpp.write_text(source)
        binary = directory / "fixture"
        result = subprocess.run(
            [compiler, "-std=c++17", str(cpp), "-o", str(binary)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return binary

    def run_fixture(self, binary: Path, enabled: bool = True) -> list[dict]:
        env = dict(os.environ)
        env.pop("METAL_XRAY_CAPTURE_LIBRARY", None)
        if enabled:
            # This fixture supplies its own synchronous ABI sink, not a runtime.
            env["METAL_XRAY_CAPTURE_LIBRARY"] = "host-fixture"
        result = subprocess.run([str(binary)], env=env, capture_output=True,
                                text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()]


class TestMLXAdapterABI(_HostCompiler):
    def test_exact_constants_bytes_metadata_and_sticky_dependencies(self) -> None:
        source = _PREAMBLE + f"\n#include {json.dumps(str(_SUPPORT))}\n" + _SINK + r'''
int main() {
  void* lib = reinterpret_cast<void*>(101);
  void* pso = reinterpret_cast<void*>(102);
  void* enc = reinterpret_cast<void*>(103);
  void* cb = reinterpret_cast<void*>(104);
  void* buf = reinterpret_cast<void*>(105);
  std::string code = "kernel void quoted_name() {}\n";
  mxray_mlx::library_source(lib, code.c_str(), 196610, 1);
  mxray_mlx::library_file(lib, "a quoted \"library\".metallib");
  uint32_t value = 0x12345678;
  bool flag = true;
  using Constant = std::tuple<const void*, unsigned long, unsigned long>;
  std::vector<Constant> constants{{&value, 33, 7}, {&flag, 53, 9}};
  mxray_mlx::pipeline(pso, lib, "name\"\\\n", constants, false);
  mxray_mlx::encoder(enc, cb);
  mxray_mlx::buffer(enc, buf, 24, 3);
  mxray_mlx::buffer(enc, nullptr, 0, 3);
  mxray_mlx::bytes(enc, &value, sizeof(value), 4);
  value = 0;
  mxray_mlx::threadgroup(enc, 96, 2);
  // Invalid type must not cause a read from this intentionally invalid pointer.
  std::vector<Constant> unknown{{reinterpret_cast<void*>(1), 999, 0}};
  mxray_mlx::pipeline(pso, lib, "unsupported_type", unknown, false);
  mxray_mlx::pipeline(pso, lib, "linked", constants, true);
  std::vector<Constant> duplicate{{&value, 33, 7}, {&value, 33, 7}};
  mxray_mlx::pipeline(pso, lib, "duplicate", duplicate, false);
  struct Size { size_t width, height, depth; };
  Size size{1, 1, 1};
  mxray_mlx::dispatch(enc, "threads", size, size);
  mxray_mlx::event("dispatch_end", enc);
  mxray_mlx::unsafe_process("dependency before next encoder");
  mxray_mlx::dispatch(enc, "threads", size, size);
  mxray_mlx::encoder(reinterpret_cast<void*>(106), cb);
}
'''
        with tempfile.TemporaryDirectory() as temp:
            binary = self.compile(source, Path(temp))
            records = self.run_fixture(binary)
            self.assertEqual(self.run_fixture(binary, enabled=False), [])
        self.assertEqual(records[0]["hex"], b"kernel void quoted_name() {}\n".hex())
        self.assertEqual(records[0]["json"], {"language_version": 196610, "math_mode": "relaxed"})
        self.assertTrue(Path(records[1]["json"]["path"]).is_absolute())
        self.assertEqual(Path(records[1]["json"]["path"]).name, 'a quoted "library".metallib')
        pipeline = records[2]
        self.assertEqual((pipeline["object"], pipeline["related"]), (102, 101))
        self.assertEqual(pipeline["json"], {
            "function": 'name"\\\n', "constants": [
                {"index": 7, "type": 33, "hex": "78563412"},
                {"index": 9, "type": 53, "hex": "01"},
            ],
        })
        self.assertEqual(records[3]["related"], 104)
        self.assertEqual(records[4]["json"], {"index": 3, "offset": 24})
        self.assertEqual(records[5]["related"], 0)
        self.assertEqual(records[6]["hex"], "78563412")
        self.assertEqual(records[7]["json"], {"index": 2, "length": 96})
        for record in records[8:11]:
            self.assertIn("unsupported", record["json"])
        self.assertEqual(records[-5]["object"], 0)
        self.assertEqual(records[-4]["event"], "unsupported")
        self.assertEqual(records[-4]["object"], 103)
        self.assertEqual(records[-3]["event"], "dispatch_begin")
        self.assertEqual(records[-1]["event"], "unsupported")
        self.assertEqual(records[-1]["object"], 106)


def _is_accessible_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


@unittest.skipUnless(bool(_SOURCE_ENV) and _is_accessible_file(_SOURCE / "mlx/scheduler.cpp"),
                     "reviewed MLX source checkout unavailable; set MLX_CAPTURE_SOURCE_ROOT")
class TestMLXRequestWorkers(_HostCompiler):
    def test_unicode_include_and_queued_request_phase_ownership(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mlx-请求-") as temp:
            root = Path(temp)
            hook = root / "捕获.h"
            hook.write_text("#pragma once\nstatic const int unicode_hook_loaded = 73;\n")
            overlay = capture_mlx.instrumentation(_SOURCE, str(hook))
            support = root / "capture_mlx_support.h"
            support.write_text(overlay["mlx/backend/metal/capture_mlx_support.h"])
            (root / "capture_request.h").write_text(
                overlay["mlx/backend/metal/capture_request.h"])
            enqueue = _body(overlay["mlx/scheduler.cpp"], "void Scheduler::enqueue(")
            source = (_PREAMBLE + "\n#define MXRAY_REQUEST_IMPLEMENTATION\n#include " +
                      json.dumps(str(support), ensure_ascii=False) + "\n" + _SINK + r'''
#include <functional>
#include <memory>
#include <thread>
using Stream = int;
struct Error {
  bool valid() const { return false; }
  void set_message(std::shared_ptr<std::string>) { std::abort(); }
};
struct Thread {
  Error error;
  std::vector<std::function<void()>> tasks;
  void enqueue(std::function<void()> task) { tasks.push_back(std::move(task)); }
};
struct Scheduler {
  Thread worker;
  Thread& get_thread(Stream) { return worker; }
  void enqueue(Stream s, std::function<void()> task);
};
void Scheduler::enqueue(Stream s, std::function<void()> task)
''' + enqueue + r'''
int main() {
  if (unicode_hook_loaded != 73) return 1;
  Scheduler scheduler;
  auto work = [] {
    void *cb = reinterpret_cast<void*>(104), *enc = reinterpret_cast<void*>(103);
    mxray_mlx::encoder(enc, cb);
    struct Size { size_t width, height, depth; };
    mxray_mlx::dispatch(enc, "threads", Size{1,1,1}, Size{1,1,1});
  };
  const unsigned char id[] = "request-\"\\\n";
  mxray_request_begin(id, sizeof(id)-1, "prefill", 0, 0, 1);
  scheduler.enqueue(0, work);
  mxray_request_end();
  mxray_request_begin(id, sizeof(id)-1, "decode", 7, 12, 1);
  scheduler.enqueue(0, work);
  mxray_request_end();
  scheduler.enqueue(0, work); // background queued after the request is gone
  std::thread worker([&] {
    const unsigned char other[] = "unrelated-worker";
    mxray_request_begin(other, sizeof(other)-1, "decode", 99, 0, 1);
    for (auto& task : scheduler.worker.tasks) task();
    mxray_request_bind(reinterpret_cast<void*>(105), 0); // restored, not leaked
    mxray_request_end();
  });
  worker.join();
}
''')
            binary = self.compile(source, root)
            events = self.run_fixture(binary)
            self.assertEqual(self.run_fixture(binary, enabled=False), [])
        contexts = [e["json"] for e in events if e["event"] == "request_context"]
        self.assertEqual(contexts, [
            {"verified": True, "id": 'request-"\\\n', "phase": "prefill", "batch_size": 1},
            {"verified": True, "id": 'request-"\\\n', "phase": "decode", "batch_size": 1,
             "token_position": 7, "cache": {"cached_tokens": 12}},
            {"verified": False},
            {"verified": True, "id": "unrelated-worker", "phase": "decode", "batch_size": 1,
             "token_position": 99, "cache": {"cached_tokens": 0}},
        ])
        validations = [e["json"] for e in events if e["event"] == "request_context_encoder"]
        self.assertEqual(validations, contexts[:3])


def _has_mlx_source() -> bool:
    return bool(_SOURCE_ENV) and _is_accessible_file(_SOURCE / "mlx/backend/metal/device.cpp")


@unittest.skipUnless(_has_mlx_source(),
                     "reviewed MLX source checkout unavailable; set MLX_CAPTURE_SOURCE_ROOT")
class TestMLXTransformedMethods(_HostCompiler):
    def test_inline_setters_and_exact_dispatch_boundaries_execute(self) -> None:
        result = capture_mlx.instrumentation(_SOURCE, "/unused/capture_hook.h")
        header = result["mlx/backend/metal/device.h"]
        cpp = result["mlx/backend/metal/device.cpp"]
        source = _PREAMBLE + f"\n#include {json.dumps(str(_SUPPORT))}\n" + _SINK + r'''
#define NDEBUG
namespace MTL {
struct Size { size_t width, height, depth; };
struct Resource {};
struct Buffer : Resource {};
struct ComputePipelineState {};
struct ComputeCommandEncoder {
  void setBytes(const void*, size_t, int) { ++byte_calls; }
  void setBuffer(const Buffer*, int64_t, int) { ++buffer_calls; }
  void setComputePipelineState(ComputePipelineState*) { ++pipeline_calls; }
  void setThreadgroupMemoryLength(size_t, int) { ++threadgroup_calls; }
  void dispatchThreads(Size, Size) { ++gpu_value; }
  void dispatchThreadgroups(Size, Size) { gpu_value += 10; }
};
}
struct array {
  MTL::Buffer* object;
  int64_t start;
  struct Handle {
    const void* object;
    const void* ptr() const { return object; }
  };
  Handle buffer() const { return {object}; }
  size_t data_size() const { return 8; }
  int64_t offset() const { return start; }
};
struct CommandEncoder {
  MTL::ComputeCommandEncoder metal;
  int buffer_ops_ = 0;
  size_t buffer_sizes_ = 0;
  bool needs_barrier_ = false;
  std::unordered_set<const void*> next_inputs_, next_outputs_, prev_inputs_;
  std::unordered_set<const void*> all_inputs_, all_outputs_;
  bool concurrent_ = false;
  std::unordered_set<const void*> prev_outputs_, concurrent_outputs_;
  auto* get_command_encoder() { return &metal; }
  void maybeInsertBarrier() {}
'''
        source += "struct ConcurrentContext " + _body(header, "struct ConcurrentContext") + ";\n"
        for declaration, original in [
            ("void set_compute_pipeline_state(MTL::ComputePipelineState* kernel)",
             "void set_compute_pipeline_state("),
            ("template<class Vec> void set_vector_bytes(const Vec& vec, size_t nelems, int idx)",
             "void set_vector_bytes(const Vec& vec, size_t nelems, int idx)"),
            ("template<class Vec> void set_vector_bytes(const Vec& vec, int idx)",
             "void set_vector_bytes(const Vec& vec, int idx)"),
            ("template<class T> void set_bytes(const T* v, int n, int idx)",
             "void set_bytes(const T* v, int n, int idx)"),
            ("template<class T> void set_bytes(const T& v, int idx)",
             "void set_bytes(const T& v, int idx)"),
            ("void set_threadgroup_memory_length(size_t length, int idx)",
             "void set_threadgroup_memory_length("),
        ]:
            source += declaration + _body(header, original) + "\n"
        for declaration, original in [
            ("void set_buffer(const MTL::Buffer* buf, int idx, int64_t offset = 0)",
             "void CommandEncoder::set_buffer("),
            ("void set_input_array(const array& a, int idx, int64_t offset = 0)",
             "void CommandEncoder::set_input_array("),
            ("void register_output_array(const array& a)",
             "void CommandEncoder::register_output_array("),
            ("void set_output_array(array& a, int idx, int64_t offset = 0)",
             "void CommandEncoder::set_output_array("),
            ("void dispatch_threads(MTL::Size grid_dims, MTL::Size group_dims)",
             "void CommandEncoder::dispatch_threads("),
            ("void dispatch_threadgroups(MTL::Size grid_dims, MTL::Size group_dims)",
             "void CommandEncoder::dispatch_threadgroups("),
        ]:
            source += declaration + _body(cpp, original) + "\n"
        source += r'''
};
int main() {
  CommandEncoder e;
  MTL::Buffer buffer;
  MTL::ComputePipelineState pipeline;
  uint32_t scalar = 0x12345678;
  e.set_compute_pipeline_state(&pipeline);
  e.set_buffer(&buffer, 3, 12);
  array view{&buffer, 8};
  e.set_input_array(view, 0, 12);
  e.set_output_array(view, 1, 4);
  e.set_vector_bytes(std::vector<uint16_t>{0x1234, 0xabcd}, 4);
  e.set_vector_bytes(std::vector<uint16_t>{}, 5);
  e.set_bytes(&scalar, 1, 6);
  e.set_bytes(scalar, 7);
  e.set_threadgroup_memory_length(64, 2);
  {
  CommandEncoder::ConcurrentContext concurrent(e);
  if (!e.concurrent_) return 2;
  e.concurrent_outputs_.insert(&buffer);
  e.dispatch_threads({7, 2, 1}, {4, 1, 1});
  e.dispatch_threadgroups({3, 1, 2}, {2, 1, 1});
  }
  if (e.concurrent_ || !e.concurrent_outputs_.empty() ||
      !e.prev_outputs_.count(&buffer)) return 3;
  return byte_calls == 4 && buffer_calls == 3 && pipeline_calls == 1 &&
      threadgroup_calls == 1 && e.buffer_ops_ == 2 && gpu_value == 11 ? 0 : 1;
}
'''
        with tempfile.TemporaryDirectory() as temp:
            binary = self.compile(source, Path(temp))
            records = self.run_fixture(binary)
            self.assertEqual(self.run_fixture(binary, enabled=False), [])
        self.assertEqual(records[1]["json"], {"index": 3, "offset": 12})
        self.assertNotIn("unsupported", [r["event"] for r in records])
        bindings = [r for r in records if r["event"] == "set_buffer"]
        self.assertEqual([r["json"] for r in bindings], [
            {"index": 3, "offset": 12}, {"index": 0, "offset": 20},
            {"index": 1, "offset": 12},
        ])
        self.assertEqual(len({r["related"] for r in bindings}), 1)
        arguments = [r for r in records if r["event"] == "set_bytes"]
        self.assertEqual([r["hex"] for r in arguments],
                         ["3412cdab", "0000", "78563412", "78563412"])
        dispatch = [r for r in records if r["event"].startswith("dispatch_")]
        self.assertEqual([r["event"] for r in dispatch],
                         ["dispatch_begin", "dispatch_end"] * 2)
        self.assertEqual([r["gpu"] for r in dispatch], [0, 1, 1, 11])
        self.assertEqual(dispatch[0]["json"], {
            "kind": "threads", "grid": [7, 2, 1], "threads": [4, 1, 1],
        })
        self.assertEqual(dispatch[2]["json"], {
            "kind": "threadgroups", "grid": [3, 1, 2], "threads": [2, 1, 1],
        })

    def test_event_operations_preserve_order_and_bounded_lifetime(self) -> None:
        overlay = capture_mlx.instrumentation(_SOURCE, "/unused/capture_hook.h")
        cpp = overlay["mlx/backend/metal/device.cpp"]
        event = overlay["mlx/backend/metal/event.cpp"]
        source = (_PREAMBLE + "\n#define MXRAY_REQUEST_IMPLEMENTATION\n#include " +
                  json.dumps(str(_SUPPORT.parent / "capture_request.h"), ensure_ascii=False) +
                  "\n" + _SUPPORT.read_text() + _SINK + r'''
#include <memory>
struct SharedEvent {
  void setSignaledValue(uint64_t value) { gpu_value += int(value); }
  void waitUntilSignaledValue(uint64_t value, int timeout) {
    if (timeout != -1) std::abort();
    gpu_value += int(value);
  }
};
struct EventImpl {
  std::shared_ptr<SharedEvent> mtl_event_ = std::make_shared<SharedEvent>();
  SharedEvent* mtl_event() { return mtl_event_.get(); }
  void wait(uint64_t value)
''' + _body(event, "void EventImpl::wait(") + r'''
  void signal(uint64_t value)
''' + _body(event, "void EventImpl::signal(") + r'''
};
struct Event {
  EventImpl* impl;
  template<class T> T& cast() { return *impl; }
};
struct CommandBuffer {
  void encodeSignalEvent(SharedEvent*, uint64_t value) { gpu_value += int(value); }
  void encodeWait(SharedEvent*, uint64_t value) { gpu_value += int(value); }
};
struct CommandEncoder {
  std::shared_ptr<CommandBuffer> buffer_ = std::make_shared<CommandBuffer>();
  std::vector<std::pair<Event, uint64_t>> signal_events_;
  std::vector<Event> wait_events_;
  void end_encoding() { ++gpu_value; }
  void signal_event(Event event, uint64_t value)
''' + _body(cpp, "void CommandEncoder::signal_event(") + r'''
  void wait_event(Event event, uint64_t value)
''' + _body(cpp, "void CommandEncoder::wait_event(") + r'''
};
int main() {
  EventImpl impl;
  impl.signal(1);
  impl.wait(2);
  CommandEncoder encoder;
  encoder.signal_event(Event{&impl}, 4);
  encoder.wait_event(Event{&impl}, 8);
  return gpu_value == 17 && encoder.signal_events_.size() == 1 &&
      encoder.wait_events_.size() == 1 ? 0 : 1;
}
''')
        with tempfile.TemporaryDirectory() as temp:
            records = self.run_fixture(self.compile(source, Path(temp)))
        self.assertEqual([r["event"] for r in records], [
            "cpu_dependency_begin", "cpu_dependency_end",
            "cpu_dependency_begin", "cpu_dependency_end",
            "request_context", "gpu_event_signal", "request_context", "external_command",
        ])
        self.assertEqual([r["gpu"] for r in records], [0, 1, 1, 3, 4, 4, 8, 8])
        self.assertEqual(records[0]["json"], {"kind": "signal", "value": 1})
        self.assertEqual(records[1]["json"], records[0]["json"])
        self.assertEqual(records[2]["json"], {"kind": "wait", "value": 2})
        self.assertEqual(records[3]["json"], records[2]["json"])
        self.assertEqual(records[4]["json"], {"verified": False})
        self.assertEqual(records[6]["json"], {"verified": False})
        self.assertEqual(records[5]["json"], {"value": 4})
        self.assertEqual(records[5]["related"], records[0]["object"])
        self.assertEqual(records[4]["object"], records[5]["object"])
        self.assertEqual(records[5]["object"], records[7]["object"])

    def test_changed_backend_and_unchecked_encoders_fail_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for relative in capture_mlx.SUPPORTED_SHA256:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((_SOURCE / relative).read_bytes())
            device = root / "mlx/backend/metal/device.cpp"
            original = device.read_bytes()
            device.write_bytes(original + b"\n// unreviewed revision\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                capture_mlx.instrumentation(root, "/capture_hook.h")
            device.write_bytes(original)
            for filename, code in [
                ("unchecked.cpp", "encoder->dispatchThreads(grid, group);"),
                ("unchecked.mm", "[encoder setBuffer:buffer offset:0 atIndex:1];"),
                ("unchecked.inl", "auto library = device->newDefaultLibrary();"),
                ("unchecked.cc", "auto raw = encoder.get_command_buffer();"),
                ("unchecked.cxx", "auto method = &MTL::Device::newCommandQueue;"),
                ("alias.cpp", "resource->makeAliasable();"),
            ]:
                extension = root / "mlx/backend/metal" / filename
                extension.write_text(code + "\n")
                with self.subTest(filename=filename), self.assertRaisesRegex(
                    ValueError, "Unchecked raw Metal call"
                ):
                    capture_mlx.instrumentation(root, "/capture_hook.h")
                extension.unlink()
            self.assertEqual(hashlib.sha256(device.read_bytes()).hexdigest(),
                             capture_mlx.SUPPORTED_SHA256["mlx/backend/metal/device.cpp"])

    def test_hook_must_be_an_absolute_include_path(self) -> None:
        for hook in ("relative.h", '/tmp/bad"header.h', "/tmp/bad\nheader.h"):
            with self.subTest(hook=hook), self.assertRaises(ValueError):
                capture_mlx.instrumentation(_SOURCE, hook)


@unittest.skipUnless(bool(_SOURCE_ENV) and _is_accessible_file(_SOURCE.parent.parent / "build/libs.zig"),
                     "reviewed MLX-Serve checkout is unavailable; set MLX_CAPTURE_SOURCE_ROOT")
class TestMLXServeExtensions(_HostCompiler):
    def test_external_waits_report_before_operations(self) -> None:
        overlay = capture_mlx_serve.instrumentation(_SOURCE.parent.parent, "/capture_hook.h")
        text = overlay["src/sdk/weights/streamed/csrc/mlx_event_shim.cpp"]
        host = _body(text, "void host_wait(")
        gpu = _body(text, "  void eval_gpu(")
        source = _PREAMBLE + _SUPPORT.read_text() + _SINK + r'''
#include <atomic>
#include <chrono>
#include <thread>
static int g_host_ready = 0, g_host_blocked = 0, g_host_timeouts = 0;
static long long g_host_wait_ns = 0;
static int g_gpu_waits = 0;
constexpr int KIND_METAL = 1;
struct MetalEvent { uint64_t value; uint64_t signaledValue() { return value; } };
struct EventRec { int64_t* word; long long timeout_ns; int kind; MetalEvent* mtl; };
struct Encoder {
  void end_encoding() { ++gpu_value; }
  Encoder* get_command_buffer() { return this; }
  void encodeWait(MetalEvent*, uint64_t) { ++gpu_value; }
  void barrier() { ++gpu_value; }
  template<class T> void set_input_array(const T&, int) {}
  template<class T> void register_output_array(const T&) {}
};
static Encoder encoder;
namespace mx {
struct array {
  void copy_shared_buffer(const array&) {}
  bool data_shared_ptr() const { return false; }
  struct Buffer { void* ptr() { return nullptr; } };
  Buffer buffer() const { return {}; }
};
namespace metal { Encoder& get_command_encoder(int) { return encoder; } }
}
void host_wait(const EventRec& ev, uint64_t value)
''' + host + r'''
struct Wait {
  EventRec* ev_; uint64_t value_; int n_gated_ = 0; bool track_inputs_ = false;
  int stream() { return 0; }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs)
''' + gpu + r'''
};
int main() {
  int64_t word = 7;
  MetalEvent metal{7};
  EventRec event{&word, 1000000, KIND_METAL, &metal};
  host_wait(event, 7);
  if (g_host_ready != 1 || g_host_blocked) return 1;
  std::vector<mx::array> inputs, outputs;
  Wait wait{&event, 7};
  wait.eval_gpu(inputs, outputs);
  if (gpu_value || g_gpu_waits) return 2;
  wait.value_ = 8;
  wait.eval_gpu(inputs, outputs);
  return gpu_value == 3 && g_gpu_waits == 1 ? 0 : 3;
}
'''
        with tempfile.TemporaryDirectory() as temp:
            events = self.run_fixture(self.compile(source, Path(temp)))
        self.assertEqual([e["event"] for e in events], ["unsupported"] * 3)
        self.assertEqual([e["gpu"] for e in events], [0, 0, 0])
        self.assertIn("host event", events[0]["json"]["reason"])
        self.assertIn("GPU event wait", events[1]["json"]["reason"])
        self.assertEqual(events[1]["json"], events[2]["json"])

    @unittest.skipUnless(sys.platform == "darwin", "Objective-C runtime is required")
    def test_external_signal_preserves_real_objc_operation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hook = root / "hook.h"
            hook.write_text('#include <stddef.h>\nextern "C" void mxray_event('
                            'const char*, const void*, const void*, const char*, const void*, size_t);\n')
            overlay = capture_mlx_serve.instrumentation(_SOURCE.parent.parent, str(hook))
            source = overlay["src/sdk/weights/streamed/csrc/q3_event_shim.mm"] + r'''
#include <cstring>
static int reports = 0;
static uint64_t result = 0;
extern "C" void mxray_event(const char* event, const void* object, const void* related,
                            const char* json, const void* bytes, size_t length) {
  if (!strcmp(event, "unsupported") && !object && !related && !bytes && !length &&
      strstr(json, "external CPU signal")) ++reports;
}
@interface SignalReceiver : NSObject
- (void)setSignaledValue:(uint64_t)value;
@end
@implementation SignalReceiver
- (void)setSignaledValue:(uint64_t)value { if (reports == 1) result = value; }
@end
int main() {
  @autoreleasepool {
    SignalReceiver* event = [[SignalReceiver alloc] init];
    q3ld_mtl_signal(event, 42);
    [event release];
  }
  return result == 42 && reports == 1 ? 0 : 1;
}
'''
            cpp = root / "fixture.mm"
            cpp.write_text(source)
            binary = root / "fixture"
            result = subprocess.run(
                ["xcrun", "clang++", "-std=c++17", str(cpp), "-framework", "Foundation",
                 "-framework", "Metal", "-o", str(binary)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_unknown_native_writer_is_rejected_before_overlay(self) -> None:
        original = _SOURCE.parent.parent
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for path in (original / "src").rglob("*"):
                if path.is_file() and path.suffix in capture_mlx_serve._NATIVE_SUFFIXES:
                    target = root / path.relative_to(original)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
            # A new writer cannot disappear behind a raw-call lexical allowlist.
            (root / "src/unreviewed.cpp").write_text(
                'void write_shared(char* p) { p[0] = 1; }\n')
            with self.assertRaisesRegex(ValueError, "native source inventory"):
                capture_mlx_serve.instrumentation(root, "/capture_hook.h")


@unittest.skipUnless(
    sys.platform == "darwin" and os.environ.get("METAL_XRAY_TEST_MLX_GPU") == "1",
    "opt-in real MLX GPU test: set METAL_XRAY_TEST_MLX_GPU=1",
)
class TestMLXRealCapture(unittest.TestCase):
    """Build only source needed by Device, CommandEncoder and owning arrays."""

    SOURCES = (
        "mlx/array.cpp", "mlx/config.cpp", "mlx/device.cpp", "mlx/dtype.cpp",
        "mlx/transforms.cpp", "mlx/utils.cpp", "mlx/backend/common/utils.cpp",
        "mlx/backend/metal/device.cpp", "mlx/backend/metal/allocator.cpp",
        "mlx/backend/metal/device_info.cpp", "mlx/backend/metal/resident.cpp",
        "mlx/backend/metal/event.cpp", "mlx/backend/metal/fence.cpp",
        "mlx/backend/metal/metal.cpp",
    )

    @classmethod
    def run_checked(cls, command: list[str], *, timeout: int = 30,
                    **kwargs: object) -> subprocess.CompletedProcess:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=timeout, **kwargs)
        if result.returncode:
            raise AssertionError(
                f"{shlex.join(command)}\n{result.stdout}\n{result.stderr}"
            )
        return result

    @classmethod
    def setUpClass(cls) -> None:
        from metal_xray.capture import build_capture_tools

        if not shutil.which("xcrun"):
            raise AssertionError("Opt-in MLX capture requires Xcode command-line tools")
        metal_cpp = Path(os.environ.get(
            "MLX_CAPTURE_METAL_CPP",
            str(_SOURCE.parent / "mlx" / "include" / "metal_cpp"),
        )).resolve()
        if not (metal_cpp / "Metal" / "Metal.hpp").is_file():
            raise AssertionError("Set MLX_CAPTURE_METAL_CPP to metal-cpp_26 headers")
        fmt_include = os.environ.get("MLX_CAPTURE_FMT_INCLUDE")
        if not fmt_include:
            if not shutil.which("pkg-config"):
                raise AssertionError("Set MLX_CAPTURE_FMT_INCLUDE to fmt 12 include directory")
            fmt_include = cls.run_checked(
                ["pkg-config", "--variable=includedir", "fmt"], timeout=5,
            ).stdout.strip()
        fmt_root = Path(fmt_include).resolve()
        if not (fmt_root / "fmt" / "format.h").is_file():
            raise AssertionError("MLX_CAPTURE_FMT_INCLUDE must contain fmt/format.h")
        cls.temp = tempfile.TemporaryDirectory(prefix="metal-xray-mlx-real-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.tools = build_capture_tools(cls.root / "tools")
        overlay = cls.root / "overlay"
        overlay.mkdir()
        native = _SUPPORT.parent
        transformed = capture_mlx.instrumentation(_SOURCE, str(native / "capture_hook.h"))
        for relative, contents in transformed.items():
            destination = overlay / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(contents)

        # Device loads a default library before compiling the fixture's source.
        # Supply a genuine tiny metallib instead of building MLX's entire kernel
        # inventory; no captured dispatch or production function is stubbed.
        shader = cls.root / "default.metal"
        shader.write_text(
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void mxray_default(device uint* x [[buffer(0)]], "
            "uint i [[thread_position_in_grid]]) { x[i] += 10; }\n"
        )
        air = cls.root / "default.air"
        metallib = cls.root / "mlx.metallib"
        cls.run_checked(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1",
                         "-c", str(shader), "-o", str(air)])
        cls.run_checked(["xcrun", "-sdk", "macosx", "metallib",
                         str(air), "-o", str(metallib)])
        flags = [
            "xcrun", "clang++", "-std=c++20", "-O1", "-DNDEBUG",
            "-DFMT_HEADER_ONLY", "-DMLX_BUILD_METAL", "-DMLX_METAL_NO_NAX",
            "-ffunction-sections", "-fdata-sections", "-fvisibility=hidden",
            "-DMXRAY_REQUEST_STANDALONE",
            f"-DMETAL_PATH={json.dumps(str(metallib))}",
            "-I", str(overlay), "-I", str(_SOURCE),
            "-I", str(metal_cpp), "-I", str(fmt_root),
        ]
        provenance = {}
        jobs = []
        for index, relative in enumerate(cls.SOURCES):
            source = overlay / relative if relative in transformed else _SOURCE / relative
            provenance[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
            jobs.append((source, cls.root / f"mlx-{index}.o"))
        fixture = native / "capture_mlx_fixture.cpp"
        jobs.append((fixture, cls.root / "fixture.o"))
        provenance["capture_mlx_fixture.cpp"] = hashlib.sha256(fixture.read_bytes()).hexdigest()

        def compile_one(job: tuple[Path, Path]) -> None:
            source, target = job
            cls.run_checked(flags + ["-c", str(source), "-o", str(target)], timeout=40)

        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(compile_one, jobs))
        cls.binary = cls.root / "mlx-fixture"
        cls.run_checked(
            ["xcrun", "clang++", "-Wl,-dead_strip",
             *[str(target) for _, target in jobs],
             "-framework", "Metal", "-framework", "Foundation",
             "-framework", "QuartzCore", "-framework", "IOKit",
             "-o", str(cls.binary)], timeout=15,
        )
        (cls.root / "build-provenance.json").write_text(json.dumps({
            "reviewed_inputs": capture_mlx.SUPPORTED_SHA256,
            "compiled_sources": provenance,
            "overlay": {name: hashlib.sha256(text.encode()).hexdigest()
                        for name, text in transformed.items()},
            "flags": flags,
            "compiler": cls.run_checked(["xcrun", "clang++", "--version"]).stdout,
        }, indent=2))

    def capture(self, *arguments: str) -> Path:
        output = self.root / ("capture-" + self._testMethodName)
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("METAL_XRAY_CAPTURE_")}
        environment.update(
            METAL_XRAY_CAPTURE_LIBRARY=str(self.tools["runtime"]),
            METAL_XRAY_CAPTURE_DIR=str(output),
            METAL_XRAY_CAPTURE_MATCH="mxray_mlx_add",
            METAL_XRAY_CAPTURE_DISPATCHES="2",
            METAL_XRAY_CAPTURE_MAX_BYTES=str(1 << 20),
            MLX_METAL_RUNTIME_COMPILE="1",
        )
        result = subprocess.run([str(self.binary), *arguments], env=environment,
                                capture_output=True, text=True, timeout=20)
        if result.returncode and "[metal::load_device] No Metal device available" in result.stderr:
            self.skipTest("Metal device is absent")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("allocation result verified", result.stdout)
        self.assertIn("heap-backed=", result.stdout)
        self.effective_source = bytes.fromhex(next(
            line.partition("=")[2] for line in result.stdout.splitlines()
            if line.startswith("effective-source-hex=")
        ))
        return output

    def test_array_heap_offsets_fences_constants_and_replay(self) -> None:
        from metal_xray.capture import validate_capture

        output = self.capture()
        self.assertFalse((output / "failure.json").exists(),
                         (output / "failure.json").read_text()
                         if (output / "failure.json").exists() else "")
        capture = validate_capture(output / "capture.json")
        self.assertEqual(capture["backend"], "mlx")
        self.assertEqual(capture["scope"]["dispatches"], 2)
        source_library, = [library for library in capture["libraries"]
                           if library["kind"] == "source"]
        captured_source = (output / source_library["artifact"]["path"]).read_bytes()
        self.assertEqual(captured_source, self.effective_source)
        self.assertIn("Non-ASCII input bytes", captured_source.decode("utf-8"))
        self.assertTrue(any(byte >= 128 for byte in captured_source))
        self.assertNotIn(b"suffix_after_nul", captured_source)
        self.assertNotIn(b"\0", captured_source)
        self.assertEqual(len(capture["buffers"]), 1)
        allocation = capture["buffers"][0]
        self.assertEqual(allocation["size_bytes"], 64)
        initial = struct.unpack("<16I", (output / allocation["initial"]["path"]).read_bytes())
        expected = struct.unpack("<16I", (output / allocation["expected"]["path"]).read_bytes())
        self.assertEqual(initial, tuple(110 + i for i in range(16)))
        self.assertEqual(expected, tuple(110 + i + (3 if 2 <= i < 10 else 0)
                                         for i in range(16)))
        self.assertEqual([step["kind"] for step in capture["steps"]],
                         ["threads", "threadgroups"])
        for step in capture["steps"]:
            bindings = {binding["index"]: binding for binding in step["bindings"]}
            self.assertEqual(bindings[0]["offset"], 8)
            self.assertEqual(bindings[1]["hex"], "08000000")
            self.assertEqual(step["threadgroup_memory"], [{"index": 2, "length": 16}])
        self.assertEqual(sorted(pipeline["constants"][0]["hex"]
                                for pipeline in capture["pipelines"]),
                         ["01000000", "02000000"])
        replay = self.run_checked(
            [str(self.tools["replay"])],
            input=json.dumps({"bundle": str(output / "capture.json"), "repeats": 2}),
            timeout=20,
        )
        result = json.loads(replay.stdout)
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["correctness_eligible"], result)
        self.assertEqual(result["mismatch_count"], 0)
        self.assertEqual(result["steps_replayed"], 4)
        self.assertEqual(result["bytes_checked"], 128)

    def test_late_unsafe_existing_encoder_cannot_capture(self) -> None:
        output = self.capture("late-unsafe")
        self.assertFalse((output / "capture.json").exists())
        self.assertTrue((output / "failure.json").is_file())
        failure = json.loads((output / "failure.json").read_text())
        self.assertIn("fixture late CPU dependency", json.dumps(failure))

    def test_midwindow_shared_event_wait_cannot_capture(self) -> None:
        output = self.capture("midwindow-wait")
        self.assertFalse((output / "capture.json").exists())
        self.assertTrue((output / "failure.json").is_file())
        failure = json.loads((output / "failure.json").read_text())
        self.assertIn("CPU", json.dumps(failure))

    def test_later_same_queue_encoders_preserve_window_postimage(self) -> None:
        from metal_xray.capture import validate_capture

        output = self.capture("continuations")
        self.assertFalse((output / "failure.json").exists(),
                         (output / "failure.json").read_text()
                         if (output / "failure.json").exists() else "")
        capture = validate_capture(output / "capture.json")
        allocation, = capture["buffers"]
        expected = struct.unpack("<16I", (output / allocation["expected"]["path"]).read_bytes())
        # The genuine MLX fixture verifies +20 more in the live allocation from
        # two later encoders, but the capture must stop BEFORE those writes.
        self.assertEqual(expected, tuple(110 + i + (3 if 2 <= i < 10 else 0)
                                         for i in range(16)))
        replay = self.run_checked(
            [str(self.tools["replay"])],
            input=json.dumps({"bundle": str(output / "capture.json"), "repeats": 1}),
            timeout=20,
        )
        result = json.loads(replay.stdout)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["mismatch_count"], 0)
        self.assertEqual(result["steps_replayed"], 2)
        self.assertEqual(result["bytes_checked"], 64)
