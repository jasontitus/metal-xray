"""Capture instrumentation for the reviewed, local MLX Metal backend.

This is a source-copy transform, not a Python custom-kernel wrapper or a Metal
interposer. SUPPORTED_SHA256 identifies the exact device, compile-option, event,
fence, allocator/cache and command-buffer-access implementations reviewed.
Every replacement is anchored exactly once; unfamiliar raw Metal calls in mlx/
are rejected, including Objective-C selectors and alternate C++ suffixes.

Coverage: both source and file libraries, cached pipelines with scalar typed
function constants, all inline byte/vector setters, allocation offsets, indexed
threadgroup memory, both dispatch APIs, and encoder/command-buffer lifetime.
The runtime serializes its diagnostic window with buffer barriers, including
explicit ConcurrentContext regions (ordinary MLX concatenation uses independent
copies). Same-queue Metal fence waits/updates are preserved and reported to the
runtime for queue-identity validation. Shared-event GPU dependencies remain
ineligible until their command buffers complete; CPU event scopes are balanced.
Only proven read-only observers of a terminal GPU signal on the selected command
buffer may overlap a finished, ended capture window. Linked functions, unknown/
cross-queue fences, fast CPU/GPU spin fences, and debug shader logging fail closed.
Build Release (NDEBUG).

This does NOT inspect external extensions, dynamically loaded code, arbitrary
CPU writes to shared allocations, or code outside the provided mlx/ tree. Such
writers/raw Metal consumers must not run in the capture process. Vector/matrix
function constants are unsupported rather than guessed. Library source records
the actual NSString's UTF-8 bytes, preserving upstream ASCII conversion and
C-string truncation rather than claiming the original std::string was compiled.
Automatic-heap nonaliasable shared buffers are supported with runtime retention
and overlap checks; cache reuse is reported before the allocation reaches a
caller. Reusing a captured allocation before completion invalidates capture.
Use packaged native/capture_mlx_fixture.cpp for a bounded real-engine workload;
compile it against an isolated instrumented MLX build, never an installed MLX.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

_METAL = "mlx/backend/metal/"
SUPPORTED_SHA256 = {
    _METAL + "device.h": "d8850e405bd019e9d2812728e532f9d0a674eb5bc54a3421b134c1c040619a48",
    _METAL + "device.cpp": "2de8cf4f8c434405fc905792c0e98ba505775e4c90231e059bc0d7f1a50bdcc9",
    "mlx/backend/common/custom_kernel.h": "973d6fec57c46783d6889be241dbc1a36c579aa92796f5e809ccf1ecaaa34a19",
    _METAL + "event.cpp": "ed0855e27e213586bbe8e659c7e2a2d1566a616b3947c4a6c539615a26fddd11",
    _METAL + "fence.cpp": "4cdd4c514e73372f78079c1433737aa3077a5bd7c6caa76f3b0f641baa6a4346",
    _METAL + "eval.cpp": "82da0d1cc212681d8a9f253a61f26ac1f4f9c029a12070bae9367d7c59cea2c1",
    _METAL + "allocator.cpp": "a4311f65b4568d2a5fee40fd4943c47900cc988091e54f76a9188e72a05767da",
    "mlx/backend/common/buffer_cache.h": "a4b4ea74476ad681a9a5db2063ae3939108a60b0df2014b590338bd1cccf0205",
    "mlx/scheduler.cpp": "94583c1b1d94202fb1ccccee73a90a8bbcca7d5ddc64a6dbb37d0e52a9099fa5",
}
# Receiver-free matching also catches Objective-C selectors and member pointers.
# This is a conservative source coverage guard, not a verifier for arbitrary
# generated macros, external extensions, or changes to third-party dependencies.
_RAW_METAL_CALL = re.compile(
    r"\b(?:computeCommandEncoder\w*|blitCommandEncoder\w*|"
    r"renderCommandEncoder\w*|dispatchThreads?\w*|dispatchThreadgroups\w*|"
    r"set(?:Buffer\w*|Bytes\w*|Texture\w*|Sampler\w*|ThreadgroupMemoryLength|"
    r"ComputePipelineState|VisibleFunctionTable\w*|IntersectionFunctionTable\w*|"
    r"AccelerationStructure\w*|StageInRegion\w*|ConstantValue\w*|SignaledValue|"
    r"ArgumentBuffer\w*)|new(?:Library\w*|DefaultLibrary\w*|ComputePipelineState\w*|"
    r"Function\w*|CommandQueue\w*|ArgumentEncoder\w*)|commandBuffer\w*|"
    r"get_command_buffer|encodeWait\w*|encodeSignal\w*|waitForFence|updateFence|"
    r"executeCommands\w*|useResource\w*|useHeap\w*|makeAliasable)\b"
)


def _replace(text: str, anchor: str, replacement: str) -> str:
    if text.count(anchor) != 1:
        raise ValueError(f"Unsupported MLX source anchor (expected once): {anchor!r}")
    return text.replace(anchor, replacement, 1)


def instrumentation(source_root: Path, hook_header: str) -> dict[str, str]:
    """Return relative transformed files; never write to ``source_root``.

    The returned support header is self-contained apart from the absolute
    capture_hook.h include. No new link dependencies or build-source entries are
    required. Compile the whole isolated engine against its transformed headers
    (inline template setters are otherwise easily missed).
    """
    source_root = Path(source_root)
    hook = Path(hook_header)
    if not hook.is_absolute() or any(c in str(hook) for c in '\x00\n\r"'):
        raise ValueError("capture hook header must be a safe absolute path")
    sources: dict[str, str] = {}
    for relative, expected in SUPPORTED_SHA256.items():
        data = (source_root / relative).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"Unsupported MLX source fingerprint: {relative}: {actual}")
        sources[relative] = data.decode("utf-8")
    for file in (source_root / "mlx").rglob("*"):
        if file.suffix not in {".h", ".hpp", ".hh", ".hxx", ".cpp", ".cc", ".cxx",
                               ".c", ".mm", ".m", ".inl", ".inc"}:
            continue
        relative = file.relative_to(source_root).as_posix()
        if relative in sources or "3rdparty" in file.relative_to(source_root).parts:
            continue
        match = _RAW_METAL_CALL.search(file.read_text())
        if match:
            raise ValueError(f"Unchecked raw Metal call in {relative}: {match.group(0)}")

    header = sources[_METAL + "device.h"]
    header = _replace(header, "#include <Metal/Metal.hpp>",
                      '#include <Metal/Metal.hpp>\n#include "mlx/backend/metal/capture_mlx_support.h"')
    setters = [
        ("get_command_encoder()->setComputePipelineState(kernel);",
         'mxray_mlx::event("set_pipeline", get_command_encoder(), kernel);'),
        ("get_command_encoder()->setBytes(vec.data(), nelems * sizeof(T), idx);",
         "mxray_mlx::bytes(get_command_encoder(), vec.data(), nelems * sizeof(T), idx);"),
        ("get_command_encoder()->setBytes(&val, sizeof(T), idx);",
         "mxray_mlx::bytes(get_command_encoder(), &val, sizeof(T), idx);"),
        ("return get_command_encoder()->setBytes(v, n * sizeof(T), idx);",
         "mxray_mlx::bytes(get_command_encoder(), v, n * sizeof(T), idx);"),
        ("return get_command_encoder()->setBytes(&v, sizeof(T), idx);",
         "mxray_mlx::bytes(get_command_encoder(), &v, sizeof(T), idx);"),
        ("get_command_encoder()->setThreadgroupMemoryLength(length, idx);",
         "mxray_mlx::threadgroup(get_command_encoder(), length, idx);"),
    ]
    for original, call in setters:
        indentation = "      " if "vec.data()" in original or "&val," in original else "    "
        header = _replace(header, indentation + original,
                          indentation + call + "\n" + indentation + original)

    cpp = sources[_METAL + "device.cpp"]
    for original, call in [
        ("  auto lib = device->newLibrary(library, &error);",
         "  mxray_mlx::library_file(lib, path);"),
        ("  get_command_encoder()->setBuffer(buf, offset, idx);",
         "  mxray_mlx::buffer(get_command_encoder(), buf, offset, idx);"),
        ("  get_command_encoder()->setBuffer(a_buf, a.offset() + offset, idx);",
         "  mxray_mlx::buffer(get_command_encoder(), a_buf, a.offset() + offset, idx);"),
    ]:
        cpp = _replace(cpp, original, original + "\n" + call)
    for method, kind in [("dispatchThreadgroups", "threadgroups"), ("dispatchThreads", "threads")]:
        original = f"  get_command_encoder()->{method}(grid_dims, group_dims);"
        cpp = _replace(cpp, original,
                       f'  mxray_mlx::dispatch(get_command_encoder(), "{kind}", grid_dims, group_dims);\n'
                       + original + '\n  mxray_mlx::event("dispatch_end", get_command_encoder());')
    cpp = _replace(cpp, "  encoder_->endEncoding();",
                   '  mxray_mlx::event("encoder_end", encoder_.get());\n  encoder_->endEncoding();')
    cpp = _replace(cpp, "        buffer_->computeCommandEncoder(MTL::DispatchTypeConcurrent));",
                   "        buffer_->computeCommandEncoder(MTL::DispatchTypeConcurrent));\n"
                   "    mxray_mlx::encoder(encoder_.get(), buffer_.get());")
    for original, fence in [
        ("          encoder_->waitForFence(it->second.get());", "it->second.get()"),
        ("          encoder_->waitForFence(fence.get());", "fence.get()"),
    ]:
        cpp = _replace(cpp, original,
                       f'          mxray_mlx::event("fence_wait", encoder_.get(), {fence});\n'
                       + original)
    cpp = _replace(cpp, "  encoder_->updateFence(fence_.get());",
                   '  mxray_mlx::event("fence_update", encoder_.get(), fence_.get());\n'
                   "  encoder_->updateFence(fence_.get());")
    cpp = _replace(cpp,
                   "void CommandEncoder::wait_event(Event event, uint64_t value) {",
                   "void CommandEncoder::wait_event(Event event, uint64_t value) {\n"
                   '  mxray_request_bind(buffer_.get(), 0);\n'
                   '  mxray_mlx::event("external_command", buffer_.get());')
    cpp = _replace(cpp,
                   "void CommandEncoder::signal_event(Event event, uint64_t value) {\n  end_encoding();",
                   "void CommandEncoder::signal_event(Event event, uint64_t value) {\n  end_encoding();\n"
                   "  mxray_request_bind(buffer_.get(), 0);\n"
                   "  mxray_mlx::gpu_event_signal(buffer_.get(), event.cast<EventImpl>().mtl_event(), value);")
    cpp = _replace(cpp, "    options->setEnableLogging(true);",
                   '    mxray_mlx::unsafe_process("MLX debug shader logging options are unsupported; build Release");\n'
                   "    options->setEnableLogging(true);")
    cpp = _replace(cpp, "  return mtl_lib;",
                   "  if (mxray_mlx::enabled()) mxray_mlx::library_source(mtl_lib.get(), ns_code->utf8String(),\n"
                   "      static_cast<unsigned long>(options->languageVersion()),\n"
                   "      static_cast<int>(compile_options.math_mode));\n  return mtl_lib;")
    cpp = _replace(cpp, "  // Add kernel to cache\n  kernel_map_.insert({hash_name, kernel});",
                   "  mxray_mlx::pipeline(kernel.get(), mtl_lib, base_name, func_consts,\n"
                   "      !linked_functions.empty());\n"
                   "  // Add kernel to cache\n  kernel_map_.insert({hash_name, kernel});")

    event = sources[_METAL + "event.cpp"]
    for method in ["wait", "signal"]:
        original = f"void EventImpl::{method}(uint64_t value) {{"
        event = _replace(event, original, original +
                         f'\n  mxray_mlx::CpuDependencyScope capture_dependency(mtl_event_.get(), "{method}", value);')
    fence = sources[_METAL + "fence.cpp"]
    for original in ["void Fence::wait(Stream stream, const array& x, uint32_t value) {",
                     "uint32_t Fence::update(Stream stream, const array& x, bool cross_device) {"]:
        anchor = original + "\n  auto& f = *static_cast<FenceImpl*>(fence_.get());"
        fence = _replace(fence, anchor, anchor +
                         '\n  if (f.use_fast) mxray_mlx::unsafe_process("MLX fast CPU/GPU fence dependency is unsupported");')
    allocator = _replace(
        sources[_METAL + "allocator.cpp"],
        "  MTL::Buffer* buf = buffer_cache_.reuse_from_cache(size);",
        "  MTL::Buffer* buf = buffer_cache_.reuse_from_cache(size);\n"
        '  if (buf) mxray_mlx::event("allocation_reuse", buf);',
    )

    support_path = Path(__file__).parent / "native" / "capture_mlx_support.h"
    support = "#include " + json.dumps(str(hook), ensure_ascii=False) + "\n"
    support += '#include "capture_request.h"\n' + support_path.read_text()
    support = _replace(support, '  event("encoder", enc, buffer, "{\\"backend\\":\\"mlx\\"}");',
                       '  mxray_request_bind(buffer, 0);\n'
                       '  event("producer_capabilities", nullptr, nullptr, '
                       '"{\\"producer\\":\\"mlx\\",\\"protocol\\":1,\\"request_attribution\\":true,'
                       '\\"coverage\\":\\"reviewed-source-only\\",\\"limitations\\":[\\"external-plugins-uncovered\\",'
                       '\\"private-kernels-unknown\\",\\"shared-batches-unattributed\\",\\"captured-speculation-work-unknown\\",'
                       '\\"non-chat-completion-endpoints-unattributed\\"],\\"request_id_max_bytes\\":256}");\n'
                       '  event("encoder", enc, buffer, "{\\"backend\\":\\"mlx\\"}");')
    support = _replace(support, '  event("dispatch_begin", enc, nullptr, json.c_str());',
                       '  mxray_request_bind(enc, 1);\n'
                       '  event("dispatch_begin", enc, nullptr, json.c_str());')
    scheduler = sources["mlx/scheduler.cpp"]
    scheduler = ('#define MXRAY_REQUEST_IMPLEMENTATION\n'
                 '#include "mlx/backend/metal/capture_mlx_support.h"\n' + scheduler)
    # Every stream job captures at enqueue, never from whichever request happens
    # to be running when its worker wakes. Empty/background contexts travel too.
    scheduler = scheduler.replace(
        "st.enqueue([&st, ",
        "st.enqueue([context = mxray_mlx::enabled() ? std::string(mxray_request_current()) : std::string{}, &st, ")
    scheduler = scheduler.replace(
        "]() mutable {\n",
        "]() mutable {\n    mxray_request_worker_scope request_scope(context);\n")
    request_support = (support_path.parent / "capture_request.h").read_text()
    return {
        _METAL + "device.h": header,
        _METAL + "device.cpp": cpp,
        _METAL + "event.cpp": event,
        _METAL + "fence.cpp": fence,
        _METAL + "allocator.cpp": allocator,
        _METAL + "capture_mlx_support.h": support,
        _METAL + "capture_request.h": request_support,
        "mlx/scheduler.cpp": scheduler,
    }
