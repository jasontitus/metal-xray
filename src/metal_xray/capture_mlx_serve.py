"""Version-gated MLX-Serve extension overlay, composed with the MLX producer.

The source argument is the server checkout, not its lib/mlx-src subtree. Rebuild
both MLX and the server: the server's C++ shims compile MLX's inline setters.
The native-source inventory and build/libs.zig fingerprints cover the reviewed
local server (MLX 266a9bd01453, MLX-C a26f2d584a14). Unknown native files, changed
native code, or changed native build wiring require review, not best-effort capture.

Ordinary cached custom-kernel/row-QMV launches use instrumented MLX encoders.
External shared events, host spin waits, asynchronous streaming pools, no-copy
alias allocations and indirect GPU-address tables fail closed BEFORE use. Their
original operations are preserved. Process-level unsupported state is sticky;
starting a streaming pool makes this process ineligible even before arming.

This does not cover external plugins, arbitrary Zig/CPU pointer writes, generated
native sources or replacement dependencies. Disable external plugins; use only
the reviewed host build and immutable resident inputs during capture. The native
inventory guard is not a verifier for arbitrary Zig or build-script changes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import capture_mlx, capture_requests

_NATIVE_SUFFIXES = {".h", ".hpp", ".hh", ".hxx", ".cpp", ".cc", ".cxx",
                    ".c", ".mm", ".m", ".inl", ".inc"}
SUPPORTED_NATIVE_INVENTORY_SHA256 = "66e33076672eb6d8f405a36f7106d1e6bb39973c726a0ec99989654c02e0370a"
SUPPORTED_BUILD_SHA256 = "87bb7faa5379d74110e546a765ca54eabb074cbe8fb1789b9c6fead8ee1c3440"
_CSRC = "src/sdk/weights/streamed/csrc/"


def _replace(text: str, anchor: str, replacement: str) -> str:
    if text.count(anchor) != 1:
        raise ValueError(f"Unsupported MLX-Serve source anchor: {anchor!r}")
    return text.replace(anchor, replacement, 1)


def _unsupported(reason: str) -> str:
    payload = json.dumps({"reason": "MLX-Serve: " + reason}, separators=(",", ":"))
    return 'mxray_event("unsupported", NULL, NULL, ' + json.dumps(payload) + ', NULL, 0);'


def instrumentation(source_root: Path, hook_header: str) -> dict[str, str]:
    """Return a combined, relative server+MLX overlay without modifying sources.

    Build lib/mlx-src first and install its instrumented headers into the isolated
    lib/mlx staging prefix, then MLX-C, then a fresh Zig server. Do not substitute
    an installed executable: it contains uninstru­mented inline encoder methods.
    """
    root = Path(source_root)
    hook = Path(hook_header)
    if not hook.is_absolute() or any(c in str(hook) for c in '\n\r"'):
        raise ValueError("capture hook header must be a safe absolute path")
    native = sorted(p for p in (root / "src").rglob("*")
                    if p.is_file() and p.suffix in _NATIVE_SUFFIXES)
    manifest = "".join(f"{p.relative_to(root).as_posix()}\0"
                       f"{hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in native)
    actual = hashlib.sha256(manifest.encode()).hexdigest()
    if actual != SUPPORTED_NATIVE_INVENTORY_SHA256:
        raise ValueError(f"Unsupported MLX-Serve native source inventory: {actual}")
    actual_build = hashlib.sha256((root / "build/libs.zig").read_bytes()).hexdigest()
    if actual_build != SUPPORTED_BUILD_SHA256:
        raise ValueError(f"Unsupported MLX-Serve native build wiring: {actual_build}")
    overlay = {"lib/mlx-src/" + path: text for path, text in
               capture_mlx.instrumentation(root / "lib/mlx-src", hook_header).items()}
    include = '#include "' + str(hook) + '"\n'
    # Include the C-compatible ABI directly: these hooks also run on pool threads,
    # without an MLX compute encoder (the runtime owns process-level rejection).
    anchors = {
        "mlx_event_shim.cpp": [
            ("void host_wait(const EventRec& ev, uint64_t value) {",
             "external host event dependency"),
            ("    if (ev_->kind != KIND_METAL) return;\n    auto& enc = mx::metal::get_command_encoder(stream());\n    if (ev_->mtl->signaledValue() < value_) {",
             "external GPU event wait"),
            ("    enc.get_command_buffer()->encodeSignalEvent(ev_->mtl, value_);",
             "external GPU event signal"),
        ],
        "mimo_gpu_address.inc": [
            ("int mimo_gpu_addresses(const mlx_array* arrs, size_t n, uint64_t* out) {",
             "indirect GPU addresses omit encoder resource bindings"),
        ],
        "mlx_alloc_shim.cpp": [
            ("int dsv41_alloc_alias(mlx_array* out, mlx_array base, uint64_t offset, const int* shape, size_t ndim, mlx_dtype dtype) {",
             "external no-copy allocation aliases"),
        ],
        "q3_lookahead4_exl3.c": [
            ("int q3ld_start(int32_t nw, const uint64_t *staging_ptrs, int64_t sbytes, int64_t psize,\n               int64_t *res_arr, int64_t n_tickets, int64_t *log_arr, int64_t n_log, int64_t *gauge_arr) {",
             "asynchronous CPU streaming pool writes shared allocations"),
        ],
        "q3_event_shim.mm": [
            ('extern "C" void q3ld_mtl_signal(void *event, uint64_t value) {',
             "external CPU signal of a GPU event"),
        ],
    }
    for name, operations in anchors.items():
        relative = _CSRC + name
        text = include + (root / relative).read_text()
        for anchor, reason in operations:
            call = _unsupported(reason)
            if name == "mlx_event_shim.cpp" and "signaledValue()" in anchor:
                # Reject even an already-satisfied wait: its dependency provenance
                # is external. Report before ending the current encoder.
                replacement = anchor.replace("    auto& enc", "    " + call + "\n    auto& enc")
            elif "encodeSignalEvent" in anchor:
                replacement = "    " + call + "\n" + anchor
            else:
                replacement = anchor + "\n    " + call
            text = _replace(text, anchor, replacement)
        overlay[relative] = text
    overlay.update(capture_requests.instrumentation(root, "mlx"))
    return overlay
