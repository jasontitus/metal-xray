# Optimizing Inference Engines with Metal X-Ray & the Inkling Metal-Loop Adapter

This guide explains how `metal-xray` integrates with a locally served **Inkling-2-Mini Metal-Loop** adapter (`r4`, `r5`, or `r6`) to autonomously discover, verify, and prove GPU kernel optimizations for Apple Silicon inference engines (`mlx-serve`, `sushi`/Cooler, and other Metal engines), from initial setup through end-to-end served acceptance.

---

## 1. End-to-End Architecture

`metal-xray` enforces a strict separation between **proposal generation** (untrusted LLM output), **isolated GPU screening** (exact captured dispatch replay), and **served acceptance** (uninstrumented end-to-end HTTP benchmarking of cleanly rebuilt engine binaries):

```mermaid
flowchart TD
    A["1. shader-profile<br/>Rank hot GPU kernels"] --> B["2. engine-capture<br/>Freeze training + held-out dispatches"]
    B --> C["3. engine_diagnostics<br/>Header-overlay AIR IR forensics"]
    C --> D["4. Local Inkling Adapter (mlx-serve)<br/>Generate batch of complete ```metal functions"]
    D --> E["5. function_proposals<br/>Lexer comment strip + ABI/scope checks"]
    E --> F["6. capture-search (capture_replay.mm)<br/>GPU-verified exact byte oracle + ABBA screening"]
    F -->|Next round feedback| C
    F -->|Select 1 finalist| G["7. Held-out Replay Confirmation<br/>Fresh A/A-controlled GPU benchmark"]
    G --> H["8. engine-build + engine-benchmark<br/>Isolated rebuild + 2-stage HTTP A/A served gate"]
    H --> I["9. SERVED_VERIFIED_FASTER"]
```

### Core Trust & Evidence Invariants
- **Untrusted model output:** Proposals can never execute commands, modify build recipes, change launch geometry, or emit acceptance verdicts. Every proposal is parsed into a single complete replacement function for one exact allowlisted body span (`scope`).
- **Exact byte oracle:** `capture_replay.mm` replays captured Metal dispatches against full initial/expected allocation snapshots (`<= 2 GiB` resident budget). Large buffers (`>= 64 KiB`) are verified on the GPU (`mxray_check_bytes` `uint4` kernel + CPU tail check) to keep Apple Silicon AGX clocks locked at boost frequency without weakening per-sample byte-exact verification.
- **No cherry-picking:** Every training batch screens all unique valid candidates; one single finalist is selected once for held-out replay confirmation and optional isolated engine finalization. Only the uninstrumented served HTTP gate can emit `SERVED_VERIFIED_FASTER`.
- **Crash-safe resumability:** `--resume` verifies frozen manifest/input hashes, reuses completed rounds and verified mid-round generation responses without repeating GPU timing, rotates `server-resume-NNN.log` and `warmup-NNN-*`, and tracks cumulative active time via periodic `active-elapsed.json` heartbeats.

---

## 2. How `metal-xray` Works with the Inkling Metal-Loop Adapter

The trained **Inkling-2-Mini Metal-Loop** adapters (`sliderforthewin/inkling-2-mini-metal-loop-r4`, `r5`, and `r6`) are specifically tuned for compact Metal kernel optimization prompts. `metal-xray` aligns with the adapter's training interface in five key ways (see also [`docs/training-alignment.md`](training-alignment.md)):

| Setting | Configured Default | Why |
| :--- | :--- | :--- |
| **Loop depth (`num_passes`)** | **`t=3` (`r6`, recommended)** or `t=9` (`r4`/`r5`) | `r6` at `t=3` matches or exceeds `r4`/`r5` `t=9` quality at ~3× faster decode. Verified in `config.json` + `model-loop-override.safetensors`. |
| **API request params** | `reasoning_effort: "low"`, `temperature: 0.45`, `top_p: 0.95`, `max_tokens: 9216`, distinct `seed` per candidate | Without `reasoning_effort: "low"`, Inkling spends 6k–12k tokens in `<think>` and truncates before emitting code. |
| **1-shot truncation rescue** | On `finish_reason == "length"` with no valid block: `continue_final_message: true`, `reasoning_effort: "none"`, `temperature: 0.2`, `max_tokens: 3072`, assistant prefill ```` ```metal\n ```` | Recovers truncated responses within the original round budget without throwing away reasoning work. |
| **Output format & safety** | Complete replacement function inside one ```` ```metal ```` block; comments allowed | Comments are stripped deterministically by a lexer (`function_proposals.strip_comments`) *before* verifying unchanged signature, address-space qualifiers, balanced body, and forbidden directives. |
| **Compact two-turn prompt** | `<= 3500` tokens (`t=3`/`t=9`), `<= 4400` (`t=6`), enforced via local `AutoTokenizer` chat template | Sends only: (1) assigned per-slot hypothesis, (2) 10-line diagnostic digest (target contract + AIR metrics + `Bottleneck:`/`Directive:`), (3) one-line tried-hypothesis summary, and (4) current best function. |

### Per-Slot Optimization Directions
Each batch assigns distinct optimization hypotheses across slots `0..3` (and cycles variants across batches of 8, 16, or 32):
- **Slot 0:** Vectorized loads & register pressure (`uint2`/`float4`/`bfloat4` coalescing with proven alignment).
- **Slot 1:** SIMD / barrier elimination (`simd_sum`, removing provably redundant threadgroup barriers).
- **Slot 2:** Threadgroup bank-conflict / layout optimization — automatically switched to **reduction restructuring** or **coalescing** when AIR reports `bank_conflicts == 0`.
- **Slot 3:** Loop unrolling, index strength reduction, and occupancy tuning (no launch-width changes in fixed capture mode).

### Member / Templated Function Tip
When `diagnostics` is enabled, the coordinator constructs the 10-line diagnostic block as `[first nonblank line of context, *air_digest_lines]` (9 AIR lines + 1 context line). For C++ member functions or templated kernels (such as `QuantizedBlockLoader::load_unsafe()` in `fp_quantized.h`), put the member variable types, template-instantiation guard (`if constexpr (...)`), and any bit-layout contract concisely on **line 1 of `context`** so the adapter receives both the exact ABI and full AIR evidence.

---

## 3. Setup Guide (Offline-Capable)

### Prerequisites
- macOS on Apple Silicon (`Apple7` M1 through `Apple10` M5)
- Xcode Command Line Tools + Metal Toolchain (`xcrun metal`, `clang++`, `Metal.framework`, `xcrun xctrace`)
- Python 3.9+ in a dedicated `.venv` (avoid conda `(base)` Python 3.9 ABI conflicts)
- **Power & thermal state:** Plug into AC power and disable Low Power Mode on AC (required for `metal-xray` GPU timing gates):
  ```bash
  sudo pmset -c lowpowermode 0
  pmset -g custom | grep -E "Power|lowpower"
  ```

### Step 1: Install `metal-xray` with Local Tokenizer Support
If your machine has a stale pip index configured, pass `--isolated`:

```bash
cd /path/to/metal-xray
/path/to/.venv/bin/pip install --isolated -e '.[proposals]'
```

Verify the CLI and test suite:
```bash
/path/to/.venv/bin/metal-xray --help
PYTHONPATH=src /path/to/.venv/bin/python -m unittest discover -s tests -p "test_*.py" -q
```

### Step 2: Export the Inkling-2-Mini Metal-Loop Adapter Pack
Inside your `inkling-adaptive-loop` checkout (using the same `.venv` with `mlx`, `mlx-vlm`, `safetensors`, `huggingface_hub`, `transformers`):

```bash
cd /path/to/inkling-adaptive-loop

# Export Round 6 adapter at t=3 (recommended: ~3x faster decode, high compile rate)
./.venv/bin/python varloop_metal_train.py export ./r6-adapter \
  --serve-passes 3 --name inkling-r6-3p --out-root ./packs

# Verify exported pack files and pass count
ls -la ./packs/inkling-r6-3p/inkling-2-mini/{config.json,model-loop-override.safetensors}
grep num_passes ./packs/inkling-r6-3p/inkling-2-mini/config.json
```

> Note: You can export `r4`/`r5` at `t=9` (`--serve-passes 9 --name inkling-r4-9p`) or `t=6` (`--serve-passes 6`) the same way. If you do not want to download the 19 GB fp16 base weights, `varloop_metal_train.py` can also build against a local quantized `Inkling-2-Mini-MLX-8bit` checkpoint (e.g. `~/.mlx-serve/models/ddalcu/Inkling-2-Mini-MLX-8bit`).

Smoke-test serving the exported pack manually (the coordinator will later launch and stop its own owned instance on a free port):
```bash
mlx-serve \
  --model ./packs/inkling-r6-3p/inkling-2-mini \
  --host 127.0.0.1 --port 11234 \
  --ctx-size 32768 --max-concurrent 8 \
  --warmup-full --no-plugins --no-vision
curl -sf http://127.0.0.1:11234/health
```

---

## 4. End-to-End Engine Optimization Workflow

### Step 1: Rank Hot GPU Kernels (`shader-profile`)
Profile your engine in prompt mode using Apple's Metal Shader Profiler so you optimize a kernel that dominates real runtime (not a <1% norm kernel):

```bash
metal-xray shader-profile engine-production.json \
  --prompt "Explain Apple Silicon Metal threadgroup memory and simdgroup matrix operations." \
  --seconds 10 --max-tokens 128 \
  --output runs/profile-01
```

Inspect `runs/profile-01/shader-profile.json` for top `kernels[]` by `share`. For `mlx-serve` running `inkling-r6-3p`, `nvfp4_gather_qmm_rhs_bfloat16_t_gs_16_b_4_hgs_0_t_1` accounts for **41.5%** of sampled GPU time.

### Step 2: Capture Real Training & Held-Out Dispatches (`engine-capture`)
Build an instrumented capture binary once using `capture-prepare` (never used for final served benchmarking), then capture 2+ training cases and 1+ distinct held-out case matching your target kernel:

```bash
# Generate the version-checked capture source overlay (never mutates the engine checkout)
metal-xray capture-prepare /path/to/mlx-serve \
  --backend mlx --engine mlx-serve \
  --output runs/mlx-capture-overlay
# (For Sushi Cooler, pass --backend sushi-cooler /path/to/cooler --output runs/cooler-capture-overlay)

# Capture training and held-out dispatches (use max_bytes up to 2147483648 for large MoE weight buffers)
metal-xray engine-capture cap-train-1.json --output runs/cap-train-1
metal-xray engine-capture cap-train-2.json --output runs/cap-train-2
metal-xray engine-capture cap-heldout.json --output runs/cap-heldout
```

Verify baseline replay parity (or benchmark a single candidate in isolation):
```bash
metal-xray capture-replay runs/cap-train-1/capture
metal-xray capture-benchmark runs/cap-train-1/capture \
  --candidate-source candidate.metal --pipeline pipeline_0 --rounds 5
```

### Step 3: Write the Version-2 Optimizer Manifest
There are two kernel replacement modes:
- **JIT source kernels** (e.g. MLX `MLX_METAL_JIT=ON` kernels like `fp_quantized.h` / `nvfp4_gather_qmm_rhs`): capture produces `library_0.metal` (`kind: "source"`). Bind `target.source` to the repo header overlaid during finalization, and `target.replay_source` + `target.replay_scope` to the captured `library_0.metal` with the matching function body span.
- **Pre-compiled metallib kernels** (e.g. `mlx.metallib` or Cooler's `sushi.metallib`): seal reproducible compilation with `metal-xray capture-seal` (using optional `target_file` when editing an included header) and reference `target.provenance`.

Example JIT manifest (`optimizer.json`):
```json
{
  "version": 2,
  "iterations": 2,
  "candidates_per_iteration": 8,
  "proposer": {
    "base_url": "http://127.0.0.1:18481/v1",
    "model": "inkling-2-mini",
    "tokenizer": "/path/to/packs/inkling-r6-3p/inkling-2-mini",
    "max_prompt_tokens": 3500,
    "concurrency": 8,
    "launch": {
      "argv": [
        "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve",
        "--model", "/path/to/packs/inkling-r6-3p/inkling-2-mini",
        "--host", "127.0.0.1", "--port", "18481",
        "--ctx-size", "32768", "--max-concurrent", "8",
        "--warmup-full", "--no-plugins", "--no-vision",
        "--shutdown-persist-secs", "0", "--log-file", "off"
      ],
      "cwd": "/path/to/workdir",
      "environment": {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}
    },
    "request": {
      "reasoning_effort": "low",
      "temperature": 0.45,
      "top_p": 0.95,
      "max_tokens": 9216,
      "seed": 20261208
    },
    "artifacts": [
      {"path": "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve", "sha256": "..."}
    ]
  },
  "target": {
    "source": {"path": "fp_quantized.h", "sha256": "..."},
    "replay_source": {"path": "library_0.metal", "sha256": "..."},
    "replay_scope": {"spans": [{"start": 126367, "end": 126679}], "max_source_bytes": 232797}
  },
  "scope": {"spans": [{"start": 6645, "end": 6957}], "max_source_bytes": 112730},
  "context": "Target: QuantizedBlockLoader::load_unsafe() in fp_quantized.h (41.5% GPU time). Members: const device uint8_t* src (8B aligned), scales, threadgroup T* dst (32B aligned), inv_scale_enc. Guard NVFP4 fast path with if constexpr (bits == 4 && group_size == 16 && n_reads == 8 && !has_global_scale)...",
  "diagnostics": {
    "include_dirs": ["/path/to/mlx-serve/lib/mlx-src"],
    "function": "nvfp4_gather_qmm_rhs_bfloat16_t_gs_16_b_4_hgs_0_t_1",
    "metal_std": "metal3.1",
    "translation_unit": {"path": "/path/to/mlx-src/mlx/backend/metal/kernels/fp_quantized.metal", "sha256": "..."},
    "target_file": "mlx/backend/metal/kernels/fp_quantized.h"
  },
  "cases": [
    {"id": "prefill-med", "pipeline": "pipeline_0", "capture": {"path": "cap-train-1/capture/capture.json", "sha256": "..."}}
  ],
  "held_out_cases": [
    {"id": "prefill-long", "pipeline": "pipeline_0", "capture": {"path": "cap-heldout/capture/capture.json", "sha256": "..."}}
  ],
  "search": {"screen_rounds": 2, "confirm_rounds": 5},
  "budgets": {
    "generation_seconds": 1200, "iteration_seconds": 1800, "total_seconds": 5400,
    "generation_bytes": 16777216, "iteration_bytes": 6442450944, "total_bytes": 25769803776
  },
  "finalization": {
    "recipe": {"path": "finalization/recipe.json", "sha256": "..."},
    "overlay_target": "lib/mlx-src/mlx/backend/metal/kernels/fp_quantized.h",
    "preimage_sha256": "...",
    "candidate_manifest": {"path": "finalization/candidate-manifest-template.json", "sha256": "..."},
    "benchmark": {"path": "finalization/served-benchmark.json", "sha256": "..."}
  }
}
```

Key requirements for `finalization`:
- `candidate-manifest-template.json` **must** use `{build}` placeholders (`{build}/source/zig-out/bin/mlx-serve`, `{build}/source`, `{build}/home`) and match the `--port` declared in `recipe.json`'s `invocation.argv`.
- `recipe.json` generated via `metal_xray.engine_build.mlx_serve_recipe(...)` or `cooler_recipe(...)` automatically scales `-j` to `max(2, cpu_count - 2)` (pass `jobs=N` to override) and ignores macOS `.DS_Store` metadata.
- On laptops running heavy prefill served benchmarks, set `"sample_cooldown_seconds": 1.5` in `served-benchmark.json` so GPU duty cycle stays within sustained thermal limits instead of triggering silent PPT throttling.

### Step 4: Run, Monitor, and Resume
```bash
# Start optimization (owns proposer lifecycle, AIR forensics, GPU screening, held-out & served gate)
metal-xray optimize-engine runs/nvfp4-live/nvfp4-loader-optimizer.json \
  --output runs/nvfp4-live/run-01

# Safe resume after Ctrl-C, sleep, or generation timeout (reuses verified responses & rounds)
metal-xray optimize-engine runs/nvfp4-live/nvfp4-loader-optimizer.json \
  --output runs/nvfp4-live/run-01 --resume

# Live or post-run summary report
metal-xray optimize-report runs/nvfp4-live/run-01

# Multi-engine sequential campaign
metal-xray optimize-engines campaign.json --output runs/campaign-01
```

### Step 5: Standalone Served Verification & Upstream Engine Validation
To re-run only the uninstrumented served benchmark against already-sealed baseline and candidate build receipts (zero rebuild wait):
```bash
metal-xray engine-benchmark runs/nvfp4-live/served-r000-c00/engine/served-manifest-paced.json \
  --output runs/nvfp4-live/served-r000-c00/engine/served-check
```

Before opening an upstream PR in `mlx-serve`, also run `mlx-serve`'s own benchmark & test gates on a real Mac:
```bash
# 1. Run mlx-serve's llmprobe benchmark (A-B-A on AC power, shipping defaults)
BINARY=/path/to/candidate/zig-out/bin/mlx-serve ./tests/bench.sh --only <model>

# 2. Run real-Mac Zig tests (kernel/quant tests skip on CI runners)
zig build test
```

---

## 5. Reference Result: Autonomous NVFP4 MoE Optimization on `mlx-serve`

Running the workflow above on an **Apple M2 Max (64 GB)** with local **Inkling-2-Mini `r6` (`t=3`)** targeting `QuantizedBlockLoader::load_unsafe()` in `mlx/backend/metal/kernels/fp_quantized.h` (inner K-loop of `nvfp4_gather_qmm_rhs`, **41.5%** of `mlx-serve` GPU time):

1. **AIR Forensics:** Header-overlay compilation of `fp_quantized.h` inside `fp_quantized.metal` flagged `vec_coalesced=0`, `8B/iter` scalar loads, `strided_or_gather=6`, `barriers=16 (in_loop=8)`.
2. **Adapter Generation (`2×8` batches):** `16/16` valid, `12/12` unique compiled (**100%**), `11/12` bit-exact (**91.7%**), `11/11` faster than production MLX. Winner **`r000-c00`** emitted a guarded `if constexpr (bits == 4 && group_size == 16 && n_reads == 8 && !has_global_scale)` path issuing one 8-byte `uint2` load, `half2` SIMD bit-shift `fp4_e2m1` unpacking, and two 16-byte `threadgroup uint4*` stores.
3. **Isolated GPU Replay (`capture-benchmark`, 391 MB capture):** **`GPU_TIMESTAMP_VERIFIED_FASTER` `1.0583×` (+5.83%)**, 95% CI `[1.0521, 1.0635]` on `M=936` (`0` byte mismatches across `23+ GB` checked; `+6.6%` raw on held-out `M=2088`).
4. **End-to-End Uninstrumented Served Gate (`engine-benchmark`, 10+10 ABBA/BAAB rounds, `1.5s` cooldown):** **`SERVED_VERIFIED_FASTER`** (`ok: true`, `accepted_optimization: true`, identical outputs, `memory_ratio: 1.0004`):
   - **Screen:** `tokens_per_second` **`1.0454×` (+4.54%)**, CI `[1.0355, 1.0563]`; `ttft_ms` **`1.0504×` (+5.04%)**, CI `[1.0405, 1.0620]` (A/A before `1.0034×`, after `0.9934×`).
   - **Confirm:** `tokens_per_second` **`1.0369×` (+3.69%)**, CI `[1.0240, 1.0502]`; `ttft_ms` **`1.0435×` (+4.35%)**, CI `[1.0317, 1.0555]` (A/A before `1.0038×`, after `0.9985×`).
