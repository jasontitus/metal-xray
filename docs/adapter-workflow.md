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

### Step 1: Install `metal-xray` with Proposal & Adapter-Export Support
If your machine has a stale pip index configured, pass `--isolated`:

```bash
cd /path/to/metal-xray
/path/to/.venv/bin/pip install --isolated -e '.[proposals,export]'
```

Verify the CLI and test suite:
```bash
/path/to/.venv/bin/metal-xray --help
PYTHONPATH=src /path/to/.venv/bin/python -m unittest discover -s tests -p "test_*.py" -q
```

### Step 2: Download & Export the 140 MB Inkling-2-Mini Metal-Loop Adapter
No separate training repository (`inkling-adaptive-loop`) or 19 GB fp16 base model is required. Because the Round 6 Metal-Loop adapter ([`sliderforthewin/inkling-2-mini-metal-loop-r6`](https://huggingface.co/sliderforthewin/inkling-2-mini-metal-loop-r6), `140 MB`) trains 48 recurrent message-gate controller matrices (`layers.6..17.*_message_gate.*`) and `message_input.query` in addition to attention LoRAs, `mlx-serve --lora` cannot attach it as a standard PEFT-only runtime LoRA. Instead, `metal-xray export-adapter` fuses the 140 MB adapter onto a local [`ddalcu/Inkling-2-Mini-MLX-8bit`](https://huggingface.co/ddalcu/Inkling-2-Mini-MLX-8bit) directory in ~15 seconds while keeping the untouched 15.65 GB base shards as symlinks:

```bash
# 1. Ensure the quantized base checkpoint is present locally (via mlx-serve or hf)
mlx-serve pull ddalcu/Inkling-2-Mini-MLX-8bit

# 2. Download ONLY the 140 MB Round 6 adapter from HuggingFace
hf download sliderforthewin/inkling-2-mini-metal-loop-r6 --local-dir ./r6-adapter

# 3. Export a ready-to-serve pack at t=3 recurrent passes (recommended: ~3x faster decode, 80% Metal-4 verified-fast)
/path/to/.venv/bin/metal-xray export-adapter \
  --base ~/.mlx-serve/models/ddalcu/Inkling-2-Mini-MLX-8bit \
  --adapter ./r6-adapter \
  --out ./packs/inkling-r6-3p \
  --passes 3

# Optional: re-verify all input/output SHA-256 hashes and tensor ownership
/path/to/.venv/bin/metal-xray export-adapter --verify ./packs/inkling-r6-3p
```

> **Note:** Pass `--passes 6`, `9`, or `12` to export other recurrent loop depths from the exact same 140 MB adapter (`r4`/`r5` adapters work identically). Note that `<out>/adapter-export.json` records local `--base` and `--adapter` paths for `export-adapter --verify` integrity checks, so treat it as a local receipt (scrub or omit local paths before publishing a merged folder). If you prefer downloading a pre-merged standalone directory without running `export-adapter`, [`sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit`](https://huggingface.co/sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit) is also available directly via `hf download`.

Smoke-test serving the exported pack manually (pass `--shutdown-persist-secs 0` so `mlx-serve` does not write `model-settings.json` into the pack directory; the coordinator will later launch and stop its own owned instance on a free port):
```bash
mlx-serve \
  --model ./packs/inkling-r6-3p \
  --host 127.0.0.1 --port 11234 \
  --ctx-size 32768 --max-concurrent 8 \
  --warmup-full --no-plugins --no-vision \
  --shutdown-persist-secs 0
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
    "tokenizer": "/path/to/packs/inkling-r6-3p",
    "max_prompt_tokens": 3500,
    "concurrency": 8,
    "launch": {
      "argv": [
        "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve",
        "--model", "/path/to/packs/inkling-r6-3p",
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

---

## 6. Reference Result: One-Pragma Decode Win on Sushi Qwen4 (`sushi_hc_read_d8`)

Same workflow, aimed at a **hand-written Zig/Metal engine** rather than MLX's C++ kernel headers. Sushi Qwen4 (`475c41c6`, `mlx-c` 1.9.3 release dylibs, M2 Max 64 GB) emits **147,480 shader intervals** in a `Metal System Trace` of a 4k/8k/16k `sushi bench`; ranking them by sampled GPU time splits cleanly into prefill and decode bursts and names the targets (no capture instrumentation needed):

| Kernel | Decode share | Prefill share | Notes |
| :--- | ---: | ---: | :--- |
| `sushi_gated_fold_pair_tr_simd` | **14.87%** | 5.58% | fused routed pair + shared gate/up |
| `sushi_attn_qsa256_qsplit` | 8.94% | 3.76% | paged quantized KV decode attention |
| `sushi_gated_fold_down_tr_simd` | 8.22% | 3.04% | fused routed down + shared down |
| `sushi_hc_read_d8` | **11.68%** | 4.70% | hyper-connection fused 4-bit down-read |
| `sushi_hc_read_u8` | 4.49% | — | hyper-connection up-read |
| `sushi_exl3_k4_gemm_simdmat_32` | — | **~35%** | trellis-decode prefill GEMM |

### 6.1 The defect: `#pragma clang loop unroll(full)` on a runtime-bounded row loop

`HC_FUSED8_D_SOURCE` unrolled its row loop fully while the bound was a *compile-time* `ROWS` (1..8) but the body was guarded by `if (r >= ROWS) break;`. With `ROWS=7..8` the unrolled body's live 32-bit registers exceeded 96, and the PSO was capped at **384 threads/threadgroup** (M2 Max allows 1024). Two consequences, both measurable in one probe:

```
# metal-xray run_probe_local(mode="sweep") reports the PSO limit directly
sushi_hc_read_d8  ROWS=7   maxTotalThreadsPerThreadgroup: 384 -> 640
```

### 6.2 The fix (one line, bit-exact)

```zig
// runs/sushi-qwen4-eval/.../src/qwen4/qwen4_hc.zig  (HC_FUSED8_D_SOURCE, ROWS >= 2 path)
-    \\#pragma clang loop unroll(full)
-    \\for (int r = 0; r < 8; ++r) {
-    \\  if (r >= ROWS) break;
+    \\#pragma clang loop unroll(disable)
+    \\for (int r = 0; r < ROWS; ++r) {
     \\  const int rr = (ROWS == 1) ? int(row0) : metal::min(int(row0) + r, NROWS - 1);
```

`ROWS` is `constant constexpr`, so the loop bound change is a no-op; the pragma is the whole optimization. Parity is **bit-exact** (`atol=0, rtol=0`, `max_abs_diff = 0.0`) at every shape because the reduction tree and accumulation order are untouched.

### 6.3 Per-shape kernel evidence (live M2 Max, `repeats_per_cb=20`, ABBA × 5)

| `ROWS` | baseline µs | patched µs | speedup | `maxTotalThreadsPerThreadgroup` |
| ---: | ---: | ---: | ---: | :--- |
| 2 | 34.12 | 38.45 | 0.888× | 640 → 640 |
| 3 | 44.89 | 51.65 | 0.869× | 512 → 640 |
| 4 | 28.47 | 28.88 | 0.986× | 448 → 640 |
| 6 | 150.11 | 84.23 | **1.782×** | 384 → 640 |
| 7 | 242.12 | 94.31 | **2.567×** | 384 → 640 |
| 8 | 344.01 | 105.96 | **3.247×** | 384 → 640 |

The win is a pure occupancy effect and scales with the unrolled body: at `ROWS ≤ 3` the original body already fits, so disabling unroll costs ~11% there (a few µs per step). Real MTP decode runs `ROWS = 7..8`, where the regression never appears.

### 6.4 End-to-end uninstrumented result (`sushi bench`, identical args, interleaved A/B)

| Rung | baseline decode tok/s (median) | patched (median) | delta |
| :--- | ---: | ---: | ---: |
| 4k | 88.75 (6 runs: 85.7–91.0) | **99.65** (6 runs: 99.2–100.9) | **+12.3%** |
| 8k | 92.60 | 92.45 | −0.2% (noise) |
| 16k | 90.90 | **99.90** | **+9.9%** |

Every patched 4k sample exceeded every baseline sample; no overlap. Prefill tok/s and TTFT were unchanged (as expected — the kernel is decode-dominant).

**This is an `apple7`/`apple8` result. It must not be shipped unconditionally — see 6.5.**

### 6.5 Cross-generation check: the same pragma is a 30% *loss* on `apple10`

The fix only helps when the unrolled body caps the threadgroup below 1024. That cap is a property of the compiled register count, not of the source, so it has to be measured per generation. Same source, same probe, three machines (`run_probe_on_remote_mac`, `repeats_per_cb=40`, ABBA × 11):

| Chip | Family | baseline cap | patched cap | `ROWS=7` | `ROWS=8` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Apple M1 (`m1-mini.local`) | `apple7` | 384 | 640 | **3.19×** | **3.32×** (pick) |
| Apple M2 Max (local) | `apple8` | 384 | 640 | **2.53×** (pick) | **4.68×** (pick) |
| Apple M4 Pro (`m4-mini.local`) | `apple9` | 1024 | 1024 | **0.88×** (pick: `unroll-full` 1.14×) | **0.93×** (pick: `unroll-full` 1.07×) |
| Apple M5 Max (`m5-macbook`) | `apple10` | 1024 | 1024 | **0.86×** (pick: `unroll-full` 1.16×) | **0.38×** (pick: `unroll-full` 2.67×) |

All bit-exact (`bit_exact: true`, both output buffers checked). **The cliff is `apple7`/`apple8`-only.** From `apple9` on, the unrolled body already permits 1024 threads a threadgroup, so disabling unroll buys no occupancy and only costs instruction-level parallelism: a tool-verified **12.5% regression (`0.875×`) at `ROWS=7` and 6.5% regression (`0.935×`) at `ROWS=8` on a confirmed-idle M4 Pro**, and a **62.5% regression (`0.375×`) at `ROWS=8` on M5 Max**. Even on M2 Max (`apple8`), `metal-xray pick` across `ROWS=2..8` confirms the crossover is at `ROWS=4`: `ROWS=2` (`640 → 640`, `unroll-full` wins `1.11×`) and `ROWS=3` (`512 → 640`, `unroll-full` wins `1.13×`) prefer the unrolled body, while `ROWS=4..8` (`448/384 → 640`) switch to `unroll-disable` (`1.04×`, `1.07×`, `1.77×`, `2.53×`, `4.68×`). Treat `apple10`/`apple11` as "no cliff" until measured otherwise.

**Read that table as cap-first, not time-first.** The `max_threads_per_tg` column comes from compiling the kernel and building a pipeline state, which never dispatches to the GPU, so it is exact on a busy machine. The timing columns require an uncontended GPU: M1, M2 Max (`ROWS=2..8`), M4 Pro (`ROWS=7..8`), and M5 Max (`ROWS=8`) were all measured via `metal-xray pick` under `gpu-lock.sh run` with zero competing workloads (`metal-xray pick` and `worker-status` now also detect `~/.sushi/runs/QUIET` markers and unlocked active training/eval processes and refuse to collide unless `--allow-contended` is passed).

**Upstream shape (implemented in both `metal-xray` and Sushi):** `metal-xray pick` runs the bit-exactness gate, paired ABBA timing, `flock`-synchronized device-scoped cache (`~/.metal-xray/pick.json`), and `read_pick`; see [`docs/handoff-probe-and-pick.md`](handoff-probe-and-pick.md). Sushi (`perf/qwen4-hc-d8-pick`) compiles both `"sushi_hc_read_d8"` and `"sushi_hc_read_d8_nu"` into `sushi.metallib`, settles `ROWS=2..8` before pipeline seal (`settleHcFused8D`) by checking `~/.metal-xray/pick.json` (device `registry_id` + PSO `max_threads_per_tg` match), then the embedded `qwen4_hc_picks.json` table (`apple_gpu_generation` + PSO `max_threads_per_tg` match), and falling back to a live bit-exactness + paired ABBA micro-probe that persists its pick on unknown hardware.

### 6.6 Rejected: the `sushi_attn_qsa256_qsplit` "dead threadgroup memory" fix

The plan was to collapse `KVs16[256*24]` + `KVs32[256*40]` (32,768 B if both are allocated) into one buffer. Measured PSO reflection on the real source with production constants (`BK=16`, `DK=DV=256`, `BITS=4`, `NSG=8`, `NSGT=8`):

| Variant | `static_tg_bytes` | `max_threads_per_tg` (M2 Max) | `max_threads_per_tg` (M4 Pro) |
| :--- | ---: | ---: | ---: |
| as written, `BK=16` | **12,288** | 384 | **1024** |
| as written, `BK=32` | 20,480 | 384 | — |
| single max-sized buffer | 20,480 | 384 | — |
| exact `max(DK*(BK+8), BK*(DV+8))` | 12,288 | 384 | — |
| Q staged in threadgroup memory | 20,480 | 512 | 1024 |

Metal already eliminates the array the `BK` ternary does not select, so **the premise was false** and there was nothing to reclaim. The real limiter is registers: `max_threads_per_tg = 384`, which is why the engine's ladder steps `asked 16 → runs 8` (`[engine] split-K attention (BK 16) runs 8 simdgroups a group on this GPU (asked 16)`).

Staging the query fragment in threadgroup memory instead of registers does raise the cap (`384 → 512`, `static_tg_bytes 12,288 → 20,480`), but it is not shippable:

- It needs `gqa ≤ 16`; the engine's own `nsgt` probe builds a synthetic shape with `hq = nsg*8 = 64`, i.e. `gqa = 64`, so the ladder still refuses `nsgt=16` and the occupancy never materialises.
- Measured end to end (`sushi bench` 4k, 6 interleaved pairs): **0.967×** (median 84.15 vs 87.05 tok/s) with the granted `nsgt` unchanged at 8.
- On `apple9` the kernel already permits 1024 threads as written, so there is nothing to raise, and registers/L1/threadgroup share one dynamic SRAM pool there — the extra 8 KiB of staging is a loss by construction.

### 6.7 Method notes (what made this pass work, and what does not)

- **`controlled_compare` is the wrong tool for a 50–300 µs dispatch on a laptop.** Its A/A and noise gates rejected *every* candidate here (`A/A control ratio outside [0.98,1.02]`, `GPU timestamp variability exceeds noise gate`) because AGX clocks drift between command buffers. What works: one `run_probe_local(mode="sweep")` process, `idempotent: true`, `repeats_per_cb: 20`, `abba_rounds: 5`, and a **ratio of paired samples**, with `pso_max_threads_per_tg` as the mechanism check.
- **`abba_rounds` supports two to four candidates** via rotated palindromic ABBA rounds (`0..K-1, K-1..0`); for 5+ candidates use `iters = 2 * rounds` (rotated alternating pass pairs) instead.
- **`run_probe_on_remote_mac` was broken on every current Mac** (`zsh:1: read-only variable: status`): the reachability preflight ran through the remote *login* shell, and `status` is a read-only special parameter in zsh. It now runs under `/bin/bash -c` with a non-reserved name, which is what makes the cross-generation table above a single command.
- **The same recipe does not transfer blindly.** `sushi_hc_read_u8` (`HC_FUSED8_U_SOURCE`) got *slower* with `unroll(disable)` (**0.65×**) because its body is small and instruction-level parallelism, not occupancy, is its limiter. Every candidate needs its own A/B.
- **`sushi_exl3_k4_gemm_simdmat_32` resisted five rewrites** (256-thread `simdgroup_matrix`, threadgroup-staged `half4` operands, 4-column reuse, shared B-fragment reuse): `0.87×`–`1.02×`, all bit-exact. Its bottleneck is trellis decode throughput, not the memory path the AIR digest suggested — a reminder to treat the digest as a hypothesis generator, not a verdict.
- **A production `.metallib` cannot be censused for occupancy.** Every Sushi kernel is function-constant-specialized, so `newComputePipelineStateWithDescriptor:` fails with *"Use newFunctionWithName:constantValues:"*. `metal-xray` must compile the source with the concrete constants (which `run_probe_local` does) to read `pso_max_threads_per_tg` / `pso_static_tg_bytes`.
- **A 230 s Sushi rebuild is one `zig build-exe`, not a parallelism problem.** `zig build` already schedules the metallib fan-out across all cores (`user 122 s` vs `real 30 s` on a 12-core M2 Max) and defaults to `nproc` jobs, so `-j10` would *reduce* parallelism. `-Darchs=qwen4` alone does not build (`dsv41_*_fold.zig` needs its arch). A cached no-op rebuild is 0.32 s, so the cost is entirely the single-module recompile a kernel-source edit triggers: screen candidates in the standalone runner, and keep engine rebuilds for the one finalist.
- **On a shared Mac, only compile-time evidence is safe to take.** The GPU lock script protects against other `metal-xray` probes, not against a training run that never takes it, so `lock_free` is not evidence the machine is idle. `reflect`/PSO reflection (`pso_max_threads_per_tg`, `pso_static_tg_bytes`, register estimates) is CPU-only and stays exact; any timing needs the host confirmed idle, otherwise report the interval and mark the number provisional.
