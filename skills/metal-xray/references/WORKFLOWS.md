# Metal X-Ray Workflows (Sushi / Zig Cooler, MLX / `mlx-serve`, and Autonomous Inkling Search)

All commands below use [`../scripts/metal-xray`](../scripts/metal-xray) so they work straight from a git clone or skill symlink without global installation.

---

## 1. Sushi / Zig-Embedded Metal & Cooler Workflows

### 1.1 Analyze a Zig-embedded Metal shader & reflect PSO limits
`metal-xray` extracts Metal multiline strings (`\\...`) and `@embedFile("...")` literals directly from `.zig` `const` declarations without running `zig`:

```bash
./scripts/metal-xray analyze /path/to/sushi/src/qwen4/qwen4_hc.zig \
  --zig-symbol HC_FUSED8_D_SOURCE \
  --function sushi_hc_read_d8 \
  --chip m2_max_38c \
  --reflect-pso
```

### 1.2 Probe function-constant-specialized kernels & cache per-device picks (`pick`)
Production `.metallib` kernels in Sushi specialize on Metal `function_constant`s (`ROWS`, `BK`, `DK`, `BITS`, `NSG`, `HAS_GATE`). Build a variant JSON spec (`spec.json`) with concrete `"function_constants"` and `"check_buffers"` (checking **every** written output buffer for `atol: 0, rtol: 0` when bit-exact):

```json
{
  "id": "sushi_hc_read_d8_rows7",
  "source_file": "/path/to/hc_d8.metal",
  "variants": [
    {
      "label": "unroll-full",
      "function_name": "sushi_hc_read_d8",
      "threads": [256, 1, 1],
      "grid": [10, 1, 1],
      "function_constants": {
        "0": {"type": "int", "value": 7},
        "1": {"type": "int", "value": 2560}
      }
    },
    {
      "label": "unroll-disable",
      "function_name": "sushi_hc_read_d8_nu",
      "threads": [256, 1, 1],
      "grid": [10, 1, 1],
      "function_constants": {
        "0": {"type": "int", "value": 7},
        "1": {"type": "int", "value": 2560}
      }
    }
  ],
  "buffers": [
    {"index": 0, "elements": 71680, "dtype": "bfloat16", "init": "deterministic_normal"},
    {"index": 1, "elements": 17920, "dtype": "float32", "init": "zeros"}
  ],
  "check_buffer_index": 1,
  "check_elements": 17920,
  "check_dtype": "float32",
  "atol": 0.0,
  "rtol": 0.0,
  "idempotent": true
}
```

Run across local and remote Apple Silicon generations in parallel (automatically coordinating via `gpu-lock.sh run` and refusing contended GPUs):

```bash
./scripts/metal-xray pick spec.json \
  --hosts local,mac-studio.local,m4-mini.local \
  --rounds 5 --repeats 30
```

- **2 variants:** Runs paired ABBA (`A, B, B, A`) per round.
- **3 or 4 variants:** The native runner automatically executes **4-way palindromic ABBA** (`0, 1, ..., K-1, K-1, ..., 1, 0`) inside single command buffers so linear clock/thermal drift cancels across all candidates in one sweep.

### 1.3 Capture & replay live Sushi Cooler dispatches
```bash
# Generate a version-checked Cooler capture overlay (never mutates the sushi checkout)
./scripts/metal-xray capture-prepare /path/to/sushi \
  --backend sushi-cooler --output /tmp/cooler-overlay

# Seal offline metallib compilation provenance for source-backed candidate replacement
./scripts/metal-xray capture-seal compilation.json --output runs/seal
./scripts/metal-xray capture-benchmark runs/cap-01/capture \
  --provenance runs/seal/provenance.json \
  --candidate-source candidate.metal --pipeline pipeline_0 --rounds 5
```

### 1.4 End-to-end Sushi confirmation
Always confirm decode & prefill throughput + GPU energy (`gpu_mj_per_token`) with symmetric interleaved ABBA passes of `sushi bench` under `scripts/gpu-lock.sh`:
```bash
/path/to/sushi/scripts/gpu-lock.sh run "bench-abba" --max-min 10 -- \
  /path/to/sushi/zig-out/bin/sushi bench \
  --model /path/to/model --rungs 4k,16k --tokens 128 --code-only --out /tmp/bench-arm
```

---

## 2. MLX / `mlx-serve` Kernel Header Workflows

1. **Rank hot shaders in prompt mode:**
   ```bash
   ./scripts/metal-xray shader-profile production-mlx-serve.json \
     --prompt "Explain Metal simdgroup_matrix." --seconds 10 --max-tokens 128 \
     --output runs/shader-prof
   ```
2. **Generate an `mlx-serve` capture overlay (covers both MLX and `mlx-serve` custom Metal extensions):**
   ```bash
   ./scripts/metal-xray capture-prepare /path/to/mlx-serve \
     --backend mlx --engine mlx-serve --output runs/serve-overlay
   ```
   Build in a copied source tree (never your clean checkout), launch with `--no-plugins`, and record 2+ training windows and 1+ held-out window via `./scripts/metal-xray engine-capture cap.json --output runs/cap-01`.
3. **Benchmark candidate edits on frozen allocations:**
   ```bash
   ./scripts/metal-xray capture-benchmark runs/cap-01/capture \
     --candidate-source candidate_library.metal --pipeline pipeline_0 --rounds 5
   ```
4. **Confirm with uninstrumented HTTP served A/A + ABBA:**
   ```bash
   ./scripts/metal-xray engine-benchmark served-experiment.json --output runs/served-01
   ```
   (Set `"sample_cooldown_seconds": 1.5` on laptops to prevent sustained-power PPT throttling during long prefill benchmarks.)

---

## 3. Autonomous Search with the 140 MB Inkling-2-Mini Metal-Loop Adapter

Requires `pip install --isolated -e '.[export,proposals]'` inside `metal-xray/.venv`.

1. **Download the 140 MB Round 6 adapter + quantized base and export locally (zero base-shard duplication):**
   ```bash
   # Pull base model once via mlx-serve or hf
   mlx-serve pull ddalcu/Inkling-2-Mini-MLX-8bit
   hf download sliderforthewin/inkling-2-mini-metal-loop-r6 --local-dir ./r6-adapter

   # Fuse Round 6 LoRA + 48 recurrent loop controllers into model-loop-override.safetensors (t=3 passes)
   ./scripts/metal-xray export-adapter \
     --base ~/.mlx-serve/models/ddalcu/Inkling-2-Mini-MLX-8bit \
     --adapter ./r6-adapter \
     --out ./packs/inkling-r6-3p \
     --passes 3
   ```
   *(Verify an existing pack anytime with `./scripts/metal-xray export-adapter --verify ./packs/inkling-r6-3p`.)*

2. **Run `optimize-engine` (owns proposer server lifecycle, stops server before GPU timing, enforces nominal thermals):**
   ```bash
   ./scripts/metal-xray optimize-engine optimizer.json --output runs/opt-01
   # Resume safely after interruption:
   ./scripts/metal-xray optimize-engine optimizer.json --output runs/opt-01 --resume
   # Summarize & export a clean PR patch + Markdown dossier:
   ./scripts/metal-xray optimize-report runs/opt-01 --export-pr runs/opt-01-pr
   ```
   Key manifest rules (see [`../../docs/adapter-workflow.md`](../../docs/adapter-workflow.md)):
   - Keep `request` at trained defaults: `"reasoning_effort": "low"`, `"temperature": 0.45`, `"top_p": 0.95`, `"max_tokens": 9216`.
   - Put exact member types / template guards / alignment invariants on **line 1 of `"context"`** so they appear alongside the 9 compiler-derived `diagnostics` AIR lines.
