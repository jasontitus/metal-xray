# Metal X-Ray Workflows (Sushi / Zig Cooler, MLX / `mlx-serve`, and Autonomous Inkling Search)

Invoke the skill's launcher via `<skill-dir>/scripts/metal-xray` (shown below as `./scripts/metal-xray` from inside `skills/metal-xray/`, or `metal-xray` after `pip install -e .`) so commands work straight from a git clone or skill symlink without global installation.

---

## 1. Sushi / Zig-Embedded Metal & Cooler Workflows

### 1.1 Analyze a Zig-embedded Metal shader & reflect PSO limits
`metal-xray` extracts Metal multiline strings (`\\...`) and `@embedFile("...")` literals directly from `.zig` `const` declarations without running `zig`:

```bash
./scripts/metal-xray analyze /path/to/sushi/src/qwen4/qwen4_hc.zig \
  --zig-symbol HC_FUSED8_D_SOURCE \
  --function sushi_hc_read_d8 \
  --chip local \
  --reflect-pso
```
Pass `--chip local` whenever using `--reflect-pso`: reflection verifies compile options (`metal_std`, `fast_math`, `defines`), records `pso_reflection_device`, and fails closed with exit `2` (`DEVICE_MISMATCH`) if `--chip`'s GPU family differs from local hardware (omit `--reflect-pso` when modeling another GPU family offline). When specializing via `--capture-fc <capture.json>`, default `constants: []` pipelines are ranked alongside specialized pipelines by dispatch count, and tied top counts set `capture_fc.ambiguous_tie = true` (withholding ranking until `--fc` or per-kernel `--fc-json` covers all differing indices). For Metal 4 Sushi runs, `stream-profile sushi.json --dispatch precise` captures exact `MTL4CounterHeap` per-kernel timings + live FCs into `timeline.jsonl`, which `analyze-trace timeline.jsonl --source-dir ... [--phase 2]` specializes automatically without `--metal3-counters`.

### 1.2 Probe function-constant-specialized kernels & cache per-device picks (`pick`)
Production `.metallib` kernels in Sushi specialize on Metal `function_constant`s (`ROWS`, `BK`, `DK`, `BITS`, `NSG`, `HAS_GATE`). Put all variants inside **one** `.metal` source file (under distinct `function_name`s or specialized via `"constants"`; per-variant `source_file` keys are rejected so a variant can never accidentally benchmark baseline against itself). Supported buffer `"init"` strings: `zeros`, `f32_rand`, `f16_rand`, `bf16_rand`, `u8_quant`, `u32_array`, `f32_array`, `scalar_u32`, `scalar_f32`, `hex_bytes`. Supported check `"dtype"` strings: `f32`, `f16`, `bf16`, `u32`, `i32`, `u8` (check **every** written output buffer for `atol: 0, rtol: 0` when bit-exact):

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
      "constants": [
        {"index": 0, "type": "int", "value": 7},
        {"index": 1, "type": "int", "value": 2560}
      ]
    },
    {
      "label": "unroll-disable",
      "function_name": "sushi_hc_read_d8_nu",
      "threads": [256, 1, 1],
      "grid": [10, 1, 1],
      "constants": [
        {"index": 0, "type": "int", "value": 7},
        {"index": 1, "type": "int", "value": 2560}
      ]
    }
  ],
  "buffers": [
    {"binding_index": 0, "size_bytes": 143360, "init": "bf16_rand"},
    {"binding_index": 1, "size_bytes": 71680, "init": "zeros", "writable": true}
  ],
  "checks": [
    {"buffer_index": 1, "elements": 17920, "dtype": "f32"}
  ],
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


### 1.2b Reading cached device picks inside an engine (`read_pick`) & tail-canary testing (`diff-test`)
```python
from metal_xray.pick import read_pick

entry = read_pick("sushi_hc_read_d8_rows7.json")  # None if unmeasured on this device, else {"winner": "...", ...}
```
`read_pick` returns `None` when the current device+toolchain+runner verification contract has no verified pick (never guesses), and `~/.metal-xray/pick.json` can be copied across Macs safely because cache keys embed `registryID`, GPU family flags, compiler SHA-256, SDK build, `runner_source_sha256`, and `verification_contract`.

For symbolic aligned + odd-tail canary verification before timing (pass `--atol 0 --rtol 0` for bit-exact kernels; CLI defaults are `0.01`; `diff-test` exits `2` on parity mismatch/refusal and `130` on `INTERRUPTED` worker probes):
```bash
./scripts/metal-xray diff-test --baseline ref.metal --candidate cand.metal --function rms_norm \
  --base-dispatch '{"threads":[128,1,1],"grid":["M",1,1]}' \
  --dims M,N --output-elements 'M*N' --buffer-elements '{"0":"M*N","1":"N"}' \
  --workload '{"M":64,"N":4096,"eps":0.00001}' \
  --cases '[{"M":1,"N":4096,"eps":0.00001},{"M":5,"N":37,"eps":0.00001}]' \
  --params-abi '[{"name":"M","metal_type":"uint"},{"name":"N","metal_type":"uint"},{"name":"eps","metal_type":"float"}]' \
  --atol 0 --rtol 0
```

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

### 1.4 End-to-end engine-agnostic confirmation (`npx llmprobe --bench-only`)
Probe any OpenAI-compatible engine (`sushi`, `mlx-serve`, `omlx`, `llama-server`) externally using `npx -y llmprobe@latest ... --bench-only` wrapped in symmetric **ABBA** boots (`A, B, B, A`) with isolated `HOME`, `gpu-lock.sh` coordination, and `[spec-stats] mode=` engagement verification:

```bash
./scripts/metal-xray llmprobe \
  --baseline-cmd '/path/to/base/zig-out/bin/sushi --serve --model /path/to/model --host 127.0.0.1 --port {port}' \
  --candidate-cmd '/path/to/cand/zig-out/bin/sushi --serve --model /path/to/model --host 127.0.0.1 --port {port}' \
  --rungs 4k,16k --runs 3 --rounds 1 --settle-seconds 10 \
  --output runs/sushi-llmprobe-abba
```

Or probe an already-running server without stopping it:
```bash
./scripts/metal-xray llmprobe --url 127.0.0.1:12345 --rungs 4k,16k --output runs/live-probe
```

*(Only compare same-methodology cells: `llmprobe --bench-only` cold-prefill rungs vs `llmprobe --bench-only`, and internal `sushi bench` restore-window runs vs `sushi bench`. `metal-xray llmprobe` enforces a second pre-prompt `--thermal-gate` after model weights load, computes `gpu_mhz_median` over active GPU residency samples so `~396 MHz` model-load idle clocks never dilute active `~1620 MHz` compute clocks, rejects cross-arm model-identity mismatches, pairs context-scaling rungs strictly by `(scenario, target_tokens, label)`, and omits multi-rung headline `speedup_x` via `omitted_reason` when `llmprobe` emits no top-level aggregate.)*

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
4. **Confirm externally with engine-agnostic `npx llmprobe --bench-only` ABBA (or `engine-benchmark`):**
   ```bash
   ./scripts/metal-xray llmprobe \
     --baseline-cmd '/path/to/base/zig-out/bin/mlx-serve --serve --model /path/to/model --host 127.0.0.1 --port {port} --mtp --warmup-full' \
     --candidate-cmd '/path/to/cand/zig-out/bin/mlx-serve --serve --model /path/to/model --host 127.0.0.1 --port {port} --mtp --warmup-full' \
     --rungs 4k,16k --rounds 1 --settle-seconds 10 \
     --output runs/mlx-serve-llmprobe-abba
   ```
   (For sealed build-receipt gating inside `optimize-engine`, `./scripts/metal-xray engine-benchmark served-experiment.json --output runs/served-01` is also supported; set `"sample_cooldown_seconds": 1.5` on laptops.)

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
   Key manifest rules (see `docs/adapter-workflow.md` in the `metal-xray` repository):
   - Keep `request` at trained defaults: `"reasoning_effort": "low"`, `"temperature": 0.45`, `"top_p": 0.95`, `"max_tokens": 9216`.
   - Put exact member types / template guards / alignment invariants on **line 1 of `"context"`** so they appear alongside the 9 compiler-derived `diagnostics` AIR lines.
