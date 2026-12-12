---
name: metal-xray
description: >-
  Profile, diagnose, verify, and optimize Apple Silicon Metal GPU compute kernels (.metal,
  Zig-embedded MSL in Sushi/Cooler, or C++ MLX kernel headers in mlx/mlx-serve) across
  Apple7 (M1) through Apple10 (M5). Use this skill whenever the user asks to optimize a
  Metal shader, speed up an Apple Silicon LLM engine (Sushi, Cooler, MLX, mlx-serve),
  diagnose register or threadgroup SRAM occupancy cliffs, eliminate shared-memory bank
  conflicts, run contention-safe paired or 4-way palindromic ABBA GPU benchmarks, select
  per-device kernel variants with metal-xray pick, or run autonomous kernel search with
  the Inkling Metal-Loop adapter.
---

# Metal X-Ray Optimization Runbook

Use [`./scripts/metal-xray`](./scripts/metal-xray) as the shader profiler, `air64` compiler-forensics engine, bit-exactness oracle, and cross-generation GPU benchmark gate. Never guess hotspots from source reading, never claim GPU speedups on a contended Mac, and never ship an occupancy pragma across Apple Silicon generations without checking `Apple7/8` (fixed partitions) vs. `Apple9/10` (Dynamic Caching).

**Prerequisites:** macOS on Apple Silicon (`Apple7`–`Apple10`), Python 3.9+, Apple Command Line Tools (`clang++` + `Metal.framework`), and Apple Metal Toolchain (`xcrun metal`; zero pip dependencies). Symlinking `skills/metal-xray` into `~/.claude/skills/` or `~/.agents/skills/` runs directly from the checkout; if you copy `skills/metal-xray` out of the repo as a standalone folder, install `pip install -e /path/to/metal-xray` once so `metal-xray` is on `PATH`.

## Fast path: optimizing an engine or kernel

Full CLI recipes for Sushi/Zig, MLX/`mlx-serve`, `read_pick`, `diff-test`, and autonomous Inkling adapter search: [references/WORKFLOWS.md](references/WORKFLOWS.md). Bottleneck physics & concrete MSL levers: [references/REGIME_PLAYBOOK.md](references/REGIME_PLAYBOOK.md) and empirically measured wins/losses: [references/PLAYBOOK.md](references/PLAYBOOK.md).

1. **Check worker GPUs and locks first.**
   ```bash
   ./scripts/metal-xray worker-status --deep-device-info
   ```
   - Configure remote Macs via `METAL_XRAY_WORKER_HOSTS="m1-mini.local,m4-mini.local,local"` and `METAL_XRAY_HOST_CHIPS="m4-mini.local=m4_pro_14c"` (never hardcode personal hostnames or LAN IPs in committed code).
   - **Contention rule:** `lock_free` alone does not prove an idle GPU — check `gpu_busy == false`, `active_workloads == []`, and `quiet_marker == null` (`~/.sushi/runs/QUIET`). On a busy machine, **compile-only PSO reflection (`analyze --reflect-pso`) is still 100% exact**, while GPU timings must wait or queue cleanly via `gpu-lock.sh run`.

2. **Rank real GPU hotspots before touching code.**
   ```bash
   ./scripts/metal-xray shader-profile engine.json \
     --prompt "Explain Apple Silicon threadgroup memory." \
     --seconds 10 --max-tokens 128 --output runs/profile-01
   # For Sushi Metal 4 engines: force Metal 3 counters, inspect 2s phase buckets, and slice past load/prefill:
   ./scripts/metal-xray shader-profile sushi.json --metal3-counters \
     --bucket-seconds 2 --start-after 4.0 --seconds 35 --max-tokens 512 \
     --format markdown --output runs/profile-sushi
   ```
   Inspect `runs/profile-01/shader-profile.json` (or `--format markdown` / `--report-md`) and target kernels with `>= 5–10%` decode or prefill GPU share. Stop optimizing a kernel once its share or remaining headroom cannot move end-to-end tok/s.

3. **Run AIR compiler forensics + hardware PSO reflection.**
   Works directly on `.metal` files (with `-I`/`-D`/`--fc` specialization), `.zig` files embedding Metal multiline strings or `@embedFile(...)`, and across a trace's top-N hotspots via `analyze-trace` (use `--chip local` on a regular shell, or pass an explicit profile like `m2_max_38c` / `m5_max:32c` inside sandboxes that filter IOKit `IOAccelerator` properties):
   ```bash
   ./scripts/metal-xray analyze path/to/kernel.zig --zig-symbol MY_SOURCE \
     --function my_kernel --chip m2_max_38c \
     --dispatch '{"threads":[256,1,1],"grid":[128,1,1]}' --reflect-pso --offline --format markdown
   ./scripts/metal-xray analyze path/to/quantized.metal -I path/to/include \
     --fc 0=64 --fc 1=8 --function affine_qmv_fast_fc_bfloat16_t --format table
   ./scripts/metal-xray analyze-trace runs/profile-sushi/shader-intervals.xml \
     --start-after 4.0 --source-dir path/to/generated-metal --top 8 --format markdown
   ./scripts/metal-xray dossier --phase turn2 --kernel path/to/kernel.zig \
     --zig-symbol MY_SOURCE --function my_kernel --chips m2_max_38c,m4_pro_14c --offline
   ```
   Check four mechanism numbers in `air_profile` / `cost_estimate.bottleneck_flags` before writing any candidate:
   - `pso_max_threads_per_tg`: `< 1024` (`384`, `448`, `512`, `640`) on `Apple7/8` signals register-spill occupancy capping. Kernels with unresolved `[[function_constant]]`s are tagged `UNSPECIALIZED_FC` (TG-cliff/spill alarms and unspecialized PSO reflection are suppressed) until specialized with `--fc`, per-kernel `--fc-json`, or `--capture-fc <capture.json>`.
   - `pso_static_tg_bytes`: `<= 8,192 B` allows **4 TGs/core** (`<= 10,922 B` for 3, `<= 16,384 B` for 2, `> 16,384 B` serializes to **1 TG/core** out of the 32 KiB pool). Check `disjoint_tg_reclaimable_bytes` / `disjoint_tg_peak_bytes` (flag `DISJOINT_BRANCH_TG_ALIASING`) for runtime non-overlapping branch allocations (`if (MODE_A) { threadgroup ... } else { ... }`) that Metal sums linearly unless explicitly aliased into one shared buffer.
   - `bank_conflict_arrays` (flag `SMEM_POW2_BANK_CONFLICT`), `loop_strided_or_gather_loads`, `loop_scalar_coalesced_loads`, `loop_vec_coalesced_loads`, and `max_vec_load_bytes`: stride-32 / stride-16 32-bit bank conflicts or scalar byte/nibble table lookups (`max_vec_load_bytes < 8`).
   - `barriers_total` (`barriers_in_loop`): redundant `threadgroup_barrier` inside K-loops or single-simdgroup reductions.

4. **Make one falsifiable change in a scratch file outside the user's project.**
   Put the original and candidate side by side as two kernel functions in one scratch `.metal` source (or one function specialized by `constants`) **outside the user's repository**. Edit the user's project sources only after a winner is proven or when the user asks for the patch. Pick one lever from [references/REGIME_PLAYBOOK.md](references/REGIME_PLAYBOOK.md) / [references/PLAYBOOK.md](references/PLAYBOOK.md) per candidate.

5. **Prove bit-exactness and time with symmetric ABBA (`pick` / `diff-test` / `capture-*`).**
   - **Tiny + odd-tail canary parity:**
     ```bash
     ./scripts/metal-xray diff-test --baseline ref.metal --candidate cand.metal --function my_kernel \
       --base-dispatch '{"threads":[64,1,1],"grid":["ceil_div(M*N, 64)",1,1]}' \
       --workload '{"M":64,"N":128}' --cases '[{"M":64,"N":128},{"M":33,"N":65}]' \
       --dims M,N --output-elements 'M*N' --buffer-elements '{"0":"M*N","1":"N"}' --atol 0 --rtol 0
     ```
     Checks poison guards, unwritten outputs, and read-only input mutation before timing (CLI defaults are `--atol 0.01 --rtol 0.01`; pass `--atol 0 --rtol 0` for exact parity, and `--params-abi` when the kernel takes a `constant Params&` struct).
   - **Isolated sub-millisecond kernels (`20–500 µs`) & cross-generation variant selection:** Run `./scripts/metal-xray pick spec.json [--hosts local,m4-mini.local]` (`repeats >= 20`, `rounds >= 5`). `pick` refuses any variant that is not bit-identical to the baseline, writes out of bounds, or mutates a read-only input (exit 2 = refused; do not loosen `atol`/`rtol` without user agreement), runs paired ABBA (2 variants) or **4-way palindromic ABBA** (`0,1,2,3, 3,2,1,0` for 3–4 variants), and writes a `flock`-safe device+toolchain-scoped cache (`~/.metal-xray/pick.json`).
   - **Captured real engine dispatches:** Use `capture-prepare --backend sushi-cooler|mlx`, `capture-run` / `engine-capture`, `capture-validate`, and `capture-benchmark` (byte-for-byte GPU oracle on actual model weights and KV state).

6. **Enforce cross-generation non-regression (`Apple7/8` vs. `Apple9/10`).**
   - `Apple7/8` (M1/M2) have fixed register and threadgroup partitions; `Apple9/10` (M3/M4/M5) use **Dynamic Caching** (one unified SRAM pool shared across registers, L1, and threadgroup memory) and often permit `1024` threads/TG without spilling.
   - A pragma like `#pragma clang loop unroll(disable)` can win **`3.0–4.7×`** on M1/M2 (`384 -> 640` threads/TG) while **regressing `0.88×` on M4 Pro and `0.38×` on M5 Max** (`1024 -> 1024`, pure ILP loss). When generations disagree, compile both PSOs and gate on PSO `maxTotalThreadsPerThreadgroup` + `metal-xray pick` / `read_pick`, never an unconditional patch!
   - Conversely, shrinking `staticThreadgroupMemoryLength` (`24 KiB -> 8 KiB` via disjoint-branch aliasing, or `12 KiB -> 8 KiB` via XOR bank-conflict swizzling instead of `+8` row padding) helps **both** `Apple7/8` (more TGs/core) **and** `Apple9/10` (frees Dynamic Caching SRAM for registers and L1).

7. **Confirm end-to-end from the outside with `npx llmprobe --bench-only`.**
   - Isolated kernel speedups and capture-replay timings are **never** end-to-end throughput claims.
   - Rebuild the clean uninstrumented engine and probe it externally via **`npx -y llmprobe@latest ... --bench-only`** (`./scripts/metal-xray llmprobe`) under symmetric ABBA boots:
     ```bash
     ./scripts/metal-xray llmprobe \
       --baseline-cmd '/path/to/base/sushi --serve --model /path/to/model --host 127.0.0.1 --port {port} --no-vision' \
       --candidate-cmd '/path/to/cand/sushi --serve --model /path/to/model --host 127.0.0.1 --port {port} --no-vision' \
       --rungs 4k,16k --rounds 1 --settle-seconds 10 --thermal-gate 50 --max-clock-drift-mhz 25 --output runs/llmprobe-abba
     ```
   - Verify `[spec-stats] mode=` engagement (`baseline_spec_modes` vs `candidate_spec_modes` in `summary.json`) so a speculative-decoding mode drop is never misread, and never diff numbers across different benchmark methodologies (`llmprobe --bench-only` vs internal `sushi bench`).

## Pick spec

```json
{
  "id": "my_kernel.shape8",
  "source_file": "variants.metal",
  "variants": [{"label": "baseline", "function_name": "my_kernel"},
               {"label": "candidate", "function_name": "my_kernel_v2"}],
  "grid": [1, 256, 1], "threads": [128, 1, 1],
  "buffers": [{"binding_index": 0, "size_bytes": 114688, "init": "bf16_rand", "writable": false},
              {"binding_index": 1, "size_bytes": 4096, "init": "zeros", "writable": true}],
  "check_buffer_index": 1, "check_elements": 2048, "check_dtype": "bf16",
  "atol": 0.0, "rtol": 0.0
}
```

- `grid` counts **threadgroups**, not threads (unlike MLX `dispatchThreads`). Convert MLX thread grids before comparing.
- All variants in `spec.json` compile from **one** top-level `source`/`source_file` under distinct `function_name`s or `constants` (per-variant `source_file` is rejected).
- List every buffer binding the kernel reads. `init` accepts `zeros`, `f32_rand`, `f16_rand`, `bf16_rand`, `u8_quant`, `u32_array`, `f32_array`, `scalar_u32`, `scalar_f32`, or `hex_bytes`.
- Check `dtype` accepts `f32`, `f16`, `bf16`, `u32`, `i32`, or `u8`. Multiple written outputs: replace `check_*` with `"checks": [{"buffer_index": 1, "elements": 2048, "dtype": "bf16"}, ...]`.

## Autonomous LLM-driven kernel optimization (140 MB Inkling Metal-Loop Adapter)

To let the domain-tuned **Inkling-2-Mini Metal-Loop (`r6`, `t=3`)** adapter propose batches of complete replacement Metal functions scored by `capture-search` + `engine-benchmark`:
1. Download the 140 MB adapter (`hf download sliderforthewin/inkling-2-mini-metal-loop-r6 --local-dir ./r6-adapter`) and fuse it onto a local `ddalcu/Inkling-2-Mini-MLX-8bit` checkout (symlinking untouched base shards):
   ```bash
   ./scripts/metal-xray export-adapter \
     --base ~/.mlx-serve/models/ddalcu/Inkling-2-Mini-MLX-8bit \
     --adapter ./r6-adapter --out ./packs/inkling-r6-3p --passes 3
   ```
2. Run `./scripts/metal-xray optimize-engine optimizer.json --output runs/opt-01` (supports `--resume` and `./scripts/metal-xray optimize-report runs/opt-01 --export-pr runs/pr-dossier`). Full manifest setup: [references/WORKFLOWS.md](references/WORKFLOWS.md).

## Reporting rules

- Report exact PSO caps (`pso_max_threads_per_tg`, `pso_static_tg_bytes`) first, then quote the exact evidence tier (`GPU_TIMESTAMP_VERIFIED_FASTER`, `SERVED_VERIFIED_FASTER`, or `metal-xray pick` paired ratio + `bit_exact: true`), chip, shape, and rounds.
- Always state which Apple Silicon GPU families (`apple7`, `apple8`, `apple9`, `apple10`) were measured on hardware vs. not yet measured. A refused or contended result is never a speedup, and never break or bypass someone else's GPU lock.
