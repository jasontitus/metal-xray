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

## Gate 0: Mandatory Pre-Optimization Triage (Never Waste Rounds on Ineffective Optimizations)

Before writing or benchmarking ANY Metal/CPU/streaming optimization, enforce all 5 checks up front and abort candidates that fail:
1. **Live Call-Path Verification (Engine/Repo Tasks)**: When optimizing inside an engine/application repo, confirm via `shader-profile`, `stream-profile`, or live dispatch counters that the target kernel is *actually dispatched* by the active engine (never optimize a bypassed fallback). *(If given a standalone `.metal` kernel file with no host engine repo, skip straight to `analyze --reflect-pso` and `pick`.)*
2. **Amdahl's Law Floor (`>= 2%` E2E Wall Share)**: Measure `t_kernel / t_e2e` first. Skip `< 1%` kernels (`46 us` out of `176 ms` = `0.025%`) and check whether sustained SSD/DRAM paging bandwidth will mask GPU compute gains.
3. **Full Shape Matrix + Wire-Settled Multi-Pass ABBA**: Test small, medium, and large/long-context shapes (`nb=4096`) plus prime/odd tails and 2-pass working-set churn — never a single small shape or cold 1-pass run.
4. **`0`-ULP Bit-Exactness Under Speculative Decoding**: Changing parallel reduction tree order (`~1 ULP`) shifts speculative drafter (`DSpark`/MTP) KLD acceptance and token trajectories. Require `0`-ULP bit-exactness or isolate fixed-token per-forward latency.
5. **Upstream Open-PR Check**: Run `gh pr list --state open` on upstream before starting engine optimization rounds.


# Metal X-Ray Optimization Runbook

Use [`./scripts/metal-xray`](./scripts/metal-xray) as the shader profiler, `air64` compiler-forensics engine, bit-exactness oracle, and cross-generation GPU benchmark gate. Never guess hotspots from source reading, never claim GPU speedups on a contended Mac, and never ship an occupancy pragma across Apple Silicon generations without checking `Apple7/8` (fixed partitions) vs. `Apple9/10` (Dynamic Caching).

**Prerequisites:** macOS on Apple Silicon (`Apple7`–`Apple10`), Python 3.9+, Apple Command Line Tools (`clang++` + `Metal.framework`), and Apple Metal Toolchain (`xcrun metal`; zero pip dependencies). Symlinking `skills/metal-xray` into `~/.claude/skills/` or `~/.agents/skills/` runs directly from the checkout; if you copy `skills/metal-xray` out of the repo as a standalone folder, install `pip install -e /path/to/metal-xray` once so `metal-xray` is on `PATH`.

**Optional engine exploration.** Only when the user asks for `engine-explore`, architecture alternatives or a check for optimization blind spots, follow [the exploration workflow](references/ENGINE_EXPLORE.md) before opening hotspot rankings. The offline command needs Python 3.9+ and recorded evidence. Continue to use the existing checks below for live profiling, kernel tuning and validation.

## Fast path: optimizing an engine or kernel

Full CLI recipes for Sushi/Zig, MLX/`mlx-serve`, `read_pick`, `diff-test`, and autonomous Inkling adapter search: [references/WORKFLOWS.md](references/WORKFLOWS.md). Bottleneck physics & concrete MSL levers: [references/REGIME_PLAYBOOK.md](references/REGIME_PLAYBOOK.md) and empirically measured wins/losses: [references/PLAYBOOK.md](references/PLAYBOOK.md).

1. **Check worker GPUs and locks first.**
   ```bash
   ./scripts/metal-xray worker-status --deep-device-info
   ```
   - Configure remote Macs via `METAL_XRAY_WORKER_HOSTS="m1-mini.local,m4-mini.local,local"` and `METAL_XRAY_HOST_CHIPS="m4-mini.local=m4_pro_16c"` (never hardcode personal hostnames or LAN IPs in committed code).
   - **Contention rule:** `lock_free` alone does not prove an idle GPU — check `gpu_busy == false`, `active_workloads == []`, and `quiet_marker == null` (`~/.sushi/runs/QUIET`). On a busy machine, **compile-only PSO reflection (`analyze --reflect-pso`) is still 100% exact**, while GPU timings must wait or queue cleanly via `gpu-lock.sh run`.

2. **Rank real GPU hotspots before touching code.**
   ```bash
   # Without xctrace, profile an MLX process and inspect the observed exact CB ratio.
   ./scripts/metal-xray dispatch-profile --per-op --json-out runs/dispatch.json -- python3 bench.py
   ./scripts/metal-xray analyze-trace runs/dispatch.json --source-dir path/to/shaders --format markdown
   ./scripts/metal-xray shader-profile engine.json \
     --prompt "Explain Apple Silicon threadgroup memory." \
     --seconds 10 --max-tokens 128 --output runs/profile-01
   # For Sushi Metal 4 engines (native Metal 4 per-dispatch MTL4CounterHeap timing + live FCs — preferred!):
   ./scripts/metal-xray stream-profile sushi.json --dispatch precise \
     --start-after 4.0 --seconds 35 --max-tokens 512 --format markdown --output runs/stream-m4
   # Fallback when using xctrace shader-profiler (forces SUSHI_METAL4=0; note Metal 3 execution shares can
   # slightly under/over-weight Metal 4 NAX/cooperative_tensor kernels vs production Metal 4 runs):
   ./scripts/metal-xray shader-profile sushi.json --metal3-counters \
     --bucket-seconds 2 --start-after 4.0 --seconds 35 --max-tokens 512 \
     --format markdown --output runs/profile-sushi
   ```
   Inspect `runs/stream-m4/stream-report.json` (`metal4_kernels`, aggregated from `runs/stream-m4/timeline.jsonl`) or `runs/profile-01/shader-profile.json` and target kernels with `>= 5–10%` decode or prefill GPU share. Stop optimizing a kernel once its share or remaining headroom cannot move end-to-end tok/s.

3. **Run AIR compiler forensics + hardware PSO reflection.**
   Works directly on `.metal` files (with `-I`/`-D`/`--fc` specialization), `.zig` files embedding Metal multiline strings or `@embedFile(...)`, and across a trace's top-N hotspots via `analyze-trace` (including native Metal 4 `timeline.jsonl` with `--phase`). Pass `--chip local` whenever using `--reflect-pso` (reflection records `pso_reflection_device` and withholds PSO limits with exit `2` `DEVICE_MISMATCH` if `--chip`'s GPU family differs from local hardware; omit `--reflect-pso` when modeling another GPU family offline):
   ```bash
   ./scripts/metal-xray analyze path/to/kernel.zig --zig-symbol MY_SOURCE \
     --function my_kernel --chip local \
     --dispatch '{"threads":[256,1,1],"grid":[128,1,1]}' --reflect-pso --offline --format markdown
   ./scripts/metal-xray analyze path/to/quantized.metal -I path/to/include \
     --fc 0=64 --fc 1=8 --function affine_qmv_fast_fc_bfloat16_t --format table
   # Audit headerless MLX mx.fast.metal_kernel bodies for <8-element constant-ptr / 0-D scalar promotion, slice alignment & NaN hazards (0 GPU usage):
   ./scripts/metal-xray analyze path/to/mlx_body.metal --mlx-inputs u --mlx-outputs out \
     --mlx-template-args '{"T":"bfloat16"}' --mlx-audit --offline --summary
   # Audit Metal 4 / MPP (`cooperative_tensor`, `matmul2d`, `metal_tensor`) includes, storage & simdgroup bounds:
   ./scripts/metal-xray analyze path/to/m4_gemm.metal --metal4-audit --offline --summary
   ./scripts/metal-xray analyze-trace runs/stream-m4/timeline.jsonl \
     --phase 2 --source-dir path/to/generated-metal --top 8 --format markdown
   ./scripts/metal-xray dossier --phase turn2 --kernel path/to/kernel.zig \
     --zig-symbol MY_SOURCE --function my_kernel --chips m2_max_38c,m4_pro_16c --offline
   ```
   Check four mechanism numbers in `air_profile` / `cost_estimate.bottleneck_flags` before writing any candidate (note: symbolic dispatch/extent arithmetic uses exact C99/MSL precedence, casts, and truncated-toward-zero `/` and `%`):
   - `pso_max_threads_per_tg`: `< 1024` (`384`, `448`, `512`, `640`) on `Apple7/8` can indicate register pressure. Check explicit pipeline limits before attributing the cap to spills. Kernels with unresolved `[[function_constant]]`s are tagged `UNSPECIALIZED_FC` (TG-cliff/spill alarms and unspecialized PSO reflection are suppressed) until specialized via Metal 4 `timeline.jsonl` (`fc_source="timeline_m4"`), `--fc`, per-kernel `--fc-json`, or `--capture-fc <capture.json>` (which ranks default `constants: []` pipelines alongside specialized ones and sets `ambiguous_tie = true` to withhold ranking on tied top dispatch counts until `--fc` / `--fc-json` covers all differing indices).
   - `pso_static_tg_bytes`: On `Apple7/8` (fixed 32 KiB TG SRAM), `<= 8,192 B` allows **4 TGs/core** (`<= 10,922 B` for 3, `<= 16,384 B` for 2, `> 16,384 B` serializes to **1 TG/core**). On `Apple9/10` (Dynamic Caching: `64 KiB` unified SRAM pool on M3/M4, `96 KiB` on M5), reports show `% of unified SRAM pool` instead of `Apple7/8` fixed-partition TG caps (while still flagging >32 KiB per-TG hardware limits). Check `disjoint_tg_reclaimable_bytes` / `disjoint_tg_peak_bytes` (`DISJOINT_BRANCH_TG_ALIASING`) for mutually exclusive branch allocations that Metal sums linearly unless aliased.
   - `bank_conflict_arrays` & `bank_conflict_details`: 32-lane simdgroup vector evaluation separates **stride-verified** `>= 4`-way bank collisions (`SMEM_POW2_BANK_CONFLICT`, `1.28×` modeled penalty) from advisory power-of-two shapes (`SMEM_POW2_LAYOUT_HINT`, `1.0×` penalty) and omits zero-conflict uniform/sub-simdgroup broadcasts (`sg * 128 + lane`, `rg * 8 + seg`) and XOR-swizzled vector rows. Also check `loop_strided_or_gather_loads`, `loop_scalar_coalesced_loads`, `loop_vec_coalesced_loads`, and `max_vec_load_bytes`.
   - `barriers_total` (`barriers_in_loop`): redundant `threadgroup_barrier` inside K-loops or single-simdgroup reductions. Also check `unaligned_vec_accesses` (`OVERALIGNED_SLICE_VEC_CAST`: `float4*`/`uint4*` casts on scalar buffers that fail on non-16B MLX slice offsets; prefer `packed_float4`/`packed_float2` or `uintptr_t` alignment guards) and `nan_swallow_ops` (`NAN_SWALLOW_INTRINSIC`: `metal::max`/`min`/`clamp` without a surviving `metal::isnan` guard; note `-ffast-math` deletes `v != v`).

4. **Make one falsifiable change in a scratch file outside the user's project.**
   Put the original and candidate side by side as two kernel functions in one scratch `.metal` source (or one function specialized by `constants`) **outside the user's repository**. Edit the user's project sources only after a winner is proven or when the user asks for the patch. Pick one lever from [references/REGIME_PLAYBOOK.md](references/REGIME_PLAYBOOK.md) / [references/PLAYBOOK.md](references/PLAYBOOK.md) per candidate.

   | Observed signal | First experiment |
   |---|---|
   | `PSO_THREAD_CAP` on Apple7/8 | Compare full unroll with `unroll(disable)` per shape using `pick`. Keep both PSOs. Disabling unroll regressed on Apple9/10 in the Sushi trial. |
   | Low wave fill | Sweep legal threads per group and declared function constants. Recompute the grid for equal work. |
   | Fixed SRAM tier crossed | Alias mutually exclusive tiles or reduce their footprint. |
   | Stride-verified bank conflicts | Try XOR swizzling without increasing the tile footprint. |
   | Repeated reads or many small dispatches | Run `plan-fusion graph.json --chip local` and test fusion against the original sequence. |
   | Inner-loop barriers | Test a SIMD reduction where lane participation and arithmetic order permit it. |

   Dispatch-profile geometry describes a sample. The GPU ceiling assumes removing the entire kernel from the profiled GPU time. Check wall time separately.

5. **Prove bit-exactness and time with symmetric ABBA (`pick` / `diff-test` / `capture-*`).**
   - **Tiny + odd-tail canary parity:**
     ```bash
     ./scripts/metal-xray diff-test --baseline ref.metal --candidate cand.metal --function my_kernel \
       --base-dispatch '{"threads":[64,1,1],"grid":["ceil_div(M*N, 64)",1,1]}' \
       --workload '{"M":64,"N":128}' --cases '[{"M":64,"N":128},{"M":33,"N":65}]' \
       --dims M,N --output-elements 'M*N' --buffer-elements '{"0":"M*N","1":"N"}' \
       --check-nonfinite --check-unaligned --llm-feedback --atol 0 --rtol 0
     ```
     Checks poison guards, unwritten outputs, read-only input mutation, and (with `--check-nonfinite --check-unaligned`) IEEE `NaN`/`±Inf`/all-`-Inf` propagation (`NONFINITE_PROPAGATION_BUG`) plus sub-16B slice-offset `MTLBuffer` bindings (`UNALIGNED_SLICE_OFFSET_BUG`) before timing (CLI defaults are `--atol 0.01 --rtol 0.01`; pass `--atol 0 --rtol 0` for exact parity, and `--params-abi` when the kernel takes a `constant Params&` struct; exits `2` on mismatch/refusal and `130` on `INTERRUPTED` worker probes).
   - **Isolated sub-millisecond kernels (`20–500 µs`) & cross-generation variant selection:** Run `./scripts/metal-xray pick spec.json [--hosts local,m4-mini.local]` (`repeats >= 20`, `rounds >= 5`). `pick` refuses any variant that is not bit-identical to the baseline, writes out of bounds, or mutates a read-only input (exit 2 = refused; do not loosen `atol`/`rtol` without user agreement), runs rotated palindromic ABBA (`2–4` variants) or alternating pass pairs (`5+` variants), verifies returned runner/device provenance, and writes a `flock`-safe device + toolchain + runner-contract (`runner_source_sha256`, `PICK_VERIFICATION_CONTRACT = "pick-verify-v2"`) scoped cache (`~/.metal-xray/pick.json`).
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
   - Verify `[spec-stats] mode=` engagement (`baseline_spec_modes` vs `candidate_spec_modes` in `summary.json`) so a speculative-decoding mode drop is never misread, and never diff numbers across different benchmark methodologies (`llmprobe --bench-only` vs internal `sushi bench`). `llmprobe` enforces a **post-load pre-prompt thermal gate** right after `/v1/models` becomes ready, filters `macmon` clock telemetry to **active GPU compute samples** (excluding `~396 MHz` weight-load idle samples), fails closed on differing model identities across arms, pairs context-scaling rungs strictly by `(scenario, target_tokens, label)`, and omits top-level `speedup_x` (`omitted_reason`) on multi-rung runs without a top-level aggregate.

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
- List every buffer binding the kernel reads. `init` accepts `zeros`, `f32_rand`, `f16_rand`, `bf16_rand`, `i8_rand`, `i8_quant`, `i8_array`, `f32_nonfinite`, `f16_nonfinite`, `bf16_nonfinite`, `f32_neg_inf`, `f16_neg_inf`, `bf16_neg_inf`, `u8_quant`, `u32_array`, `f32_array`, `scalar_u32`, `scalar_f32`, or `hex_bytes` (plus optional per-buffer `"seed"`, `"scale"` on `*_rand`, `"byte_offset": 0..64`, and top-level `"allow_nonfinite": true`).
- Check `dtype` accepts `f32`, `f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, or `u64`. Multiple written outputs: replace `check_*` with `"checks": [{"buffer_index": 1, "elements": 2048, "dtype": "bf16"}, ...]`.

## Autonomous LLM-driven kernel optimization (140 MB Inkling Metal-Loop Adapter)

To let the domain-tuned **Inkling-2-Mini Metal-Loop (`r6`, `t=3`)** adapter propose batches of complete replacement Metal functions scored by `capture-search` + `engine-benchmark`:
1. Download the 140 MB adapter (`hf download sliderforthewin/inkling-2-mini-metal-loop-r6 --local-dir ./r6-adapter`) and fuse it onto a local `ddalcu/Inkling-2-Mini-MLX-8bit` checkout (symlinking untouched base shards):
   ```bash
   ./scripts/metal-xray export-adapter \
     --base ~/.mlx-serve/models/ddalcu/Inkling-2-Mini-MLX-8bit \
     --adapter ./r6-adapter --out ./packs/inkling-r6-3p --passes 3
   ```
2. Run `./scripts/metal-xray optimize-engine optimizer.json --output runs/opt-01` (supports `--resume` and `./scripts/metal-xray optimize-report runs/opt-01 --export-pr runs/pr-dossier`). Full manifest setup: [references/WORKFLOWS.md](references/WORKFLOWS.md).
3. For standalone kernels against any OpenAI-compatible server (`Sushi`, `mlx-serve`, `vLLM`), run two-stage lazy best-of-`k` + counterexample/PSO-cliff repair (with optional split-quarantined IR vault logging via `--emit-xray-trace`):
   ```bash
   ./scripts/metal-xray optimize baseline.metal --function my_kernel \
     --model my-local-model --api-base http://127.0.0.1:11434/v1 --k 8 --turns 2 \
     --workload '{"M":64,"N":128}' --output-elements 'M*N' --buffer-elements '{"0":"M*N","1":"N"}' \
     --work '{"work":{"fixed":true,"operations":"M*N"},"execution":{"idempotent":true,"reset":"before_sample"}}' \
     --emit-xray-trace ~/.xray/ir_vault.jsonl --trace-split train
   ```
   `--work` is required: without it nothing can be timed. It is your statement that baseline and candidate do the same work per dispatch, and `idempotent` that running the kernel twice on the same buffers gives the same output; pass `false` if it does not.
   `llmprobe` and `stream-profile` also sample active-window `vm_stat` paging deltas and emit `io_paging_clamped: true` (`IO_PAGING_CLAMPED`) whenever SSD/swap demand-paging masks GPU compute gains, while `pick` and `diff-test` automatically route Metal 4 (`cooperative_tensor` / `matmul2d`) kernels to `Apple9/10` workers when multi-host pools are configured.

## Reporting rules

- Report exact PSO caps (`pso_max_threads_per_tg`, `pso_static_tg_bytes`) first, then quote the exact evidence tier (`GPU_TIMESTAMP_VERIFIED_FASTER`, `SERVED_VERIFIED_FASTER`, or `metal-xray pick` paired ratio + `bit_exact: true`), chip, shape, and rounds.
- Always state which Apple Silicon GPU families (`apple7`, `apple8`, `apple9`, `apple10`) were measured on hardware vs. not yet measured. A refused or contended result is never a speedup, and never break or bypass someone else's GPU lock.
