# Metal X-Ray (`metal-xray` v0.2)

**Static AIR Compiler Forensics, Multi-Silicon Cost Modeling, Subgraph Fusion Planning, Differential Poison-Canary Micro-Fuzzing & Live Specialization Autotuning for Apple Silicon (`Apple7` M1 – `Apple10` M5).**

`metal-xray` bridges Metal Shading Language (`.metal` / MLX `fast::metal_kernel` / `mlx-serve`) and LLM-driven or human kernel optimization across every Apple Silicon GPU generation:

- **`air_analyzer.py` — Hardened `air64` LLVM-IR Forensics:** Compiles `.metal` (or wrapped headerless MLX bodies) via `xcrun metal -O2 -S -emit-llvm` and computes **exact CFG Dominators** (`Dom(u)`) for natural-loop detection, **affine lane-stride** dataflow (`uniform`, `unit_coalesced`, `strided`, `indirect`), **backward SSA live-register** pressure, static threadgroup bank-conflict detection, and `simdgroup_matrix` / Metal-4 `cooperative_tensor` counts.
- **`cost_model.py` — 3-Regime AGX Physics Model & Two-Phase Prompting:** Evaluates launch/wave-fill, SLC-vs-DRAM memory traffic (distinguishing `O(MNK)` untiled re-reads from `BM×BN` shared-memory / `simdgroup_matrix` reuse), and Dynamic Caching (`Apple9+`) vs. fixed-partition (`Apple7/8`) occupancy. Provides **Two-Phase LLM Prompting**:
  - *Turn 1 (`render_turn1_guardrails`)*: ~85-token numerical guardrails + `#ifndef` parameterization scaffold.
  - *Turn 2+ (`render_compact_turn2_digest`)*: ~220-token post-attempt surgical forensics combining AIR loop/memory metrics, hardware PSO register caps, and exact mismatch coordinates.
- **`diff_tester.py` — Differential Tiny-Shape Bug Localizer & Specialization Sweeper:** Uses *only* a problem's `baseline_source` + `params_abi` (zero benchmark oracle!) to run candidate kernels and `#define` / `[[function_constant]]` variants on `aligned_tiny` + `odd_tail_tiny` shapes with `-123.5` poison-sentinel output buffers (`<80 ms`). Pinpoints `TAIL_BOUNDS_MASK_BUG`, `CROSS_SIMD_REDUCTION_BUG`, `UNWRITTEN_OUTPUT_POISON`, `OOB_WRITE_PAST_END`, and `NAN_OR_INF`, then sweeps passing specializations via interleaved **ABBA** GPU timing and emits Zig (`mlx-serve`) + Python (`mlx`) per-chip dispatch tables.
- **`fusion_planner.py` — Quotient-DAG Subgraph Fusion Planner:** Determines optimal `S=1` decode vs. `S>>1` prefill fusion boundaries while preventing single-threadgroup core-starvation traps and prefill GEMM fusions.
- **`native/metal_runner.mm` & `autotuner.py` — Native Objective-C++ Runner:** Zero-GPU-queue PSO reflection (`maxTotalThreadsPerThreadgroup`, `staticThreadgroupMemoryLength`, `MTLCounterSet` enumeration), dynamic `recommendedMaxWorkingSetSize` memory caps, `gpu-lock.sh` coordination, and symmetric **ABBA** command-buffer timing across local and SSH Apple Silicon workers.

---

## Installation

Requires macOS with Apple Command Line Tools (`/usr/bin/clang++` + `Metal.framework`) and Python 3.9+.

```bash
pip install -e .
```

Run the self-contained CPU unit test suite (`<20 ms`, zero GPU access required):

```bash
PYTHONPATH=src /usr/bin/python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## CLI Quickstart (`metal-xray`)

```bash
# 1. Inspect local & remote Apple Silicon workers, GPU locks, and MTLCounterSet support
metal-xray worker-status --deep-device-info

# 2. Compile a .metal kernel to AIR IR + evaluate 3-regime AGX cost + hardware PSO reflection
metal-xray analyze path/to/kernel.metal --function my_kernel --chip m4_pro_14c --reflect-pso

# 3. Render Two-Phase LLM prompts (lean Turn-1 guardrails vs. rich Turn-2 forensics)
metal-xray dossier --phase turn1 --chips m4_pro_14c --family quant
metal-xray dossier --phase turn2 --kernel path/to/kernel.metal --chips m4_pro_14c

# 4. Run differential aligned + odd-tail poison-canary bug localization against a baseline kernel
metal-xray diff-test \
  --baseline ref.metal \
  --candidate cand.metal \
  --function rms_norm \
  --dims M,N \
  --params-abi '[{"name":"M","metal_type":"uint"},{"name":"N","metal_type":"uint"},{"name":"eps","metal_type":"float"}]'

# 5. Plan optimal S=1 decode vs S=512 prefill fusion boundaries for an operator DAG
metal-xray plan-fusion subgraph.json --chip m4_pro_14c,m5_max_40c
```

---

## Empirical Benchmark Highlights

Full benchmark receipts are documented in [`docs/BENCHMARK_RESULTS.md`](docs/BENCHMARK_RESULTS.md):

- **Function-Constant Specialization Sweep (`param_q8_gemv`):** **`8.54x` speedup on `Apple M4 Pro`** (`234.4 µs -> 27.5 µs`) and **`5.87x` speedup on `Apple M1`** (`159.6 µs -> 27.2 µs`) from one parameterized `.metal` kernel (`12/12` parity pass).
- **Multi-Kernel Subgraph Fusion (`4` Subgraphs, Live `M4 Pro` + `M1` ABBA Timing):** Lifted `DeepSeek-V4.1-Flash` from `3/4` faster (`1.64x` geomean, with `0.59x` single-TG decode slowdown) to **`4/4 (100%)` verified-faster (`2.29x` geomean, `+39%`)**, and lifted `GLM-5.3-Flash` from `1.33x` to **`1.98x` geomean (`+49%`)**.
- **16-Task `kbench` v2 Single-Kernel A/B/C (`Apple M4 Pro`):** Lifted `DeepSeek` verified-fast `43.8% -> 50.0%` (`2.63x -> 2.98x` geomean; `+0.065 -> +0.141` utility; `81.2%` correct / `68.8%` fast in 2-arm portfolio) and more than doubled `GLM-5.3-Flash` Turn-1 verified-fast (`12.5% -> 31.2%`, `4.85x` geomean).
