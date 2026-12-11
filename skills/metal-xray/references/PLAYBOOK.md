# Metal Kernel Lever Playbook

Levers that have moved real Apple GPU kernels, with the evidence to check first. Each is a hypothesis: build
it as a variant and let `pick` decide on every GPU family you care about.

## 1. Occupancy capped by registers

**Signature:** `--reflect-pso` reports `maxTotalThreadsPerThreadgroup` below what the dispatch wants (384 or
448 or 512 instead of 1024), and `staticThreadgroupMemoryLength` is small.

- **Full unroll of a loop with a runtime exit.** `#pragma clang loop unroll(full)` over `for (r = 0; r < MAX; r++) { if (r >= ROWS) break; ... }`
  keeps every iteration's registers live. `unroll(disable)` lifted Sushi's `sushi_hc_read_d8` from 384 to 640
  threads per threadgroup on M1/M2 (3.2x at ROWS=8, +12% decode end to end) and was a loss on M4 Pro (0.875x)
  and M5 Max (0.375x), where the unrolled body already fits 1024 threads.
- **Accumulators held across a long loop.** Narrow them (`half` where exactness allows), or split the loop so
  fewer values are live at once.
- **Small bodies are ILP-bound, not occupancy-bound.** The same `unroll(disable)` on `sushi_hc_read_u8` measured
  0.65x. If the cap is already 1024, removing unroll only costs instruction-level parallelism.

## 2. Occupancy capped by threadgroup memory

**Signature:** large `staticThreadgroupMemoryLength` and a low cap.

- Check that the arrays are actually allocated: Metal removes an array a compile-time ternary never selects.
  Merging two such arrays in `sushi_attn_qsa256_qsplit` reclaimed nothing (12,288 B either way).
- Staging data in threadgroup memory instead of registers trades one limit for another. It raised one cap
  384 to 512 but measured 0.967x end to end because the engine's dispatch ladder did not use the headroom.
- From `apple9` on, registers, L1 and threadgroup memory share one on-chip pool, so extra staging can be a loss
  by construction.

## 3. Compute-bound inner loops

**Signature:** cap is already 1024, the kernel is a GEMM or decode loop, and the digest shows heavy ALU work.

- `simdgroup_matrix`, `half4` staging, operand reuse and fragment sharing are the usual levers, but expect
  small or negative results when the real bottleneck is decode math (Sushi's exl3 trellis GEMM resisted five
  such rewrites at 0.87x to 1.02x).

## Method notes

- `pick` is the right timer for a 50 to 300 us dispatch. Whole-app controlled comparisons tend to reject
  everything at that scale because GPU clocks drift between command buffers.
- Compile-time evidence (pipeline caps, threadgroup memory) is exact even on a busy Mac. Timing is not.
- A production `.metallib` built with function constants cannot be reflected as is. Analyze the source with
  the concrete constants instead.
- Screen candidates in the standalone runner; rebuild the engine only for the finalist.
