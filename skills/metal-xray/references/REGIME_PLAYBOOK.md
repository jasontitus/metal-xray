# Apple Silicon AGX Optimization Playbook (`Apple7` – `Apple10`)

Use this reference after `metal-xray analyze --reflect-pso` or `dossier --phase turn2` identifies the limiting mechanism. Pick **one** falsifiable hypothesis per iteration so parity or timing regressions stay attributable.

---

## 1. Threadgroup SRAM Occupancy Cliffs (`pso_static_tg_bytes`)

Every Apple Silicon GPU core exposes **32,768 B (32 KiB)** of threadgroup memory, partitioned across resident threadgroups:

| `pso_static_tg_bytes` | Max Resident TGs / Core (`Apple7/8`) | Dynamic Caching Effect (`Apple9/10`) |
| ---: | :---: | :--- |
| `<= 8,192 B` (`8 KiB`) | **4 TGs / core** | Minimal SRAM footprint; maximum L1 + register pool |
| `8,193 .. 10,922 B` | **3 TGs / core** | Moderate shared-pool reservation |
| `10,923 .. 16,384 B` (`16 KiB`) | **2 TGs / core** | Halves resident wave capacity on 32 KiB ceiling |
| `16,385 .. 32,768 B` | **1 TG / core** | Severe serialization; starves register/L1 Dynamic Cache |

### Proven Levers
1. **Alias mutually exclusive branch buffers (`disjoint_tg_reclaimable_bytes > 0` / `DISJOINT_BRANCH_TG_ALIASING`):**
   - **Trap:** The Metal `air64` compiler allocates separate static threadgroup address ranges for `threadgroup` arrays declared in mutually exclusive runtime/function-constant branches (`if (HAS_GATE) { threadgroup half a[4096]; ... } else { threadgroup half b[4096]; ... }`), summing them (`24,064 B` -> **1 TG/core**).
   - **Fix:** Hoist **one** `alignas(16) threadgroup uchar raw_tg[MAX_BRANCH_BYTES];` at kernel scope and `reinterpret_cast<threadgroup T*>(raw_tg + offset)` inside each disjoint phase or branch (inserting a `threadgroup_barrier(mem_flags::mem_threadgroup)` when reusing across sequential phases). Real engine win: `24,064 B -> 8,192 B` (`1 -> 4 TGs/core`), **`1.28×–1.70×`** across M1 Ultra, M2 Max, and M4 Pro.
2. **Replace `+8` bank-conflict row padding with zero-overhead XOR swizzling:**
   - **Trap:** Padding `half KVs[16][256 + 8]` or `[256][16 + 8]` to avoid 32-bank conflicts inflates an `8,192 B` tile to `12,288 B`, dropping residency from **4 TGs/core -> 2 TGs/core**.
   - **Fix:** Allocate the exact unpadded `8,192 B` tile (`half KVs[256 * 16]`) and apply a bijection XOR swizzle to the `half4` (`8-byte`) / `float4` (`16-byte`) sub-chunk index on both write and read:
     ```metal
     // Example for 16-half (32-byte = 8-bank) rows accessed as 4-half (8-byte = 2-bank) chunks c in 0..3:
     // Fold d's low bits into c so threads reading column c across rows d=0..15 hit distinct banks.
     uint c_swz = c ^ ((d >> 1) & 3u);
     ```
   - Verify **zero** extra bytes (`pso_static_tg_bytes == 8192`) and **bit-exact** (`0` ULP) parity when accumulation order is preserved!

---

## 2. Register Pressure & `maxTotalThreadsPerThreadgroup` Cliffs

On `Apple7` (M1) and `Apple8` (M2), register file partitioning caps `pso_max_threads_per_tg` as per-thread 32-bit live registers grow:
- `<= 64 regs` -> `1024` threads/TG
- `~80–96 regs` -> `640` or `512` threads/TG
- `> 104 regs` -> **`384` threads/TG** (severe occupancy cliff)

On `Apple9` (M3/M4) and `Apple10` (M5), Dynamic Caching frequently grants `1024` threads/TG on the exact same shader!

### Proven Levers
1. **Conditional / Dual-PSO `#pragma clang loop unroll(disable)` via `metal-xray pick`:**
   - Full unrolling of an outer row loop (`ROWS = 4..8`) explodes live registers and drops `Apple7/8` to `384` threads/TG, whereas `unroll(disable)` lifts `pso_max_threads_per_tg` to `640` (**`2.5×–4.7×` speedup** on M1/M1 Ultra/M2 Max).
   - **CRITICAL:** Never ship `unroll(disable)` unconditionally! On `Apple9/10` (where `pso_max_threads_per_tg` is already `1024`), disabling unroll forfeits ILP and regresses (`0.88×` on M4 Pro, **`0.38×` on M5 Max**).
   - **Ship pattern:** Compile both `"kernel"` (`unroll(full)`) and `"kernel_nu"` (`unroll(disable)`). When `full.max_threads >= nu.max_threads` (`1024 >= 1024` on `Apple9/10`), pick `full` with zero probe cost; when `nu.max_threads > full.max_threads`, consult `~/.metal-xray/pick.json` / embedded generation table / micro-probe.
2. **Stream stationary query vectors instead of holding `Q[DK]` in registers when `gqa` is small:**
   - Holding 8–16 floats of `Q` per thread across an attention split-K loop can cap `maxTotalThreadsPerThreadgroup = 384`, forcing an engine's simdgroup ladder from `16` down to `8` simdgroups/TG. Streaming `Q` (`device const T* Qrow`) with `float4` loads lifts `max_threads` to `768–1024` and unlocks `16` simdgroups/TG for low-TG-count decode launches.

---

## 3. Quantized Dequantization & Coalesced Vector Loaders (`max_vec_load_bytes < 8`)

AIR symptoms: `loop_strided_or_gather_loads > 0`, `loop_scalar_coalesced_loads > 0` with `loop_vec_coalesced_loads == 0`, byte-wise LUT lookups (`device const uint8_t*`), or 8-bit/16-bit scalar stores into `threadgroup` memory inside K-loops.

### Proven Levers
1. **32-bit/64-bit packed device loads + SIMD bitwise nibble unpack + 128-bit `uint4` threadgroup stores:**
   - Replace scalar `fp4_e2m1` / 4-bit / 8-bit LUT reads with `uint32_t` (`4B`, 8×fp4) or `uint2` (`8B`, 16×fp4) aligned device loads (`packed_uint2` when only 4-byte alignment is guaranteed!).
   - Unpack `fp4_e2m1` in registers via `half2` bitwise masks/shifts (`as_type<half2>(...)`) — zero LUT memory traffic, zero bank conflicts.
   - For MXFP4 (`e8m0` power-of-two exponent scales) targeting `bfloat16`, compute `float` scale multiplication (`float(val) * float_scale`) before `bfloat` round-to-nearest-even (`e8m0` covers `2^-127 .. 2^127`, which underflows/overflows `fp16`!).
   - Write unpacked 8-element `half`/`bfloat` blocks to `threadgroup` memory using a single 128-bit `*(reinterpret_cast<threadgroup uint4*>(dst))` store.
2. **Guard alignment and tail boundaries explicitly:**
   - Verify whether `dst_ld` / row strides can be odd (`dst_ld % 8 != 0`) or buffer views 4-byte offset (`offset % 8 == 4`). Use `if constexpr (...)` or runtime alignment guards (`(uintptr_t(ptr) & 7u) == 0`) and test odd-tail shapes with `metal-xray diff-test`.

---

## 4. Grid Under-Subscription & Core-Count Scaling (`S=1` Decode)

- **Trap:** Hard-coding launch-width thresholds like `if (tgs <= 32) nsgt = 16; else if (tgs <= 96) nsgt = 4;` assumes a ~32-core Max GPU. On a **64-core Ultra GPU** (`M1/M2/M3 Ultra`), `tgs = 64` is still only **1 TG/core** (`tgs = 128` is 2 TGs/core), so stepping down `nsgt` early under-subscribes every shader core!
- **Fix:** Scale wave-fill thresholds by detected `gpu_core_count` (e.g., `tgs <= cores`, `tgs <= 3 * cores`, `tgs <= 6 * cores`) rather than fixed constants.

---

## 5. Metal 4.0 / 4.1 NAX `INT8 × INT8 → INT32` Dual-Tile Prefill (`i8_step2`) & Wide-NAX Crossovers

On `Apple9` (`M3`/`M4`, macOS 26.2+) and `Apple10` (`M5` NAX), `MetalPerformancePrimitives` exposes `mpp::tensor_ops::matmul2d` over `int8_t` tiles accumulating into `int32_t` cooperative tensors:

1. **Dual-Accumulator `i8_step2` Overlap (`+15–21%` prefill on 40c M5 Max):**
   - **Trap:** Running one `op.run(tX, tW, c)` and immediately folding `int32` elements into `float4` serializes matrix execution behind ALU scale conversion.
   - **Fix:** Stage a `64 × 128` (`8,192 B` = `8 KiB`, `threadgroup int4[512]` 16B-aligned) `threadgroup int8_t*` weight tile once, issue **two** `matmul2d` `.run(...)` calls back-to-back into separate `int32_t` cooperative destinations (`ca`, `cb`), and only then fold valid elements (`c.is_valid_element(i)` over `0..c.get_capacity()`) into `float` accumulators via `fma(float(c[i]), sx * sw, acc)`. Never accumulate `int8_t × int8_t` directly into `half` (`65504` overflows on `K >= 16`).
2. **Wide-NAX Crossover Cliffs (`40c` M5 Max / `80c` M5 Ultra):**
   - **Scalar Row vs. MMA (`T <= 2`):** Exact-row scalar dot-product kernels beat MMA only at `M <= 2` on 40c–80c NAX GPUs; at `M >= 3` switch to `simdgroup_matrix` / `matmul2d` (`+0.42–0.62 ms/cycle` saved).
   - **SLC Prefill Chunking:** On 40-core `M5 Max` (`64 MB` SLC), chunking prefill around `~4,224` tokens outperforms `8,192`-token chunks (`+2.6–4.7%`, `-1 GB` peak wired RAM); reserve `8,192` chunks for `>= 64c` Ultra GPUs with `>= 64 GiB` RAM.
   - **Persistent `MTLResidencySet` Guard (`>= 36 GiB`):** Wiring multi-GiB persistent residency sets on `24 GB` Macs (`M4 Pro`) hits the macOS wired-memory ceiling and collapses decode throughput (`95 -> 20 tok/s`); gate persistent residency sets on `physicalMemory >= 36 GiB`.

---

## 6. Sub-Byte Quantized Dequant, Hardware FP16 Sign Bit, & `Apple7` (`M1`) Traps

1. **IEEE-754 FP16 Magic-Bias Nibble Unpack (`mma_1024_plus`):**
   - Convert 4-bit/5-bit/6-bit unsigned integer codes `q` directly into `half2` without slow integer-to-float conversion:
     ```metal
     // 0x6400 is IEEE-754 FP16 1024.0h (exponent=25, ulp=1.0h); subtracting 1024.0h yields exact half(q).
     half2 v = as_type<half2>(ushort2(q) | ushort2(0x6400u)) - half2(1024.0h);
     ```
2. **Native Apple GPU FP16 Sign-Modifier Bit (`select(h, -h, bool4(...))`):**
   - Applying packed sign masks via `select(h, -h, bool4(s & 1u, s & 2u, s & 4u, s & 8u))` compiles to the native Apple AGX FP16 sign-flip modifier (**`1.7×` faster** than manual `as_type<ushort4>(h) ^ xor_lut[s]` across `Apple7`–`Apple10`).
3. **`Apple7` (`M1`) `8 KiB` Constant-Cache Cliff (`APPLE7_CONSTANT_CACHE_CLIFF`):**
   - `Apple7` has an `8 KiB` constant cache per shader core. `constant` (`addrspace(2)`) codebook/lookup tables `> 4,096 B` (`4 KiB`) thrash under divergent lane gather and regress Q-GEMV throughput; keep `constant` LUTs `<= 4 KiB` (or synthesize values bitwise in registers).
4. **`Apple7` `MPSMatrixMultiplication` `2 GiB` GPU VA Boundary Bug:**
   - On `Apple7`, `MPSMatrixMultiplication` silently corrupts `128–192` output rows with `NaN` if a source matrix buffer straddles or sits within `12 MiB` of a `2 GiB` GPU virtual-address boundary. Prefer custom `simdgroup_matrix` kernels or pad/align slab allocations away from `2 GiB` boundaries.

---

## 7. Fused Register Recurrence, `1`-Bit `FWHT` `popcount` Shortlist, Deterministic Top-K, & GPU Chaining

1. **Fused Register Causal `Conv1D + SiLU + Recurrence`:**
   - Evaluate short (`3–4` tap) causal depthwise `conv1d + SiLU` directly in registers from read-only input/state inside the linear-attention / GDN recurrence kernel rather than writing an intermediate `conv_out` buffer + full-GPU `MTLBarrierScopeBuffers` barrier.
2. **Two-Stage `1`-Bit `FWHT` `popcount` Shortlist (`HEAD1B`):**
   - For large-vocabulary (`73K–256K`) draft/router heads, quantize Hadamard-rotated activations into `4` bit-planes and score `1`-bit packed weights via `popcount(w_bits & x_plane[b]) << b` (`uint4` loads + uniform `simd_shuffle_xor` / `simd_sum` with zero intra-simdgroup early-return divergence) to shortlist top candidates (`6.6×` faster head wall time).
3. **Deterministic Post-Sorted Top-K Sparse Block Indices (`GLOBAL_ATOMIC_INDEX_NONDETERMINISM_RISK`):**
   - Emitting sparse attention block indices in `atomic_fetch_add` completion order causes non-deterministic FP summation order (`KL ~ 0.001–0.006` run-to-run drift, breaking `0`-ULP speculative verification). Always post-sort selected block indices ascending before attention accumulation.
4. **Single-CB Indirect Dispatch Gate & GPU-Chained Speculative Verify:**
   - Zero `MTLDispatchThreadgroupsIndirectArguments` (`uint3(0, 0, 0)`) on GPU when `top1 - top2` confidence margin fails, and chain `verify -> accept/reject -> rollback || KV catch-up -> draft step 0` across GPU command buffers to eliminate ~`300 µs` CPU-GPU handoff bubbles.

---

## 8. Apple Neural Engine (ANE) vs. GPU NAX Placement & Mandatory ANE FP16 Numerics

- **Placement Crossover:** ANE wins on `8–16c` base Macs/iPhones (`M1`, `A17–A20`), vision encoder `Mode-0` prefill, and `< 1 µs` runtime Shared-Expert (`ShExp`) offload under sustained thermal `PL2` power throttling. On wide `40c–80c` `M5 Max`/`Ultra` GPUs, Metal 4 NAX beats ANE by **`1.4×–6.0×`**, so trunk layers should stay 100% on Metal 4 NAX.
- **Three Mandatory ANE FP16 Numerical Rewrites (preventing `NaN` / precision collapse):**
  1. **Near-zero `SiLU`:** `x * sigmoid(x)` flushes/rounds poorly near zero on ANE FP16 LUTs (`~0.125` error); rewrite as **`0.5 * x * (1.0 + tanh(0.5 * x))`** (`< 5e-4` error).
  2. **Overflow-safe `softplus` (`x >= 11`):** `log(1 + exp(x))` overflows IEEE FP16 (`65504`) at `x >= 11.09`; rewrite as **`relu(x) + log(1.0 + exp(-abs(x)))`**.
  3. **Subnormal-safe `RMSNorm`:** ANE flushes FP16 subnormals (`< 6.1e-5`) to zero (`x * x -> 0 -> NaN` in `rsqrt`); pre-scale by **`m = max_i |x_i|`** (`u = x / max(m, eps)`) before squaring, and pack `IOSurface` planes as `[1, C, 1, T]` with **64-byte-aligned** row strides via `4×4` ARM64 NEON transpose.
