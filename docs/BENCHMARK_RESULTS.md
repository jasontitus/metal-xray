# Metal X-Ray Empirical Verification Summary (Gates 1–4)

## Summary of Live Hardware Evaluations

1. **Gate 1 — Static `air64` LLVM-IR Coverage & Blind Same-Host Ranking:**
   - Compiled `262/262` `kbench` kernels + wrapped `mlx-serve` `norm.metal` to `air64` IR.
   - Zero-shot blind ranking on `108` same-host `correct-fast` vs `correct-slow` LLM kernel pairs:
     - `Metal X-Ray`: **`57.4%`** overall (`60.7%` at `>=2.0x` gap)
     - `Source-Regex`: `51.9%` (`59.0%` at `>=2.0x`)
     - `Dispatch-Only`: `22.2%` (`31.1%` at `>=2.0x`)

2. **Gate 2 — Multi-Silicon Function-Constant Specialization Sweep (`param_q8_gemv`):**
   - Swept 12 `(ROWS_PER_SG, TG_THREADS, UNROLL4)` `[[function_constant]]` tuples via interleaved ABBA GPU timing:
     - **`Apple M4 Pro` (`Apple9`, 14 cores):** `234.4 µs -> 27.45 µs` (**`8.54x` speedup**, `12/12` parity pass)
     - **`Apple M1` (`Apple7`, 8 cores, 8 GB):** `159.6 µs -> 27.18 µs` (**`5.87x` speedup**, `12/12` parity pass)

3. **Gate 3 — Subgraph Fusion Boundaries & Sequence-Length Regime Crossover:**
   - Passed `8/8` structural & negative-trap invariants across `S=1` decode and `S=512` prefill.
   - Live `RMSNorm + Router + Sigmoid` ABBA timing confirmed:
     - At `S=1` decode: Multi-TG parallel fusion wins **`1.74x` on M4 Pro** and **`1.58x` on M1**, while naive 1-TG fusion loses (`0.61x` / `0.56x`).
     - At `S=16`: Unfused overtakes fused (`0.88x` / `0.68x`), matching `fusion_planner.py`'s analytical crossover prediction.

4. **Gate 4A — 16-Task Single-Kernel Synthesis (`Apple M4 Pro` `kbench` v2, Zero Benchmark Oracle):**
   - `DeepSeek-V4.1-Flash`: `arm2_xray_autotune` lifted verified-fast **`43.8% -> 50.0%`**, geomean speedup **`2.63x -> 2.98x`**, and utility **`+0.0651 -> +0.1413`** (`81.2%` correct / `68.8%` fast in `(arm0, arm2)` portfolio).
   - `GLM-5.3-Flash`: `arm2_xray_autotune` lifted Turn-1 verified-fast **`12.5% -> 31.2%`** (`4.85x` geomean), and 2-turn `arm1_xray_dossier` lifted verified-fast **`25.0% -> 37.5%`**.

5. **Gate 4B — 4-Subgraph Multi-Kernel Fusion (`Apple M4 Pro` + `Apple M1`):**
   - `DeepSeek-V4.1-Flash`: `arm2_xray_fusion` achieved **`4/4 (100%)` faster than unfused (`2.291x` geomean vs `1.643x`, `+39%`)**, eliminating Turn-1 `0.59x` & `0.62x` single-TG slowdowns.
   - `GLM-5.3-Flash`: `arm2_xray_fusion` lifted geomean fusion speedup **`1.333x -> 1.983x` (`+49%`)**.
