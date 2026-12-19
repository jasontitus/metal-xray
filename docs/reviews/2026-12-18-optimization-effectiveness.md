# Optimization-effectiveness review (2026-12-18)

Reviewed at commit `0a493c9`. The question was not "is the evidence trustworthy" (the
[2026-12-11 review](2026-12-11/README.md) covers that) but **how good is this project at leading
an agent to a real speedup, and what would make it better at that.**

## Verdict

The project is a rigorous referee and a weak coach. Measurement, parity and acceptance are far
ahead of diagnosis, candidate generation and search. Three patterns repeat across `metal-xray`,
the autonomous loop and `cpu-xray`:

1. **The biggest documented wins are things the tools cannot suggest or express.** The
   register-capped thread-count cliff (2.5–4.7x per kernel, +12% decode) raises no finding. The
   function-constant sweep (5.87–8.54x) and multi-threadgroup fusion (1.3–2.9x) are absent from
   the skill runbook and outside the autonomous loop's edit scope. `cpu-xray` named the right
   function in 5 of 5 corpus cases and the right fix in 0 of 5.
2. **Advice comes from static patterns and uncalibrated constants, not from measurements the
   tools already take.** Nothing compares predicted with measured time, so wrong models stay
   wrong.
3. **Acceptance is priced for the worst case on every attempt.** Fixed large run counts, no early
   stopping, and vetoes that fire before the candidate is measured make each attempt slow and
   reject wins of any size on a busy host.

The highest-return work is therefore not more gating. It is: surface the levers that already
won, run cheap deterministic sweeps before spending LLM tokens, feed measured results back to
the proposer, and make acceptance cost scale with how close the call is.

## How this review was done

Three independent reviewers each read one subsystem and ran small local probes; I read the docs,
playbooks and CLI surface and spot-checked their main code citations. Each finding is tagged:

- **RAN**: reproduced by executing repo code (synthetic profiles, synthetic inputs or the
  known-speedups corpus).
- **READ**: traced through the code or docs, not executed.

Limits:

- No real Metal kernel was compiled and no GPU campaign was run for this review.
- The search-loop reviewer's statistical-power simulation did not finish, so false-negative
  magnitudes for the acceptance gates are not quantified.
- The known-speedups corpus ran while this review's other jobs were loading the same Mac (load
  average 10–46). That load is what tripped the quiet-host gate, so "0 of 5 accepted" shows the
  gate's behaviour under load, not on an idle machine.
- The full unit suite ran 1,960 tests in about 26 minutes with 2 errors and 83 skipped. Both
  errors were a machine toolchain mismatch, not a code defect: Command Line Tools 27.2 under
  Xcode 27.3 made `xcrun --show-sdk-version` fail in `_resolve_local_clang_toolchain`
  (`autotuner.py:247`), which errored `test_native_runner.TestNativeRunner` at class setup and
  one `test_runtime_safety` test. After updating Command Line Tools to 27.3, those two groups
  pass (41 native runner tests and the runtime-safety cache test). The full suite was not rerun
  after the update.
- Not reviewed in depth: `optimization_report.py`, `capture_corpus.py`, `experiments.py`,
  `workload.py`, `diff_tester.py`, `thermal_guard.py`, `llmprobe_runner.py`.

## Priorities

Ordered by expected effect on real speedups found per hour. Effort: S = under a day, M = a few
days, L = a week or more.

| # | Change | Area | Effort |
|---|---|---|---|
| 1 | Flag the PSO thread-cap cliff everywhere a kernel is reported, with the lever and measured range | metal analysis | S |
| 2 | Add a deterministic sweep stage (unroll pragma, threads per group, function constants) before any LLM round; allow a whitelisted unroll pragma | metal loop | L |
| 3 | Rewrite the skill fast path around profile → diagnosis → lever table → verify; add the sweep, fusion and `dispatch-profile` | metal skill | S |
| 4 | Always measure the candidate; turn load and A/A drift into a wider interval instead of a veto | cpu-xray | M |
| 5 | Charge library time to callers on macOS `hunt` | cpu-xray | S–M |
| 6 | Give the proposer real feedback: compiler error, numeric speedup, cumulative history, measured PSO cap | metal loop | M |
| 7 | Stop discarding the per-round confirmation, or stop running it | metal loop | S |
| 8 | Emit measured triggers and caller context in the `hunt` brief | cpu-xray | M–L |
| 9 | Calibrate the cost model against timings the tools already collect; make rank correlation a CI test | metal analysis | M–L |
| 10 | Finish the profile → diagnosis join and add an Amdahl "max end-to-end gain" column | metal analysis | M |
| 11 | Keep best-so-far when a round errors or the budget runs out | metal loop | S |
| 12 | Score guidance quality in the known-speedups corpus and grow it | cpu-xray | M |

## 1. `metal-xray` diagnosis layer

### 1.1 The PSO thread-cap cliff is never flagged (RAN) — S

With `pso_max_threads_per_tg=384` on `m2_max_38c`, `evaluate_kernel_cost` returns
`bottleneck_flags=[]`.

- `_hotspot_findings` (`reporting.py:97-147`) has no register or PSO-cap branch.
- `engine_diagnostics._bottleneck` returns `SYNCHRONIZATION` whenever a threadgroup barrier
  exists, because that branch (`:354`) precedes `REGISTER_PRESSURE` (`:362`).
- `HIGH_LIVE_REGISTERS` (`cost_model.py:904`) fires on the AIR liveness proxy, never on the
  measured cap.
- `dispatch-profile` prints "Max Thr/TG 384" with no note (`dispatch_profile.py:351-362`).

This is the mechanism behind the Sushi `sushi_hc_read_d8` win. **Change:** emit
`PSO_THREAD_CAP(384<1024)` on `apple7`/`apple8` in all three renderers with the directive
(dual-PSO `unroll(disable)`, narrow accumulators, stream the query vector), the measured range,
and the warning that it is a loss on `apple9`/`apple10`. Make `--reflect-pso` the default in
`analyze-trace`.

### 1.2 The cost model cannot predict occupancy wins (RAN) — M

Raising the cap 384→640 moves the estimate 70.05→68.91 µs (1.016x);
`docs/adapter-workflow.md:326-328` measured 1.78–3.25x. `occ` scales only `est_compute_us`
(`cost_model.py:1014-1017`); `est_mem_us` (`:997`) ignores it, so the kernel is labelled
memory-bound. **Change:** scale effective bandwidth by resident threads and add an
`OCCUPANCY_BOUND` regime.

### 1.3 The cross-generation occupancy model is inverted (RAN) — M

At 100 live registers the model gives M1/M2 occupancy 0.56 and M3/M4/M5 0.125. Measured
behaviour (`adapter-workflow.md:348-355`) is the opposite: `apple9`/`apple10` grant 1024 threads
where `apple7`/`apple8` give 384. Cause: `reg_kb_per_sg = regs*32*4/1024` against a 64/96 KiB
pool (`cost_model.py:805-809`). **Change:** when a PSO cap is known, use it and drop the pool
arithmetic.

### 1.4 There is no calibration loop (READ) — M/L

`cost_model.py:1073` says so itself: "assumptions, not calibration of this device". Uncalibrated
constants include the coalescing weights 0.96/0.72/0.98/0.22 (`:836-837`), `smem_penalty` 1.28
(`:848`), SLC thresholds 0.60/1.25 (`:991`), bandwidth scale 0.22+0.78 (`:995`), barrier cost
(`:1020`), and in `chip_profiles.py` the `launch_gap_us`, `max_simdgroups_per_core`,
`sram_pool_per_core_kb`, TFLOPS and bandwidth figures.

The only predicted-versus-measured check is Gate 1: 57.4% pairwise accuracy against 51.9% for a
source regex (`docs/BENCHMARK_RESULTS.md:7-9`). `autotuner.py:1303-1315` picks specializations
by this estimate.

**Change:** `pick` results, `dispatch-profile` `avg_us` + `sample_grid`, and timeline `avg_us` +
`grid` already yield (kernel, chip, geometry, measured µs). Store a residual table, fit per-chip
scalars, and fail CI when rank correlation drops.

### 1.5 The profile-to-diagnosis join is half-built (READ + RAN) — M

- `analyze_trace_hotspots` attaches raw AIR counts but never calls `evaluate_kernel_cost`
  (`trace_analyzer.py:770-857`), so no dispatch-geometry flags reach the hotspot table even
  though the timeline carries `grid`/`tg`.
- Nothing ranks by share × headroom; that step is prose in `ENGINE_EXPLORE.md`.
- RAN: a `dispatch-profile` report fed to `analyze-trace` is accepted with `share=0.0,
  seconds=0.0` and its PSO cap and grid dropped, because the field names differ.

**Change:** accept the `dispatch_profile.v1` schema, run the flags with live geometry, and add a
"max end-to-end gain" column.

### 1.6 The skill runbook omits the highest-payoff levers (READ) — S

`skills/metal-xray/SKILL.md` and its references never mention `plan-fusion`, fusion, `autotune`
or `dispatch-profile`. The largest numbers in the repo come from exactly those: the
function-constant/threadgroup sweep and multi-threadgroup fusion. The runbook opens with three
"never" rules and "Check worker GPUs and locks first"; step 3's bullets run to about 900
characters each; step 4 says "Pick one lever" with no signature-to-lever mapping.

**Change:** reorder to profile → `analyze-trace` → a six-row table (signature flag →
transformation → measured range → GPU generations) → verify. Move lock and reporting rules into
the verify step. There is also no `metal-xray` CLI command for a function-constant sweep; the
Gate 2 result came from a benchmark script.

### 1.7 The tool's own advice contradicts its playbook (READ) — S

`render_chip_idiom_sheet` tells the model to "pad `threadgroup` tile row stride by `+8` halfs"
(`chip_profiles.py:726,731`). `REGIME_PLAYBOOK.md` calls exactly that a trap (8,192→12,288 B,
4→2 threadgroups per core) and prescribes XOR swizzling. The sheet also says "Keep `threadgroup`
<= 16 KiB" (`:699`) while the 4-threadgroup tier is 8 KiB.

### 1.8 Flags name a mechanism, rarely a transformation and payoff (READ) — S/M

Only `DISJOINT_BRANCH_TG_ALIASING` and `TG_SRAM_OCCUPANCY_CLIFF` carry before→after numbers.
**Change:** one lever registry (flag → MSL transformation → measured range → doc anchor) that
generates both the flag text and `PLAYBOOK.md`, so they cannot drift apart as in 1.7.

### 1.9 Vocabulary gaps (READ + RAN) — S–M each

No notion of:

- unroll pragmas (the top proven lever);
- half versus float precision: `fp16_tflops` is never read, and swapping fp32/fp16 op counts
  gives an identical estimate (RAN);
- function-constant specialization as an opportunity (only unresolved constants are detected);
- command-buffer and encoder batching: `dispatch-profile` counts command buffers but emits no
  finding;
- texture versus buffer access, buffer storage modes, indirect dispatch, fast-math.

Best next additions: dispatches per token × overhead from `dispatch-profile`, a precision
finding, and a "runtime-uniform bound could be a function constant" finding.

### 1.10 Smaller bugs that make the diagnosis wrong

- RAN: `trace_analyzer.py:679` takes `[:top]` without sorting; an unsorted input with `top=1`
  returned the 5% kernel over the 90% one.
- RAN: `_validate_kernel_row` defaults missing `share`/`seconds` to 0 instead of rejecting
  (`:521-522`).
- READ: `_bottleneck` hard-codes `32768 // static_tg` (`engine_diagnostics.py:337-338`) with no
  chip parameter and emits one tag by fixed priority.
- READ: per-kernel `grid`/`tg` is the first dispatch only (`stream_xray.py:508-523`).
- READ: with no workload, `evaluate_kernel_cost` invents `{"M":64,"N":1024,"K":1024}`
  (`cost_model.py:850`).

## 2. Autonomous optimization loop

The loop is a greedy hill-climb on a two-round noisy screen, over one frozen function body, with
almost no feedback to the proposer. The docs record one autonomous campaign reaching
`SERVED_VERIFIED_FASTER` (NVFP4, +3.7–4.5% served, `docs/adapter-workflow.md:272-279`); no
campaign-level yield denominator is recorded anywhere.

### 2.1 The loop cannot express the project's biggest wins (RAN + READ) — L

- RAN: a target function containing `#pragma` is refused (`function_proposals.py:245-249`), a
  candidate containing one is rejected (`:400-401`), and body attributes are rejected
  (`:372-375`). `sushi_hc_read_d8` could be neither targeted nor proposed.
- READ: the system prompt forbids pragmas, launch geometry, threadgroup size and layout changes
  (`optimization_prompts.py:9`).
- READ: `optimization_coordinator.py`, `optimization_campaign.py` and `capture_search.py` never
  reference `autotuner`, `pick`, a sweep or PSO reflection.

**Change:** add a deterministic first stage: PSO reflection (CPU-only, exact) plus a `pick`-style
sweep over unroll pragma {full, disable, none}, threads per group and declared function
constants, screened through the existing replay. Allow a whitelisted
`#pragma clang loop unroll(...)` in bodies.

### 2.2 Feedback to the proposer is nearly empty (RAN + READ) — M

RAN: `compact_feedback` after a four-candidate round is literally
`'Vectorized loads/register pressure: screen faster; SIMD/barrier elimination: failed compile; ...'`.
Only the last round is read (`optimization_prompts.py:295`), it is capped at 512 characters
(`:119`), and history is the first thing dropped on token overflow. The prompt contains no
compiler error, speedup magnitude, per-case result, measured PSO cap or captured dispatch shape.

**Change:** pass the first compiler error line per failed family, numeric speedups, a cumulative
ledger, and measured `pso_max_threads_per_tg` with captured grid and constants.

### 2.3 Fixed hypothesis rotation (RAN + READ) — S–M

Ten iterations of four candidates use four fixed families (`optimization_prompts.py:82-90`). A
family that fails to compile every round keeps a quarter of the budget. **Change:** allocate by
compile rate and screened speedup (Thompson sampling or UCB), and add families for the classes
in 2.1.

### 2.4 Each round pays for a confirmation that selection ignores (READ) — S

`capture_search.py:818-889` confirms the round's top candidate on every case. The coordinator
stores it only as `exploratory_confirmed_candidate`; `_selected` (`:1578-1584`) and
`_current_state` (`:962-965`) use the screening speedup alone. From the defaults this is about
68 of 113 replays per case per round, roughly 60% of round GPU work (arithmetic from defaults,
not timed). **Change:** drop it in training rounds, or use its interval to choose the next base.

### 2.5 Greedy selection on a two-round screen, one finalist (READ) — M

The next base and the finalist are the maximum screening speedup over all rounds, with `> 1` as
the only bar (`optimization_coordinator.py:1583-1584`). A 1.001x noise draw becomes the base for
every later prompt. One finalist goes to held-out (`:2026-2032`); if it fails the verdict is
`NO_VERIFIED_GAIN` with no runner-up tried. **Change:** successive halving, a margin over the
measured A/A spread, and two or three finalists.

### 2.6 One errored round discards the campaign while it keeps running (RAN + READ) — S

RAN: `_selected([good_round, errored_round])` returns `None`. Later prompts then revert to the
baseline, no finalist is chosen and the report is forced to `EVIDENCE_FAILED`
(`optimization_coordinator.py:2067-2071`), but remaining rounds still spend GPU and LLM time.
Total-budget exhaustion likewise discards winners already found. **Change:** quarantine the
errored round and continue from best-so-far; reserve time for finalization.

### 2.7 Thermal handling (RAN + READ) — S

RAN: `_thermal_retryable` is false when one candidate hit a non-nominal sample and another
failed to compile (`:1268-1274`), so a thermally hit good candidate silently loses its ranking.
The thermal-only case re-runs the whole batch up to three times. **Change:** retry per candidate
and per case.

### 2.8 Short dispatches are noise-limited by construction (READ) — M

The native replay requires `repeats == 1` (`native/capture_replay.mm:430`), although
`docs/adapter-workflow.md:383` records that controlled comparison "rejected *every* candidate"
for 50–300 µs dispatches and that `repeats_per_cb: 20` is what works. `_noise_limited`
escalates to the served gate only for one exact error string
(`optimization_coordinator.py:1354-1355`); A/A-interval and drift failures end as
`NO_VERIFIED_GAIN`. **Change:** add repeat amplification to replay and treat the other noise
failures as noise-limited too.

### 2.9 The served gate runs the same test twice (READ) — M

`screen` and `confirm` apply the identical criterion (`engine_benchmark.py:676-732`): 120
requests per case at the defaults, 80 of them baseline A/A. The default `server_policy` starts
and primes a fresh server for every sample. **Change:** make `screen` a sequential test that
stops early, share one A/A block, and default to resident servers.

### 2.10 No Amdahl targeting (READ) — S–M

The target is hand-written into the manifest and campaigns run engines in listed order.
`shader-profile` produces shares that nothing consumes. The served gate cannot resolve below
about the A/A floor (1–2%), so a 10%-share kernel needs roughly a 25% kernel speedup to be
acceptable. **Change:** require `share`, order by it, and skip finalization when
share × (1 − 1/speedup) is below the measured floor.

### 2.11 Smaller costs (READ) — S

The proposer server is torn down and relaunched every round
(`optimization_coordinator.py:1210-1217`), and "return the unchanged function if inapplicable"
turns into an untimed duplicate slot.

## 3. `cpu-xray`

### 3.1 Known-speedups corpus (RAN)

`benchmarks/known_speedups/run_corpus.py --aa-runs 0`, macOS arm64, hardware tier, no Valgrind or
`llvm-mca` on `PATH`, host loaded (see limits above).

| Case | Function ranked first | Advice given | Right fix suggested | Accepted |
|---|---|---|---|---|
| `strlen_loop` | yes, at 0.4% share, "ceiling 1.00x" | none | no | `CONTROL_FAILED` |
| `quadratic_distinct` | yes | `simd_memory` | no (algorithmic) | `CONTROL_FAILED` |
| `column_major` | yes | vectorize across 128-bit lanes | no (traversal order) | `CONTROL_FAILED` |
| `invariant_call` | yes | dependency stall in the FNV loop | no (fix is in the caller) | `CONTROL_FAILED` |
| `small_redundant_pass` | yes | same | no | `CONTROL_FAILED` |

Function 5 of 5, right fix 0 of 5, accepted 0 of 5. The corpus itself scores only "expected
function ranked first" (`run_corpus.py:86-87`), so it reports 100%.

### 3.2 Control and quiet-host checks veto wins of any size (RAN) — M

The candidate is never measured if the "before" control fails (`profiler.py:1225-1231`,
`:1268-1269`). `column_major` A/A agreed to under 1% with CV 2.39% and failed only because load
average exceeded `max(3.5, 0.55 × P-cores)` (`profiler.py:90-93`). With `--no-control` the same
fix measured 34x on wall time and cycles and was rejected as `REJECTED_NOISY_OR_ECORE_DRIFT`.
The CPU-time tier is barred on PMU hosts (`profiler.py:262`), so a busy Mac has no route to
acceptance.

**Change:** always measure the candidate; accept when the paired lower bound is at least
`max(1.02, 1 + A/A drift)`; treat load and CV as interval wideners. Default
`--wait-quiet-seconds` to 30 (currently 0).

### 3.3 macOS `hunt` drops library time (RAN) — S–M

`attribute_library` reaches only the Linux perf path (`hotspot.py:614-629`); the macOS parser
skips system frames (`hotspot.py:364`). A loop with `strlen` in its condition shows 0.4%
exclusive against 97.7% inclusive, and the brief prints "ceiling 1.00x" while the skill tells
agents to stop below about 10%. This also hides malloc, memcpy and read time on macOS.
**Change:** port the Linux charging to `parse_macos_sample_output`.

### 3.4 There is no hypothesis generator (RAN + READ) — M–L

`hypotheses.py` only ranks caller-supplied proposals and is not wired into `hunt`. Advice comes
from static IR/asm patterns in `cost_model.py:196-324` and `simd.py:683-766`.

- `hunt` hard-codes a 32 KiB working set (`autopilot.py:1330`, `:1340`), so the cache regime
  cannot fire without a detected static table.
- Prescriptions contain LZ4-specific text for any code ("`hash4` alongside `hash8`",
  `cost_model.py:292`, `:299`).
- `NON_INLINED_CALLS_IN_LOOP` has a flag and no prescription, though it matches two corpus cases.
- No detector for algorithmic complexity, allocation churn, measured cache misses or
  mispredicts, lock contention, I/O batching, inlining barriers, build flags, LTO or PGO.

**Change:** emit measured triggers in the first brief: call counts with caller line, library
share ("strlen 97% from prog.c:8"), instructions per input byte at two sizes (superlinear means
algorithmic), IPC (the `column_major` baseline IPC was 0.223, an unused cue), missed-vectorize
remarks and malloc counts.

### 3.5 The brief shows the callee only (RAN) — S

`_render_turn1_brief` (`autopilot.py:1407-1414`) has no caller column, call counts or caller
source. Two of five corpus fixes live in the caller.

### 3.6 Rejection feedback and cost per attempt (RAN + READ) — M

- The turn-2 hardware line has ratios but no interval (`autopilot.py:1761-1766`).
- There is no per-function delta, re-profile or codegen diff ("this loop no longer vectorizes").
- `iterate` runs 67 trials by default; `confirm` about 335 with one held-out case.
- The 1.02 threshold is not adjustable in `iterate` (`profiler.py:1082`), so resolved 1–2% wins
  are rejected.

**Change:** print intervals, diff vectorize remarks and hot-loop asm between arms, run one
candidate round before paying for controls, and add `--min-speedup`.

### 3.7 Field trials: who found the win (READ)

| Trial | Tool's contribution |
|---|---|
| sqlite-embeddings | Tool-led (FP dependency stall → NEON FMA, 2.28x); it never suggested the flag or config change that gets within 1.23x |
| sqlite-vec | Located the hotspot; the algorithm and SDOT ideas were the agent's; `SHIP_READY` was reached with NaN, UB and overflow bugs present |
| zstd 1.6.0 | Hotspots correct, all five candidates human-devised, no claimable gain |
| rust-base64 | "proposed nothing but a generic memory experiment"; the fix was the agent's idea |
| zigimg | Tool-led only after a detector was added for the answer already found |
| python-markdown | Functions, not lines; no resolvable change |

### 3.8 Open items from `EFFECTIVENESS_PLAN.md` (READ)

Still open: `--layout-control`/`--no-aslr` (P1.7), `--case-timing`, the stripped-code hint and
the pooled per-case rule. `hunt --stdin` yields no hotspots on macOS (`autopilot.py:2393-2397`).
`iterate` accepted the single-workload overfits in the sort and jq trials that `confirm` later
caught.

## 4. Project-level observations

- **Benchmark evidence is stale.** `docs/BENCHMARK_RESULTS.md` and the README highlights are
  labelled as historical receipts that predate the current gates. Nothing in CI or the docs
  tracks optimization yield over time. A small standing benchmark (the known-speedups corpus
  with guidance scoring, plus a handful of Metal kernels with known wins such as
  `sushi_hc_read_d8`) would make every change in this document measurable.
- **Docs describe gating far more than levers.** The README spends about 700 lines on evidence
  rules and about 10 on what actually made kernels faster.
- **Scale.** About 66,600 lines of source and 41,600 lines of tests, written in roughly two
  weeks, with `air_analyzer.py` and `autopilot.py` above 4,300 lines each. The lever registry in
  1.8 and the shared sweep stage in 2.1 are also chances to remove duplication rather than add
  more.

## What to keep

- Exact compile-time evidence that survives a busy machine: PSO reflection with
  `DEVICE_MISMATCH` refusal, and function-constant specialization from live timelines.
- Disjoint-branch threadgroup aliasing analysis and stride-verified bank-conflict detection.
- `pick`: bit-exact, per-device, cached, with the cross-generation rule. It should become the
  autonomous loop's first stage.
- The byte-exact replay oracle on captured dispatches, ABBA/BAAB pairing, training versus
  held-out separation and identical-code deduplication.
- `PLAYBOOK.md`'s measured wins and losses, including the negative results.
- `cpu-xray`'s fail-closed measurement, parity before timing, warm-cache guard, `confirm` with
  held-out cases, Linux library attribution and sampled hot-loop extraction (right loop in 4 of
  5 corpus cases).
