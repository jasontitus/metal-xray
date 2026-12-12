# Handoff: probe-and-pick, and sharing a box with training/eval jobs

State as of 2026-12-10 (completed across all four machines and wired into Sushi):

1. **Probe-and-pick is implemented and hardened** in `metal-xray` (`src/metal_xray/pick.py`, `metal-xray pick`) and has
   run end to end on **all four machines** (`M1`, `M2 Max`, `M4 Pro`, `M5 Max`), with `flock`-guarded cache merges,
   multi-output buffer bit-exactness `checks`, `metal_std` enforcement, and `QUIET`/unlocked-workload collision checks.
2. **Wired into Sushi Cooler** (`perf/qwen4-hc-d8-pick`): both `"sushi_hc_read_d8"` and `"sushi_hc_read_d8_nu"` compile
   into `sushi.metallib`, `settleHcFused8D` settles `ROWS=2..8` before pipeline seal (`read_pick` from `~/.metal-xray/pick.json`
   → shipped `qwen4_hc_picks.json` → live bit-exactness + paired ABBA probe-and-record), and `unroll(disable)` is never
   applied unconditionally.
3. **GPU-lock interop is implemented** for both local and remote probes (`gpu-lock.sh run`, FIFO, bounded `--max-min`),
   and all discovered defects (watchdog timeout, zsh `status` preflight, truncated multi-line lock status, unlocked
   workload collision, and macOS 27 `TOOLCHAINS=Metal` cryptex discovery) are fixed with regression tests.

The reason all of this exists: `sushi_hc_read_d8`'s `#pragma clang loop unroll(disable)` is a **3.2x win on
`apple7`/`apple8`** and a **2.7x loss on `apple10`**, because the register cliff it fixes only exists on the
older register file. See `docs/adapter-workflow.md` §6.5. A kernel-level decision that flips sign across
generations cannot live in the source; it has to be measured where the kernel runs.

---

## 1. What is implemented

### 1.1 `metal-xray pick` (the decision)

```bash
metal-xray pick <spec.json> [--cache PATH] [--force] [--host SSH] [--rounds N] [--repeats N] [--warmup N]
```

A spec names one source and two or more variants of the same kernel:

```json
{
  "id": "sushi_hc_read_d8.rows8",
  "source": "<full MSL with every variant as its own kernel function>",
  "variants": [{"label": "unroll-full",    "function_name": "base"},
               {"label": "unroll-disable", "function_name": "opt"}],
  "grid": [1, 256, 1], "threads": [128, 1, 1],
  "buffers": [{"binding_index": 0, "size_bytes": 114688, "init": "bf16_rand", "writable": false}, "..."],
  "check_buffer_index": 5, "check_elements": 2048, "check_dtype": "bf16",
  "atol": 0.0, "rtol": 0.0
}
```

`pick` then:

1. reads the device identity (`mode="device_info"`: name, registry id, Apple family flags, max threadgroup
   memory, compiler sha256, SDK build, `runner_source_sha256`, and `verification_contract = "pick-verify-v2"`) — this is **CPU-only**, no dispatch, safe on a busy box;
2. keys the cache on `sha256(spec + source + variant labels/constants + buffers + check contract + identity)`,
   plus `metal_std` when the spec declares one, so a pick is valid for exactly one device, toolchain, runner
   verification contract, and language standard (and verifies returned probe `provenance` + `device.registry_id` before caching);
3. unless cached (or `--force`), runs every variant in one probe process — rotated palindromic ABBA (`abba_rounds`)
   for two to four variants and alternating pass pairs (`2 * rounds`) for five or more — with `idempotent: true` and a `before_sample` reset;
4. **refuses** a probe in which any variant failed to build or run, overwrote guard bytes or mutated a
   read-only input (reported as "did not complete cleanly", with the runner's reason), then any variant that is
   not bit-identical to the first (`parity_ok` and `max_abs_diff == 0`), and any spec whose check contract covers
   zero elements;
5. records the winner, every variant's median, and its `max_threads_per_tg` / `static_tg_bytes`;
6. writes the cache atomically (`mkstemp` + `rename`) and merges, so concurrent picks do not clobber.

`metal-xray pick` prints the full entry. Exit code 2 on any refusal or probe failure; Ctrl-C stays an interrupt
(also across `pick_across_hosts`, which kills its in-flight probes and starts no further specs).

Contention: a held GPU lock means "queue behind it" only when a `gpu-lock.sh` was found to queue on; a held raw
lock directory with no script is refused as a collision. A pick measured with `--allow-contended` on a contended
host is cached with `"contended": true`: `read_pick` never serves it, and a later `pick` without the flag
re-measures it.

### 1.2 `read_pick` (the engine-side half) and `pick_across_hosts` (parallel fleet probing)

```python
from metal_xray.pick import pick_across_hosts, read_pick
entry = read_pick("spec.json")          # -> None or {"winner": ..., "variants": [...], ...}
fleet = pick_across_hosts(["d8-rows7.json", "d8-rows8.json"], ["local", "m1-mini.local"])
```

`read_pick` returns `None` when this device has no pick — **never a guess** — so an engine keeps its shipped default
until a pick is recorded. `pick_across_hosts` (and `metal-xray pick spec.json --hosts local,m1-mini.local,...`) runs
distinct target machines concurrently in parallel via `ThreadPoolExecutor` while serializing multiple specs per machine
and merging results atomically into the `flock`-protected pick cache. Likewise, `compile_msl_batch_to_air` compiles
distinct cold AIR specializations concurrently across all local CPU cores.

### 1.3 GPU-lock interop

`run_probe_on_remote_mac(..., lock_max_min=2, timeout_s=900)` now runs a GPU probe as:

```
gpu-lock.sh run <owner> --max-min 2 -- <runner>
```

which is the lock script's own documented primitive: FIFO ticket, released on any exit (signals included),
holder PID recorded for the coordinator, and the run declared OVERDUE if it overruns `--max-min`. Compile-only
modes (`reflect`, `device_info`) never take the lock — builds, conversions and tests are explicitly allowed
beside it. Boxes whose script predates `run` (the M1 host's 2026-11-02 copy) fall back to
`acquire`/`release` with the existing cleanup trap.

`pick` passes `require_free_lock=False`, so a busy box **queues** instead of skipping — that is how a timing
probe and a training run share one machine without either starving.

---

## 2. Verified results

Run through the tool (`metal-xray pick`, `d8-rows7.json` and `d8-rows8.json`, plus `d8-rows2..6.json` on M2 Max):

| Machine | Family | lock at run time | baseline → pragma cap | `ROWS=7` winner (speedup) | `ROWS=8` winner (speedup) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| M1 (`m1-mini.local`) | `apple7` | ours (idle) | 384 → 640 | `unroll-disable` (**3.19x**) | `unroll-disable` (**3.32x**) |
| M2 Max (local) | `apple8` | ours (idle) | 384 → 640 | `unroll-disable` (**2.53x**) | `unroll-disable` (**4.68x**) |
| M4 Pro (`m4-mini.local`) | `apple9` | ours (idle, post-eval) | 1024 → 1024 | `unroll-full` (**1.14x**; pragma = 0.875x) | `unroll-full` (**1.07x**; pragma = 0.935x) |
| M5 Max (`m5-macbook`) | `apple10` | ours | 1024 → 1024 | `unroll-full` (**1.16x**; pragma = 0.86x) | `unroll-full` (**2.67x**; pragma = 0.375x) |

All variants bit-exact (`bit_exact: true`, both output buffers checked) at every shape. On M2 Max (`apple8`), the full `ROWS=2..8` `metal-xray pick` curve shows `unroll-full` wins at `ROWS=2` (`640 → 640`, **1.11x**) and `ROWS=3` (`512 → 640`, **1.13x**), and `unroll-disable` wins from `ROWS=4..8` (`1.04x`, `1.07x`, `1.77x`, `2.53x`, `4.68x`).

Also rejected, with evidence, in `docs/adapter-workflow.md` §6.6: the `sushi_attn_qsa256_qsplit` "dead 32 KB
threadgroup memory" idea. The array the `BK` ternary does not select is already eliminated by the compiler
(`static_tg_bytes` = 12,288 B at `BK=16`), the real limiter is registers (384 threads on M2), and staging the
query fragment in threadgroup memory measures **0.967x** because the engine's own `nsgt` probe builds
`gqa = 64` and can never grant `nsgt = 16`.

---

## 3. Working with the GPU lock on a shared box

The box lock is `$HOME/experiments/sushi/scripts/gpu-lock.sh` (shared directory `/tmp/sushi-gpu.lock.d`,
`GPU_LOCK_DIR` overrides). Read `gpu-lock.sh rule` before touching a machine; the short version:

| Command | Use |
| :--- | :--- |
| `gpu-lock.sh status` | holder, its PID and age, OVERDUE past its declared max, then the live queue |
| `gpu-lock.sh run <owner> [--max-min N] -- <cmd…>` | **take the lock, run, release on any exit** — use this for every timing probe |
| `gpu-lock.sh acquire <owner> [--pid P] [--max-min N]` | hold the lock without running anything; needs an explicit `release` |
| `gpu-lock.sh release <owner>` | release a lock you hold (refused otherwise) |
| `gpu-lock.sh break <holder>` | **coordinator only.** Never from a probe. |

Rules that matter for `metal-xray` work:

- **Take it for timing, quiet runs, and big jobs. Do not take it for builds, conversions, tests, or
  analysis** — those are explicitly allowed beside the lock, and holding it for them starves the box.
- **Never hold it across a queue or while analysing.** Acquire immediately before the run; release immediately after.
- Waiters are strict FIFO, and only the lowest live ticket may take the lock. Declare a realistic `--max-min`
  (a probe uses 2 minutes) so an overrun is flagged instead of silently blocking the box.
- A `QUIET` marker (`~/.sushi/runs/QUIET`) means someone wants an empty box; a *stale* one blocks every build
  on the machine, so check its age before blaming the build.
- Re-entrancy is for descendants of the holder only: a child that re-acquires is a nested no-op. A probe that
  takes the lock and then shells out to something that takes it again will not deadlock.
- **`lock_free: true` is not evidence the box is idle.** The lock only excludes other *lock-aware* jobs; a
  training run that never takes it will not show up. Confirm with `ps`/`powermetrics` if the number matters,
  and state the result as contended otherwise.

### 3.1 Operational lessons from this pass

- **Killing a queued `run` leaves a ticket behind.** The ticket file survives with the dead waiter's PID; the
  script skips and prunes it on the next acquire, but if you need the queue clean now, `kill` the recorded
  waiter PID on that host (that is what happened to ticket 648 on the M4 Pro).
- **A cold remote host needs ~60 s to compile the runner** before its first probe runs. The remote watchdog was
  hard-coded to 65 s and killed every first probe on a fresh host; it now tracks `timeout_s` (`timeout_s - 5`,
  floor 10 s). Regression test: `test_remote_watchdog_tracks_the_requested_timeout`.
- **The remote reachability preflight must not run under the login shell.** `status` is a read-only special
  parameter in zsh, so `status=$(…)` aborted every remote probe on a current Mac. Fixed by running the probe
  under `/bin/bash -c` with a non-reserved name. Regression test:
  `test_remote_status_probe_runs_under_bash_and_avoids_zsh_reserved_names`.
- **`gpu-lock.sh`'s 2-second `vm_stat` RAM-settle sleep is for 100+ GB model loads, not MB-scale micro-probes.**
  `gpu-lock.sh` defaults to `GPU_LOCK_SETTLE_MAX_S=60` / `GPU_LOCK_SETTLE_POLL_S=2`, sleeping 2,000 ms on every
  lock acquisition even on an idle box. `autotuner` now passes `GPU_LOCK_SETTLE_MAX_S=0` and
  `GPU_LOCK_POLL_S=1` by default (respecting explicit caller overrides) on both local and remote probes,
  cutting a full live GPU ABBA `pick` iteration from **2,428.6 ms (14 spawns) to 162.7 ms (3 spawns, 14.9x faster)**.
- **Warm cache paths must spawn zero `xcrun` subprocesses while keeping byte-level binary tamper checks.**
  Stat-pinned toolchain memoization + sidecar preprocess keys cut warm `compile_msl_to_air` from **76.3 ms
  (8 spawns) to 0.13 ms (0 spawns)**, warm `build_local_runner_binary` from **79.8 ms (5 spawns) to 0.28 ms
  (0 spawns)**, and 7-shape `read_pick` / warm `pick` sweeps from **878.5 ms (42 spawns) to 4.4 ms (0 spawns)**
  while still SHA-256 verifying cached runner/capture binaries on every invocation.
- **macOS 26+/27 cryptex `MetalToolchain` requires `TOOLCHAINS=Metal` across every compiler entrypoint.**
  Shared `local_xcrun_env()` + retry-on-`"missing Metal Toolchain"` now covers `air_analyzer`,
  `engine_diagnostics.air_evidence`, and `autotuner.specialize_msl_function_constants`.
- **Thorough hardware `IOAccelerator` GPU + CPU-load + multi-repo lock contention detection (`autotuner.py`, `pick.py`, `diff_tester.py`).**
  `lock_free: true` alone misses unlocked workloads (such as renamed server binaries like `sushi-193 serve` at 98% GPU utilization or background CPU-heavy jobs). Both `local_worker_hygiene()` and `check_remote_worker_status()` now sample `/usr/sbin/ioreg -r -d 1 -w 0 -c IOAccelerator` (`gpu_utilization_pct` across Device/Renderer/Tiler, `gpu_in_use_gib`, flagging `gpu_busy = True` at `>= 15%`), `load_1m` (`cpu_busy = True` at `>= max(6.0, 0.5 * ncpu)`), expanded workload regexes (`sushi* serve/bench/eval/kld`, `llmprobe`, `sushi-ubench`, `llama-*`, `ollama`, `mlx_lm`), and fallback `gpu-lock.sh` / `/tmp/sushi-gpu.lock.d` discovery across sibling checkouts, refusing to collide on contended boxes.
- **Threadgroup-SRAM occupancy cliff detection (`cost_model.py`).**
  Metal does not alias `threadgroup` arrays declared in mutually-exclusive `if / else` branches (summing their static SRAM even when `pso_max_threads_per_tg == 1024`). `evaluate_kernel_cost` now enforces discrete `max_tg_mem_kb` (32 KiB) and `pso_max_threads_per_tg` threadgroup caps across both fixed-partition (`Apple7/8`) and Dynamic Caching (`Apple9/10`) profiles and flags `TG_SRAM_OCCUPANCY_CLIFF(..._check_branch_aliasing)` whenever static threadgroup SRAM caps a core to `<= 256` active threads below its register ceiling.

---

## 4. What remains (the handoff)

### 4.1 Run the pick on all four machines

The three that worked are recorded; re-run them any time with `--force` when the box is idle:

```bash
metal-xray pick runs/sushi-qwen4-eval/pick/d8-rows8.json                     # M2 Max, local
metal-xray pick runs/sushi-qwen4-eval/pick/d8-rows8.json --host m1-mini.local            # M1
metal-xray pick runs/sushi-qwen4-eval/pick/d8-rows8.json --host m5-macbook         # M5 Max
metal-xray pick runs/sushi-qwen4-eval/pick/d8-rows8.json --host m4-mini.local  # M4 Pro — PENDING
```

Also generate and run `d8-rows7.json` (same generator, `ROWS=7`) — `ROWS=7` is the shape where `apple9`
showed its 15% regression, so the two files together cover both production shapes.

For the M4 Pro, wait for `gpu-lock.sh status` to report `free` **and** for the eval process to be gone, then
run. If the box is mid-eval, the probe queues under the lock and waits; it does not skip. Do not `break`
someone else's lock to get in.

Cache location: `$METAL_XRAY_PICK_CACHE` or `~/.metal-xray/pick.json`. One file holds every kernel's pick per
device; it is safe to copy between machines (the keys include the device identity, so a foreign pick is never
used).

### 4.2 Wire it into the engine (the actual feature)

In Sushi's `qwen4_hc.zig` the decision belongs at kernel build time, not in the source:

1. compile `HC_FUSED8_D_SOURCE` twice, as two named kernels (`…_d8_u` and `…_d8_nu`), differing only in the
   pragma;
2. at warmup, `read_pick("sushi_hc_read_d8.rows{ROWS}.json")`; if there is no pick, dispatch each variant once
   on a tiny shape, compare bytes, time both, and record one (that is `pick`'s algorithm, and it is a few
   lines to inline);
3. cache the winner in a process-local slot and use it for the rest of the run;
4. ship the pick file for the machines the project actually tests on, so a fresh install starts on the right
   variant instead of probing at boot.

The same shape applies to `mlx-serve` (`fast::metal_kernel` sources are strings there too), so the pick file
format is deliberately engine-agnostic: `{id, winner, variants, identity, recorded_at}`.

### 4.3 Do not ship the pragma unconditionally

`unroll(disable)` must not land as an unconditional patch: on `apple9`/`apple10` it is a 15–270% regression
(measured 0.85x on M4 Pro at `ROWS=7`, 0.37x on M5 Max at `ROWS=8`). Either the engine picks per machine (4.2),
or the patch is gated on a measured capability, never on a hard-coded family name — the cliff is a property of
the compiled register count for each `ROWS`, not of the marketing name.

---

## 5. Files

| Path | What |
| :--- | :--- |
| `src/metal_xray/pick.py` | probe-and-pick, cache, `read_pick` |
| `src/metal_xray/autotuner.py` | `run_probe_on_remote_mac` (lock `run`, `lock_max_min`, `timeout_s`, watchdog), `check_remote_worker_status` |
| `src/metal_xray/cli.py` | `metal-xray pick` |
| `tests/test_pick.py` | parity gate, cache scoping, no-guess `read_pick`, atomic merge |
| `tests/test_runtime_safety.py` | zsh preflight, watchdog/timeout, lock cleanup |
| `docs/adapter-workflow.md` §6 | the d8 result, the four-generation table, the rejected qsplit change |
| `runs/sushi-qwen4-eval/pick/d8-rows{7,8}.json` | the two specs used above (run artifacts, gitignored) |
