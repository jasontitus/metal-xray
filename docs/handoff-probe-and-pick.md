# Handoff: probe-and-pick, and sharing a box with training/eval jobs

State as of 2026-12-10. Two things are in flight:

1. **Probe-and-pick is implemented** in `metal-xray` (`src/metal_xray/pick.py`, `metal-xray pick`) and has
   run end to end on three of the four machines. It has **not** yet been wired into an engine, and it has
   **not** yet run on the M4 Pro (that box was holding its GPU lock for an eval).
2. **GPU-lock interop is implemented** for remote probes (`gpu-lock.sh run`, FIFO, bounded `--max-min`),
   and the two defects that made it unusable are fixed.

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
   memory, compiler sha256, SDK build) — this is **CPU-only**, no dispatch, safe on a busy box;
2. keys the cache on `sha256(spec + source + variant labels/constants + buffers + check contract + identity)`,
   so a pick is valid for exactly one device and toolchain;
3. unless cached (or `--force`), runs every variant in one probe process, paired ABBA for two variants and
   interleaved repeats for three or more, with `idempotent: true` and a `before_sample` reset;
4. **refuses** any variant that is not bit-identical to the first (`parity_ok` and `max_abs_diff == 0`);
5. records the winner, every variant's median, and its `max_threads_per_tg` / `static_tg_bytes`;
6. writes the cache atomically (`mkstemp` + `rename`) and merges, so concurrent picks do not clobber.

`metal-xray pick` prints the full entry. Exit code 2 on any refusal or probe failure.

### 1.2 `read_pick` (the engine-side half)

```python
from metal_xray.pick import read_pick
entry = read_pick("spec.json")          # -> None or {"winner": ..., "variants": [...], ...}
```

It returns `None` when this device has no pick — **never a guess** — so an engine keeps its shipped default
until a pick is recorded. That is the contract the engine integration should use.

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

Run through the tool (`metal-xray pick`, `d8-rows8.json`), plus the earlier ABBA sweeps:

| Machine | Family | lock at run time | baseline cap | winner | speedup |
| :--- | :--- | :--- | ---: | :--- | ---: |
| M2 Max (local) | `apple8` | ours | 384 → 640 | `unroll-disable` | **4.68x** (ABBA: 3.19x) |
| M1 (`m1-mini.local`) | `apple7` | free | 384 → 640 | `unroll-disable` | **3.32x** |
| M5 Max (`m5-macbook`) | `apple10` | free | 1024 → 1024 | `unroll-full` | **2.67x over the pragma** (pragma = 0.37x) |
| **M4 Pro (`m4-mini.local`)** | `apple9` | **held by `inkling-kbench-score-…`** | 1024 → 1024 | *pending* | ad-hoc: 0.85x at `ROWS=7`, 1.00x at `ROWS=8` |

All variants bit-exact at every shape. The M4 Pro row is the only one not produced by the tool; its
reflection (cap 1024 as written) already says there is no occupancy left to buy.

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
