---
name: metal-xray
description: >-
  Find, prove and safely ship speedups for Metal compute kernels on Apple Silicon GPUs (MSL in .metal files
  or embedded in Zig, MLX, or hand-written engines such as Sushi). Reads compiled AIR and the real pipeline
  limits (threads per threadgroup, threadgroup memory), checks candidates bit for bit with poison canaries,
  times them with paired ABBA rounds under the shared GPU lock, and picks the winner per GPU family. Use this
  skill whenever the user asks to speed up a Metal kernel or shader, investigate GPU occupancy or register
  pressure, compare kernel variants, or check whether a GPU optimization holds across M1/M2/M3/M4/M5 Macs.
---

# Metal X-Ray Optimization Runbook

Use [`./scripts/metal-xray`](./scripts/metal-xray) as the analyzer, correctness gate and timer. Never claim a
kernel speedup from reading source, a static digest, or one unpaired timing: a speedup is real only when `pick`
(or `abba`/`experiment`) measured it bit-exact on the GPU in question.

Everything that compiles or dispatches needs macOS on Apple Silicon with the Command Line Tools
(`xcrun metal`, `clang++`). The native runner builds itself on first use.

## Fast path: one kernel

1. **Check the machine.** `./scripts/metal-xray worker-status --deep-device-info` reports the GPU family, the
   `gpu-lock.sh` state, the `~/.sushi/runs/QUIET` marker and current GPU load. If the GPU is busy, only
   compile-time evidence (step 2) is trustworthy; say timings are provisional or wait.
2. **Look before editing.** Pick the kernel from a profile the user has (an Instruments Metal System Trace
   ranked by GPU time is best; metal-xray does not sample GPU PCs). Then:
   ```bash
   ./scripts/metal-xray analyze <file.metal|file.zig> --function <entry> --chip <profile> --reflect-pso \
     [--zig-symbol <CONST>] [--dispatch '{"threads":[128,1,1],"grid":[64,1,1]}']
   ```
   Chip profiles: `m1_mini_8c`, `m1_ultra_64c`, `m2_max_38c`, `m4_pro_14c`, `m5_max_40c`. The digest and cost
   model are hypotheses. `--reflect-pso` is exact: `maxTotalThreadsPerThreadgroup` below 1024 on a kernel
   that wants more threads means registers or threadgroup memory are capping occupancy.
   `./scripts/metal-xray dossier --phase turn2 --kernel <file> --function <entry> --chips <profile>` prints a
   forensic brief to reason from.
3. **Make one change.** Put the original and the candidate side by side as two kernel functions in one
   source (or one function specialized by function `constants`), in a scratch file outside the user's
   project. Edit the project's own sources only when the user asks for the patch. Pick a lever from
   [references/PLAYBOOK.md](references/PLAYBOOK.md); one falsifiable hypothesis per candidate.
4. **Prove and time it.** Write a pick spec (format below) and run:
   ```bash
   ./scripts/metal-xray pick spec.json [--hosts local,other-mac.local] [--force]
   ```
   `pick` refuses any variant that is not bit-identical to the first, that writes out of bounds or that
   mutates a read-only input, then times the survivors with paired ABBA and caches the winner per device in
   `~/.metal-xray/pick.json`. Exit 2 means refused: read the reason, do not retry with looser tolerances
   unless the user agrees the output may differ. For odd-size and tail coverage, also run `diff-test`
   (see [references/WORKFLOWS.md](references/WORKFLOWS.md)).
5. **Check other GPU families before recommending a patch.** Occupancy wins flip sign across generations
   (the reference case is 3.2x on M1 and 0.375x on M5 Max). With more Macs in `METAL_XRAY_WORKER_HOSTS`, run
   `pick --hosts`. If results differ by family, recommend per-device selection through `read_pick`, never an
   unconditional patch.
6. **Measure end to end.** A faster kernel is not a faster app. Use the engine's own benchmark with
   interleaved A/B runs, or `engine-benchmark` for served acceptance
   ([references/WORKFLOWS.md](references/WORKFLOWS.md)).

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

- `grid` counts **threadgroups**, not threads (unlike MLX). Convert MLX launches before comparing.
- List every binding the kernel reads. `init` is `zeros`, `f32_rand`, `f16_rand`, `bf16_rand`, `u8_quant`,
  `u32_array`, `f32_array`, `scalar_u32`, `scalar_f32` or `hex_bytes`.
- Several outputs: replace the `check_*` keys with `"checks": [{"buffer_index": 1, "elements": 2048, "dtype": "bf16"}, ...]`.
- Keep `atol`/`rtol` at 0 for reordering-free changes. A reduction-order change needs tolerances the user accepts.

## Reporting rules

- Report the pipeline cap first (exact, from `--reflect-pso`), then the timing with chip, shape and rounds.
- Name every GPU family you did not measure. A result on `apple7`/`apple8` says nothing about `apple9`+.
- A refused or contended result is not a speedup. Say what was refused and why.
- Do not break or bypass someone else's GPU lock. Do not run timings while `~/.sushi/runs/QUIET` exists unless the user says to (`--allow-contended`; such picks are never served).
