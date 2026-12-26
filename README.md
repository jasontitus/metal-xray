# Metal X-Ray & CPU X-Ray (`metal-xray` + `cpu-xray`)

**Make local AI, inference engines, and Metal GPU code run faster on Macs (M1–M5).**

Drop in the included coding-agent skill (Claude Code, Codex, Antigravity) or use the CLI directly: point it at an inference engine, training loop, or Metal kernel and it profiles what's slow, explains why on your exact Mac chip, checks correctness, and verifies real speedups.

This repository ships two zero-dependency CLIs and two plug-and-play agent skills in one package:
- **`metal-xray`** ([`skills/metal-xray/SKILL.md`](skills/metal-xray/SKILL.md)): Profiles and optimizes Apple Silicon Metal GPU kernels (M1–M5) for MLX, llama.cpp, Sushi, and custom Metal code — works even without full Xcode (`dispatch-profile`).
- **`cpu-xray`** ([`skills/cpu-xray/SKILL.md`](skills/cpu-xray/SKILL.md), full manual: [`docs/CPU_XRAY_README.md`](docs/CPU_XRAY_README.md)): Profiles and optimizes Rust, C, C++, Zig (including pinned `./.zig-toolchain/zig` + `-Dstrip=false` DWARF preservation), and Python code on macOS and Linux — finds CPU bottlenecks, checks edge-case correctness, and proves speedups with repeatable benchmarks.

---

## One-Line Install (CLI + Coding-Agent Skills + Optional Local Model Stacks)

- **Metal GPU Blog Post (40-Shader Wall-Clock Benchmarks & Walkthrough):** <https://blog.tiltastech.com/projects/optimizing-metal-kernels-with-metal-xray/>
- **CPU Code Blog Post (`C`, `Safe Rust`, `C++`, `Zig`, `Python`):** <https://blog.tiltastech.com/projects/optimizing-code-with-cpu-xray/>

```bash
# Tools + coding-agent skills only (zero pip dependencies):
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash

# 32 GB+ Mac — Metal GPU shader specialist (metal-xray + Inkling-2-Mini 26.4B-A3.4B MoE, 18.6 GB checkpoint):
# 80.0% (32/40) shaders faster & 6.4x 40-shader wall-clock geomean on 38-core M2 Max GPU (vs. 20.0% 1-try stock)
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-inkling

# 64 GB+ Mac — Full-stack GPU + CPU agent (metal-xray + cpu-xray + Sushi + Mistral 5 Nano 95B-A7B + X-Ray adapter):
# 47.5 GiB resident RAM, 41-55 tok/s on 64 GB M2 Max; 57.5% faster Metal shaders + 5.1x Safe Rust + 9.5x-10.0x C -O2
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-mistral

# 128 GB+ Mac Studio — 5-language CPU + Metal (metal-xray + cpu-xray + Sushi + DeepSeek-V4.1-Flash-1214 + X-Ray T=1):
# 72.5% (29/40, 9.8x median wall speedup) on kbench dev40 FP8 & 75.0% (9/12) across C11/Rust/C++20/Zig/Python
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-deepseek

# Or CLI-only via uv / pip:
uv tool install git+https://github.com/jasontitus/metal-xray.git
```

### Direct Best-of-`k` Shader Optimizer & Metal 4 Readiness (`metal-xray optimize`)

- **`metal-xray optimize baseline.metal --function my_kernel --workload '{"M":64,"N":128}' --output-elements 'M*N' --buffer-elements '{"0":"M*N","1":"N"}' --work '{"work":{"fixed":true,"operations":"M*N"},"execution":{"idempotent":true,"reset":"before_sample"}}' --api-base http://127.0.0.1:11434/v1 --model <name> --k 12 --turns 2 --out-metal fast.metal`**: Two-stage lazy Best-of-`k` pipeline — compiles & canary-tests all `k` candidates (`0xA5` `1x1x1` poison-tail + odd prime dimensions) in milliseconds, runs locked `A-B-B-A` GPU wall-clock benchmarks only on passing shaders, and feeds exact `diff-test` counterexamples or live `MTLComputePipelineState` (`maxTotalThreadsPerThreadgroup` / `threadExecutionWidth`) occupancy deltas (`--llm-feedback`) into Turn-2 repair.
- **`metal-xray analyze <kernel.metal> --metal4-audit`**: Flags `Apple9`/`Apple10` (`M3`/`M4`/`M5`) Metal 4 Cooperative Tensor (`MetalPerformancePrimitives` / `tensor_inline`) opportunities and routes remote scoring cleanly across `Apple9`/`Apple10` workers.
- **`--emit-xray-trace <vault.jsonl>`**: Records verified winners directly as schema-validated `xray.ir.v1` execution traces.

## Quick Start

### 1. Clone and install (zero Python dependencies)

```bash
git clone https://github.com/jasontitus/metal-xray.git
cd metal-xray
pip install -e .
```

### 2. Easiest way: use with your coding agent

Symlink the skills into your agent's skill folder (works with Claude Code, Antigravity, or Codex — no global install required):

```bash
# Claude Code
mkdir -p ~/.claude/skills
ln -sfn "$(pwd)/skills/metal-xray" ~/.claude/skills/metal-xray
ln -sfn "$(pwd)/skills/cpu-xray"   ~/.claude/skills/cpu-xray

# Antigravity / .agents standard
mkdir -p ~/.agents/skills
ln -sfn "$(pwd)/skills/metal-xray" ~/.agents/skills/metal-xray
ln -sfn "$(pwd)/skills/cpu-xray"   ~/.agents/skills/cpu-xray

# Codex
mkdir -p ~/.codex/skills
ln -sfn "$(pwd)/skills/metal-xray" ~/.codex/skills/metal-xray
ln -sfn "$(pwd)/skills/cpu-xray"   ~/.codex/skills/cpu-xray
```

Then just point your agent at what you want to speed up:
- *"Use `metal-xray` to profile and speed up our MLX training loop on this Mac."*
- *"Use `metal-xray` to find the slowest Metal kernels in this inference engine and optimize them."*
- *"Use `cpu-xray` to find the bottleneck in `./my_tool` and verify a faster version."*

The skill walks the agent through profiling on an idle GPU, inspecting bottlenecks for your exact Mac chip (M1–M5), testing candidates in scratch files, proving bit-exactness, and verifying speedups with paired benchmarks.

### 3. Or run the CLI directly

```bash
# Profile any Metal or MLX workload on your Mac (no full Xcode needed)
metal-xray dispatch-profile --per-op -- python3 train.py

# Check a Metal shader for M1–M5 SRAM cliffs, register spills, and memory bottlenecks
metal-xray analyze path/to/kernel.metal --chip m4_pro_16c

# Prove bit-exactness and pick the fastest kernel variant for this Mac
metal-xray pick spec.json

# Profile and optimize a CPU binary or script (Rust, C, C++, Zig, Python)
cpu-xray hunt --repo . -- ./my_tool input.bin
```

---

## Requirements

**Worth knowing before you start:**
- **No full Xcode required:** The core CLI and coding-agent skills run with **zero pip dependencies** (`dependencies = []`) and without installing the ~15 GB Xcode app. `metal-xray dispatch-profile` works with just **Apple Command Line Tools** (`clang++` + `Metal.framework`), and `analyze` / `dossier` use the Metal Toolchain (`xcrun metal`, or `--offline`).
- **Full Xcode is used when installed:** If Xcode is installed on your Mac, `metal-xray shader-profile` and `stream-profile` automatically use `xcrun xctrace` (Instruments Metal GPU counters & shader timeline) for deeper hardware counter profiling.
- **No `mlx-serve` or `kbench` needed for core use:** Only the optional autonomous local-LLM search (`optimize-engine`, `export-adapter`) requires `mlx-serve` and extra Python packages.

| Mode | Required Tools & Packages | Not Required |
|---|---|---|
| **Core CLI & Coding-Agent Skill** (`analyze`, `dossier`, `diff-test`, `abba`, `pick`, `llmprobe`, `capture-*`, `shader-profile`, `dispatch-profile`) | macOS on Apple Silicon (`Apple7`–`Apple10`), Python 3.9+, Apple Command Line Tools (`/usr/bin/clang++` + `Metal.framework`; sufficient for `dispatch-profile` zero-Xcode fallback when `xctrace` is unavailable), Apple Metal Toolchain (`xcrun metal` for AIR LLVM-IR; `xcrun xctrace` optional for `shader-profile`; Node.js 18+ / `npx` optional for `llmprobe`) | Zero pip deps, no `kbench`, no Inkling model, no `mlx-serve` |
| **`cpu-xray` Core CLI & Skill** (`doctor`, `hunt`, `iterate`, `confirm`, `discover`, `dossier`, `diff-test`, `abba`, `memory`, `startup`, `syscalls`, `pprof`) | macOS or Linux (`aarch64` / `x86_64`), Python 3.9+, system C/C++/Rust/Zig toolchain (`clang` / `llvm-mca` / `perf` or macOS sampling tools; `pip install -e '.[dependencies]'` optional for `capstone`) | Zero mandatory pip deps (full reference: [`docs/CPU_XRAY_README.md`](docs/CPU_XRAY_README.md)) |
| **Optional Autonomous Local-LLM Search** (`export-adapter`, `optimize-engine`, `optimize-engines`) | Above + `mlx-serve`, `pip install --isolated -e '.[proposals,export]'` (`transformers`, `mlx`, `numpy`, `safetensors`), and the 140 MB [`sliderforthewin/inkling-2-mini-metal-loop-r6`](https://huggingface.co/sliderforthewin/inkling-2-mini-metal-loop-r6) adapter fused onto `ddalcu/Inkling-2-Mini-MLX-8bit` | No `kbench`, no separate training repo |

---

## Under the Hood

- **`air_analyzer.py` — Hardened `air64` LLVM-IR Forensics:** Compiles `.metal` (or wrapped headerless MLX bodies) via `xcrun metal -O2 -S -emit-llvm` and computes **exact CFG Dominators** (`Dom(u)`) for natural-loop detection, **affine lane-stride** dataflow (`uniform`, `unit_coalesced`, `strided`, `indirect`), **backward SSA live-register** pressure, **32-lane simdgroup bank-conflict evaluation** (distinguishing stride-verified `>= 4`-way bank collisions `SMEM_POW2_BANK_CONFLICT` from zero-conflict uniform/sub-simdgroup broadcasts and advisory `SMEM_POW2_LAYOUT_HINT` shapes), and `simdgroup_matrix` / Metal-4 `cooperative_tensor` counts.
- **`cost_model.py` — 3-Regime AGX Physics Model & Two-Phase Prompting:** Evaluates launch/wave-fill (with **C99/MSL operator precedence, integer promotions, and truncated-toward-zero `/` and `%`** on symbolic dispatch and extent expressions), SLC-vs-DRAM memory traffic (distinguishing `O(MNK)` untiled re-reads from `BM×BN` shared-memory / `simdgroup_matrix` reuse), and Dynamic Caching (`Apple9+`: `64 KiB` unified pool on M3/M4, `96 KiB` on M5) vs. fixed-partition (`Apple7/8`: `32 KiB` threadgroup SRAM) occupancy. Provides **Two-Phase LLM Prompting**:
  - *Turn 1 (`render_turn1_guardrails`)*: ~85-token numerical guardrails + `#ifndef` parameterization scaffold.
  - *Turn 2+ (`render_compact_turn2_digest`)*: Post-attempt AIR diagnostics, verified PSO thread/threadgroup limits (`pso_reflection_device`) and mismatch coordinates. PSO limits do not measure register use or occupancy.
- **`diff_tester.py` — Differential Tiny-Shape Bug Localizer:** Requires declared input/output extents and buffer ABI. Checks typed output parity and independent guards, distinguishes baseline failures, rejects missing execution evidence, and exits `130` on `INTERRUPTED` worker probes. Representative performance cases and work contracts are explicit; tiny-shape parity alone never selects a performance winner.
- **`fusion_planner.py` — Quotient-DAG Subgraph Fusion Planner:** Determines optimal `S=1` decode vs. `S>>1` prefill fusion boundaries while preventing single-threadgroup core-starvation traps and prefill GEMM fusions.
- **`native/metal_runner.mm`, `autotuner.py` & `pick.py` — Native Objective-C++ Runner & Per-Device Probe-and-Pick:** Zero-GPU-queue PSO reflection (`maxTotalThreadsPerThreadgroup`, `staticThreadgroupMemoryLength`, `MTLCounterSet` enumeration), dynamic `recommendedMaxWorkingSetSize` memory caps, FIFO `gpu-lock.sh run` coordination, hardware `IOAccelerator` GPU-utilization + CPU-load contention refusal, symmetric **ABBA** command-buffer timing (paired ABBA for 2 variants, rotated palindromic ABBA for 2–4 variants, alternating pass pairs for 5+) across local and SSH Apple Silicon workers, and device + toolchain + runner-contract (`runner_source_sha256`, `PICK_VERIFICATION_CONTRACT = "pick-verify-v2"`) scoped bit-exact `metal-xray pick` / `read_pick` selection.
- **`measurement.py` & `experiments.py` — Controlled GPU Experiments:** Frozen, integrity-checked source/input bundles, ordered ABBA/BAAB samples, before/after A/A controls, paired uncertainty, representative matrices and independent confirmation.
- **`workload.py` & `search.py` — Evidence-Bound Search:** Provenance-checked telemetry, preregistered diagnostic probes, scoped rejected-attempt history and held-out search evaluation.
- **`skills/metal-xray/SKILL.md` & `skills/cpu-xray/SKILL.md` — Installable Coding-Agent Skills:** Plug-and-play GPU and CPU optimization runbooks, regime playbooks, workflows, and zero-install `./scripts/metal-xray` & `./scripts/cpu-xray` launchers for Claude Code, Antigravity, and Codex.

Run the unit and native regression tests. Native tests require an available Metal device:

```bash
PYTHONPATH=src /usr/bin/python3 -m unittest discover -s tests -p "test_*.py" -v
```

The [December 2026 correctness review](docs/reviews/2026-12-11/README.md) documents 16 resolved verification findings, standalone regression probes (`docs/reviews/2026-12-11/review_probes.py`), and permanent CI regression tests (`tests/test_review_2026_12_11.py`).

The [optimization review follow-up](docs/reviews/2026-12-18-optimization-fixes.md) explains how to interpret dispatch timing, which training failures a search can recover from, and how macOS attributes library samples.

### Worker and compiler hosts

Host names are machine-specific, so they come from the environment rather than the source. Host names
in this README and in `docs/` and `benchmarks/` (`m1-mini.local`, `m4-mini.local`, `mac-studio.local`,
`m5-macbook`) are placeholders.

| Variable | Meaning | Default |
|---|---|---|
| `METAL_XRAY_WORKER_HOSTS` | Ordered, comma-separated GPU workers for `diff-test` and `worker-status` (`local` = this Mac) | `local` |
| `METAL_XRAY_REMOTE_COMPILER_HOSTS` | SSH hosts that may run `xcrun metal` when it is unavailable locally | none (local only) |
| `METAL_XRAY_COMPILER_HOST` | Pin a single remote compiler host | unset |
| `METAL_XRAY_HOST_CHIPS` | `host=chip_profile` pairs so a host name resolves to a GPU chip profile, e.g. `m4-mini.local=m4_pro_16c` | unset |
| `CPU_XRAY_HOST_CPUS` | `host=cpu_profile` pairs so a host name resolves to a CPU profile in `cpu-xray`, e.g. `mac-studio.local=m1_ultra` | unset |
| `CPU_XRAY_CPU_PROFILE` | Explicit local CPU profile override for virtualized/shared CI runners (e.g. `amd_zen4`, `m4_pro`) | unset |

```bash
export METAL_XRAY_WORKER_HOSTS="m1-mini.local,m4-mini.local,local"
export METAL_XRAY_HOST_CHIPS="m1-mini.local=m1_mini_8c,m4-mini.local=m4_pro_16c"
```

---

## Optional engine exploration

Use `engine-explore` to compare an independently proposed architecture change with a local optimization. Before inspecting the rankings, fill in a plan from the request path, a reference implementation or an engine owner's idea. The command reads a saved timeline or `engine-profile` result offline and prints observations, competing explanations and tests. It never launches an engine, changes the optimizer or accepts a speedup.

```bash
metal-xray engine-explore --template > design.json
# Fill in the blank fields, then choose one evidence source.
metal-xray engine-explore --plan design.json --timeline runs/m4-stream/timeline.jsonl --format markdown
metal-xray engine-explore --plan design.json --profile results/profile/profile.json
```

See the [worked example](skills/metal-xray/references/ENGINE_EXPLORE.md) and [adversarial review](docs/reviews/engine-explore.md). Existing profiling, tuning and verification commands keep their usual behavior.

## CLI Quickstart (`metal-xray`)

```bash
# 1. Inspect local & remote Apple Silicon workers, GPU locks, and MTLCounterSet support
metal-xray worker-status --deep-device-info

# 2. Compile a .metal kernel to AIR IR + evaluate 3-regime AGX cost + hardware PSO reflection
#    (use `--chip local` with `--reflect-pso`; cross-family `--chip` withholds PSO limits and exits 2)
metal-xray analyze path/to/kernel.metal --function my_kernel --chip local --reflect-pso

# 2b. Native Metal 4 timeline profiling + automatic live-FC hotspot AIR forensics (Sushi `MTL4CounterHeap`)
metal-xray stream-profile sushi.json --dispatch precise --seconds 35 --max-tokens 512 --output runs/m4-stream
metal-xray analyze-trace runs/m4-stream/timeline.jsonl --source-dir path/to/shaders --phase 2 --format markdown

# 3. Render Two-Phase LLM prompts (lean Turn-1 guardrails vs. rich Turn-2 forensics)
metal-xray dossier --phase turn1 --chips m4_pro_16c --family quant
metal-xray dossier --phase turn2 --kernel path/to/kernel.metal --chips m4_pro_16c

# 4. Run differential aligned + odd-tail poison-canary bug localization (exits 2 on mismatch/refusal, 130 on INTERRUPTED)
metal-xray diff-test \
  --baseline ref.metal \
  --candidate cand.metal \
  --function rms_norm \
  --base-dispatch '{"threads":[128,1,1],"grid":["M",1,1]}' \
  --dims M,N \
  --output-elements 'M*N' \
  --buffer-elements '{"0":"M*N","1":"N"}' \
  --workload '{"M":64,"N":4096,"eps":0.00001}' \
  --cases '[{"M":1,"N":4096,"eps":0.00001},{"M":5,"N":37,"eps":0.00001}]' \
  --params-abi '[{"name":"M","metal_type":"uint"},{"name":"N","metal_type":"uint"},{"name":"eps","metal_type":"float"}]' \
  --atol 0 --rtol 0

# 5. Plan optimal S=1 decode vs S=512 prefill fusion boundaries for an operator DAG
metal-xray plan-fusion subgraph.json --chip m4_pro_16c,m5_max_40c

# 6. Bit-exact palindromic ABBA probe-and-pick (2-4 variants; alternating pass pairs for 5+)
metal-xray pick spec.json [--hosts local,m1-mini.local] [--cache ~/.metal-xray/pick.json] [--force]

# 7. Engine-agnostic external end-to-end ABBA benchmark via `npx llmprobe --bench-only`
#    (enforces pre-prompt thermal gate after weight load, active-only macmon clock filtering,
#     cross-arm model identity, and strict `(scenario, target_tokens, label)` rung pairing)
metal-xray llmprobe \
  --baseline-cmd '/path/to/base-engine --serve --model /path/to/model --host 127.0.0.1 --port {port} --warmup-full' \
  --candidate-cmd '/path/to/cand-engine --serve --model /path/to/model --host 127.0.0.1 --port {port} --warmup-full' \
  --rungs 4k,16k --rounds 1 --settle-seconds 10 --thermal-gate 50 --max-clock-drift-mhz 25 --output results/llmprobe-abba
```

### Metal embedded in Zig

`.zig` inputs work with `analyze`, `dossier`, `diff-test`, and experiment
baseline/candidate `source` paths. No Zig compiler is required: extraction reads
`const` initializers, never executes Zig or follows imports.

```zig
pub const shader =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void copy_u32(device const uint *src [[buffer(0)]],
    \\                     device uint *dst [[buffer(1)]],
    \\                     uint i [[thread_position_in_grid]]) {
    \\    dst[i] = src[i];
    \\}
;
// Alternatively: pub const shader = @embedFile("kernels/copy.metal");
```

```bash
metal-xray analyze app.zig --zig-symbol shader --function copy_u32 --chip m4_pro_16c
metal-xray dossier --phase turn2 --kernel app.zig --zig-symbol shader --function copy_u32
```

Supported initializers are Zig multiline strings, escaped quoted strings, and
`@embedFile("literal/path")` (including a trailing comma), resolved relative to
the Zig file. Const declarations may have type annotations and
`align`/`addrspace`/`linksection` attributes; mutable `var` declarations are not
source candidates. An initial UTF-8 BOM is accepted. Unicode escapes allow leading
zeros; byte-valued identifiers and embedded filenames retain Zig's byte semantics.
Embedded Metal contents must still be UTF-8.

Concatenation, aliases, imports, and computed/comptime expressions are not
evaluated. Extraction does not validate the host Zig program or infer its
dispatch, buffers, or ABI. The extracted source still needs to compile as Metal.
For symlink inputs, the supplied filename's extension determines the source
language, not the target filename. Embedded paths in a symlinked Zig file resolve
relative to the target file's directory.

Without `--zig-symbol`, exactly one supported const must contain a Metal kernel
declaration or embed a `.metal` file. Multiple matches fail rather than guessing.
Explicit selection uses a const name unique across the file, including unsupported
destructuring and extern declarations; it also allows headerless Metal bodies.
`--function` selects the Metal entry point, not the Zig
const. Differential tests use separate `--baseline-zig-symbol` and
`--candidate-zig-symbol` options.

Experiment source entries accept `"source": "app.zig", "zig_symbol": "shader"`.
Bundles retain both the Zig file and any selected embedded file, verify their
contents and path targets through confirmation, and execute only the frozen Metal.
A file used as both source and buffer data shares one frozen byte snapshot, including aliases
to the same canonical path. Existing self-contained Metal include restrictions
still apply.

---

## Inference-engine dispatch capture

`capture-prepare` generates a **version-checked source overlay**, not a binary
patch or an attachment to a running server. There are two backend producers:
MLX (shared by MLX-based engines) and Sushi's separate Cooler Metal backend.
An unfamiliar source revision is rejected; engine names do not establish backend
coverage. Custom extensions that bypass the instrumented boundary are not
automatically supported. Rebuild them against the instrumented headers too.

```bash
# Keep the original checkout and installed engine untouched.
metal-xray capture-prepare /path/to/mlx-source --backend mlx --output /tmp/mlx-overlay
# Or: capture-prepare /path/to/sushi --backend sushi-cooler --output /tmp/cooler-overlay
# Include mlx-serve's private Metal extensions, not just its MLX dependency:
metal-xray capture-prepare /path/to/mlx-serve --backend mlx --engine mlx-serve --output /tmp/serve-overlay
```

Copy the engine source into a separate build tree, apply the overlay there, and
use that engine's normal build procedure. Keep the overlay directory: generated
includes reference its capture header. MLX consumers must link the instrumented
MLX build, not their installed wheel. Cooler includes its generated capture shim.
`instrumentation.json` records original and transformed source hashes.
Launch the mlx-serve overlay with `--no-plugins`; separately loaded plugins and
untracked CPU pointer writes are outside its coverage.

```bash
# A finite workload must actually use the instrumented backend.
metal-xray capture-run --backend mlx --output results/capture \
  --match my_kernel --dispatches 2 --max-bytes 67108864 -- /path/to/instrumented-workload
metal-xray capture-validate results/capture/capture
metal-xray capture-replay results/capture/capture --repeats 2
# Source-library candidates preserve the captured entry point, options and constants.
metal-xray capture-replay results/capture/capture \
  --candidate-source candidate.metal --pipeline PIPELINE_ID
```

The selector starts one contiguous window in one compute encoder; every following
dispatch counts, regardless of its name. Capture preserves actual allocation
identity, alias offsets, inline constants, persistent bindings, function constants,
dynamic threadgroup memory, and thread versus threadgroup launch dimensions.
Only shader-declared resources are snapshotted; persistent encoder state remains
intact. GPU-ordered snapshots define initial and final whole-allocation bytes. Replay
resets only between trials, preserves dependencies between steps, and compares
every final byte. It does not invent tensor shapes or infer prefill/decode phases.
Use `capture-run --checkpoints` or `"capture": {"checkpoints": true, ...}` for
per-step oracles. They check every allocation known at each step, so a later
dispatch cannot hide an intermediate error. Repeating one capture does not
establish correctness on other inputs.

Capture inserts copies, barriers, and a fence ordering later same-queue encoders.
Cooler also drains pending captured work before instrumented host-arena access.
These operations may serialize concurrent dispatches and CPU/GPU work.
**Its timings are not production timings.** Exact replay parity is neither a
general proof of candidate correctness nor served-performance acceptance.
Metallib captures replay their frozen library; source replacement of a metallib
pipeline is rejected without compilation provenance.

The default snapshot/provenance budget is 64 MiB. Whole allocations may include
weights, prompts, KV data and padding; outputs are private local files, not
redacted telemetry. Large arenas may require a larger explicit budget.
Admission also enforces replay residency: initial images, expected images, live
allocations, executable libraries, and intermediate checkpoints must fit the
2 GiB replay ceiling. Increasing the snapshot budget does not bypass this limit.
Unsupported dependencies/resources, missing instrumentation, unmatched selectors,
incomplete windows and GPU errors fail rather than publishing a successful
capture. Arbitrary unsynchronized CPU pointer writes cannot be recovered by
instrumenting the Metal API.

### Owned engine requests

`engine-capture` shares the local OpenAI-compatible transport for `mlx-serve`,
`omlx`, `mtpmlx`, and `sushi`, with an explicit backend. This is a launch adapter,
not a claim that every release or custom kernel of those engines is supported.
It launches a **new instrumented process group**, refuses occupied ports, verifies
listener ownership, warms up before arming capture, retains request/response/log
evidence and terminates only its owned process group.
Successful request capture additionally requires the engine to propagate the
coordinator's unpredictable `metal_xray_request_id` through execution workers into
immutable command-buffer context. Background work cannot satisfy it merely by
matching a kernel name. Generic OpenAI transport alone is insufficient: other
engines need a reviewed request bridge as well as backend instrumentation.

Warmup uses a distinct prompt by default. `warmup_request` can specify a separate
request; `expected_cached_tokens` can require an exact observed cache state.
Unknown phase, token position, batch, or speculative counters remain unknown;
only producer-supplied facts are attributed to the captured request.
Set `capture.phase` to `prefill` or `decode` to select that verified execution
phase before the capture window opens (`capture-run --phase` for finite jobs).
Missing phase attribution cannot satisfy the selector; kernel names are not phase
evidence.

```json
{
  "version": 1,
  "engine": "mlx-serve",
  "backend": "mlx",
  "launch": {"argv": ["/absolute/path/to/instrumented-server", "--port", "18080"]},
  "base_url": "http://127.0.0.1:18080/v1",
  "model": "exact-server-model-id",
  "request": {
    "model": "exact-server-model-id",
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 4,
    "stream": false
  },
  "capture": {"match": "kernel_substring", "dispatches": 2, "max_bytes": 67108864},
  "timeouts": {"ready": 120, "request": 60, "capture": 10}
}
```

```bash
metal-xray engine-capture engine.json --output results/owned-capture
```

Launch arguments are engine-specific. Paths in `launch.cwd` and optional
`artifacts: [{"path": "...", "sha256": "..."}]` resolve against the manifest.
Artifacts are integrity-checked before and after the run; this list does not
automatically fingerprint the complete loaded model. Terminal usage reports
committed completion tokens; draft/verify counters are separate when supplied by
the engine. Capture and replay never report an accepted served optimization.

### From real captures to optimization evidence

```bash
# External sampling of a normal engine; no capture options in the manifest.
metal-xray engine-profile production-engine.json --seconds 2 --native-metal \
  --output results/profile

# Rank Metal kernels by sampled GPU shader-profiler share from a prompt-mode run.
metal-xray shader-profile production-engine.json --prompt "Explain Metal barriers." \
  --seconds 10 --max-tokens 128 --output results/shader-profile

# Zero-Xcode CommandLineTools fallback when `xctrace` is unavailable:
# injects a cached DYLD_INSERT_LIBRARIES Metal swizzler to capture hardware
# GPUEndTime - GPUStartTime, grids/TGs, and chip-aware SRAM occupancy notes.
metal-xray dispatch-profile --per-op --chip m1_mini_8c \
  --json-out results/dispatch.json --md-out results/dispatch.md -- \
  python3 bench.py
metal-xray analyze-trace results/dispatch.json --source-dir path/to/shaders --format markdown

# Exact frozen allocation state; reset before every timed sample.
metal-xray capture-benchmark results/owned-capture/capture --rounds 5
metal-xray capture-benchmark results/owned-capture/capture \
  --candidate-source candidate.metal --pipeline PIPELINE_ID --rounds 5

# A metallib replacement needs reproducible source/compiler correspondence.
metal-xray capture-seal compilation.json --output results/compilation
metal-xray capture-candidate results/compilation/provenance.json candidate.metal \
  --output results/candidate
metal-xray capture-replay results/owned-capture/capture \
  --candidate-manifest results/candidate/candidate.json --pipeline PIPELINE_ID

metal-xray capture-corpus corpus.json --output results/corpus
metal-xray engine-build build-recipe.json --output results/build
metal-xray engine-benchmark served-experiment.json --output results/served
```

Capture benchmarks retain ordered before/after A/A and ABBA/BAAB GPU timestamps,
thermal state, exact parity and uncertainty. Snapshot copies and verification are
not timed: large oracle buffers (`>= 64 KiB`, within the 2 GiB resident budget)
are checked byte-for-byte on the GPU, unchanged read-only buffers skip redundant
host resets, and timed sessions run an 8-dispatch untimed DVFS warmup. Standard
Apple Metal 3.2/4.0 SDK headers (including `<metal_logging>`, `<metal_tensor>`,
and `<metal_cooperative_tensor>`) are accepted in self-contained MSL captures.
These are isolated GPU-duration comparisons, not engine throughput predictions.
Production profiles wait for recording readiness and retain process identity and
request windows. Native trace epochs can align GPU/encoding intervals and raw
Running/Timer Fired CPU samples to the request window; overlapping intervals are
unioned, never added. The CPU parser reuses CPU-XRay's raw-PC and reference rules.
This is temporal correlation, not causal request ownership. Missing clock
alignment stays unavailable; unobserved activity is not GPU idle, aggregate stack
weights are not CPU utilization, and trace symbol labels are not verified DWARF.
Native traces may contain environment values and must remain private.

Compilation recipes explicitly name `source_root`, `source`, `dependencies`,
`compiler`, `linker`, `sdk`, `compile_flags`, `link_flags`, `environment`,
`captured_library`, `entrypoint`, and `constants` (plus optional `target_file`
when candidates replace a declared header dependency rather than the top-level
translation unit). All input paths resolve from the recipe. The rebuilt baseline
must match the captured metallib byte-for-byte, and `target_file` must appear in
the compiler dependency graph. Cooler's multi-unit libraries use
`compile_mode: "metallib"`, ordered `library_inputs`, and `unit_index`; an
unknown release library cannot be converted into source-backed evidence by
asserting a compiler version. Prepared candidates are independently recompiled
during verification; a self-consistent receipt alone is not compiler proof.
Recorded toolchains and dependencies must remain available. Compilation and
replay share one deadline.

Build recipes declare `version: 1`, `engine` (`cooler` or `mlx-serve`),
`source_root`, named `tools`, explicit `environment`, build `commands`, and named
`artifacts` including `executable`. Arguments support `{source}`, `{output}` and
`{tool:NAME}`. `metal_xray.engine_build.cooler_recipe` and `mlx_serve_recipe`
construct the reviewed engine build sequences (auto-scaling `-j` parallelism via
optional `jobs`, defaulting to `max(2, cpu_count - 2)`). Builds use a new copied
tree excluding transient build caches and macOS `.DS_Store` metadata; overlays
require preimage hashes. Receipts bind source, tools and artifacts.
Optional capability probes must actually return their expected JSON.
Served receipts also resolve the native Mach-O dependency closure and audit its
libraries for known capture hooks. Unsupported loader overrides fail closed.

Corpus manifests declare `version: 1`, `correctness_mode` (`final-window` or
`per-kernel`), and `cases`. Each case names an `id`, a `{path, sha256}` `capture`
or `capture_engine` manifest, and a candidate `{kind, path, sha256, pipeline}`.
Per-kernel mode requires intermediate checkpoints. Metadata such as context
length, shape, tails, cache policy, batching and speculation is caller-attested
unless explicitly bound to captured engine evidence. Duplicate inputs do not
increase reported breadth; any failed case rejects the corpus.
Identical candidates share one retained immutable archive, with identities checked
again for every case. Generated reports count toward the byte budget. Explicit
corpus budgets may reach 16 GiB; each capture remains limited to 2 GiB.

Served experiments declare `version: 1`, `baseline` and `candidate` objects with
engine `manifest` and `build_receipt` paths, shared `model_artifacts` records,
`rounds` (at least five), optional `screen_rounds`/`confirm_rounds`, optional
`server_policy`, optional `sample_cooldown_seconds` (`0..30`, slept symmetrically
between samples outside request timing to prevent laptop sustained-power
throttling), and `cases`. Each case provides `id`, a deterministic text
`request`, fixed `completion_tokens` matching `request.max_tokens`,
`concurrency`, `cache_policy` (`cold` or `warm`), and exact `cached_tokens`.
The objective `metric` is `tokens_per_second`, `ttft_ms`, `latency_ms`,
`prefill_tok_per_sec` (uncached prompt tokens over client-observed TTFT; every
case must use `concurrency: 1`), or `decode_tok_per_sec` (completion tokens
after the first, over latency minus TTFT; every case must use `concurrency: 1`
and `completion_tokens >= 2`). Both phase rates include transport and SSE
buffering, so they are client-observed rates, not kernel phase timings.
`server_policy: "sample"` (default) starts a fresh owned process for every
sample, so startup/warmup is outside request timing; `server_policy: "arm"`
starts one owned server per arm and reuses it, and is accepted only for
cold-cache cases whose launch disables the engine prefix cache. Both arms prime
prefill and decode paths with two untimed requests (at most two completion
tokens each) before timed samples; under `server_policy: "arm"` both resident
servers are primed for a case before its first A/A control sample.
Single-concurrency requests avoid thread-pool wrapper overhead. Warm-cache cases, and
cold-cache cases whose launch disables the engine prefix cache
(`--prefix-cache-entries 0 --prefix-cache-disk 0`), prime their exact request, so
prefill warms the measured sequence length. Other cold-cache cases prime a request
with the same roles and token limit whose first message content is prefixed with an
untimed-prime marker (a few tokens longer than the measured prompt), so only the
chat-template prefix before that content is shared with the measured request (the
distinct warmup also shares it). A cold case therefore
requires the engine to report exactly `0` cached prompt tokens for the measured
request after that warmup and priming: disable the engine prefix cache, or use
one whose reuse granularity exceeds the shared template prefix. Any other
reported cache state fails the served run rather than being relabeled.
Finalization builds both arms with
the proposer's pack; the engine recipe's declared model is replaced by that
model under test and recorded in both build receipts.
Build receipts must bind the complete launch argv, working directory and explicit
environment; ambient environment variables are not inherited. Each invocation
must select its receipt-backed model with `--model`. Both arms require identical
complete model identities, and `model_artifacts` must cover their full file sets.
Measured requests come only from the shared cases, not arm-specific defaults.

Served acceptance requires verified builds without known capture hooks, matching
outputs and actual token/cache work, identical effective warmup policies, A/A
controls, thermal/noise/drift gates, resident-memory and case-wise nonregression,
uncertainty-backed aggregate improvement and fresh confirmation.
Comparing the same build receipt is an A/A control, never an accepted optimization.
Client text-chunk intervals are not individual token latencies. Resident memory
is a post-batch process-group RSS sum, not peak GPU residency. A completed run
may correctly report no verified gain; neither a fast isolated kernel nor a
caller-declared model identity alone establishes an engine improvement.

### Search many kernel candidates from one recording

`capture-search` screens a declared candidate set across a fixed capture corpus.
Each case loads its allocation images and baseline GPU resources once, retains
them across candidates, and restores initial bytes before every execution.
Cases are processed one at a time rather than keeping an entire model resident.
Each sealed baseline is rebuilt once per run and reused only while its source and
toolchain identities remain valid. Locally compiled candidates are not compiled
again merely to verify the same build; imported candidate receipts still require
independent compilation. Source-library GPU pipeline compilation is cached within
each resident case. No compilation trust is carried across runs.

```bash
metal-xray capture-search search.json --output results/search-001 \
  --database results/search-history.sqlite
```

The version-1 search manifest names every required case and candidate up front:

```json
{
  "version": 1,
  "cases": [
    {
      "id": "decode",
      "capture": {"path": "decode/capture.json", "sha256": "CAPTURE_MANIFEST_SHA256"},
      "pipeline": "pipeline_0"
    }
  ],
  "candidates": [
    {
      "id": "single-simd",
      "hypothesis": "Remove inter-SIMD barriers when one SIMD group covers the row.",
      "prepared": {"path": "candidate/candidate.json", "sha256": "CANDIDATE_RECEIPT_SHA256"}
    }
  ],
  "screen_rounds": 2,
  "confirm_rounds": 5,
  "budgets": {"max_seconds": 600, "max_bytes": 2147483648}
}
```

Paths resolve against the manifest. Cases require intermediate checkpoints.
Instead of `prepared`, a candidate may provide `source: {path, sha256}`; replacing
a captured metallib also requires `provenance: {path, sha256}` from `capture-seal`.
Every candidate must cover every case's selected pipeline. Source-only candidates
retain the captured compilation options; changing dispatch geometry or resource
layout is not part of this interface.

Candidates with identical compiled code share one canonical trial. Other names
remain recorded as aliases, but cannot get extra timing draws or ranking slots.

Compilation failures and incorrect candidates are retained, not silently dropped.
The SQLite history stores run identities, candidate outcomes, case evidence, and
rankings; the default database lives in the output directory. Separate runs can
append to an explicit shared database without overwriting earlier experiments.
History rows are non-authoritative evidence, not acceptance decisions. Their
`receipt` identifies the private `search.json` by path and SHA-256. Verify that
identity and inspect the final receipt's `publication_complete`, `ok`, and
`confirmed_kernel_candidate`; a matching hash alone is not acceptance. Interrupted
publication can leave a provisional row or stale receipt hash, never a successful
history-row verdict. Existing SQLite database and journal files are secured before
private evidence is appended.

Screening rankings are exploratory. By default, a top-ranked candidate with a
screening speedup above 1× gets fresh A/A-controlled confirmation across all
required cases. Set `"screen_only": true` in the search manifest to stop after
ranking. In that mode, `selected_finalist` and `confirmed_kernel_candidate` stay
null even when the search succeeds. If confirmation fails, the search stops
without trying the next candidate. A confirmed kernel candidate still has `accepted_optimization: false`:
build and test it with `engine-benchmark` before claiming an inference improvement.
Repeated identical recordings do not establish broader correctness. These bundles
contain private input/weight bytes and require their recorded toolchain for
source-backed recompilation.

### Drive recorded searches with a local model

For a complete end-to-end setup and usage walkthrough with the optional trained
140 MB Inkling-2-Mini Metal-Loop adapter ([`sliderforthewin/inkling-2-mini-metal-loop-r6`](https://huggingface.co/sliderforthewin/inkling-2-mini-metal-loop-r6)), see
[`docs/adapter-workflow.md`](docs/adapter-workflow.md) and
[`docs/training-alignment.md`](docs/training-alignment.md).

```bash
# Fuse the 140 MB adapter onto a local ddalcu/Inkling-2-Mini-MLX-8bit base (symlinks untouched shards):
hf download sliderforthewin/inkling-2-mini-metal-loop-r6 --local-dir ./r6-adapter
metal-xray export-adapter \
  --base ~/.mlx-serve/models/ddalcu/Inkling-2-Mini-MLX-8bit \
  --adapter ./r6-adapter --out ./packs/inkling-r6-3p --passes 3

# Run autonomous proposal + GPU replay search:
metal-xray optimize-engine optimizer.json --output results/optimization-001
metal-xray optimize-engine optimizer.json --output results/optimization-001 --resume
```

The coordinator owns a local OpenAI-compatible proposal server. It waits for
HTTP/model readiness, requests a bounded batch of kernel edits, then stops its
server before GPU evaluation. Replay waits for nominal thermal state with low
power mode off, within the existing round/run deadline; readiness evidence is
retained, and an exhausted deadline fails rather than admitting warm timings.
If a measurement becomes thermally invalid, the entire batch is retried after
cooldown (at most three attempts, sharing the original time/storage budgets).
Every attempt is retained. Valid-but-slow results and correctness failures do not
trigger retries, also not for a candidate that was hot in another case. A batch
with ordinary failures beside the hot ones is kept as it is when the time left is
shorter than its last attempt.
An occupied endpoint is an error, not permission to stop another process. The run
then stops without a receipt for that round: free the port and use `--resume`. Model
responses cannot supply shell commands, build recipes, output paths, or acceptance
decisions.

The version-2 optimizer manifest supplies `proposer` (endpoint, model, explicit
launch, local `tokenizer` directory and generation settings), a hashed
`target.source` (plus optional `target.provenance` for sealed metallibs, or
`target.replay_source` and `target.replay_scope` when JIT capture replay uses a
separate self-contained source from the repo overlay file), exactly one complete
function-body span in `scope`, fixed training `cases`, separate `held_out_cases`,
iteration/candidate counts, time/storage `budgets`, capture `search` controls,
and a required compact `context` digest whose first nonblank line is the concrete
target diagnostic.
Version-1 literal-edit optimizer manifests are rejected rather than silently
reinterpreted; earlier receipts remain separate evidence.

The model emits a complete target function in one fenced `metal` block. Comments
are removed with a lexer before checking the frozen signature, attributes, ABI,
function boundary and unchanged surrounding source. Balanced body rewrites are
allowed; preprocessing, added entrypoints, launch changes and unsafe lexical
escapes are not. Compilation and exact replay checks remain mandatory.

Install local token-counting support with `pip install --isolated -e '.[proposals]'`.
Defaults match the trained Inkling Metal-Loop interface: `reasoning_effort: low`,
`temperature: 0.45`, `top_p: 0.95`, `max_tokens: 9216`, and distinct candidate seeds.
A length-truncated response without a valid function gets at most one rescue
within the original budgets: assistant prefill `` ```metal\n ``, continuation
enabled, reasoning disabled, temperature 0.2, and 3072 output tokens.

Prompts contain the current best training function, at most ten trusted diagnostic
lines from `context`, one compact tried-hypothesis summary, and a distinct assigned
hypothesis for each group of four candidates. Put the essential target diagnostic
on the first context line. Local chat-template token counts enforce
`proposer.max_prompt_tokens` (at most 3500 for t=9, 4400 for t=6), with room for
server generation markers and a check of actual response usage. Functions and
safety constraints are never truncated to fit. Tokenizer files are identity-bound;
an Inkling loop pack must declare its pass count and contain its loop override.

Optional `diagnostics` replaces static guesses with compiler evidence:

```json
"diagnostics": {
  "include_dirs": ["/absolute/mlx-source-root"],
  "function": "rmsbfloat16",
  "metal_std": "metal3.1",
  "translation_unit": "optional/enclosing.metal",
  "target_file": "optional/relative/header.h",
  "defines": ["BM=32"]
}
```

`include_dirs` and optional `translation_unit` resolve relative to the manifest.
When `translation_unit` and `target_file` are given together, the coordinator
overlays the current best candidate at `target_file` inside an isolated include
root and compiles the enclosing translation unit locally with `xcrun metal`,
parsing the selected AIR entrypoint and appending bounded barrier, live-register,
bank-conflict, loop-access and bottleneck-class lines to the prompt. Evidence is
compiler-derived static fact, never measured occupancy or speedup. When AIR reports
no conflicting threadgroup arrays, the inapplicable bank-conflict direction is
replaced by reduction restructuring; without diagnostics the trained directions
are unchanged. Compilation failure is reported honestly in the prompt and never
invents facts.

`candidates_per_iteration` sets the evaluation batch size (1–32); `iterations`
sets the number of batches. `proposer.concurrency` separately limits active model
requests (1–16). For a quick first run use two iterations of five candidates;
larger searches can use batches of 10 or 20 without restarting replay for each
candidate. Every valid candidate is screened before ranking; the first correct
proposal does not end the batch.

Bind the proposer executable and all loaded model/tokenizer files with
`proposer.artifacts: [{path, sha256}]`; hashing only a model's manifest does not
verify its weight files. These external identity inputs are not copied into the
generated-artifact storage budget. Generation byte budgets must reserve terminal
failure evidence: use at least 2 MiB (4 MiB is a useful starting point).

Each round retains generation responses, rejected proposals and real replay
evidence. Duplicate source proposals do not get another timing draw. Completed
rounds can resume only against matching identities; a round interrupted during
proposal generation (before GPU search starts) also resumes by reusing verified
retained responses and generating only remaining proposals. Periodic active-time
heartbeats bound uncharged work across interruptions, and resume never resets the
total active-time budget: input verification and evidence publication count too.
Interrupted GPU search/finalization phases, incomplete time accounting, or any
identity/content drift abort cleanly rather than silently repeating measurements.
Training rounds screen candidates and share bounded speedup summaries with the
proposer. Standalone capture searches still confirm by default. Failed proposal
batches and unsuccessful training searches stay in the receipts and cannot supply
a finalist. The best eligible candidate from successful rounds gets fresh held-out
confirmation. Held-out results never enter the next prompt.

Optional trusted `finalization` inputs bind an isolated engine build recipe,
the candidate's source-overlay target/preimage, a candidate launch manifest and
a served benchmark. Only the served benchmark can establish an accepted engine
improvement. When held-out replay is completed but every confirmation fails only
on GPU timestamp variability, that finalist is escalated to the served gate with
`held_out.noise_limited` set and replay confirmation left null; correctness or
publication failures are never escalated. A served run whose A/A control interval,
control drift or sample variability cannot resolve an effect is reported as
`SERVED_INCONCLUSIVE` with the measured error, not as an operational campaign
failure, so remaining engines still run; only the served gate can accept a win.
A candidate over `max_memory_ratio` ends as `NO_VERIFIED_GAIN`, with the reason in
the served receipt.
Without a confirmed candidate, a completed ten-round search can correctly report
no verified gain. Recorded windows still cover only their captured kernels, not
arbitrary full-model execution.

Replay payloads (buffers, metallibs, compilation caches) are regenerable and are
pruned after `search.json` is published, keeping bounded JSON receipts and thermal
evidence. The round inventory is taken after pruning, so resume still verifies
retained evidence; phase and total byte budgets bound the transient peak.

### Repeatable multi-engine campaigns

`optimize-engines` runs saved optimizer manifests sequentially on the local GPU,
with flushed JSONL progress after each published batch. Configure the batch count
and size once, rather than manually launching each engine:

```json
{
  "version": 1,
  "iterations": 10,
  "batch_size": 10,
  "engines": [
    {"id": "sushi", "manifest": "sushi-optimizer.json"},
    {"id": "mlx-serve", "manifest": "mlx-optimizer.json"}
  ]
}
```

```bash
metal-xray optimize-engines campaign.json --output results/campaign-001
metal-xray optimize-engines campaign.json --output results/campaign-001 --resume
metal-xray optimize-report results/campaign-001
```

`optimize-report` summarizes a campaign (including one still running) or a single
engine directory: per-batch validity, compile, ranking and correctness-failure
counts, the best screening attempt with its per-case range, and the terminal
verdict. It never promotes exploratory speedups into an accepted improvement.

Optimizer paths resolve relative to the campaign file. Each optimizer still
supplies its trusted launch, frozen recordings, edit scope, model identities,
cooldown budgets, held-out cases, and optional served acceptance configuration.
Campaign overrides change counts, **not time or storage budgets**; size those
budgets in each optimizer for the intended run. Omit either override to retain
that optimizer's count. Duplicate proposals remain recorded but are not retimed.

Progress includes engine identity, attempted/compiled/ranked candidate counts,
exploratory screening speedups, elapsed batch time, and errors. A batch is not an
engine-speedup verdict. The final per-engine receipt distinguishes held-out replay
confirmation from verified served improvement. Any failed engine stops the
campaign; remaining engines are listed as skipped. Unexpected execution or
publication exceptions abort without synthesizing a successful receipt.

Resume verifies the campaign definition and child evidence, preserves completed
batches without remeasurement, and refuses interrupted unreceipted work rather
than silently retrying it. It does not reset active-time budgets. The command
never takes over an existing server; configure a free proposer endpoint. Keep the
input recordings, model artifacts and toolchains available for future runs.
Engine IDs must be distinct even ignoring case. Interrupted campaign-summary
publication can resume from verified child evidence without remeasurement;
missing previously started engine evidence is an error, never a fresh run.
Progress callbacks receive isolated data. A failed CLI output pipe disables
progress with a warning while retained evidence continues; programmatic callback
errors abort without being recorded as GPU failures. Ctrl-C still cancels owned
work. An aborted command may have no `campaign_completed` event or campaign
summary; retained child evidence remains authoritative.
Resume verifies terminal failures but does not retry them or run skipped engines;
use a new output directory for a new experiment. A start record with missing
child evidence is deliberately refused, including interruptions before the child
published its identity: missing work cannot safely be distinguished from deleted
completed work.

## Controlled optimization workflow

```bash
# Correctness-checked two-candidate GPU timing, including A/A controls.
metal-xray abba request.json --host local --rounds 5

# Frozen representative cases; select once, then freshly confirm every case.
metal-xray experiment experiment.json --output results/new-experiment

# GPU counters are a separate diagnostic dispatch, not acceptance timing.
metal-xray counters request.json --host local

# Instrumented workload distributions and falsifiable search.
metal-xray workload telemetry.json
metal-xray probe probe.json --output results/new-probe
metal-xray rank-hypotheses search.json
metal-xray evaluate-search holdout.json
```

### Evidence and acceptance

- Unknown chips, missing requested functions, compiler failures and unresolved
  live dispatch expressions are unavailable, not substitute kernels or winners.
  AIR/source estimates and fusion plans are explicitly static hypotheses.
- Compiler provenance records the requested/effective standard, compiler, SDK,
  options and source identity. Untracked includes cannot produce reusable cache
  evidence. Function constants retain their index, type, value and undefined
  state; optional constants do not receive invented defaults.
  Specializing macro/conditional templates requires a local Metal preprocessor
  and matching compiler evidence for the requested standard; unavailable
  preprocessing is an explicit failure, not raw-source substitution.
- Native dispatch `grid` values count **threadgroups**, unlike MLX's total-thread
  grid. `threads` gives each threadgroup's dimensions. Symbolic dispatch and buffer-extent
  expressions evaluate with **C99/MSL operator precedence, integer promotions/casts, octal/hex
  literals, and truncated-toward-zero `/` and `%`** (`eval_grid_dim_strict`). Convert the dispatch along
  with the wrapped body; otherwise a valid MLX launch can write out of bounds.
- Native requests specify `check_buffer_index` as a binding slot,
  `check_elements` as the exact scalar output extent and `check_dtype` as its
  actual type. Sparse bindings use buffer `binding_index` fields. Integer parity
  is exact; floating parity rejects nonfinite output. Correctness checks cover
  the declared initial output state as well as poisoned output. Baseline
  unwritten output, guard corruption and mutation of declared read-only inputs
  are failures, not candidate agreement. Finite guard regions do not prove
  general memory safety.
- Every GPU execution error invalidates timing; ordered samples and failures
  remain evidence. Repeated dispatches require explicit idempotence or reset
  semantics. GPU command-buffer latency excludes host setup/transfers and is
  not end-to-end application latency.
- Controlled comparisons require complete paired rounds, before/after A/A,
  stable device identity and acceptable thermal/control evidence. A lock or
  nominal thermal state alone does not establish an idle GPU. Paired intervals
  do not remove systematic bias or multiple-selection bias.
- Matrix acceptance requires per-case nonregression (95% interval lower bound
  at least 0.98), positive equal-case geometric gain and a verified gain.
  Selection happens once; fresh confirmation cannot switch to another winner.
  A completed experiment may correctly report `accepted_candidate: null`
  (`status: rejected`). If nothing was accepted and a measurement failed, the
  status is `failed`, `ok` is false and `errors` gives the reasons.
- Counter-set enumeration is not collection. Supported counters report scope,
  units and availability; unsupported diagnostics remain unavailable. GPU
  timestamps are not PMU stall attribution. This tool does **not** recover
  sampled AGX instruction PCs or GPU inline DWARF chains, and CPU MCA models
  do not apply to AGX.

### Inkling 2 kernel benchmark

`benchmarks/inkling2_native.py` publishes its final `result.json` only after
the routing edge checks finish. A failed edge invalidates the measurement
verdict; `screening_result` retains its earlier outcome for diagnostics, and
`edges.json` retains the raw correctness evidence. Exit status is 0 for valid
measurements (including regressions or inconclusive results), 1 for failed
evidence, and 2 for invalid arguments. Output-projection mode (`--kind oproj`)
accepts row-width experiments but rejects `--body`, `--split-route`, and
`--groups`, which are supported only for up projection.

### Experiment manifest

Version 1 uses source paths relative to the manifest and a new output directory:

```json
{
  "version": 1,
  "rounds": 5,
  "fingerprint": {
    "device": "Apple M2 Max",
    "toolchain": "record the actual compiler and SDK",
    "api": "copy_u32",
    "workload": "contiguous 1024 uint elements"
  },
  "baseline": {
    "id": "baseline", "source": "baseline.metal", "function_name": "copy_u32",
    "threads": [64, 1, 1], "grid": [16, 1, 1]
  },
  "candidates": [{
    "id": "candidate", "source": "candidate.metal", "function_name": "copy_u32",
    "threads": [64, 1, 1], "grid": [16, 1, 1],
    "hypothesis": "Remove a redundant load without changing output."
  }],
  "cases": [{
    "id": "u32-1024", "shape": [1024], "dtype": "u32",
    "layout": "contiguous", "device": "Apple M2 Max", "host": "local",
    "buffers": [
      {"binding_index": 0, "size_bytes": 4096, "init": "u8_quant"},
      {"binding_index": 1, "size_bytes": 4096, "init": "zeros", "writable": true}
    ],
    "check_buffer_index": 1, "check_elements": 1024, "check_dtype": "u32",
    "work": {"fixed": true, "operations": 1024, "bytes": 4096},
    "execution": {"idempotent": true, "reset": "before_sample"},
    "repeats_per_cb": 1
  }]
}
```

Add real shape/dtype/layout/device cases rather than extrapolating from this
example. Source, input files, requests, runtime provenance and rejected results
are retained and hash checked. Fingerprints scope evidence; caller declarations
are not independent proof of workload equivalence.

### Telemetry, probes and search history

Telemetry JSON has `version: 1`, `provenance` entries `source`, `workload` and
`artifact` (each `{path, sha256}`), `counters` mapping names to `{value, unit}`,
and `histograms` mapping names to `{unit, bins: [{value, count}]}`.
Record actual shapes, layouts, sparsity, padding, copies, allocations and launches;
do not infer those distributions from an opcode or source string.

A probe declares `fingerprint: {device, toolchain, api, workload}`,
`hypothesis: {id, family, statement}`, a changed
`independent_variable: {kind, name, path, baseline, intervention}`,
`prediction: {metric: "gpu_time", direction: "decrease", threshold: 0.02}`,
equal `work`/`intervention_work`, and `payload: {path, sha256}` pointing to a
two-candidate native request. `path` in the independent variable is a JSON
pointer relative to the candidate. Diagnostic support never accepts production
code. `rounds` must be at least five.

Input-conditioned probes use `prediction.metric: "relative_speedup"`, not
direct cross-input latency. Supply `input_payloads.baseline` and
`input_payloads.intervention` as `{path, sha256}` request references, and
`independent_variable` with `kind: "input"`, `path: "/buffers/0/hex"` and
baseline/intervention `{path, sha256}` input-file references. The requests
must differ only in that read-only `init: "hex_bytes"` buffer, with distinct
equal-sized input bytes and identical code, dispatch and declared work.
Each condition gets its own controlled comparison; independent round
uncertainty measures the change in relative speedup. Conditions are not
falsely treated as paired samples.

Ranking manifests bind explicit evidence references to that same fingerprint.
They contain `hypotheses: [{id, family, statement, evidence}]` and
`telemetry`/`probes`/`history` lists of `{id, path, sha256}`.
Evidence entries name `{source, id, reason}`; telemetry also identifies a
numeric `metric` and `minimum`. Missing/mismatched evidence is excluded,
not guessed or used as a global blacklist.

Held-out evaluation declares `ranking_history`, `holdout` cases
`{id, label: "fix" | "regression", candidate_id, result: {path, sha256}}`,
`recommendations` and `search_budget: {max_candidates}`. It rejects
history/holdout leakage and reports wins per attempt, false recommendations
and escaped regressions. Labels and predeclaration chronology remain
caller-attested.


## Empirical Benchmark Highlights

Full benchmark receipts are documented in [`docs/BENCHMARK_RESULTS.md`](docs/BENCHMARK_RESULTS.md):
These are historical receipts, not reruns under the current A/A, uncertainty,
integrity and independent-confirmation gates. Their historical “verified”
labels must not be treated as current acceptance.


- **Function-Constant Specialization Sweep (`param_q8_gemv`):** **`8.54x` speedup on `Apple M4 Pro`** (`234.4 µs -> 27.5 µs`) and **`5.87x` speedup on `Apple M1`** (`159.6 µs -> 27.2 µs`) from one parameterized `.metal` kernel (`12/12` parity pass).
- **Multi-Kernel Subgraph Fusion (`4` Subgraphs, Live `M4 Pro` + `M1` ABBA Timing):** Lifted `DeepSeek-V4.1-Flash` from `3/4` faster (`1.64x` geomean, with `0.59x` single-TG decode slowdown) to **`4/4 (100%)` verified-faster (`2.29x` geomean, `+39%`)**, and lifted `GLM-5.3-Flash` from `1.33x` to **`1.98x` geomean (`+49%`)**.
- **16-Task `kbench` v2 Single-Kernel A/B/C (`Apple M4 Pro`):** Lifted `DeepSeek` verified-fast `43.8% -> 50.0%` (`2.63x -> 2.98x` geomean; `+0.065 -> +0.141` utility; `81.2%` correct / `68.8%` fast in 2-arm portfolio) and more than doubled `GLM-5.3-Flash` Turn-1 verified-fast (`12.5% -> 31.2%`, `4.85x` geomean).
- **Sushi Qwen4 Decode, One-Pragma Occupancy Fix (`sushi_hc_read_d8`, Live `M1`/`M2 Max`/`M4 Pro`/`M5 Max`):** `Metal System Trace` ranking (147,480 shader intervals) put the hyper-connection down-read at `11.7%` of decode; a single `#pragma clang loop unroll(disable)` on its `ROWS`-bounded row loop raised the PSO cap `384 -> 640` threads/threadgroup on `apple7`/`apple8` and gave **`3.24x` (M1) / `3.19x` (M2) at `ROWS=8`**, bit-exact (`atol=0, rtol=0`), for **`+12.3%` 4k and `+9.9%` 16k end-to-end decode tok/s** on an uninstrumented `sushi bench`. On `apple9` (`M4 Pro`) and `apple10` (`M5 Max`) the unrolled body already permits `1024` threads a threadgroup, so the same pragma is a **`0.85x` (`ROWS=7`) and `0.37x` (`ROWS=8`, via `metal-xray pick`) regression** respectively — the fix is a probe-and-pick, never an unconditional patch. Method, per-shape and cross-generation tables, and the rejected `qsa256_qsplit` threadgroup-memory idea: [`docs/adapter-workflow.md`](docs/adapter-workflow.md#6-reference-result-one-pragma-decode-win-on-sushi-qwen4-sushi_hc_read_d8). Probe-and-pick tooling, the four-machine status, and how to share a box with training/eval jobs: [`docs/handoff-probe-and-pick.md`](docs/handoff-probe-and-pick.md).
