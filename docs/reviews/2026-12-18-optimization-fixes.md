# Optimization review follow-up, December 18, 2026

The [original review](https://github.com/jasontitus/metal-xray/blob/97585fdbb19212dad285dd64bff104a3275e6970/docs/reviews/2026-12-18-optimization-effectiveness.md)
examined `0a493c9`. This follow-up covers the fixes through `cb94280` and the
limits of the evidence they produce.

## Reading a dispatch profile

Record a workload, then point the analyzer at the shader sources used to build it.
Profiling requires Apple Command Line Tools. Compiling matched sources to AIR
also requires the Metal toolchain.

```sh
metal-xray dispatch-profile --per-op --json-out dispatch.json -- python3 bench.py
metal-xray analyze-trace dispatch.json --source-dir path/to/shaders --format markdown
```

Check the observed attribution mode first. For MLX, `--per-op` requests one
operation per command buffer. Only runs where every dispatch has an individual
timing qualify as `exact_per_op`. Shared command buffers divide their time
evenly among dispatches.

| Observation | How to interpret it |
| --- | --- |
| A kernel accounts for 80% of GPU time | Eliminating all of its cost would give a 5× ceiling on the profiled GPU time. Measure wall time separately because CPU work and overlap can change the result. |
| `mixed_geometry` or `mixed_pso` | Calls under one name used different shapes or pipeline limits. The aggregate time remains useful. Inspect individual variants before acting on a sample. |
| `total_tgs` and `avg_tgs_per_call` are null | An indirect dispatch can obtain its grid from the GPU after encoding. The profiler withholds the average and the underfill warning when it cannot count every group. |
| `PSO_THREAD_CAP(384<1024)` on Apple7/8 | Check explicit pipeline limits, then compare unroll settings or fewer live accumulators at equal work. The cap alone cannot establish register spills. Retest on each GPU family. |

The analyzer sorts before applying `--top`. It uses the recorded chip by default
for dispatch profiles and withholds recorded pipeline limits on a family
mismatch. A measured zero bytes of static threadgroup memory is distinct from
a missing measurement.

## Training and confirmation

Training uses `screen_only` to avoid spending a confirmation on every round.
The proposer receives a bounded history of training outcomes and best screening
ratios. Held-out measurements and raw diagnostics stay out of that history.

If one proposal batch fails or a failed search publishes a complete failure
receipt, a winner from a clean round can still advance. The failed batch
cannot supply a finalist. Missing evidence, identity drift and exhausted
campaign budgets still stop the run. When errors leave no eligible winner,
the campaign cannot establish that there was no gain.

The best eligible candidate gets fresh held-out replay. A replay win alone
cannot establish an engine improvement. Use the [controlled workflow](../../README.md#controlled-optimization-workflow)
to verify correctness and served performance. Standalone `capture-search`
continues to request confirmation by default.

## CPU hotspots

On macOS, `hunt` charges each system frame's own samples once to its nearest
visible non-system caller. If `scan` calls a helper that calls another helper,
the outer helper contributes only its own samples. The caller's inclusive
count already covers the subtree. Hidden frames remain in the denominator.
Blocked or ambiguous multithreaded stacks suppress Amdahl projections.

The first brief shows the top caller. Iteration feedback shows paired 95%
bootstrap intervals when available. These intervals are advisory. The CPU
acceptance checks still apply.

## Verification

[GitHub Actions on `cb94280`](https://github.com/jasontitus/metal-xray/actions/runs/50419612145)
passed on Ubuntu with Python 3.9 and 3.13 and on macOS with Python 3.13.
The local suite ran 2,006 tests with 40 skips. On an M1 Ultra, direct,
indirect and mixed dispatches produced correct output and preserved timing.
Only the direct run reported a group count.

The [dispatch regressions](../../tests/test_optimization_effectiveness.py),
[search tests](../../tests/test_optimization_coordinator.py) and
[sampling tests](../../tests/test_sampling.py) cover these failure cases.
The [assembly test](../../tests/test_multilanguage_seams.py) also checks that
without `llvm-mca`, the CLI can identify the compiled function while returning
exit code 2 and withholding the cycle estimate.

The manual `known-speedups` benchmark did not run. Measuring a performance
gain requires a separate benchmark. Automated parameter sweeps and calibration
against hardware timings remain open work.
