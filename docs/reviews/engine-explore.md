# Adversarial review of engine exploration

Reviewed the initial prototype against `02911dd`. **Do not enable it by default.** The profiler can measure work the engine performed. An alternative design, its correctness and the work it would avoid need separate evidence.

## Findings

| Risk | Counterexample or failure | Decision |
| --- | --- | --- |
| High · default compatibility | The prototype changed the installed runbook, JSON fields, findings, Markdown and terminal tables for every user. The old `gpu_bound` category still contradicted the new, weaker prose. | Add a separate, read-only `engine-explore` command and opt-in skill instructions. Keep existing report contracts and legacy interpretations intact. |
| High · false independence | Giving three roles the same ranked trace anchors all of them on the same implementation. One model can also repeat its own proposal three ways. | Write a falsifiable design from source, a reference engine or an owner before opening the ranking. Separate declared ideas, measured observations and counterarguments. The program cannot verify authorship or chronology. |
| High · incomplete evidence | With only an SSD read, the prototype described 100% of the window as GPU idle. Overlapping dispatches can sum to more than elapsed time. Neither establishes a critical path. | Report observed intervals and missing coverage. Withhold idle, causal and speedup claims. Keep native request correlation separate from dispatch counts. |
| High · search and verification | The existing optimizer operates within a fixed source scope with replay and resume identities. A layout, scheduler or caching change may invalidate the replay itself, or silently change work and output quality. | Keep exploration outside proposal generation, replay, scoring and resume. Require state/output parity and matched served tests before adoption. No generated edits or automatic promotion. |
| Medium · another ranking trap | In a 13-event probe, seven unnamed calls vanished from the ranking, four zero-duration calls had no useful timing, and two equal-duration kernels displayed as the same shortened name. Sorting selected a winner by spelling. | Account for missing names, timing and phase. Keep full names and expose ties. Grouping by name across specializations is for investigation only. |
| Medium · premature stopping | Two failures could be compile errors, a noisy control, or the same variant under different labels. Faster replay plus flat serving could also be an inactive path. | Remove the fixed two-attempt rule. Check engagement, controls and uncertainty before revisiting scope. Keep an unchanged control and allow an inconclusive result. |

## Compatibility and evaluation

Compare existing CLI outputs to the same invocations on the base revision. Test a hidden frequent dispatch, ties, overlaps, partial windows, missing GPU evidence, invalid input and a native profile with no GPU attribution. Reject plans that omit a prediction or a reason to abandon the idea. Report input hashes for repeatability. A digest cannot prove that a workload description matches the measurement.

To evaluate the mode on hardware, give both workflows the same engineering time, GPU budget and clean baseline. Include a genuine single-kernel bottleneck, a redundant layout pass and a host dependency. Freeze primary and held-out workloads before tuning. Compare time to the first reproducible served win, regressions, incorrect candidates and inconclusive runs. Verify the same model, precision, cache policy, concurrency and output semantics. More suggestions or faster replay alone do not establish better engine optimization.

## What the new command can still miss

A design can depend on an operation that leads neither ranking. In a synthetic 96-dispatch test, `reduce` led in calls (48), `matmul` led in summed duration (4.16 ms), and the proposed `pack` removal appeared in neither list. Adding `"watch_kernel": "pack"` to the plan surfaced all 32 calls (0.384 ms summed). The first test would trace the packed buffer to every consumer. Neither the counts nor the times establish a removable cost.

The critic supplies evidence-dependent checks, not independent expert judgment. Matching a full name can still combine unrelated invocations. A timeline lacks verified per-request token boundaries, and a sampled engine profile lacks individual dispatch identities. Use the [workflow](../../skills/metal-xray/references/ENGINE_EXPLORE.md) to verify which measurements actually apply.

## Compatibility results

On Linux, all 35 existing subcommand help outputs matched the clean base byte for byte. The top-level help gains the new command. All 24 comparisons of `stream-analyze` output, error stream and exit code also matched (four synthetic event sets, with and without a window, in JSON, Markdown and table formats). These comparisons cover representative inputs. They do not verify Metal execution on Apple Silicon.

The Linux run of all test modules referencing `metal_xray` passed 860 tests and skipped 182 for platform, toolchain or fixture availability. The ten new offline tests include cases for untimed calls, unknown phases and watched operations below both rankings. The initial run named test modules on the command line, which triggered a workload detector matching `llmprobe`. The detector test passed in isolation and the suite passed with the module list loaded inside Python. No detector code changed.
