# Metal X-Ray and CPU X-Ray review

December 11, 2026 · [Reviewed commit d2a2cda](https://github.com/jasontitus/metal-xray/commit/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2)

**Recommendation (at reviewed commit `d2a2cda`; all 16 items resolved on `main`)**  Fix CPU confirmation, export integrity and input protection first. At snapshot `d2a2cda`, a green suite permitted a wrong held-out answer and an untested patch to receive a shipping verdict, and the Metal reflection and llmprobe findings were blockers for conclusions drawn from those reports.

## Fix checklist

The source links point to the reviewed commit (`d2a2cda`). All 16 fixes are landed and covered both by the [standalone checks](review_probes.py) and by the permanent CI suite [`tests/test_review_2026_12_11.py`](../../../tests/test_review_2026_12_11.py). See [verification and reproduction](#verification-and-reproduction) for commands.

**High priority**

- [x] [1. Reject held-out stdout mismatches before timing.](#1-a-failed-held-out-comparison-can-still-produce-ship_ready) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [2. Require semantic verification for every case and report its scope.](#2-semantic-verification-covers-only-the-primary-input) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [3. Bind exported patches, digests and evidence tiers to the confirmed candidate.](#3-the-pr-dossier-can-ship-a-different-patch-from-the-confirmed-one) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [4. Protect original input files before the first workload run.](#4-destructive-workloads-are-detected-after-the-first-run) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [5. Check every member of a timing batch.](#5-automatic-batching-hides-incorrect-outputs) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [6. Use matching Metal language versions and compile options for AIR and reflection.](#6-metal-reflection-can-measure-a-different-shader-from-air) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)

**Medium priority**

- [x] [7. Include pipelines with default constants when ranking capture usage.](#7-capture-selection-can-prefer-a-rarely-used-specialization) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [8. Recognize fully specialized conditional buffer bindings.](#8-materialized-conditional-bindings-still-fail-the-ranking-check) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [9. Compare matching llmprobe context sizes and model identities.](#9-llmprobe-can-report-a-2-gain-when-every-measured-size-is-identical) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [10. Match C dispatch arithmetic or reject ambiguous expressions.](#10-dispatch-arithmetic-differs-from-c) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [11. Preserve requested timeline boundaries when calculating utilization.](#11-stream-window-reporting-drops-idle-time-at-both-edges) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [12. Preserve unrelated tracked edits during rejection rollback.](#12-rejection-rollback-can-discard-concurrent-tracked-edits) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)

**Additional gaps**

- [x] [13. Separate bank conflict hints from unverified cost penalties.](#13-bank-conflict-scoring) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [14. Invalidate persistent picks when the runner verification contract changes.](#14-picking-across-runner-updates) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [15. Supply workload data in the Metal skill's diff-test example.](#15-skill-example) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)
- [x] [16. Return a nonzero status for interrupted diff-test runs.](#16-interrupted-diff-test-exit) · [54f0282](https://github.com/jasontitus/metal-xray/commit/54f02822b91de5335e107e5937b473a1ebe268e9) · [test_review_2026_12_11.py](../../../tests/test_review_2026_12_11.py)

## High priority

### 1. A failed held-out comparison can still produce SHIP_READY

[autopilot.py L3238–3287](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L3238-L3287) · [final verdict L3368–3391](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L3368-L3391)

**Reproduced.** A compiled C candidate returned 1 on the primary input and 500 on a held-out input whose expected answer was 1. With relative tolerance 0.00001 the report contained the correct numeric error and simultaneously returned `parity_ok=true`, `HELD_OUT_FASTER` and `SHIP_READY`. The fixture supplies a passing timing result to isolate the verdict logic. The executables and stdout comparison are real.

The code initializes `files_ok=True`, skips file checks when the stdout comparison fails, then assigns `ho_parity = files_ok`. Exact mode gets a second chance to detect deterministic stdout differences during timing. Tolerance mode disables that digest.

**Fix**  Combine both results, stop before timing on either failure, and make a recorded parity error disqualify the final verdict in both evidence tiers. Test both numeric and byte mismatches with an assertion that ABBA never starts for the failed case.

### 2. Semantic verification covers only the primary input

[autopilot.py L2950–2956](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L2950-L2956) · [L3081–3121](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L3081-L3121) · [L3238–3265](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L3238-L3265)

**Reproduced.** With `--allow-different-output`, a verifier that accepts only 1 ran on the primary output. The held-out answer of 500 went unchecked, and the same controlled timing fixture yielded `SHIP_READY` with correctness mode `byte_exact`. Confirmation also hardcodes `verify_cases=False` for recorded cases. A whitespace-only verification string passes the confirmation presence check, unlike iteration.

**Fix**  Require a nonblank verifier. Run it for each primary, recorded and held-out case before deleting outputs, and supply the case arguments and file paths. Record a semantic verification mode and per-case results. Where an oracle cannot cover a case, withhold the shipping verdict.

### 3. The PR dossier can ship a different patch from the confirmed one

[pr_dossier.py L176–215](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/pr_dossier.py#L176-L215) · [L337–371](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/pr_dossier.py#L337-L371) · [promotion L2332–2347](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L2332-L2347)

**Reproduced.** After promoting and confirming a fixture containing `1.0000001`, I edited the working source to `500.0` without rebuilding it. The exported patch contained `500.0` and its summary still said `SHIP_READY`. The exporter prefers a live Git diff over the saved patch and checks staleness against the incumbent binary hash. A new edit to any file in the iteration history can enter the export.

Two related evidence errors surfaced. Path replacement rewrites source literals in the patch, while `patch_sha256` hashes the original string. I reproduced a digest mismatch and a path literal becoming `<cwd>/docs`. The notes also claim hardware PMU verification even for CPU-time-only or unconfirmed reports.

**Fix**  Bind confirmation to the exact patch digest, base commit, and binary hash. Export the verified bytes unchanged and hash the file actually written. Redact prose separately and flag sensitive patch content for review. Derive the evidence description from the recorded tier.

### 4. Destructive workloads are detected after the first run

[autopilot.py L1725–1755](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L1725-L1755) · [recorded cases L1499–1527](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L1499-L1527) · [held-out cases L3207–3216](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L3207-L3216)

**Reproduced in a disposable directory.** I ran a small wrapper around gzip on a scratch text file. Hunt raised the intended deletion error, but only the compressed file remained. The baseline is frozen while ordinary positional inputs are still live. For tools that overwrite data in place, recovery may be impossible.

**Fix**  Reject known destructive modes before launch, run destructive or unknown workloads on disposable copies of declared inputs, and state the limits of path detection for arbitrary commands. Add a test that verifies the original bytes still exist after refusal. In the meantime, use disposable inputs and keep-original flags.

### 5. Automatic batching hides incorrect outputs

[profiler.py L700–717](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/profiler.py#L700-L717) · [L1063–1078](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/profiler.py#L1063-L1078) · [L1218–1226](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/profiler.py#L1218-L1226)

**Reproduced without mocked timing.** A candidate alternating bad and good stdout triggered `TIMED_OUTPUT_CHANGED` with batch size 1. With batch size 2, all six calls completed and the result had `ok=true` despite three bad outputs. This experiment demonstrates missed mismatches, without establishing a speedup. Each member reuses the same stdout path, which the outer loop hashes only once per batch. Short workloads enable batching automatically.

**Fix**  Validate every member's output after execution and before the next member overwrites it. Include the failing member index. Extend the same protection to declared output files. Keep validation time outside the recorded process duration.

### 6. Metal reflection can measure a different shader from AIR

[cli.py L139–155](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/cli.py#L139-L155) · [autotuner.py L618–626](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/autotuner.py#L618-L626) · [metal_runner.mm L292–302](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/native/metal_runner.mm#L292-L302) · [trace analysis L473–482](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/trace_analyzer.py#L473-L482)

**Reproduced on local Apple Silicon.** The fixture [version.metal](version.metal) selects the threadgroup array size using `__METAL_VERSION__`. AIR compiled for Metal 3.1 reports 512 bytes. Reflection without an explicit version reports 4,096 bytes. Passing Metal 3.1 directly to the runner restores 512 bytes. Metal 3.2 gives 4,096 bytes. The combined report still allowed ranking, and the cost model prefers the reflected value.

**Fix**  Thread the effective language version and relevant compiler options through reflection and compare the returned compile options. Identify the actual reflection device separately from the requested target profile. Withhold mixed estimates on a mismatch or failed reflection.

## Medium priority

### 7. Capture selection can prefer a rarely used specialization

[trace_analyzer.py L118–170](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/trace_analyzer.py#L118-L170)

**Reproduced.** Ten dispatches used the default pipeline with an empty constants array. One dispatch used the same function with constant 0 set to true. The decoder selected true because it filters empty arrays before comparing usage. Pipelines with unsupported types can also disappear or be partially decoded.

**Fix**  Rank all pipelines, including explicit empty sets, before decoding. Distinguish absent optional values from unsupported encodings. Preserve pipeline IDs, counts and alternative specializations in reports, and surface ties or ambiguity. A dispatch count alone cannot establish GPU time share.

### 8. Materialized conditional bindings still fail the ranking check

[air_analyzer.py L466–487](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/air_analyzer.py#L466-L487) · [L2865–2871](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/air_analyzer.py#L2865-L2871) · [cli.py L157–184](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/cli.py#L157-L184)

**Reproduced.** The fixture [k.metal](k.metal) uses a conditional buffer. After `--fc 0=true`, the compiler succeeded, the application record showed the value, and no unresolved constant was listed. The full JSON command still exited 2, claiming unresolved constants. The global regex treats the remaining `function_constant(flag)` binding attribute as an unresolved declaration. Unrelated sibling constants can also block a clean kernel.

**Fix**  Distinguish declarations from conditional references. Reconcile the selected kernel's reachable AIR metadata with compiler preprocessing, retaining a conservative result for genuinely unavailable evidence. Cover true, false, partial, and clean sibling cases.

### 9. llmprobe can report a 2× gain when every measured size is identical

[llmprobe_runner.py L345–360](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/llmprobe_runner.py#L345-L360) · [L612–683](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/llmprobe_runner.py#L612-L683) · [L822–829](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/llmprobe_runner.py#L822-L829)

**Reproduced with synthetic report data.** Both arms had 100 tokens/s at 4K and 50 at 16K. With no top-level decode statistic, reversing just the rung order produced a headline 2× while both matched rows showed 1×. The fallback uses the first rung independently in each pass. The summary counts valid headline samples but does not enforce matched rungs or model identity, and individual rung ratios can use incomplete arms.

**Fix**  Pair by stable model, scenario, token count and pass identity. Refuse or omit a headline if either arm lacks comparable data. Display missing per-rung samples explicitly.

### 10. Dispatch arithmetic differs from C

[cost_model.py L110–165](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/cost_model.py#L110-L165) · [diff_tester.py L360–388](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/diff_tester.py#L360-L388)

**Reproduced against compiled C.** The parser truncates division toward zero but uses Python remainder and operator precedence. Those values feed dispatch sizes and buffer extents.

| Expression | N | C | X-Ray |
|---|---:|---:|---:|
| `((N-1)%32)+32` | 0 | 31 | 63 |
| `N & 1 == 0 ? 32 : 64` | 2 | 64 | 32 |

**Fix**  Implement remainder using the same truncated quotient as division. Parse C precedence explicitly or reject ambiguous expressions and require parentheses. Compare boundary cases against a compiled reference.

### 11. Stream window reporting drops idle time at both edges

[stream_xray.py L169–205](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/stream_xray.py#L169-L205) · [L458–480](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/stream_xray.py#L458-L480)

**Reproduced.** A trace spanning 4.3 seconds with one 100 ms GPU pass inside the requested interval from 1 to 3 seconds reported a 100 ms window and 100% busy. The requested interval contains 5% observed GPU work. Clipping retains event spans but drops the window boundaries, then the analyzer reconstructs a new window from surviving events.

**Fix**  Pass the requested bounds, clipped to trace coverage, through both input paths. Count unobserved edge gaps explicitly. If only the occupied span can be reported, label that denominator and avoid inferring that the entire slice was GPU-bound.

### 12. Rejection rollback can discard concurrent tracked edits

[autopilot.py L2063–2090](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L2063-L2090) · [L2295–2300](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L2295-L2300) · [L2324–2331](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/cpu_xray/autopilot.py#L2324-L2331)

**Static review.** The optional `--revert-on-reject` checks cleanliness at hunt start and an unchanged HEAD. It then resets the entire index and checks out all tracked files. An unrelated change made during a long benchmark after the candidate patch was captured can be lost without appearing in that patch. The promoted patch is checked for applicability only after those operations. This finding comes from code inspection only.

**Fix**  Prefer an isolated worktree. Otherwise compare the current tracked state against the recorded candidate, preflight the full restoration, and refuse on drift. Test an unrelated staged and unstaged edit arriving during a benchmark.

## Additional gaps

### 13. Bank conflict scoring

[AIR analysis](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/air_analyzer.py#L2955-L2971) flags even the one-dimensional, adjacent-lane array in `version.metal` based on its length. The [cost model](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/cost_model.py#L447) multiplies both [memory and compute estimates](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/cost_model.py#L583-L603) by 1.28. Keep the layout hint separate from numerical penalties until access stride supports it. The review did not measure hardware bank conflicts.

### 14. Picking across runner updates

[Device identity](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/pick.py#L150-L186) uses the runner fingerprint for in-process memoization but leaves it out of the persistent [cache key](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/pick.py#L240-L264). A runner correctness fix with the same compiler, SDK and GPU can keep serving an old winner. Include a versioned verification contract or runner source digest and validate returned provenance before caching.

### 15. Skill example

The [Metal runbook](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/skills/metal-xray/SKILL.md#L66) omits `--workload` and `--cases`. I confirmed the example stops at [seed validation](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/diff_tester.py#L327-L330). Add a concrete workload, dispatch and ABI where needed. The CLI's default absolute and relative tolerances are both 0.01, so name the intended parity mode.

### 16. Interrupted diff-test exit

The [timing interruption path](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/diff_tester.py#L473-L475) returns `ok=false` and `parity_passed=true`. The [CLI](https://github.com/jasontitus/metal-xray/blob/d2a2cdae1cf32d9fd0eac6caed0147f67c0034e2/src/metal_xray/cli.py#L317-L318) checks only the latter. Give interruption a nonzero status so automation can distinguish an incomplete run from success.

## Verification and reproduction

The local run used Python 3.13 on Apple Silicon with native CPU and Metal access.

| Check | Outcome |
|---|---|
| Repository unittest discovery | 1,940 run, 78 skipped, no failures |
| Five affected test modules at d2a2cda | 79 passed |
| Decoder and related modules with temporary Capstone 5.0.9 | 93 run, 7 skipped, all 42 formerly skipped decoder checks passed |
| Independent [regression probes](review_probes.py) | Nine tests produced ten failing assertions on d2a2cda, including two dispatch subcases |

The follow-up runs overlap discovery. Thirty-six local skips remain, including Linux, x86, Valgrind and engine-specific integration fixtures. No cross-generation timings, live model serving comparison, or performance gains are claimed. The review focused on correctness decisions, reproducibility, data protection, and trace interpretation. It does not establish complete path coverage.

Run the probes from the repository root (`PYTHONDONTWRITEBYTECODE=1` avoids leaving `__pycache__` in this directory). They failed on the reviewed commit `d2a2cda` and now pass on `HEAD` alongside [`tests/test_review_2026_12_11.py`](../../../tests/test_review_2026_12_11.py) in `.github/workflows/tests.yml`. The CPU confirmation probes use the project's test helper, temporary directories, a C compiler, Git and Make.

The first two commands run all Python probes and then a single example. The Metal commands reproduce findings 6 and 8 on Apple Silicon with the Apple Metal toolchain (pass `--chip local` with `--reflect-pso` on non-M2 Macs, since cross-family `--chip m2_pro --reflect-pso` intentionally withholds PSO limits and exits `2` with `DEVICE_MISMATCH`):

```sh
REVIEW=docs/reviews/2026-12-11
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3.13 "$REVIEW/review_probes.py" -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3.13 "$REVIEW/review_probes.py" ConfirmationChecks.test_tolerance_rejects_wrong_held_out_answer

PYTHONPATH=src python3.13 -m metal_xray.cli analyze "$REVIEW/version.metal" \
  --offline --function k --chip local --reflect-pso --summary

PYTHONPATH=src python3.13 -m metal_xray.cli analyze "$REVIEW/k.metal" \
  --offline --function k --chip m2_pro --fc 0=true
```

The held-out and export tests replace timing with the project's passing ABBA fixture and explicitly waive file-access tracing to isolate confirmation logic. They exercise compiled programs and real files. The llmprobe, timeline and capture tests use synthetic inputs. A future implementation that explicitly rejects ambiguous inputs may require corresponding assertions for a refusal outcome.

[GitHub Actions run for d2a2cda](https://github.com/jasontitus/metal-xray/actions/runs/48908976586) · Both Ubuntu jobs and the macOS job passed. The timing corpus is a manual job and was skipped.
