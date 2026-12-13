# Engine exploration

Use this workflow when requested. It is an offline review before choosing a target or between bounded runs. The architect, profiler and critic are perspectives. The CLI runs no models, agents, builds or benchmarks.

## 1. Propose an alternative before opening rankings

Trace one request through the scheduler, model, KV state, dispatches and sampling. Start from the engine source, a reference implementation or a design offered by an engine owner. Ask which work could disappear even if every shader were perfect. Consider an alternative algorithm, layout, cache policy or scheduling decision. If you already saw the rankings, disclose the possible anchoring.

Write a scratch plan using `./scripts/metal-xray engine-explore --template`. Fill it yourself using the available context. Keep prefill and decode separate. Record a measurable prediction and what would disprove it. An illustrative plan follows.

```json
{
  "version": 1,
  "workload": "Batch 1 decode at 4k context with warm KV cache",
  "served_metric": "ms per committed token, lower is better",
  "hypothesis": "The producer can write the layout consumed by the projection.",
  "experiment": "Write the target layout directly and bypass one packing pass in a scratch build.",
  "prediction": "Fewer pack calls per committed token and lower served latency with identical output.",
  "falsifier": "Another consumer requires an equivalent conversion, or paired runs resolve a latency regression."
}
```

## 2. Inspect observations

For a timeline, you may add `"watch_kernel": "pack"` to the plan using the exact kernel name from source. The report tracks that name in each phase even if it leads neither ranking. A missing match is inconclusive. Omit this field with `--profile`, which has no per-dispatch names.

Use one recording of the same workload. The default format is JSON. These invocations are alternatives.

```bash
./scripts/metal-xray engine-explore --plan design.json --timeline runs/m4-stream/timeline.jsonl --format markdown
./scripts/metal-xray engine-explore --plan design.json --profile results/profile/profile.json
```

- `--timeline` reads `sushi.timeline.v1` JSONL from `stream-profile`. Optional `--start-after` and `--end-before` are seconds relative to the trace origin. A clipped dispatch contributes one observed call and only its in-window duration. A null window uses the available events. Timing unions can overlap across categories. Missing activity provides no measure of GPU idle.
- Match numeric phase IDs to engine source. Within a phase, the report combines specializations by full kernel name before any top-N filtering. It retains ties, counts unnamed calls separately and includes zero-duration calls in counts only. Untimed and unnamed counts can overlap. Inspect concrete shapes, function constants, layers and dependencies before assuming reuse.
- `--profile` reads a successful `engine-profile` version 1 `profile.json`. Sampling can perturb latency. Request-correlated GPU observations may be missing or partial. Do not substitute a shader report or use aggregate trace duration as a request measurement.
- Input hashes identify the supplied files. Independently check workload, model, device, precision, cache state and measurement boundaries. Only normalize by tokens observed in the same phase and window. Use input tokens for prefill and committed tokens for decode.

In the JSON report, `profiler.phase_work` lists the observed dispatch groups. A null `phase` means the trace did not identify the phase. A null `summed_ns` means there were no positive timings for that name. When `timed_calls` is smaller than `calls`, the sum covers only the timed subset. Check coverage before comparing totals.

## 3. Challenge both ideas

For the example, many pack calls could be necessary for distinct layers. Follow the buffers to every consumer before changing the producer. Conversely a fast isolated matrix multiply might save little served time. If a shader takes a measured serial 4% of request time, doubling its speed saves 2% of request time with other work fixed. GPU share alone cannot supply that 4%.

Report the strongest objection to each idea, the missing measurement, and the cheapest test that would distinguish them. Choose between testing an architecture change, testing a local variant, gathering evidence or keeping the baseline. If committed work or output semantics change, stop the comparison.

For implementation work, keep the original build as the control. Test changes separately in scratch builds. Check output and state parity across steps including cache reuse. Use the [standard workflow](WORKFLOWS.md) for contention checks, kernel verification where applicable and matched served comparisons on clean builds. Recheck on a held-out workload, including memory and latency regressions. Treat noisy controls as inconclusive. Revisit the request path if the bottleneck moves or an engaged local win fails to carry over to serving.

`ok` means the review was produced. It gives no acceptance, causal attribution or speedup estimate. A graph change may require fresh captures. Never pass the exploration report off as an optimizer manifest, benchmark receipt or authorization to edit an engine.
