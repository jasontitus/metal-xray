# Metal X-Ray Workflows Beyond `pick`

## Edge-case correctness: `diff-test`

Runs baseline and candidate on aligned and odd-tail shapes with poisoned outputs, so a candidate that skips a
tail or writes past the end is caught. Shapes are symbolic; give the exact output extent.

```bash
./scripts/metal-xray diff-test --baseline ref.metal --candidate cand.metal --function rms_norm \
  --dims M,N --output-elements 'M*N' --buffer-elements '{"0":"M*N","1":"N"}' \
  --workload '{"M":5,"N":37,"eps":0.00001}' \
  --params-abi '[{"name":"M","metal_type":"uint"},{"name":"N","metal_type":"uint"},{"name":"eps","metal_type":"float"}]'
```

Zig sources take `--baseline-zig-symbol` and `--candidate-zig-symbol`.

## Using a pick inside an engine

```python
from metal_xray.pick import read_pick
entry = read_pick("my_kernel.shape8.json")   # None, or {"winner": "...", "variants": [...], ...}
```

`read_pick` returns `None` when this device has no valid pick, so the engine keeps its shipped default. The
pattern used in Sushi (`perf/qwen4-hc-d8-pick`): compile both variants as named kernels, settle the choice
before the pipeline is sealed (cached pick, then a shipped pick file, then a live bit-exact probe), and keep
the choice for the process lifetime. Copy `~/.metal-xray/pick.json` between machines freely: keys include the
device identity, so a foreign pick is never used.

## Capturing real engine dispatches

Records the exact dispatches a running engine issues (buffers, constants, launch sizes) and replays them byte
for byte, for kernels that are hard to reproduce standalone. Works on a copy of the source.

```bash
./scripts/metal-xray capture-prepare /path/to/mlx --backend mlx --output /tmp/mlx-overlay
./scripts/metal-xray capture-prepare /path/to/sushi --backend sushi-cooler --output /tmp/cooler-overlay
```

Apply the overlay to a separate build tree and build normally. Unknown source revisions are refused. Then
either capture a finite command or a served request:

```bash
./scripts/metal-xray capture-run --backend mlx --output results/capture \
  --match my_kernel --dispatches 2 --max-bytes 67108864 -- /path/to/instrumented-workload
./scripts/metal-xray engine-capture engine.json --output results/owned-capture
./scripts/metal-xray capture-validate results/capture/capture
./scripts/metal-xray capture-replay results/capture/capture --candidate-source cand.metal --pipeline <PIPELINE_ID>
```

`engine.json` names `engine` (`mlx-serve`, `omlx`, `mtpmlx`, `sushi`), `backend`, `launch.argv`, `base_url`,
`model`, one `request`, and `capture` (`match`, `dispatches`, `max_bytes`, optional `phase`:
`prefill`/`decode`). See the repository README, "Owned engine requests".

Capture adds copies, barriers and a fence: **capture timings are not production timings.** Use capture for
correctness and replay, not speed.

## Served acceptance

`engine-benchmark manifest.json --output <new dir>` builds both arms from receipts and runs A/A controls,
thermal and drift gates, output and token-work matching, and a fresh confirmation. Only its verified verdict
is an engine-level speedup; a completed run may correctly report no gain.

## Controlled GPU experiments

- `abba request.json --host local --rounds 5`: correctness-checked two-candidate timing with A/A controls.
- `experiment manifest.json --output <new dir>`: frozen representative cases, one selection, fresh confirmation.
- `counters request.json`: GPU counter sets as a separate diagnostic dispatch, never acceptance timing.
