# Cup Stacking evaluation on CPU

This wrapper runs the [course store CLI](../store.py) in the general Python
environment. It consumes a completed local LeRobot v3 dataset and the JSONL
files produced by [rollout.py](../rollout.py). It never launches Isaac Sim,
runs a policy or changes the official evaluator.

## Fixed Object Poses requirement

[The spec](../../my_specs/object_pose.ttl) measures initial x and y in metres
relative to the environment origin. The [public evaluation file](../../eval/cup_stacking_eval.py)
offsets each nominal coordinate by up to 0.10 m.

| Cup | Nominal (x, y) | x bounds | y bounds | Grid | Minimum per cell |
| --- | --- | --- | --- | --- | --- |
| Blue | (8.90, 6.48) | 8.80–9.00 | 6.38–6.58 | 4 × 4 | 2 |
| Pink | (9.10, 6.48) | 9.00–9.20 | 6.38–6.58 | 4 × 4 | 2 |

Each 5 cm cell can expose a local gap while leaving room for repeat examples
at a budget of about 50 successful demonstrations. A balanced dataset would
average 3.125 starts per cell per cup. A minimum of two distinguishes single
examples from repeat coverage. Meeting the minimum requires at least 32
episodes because each episode contributes once to each grid. Random sampling
may require more. The reset resamples pairs closer than 11 cm, and filtering
for successful demonstrations can further change the distribution. The grids
measure each cup separately and say nothing about coverage of all cup pairs.

The store uses each demonstration's first recorded frame. Rollout uses
positions immediately after reset. Indices start at zero, with i along x
and j along y. An interior edge belongs to the higher index and the outer
maximum belongs to the last cell. Keep the spec fixed across experiments,
even when the store suggests extending the area.

## Reproduce a comparison

Run from the repository root. Set the four example paths to the two frozen
training datasets and their corresponding completed public rollout logs.
Use the actual planned trial count per seed for `N`. Each `--output` must
name a new directory. Keep development and held-out results separate.

```bash
PY="$PWD/.venv/bin/python"
D1=datasets/local/cups-E1
D2=datasets/local/cups-E2
L1=outputs/rollout/E1-seed42.jsonl
L2=outputs/rollout/E2-seed42.jsonl
N=100
OUT=outputs/cup_eval/dev-v1

"$PY" -m scripts.cup_eval verify --dataset "$D1" --output "$OUT/E1-verify"
"$PY" -m scripts.cup_eval verify --dataset "$D2" --output "$OUT/E2-verify"

"$PY" -m scripts.cup_eval compare --verification "$OUT/E1-verify" \
    --rollout-log "$L1" --expected-trials "$N" --output "$OUT/E1"
"$PY" -m scripts.cup_eval compare --verification "$OUT/E2-verify" \
    --rollout-log "$L2" --expected-trials "$N" --output "$OUT/E2"

"$PY" -m scripts.cup_eval pair --baseline "$OUT/E1" --candidate "$OUT/E2" \
    --output "$OUT/E1-vs-E2"
```

For a linked worktree without its own environment, set `PY` to the main
checkout's absolute `.venv/bin/python` path and export
`PYTHONPATH="$PWD/packages/data_verification/src"` first.

- **Verify** runs official `ingest` then `verify` in a fresh store. The wrapper
  exits 0 for a completed diagnostic even when cells fall short. In that case
  the official verify exit code remains 1 in `manifest.json`, and
  `summary.json` records `"spec_met": false`. Verification errors, unexpected
  violations, stale data and invalid logs stop the workflow with a nonzero exit.
- **Compare** copies the verified store and spec, snapshots the logs and runs
  official `compare` once for all supplied files. Pass multiple files after
  `--rollout-log` for distinct seeds with the same checkpoint and environment
  count. The wrapper checks the public task, evaluation file SHA-256 and
  20-second timeout. `--expected-trials` checks the contiguous episode IDs
  against the intended positive `--eval_rounds` count, including aborts.
  The JSONL header alone cannot establish that a run finished or that timeouts
  were enabled. Keep the rollout command and use a fixed checkpoint path.
- **Pair** checks the same spec and matches trials by seed and episode ID,
  independent of line order. It checks the evaluator, timeout, environment
  count, robot base, fixed objects, both cups' logged xyz values, rect_light
  intensity and temperature, and instruction. Exact agreement is required
  before computing paired changes. Missing trials, missing factors, aborts
  or different conditions give a nonzero exit and diagnostics in `pair.json`.
  Pairing fixes both coverage groups to the baseline, so new coverage cannot
  change their membership. Run this command again in a new directory to
  compare another experiment.

## Evidence and interpretation

| File within an output directory | Contents |
| --- | --- |
| `manifest.json` | Sources, official command arguments and exit codes, status and artifact hashes |
| `object_pose.ttl`, `store/` | Frozen spec, dataset graph, findings, official PNGs under `figures/` and `figures/compare/` |
| `ingest.log`, `verify.log`, `verify.json` | Official verification transcript and full findings in the verification archive |
| `logs/`, `compare.log`, `compare.json` | Original log contents, official comparison, in-distribution IDs and collection hints |
| `report.md`, `summary.json`, `regions.csv` | Coverage, deficits, results per cup cell, pooled and per-seed rates in JSON |
| `pair.json`, `report.md` | Pairing diagnostics or matched totals, outcome transitions and baseline-defined groups |

The official success condition requires blue and pink cup centres to differ
by at most 2 cm along **each** horizontal axis and the blue cup to be
8–10 cm higher, including both endpoints. The wrapper uses the logged
outcome. Aborted trials have no outcome and are listed separately. A
finished trial is **in** when both initial cells meet the minimum. **Out**
includes both underrepresented cells and starts outside the fixed rectangles.
Never add the two cup tables to estimate total trials.

To find individual failures for video or trajectory review, query the
comparison store from the example. The output can contain two rows for
one trial when both cups started outside coverage. Use the rollout name
in `manifest.json` to recover the source file and seed.

```bash
"$PY" scripts/store.py query --store "$OUT/E1/store" \
    --query-file queries/failed_runs_not_covered.rq --format csv
```

Counts are pooled across seeds. Rates are successes divided by finished
trials, with two-sided 95% Wilson score intervals. Empty strata show N/A
(`null` in JSON). These descriptive intervals assume independent Bernoulli
trials within a group. They do not measure uncertainty in a paired difference.
A gap in coverage can motivate a new collection experiment but cannot by
itself explain a failure.

Use the store corresponding to the exact training dataset version. Inspect
any checkpoint/dataset warning in `compare.log`. The store's dataset
fingerprint tracks file paths, sizes and modification times under `meta/`
and `data/`. Keep the underlying dataset and checkpoint separately. The
archive contains neither videos nor weights. Never re-ingest or re-verify
inside an archive.

## CPU tests

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -m pytest -q scripts/cup_eval
```

Tests build synthetic Parquet shards and rollout logs. Their outcomes only
exercise the reporting pipeline.
