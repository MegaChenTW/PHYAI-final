# Local Cup Stacking dataset assembly

Use this CPU-only CLI for complete LeRobot v3.0 recordings of the Franka
Cup Stacking task at 60 Hz, with front and wrist video. Each assembly
appends one nonempty addition to a frozen prefix in recording order.
`--e1` always requires exactly 50 episodes (0–49). A wrong count,
duplicate trajectory, incompatible schema or failed validation stops the
command before it publishes the dataset.

## Run from the repository root

Use the general environment with LeRobot 0.4.4, PyAV and the course
`data_verification` package. In a linked worktree, set `PY` to the main
checkout's absolute `.venv/bin/python` path. Replace the example paths
with the frozen input roots and new output names. Both commands disable
CUDA and Hub access before loading the dataset libraries.

```bash
PY="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD/packages/data_verification/src"
E1=datasets/local/cups-E1
RANDOM_ADD=datasets/local/cups-random-addition
TARGETED_ADD=datasets/local/cups-targeted-addition

"$PY" -m scripts.cup_merge check --dataset "$E1"

"$PY" -m scripts.cup_merge merge --e1 "$E1" --addition "$RANDOM_ADD" \
    --expected-addition 50 --output datasets/local/cups-E2

"$PY" -m scripts.cup_merge merge --e1 "$E1" --addition "$TARGETED_ADD" \
    --expected-addition 50 --output datasets/local/cups-E3

"$PY" -m scripts.cup_merge check --dataset datasets/local/cups-E3
```

To extend a different frozen prefix, use `--baseline` and specify its exact
episode count with `--expected-baseline`. The count must be positive.
This command appends 50 episodes to a frozen 100-episode dataset.

```bash
"$PY" -m scripts.cup_merge merge --baseline datasets/local/cups-E3 --expected-baseline 100 \
    --addition datasets/local/cups-new --expected-addition 50 --output datasets/local/cups-150
```

Both modes accept `--expected-addition` to check the addition's size.
No command trims or shuffles recordings. The output path must be new and
outside both sources. Allow space for independent copies of all videos
and data, plus the local Hugging Face datasets cache.

`check` accepts a complete dataset of any size. It reads the files without
modifying them. Both commands print JSON with episode and frame totals,
tasks, the number of decoded boundary samples, the action horizon and the
number of recovered cup positions. Failures return a nonzero exit code.

## What the validation covers

- The CLI checks contiguous frame and episode IDs, timestamps, task text,
  feature shapes and types, metadata references and shard boundaries.
  It rejects repeated exact sequences of actions, states and both cups'
  positions within or across inputs. This comparison ignores labels,
  indices, lighting and colors. It cannot identify near-duplicates or
  decide whether a demonstration succeeded.
- The prefix's data and episode Parquet files retain their original bytes.
  Each source MP4 has a byte-identical copy. The CLI remaps each camera's
  file references separately and keeps timestamps relative to that file.
  It checks SHA-256 digests, packet counts and presentation times for all
  videos. It decodes the first and last samples of every episode with
  `LeRobotDataset(video_backend="pyav")`, checking both images, state,
  task and all 100 action steps including terminal padding.
- An independent comparison against the source columns checks every action,
  state, cup position and other frame feature. The addition gets global
  frame and episode offsets. Tasks keep their prefix IDs. New labels
  receive consecutive IDs in addition order. The CLI uses LeRobot's
  `get_feature_stats` for changed indices and `aggregate_stats` for the
  combined statistics, including sample-weighted quantiles. It validates
  numeric moments against frame data and keeps each camera's original
  pre-compression statistics and sample count.
- Official coverage ingest runs in a temporary store and must recover both
  initial cup positions for every episode. To keep the store and evaluate
  the fixed grid, run [cup_eval](../cup_eval/README.md) separately.

```bash
"$PY" -m scripts.cup_eval verify --dataset datasets/local/cups-E3 \
    --output outputs/cup_eval/E3-verify
```

The merge builds a private directory beside the destination and renames
it after validation and a second hash check of both sources. The new
`merge_manifest.json` records local source paths, half-open episode and
frame ranges, shard remapping, file hashes, ordered trajectory hashes and
check results. Compare the complete `e1` sections across E2 and E3 to
confirm a shared baseline. With `--baseline`, the first section is named
`baseline` and has the same fields. Running `check` on a merged dataset
verifies its files and trajectory order against that manifest without
requiring the original source directories.

## CPU tests

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    "$PY" -m pytest -q scripts/cup_merge
```

Tests create small synthetic MP4s and independent data, metadata and camera
shards in temporary directories. They exercise task remapping, unequal
episode lengths, 595-frame action windows, source integrity and failures
before publication. The pinned TorchVision version warns about future
removal of its PyAV backend.
