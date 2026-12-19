# `scripts/ops` — branch evaluation helpers

Small CPU-only utilities for the branch study; they do not start Isaac Sim or
modify official evaluation files.

## Branch controlled eval files vs official eval

These are **controlled branch eval** files, not replacements for the official
public eval and not official leaderboard scores.  Each varies one tested factor
while holding the other factors at the recording defaults (one-factor-at-a-time
ablation):

- Non-tested factors stay at recording defaults: narrow positions, lighting
  4500–5500 / 5300–5900 K, and task-text reference weights
  `{"name": 0.99, "color": 0.01}`.
- Official `eval/cup_stacking_eval.py` is different: wide positions, lighting
  2500–8000 / 3000–6500 K, and reference weights `{"name": 0.5, "color": 0.5}`.
  Report official-eval results separately and do not present branch-eval
  numbers as official scores.

Both files are copies of the official `eval/cup_stacking_eval.py` with the
same scene, robot/camera/observation/action contract, 20 s episode length,
success condition (xy ≤ 0.02 m, z offset 0.08–0.10 m), and
`gym.register` / `TASK_ID` pattern.  Use them through `scripts/rollout.py`
(which resolves the `.py` path via `simulator.tasks.external.resolve_task`):

| File | Task id | Tested factor | Positions | Lighting (intensity / temp) | Reference weights |
|---|---|---|---|---|---|
| `eval/cup_stacking_lighting_eval.py` | `Public-CupStacking-Lighting-Eval-v0` | lighting | recording defaults (blue base `(8.95, 6.52) ±0.05`, pink base `(9.07, 6.43)` `+0.02..+0.05`) | 2500–8000 / 3000–6500 K | recording defaults `name 0.99 / color 0.01` |
| `eval/cup_stacking_widepos_eval.py` | `Public-CupStacking-WidePos-Eval-v0` | object positions | public eval wide boxes (`±0.10` around `(8.90, 6.48)` / `(9.10, 6.48)`) | recording defaults 4500–5500 / 5300–5900 K | recording defaults `name 0.99 / color 0.01` |

Example (simulator environment, GPU host; official eval stays
`eval/cup_stacking_eval.py`):

```bash
python scripts/rollout.py \
  --task=eval/cup_stacking_lighting_eval.py \
  --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/<job_name>/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --headless \
  --eval_rounds=50 --seed=42 --num_envs=1
```

## `eval_stats.py`

Summarizes the per-episode JSONL logs written by `scripts/rollout.py`
(`outputs/rollout/<timestamp>.jsonl`).  It uses only the Python standard
library and reads the log format documented in `docs/rollout.md` /
`packages/simulator/src/simulator/utils/rollout_log.py`.

```bash
# Markdown to stdout
python3 scripts/ops/eval_stats.py outputs/rollout/<run>.jsonl

# JSON + Markdown files
python3 scripts/ops/eval_stats.py outputs/rollout/<run>.jsonl \
  --json /tmp/stats.json --markdown /tmp/stats.md
python3 scripts/ops/eval_stats.py outputs/rollout/<run>.jsonl --out-dir /tmp/stats

# Two same-seed logs: paired exact McNemar comparison
python3 scripts/ops/eval_stats.py outputs/rollout/<run_a>.jsonl outputs/rollout/<run_b>.jsonl \
  --out-dir /tmp/stats_pair
```

Output contents:

- Per log: status distribution, overall success rate over finished episodes
  (`succeeded + failed`), 95% Wilson score CI, and aborted episode count
  (aborted episodes are excluded from rates, bins, and pairing).
- Lighting bins: intensity and color-temperature marginal bins plus occupied
  joint bins.  Defaults: intensity `[2500,3500)`, `[3500,4500)`,
  `[4500,5500)`, `[5500,6500)`, `[6500,8000]`; color temperature
  `[3000,4000)`, `[4000,5500)`, `[5500,6500]`; out-of-range values are kept
  in an explicit `outside` bin.
- Position bins: `blue_cup` and `pink_cup` on a `4×4` grid over the public
  eval boxes (`blue x 8.80–9.00, y 6.38–6.58`; `pink x 9.00–9.20,
  y 6.38–6.58`), with an explicit `outside` cell.  Use `--position-grid N`
  to change the grid size.
- Paired comparison (only when two logs are passed): requires the same header
  `seed`, `task`, `eval_file`, and `eval_sha256`; pairs by global episode
  index and requires matching logged factors (object positions, lighting, and
  any extra factors) for every paired episode.  Impossible pairings (different
  seed/eval file/task/hash or mismatched factors) exit non-zero with a clear
  error.  Reports the `2×2` contingency table, discordant pairs, and the exact
  two-sided binomial McNemar p-value.

Malformed JSON, missing header/episode fields, invalid status/vectors,
duplicate episode indices, and inconsistent object/light names across episodes
exit non-zero with `path:line` context on stderr.  Output options `--json` and
`--markdown` must not point to the same path.

## Dataset QC helpers

CPU-only checks for our Cup Stacking datasets and attempt logs (no Isaac Sim,
no GPU, no video decoding):

```bash
# Attempt-log summary (success rate, reasons, lighting/position 4x4 grids)
python3 scripts/ops/analyze_attempt_log.py outputs/datagen/<run>.jsonl \
    --json-out /tmp/attempts.json --md-out /tmp/attempts.md --format both

# Per-episode dataset QC (frames, task form, lighting, last-frame eval condition)
python3 scripts/ops/qc_dataset.py datasets/<repo_name> \
    --json-out /tmp/qc.json --format text

# Ingest + verify against all three my_specs/*.ttl files (store in /tmp optional)
scripts/ops/verify_dataset.sh datasets/<repo_name> \
    --stores /tmp/qc_stores --name <store_name> --no-figures
```

- `qc_dataset.py` fails (exit 1) on 0 episodes, invalid task text/forms (only
  Cup Stacking name/color forms pass), task_index changes within an episode,
  frame/index or NaN problems, missing columns, or last-frame positions outside
  the eval success condition. Dataset-level errors are included in the summary.
- `analyze_attempt_log.py` reports malformed JSON, invalid UTF-8 bytes,
  non-standard NaN/Infinity values, invalid rows, and missing fields without
  crashing; `--strict` exits 1 on any data-quality issue.
- Bin edges follow `data_verification.grid` with Decimal arithmetic.
- `verify_dataset.sh` passes all three specs to one text `verify` call and never
  passes `--json` (known crash with `image_augmentation`).
