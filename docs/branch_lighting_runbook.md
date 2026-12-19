# Branch Worklog — Cup Stacking Lighting Study

Operating notes for the `b_B123015003` branch so that a later session can pick
up without re-deriving decisions.  Paper design and results live in the
report; this file records the working configuration and commands.

## 1. Branch scope

- **Task:** Cup Stacking (`HCIS-CupStacking-SingleArm-v0`), Entry Level.
- **Main factor:** lighting (`rect_light` intensity and color temperature,
  STAR-Gen Image Augmentations / V-AUG).
- **Secondary factor:** a wide-position sample batch (to add some coverage of
  the public evaluation position boxes while keeping lighting focus primary).
- **External baseline dataset:** `etracs14/phyai26-cs`, revision
  `95cfff3244942e420df04803f393ba3a6d5db872` (attr. third-party; not our data).
  - Baseline ACT pretrain subset: **80 episodes**, fixed sampling seed and
    episode-index list to be recorded when sampled.
  - Baseline replay for fine-tune: **16–24 episodes** sampled from those 80.
  - No official "baseline dataset" is shipped by the course; "recording
    defaults" below refers to this repository's task config defaults (which
    PHYAI26-cs happens to match).

## 2. Recording defaults (unchanged base task)

From `packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py`:

- blue cup init `(8.95, 6.52, 1.0)`; pink cup init `(9.07, 6.43, 1.0)`
- blue offsets x/y `(-0.05, 0.05)`; pink offsets x/y `(0.02, 0.05)`;
  `min_distance=0.11`
- lighting: intensity `4500–5500`, color temperature `5300–5900 K`
- task text reference weights `name 0.99 / color 0.01`
- episode length 20 s; success xy ≤0.02 m, z offset 0.08–0.10 m

Public evaluation (`eval/cup_stacking_eval.py`) differs and is **not**
changed by recording profiles:

- blue init `(8.90, 6.48, 1.0)`, pink init `(9.10, 6.48, 1.0)`, both ±0.10 in x/y
- lighting `2500–8000`, `3000–6500 K`
- reference weights `name 0.5 / color 0.5`
- same success check, 20 s, robot/camera/action contract

## 3. Branch-only collection profiles

Implemented in
`packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_branch_env_cfg.py`
and registered in `cup_stacking/__init__.py`; mapped to `CupStackingStateMachine`
in `scripts/datagen/generate.py`.  The original `cup_stacking_env_cfg.py` and
all `eval/*` files are **untouched**.

| Task id (for `generate.py --task`) | Intensity | Color temp | Positions / text |
|---|---:|---:|---|
| `HCIS-CupStacking-LightLowWarm-SingleArm-v0` | 2500–3500 | 3000–4000 K | recording defaults |
| `HCIS-CupStacking-LightLowCool-SingleArm-v0` | 2500–3500 | 5500–6500 K | recording defaults |
| `HCIS-CupStacking-LightHighWarm-SingleArm-v0` | 6500–8000 | 3000–4000 K | recording defaults |
| `HCIS-CupStacking-LightHighCool-SingleArm-v0` | 6500–8000 | 5500–6500 K | recording defaults |
| `HCIS-CupStacking-WidePosition-SingleArm-v0` | 4500–5500 | 5300–5900 K | wide position boxes; recording default text |

Wide-position boxes are implemented as offsets from the base init poses and
match the public eval boxes:

| Object | Init (base) | Sampling offsets (x, y) | Actual sampled box |
|---|---|---|---|
| `blue_cup` | (8.95, 6.52) | x `(-0.15, 0.05)`, y `(-0.14, 0.06)` | x `8.80–9.00`, y `6.38–6.58` |
| `pink_cup` | (9.07, 6.43) | x `(-0.07, 0.13)`, y `(-0.05, 0.15)` | x `9.00–9.20`, y `6.38–6.58` |

`min_distance=0.11` as in eval.  Implementation replaces reset event
`events.domain_randomize_1` (light) or `_0` (positions) after the base
`__post_init__`; base defaults remain unchanged.

Target counts (to confirm with collected data):
- lighting corners: 8–10 episodes each → **32–40 episodes total**
- wide-position: count/settings to be fixed in collection notes (some samples)
- baseline subset: 80 eps from PHYAI26-cs; replay 16–24 eps for Option B fine-tune

## 4. Collection commands

Run in the **simulator environment** on the L40S host (see `AGENTS.md` for
access rules; never commit credentials/host details):

```bash
cd ~/physical-ai26-course-project
source scripts/sim_env.sh
export PYTHONUNBUFFERED=1

python scripts/datagen/generate.py \
  --task <TASK_ID_FROM_TABLE> \
  --num_demos 10 --seed <seed> \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id <HF_USER>/<dataset_name>
```

- `--enable_cameras` is required; `--headless` is fine for the state machine
  (no GUI needed). For VNC preview, omit `--headless` and use `DISPLAY=:1`
  (TurboVNC) — confirm the display with the user's VNC session.
- `--num_demos` = attempts, not saved successes. The state machine only saves
  successful attempts. Always record the seed and command used.
- Do **not** `kill -9` a recording process; Ctrl+C / SIGINT only.
- After collecting, inspect with the dataset visualizer or dump sample frames,
  then run `scripts/store.py ingest` and verify with the V-AUG spec.

## 5. Verification and evaluation plan

- Our own data will be verified with a copy of
  `specs/cup_stacking/image_augmentation.ttl` in `my_specs/` (fill TODOs;
  planned range 2500–8000 / 3000–6500 K, grid and min-per-cell to be finalised
  after collection).  Keep shipped specs unchanged.
- Official public eval: `scripts/rollout.py --task=eval/cup_stacking_eval.py`.
- Branch-only eval files (copies, never overwriting official eval):
  - lighting-controlled eval (fixed positions/reference weights, wide lighting)
  - wide-position eval / lighting × position analysis
- Always log: dataset repo + HF revision, checkpoint revision, seed, eval
  rounds, and rollout log filename.
- No W&B; preserve stdout logs and plot loss curves locally.

## 6. Progress log

| Date (2026) | Event |
|---|---|
| 12-19 | Remote install-gen / install-sim finished; smoke test 2/2 Cup Stacking recordings; `store.py ingest` OK |
| 12-19 | README + AGENTS.md written and pushed to `b_B123015003` (`f333822`) |
| 12-19 | Branch collection profiles added (`f0ac9e1`) |
| 12-19 | Headless pilot: 1 attempt per profile (seeds 101–105). low-warm, low-cool, high-cool, wide-position all 1/1 success; high-warm 0/1 (attempt failed, no exception). Re-ran high-warm with 2 attempts at seed 103: 1 fail + 1 success (saved 1 episode). |

### Pilot details (remote `glows@tw-07.access.glows.ai`, logs in `~/pilots/`)

| Profile | Dataset folder | Seed | Result | First-frame light (I, T) |
|---|---|---:|---|---|
| LightLowWarm | `datasets/glows/pilot-light-low-warm` | 101 | 1/1 success | `[2784.95, 3649.55]` |
| LightLowCool | `datasets/glows/pilot-light-low-cool` | 102 | 1/1 success | `[2682.34, 5805.22]` |
| LightHighWarm | `datasets/glows/pilot-light-high-warm` | 103 | 0/1 failed | — |
| LightHighWarm (retry) | `datasets/glows/pilot-light-high-warm-b` | 103 | 1/2 success (1 failed, 1 saved) | expected 6500–8000 / 3000–4000 |
| LightHighCool | `datasets/glows/pilot-light-high-cool` | 104 | 1/1 success | `[7856.72, 6481.78]` |
| WidePosition | `datasets/glows/pilot-wide-position` | 105 | 1/1 success | `[5324.54, 5462.87]` (recording default light) |

- All saved pilot episodes are 595 frames (9.9 s), task text is the by-name
  form, and the light values are inside the intended corner ranges.
- WidePosition pilot first-frame: blue `(9.0039, 6.4114, 0.9666)`, pink
  `(9.1085, 6.4620, 0.9641)` — inside the eval position boxes (the few-mm
  settling drift from the base pose + offset is the same magnitude as seen in
  PHYAI26-cs).
- State-machine attempts are not 100% successful even with recording
  defaults; budget extra attempts (`--num_demos` > target saved episodes) and
  check the successful count before stopping.
- Pilot datasets are disposable (`glows/pilot-*` on the remote machine); do
  not upload them as final data.

## 7. Open items

- [x] Run pilot for all 5 profiles and record outcomes
- [ ] VNC/GUI visual check of pilot frames (optional; inspect via dataset
      visualizer or run one non-headless pilot on `DISPLAY=:1`)
- [ ] Decide final seed list and exact batch counts (lighting + wide-position)
- [ ] Collect lighting corners and wide-position samples, upload to HF
- [ ] Finalize V-AUG spec values and run verify
- [ ] Sample 80 eps from PHYAI26-cs; train baseline ACT
- [ ] Build fine-tune mix (special lighting + replay + wide position) and run
- [ ] Official and branch evals, plots, report tables
