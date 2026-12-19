# Physical AI 2026 Final Project — Cup Stacking (Lighting Branch)

Our repository for the **Robot Learning from Evaluation Feedback** course project
(NYCU / TAICA Physical AI, Fall 2026), Entry Level.

- **Task:** Cup Stacking — `HCIS-CupStacking-SingleArm-v0`
- **Evaluation file:** `eval/cup_stacking_eval.py` (graded episode length: 20 s)
- **Working branch:** `b_B123015003` (shared base branch: `main`)
- **Repository:** `MegaChenTW/PHYAI-final`
- **Focus:** lighting-condition generalization with ACT, using the public
  `etracs14/phyai26-cs` dataset as an external baseline

## Overview

The course project is an end-to-end robot-learning pipeline:

```
record demonstrations → inspect & verify dataset → train policy
        ↑                                                 ↓
        └──────── diagnose gaps ← compare with rollout ← evaluate
```

We use the repository's scripted state machine
(`scripts/datagen/generate.py`) in headless mode with
`--enable_cameras --record --use_lerobot_recorder` to collect LeRobot v3
datasets, verify them with the OWL/SHACL verification store
(`scripts/store.py`), train an ACT policy with LeRobot (`lerobot-train`), and
evaluate/roll out with `scripts/rollout.py`.

The repository's existing guides remain in `docs/` (setup, data collection,
verification, training, rollout, and the upstream guides). This README
describes **our** project and working setup.

## Provenance and attribution

- This working copy was imported from the course template
  [`HCIS-Lab/physical-ai26-course-project`](https://github.com/HCIS-Lab/physical-ai26-course-project)
  at upstream commit `60e3e6ec4c347115e1da25fcbc75410c79f1bafd`
  (used under the MIT license, see `LICENSE`).
- External baseline dataset: **PHYAI26-cs** —
  [`etracs14/phyai26-cs`](https://huggingface.co/datasets/etracs14/phyai26-cs),
  revision `95cfff3244942e420df04803f393ba3a6d5db872`. It was uploaded by a
  third party (not by our team) and has no dataset card or license stated.
  We use only a fixed subset of it as an **external baseline** and clearly
  label it as such wherever it appears. We do **not** represent it as our own
  collected dataset and we cite its source and revision in the report.
- Our own demonstrations, verification specs, policies, and results are kept
  separately from PHYAI26-cs.

## Task setting (Cup Stacking)

| Item | Value |
|---|---|
| Task ID | `HCIS-CupStacking-SingleArm-v0` |
| Eval file | `eval/cup_stacking_eval.py` |
| Objects | `blue_cup`, `pink_cup` |
| Success | Blue cup centered over the pink cup within 2 cm in x and y, and 8–10 cm higher |
| Graded episode length | 20 s |
| Recording task text | by-name form 99% / by-color form 1% (repo recording default) |
| Recording lighting | intensity 4500–5500, color temperature 5300–5900 K (repo recording default) |
| Evaluation lighting | intensity 2500–8000, color temperature 3000–6500 K |
| Evaluation reference forms | name 0.5 / color 0.5 |

Rollout 的 observation/action contract 維持不變（front/wrist 640×480 RGB、
`observation.state` 9 維、`action` 8 維、60 fps），細節見 `docs/rollout.md`。

## Plan: lighting branch

### 1. Baseline policy (external data)

- From `etracs14/phyai26-cs` (381 episodes), sample a fixed **80-episode
  subset** with a recorded seed and episode-index list (stratified over the
  dataset's 2×2 lighting bins where possible).
- Train a baseline **ACT** policy on those 80 episodes.
- PHYAI26-cs is narrow by construction: all episodes use the upstream
  recording defaults (narrow positions, narrow light, one by-name task text).
  Its actual metadata and coverage gaps are documented in our analysis.

### 2. Own demonstrations: extreme lighting + some wide positions

Collect our own demonstrations with the state machine. The main variation is
**lighting**; additionally include **some wide-position samples** toward the
evaluation position range (±0.10 m per cup around the evaluation centers).

The lighting collection targets four extreme corners inside the evaluation
light range (which the baseline never sees):

| Batch | Intensity | Color temperature | Planned episodes |
|---|---|---:|---:|
| Low light, warm | 2500–3500 | 3000–4000 K | 8–10 |
| Low light, cool | 2500–3500 | 5500–6500 K | 8–10 |
| High light, warm | 6500–8000 | 3000–4000 K | 8–10 |
| High light, cool | 6500–8000 | 5500–6500 K | 8–10 |

After reviewing other forks' reports, the main target is **official eval
performance**.  Position coverage is the primary bottleneck, so the main own
dataset is **eval-aligned**: wide public-eval position boxes + eval lighting +
eval reference weights, targeting ~100–160 episodes (full-range plus lighting
corners).  The narrow-position lighting-corner profiles remain for controlled
lighting ablation only.

Collection-ready profiles are implemented in
`packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_branch_env_cfg.py`
and registered as branch-only task ids (the base task and all `eval/` files are
untouched):

| Task id (for `scripts/datagen/generate.py --task`) | Condition |
|---|---|
| `HCIS-CupStacking-EvalAligned-SingleArm-v0` | wide eval positions + intensity 2500–8000 / 3000–6500 K + eval reference weights |
| `HCIS-CupStacking-EvalWideLowWarm-SingleArm-v0` | wide eval positions + 2500–3500 / 3000–4000 K |
| `HCIS-CupStacking-EvalWideLowCool-SingleArm-v0` | wide eval positions + 2500–3500 / 5500–6500 K |
| `HCIS-CupStacking-EvalWideHighWarm-SingleArm-v0` | wide eval positions + 6500–8000 / 3000–4000 K |
| `HCIS-CupStacking-EvalWideHighCool-SingleArm-v0` | wide eval positions + 6500–8000 / 5500–6500 K |
| `HCIS-CupStacking-WidePosition-SingleArm-v0` | wide eval positions; recording-default light/text (controlled ablation) |
| `HCIS-CupStacking-Light*` (4 tasks) | recording-default narrow positions; light corners (controlled ablation) |

The state machine now uses the strict eval success check (xy ≤ 2 cm, z offset
8–10 cm), release height 0.172 m, longer approach/transfer phases and an
open-in-place phase before retreat.  New-SM episodes are 775 frames each.
`generate.py --attempt_log <jsonl>` records every attempt including failures.
Full operational notes are in [`docs/branch_lighting_runbook.md`](docs/branch_lighting_runbook.md).

### 3. Training

- Main policy: ACT trained on our own eval-aligned dataset (not blended with
  PHYAI26-cs, whose old-SM 595-frame rhythm differs from our 775-frame data).
- PHYAI26-cs (80-episode subset) is kept only as an **external baseline for
  comparison** in the report; provenance is marked in the report and README.
- No Weights & Biases: training runs use `--wandb.enable=false`; stdout/stats
  logs are stored under `outputs/train/<job_name>/` and plotted locally.

### 4. Evaluation

- **Official public eval:** `eval/cup_stacking_eval.py` via `scripts/rollout.py`
  (`--seed`, `--eval_rounds`, fixed across compared models).
- **Branch-specific eval files** (copies/variants kept alongside, never
  replacing the official file) to separate factors:
  - lighting-controlled eval (wide lighting, positions/reference fixed);
  - wide-position eval / lighting × position analysis.
- Coverage and in/out-of-distribution comparisons through
  `scripts/store.py verify` / `compare`, with `specs/cup_stacking/*.ttl`
  filled in copies under our own specs directory (planned: V-AUG lighting
  axis).

## Setup

The environment follows `docs/getting_started.md`; the short version:

```bash
# General environment (.venv): training and data verification
make install-gen
uv run python scripts/store.py --help

# Simulator environment (.venv-sim): recording and rollout
make install-sim
source scripts/sim_env.sh
python scripts/datagen/generate.py --help
```

Notes for this repo:

- `--enable_cameras` is required for recording; `--headless` works with the
  state machine (`generate.py`) and still renders front/wrist camera images.
  Keyboard teleoperation (`scripts/teleop.py`) requires the GUI.
- Checkpoints, datasets, `outputs/`, `stores/` and `datasets/` are gitignored;
  datasets/checkpoints are shared through the Hugging Face Hub
  (`mega-chen/<name>`).

## Repository layout

| Path | Content |
|---|---|
| `packages/simulator/` | Task configs, Franka template, randomization, state machines, recorder |
| `packages/data_verification/` | Verification store, ontology, SHACL rules, axis verifiers |
| `eval/` | Evaluation task files (`cup_stacking_eval.py`, ...) |
| `specs/<task>/` | Shipped `TODO` specs for Object Poses, Image Augmentations, Object Properties |
| `scripts/` | `datagen/generate.py`, `teleop.py`, `rollout.py`, `store.py`, env helpers |
| `docs/` | Upstream guides for setup, collection, verification, training, rollout |
| `queries/` | Example SPARQL queries over a verification store |
| `tests/` | General-environment tests (`make test`) |
| `AGENTS.md` | Working notes and rules for coding agents on this project |

## Status

- [x] Import repository, set up `main` and `b_B123015003`, push to private repo
- [x] Install `.venv` and `.venv-sim` on the rented L40S host; `make test`
      passes except one known upstream stale source-string test
- [x] Smoke test: 2/2 successful headless Cup Stacking episodes recorded;
      LeRobot v3 dataset and `store.py ingest` verified
- [x] Add branch-only lighting (4 corners) and wide-position task profiles
- [x] Run headless pilots for all 5 profiles (all profiles recorded at least
      one successful episode; high-warm needed a retry)
- [x] Confirm sample frames visually (VNC contact sheet + GUI preview)
- [x] Fix state machine, add attempt log (including failures), add eval-aligned profiles
- [ ] Collect eval-aligned own dataset (~100–160 eps; wide positions; verify coverage)
- [ ] Train ACT on own data; run official + branch evals; compare with PHYAI26-cs baseline
- [ ] Plots, report figures, HF dataset/checkpoint links, final submission

## License

MIT — see `LICENSE` (from the upstream course template).
