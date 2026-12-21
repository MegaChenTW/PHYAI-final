# Cup Stacking with ACT: M144020014

These are the experiment results of member M144020014 on `HCIS-CupStacking-SingleArm-v0` (Entry Level, Franka Panda in Isaac Sim, ACT trained with LeRobot). Everything from this member is in this folder. The full personal record (diagnostics, per-stage notes and every earlier run) is on branch [`cup-stacking-v7-results`](https://github.com/z631200/physical-ai26-course-project/tree/cup-stacking-v7-results/local_workspace) of `z631200/physical-ai26-course-project`.

## Result: V5-150

On 50 matched scenes (seed 20261230), **V5-150 `168510` succeeded in 45/50 (90%)**. V5 `056170` succeeded in 25/50 (50%) and T15 `168510` in 34/50 (68%). The prespecified comparison with V5 gained 40 percentage points (two-sided exact McNemar p = 0.000036). **M144020014 selected V5-150** under the replacement rule. Team selection remains open.

The original V5 controller produced 100 additional demonstrations. The merged dataset contains 150 episodes and 135,258 frames. Training ran to 169,075 updates. We selected step 168,510 before evaluation to match T15. The exploratory comparison with T15 gained 22 points (p = 0.027). T15 gained 18 points over V5 (p = 0.078). The primary comparison changed both data volume and update count. T15 resumed across machines with a rebuilt data order. Each configuration used one training seed.

[Raw P6 outputs](results/p6/README.md) · [Report materials](report/contribution/README.md) · [Matched comparisons](report/contribution/experiments.csv) · [P6 statistics](records/p6/summary.json) · [Episode diagnostics](records/p6/episodes.csv)

## Resources

| Item | Link | Revision |
|---|---|---|
| Dataset `cup_v5_p6_150` (150 episodes, 135,258 frames, LeRobot v3) | https://huggingface.co/datasets/edu631200/cup_v5_p6_150 | `647d6b9d9b7ddd69b2efff692d7b504a0502a9d4` |
| Checkpoint V5-150, step 168,510 | https://huggingface.co/edu631200/act_cup_v5_p6_150 | `efb6f0cda083ca2a2715396dad7b0e49781dd83a` |
| Code and results | https://github.com/MegaChenTW/PHYAI-final/tree/b_M144020014/M144020014 | this branch |

## Research question

Can failures found during evaluation be used to improve scripted demonstrations, both their position coverage and their trajectories, and does that raise the stacking success of an ACT policy?

## Baseline: V5

| Item | Value |
|---|---|
| Demonstrations | `cup_v5_eval`, scripted V5 state machine, 50 episodes, 44,935 frames, 60 Hz, front and wrist cameras |
| Coverage | object_pose axis, 3×3 cells per cup, at least two episodes per cell: blue 9/9, pink 9/9 |
| Training | ACT, seed 123, batch 4, lr 1e-5, chunk 100, `n_action_steps` 100, no image augmentation, 56,170 updates (about 5 epochs) |
| Baseline checkpoint | `056170` |

## Formal paired evaluations

Every round uses the official `eval/cup_stacking_eval.py` with action horizon 100, one environment and 20 s episodes. The 50 scenes in each round are identical for every model. A candidate replaces V5 only if it does better and the two-sided exact McNemar test gives p < 0.05. V5-150 met this bar in P6. The two comparisons involving T15 are exploratory.

| Round | Eval seed | V5 | Candidate | Difference | McNemar p |
|---|---:|---:|---|---:|---:|
| P4 | 20261217 | 18/50 | V7.8-C2 (new controller) 17/50; V3 8/50 | −2 pp | 1.0 |
| P5-A | 20261221 | 20/50 | Hybrid R1 14/50 | −12 pp | 0.263 |
| P5-W | 20261224 | 18/50 | Hybrid 14/50; weighted Hybrid 12/50 | weighted vs Hybrid −4 pp | 0.804 |
| P5-T | 20261226 | 24/50 | T10, V5 continued to 112,340 updates, 26/50 | +4 pp | 0.804 |
| C5 | 20261223 | 21/50 | C1 (forward-recovery demos) 20/50 | −2 pp | 1.000 |
| **P6** | **20261230** | **25/50** | **V5-150 45/50** | **+40 pp** | **0.000036** |
| P6 exploratory | 20261230 | 25/50 | T15 34/50 | +18 pp | 0.078 |
| P6 exploratory | 20261230 | — | V5-150 45/50 vs T15 34/50 | +22 pp | 0.027 |

Over the five earlier rounds V5 succeeded in 101 of 250 episodes. In the later diagnostic round C7, swapping the model on the same closed-loop inputs showed no consistent horizontal bias. The six formal rounds contain 750 episodes across 15 policy runs. Each P6 policy appears once in this total. All 50 P6 scenes were within each policy’s per-cup coverage. Of the five V5-150 failures, four never lifted the cup and one failed after alignment.

## Cross-team supplement (seed 42)

The seed 42 comparison matched all 50 scenes for both opponents from member B123022007. V5-150 scored 39/50, widepos 47/50 and widepos-aug 49/50. The exploratory paired tests gave Bonferroni-adjusted p-values of 0.0430 and 0.0127. This is one seed on different machines, so it does not change the P6 decision above. [Episode records](records/seed42-tera/episodes.csv) · [Report §4.9](report/report_draft.md)

## Contents

| Folder | Content |
|---|---|
| [`report/`](report/) | English technical report draft, the source of every number in it, and the report figures in `report/contribution/figures/` |
| [`results/`](results/) | Raw P6 outputs: verification store, training log, official evaluation logs and `store.py compare` output for V5, T15 and V5-150 |
| [`records/`](records/) | Index tables of datasets, training runs, rollouts and per-episode outcomes |
| [`figures/`](figures/) | Extra figures for earlier rounds (V5 vs V7.8-C2 coverage and demonstrations, descent audit, P5 outcomes) |
| [`scripts/`](scripts/) | State machines, recording, P6 merge, training, evaluation and check scripts (see below) |
| [`specs/`](specs/) | object_pose verification spec and the Cup Stacking plan |

Local absolute paths in `records/` and `results/` were shortened to paths relative to the workspace. Source paths in the contribution tables and figure scripts refer to the full personal workspace. Restore that workspace before rebuilding figures.

## Reproducing V5-150

The scripts in [`scripts/`](scripts/) expect the layout of the personal workspace. Copy the contents of `scripts/` into the folder that holds the course repository, so that `record-cups.py` sits next to `physical-ai26-course-project/`. Copy `specs/object_pose.ttl` to `physical-ai26-course-project/my_specs/object_pose.ttl`. Set up the two course environments as in the [course documentation](../docs/getting_started.md). `activate-sim.sh` loads the simulator environment and `activate-act.sh` loads the training environment.

| Script | Purpose |
|---|---|
| `record-cups.py`, `record-cups.sh` | Record scripted demonstrations with the course LeRobot recorder; `--sm v5` selects `cup_sm_v5.py` |
| `cup_sm_v5.py`, `cup_sm_v7.py`, `cup_v7_profile.py` | V5 state machine used for all P6 data; V7 controller and its profile from earlier rounds |
| `cup_diag.py`, `cup_export_rule.py` | Per-attempt diagnostics and the save rule applied when recording |
| `run-p6-data.sh`, `offline-checks/p6_merge.py` | Top-up recording, merge into `cup_v5_p6_150`, ingest and verify |
| `glows-p6/run-act-vm.sh`, `glows-p6/verify-checkpoints.py`, `glows-p6/v5-train-reference.json`, `glows-p6/SHA256SUMS` | Training bundle used on the cloud GPU, with input hashes and checkpoint checks |
| `run-p6-eval.sh`, `rollout-p5w.py`, `rollout-diag.py` | Matched evaluation: runs the official `scripts/rollout.py` unchanged and only saves camera frames and per-step diagnostics |
| `offline-checks/p6_eval_check.py` and its helpers | Rebuild `records/p6/` from the evaluation folders |

**Option A: use the published data and checkpoint.** From `physical-ai26-course-project/`:

```bash
hf download edu631200/cup_v5_p6_150 --repo-type dataset --revision 647d6b9d9b7ddd69b2efff692d7b504a0502a9d4 --local-dir datasets/local/cup_v5_p6_150
```

```bash
hf download edu631200/act_cup_v5_p6_150 --repo-type model --revision efb6f0cda083ca2a2715396dad7b0e49781dd83a --local-dir checkpoints/act_cup_v5_p6_150
```

Then continue with step 3 to verify the data, or step 5 to evaluate the checkpoint.

**Option B: rebuild everything.**

1. Record the demonstrations from the workspace folder. The original 50 episodes and the 100 new ones:

   ```bash
   bash record-cups.sh auto --sm v5 --cup-range eval --light-range eval --seed 505 --count 50 --name cup_v5_eval --stop-on-fail
   ```

   ```bash
   bash record-cups.sh auto --sm v5 --cup-range eval --light-range eval --save-rule eval --seed 1010 --count 100 --name cup_v5_p6_add100
   ```

   All 100 new attempts succeeded, so no top-up batch was needed ([`sources.json`](results/p6/verify/sources.json)).
2. Merge the two batches into `cup_v5_p6_150`, ingest and verify:

   ```bash
   bash run-p6-data.sh
   ```
3. The verification inside step 2 runs, from `physical-ai26-course-project/`:

   ```bash
   python scripts/store.py ingest --dataset datasets/local/cup_v5_p6_150 --task HCIS-CupStacking-SingleArm-v0
   ```

   ```bash
   python scripts/store.py verify --store stores/cup_v5_p6_150 --spec my_specs/object_pose.ttl --format text
   ```

   Expected: blue and pink both 9/9 cells, with four boundary warnings ([`verify.log`](results/p6/verify/verify.log)).
4. Train ACT for 169,075 updates. `glows-p6/run-act-vm.sh train` runs this command and then checks the checkpoints:

   ```bash
   lerobot-train --dataset.repo_id=local/cup_v5_p6_150 --dataset.root=datasets/local/cup_v5_p6_150 \
     --dataset.image_transforms.enable=false --dataset.video_backend=torchcodec \
     --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
     --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5 \
     --policy.push_to_hub=false --wandb.enable=false --seed=123 --batch_size=4 --num_workers=4 \
     --steps=169075 --save_freq=56170 --log_freq=500 \
     --output_dir=outputs/train/cup_v5_p6_150 --job_name=cup_v5_p6_150
   ```

   The evaluated checkpoint is `checkpoints/168510/pretrained_model` ([training log](results/p6/train/cup_v5_p6_150-train.log)).
5. Evaluate with the official file on 50 scenes, from `physical-ai26-course-project/` in the simulator environment:

   ```bash
   python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
     --policy_checkpoint_path=<checkpoint>/pretrained_model --device=cuda --enable_cameras \
     --eval_rounds=50 --seed=20261230 --num_envs=1 --policy_action_horizon=100 --episode_length_s=20
   ```

   `run-p6-eval.sh` runs the same rollout for V5, T15 and V5-150 through `rollout-p5w.py`, which adds only frame capture and diagnostics. Expected: 45/50 for V5-150.
6. Compare the rollout with the dataset coverage:

   ```bash
   python scripts/store.py compare --store stores/cup_v5_p6_150 --spec my_specs/object_pose.ttl \
     --rollout-log outputs/rollout/<timestamp>.jsonl --format text
   ```

   The P6 outputs of each policy are in [`results/p6/eval/`](results/p6/eval/).
