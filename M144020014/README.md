# Cup Stacking with ACT: M144020014

These are the experiment results of member M144020014 on `HCIS-CupStacking-SingleArm-v0` (Entry Level, Franka Panda in Isaac Sim, ACT trained with LeRobot). This folder holds only a short version. The full record (raw evaluation outputs, diagnostics, logs and per-stage notes) is on branch [`cup-stacking-v7-results`](https://github.com/z631200/physical-ai26-course-project/tree/cup-stacking-v7-results/local_workspace) of `z631200/physical-ai26-course-project`.

## Research question

Can failures found during evaluation be used to improve scripted demonstrations, both their position coverage and their trajectories, and does that raise the stacking success of an ACT policy?

## Baseline: V5

| Item | Value |
|---|---|
| Demonstrations | `cup_v5_eval`, scripted V5 state machine, 50 episodes, 44,935 frames, 60 Hz, front and wrist cameras |
| Coverage | object_pose axis, 3×3 cells per cup, at least two episodes per cell: blue 9/9, pink 9/9 |
| Training | ACT, seed 123, batch 4, lr 1e-5, chunk 100, `n_action_steps` 100, no image augmentation, 56,170 updates (about 5 epochs) |
| Checkpoint kept | `056170` |

## Formal paired evaluations

Every round uses the official `eval/cup_stacking_eval.py` with action horizon 100, one environment and 20 s episodes. The 50 scenes in each round are identical for every model. A candidate replaces V5 only if it does better and the two-sided exact McNemar test gives p < 0.05. No candidate met this bar, so **V5 `056170` is kept**.

| Round | Eval seed | V5 | Candidate | Difference | McNemar p |
|---|---:|---:|---|---:|---:|
| P4 | 20261217 | 18/50 | V7.8-C2 (new controller) 17/50; V3 8/50 | −2 pp | 1.0 |
| P5-A | 20261221 | 20/50 | Hybrid R1 14/50 | −12 pp | 0.263 |
| P5-W | 20261224 | 18/50 | Hybrid 14/50; weighted Hybrid 12/50 | weighted vs Hybrid −4 pp | 0.804 |
| P5-T | 20261226 | 24/50 | T10, V5 continued to 112,340 updates, 26/50 | +4 pp | 0.804 |
| C5 | 20261223 | 21/50 | C1 (forward-recovery demos) 20/50 | −2 pp | 1.000 |

Over the five rounds V5 succeeded in 101 of 250 episodes. In the later diagnostic round C7, swapping the model on the same closed-loop inputs showed no consistent horizontal bias. Ongoing work (P6) adds 100 new V5 demonstrations to the original 50 and retrains once. Its results are not included yet.

## Contents

| Folder | Content |
|---|---|
| [`report/`](report/) | English technical report draft and the source of every number in it |
| [`figures/`](figures/) | Figures used in the report: coverage, demonstrations, training loss, evaluation outcomes |
| [`records/`](records/) | Index tables of datasets, training runs, rollouts and per-episode outcomes |
| [`scripts/`](scripts/) | Recording entry point, V5 and V7 state machines, diagnostics and the ACT export rule |
| [`specs/`](specs/) | object_pose verification spec and the Cup Stacking plan |

Local absolute paths in `records/` were shortened to paths relative to the workspace. Links in the report that point outside this folder go to the full-version branch.

## Recording demonstrations

The scripts expect to sit in the folder above the course repository, next to `physical-ai26-course-project/`. Run them inside the simulator environment from that folder. For example, to record V5 demonstrations with the eval cup and light ranges:

```bash
python -u record-cups.py auto --sm v5 --cup-range eval --light-range eval \
  --save-rule eval --seed 1010 --count 100 --name <dataset_name>
```

Training, verification and evaluation use the course's own tools (`lerobot-train`, `scripts/store.py`, `scripts/rollout.py`). See the [course documentation](../docs/getting_started.md).
