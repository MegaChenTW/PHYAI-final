# Cup Stacking · Entry Level · 2026-12-21

[Research decisions](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/CUP_STACKING_PROPOSAL.md) · [Assignment checklist](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/report/REQUIREMENTS.md) · [P5 commands](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/P5_RUNBOOK.md) · [Report draft](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/report/report_draft.md)

## P6 decision

On 50 matched scenes (seed 20261230), **V5-150 `168510` succeeded in 45/50 (90%)**. V5 `056170` succeeded in 25/50 (50%) and T15 `168510` in 34/50 (68%). The prespecified comparison with V5 gained 40 percentage points (two-sided exact McNemar p = 0.000036). **M144020014 selected V5-150** under the replacement rule. Team selection remains open.

The original V5 controller produced 100 additional demonstrations. The merged dataset contains 150 episodes and 135,258 frames. Training ran to 169,075 updates. We selected step 168,510 before evaluation to match T15. The exploratory comparison with T15 gained 22 points (p = 0.027). T15 gained 18 points over V5 (p = 0.078). The primary comparison changed both data volume and update count. T15 resumed across machines with a rebuilt data order. Each configuration used one training seed.

[Full results](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p6/eval-v150/README.md) · [Report materials](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/report/contribution/README.md)

## Earlier comparisons (P4)

The task is `HCIS-CupStacking-SingleArm-v0`. ACT observes front and wrist RGB and the nine joint states. The official evaluator checks the first qualifying stack within 20 seconds. The P4 runs used seed 20261217, 50 matched trials per policy, horizon 100 and no temporal ensembling.

| Demonstrations | Saved frames | Updates | Official success |
|---|---:|---:|---:|
| V3, 50 | 46,901 | 58,630 | 8/50 |
| V5, 50 | 44,935 | 56,170 | 18/50 |
| V7.8-C2, 50 | 47,133 | 56,170 | 17/50 |

The paired difference for V7.8-C2 versus V5 was −2 percentage points (exact McNemar p = 1.0). Keep V5 056170 as the baseline. All P4 trials were within each model’s per-cup coverage. Out-of-coverage success is N/A.

## Historical P5 status

P5-A is complete. With seed 20261221, V5 056170 succeeded on 20/50 matched trials and Hybrid R1 056170 on 14/50. The paired difference was −12 percentage points (exact McNemar p = 0.263). Both policies were evaluated entirely within their respective position coverage. We retained V5 056170. See the [A5 acceptance record](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/A5.md) and [A6 analysis](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/A6.md).

## P5-W sampling experiment

The offline loader passed validation for 224,680 planned starts. Each full pass samples the same number of carry starts per episode as V5. The remaining phases keep all starts. After 56,170 updates, Weighted Hybrid succeeded in 12/50 matched trials, Hybrid in 14/50 and V5 in 18/50 (seed 20261224). The primary paired difference was −4 percentage points (exact McNemar p = 0.804). Keep V5. See the [E65 results](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/weighted/RESULTS.md). See the [sampling protocol](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/weighted/README.md) and [VM instructions](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/GLOWS_AI_P5W.md).

## P5-T independent confirmation

The [V5 continuation protocol](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/continuation/README.md) passed CPU and CUDA restore checks without parameter updates. The [VM runbook](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/GLOWS_AI_P5T.md) separates smoke and formal runs. T10 won the tie among the continuation checkpoints on 20 development scenes. In 50 independent matched scenes T10 scored 26/50 and V5 scored 24/50 (two-sided exact McNemar p = 0.804). Retain V5 056170. See [E66–E68](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/continuation/RESULTS.md).

## Position coverage

[The position spec](object_pose.ttl) divides each cup's public
20 cm × 20 cm start area into nine cells. Two saved examples per cell test
repeated sampling with a small collection budget. Both cups must start in
covered cells for a rollout to count as covered. Report empty groups as N/A.

Follow [setup](../../docs/getting_started.md) and [ACT training](../../docs/lerobot_training.md).
From the general environment, set HF_USER, RUN and LOG to the dataset owner,
run name and rollout JSONL path. Run ingest and verify before training, then
compare after evaluation. Archive results before repeating ingest or verify.

```bash
uv run python scripts/store.py ingest --dataset "datasets/$HF_USER/$RUN"
uv run python scripts/store.py verify --store "stores/$RUN" --spec my_specs/object_pose.ttl
uv run python scripts/store.py compare --store "stores/$RUN" --spec my_specs/object_pose.ttl --rollout-log "$LOG"
```
