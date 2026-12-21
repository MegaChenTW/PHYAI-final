# Member contribution: Cup Stacking with ACT (z631200 / M144020014)

*Entry Level · `HCIS-CupStacking-SingleArm-v0` · Franka Panda in Isaac Sim · ACT (LeRobot)*
*Status: 2026-12-21 21:30 (Taipei). All planned experiments are complete. Best model: **V5-150, checkpoint
168510, 45/50 (90%)**.*

The sections follow the order required by §6.4 of the assignment. Each one gives:

- **Key message**: text you can paste straight into the merged report.
- **Evidence**: the numbers, and the figure or table in this folder that shows them.
- **More detail**: where the full analysis lives, for an appendix or for questions.

The numbers come from [`experiments.csv`](experiments.csv), [`datasets.csv`](datasets.csv), the long draft
[`../report_draft.md`](../report_draft.md) and the P6 records in `experiment_records/p6/`. Every success
count, Wilson interval and McNemar p-value was recomputed from the paired counts by `tools/build_tables.py`.

---

## The story in five points

1. **Fix coverage first.** With its default ranges, the course state machine covered only 4/9 blue and 1/9
   pink position cells. We wrote our own state machine (V3, then V5) that samples the evaluation ranges. Every
   later dataset passes `store.py verify` with 9/9 cells for each cup.
2. **Better-looking demonstrations did not help.** We tried four changes to demonstration *quality*: smoother
   carry (V7.8-C2), a hybrid carry, phase reweighting and recovery demonstrations. None beat the V5 baseline
   (−12 to −2 percentage points, all p ≥ 0.26).
3. **The expanded run passed the selection rule.** With 150 demonstrations and triple the updates, success rose from
   25/50 to **45/50 (90%)** on the same 50 scenes: **+40 points, p = 3.6×10⁻⁵**.
4. **V5-150 also led at equal updates (exploratory).** At the same number of updates (168,510), the
   150-demo model beat the 50-demo model T15 by +22 points (45 vs 34/50, p = 0.027). T15 exceeded V5 by
   +18 points (p = 0.078). The 150-demo model also succeeded 12/13 times on cup-cell pairs that appear nowhere
   in its training data.
5. **Paired evaluation was essential.** The same V5 weights scored 18–25/50 across six evaluation seeds. Only
   comparisons on identical scenes, tested with an exact McNemar test, could separate real gains from this
   noise.

![Fig. A](figures/paired_evaluations.png)
*Fig. A. All paired evaluations. Each row compares two policies on identical scenes (same cup positions,
lighting and instruction). Dots are official success rates and bars are Wilson 95% intervals. The right column
gives the paired difference and the two-sided exact McNemar p-value.*

---

## 1. Task Description

**Key message.** The robot must pick up a blue cup and place it on a pink cup. Both cups start upright at random
positions, and the light intensity and colour temperature are randomised. The ACT policy sees a front RGB camera
and a wrist RGB camera (480×640 each) plus the 9-D joint state. It outputs 8-D actions: seven absolute joint
targets and one gripper command.

**Official success.** We use `eval/cup_stacking_eval.py` unmodified (SHA-256 `5e9afa82…`). A run succeeds if,
within 20 s (1,200 steps at 60 Hz), there is a step where |Δx| ≤ 20 mm, |Δy| ≤ 20 mm and the blue cup is
80–100 mm above the pink cup. Otherwise it fails at the time limit. The evaluator has no other way to end a run,
so "timeout" describes the outcome, not the cause.

| Item | Setting |
|---|---|
| Cup positions | ±10 cm around (8.90, 6.48) for blue and (9.10, 6.48) for pink; cups at least 11 cm apart |
| Lighting | intensity 2,500–8,000, colour temperature 3,000–6,500 K |
| Time limit | 20 s = 1,200 steps |

Figure: [`figures/fig_dataset_example.png`](figures/fig_dataset_example.png) shows what the policy sees: front
and wrist frames, joint state and actions.

---

## 2. Data Collection

### 2.1 How we collect

**Key message.**
- **Collection:** Scripted state machines generate every demonstration. We record them with the course recorder
  (`--use_lerobot_recorder`) in LeRobot v3 format at 60 Hz. An episode has about 900 frames (about 15 s).
- **What we changed:** Only how actions are generated and which attempts are kept. The environment, inverse
  kinematics, recorder and evaluator are the course versions.
- **Failed attempts are logged:** Every attempt, including rejected ones, writes a diagnostic record, so all
  denominators are known.

**Totals.** §6.4 asks for the share of each collection method. Across 440 recorded attempts we saved 407 episodes:

| Method | Saved episodes | Share |
|---|---:|---:|
| State machine, course version (`cup_a`) | 40 | 9.8% |
| State machine, our own versions (V3, V5, V7.8-C2, Hybrid, C1, P6) | 367 | 90.2% |
| Keyboard teleoperation | 0 | 0% |

Development pilots and smoke tests are not counted. [`datasets.csv`](datasets.csv) lists each dataset with its
seed, attempts, saved episodes, frames and coverage.

**Visualisation with the provided tool:** [`figures/fig_dataset_viewer.png`](figures/fig_dataset_viewer.png)
shows `lerobot-dataset-viz` (rerun viewer).

### 2.2 How the data evolved: problem → change → result

| # | Problem found | Change | Data | Result |
|---|---|---|---|---|
| 1 | Course SM covers 4/9 blue and 1/9 pink cells | Own state machine V3 with evaluation-sized ranges, then a centre fix | `cup_v3_eval`: 50 eps, 46,901 frames | 9/9 + 9/9 cells |
| 2 | V3 policy carries 140–180 mm past the pink cup | V5: simpler phases, constant-speed carry, 40-step hold | `cup_v5_eval`: 50 eps, 44,935 frames | V5 18/50 vs V3 8/50 (p = 0.013). **V5 becomes the baseline** |
| 3 | V5 demos overshoot 7–11 mm at the end of the carry | V7.8-C2: S-curve speed profile and closed-loop carry feedback | 80 attempts, 57 saved, 50 used, 47,133 frames | Demo overshoot 7.41 → 0.03 mm; policy 17/50 vs 18/50 (p = 1.0) |
| 4 | Unclear which part of V7.8-C2 matters | Hybrid R1: V5 with only the V7.8-C2 carry | 50/50 saved, 48,781 frames | 14/50 vs 20/50 (p = 0.26); more missed grasps |
| 5 | Hybrid's grasp phase is under-sampled | Sample grasp phases more often (58.2% → 63.2% of starts) | same Hybrid data | 12/50 vs 14/50 (p = 0.80) |
| 6 | Policies drift forward after alignment (52/52 cases forward); demos never show a recovery | C1: 10 of 50 demos carry 25 or 40 mm too far, then return | 10 new + 40 V5 = 45,400 frames | 20/50 vs 21/50 (p = 1.0); more recoveries, fewer lifts |
| 7 | Only 34 of 81 blue/pink cell pairs seen; quality changes did not help | **P6: V5 unchanged, 100 new scenes (seed 1010)** | 100/100 saved, 90,323 frames; **150 eps, 135,258 frames in total** | **45/50 vs 25/50 (p = 3.6×10⁻⁵)** |

**More detail:** `../report_draft.md` §2.2–2.3 and Table 3 cover the V7 history (15 versions), the S-curve
equations and the feedback gains.

---

## 3. Policy Training

**Key message.** We used LeRobot's ACT without changing the architecture. Every model used the same recipe,
so compared models differ only in their data or their number of updates.

| Item | Value |
|---|---|
| Vision | ResNet-18 (ImageNet weights) on the front and wrist cameras |
| Transformer | d_model 512, 8 heads, 4 encoder and 1 decoder layers, FFN 3,200, dropout 0.1 |
| CVAE | latent 32, KL weight 10 |
| Output | chunk of 100 actions, executed open-loop for 100 steps (h100); temporal ensembling off |
| Optimiser | AdamW, lr 1e-5 (backbone 1e-5), weight decay 1e-4, grad clip 10, constant lr |
| Batch / seed | 4 / 123; no validation split, no image augmentation |
| Hardware | RTX 5070 Ti (local) and RTX 6000 Ada (Glows.ai) |

| Model | Training data | Updates | Passes over data | Training run |
|---|---|---:|---:|---|
| V3, V5, V7.8-C2, Hybrid, Weighted, C1 | 50 episodes each | 56,170 (V3: 58,630) | ≈5 | from scratch; V3 ≈58 min (local) |
| T10 / T15 | V5's 50 episodes | 112,340 / 168,510 | ≈10 / ≈15 | V5 continued from 56,170 with optimizer state; 1 h 58 min on Glows.ai |
| **V5-150** | **150 episodes, 135,258 frames** | **168,510** (run to 169,075) | ≈5 | **from scratch, ≈1 h 50 min on Glows.ai; last logged loss 0.027 at 169,000** |

**How we picked checkpoints.** Each evaluated checkpoint was fixed before evaluation. For V5 it was the final
checkpoint, 056170. The P1-B replication found no evidence that the earlier 044936 was better (p = 0.344). For
V5-150 we pre-selected 168,510 so that its update count matches T15.

**Loss curves:**

- [`figures/fig_loss_p6.png`](figures/fig_loss_p6.png): V5, T15 and V5-150 have almost the same training loss
  at the same update count, yet they succeed 25, 34 and 45 times out of 50.
- [`figures/fig_loss_p4.png`](figures/fig_loss_p4.png): V3, V5 and V7.8-C2 also end at 0.043–0.046.

Training loss does not predict which policy will stack better.

---

## 4. Experimental Results

### 4.1 Data quality analysis

**Generalisation axis: object position.** Each cup's 20×20 cm evaluation area is split into 3×3 cells. The
spec requires at least two demonstrations per cell (`my_specs/object_pose.ttl`).

- **Why 3×3:** it separates the corners from the centre.
- **Why "at least two":** with 50 episodes each cell gets about 5.6 episodes on average, so every region has at
  least one repeated example.

| Dataset | Blue cells | Pink cells | Verify |
|---|---:|---:|---|
| `cup_a` (course SM) | 4/9 | 1/9 | not met |
| `cup_v3_wide` (V3, wrong centre) | 8/9 | 7/9 | not met |
| `cup_v3_eval`, `cup_v5_eval`, `cup_v78_c2_act`, Hybrid, C1 sets | 9/9 | 9/9 | met |
| `cup_v5_p6_150` (P6) | 9/9 | 9/9 | met; 4 cups slightly outside the area are not counted |

Figures:
- [`fig_coverage_iterations.png`](figures/fig_coverage_iterations.png): coverage across iterations.
- [`fig_coverage_p6_150_blue.png`](figures/fig_coverage_p6_150_blue.png) and
  [`fig_coverage_p6_150_pink.png`](figures/fig_coverage_p6_150_pink.png): the final 150-episode set.

**Inside vs outside coverage.** `store.py compare` placed every formal evaluation start inside each policy's
own coverage. Success outside coverage is therefore N/A (0 runs).

**A finer check: cell pairs.** The per-cup grid passed long before success improved, so we also counted ordered
(blue cell, pink cell) pairs, 81 in total. V5's 50 demos cover 34 pairs and the 150-demo set covers 64. On the
50 P6 scenes, stratified by where each scene's pair appears:

| Scene's cell pair | Scenes | V5 | T15 | V5-150 |
|---|---:|---:|---:|---:|
| Seen in the original 50 demos | 22 | 12 | 14 | 20 |
| Seen only in the 100 new demos | 15 | 7 | 11 | 13 |
| Not seen in any of the 150 demos | 13 | 6 | 9 | **12** |

V5-150 improves in all three groups, including pairs it never saw. More demonstrations seem to make the policy
more robust in general, rather than letting it memorise specific scenes. (These subgroup counts are descriptive
and not corrected for multiple tests.)

**Was the data sufficient?** By the course spec, yes: every cell was covered from V3 onward. In practice, no:
50 episodes were not enough. Iterations 3–6 changed demonstration quality without effect. P6 tripled both the number of demonstrations and the update count relative to V5 and passed the replacement threshold.

### 4.2 Policy results

**Protocol.**
- **Paired scenes:** Every formal comparison runs both policies on the same 50 scenes, generated from a seed
  never used in development.
- **Settings:** h100, temporal ensembling off, one environment, 20 s.
- **Checks:** Before analysis we confirm, scene by scene, that both runs used the same cup positions, lighting
  and instruction.
- **Statistics:** Wilson 95% intervals for each policy, and a two-sided exact McNemar test on the discordant
  pairs.
- **Decision rule (fixed in advance):** replace V5 only if the candidate is better with p < 0.05.

| Round | Candidate vs baseline | Success | Both / cand. only / base only / neither | Diff. | p |
|---|---|---|---|---:|---:|
| P4 | V7.8-C2 vs V5 | 17 vs 18 /50 | 6 / 11 / 12 / 21 | −2 pp | 1.000 |
| P4 (ref.) | V5 vs V3 | 18 vs 8 /50 | — / 12 / 2 / — | +20 pp | 0.013 |
| P5-A | Hybrid R1 vs V5 | 14 vs 20 /50 | 7 / 7 / 13 / 23 | −12 pp | 0.263 |
| P5-W | Weighted Hybrid vs Hybrid | 12 vs 14 /50 | 5 / 7 / 9 / 29 | −4 pp | 0.804 |
| P5-T | T10 vs V5 | 26 vs 24 /50 | 17 / 9 / 7 / 17 | +4 pp | 0.804 |
| C5 | C1 recovery vs V5 | 20 vs 21 /50 | 14 / 6 / 7 / 23 | −2 pp | 1.000 |
| P6 | T15 vs V5 (same data, 3× updates) | 34 vs 25 /50 | 19 / 15 / 6 / 10 | +18 pp | 0.078 |
| **P6 (primary)** | **V5-150 vs V5** | **45 vs 25 /50** | 23 / **22** / 2 / 3 | **+40 pp** | **3.6×10⁻⁵** |
| P6 | V5-150 vs T15 (same updates, 3× data) | 45 vs 34 /50 | 29 / 16 / 5 / 0 | +22 pp | 0.027 |

**P6 in detail** (same 50 scenes; Wilson 95% intervals):

| | V5 | T15 | **V5-150** |
|---|---:|---:|---:|
| Training data / updates | 50 eps / 56,170 | 50 eps / 168,510 | **150 eps / 168,510** |
| Official success | 25/50 (36.6–63.4%) | 34/50 (54.2–79.2%) | **45/50 (78.6–95.7%)** |
| Lifted the cup | 36 | 40 | 46 |
| Success after lifting | 25/36 | 34/40 | 45/46 |
| Failures: never lifted / aligned then failed / other | 14 / 10 / 1 | 10 / 6 / 0 | 4 / 1 / 0 |

V5-150 is the first model to clear the replacement rule, so it **replaces V5** as this member’s selected model.

**Rollout screenshots** (front and wrist views, chosen by a rule fixed in advance):

- [`fig_rollout_p6_v150_ep00_success.png`](figures/fig_rollout_p6_v150_ep00_success.png): V5-150 succeeds on
  scene 0.
- [`fig_rollout_p6_v5_ep00_failure.png`](figures/fig_rollout_p6_v5_ep00_failure.png): V5 fails on the same
  scene.
- [`fig_rollout_p6_v150_ep03_failure.png`](figures/fig_rollout_p6_v150_ep03_failure.png): one of V5-150's five
  failures.
- [`fig_rollout_p6_t15_ep00_success.png`](figures/fig_rollout_p6_t15_ep00_success.png): T15 succeeds on scene 0.
- [`fig_rollout_failure_modes.png`](figures/fig_rollout_failure_modes.png): the three typical outcomes of
  earlier models (success, aligned but stuck high, missed grasp).

### 4.3 Why did policies fail? (diagnosis that guided each iteration)

Two failure modes dominated before P6:

1. **Missed grasp (no lift).** The gripper closes beside the cup and pushes it away. Examples:
   - P6: V5 14/50, T15 10/50, **V5-150 4/50**.
   - In C5/C7 scenes that only V5 lifted, the C1 policy pushed the cup about 32 mm during closing.
2. **Aligned, then lost alignment before descent.** The policy holds the cup above the pink cup at 125–133 mm,
   drifts forward along the carry direction, and only then lowers it.
   - P4: 16 of V5's 18 aligned failures followed this pattern.
   - P6 failures after alignment (all timings combined): V5 10, T15 6, **V5-150 1**.
   - The scripted V5 demonstrations never do this: all 50 stay aligned after first alignment.

With 150 demonstrations, both failure modes nearly disappear. Almost no failure was caused by the time limit
itself: about 2 of 279 earlier failures could have been time-limited.

**More detail:**
- `../report_draft.md` §4.6–4.7: event analysis (alignment A, loss X, recovery B, descent D) and action-chunk
  timing.
- `experiment_records/p5/c6` and `c7`: the grasp diagnosis.

---

## 5. Discussion (insights and lessons)

- **The expanded run passed the selection threshold.** At roughly five passes each, V5-150 scored 90% and V5 scored 50%. Both missed grasps and failures after alignment decreased.
- **Recovery demonstrations change behaviour but not the score.** C1 policies re-centred after a forward
  overshoot far more often (10/12 vs 4/14), but lifted less often (25/50 vs 35/50).
- **Spec coverage is necessary but not sufficient.** All our datasets met the 3×3 spec from V3 onward, yet
  success only rose when we added data. Cell pairs (34 → 64 of 81) are a finer measure of diversity. Still,
  V5-150 also succeeds on pairs it never saw, so the gain is not only about covering specific pairs.
- **Training loss does not rank policies.** The three loss curves overlap early in training. The selected checkpoints have different update counts and score 25, 34 and 45 out of 50.
- **Results vary a lot between seeds.** The same V5 weights scored 18–25/50 across six evaluation seeds. Results
  from different seeds, or from different team members, cannot be compared directly. Only paired runs can.
- **Limitations.**
  - Each dataset was trained once (one training seed), and P6 used one evaluation seed.
  - With 50 pairs, differences below about 20 percentage points are hard to detect.
  - T15 was resumed on a different machine with a rebuilt data order. V5-150 was trained from scratch on
    another machine.
  - The primary P6 comparison changes data size and update count together. The V5-150 vs T15 comparison
    matches update counts but remains exploratory because training histories differ.
  - Subgroup p-values are not corrected for multiple tests.

---

## 6. Work Distribution (my part, for the team table)

- Designed and implemented the V3, V5 and V7 demonstration controllers, the hybrid and recovery (C1)
  controllers, and the recording, merging and verification scripts.
- Collected and verified every dataset in `datasets.csv` (407 saved episodes).
- Trained ACT locally and on Glows.ai: V3, V5, V7.8-C2, Hybrid, Weighted, T10/T15, C1 and V5-150.
- Designed and ran the paired evaluation protocol (6 formal rounds, 750 official rollouts, plus development
  tests) and the failure diagnostics.
- Drafted the long English report and the figures.

*(This list is a draft for z631200 to confirm before it goes into the team table.)* The team decides the
percentage split; it must total 100%.

## 7. Resources

| Resource | Status |
|---|---|
| GitHub | Code and records are on `z631200/physical-ai26-course-project` (branch `cup-stacking-v7-results`) and on the team repo branch `b_M144020014`. The team must choose which link the report uses |
| HF datasets | **Public revision pending verification.** At least `cup_v5_p6_150` (training set of the best model) and `cup_v5_eval` (baseline). Record each commit hash |
| HF best checkpoint | **Public revision pending verification.** V5-150, checkpoint 168510 (45/50) |

### Cross-team supplementary experiment (seed 42)

On seed 42, V5-150 (step 168,510) succeeded in 39/50 scenes (78%). tera0406’s widepos succeeded in 47/50 (94%) and widepos-aug in 49/50 (98%). For each comparison, all 50 episode IDs matched exactly on both cups’ initial coordinates, lighting intensity and colour temperature, and instruction. The logs also agreed on evaluator hash, robot base, fixed objects, seed, environment count and 20 s limit.

| Opponent | Both succeeded | V5-150 only | Opponent only | Both failed | V5-150 minus opponent | Exact McNemar p | Bonferroni p (2 tests) |
|---|---:|---:|---:|---:|---:|---:|---:|
| widepos | 38 | 1 | 9 | 2 | −16 pp | 0.0215 | 0.0430 |
| widepos-aug | 38 | 1 | 11 | 0 | −20 pp | 0.0063 | 0.0127 |

Both opponents outperformed V5-150 on these matched starts after correction. The comparisons are exploratory and use one evaluation seed. V5-150 ran on a local RTX 5070 Ti and tera0406 supplied existing Glows.ai runs. Differences in training and execution limit attribution to any individual change, including augmentation. The prespecified P6 test on seed 20261230 selected V5-150 over V5 (45/50 vs 25/50, +40 pp, p = 0.000036).

[Episode records](../../records/seed42-tera/episodes.csv) · [Statistical summary](../../records/seed42-tera/summary.json)

## References used in my part

ACT (Zhao et al., RSS 2023) · LeRobot (Cadene et al., 2024) · Isaac Sim / Isaac Lab · Data Quality in Imitation
Learning (Belkhale et al., NeurIPS 2023) · DART (Laskey et al., CoRL 2017) · Wilson score interval (Wilson, 1927).
The full list is in `../report_draft.md`.
