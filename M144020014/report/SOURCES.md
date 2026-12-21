# Sources of the numbers in report_draft.md

## P6 evidence for sections 2.5, 3.3 and 4.8

- [Collection and merge checks](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p6/README.md) and [source batches](contribution/datasets.csv). Count each save once.
- [Training plan](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/P6_PLAN.md), [training log](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/glows-results/p6/cup_v5_p6_150-train.log) and [checkpoint manifest](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/glows-results/p6/cup_v5_p6_150-candidate.sha256). The selected step was 168,510. The run ended at 169,075.
- [Evaluation protocol](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/P6_EVAL_PLAN.md), [paired results](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p6/eval-v150/README.md), [summary](../records/p6/summary.json) and [150 episode records](../records/p6/episodes.csv). The initial two-policy evaluation is included once in the three-policy table.
- In the restored workspace run `physical-ai26-course-project/.venv/bin/python offline-checks/p6_eval_check.py three --verify`. See the [figure and table guide](contribution/README.md). Six formal seeds cover 15 policy runs of 50 episodes each. P1-B is a separate development check.

## Cross-team supplementary experiment (section 4.9)

The two comparisons reuse the same 50 V5-150 episodes. Each opponent contributed one archived run. [Episode records](../records/seed42-tera/episodes.csv) · [Statistical summary](../records/seed42-tera/summary.json)

## Earlier experiments

All paths are relative to the workspace root (personal archive). Every figure can be rebuilt offline (no simulator,
no GPU) with `physical-ai26-course-project/.venv/bin/python experiment_records/<script>`.
In this branch, six of these outputs are kept only under their report names in `contribution/figures/`:
`dataset_example_cup_v5_eval_ep0` → `fig_dataset_example`, `viz_cup_v5_eval_ep0_rerun` → `fig_dataset_viewer`,
`coverage_datasets` → `fig_coverage_iterations`, `carry_v5_vs_v78` → `fig_carry_overshoot`,
`p4_loss` → `fig_loss_p4` and `p1_rollout_frames_044936` → `fig_rollout_failure_modes`.

| Report item | Source | Rebuild |
|---|---|---|
| Fig. 1, dataset example (V5 ep 0, key frames 0/390/617/844/950) | `datasets/local/cup_v5_eval` via LeRobotDataset | `plot_dataset_example.py [repo] [episode]` → `figures/dataset_example_cup_v5_eval_ep0.{png,json}` |
| Fig. 2, official viewer | `lerobot-dataset-viz --repo-id local/cup_v5_eval --root datasets/local/cup_v5_eval --episode-index 0 --num-workers 0` (needs `.venv/bin` on PATH for the `rerun` binary), window captured with `xwd` | log `cup_v5_eval-viz-ep0.log` → `figures/viz_cup_v5_eval_ep0_rerun.png` |
| Table 2–4, dataset counts | `experiment_records/datasets.csv`, `PROJECT_HANDOFF.md` §0.2, §7 | — |
| Table 3, V7 series | `PROJECT_HANDOFF.md` §0.3, `diagnostics/v7*_seed505.jsonl` | — |
| Fig. 3, coverage; pair counts | `stores/<name>/dataset.ttl`, `my_specs/object_pose.ttl` (course `lattice_index`) | `plot_coverage.py` → `figures/coverage_datasets.{png,svg,csv,json}` |
| Fig. 4, carry V5 vs V7.8-C2 | `diagnostics/cup_v5_eval.jsonl` (attempts 1–3), `diagnostics/v78_seed505.jsonl` | `plot_v5_v78_carry.py` → `figures/carry_v5_vs_v78.{png,svg,json}` |
| Fig. 5, all three ACT runs | V3 and V5 local logs, E55 log under `glows-results/p3/`, final train configs | `plot_p4_loss.py` → `figures/p4_loss.png` and `figures/p4_loss.json` |
| Table 5–6, ACT settings | `physical-ai26-course-project/outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model/train_config.json` | — |
| Table 8, short tests | `experiment_records/rollouts.csv`, `rollout_episodes.csv`, `diagnostics/cup_v*_eval-rollout-diag-*.jsonl`, handoff §1 | — |
| §4.5 compare | `cup_v5_eval-compare-{h100,h20,h50,te}.log`, `figures/v5_compare/` (E48) | — |
| Table 7, checkpoints (P1, E50) | `physical-ai26-course-project/outputs/v5_ckpt_dev/b1/<ckpt>/` (official JSONL, diag, log, shots); workspace copies `diagnostics/p1-b1-<ckpt>-diag.jsonl`, `p1-b1-<ckpt>-{rollout,compare}.log`, `experiment_records/p1_b1_summary.json` | `python3 -I offline-checks/p1_ckpt_summary.py b1`; runs: `bash run-p1-ckpt.sh b1 <ckpt>` (needs the simulator) |
| Fig. 6, rollout frames | `outputs/v5_ckpt_dev/b1/044936/shots/` (xwd captures, every 4 s) | `plot_p1_rollout_frames.py` → `figures/p1_rollout_frames_044936.png` |
| §§4.3, 4.6–4.7, Table 9, Figs. 7–8 (P1.5, E51 revised) | E50 run dirs + `diagnostics/cup_v5_eval.jsonl`; front-camera pose from `eval/cup_stacking_eval.py` | `physical-ai26-course-project/.venv/bin/python -I offline-checks/p15_descent.py b1` → `experiment_records/p15_{episodes,demos}.csv`, `p15_summary.json`; figures `plot_p15_descent.py` → `figures/p15_descent_examples.png`, `figures/p15_along_after_align.png` |
| §§4.3, 4.7 and 5, Table 7b (P1-B, E52) | `outputs/v5_ckpt_dev/b2/{044936,056170}/` (official `20261219-160025.jsonl`, `20261219-161957.jsonl`, diag, logs, shots); workspace copies `diagnostics/p1-b2-*-diag.jsonl`, `p1-b2-*-{rollout,compare}.log` | runs: `bash run-p1b.sh` (simulator); analysis `physical-ai26-course-project/.venv/bin/python -I offline-checks/p15_descent.py b2` → `experiment_records/b2/` (`paired`, `by_ckpt`) |
| §2.4 ACT export rule, Table 4 `cup_v78_c2_act` row and caption (P2, E54) | `diagnostics/cup_v78_c2_act_b{505,707,808}.jsonl`, `record-cup_v78_c2_act_b*.log` (`EXPORT` lines), `p2-collect.log`, `experiment_records/p2_collect_selection.json`, `datasets.csv`; rule `cup_export_rule.py` (`p2-export-rule-1`) | runs: `bash run-p2-collect.sh` (simulator); selection `python3 -I offline-checks/p2_collect_select.py`; records `python3 -I experiment_records/build_records.py` |
| §2.4 merged set and data checks (E54) | `datasets/local/cup_v78_c2_act` (+ `.build.json`), raw batches `datasets/local/cup_v78_c2_act_b*` | `physical-ai26-course-project/.venv/bin/python -I offline-checks/p2_collect_merge.py build <staging>` then `... verify` → `experiment_records/p2_collect_verify.json`, logs `p2-collect-merge.log`, `p2-collect-verify.log` |
| §4.1 V7.8-C2 coverage, Fig. 3b, pair counts (E54) | `stores/cup_v78_c2_act/dataset.ttl` (`store.py ingest`), `store-verify-cup_v78_c2_act.log` | `plot_coverage.py --p2` → `figures/coverage_v5_v78.{png,svg,csv,json}` |
| §4.2 Table 4b, Fig. 4b; §5 acceptance rates (E54) | `diagnostics/cup_v5_eval.jsonl`, `diagnostics/cup_v78_c2_act_b*.jsonl`, `datasets/local/{cup_v5_eval,cup_v78_c2_act}` (still frames, lighting) | `physical-ai26-course-project/.venv/bin/python -I offline-checks/p2_collect_compare.py` → `experiment_records/p2_v5_v78_compare.json`, `p2_v5_v78_episodes.csv`, `figures/p2_v5_v78_demos.png`, log `p2-collect-compare.log` |
| Table 8 V7.8-C2 row, §§4.4–4.5 V7.8-C2 sentences (P3-C, E56) | `physical-ai26-course-project/outputs/v78_c2_dev/p3/056170/` (`official.jsonl` = `outputs/rollout/20261219-213807.jsonl`, `diag.jsonl`, `rollout.log`, `coverage.txt`, hashes, shots); V5 pair `outputs/v5_ckpt_dev/b1/056170/`; weights `glows-results/p3/.../056170/pretrained_model` (read-only) | run: `bash run-p3c.sh` (simulator); analysis `physical-ai26-course-project/.venv/bin/python -I offline-checks/p3c_check.py` → `experiment_records/p3c/{p3c_summary.json,p3c_episodes.csv}`, log `p3c-check.log` |
| Table 8b, §4.4 P4 paragraphs, §4.5 P4 coverage, §5 (P4, E57) | `physical-ai26-course-project/outputs/p4/{v3,v5,v78}/` (official `20261219-221840.jsonl`, `20261219-225532.jsonl`, `20261219-232724.jsonl`, `diag.jsonl`, `rollout.log`, `compare/`, hashes, shots); workspace copies `diagnostics/p4-*-diag.jsonl`, `p4-*-{rollout,compare}.log`, `p4-run.log` | runs: `bash run-p4.sh` (simulator); analysis `physical-ai26-course-project/.venv/bin/python -I offline-checks/p4_check.py` → `experiment_records/p4/{p4_summary.json,p4_episodes.csv}`, log `p4-check.log` |
| Table 8e and training duration | [E66–E68](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/continuation/RESULTS.md), [selection](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/continuation/selection.json), [confirmation](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/continuation/t-formal/summary.json) | `offline-checks/p5t_analysis.py t-dev --verify` and `offline-checks/p5t_analysis.py t-formal --verify` under the ACT environment. [Figure](../figures/p5t_outcomes.png) from plot_p5t.py. |
| Table 8d and §5 sampling test | [E64–E65](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/weighted/RESULTS.md), [paired summary](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/analysis_w/summary.json), [episode metrics](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/analysis_w/episodes.csv), `glows-results/p5w/` and `physical-ai26-course-project/outputs/p5/w/` | `offline-checks/p5w_check.py --stage w --seed 20261224 --verify` in the ACT environment. Rebuild the [figure](../figures/p5w_outcomes.png) with `experiment_records/plot_p5w.py`. |
| Table 8c, §5 P5-A paragraphs (P5-A5/A6, E62–E63) | `physical-ai26-course-project/outputs/p5/a/{v5,hybrid}/` (official `20261220-143557.jsonl`, `20261220-150916.jsonl`, `diag.jsonl`, `rollout.log`, `compare/`, hashes, shots); workspace copies `diagnostics/p5a-*-diag.jsonl`, `p5a-*-{rollout,compare}.log`, `p5-a-run.log`; training `glows-results/p5a/cup_p5a_hybrid_r1-train.log` (E62) | runs: `bash run-p5.sh --stage a --seed 20261221` (simulator); analysis `physical-ai26-course-project/.venv/bin/python -I offline-checks/p5_check.py --stage a --seed 20261221` → `experiment_records/p5/analysis_a/{summary.json,episodes.csv}`, log `p5-a-check.log`; failure stages `offline-checks/p5a_a6_summary.py` → `a6_detail.json`, `figures/p5a_outcomes.png`; grasp `offline-checks/p5a_grasp_check.py` → `grasp.json`; loss `experiment_records/plot_p5a_loss.py` → `figures/p5a_loss.{png,json}`. Do not publish V5 P5 shots flagged in `analysis_a/shots_v5.json` (441/485 contain other windows). |
| Wilson intervals | z = 1.96: 0/5 → 0–43.4 %, 1/5 → 3.6–62.4 % | — |

Notes
- Fig. 4 uses the pre-command `sm_log` on a common axis per start; the save rule's own values (post-step monitor,
  each run's own direction) are 0.596 / 0.339 / 0.017 mm for V7.8-C2 and are the ones quoted in Table 3.
- Table 4b and Fig. 4b use the pre-command `sm_log` with the goal = last reference of the phase and the direction from
  its first to its last reference, for both sets. The V7.8-C2 monitor values (post-step log) are listed separately in
  `p2_v5_v78_compare.json` (`monitor_p1_hand_mm`, `monitor_p5_hand_mm`; carry max 1.092 mm). Controller success
  (80/80), save rate (57/80) and ACT policy success (17/50 in P4) are different quantities.
- The V7.8-C2 set shares its first 36 starts and lightings with the 36 corresponding V5 starts selected from the 50 main-batch attempts; 14 starts come from the supplements, so the sets are only partly paired.
- `cup_v3_eval` and `cup_v5_eval` have identical initial cup positions (same collection seed 505); the coverage
  counts in Fig. 3 are therefore identical.

### Event analysis and completed replication

- `p15_summary.json` records `totals`, `by_ckpt`, `paired`, `chunks` and individual `rows`. The ten aligned failures
  use `exclusive == "aligned, failed"`. The offset fields are `hold.hand_rel_blue_change` (net) and
  `hold.peak_rel_xy_mm` (maximum excursion relative to lift). `D_uncertain` and `D_timing_unstable` differ.
- The command analysis uses complete [b−10, b+9] windows during the hold. Loss timing uses all first X events
  with a previous refresh. The two windows are reported together. The signed command in `trace_full` is rounded.
  The raw-command event in `cup_diag.py` defines R. The last control step has no position sample.
- [P1-B results](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/PROJECT_HANDOFF.md#p1b-result) use `experiment_records/b2/p15_summary.json`.
  Compare the two batches separately. For P1-B, match rows by episode and require an observed A for both
  checkpoints (18 pairs), then X for both (eight pairs) before counting observed recoveries B.
  The 23 aligned failures use `exclusive == "aligned, failed"`, grouped by checkpoint and `D_class`.


- Table 4 uses the saved frame counts from `datasets/local/<dataset>/meta/episodes/*/*.parquet` (column `length`). V5 has 811–1,036 frames per episode, median 891. Simulator step counts include five additional steps.

## P4 diagnostics and proposed follow-up (2026-12-20)

- For §§4.6 and 5, use `experiment_records/p4/p4_episodes.csv`. Pair V5 and V7.8-C2 by `ep` after checking
  the 50 matched scenarios in `p4-check.log`. Retain pairs with nonempty `A` in both rows. Count
  `status == "succeeded"` in those 20 pairs (6 V5, 13 V7.8-C2). This exploratory subset is separate from Table 8b.
- Within each model, filter `exclusive == "aligned, failed"` and count `D_class` at the 5 mm threshold.
  Loss before descent occurred in 16/18 V5 and 7/9 V7.8-C2 cases. The high-altitude count in §4.4 measures a different event.
- For Table 6, E55 hardware, elapsed time and loss, see `experiment_records/GLOWS_AI_P3.md` §3 and
  `glows-results/p3/cup_v78_c2_act-train.log`. The four local runs in `training_runs.csv` exclude E55.
- P5-A pilot in §5 uses [E59](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/A2.md) and [E60](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/A2R.md). Both use the same ten development starts. The E60 temporary dataset is no longer present. The audit JSON and diagnostics remain. P5 ACT results (E63) are in [A5](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/A5.md) and [A6](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/A6.md); seed 20261221 differs from P4, so Table 8c is kept separate from Table 8b. The grasp numbers in §5 come from the first `close` event in each `diag.jsonl` attempt; the lift McNemar (p = 0.013) and seen/unseen splits are post hoc.
- Table 4 uses 40 + 50 + 50 + 50 + 57 saves, with 7 surplus excluded only from the selected count. The merged dataset is counted once. The last row reports frames for its 50 selected episodes.
- [Assignment checklist](REQUIREMENTS.md) and [P5 protocol](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/P5_RUNBOOK.md) track remaining work. The [public dataset audit](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/hf_20261220/README.md) informs experiment design only. Its revisions do not substitute for the team's resource links.

## P5-C recovery and grasp analysis

- [C3 dataset](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/c3/README.md) and [C4 checkpoint verification](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/c4/README.md).
- [C5 official paired outcomes](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/c5/README.md) and [C6 approach and replay](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/c6/README.md). C6 reuses C5 trajectories. The 200 open-loop predictions use archived demonstration frames and add no evaluation episodes.

- [C7 closed-loop input replay](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p5/c7/README.md) covers 20 new development pairs, 80 stored inputs and 160 predicted chunks. The C5 displacement comparison reuses the archived trajectories.
