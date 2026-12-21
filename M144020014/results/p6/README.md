# P6 raw outputs

Raw outputs behind the P6 decision: dataset verification, training and the matched evaluation of V5, T15 and V5-150 on the same 50 scenes (seed 20261230). Summaries built from these files are in [`../../records/p6/`](../../records/p6/).

| Folder | Content |
|---|---|
| [`verify/`](verify/) | Verification store of the 150-episode dataset `cup_v5_p6_150`: `dataset.ttl`, the object_pose spec, findings and coverage figures, plus the ingest and verify logs, coverage and merge checks, and the source batch list (`sources.json`) |
| [`train/`](train/) | Training log of V5-150 (command, GPU, package versions, loss) and the SHA-256 manifest of checkpoint 168510 |
| [`eval/v5/`](eval/v5/), [`eval/t15/`](eval/t15/), [`eval/v150/`](eval/v150/) | For each policy: the official per-episode log (`official.jsonl`), the rollout command and stdout, hashes of the evaluator and checkpoint, and the `store.py compare` output with figures |

| Policy | Checkpoint | Success |
|---|---|---:|
| V5 | `056170` | 25/50 |
| T15 | `168510` | 34/50 |
| V5-150 | `168510` | 45/50 |

Every run used the unmodified `eval/cup_stacking_eval.py`, action horizon 100, one environment and 20 s episodes.

Absolute local paths were shortened to paths relative to the workspace root, the folder that holds `physical-ai26-course-project/`. The edited text files therefore no longer match the SHA-256 values recorded at run time. The unedited originals are in the [personal archive](https://github.com/z631200/physical-ai26-course-project/tree/cup-stacking-v7-results/local_workspace/experiment_records/p6). Screenshots and per-step diagnostics were left out because of their size.

The dataset and the V5-150 checkpoint are on Hugging Face:

- Dataset: [`edu631200/cup_v5_p6_150`](https://huggingface.co/datasets/edu631200/cup_v5_p6_150), revision `647d6b9d9b7ddd69b2efff692d7b504a0502a9d4`
- Checkpoint: [`edu631200/act_cup_v5_p6_150`](https://huggingface.co/edu631200/act_cup_v5_p6_150), revision `efb6f0cda083ca2a2715396dad7b0e49781dd83a`
