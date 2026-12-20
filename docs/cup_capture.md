# Optional Cup Stacking capture

Both `scripts/datagen/generate.py` and `scripts/rollout.py` can read the existing camera observations and cup poses. All outputs default to off. Set any combination of the following variables in the simulator environment before running the usual command with `--enable_cameras`. Use distinct paths for the live image, audit and official rollout log.

| Variable | Output |
| --- | --- |
| `CUP_LIVE_PATH` | Exact file path to a JPEG. The front view is on the left and the wrist view on the right, together 1280 × 480 with the course cameras. The writer replaces the file atomically up to about 12 times per wall-clock second. Reopen the path for each new image. The preview follows the lowest active environment index. |
| `CUP_RECORD_DIR` | A new `<run_id>/` directory containing `metadata.jsonl` and one H.264 MP4 per counted attempt, including failures. The CPU encoder uses the same views at a fixed simulation-time interval. At 60 simulation steps per second, frame zero is the reset and subsequent frames are five steps apart. |
| `CUP_AUDIT` | Path to an append-only JSONL file. It receives one header per run, then reset, motion and result records for each counted attempt. Audit alone reads no images. |
| `CUP_EXPERIMENT_ID` | Optional label in both headers. The default is the unique run ID. |

For example, from the repository root in the simulator environment, the following command observes two state-machine attempts. It leaves the LeRobot dataset untouched.

```bash
CUP_LIVE_PATH=outputs/cup/live.jpg \
CUP_RECORD_DIR=outputs/cup/recordings \
CUP_AUDIT=outputs/cup/audit.jsonl \
CUP_EXPERIMENT_ID=smoke-sm \
python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 \
  --num_demos 2 --num_envs 1 --seed 42 --device cuda --enable_cameras --headless
```

Use the same variables with the [official rollout command](rollout.md#3-run-rollout) and its own experiment ID. Keep the original rollout JSONL for `store.py compare`. The capture hooks never select episodes for export, change the policy, trigger a render, or reset an environment. Encoding and file writes take wall-clock time. Leave live and recording off for high-throughput batches.

## Reading the audit

Use `run_id` and `episode` to join the audit with metadata. The header identifies the task, controller, seed, checkpoint, rollout log path, simulation step duration and video cadence. The metadata file omits motion rows. All other records identify the zero-based `env_id`, zero-based `episode`, one-based `attempt`, simulation `step` and `sim_time_s`. Generation counts the entire last round and starts from the existing recorded count on resume. Rollout episode IDs match the official JSONL, including partial last rounds.

- `type=reset` gives both initial cup positions before the first action. A final recorder flush starts no attempt.
- `type=step` gives the post-physics positions and the state-machine phase used for that action when available. `blue_xyz` and `pink_xyz` are root positions in metres relative to the environment origin. `delta_xyz` is blue minus pink. The audit also includes `ee_xyz` for the named end-effector frame and `finger_pos` for the two measured finger joints in metres when available. The observer samples terminal positions through the recorder's pre-reset callback. It discards any camera observations returned after the slot has automatically reset, so a clip can end just before its terminal step.
- `type=result` repeats the final positions and records `status`, `reason`, the first sampled `first_strict_step` (null if never observed) and the video filename and frame count when available. Each rollout slot ends at its first termination or timeout. Interrupted attempts are marked `aborted`. Missing or non-finite measurements have null positions and verdicts.

**Interpret the two verdicts separately.** `strict_success` evaluates [the official geometric predicate](../eval/cup_stacking_eval.py) on that sample, using the original tensor precision. Both absolute horizontal offsets must be at most 0.02 m and the blue root must be 0.08–0.10 m above the pink root, inclusive. A temporary match during generation can disappear before the final sample. The result's `status` preserves the actual controller outcome. The [state machine](../packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py) accepts absolute offsets below 0.05 m in each horizontal axis and ignores height. Its recorded successes can therefore fail the strict check. Only the official rollout log reports graded outcomes.

Run `python -m pytest -q tests/test_cup_capture.py` to check the observer with CPU tensors and synthetic frames without launching Isaac Sim.

For per-episode failure stages, full trajectory CSVs, comparison with the official rollout log and annotated frames, see [Diagnose Cup Stacking attempts offline](cup_trace.md).
