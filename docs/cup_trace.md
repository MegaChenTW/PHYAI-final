# Diagnose Cup Stacking attempts offline

Run from the repository root in the general environment. The CLI reads the [capture audit](cup_capture.md) on the CPU. It leaves the simulation, recordings, official log and score unchanged. A fresh output directory keeps different analyses separate.

```bash
run=outputs/runs/p2_act
python -m scripts.cup_trace \
  --audit "$run/audit.jsonl" --rollout-log "$run/rollout.jsonl" \
  --out-dir outputs/diagnostics/p2_act --frames
```

- Omit `--frames` for CSV and JSON only. Add `--frame-episodes 0 3 7` to restrict images while analyzing every episode. To read moved recordings, pass `--clips-dir` pointing at the folder containing `metadata.jsonl` and the MP4s.
- Add `--run-id ID` to select one run in an appended audit. The ID comes from the capture header. An experiment label can correspond to several runs.
- Omit `--rollout-log` for generation. For rollouts without that option, the audit status is unverified. Use the original rollout JSONL for official scoring and `scripts/store.py compare`.
- Use `python -m pytest -q tests/test_cup_trace.py` to rerun CPU checks with synthetic inputs and the real capture and rollout-log writers.

## Outputs and comparison

| File | Contents |
| --- | --- |
| `episodes.csv` | One row per episode ID across both inputs. Includes initial poses, final signed offsets, measured motion, hand coverage, first sustained clearance and strict-hit steps, outcome sources, comparison flags, issues, failure stage, finding and evidence step. |
| `trajectory.csv` | One row per recorded reset or physics step, ordered by episode and step. Includes both cup roots, blue minus pink, end-effector position, both finger joints, derived distances, phase if present and the observed strict verdict. Missing quantities are blank. |
| `summary.json` | Source header and paths, diagnostic thresholds, separate official and audit counts, strict verdict counts, comparison counts, stage counts, per-episode issues and evidence errors. |
| `evidence.csv` and `frames/*.png` | Optional frame index and labeled images. A single image can serve several roles. The summary counts distinct images. |

Join by `run_id` and zero-based `episode`. Parallel slots can finish out of order. `env_id` identifies the slot and `attempt` is one-based. Positions are in metres relative to the environment origin. Time is in simulated seconds. All motion metrics use samples from 0.50 s onward, except hand coverage and minimum hand distance, which use the complete trace.

The CLI reads official files with the course rollout-log reader. It checks task, seed, checkpoint and environment count before pairing IDs. Each initial cup coordinate must agree within 0.00001 m. `status_match` compares the audit outcome with the official status. `strict_match` compares the terminal XYZ verdict with the official outcome for finished episodes. The [official predicate](../eval/cup_stacking_eval.py) uses the signed blue-minus-pink offset at simulation precision, with absolute X and Y each at most 20 mm and Z from 80 to 100 mm inclusive. A rollout should stop on its first hit. Only finished official episodes contribute to the success denominator.

For generation the diagnostic outcome uses final strict geometry. The collector's own XY acceptance remains in `audit_status`. A transient strict hit followed by a failed final position stays visible. Successes and aborts have an empty failure stage. A missing or contradictory measurement never reverses an official outcome.

Exit code 0 means the requested analysis completed, including any ambiguous failures. Code 1 flags evidence errors or inconsistent or incomplete traces and keeps the reports for review. Code 2 indicates invalid inputs, a header mismatch or an output directory that already contains files.

## Conservative stage rules

These labels describe observed progress. They are hypotheses for reviewing failures, with no contact sensor or direct measure of grasp force. The numerical cutoffs below are analysis choices. They leave the official tolerances unchanged.

The cups can drop onto the table immediately after reset. The reference position is the coordinate-wise median from 0.25 to 0.50 s. At least two samples must be present, with at most 5 mm span on each axis. Require a blue horizontal shift of at most 15 mm during settling, references within 10 mm vertically and post-settling pink displacement of at most 20 mm. A sustained event spans at least 0.10 s of consecutive samples. Missing cup samples, skipped steps, mismatched terminal data and contradictory verdicts prevent stage assignment.

Hand distance is the 3D distance between the named end-effector frame and the blue root. Near means at most 45 mm. Finger gap is the sum of the two measured finger positions. Each reading must be between −3 and 43 mm to allow small excursions around the 0–40 mm targets. Open means a gap of at least 75 mm, nearly empty means at most 10 mm and narrowed means more than 10 mm through 60 mm. Values in between remain ambiguous.

| Stage | Required evidence in a failed attempt |
| --- | --- |
| `approach` | Blue stayed within 15 mm horizontally and 10 mm vertically of its settled position. The hand remained farther than 85 mm from blue throughout a complete end-effector trace. |
| `grasp` | The same stationary blue cup and complete hand data. Either the fingers stayed open throughout the motion while the hand came near for a sustained interval, or they changed from open near blue to a sustained nearly empty gap, with the closing transition near blue. |
| `lift` | Blue stayed within 15 mm horizontally. After an open reading, the narrowed hand stayed near blue from its low position through a rise of at least 25 mm by both hand and cup. The cup sustained this rise but never rose 80 mm. |
| `transport` | Blue sustained at least 80 mm rise and 80 mm height above pink together. From that point, while at least 50 mm above its own reference, it never reached a horizontal distance of 60 mm or less from pink. A later table slide is excluded. |
| `alignment` | Following the same clearance, the elevated cup stayed within the 60 mm horizontal region for a sustained interval, but never met both official horizontal tolerances while elevated. |
| `release` | Following clearance and sustained entry into the 60 mm region, the measured fingers reopened while the hand was near blue and blue was horizontally aligned over pink. Within the preceding 0.50 s the nearby fingers were narrowed over the aligned cup for a sustained interval. Within the next 0.50 s the gap was open, blue had descended at least 25 mm and hand distance had increased at least 25 mm together for a sustained interval. The surrounding hand trace must be complete. |
| `unknown` | Evidence is insufficient or conflicting. Examples include a stationary blue cup with missing hand telemetry, a brief bounce, multiple elevation intervals, a displaced target, horizontal alignment with no observed release, or reopening without measurable separation. |

## Reading frames

Extraction checks the run manifest, clip name, episode, slot, status, sampling interval, presentation timestamps and decoded count. Frame zero corresponds to reset. Frame *i* corresponds to step *i* × `video_stride`. The selected views show reset, a diagnostic event or first strict hit when available (otherwise the midpoint), and the last recorded frame. If the requested step lies between images, the tool uses the preceding frame. `evidence.csv` preserves both `requested_step` and `frame_step`. Captions show that actual sample's measurements separately from the episode outcome, leaving the original camera pixels intact.

In the older `p2_act` example, both 20 s attempts timed out. Neither blue cup rose even 0.01 mm above the settled reference after 0.50 s. No hand positions were logged, so both failure stages remain `unknown`. The last image is frame 239 at step 1195 (19.917 s). The terminal coordinates at step 1200 come from the pre-reset audit and have no matching video frame.
