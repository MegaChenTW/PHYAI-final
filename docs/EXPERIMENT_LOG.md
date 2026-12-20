# Experiment log

## Host and versions · 2026-12-20

Base `0f5a6214860e925da41fee4ad5d2df57d0338907`, branch `b_M144020013`. IsaacLab submodule `4df6560e187f2cc66685b41b21b259f4485d0c22`. Python 3.11.18, Isaac Sim 5.1.0.0, Isaac Lab 0.54.3, LeIsaac 0.4.0, LeRobot 0.4.4. Driver reports maximum CUDA 13.0. The general environment has PyTorch 2.7.0+cu126 and an incompatible TorchCodec runtime. B observed a Blackwell kernel failure there. Use general for CPU verification and PyAV inspection, PyTorch 2.7.0+cu128 from .venv-sim for ACT and simulation, each with one visible GPU. No changes to system packages.

| Purpose | Physical ID | Bus | CUDA UUID | Process mapping |
| --- | --- | --- | --- | --- |
| Sim, render and rollout | 0 | C1:00.0 | GPU-dc2faf2a-b0c9-6156-b7bc-6c43b8c18202 | cuda:0 |
| ACT | 1 | E1:00.0 | GPU-20e6ce9c-a1ad-b1b9-2351-a0983a7e8aed | cuda:0 |

## Live validation · P1 · 16:15–16:17

Command: `bash outputs/coord/start >outputs/coord/first.log 2>&1`. The temporary preview wraps the official generator with camera reads and position checks. Seed 73, headless, single env, no recording to LeRobot. Vulkan reports only GPU 0 active. PID 2816813 had 819 MiB C+G plus an 8 MiB inactive graphics context on card 1 during initialization. With the scene running, GPU totals were 6405 and 20 MiB. NVENC encoded 300 paired images at 30 fps, 10 s simulation time. Attempt 1 met the strict x/y/z test on step 516 with offset (2.54, 0.87, 98.19) mm. Attempts 2 and 3 met it on steps 517 and 518. Attempt 4 stopped with SIGINT. The GUI-free GLFW warnings did not prevent camera rendering. The separate web process stayed alive during simulator replacement. No Windows VPN, system firewall change or public bind.

## Smoke dataset · P2 · 16:17

`bash outputs/p2/start >outputs/p2/collect.log 2>&1`. Seed 2026, eight scheduled attempts, official default state machine and LeRobot v3 recorder. Sampling at 60 Hz with 30 Hz camera refresh and five initial steps skipped. The generator accepts |dx| and |dy| below 5 cm without testing height. We also check |dx| and |dy| at most 2 cm, 8–10 cm above the target and report both any-frame and final-frame counts. A saved episode alone is not evidence of official success.

P2 finished at 16:21:58. Attempts 1–5, 7 and 8 were saved. Attempt 6 failed the scripted completion check, with no observed strict hit. All seven saved demonstrations (4,165 frames) reached and retained the 2 cm / 8–10 cm geometry. Two gripper transitions per episode. Official LeRobot visualizer exports and camera/joint figures for episodes 0 and 6 are under `outputs/p2/` and `outputs/p2/last/`. The exact CLI is in [reproduction](REPRODUCE.md). Dataset hashes: `outputs/p2/dataset.sha256`. Coverage `outputs/p2/verify/report.md` shows 2/16 cells per cup, 28 violations, one warning for a recorded blue x of 9.00386 m. Its first simulator sample was x 8.99915 m. The five skipped steps can move positions across boundaries.

### P2 training and rollout · 16:21:59–16:24:26

`bash scripts/cup_pipeline/train.sh datasets/local/cup_p2 p2 10 2 10`. Seed 1000, batch 2, 10 updates, LR 1e-5, default ACT chunk and horizon 100. Loss dropped from 93.459 to 17.346. Reload passed on GPU 1 with one finite 8-vector. Weights SHA-256 `75dac1ac7c4f393309762a818cfc4f0dc879fe275ee12cdec3c4ece18046ebaf`. The original loader removed use_peft=false from the smoke configuration. Future runs copy it first. `bash scripts/cup_pipeline/sim.sh record p2_act 47 2 1 act outputs/train/p2/lerobot/checkpoints/000010/pretrained_model`. Both trials timed out without lifting. Both were outside the training coverage. In-coverage N/A, out-of-coverage 0/2, Wilson 95% interval 0–65.8%. See `outputs/p2/compare/report.md`, `outputs/runs/p2_act/` and `outputs/coord/orca-shot-act{,2}.jpg`. Windows Electron showed distinct attempts. No model selection used these trials.

### Throughput and tooling

`CUP_CACHE=1 bash scripts/cup_pipeline/train.sh datasets/local/cup_p2 bench 120 16 120 --log-freq 10` ran 16:22:19–16:22:47, overlapping rollout. No training on GPU 0. Sim PID 2895746 used 6932 MiB on GPU 0 and an 8 MiB inactive graphics context on GPU 1. ACT PID 2897030 used 9130 MiB on card 1. Samples at `outputs/coord/parallel{,-dmon}.txt`. P2 cache matched the official PyAV outputs at indices 0, 594, 2082, 3570 and 4164. `CUP_CACHE=1 bash scripts/cup_pipeline/train.sh datasets/local/cup_p2 p2_preflight 20 16 10 --log-freq 5` repeated the latest wrapper with two saves and strict normalization/reload checks. Both checks are excluded from formal comparisons. Win32 TensorBoard evidence: `outputs/coord/tensorboard.jpg`.

Supplementary V-AUG uses a separate store and 3 × 3 grid, 2500–8000 intensity, 3000–6500 K, two demonstrations per cell. Coarse cells test broad changes in illumination while limiting empty categories. P2 covers 1/9. The course JSON writer could not encode Decimal boundaries or tuple indices. The export-only fix keeps numeric values and uses string representations of coordinate arrays as keys. The first three attempts are preserved under `outputs/p2/lighting*`. The successful invocation is `bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.lighting datasets/local/cup_p2 outputs/p2/light --log outputs/runs/p2_act/rollout.jsonl`.

## E1 · started 16:24:27

`bash scripts/cup_pipeline/sim.sh live e1 1101 100 4 collect local/cup_e1 50`. Four synchronized slots, official controller, training-only final placement filter. The source snapshot `outputs/runs/e1/generate-at-launch.py` matches the saved SHA-256. Later additions to the generator affect only the new sampling profiles. Audit rows at this revision use zero-based episode numbers and no hand telemetry. Attempt 4 first met the geometry at step 505, but the placement failed at step 600. Keep it out of the training set while respecting the original first-hit evaluation.

### Independent CPU verification and Windows replay · 16:38–16:47

Orca integration revisions 47282f8, 7810958 and 5ba1289 include the four initial handoffs, Windows playback and the follow-up work in a78e390 (trace) and 91950ac (merge). The coordinator ran the complete general-environment tests on the integrated checkout, with 256 passing and four TorchVision deprecation warnings in 95.55 seconds. Evidence is in `outputs/coord/suite3.log`. The follow-up commands in [reproduction](REPRODUCE.md) verified 4,165 frames, 14 boundary samples, 14 coverage positions, all seven source hashes, two official timeouts and six evidence frames. Both old traces lacked hand observations and neither showed blue lift. The failure stage remains unknown. The paired analysis subsequently added groups for changes in coverage and Wilson intervals for gains among discordant outcomes. Thirteen focused tests passed under e3dbb92. No score changes.

The Win32 browser reported readyState 4 and 1280 × 480 moving video for both a 10-second state-machine recording and a 20-second ACT pilot timeout at `/recordings`. The updated live tab separately showed the E1 stream with frame age 0.1 s. Evidence `outputs/coord/replay.jpg`. The Rerun exports for pilot episodes 0 and 6 each contain 595 samples, nine state channels and eight action channels matching the source samples. Each camera had 595 encoded image entries. Pilot figures in `outputs/report-tests/` serve as layout checks only. The report uses the frozen formal data.

### E1 collection completed · 16:54:52

Elapsed 30 min 25 s on GPU 0. Of 72 attempts, 50 were saved, 19 failed the end-of-script check and three successful slots ran after the quota had been filled. There were 63 first hits under the public geometry, including 10 transient hits that did not persist. Those are scripted trajectories, separate from graded ACT rollouts. Median first hit was step 517. The launcher reported a Python resource-tracker warning about one semaphore at exit. The final dataset was readable. All seven recorded file hashes passed again after the additional integrity checks.

```bash
.venv/bin/python scripts/cup_pipeline/check_collection.py outputs/runs/e1 datasets/local/cup_e1 50
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/collection_evidence.py outputs/runs/e1 datasets/local/cup_e1
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/e1/audit.jsonl --out-dir outputs/diagnostics/e1
bash scripts/cup_pipeline/general.sh python -m scripts.cup_merge check --dataset datasets/local/cup_e1
bash scripts/cup_pipeline/general.sh python report/figures/gen_fig_visualizer.py outputs/study/e1/local_cup_e1_episode_49.rrd datasets/local/cup_e1 49 report/figures/visualizer
```

The 29,750 samples have 50 valid final poses and 50 close/open pairs. The last episode's two 595-image streams and all action and joint channels were read from the official Rerun recording. Frame 235 is the close command, 456 the highest blue position, 515 the release command and 594 the final recorded state. The maximum absolute final horizontal offsets were 15.49 mm and 14.02 mm. Final height differences were 91.38–92.49 mm. All 100 boundary samples passed the independent LeRobot reader. The additional pose comparison matched 50 first and final measurements with their corresponding accepted slots. Between reset and the first recorded sample the blue and pink medians moved 6.10 and 4.71 mm in XY. Sixteen of 50 changed at least one grid cell. See `outputs/runs/e1/{attempts.csv,collection.json,starts.csv}` and `outputs/study/e1/quality.csv`.

The official VB-POSE check found 5/16 blue and 3/16 pink cells covered, 24 violations and one warning for an out-of-area blue sample. Lighting covered 2/9 cells with 7 violations. Keep both specifications fixed. Dataset manifest SHA-256 `2a5e0eccc489650666de408e0375b1a187d29f497c6cb7a1e5e089a003e55dad`.

### E1 fit and E2 addition · started 16:54:53

Local revision `fcae58516fe027e454f762a00f8f47a7841ef8b7`. The integration tests passed 257 checks with four TorchVision warnings. Run IDs `cup-fit-e1` and `cup-next` are independent tmux sessions. The final E1 validation opened a separate store. GPU 1 training starts after the two coverage checks. GPU 0 uses the public position bounds and unchanged training lighting. The E2 reset sampler is independent of any model output.

```bash
bash scripts/cup_pipeline/fit.sh e1
bash scripts/cup_pipeline/sim.sh live add_random 1102 200 4 collect local/cup_random 50 random
```

The first four wider-range attempts logged all 600 end-effector and finger samples. Three were accepted. Their minimum measured finger gaps were 45–48 mm. The rejected trial also lifted its cup, so a failed placement can occur after a successful pickup.

### First training and collection checks · 16:57–17:10

The E1 loader decoded 29,750 paired images into CPU memory and compared five samples with the stock reader before the first optimizer update at 16:57:56. At 17:06:18, the first 5,000-step save contained 234 finite tensors. The 50-update loss was 0.17174. SHA-256 in `outputs/coord/e1-5000.sha256`, Windows TensorBoard evidence `outputs/coord/board-e1.jpg`. This save was excluded from formal model selection. On GPU 1 the 20,000-step run sustained about ten updates per second with the simulator active on GPU 0. The GPU reported a software power cap and no thermal slowdown.

Of the first 68 wider attempts, 46 qualified, 21 failed the scripted check and one passed that check but failed the final geometric test. The [collection amendment](PROTOCOL.md) was committed in d8b914a before any E3 attempt. The file `outputs/runs/add_random/cup-sampling-at-launch.py` records the E2 sampler at launch. The development candidate list and comparison pairs in `report/study.json` were frozen at b7d5df6 before full-length ACT evaluation. The tie breaker prefers the original action horizon then the earlier experiment ID.

### E2 addition and merge · 16:54:53–17:12:17

The final metadata was flushed at 17:11:49 (16 min 56 s). The recorder again reported one semaphore at shutdown. Of 76 attempts, 50 were saved, 23 failed the script, one failed the added final geometry check, and two would have passed after the quota was met. Of 55 trajectories with a strict hit, three subsequently lost it. Diagnostic stages for the 24 failed final geometries were one grasp, four transport, five alignment and 14 unknown. No geometric outcome is a policy score. In 17 of 50 saved demonstrations at least one cup changed cells before recording. Four first recorded cup locations were outside the public bounds. Seed replay recovered all 76 proposed pairs within 0.00144 mm per axis. Minimum separation at reset was 110.15 mm.

```bash
bash scripts/cup_pipeline/assemble.sh e2
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/add_random/audit.jsonl --out-dir outputs/diagnostics/add_random
```

Revision b7d5df6. Both commands ran on the CPU in separate sessions, `cup-merge-e2` and `cup-trace-e2`. Independent LeRobot checks passed for 100 episodes, 59,500 frames, 200 camera and action boundary samples and 200 first positions. The E1 files retained all seven hashes. See `outputs/coord/e2-merge.log`, `datasets/local/cup_e2/merge_manifest.json`, `outputs/runs/add_random/collection.json` and `outputs/diagnostics/add_random/episodes.csv`. The general test run at this revision completed with 267 tests passing and four TorchVision warnings in 104.47 s. See `outputs/coord/suite5.log`.

### Parallel recording, batch mode and Windows reset check · 17:11:58–17:17:32

These are engineering checks, excluded from model selection and scores. Both ACT checks use the same ten-step P2 weights, seed 47 and all eight slots in one batch. GPU 0 used about 8.3 GiB with 8-way recording. GPU 1 continued E1 independently. The first command ran at b7d5df6. The remaining simulator commands ran at 92b73f7 after disabling the secondary viewport setup for batch jobs.

```bash
bash scripts/cup_pipeline/sim.sh record p2_multi 47 8 8 act outputs/train/p2/lerobot/checkpoints/000010/pretrained_model 100
bash scripts/cup_pipeline/sim.sh batch p2_batch 47 8 8 act outputs/train/p2/lerobot/checkpoints/000010/pretrained_model 100
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval compare --verification outputs/p2/verify --rollout-log outputs/runs/p2_multi/rollout.jsonl --expected-trials 8 --output outputs/p2/parallel
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval compare --verification outputs/p2/verify --rollout-log outputs/runs/p2_batch/rollout.jsonl --expected-trials 8 --output outputs/p2/batch
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/p2/parallel --candidate outputs/p2/batch --output outputs/p2/batch-vs-record
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/p2_multi/audit.jsonl --rollout-log outputs/runs/p2_multi/rollout.jsonl --out-dir outputs/diagnostics/p2_multi --frames
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/p2_batch/audit.jsonl --rollout-log outputs/runs/p2_batch/rollout.jsonl --out-dir outputs/diagnostics/p2_batch
bash scripts/cup_pipeline/sim.sh record preview 73 3 1 demo
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/preview/audit.jsonl --out-dir outputs/diagnostics/preview --frames
```

The coordinator edited sim.sh during the recording pilot. Bash encountered an unmatched quote when it resumed reading the changed file after the official rollout had closed its log. The final shell copy did not run. The original `outputs/rollout/20261220-171217.jsonl` contained the expected nine rows. After checking all episodes, we copied that exact file to `outputs/runs/p2_multi/rollout.jsonl`. The byte comparison passed. The archived launch sources have the recorded checksums. Further wrapper edits are made only while idle. The batch run used the new wrapper successfully, skipped the extra Kit windows, kept both 480 × 640 observations, produced no clip and left the preview file untouched.

Both ACT checks had 0/8 successes and 0 aborted episodes. The complete log contents matched after removing only the differing checkpoint directory names. Every outcome agreed with the pre-reset geometry. All 16 traces had 1,201 finger and end-effector samples each and stopped at 20 s. All eight starts were outside P2 coverage and each failure was consistent with an approach miss. Win32 evidence `outputs/coord/win-8pilot.jpg`. The integrated recorded preview (seed 73) repeated all three scripted first hits at steps 516, 517 and 518. Their terminal heights were 92.49, 92.04 and 92.35 mm above pink. The three 12 fps files in `outputs/runs/preview/clips` contain 121 frames each, including reset and final placement. Windows images `outputs/coord/preview-{lift,stack,reset}.jpg`. Separate from the original 30 fps NVENC clip.

### Scripted grasp timing diagnostic · 17:20:03–17:26:57

All ten E2 random attempts with blue reset x below 8.90 m and y at least 6.53 m lost the placement by the end. They were attempts 11, 18, 21, 33, 37, 47, 59, 66, 71 and 76. In nine, the maximum blue rise was less than 10 mm. The hand often reached the cup but the fingers subsequently closed almost completely. See `outputs/diagnostics/add_random/episodes.csv`. We suspected closure occurred before the hand could settle. The scheduled [probe commands](REPRODUCE.md#separate-scripted-timing-diagnostic) were separate from ACT and used no training recorder. The first three rows below re-use ten location pairs selected after observing the collection. The last four are the predeclared independent check. Each hand trajectory was measured at the last open step, then the first geometric hit and final hit were counted. The actual simulator starts matched exactly within each seed.

| Run suffix | Revision | Wall time | Terminal hits | Timing in steps for phases 0, 1 and 6 |
| --- | --- | --- | --- | --- |
| 2210_0 | 91bbaec | 50 s | 0/10 | 160, 80, 80 |
| 2210_15 | 91bbaec | 49 s | 1/10 | 145, 95, 80 |
| 2210_late | a612edb | 49 s | 6/10 | 160, 95, 65 |
| 2211_0 | 8838b9f | 48 s | 0/10 | 160, 80, 80 |
| 2211_late | 8838b9f | 49 s | 5/10 | 160, 95, 65 |
| 2212_0 | 8838b9f | 49 s | 1/10 | 160, 80, 80 |
| 2212_late | 8838b9f | 48 s | 3/10 | 160, 95, 65 |

The initial comparison was recorded at 91bbaec with the original two timing options. The later reproducer supports both legacy options and a close delay. No ACT action, parameter or score was used. The original and earlier-descent arms each produced three peak lifts ≥80 mm and seven nearly empty closures. Delaying close raised this to ten lifts with no gap ≤10 mm. Among the 20 new starts (seeds 2211 and 2212), the original schedule gave 6/20 lifts and 1/20 final hits. Delaying closure gave 19/20 lifts and 8/20 final hits. Seven gained and none lost final placement. First-hit counts 1/20 and 10/20. Median horizontal hand error before closing fell from 11.96 to 5.12 mm. The post-release retreat was 15 steps shorter, so the final hit alone does not isolate the reason for the difference. These are state-machine results on two cells, with no estimate of ACT improvement. Evidence under `outputs/runs/probe_<suffix>`, `outputs/diagnostics/probe_<suffix>` and `outputs/coord/probe-{2210-extended,2211,2212}.csv`. Formal collection and evaluation remain unchanged.

### Windows paired viewer · 17:25

D completed a follow-up worktree task with commit 5f3d0b7 (integrated in d3d3e71). The coordinator reran the Chrome H.264 fixture test on Linux with Node 20.20.2 and the project FFmpeg. The single-, two- and four-policy cases passed. See `outputs/coord/viewer-fixtures.log`. The read-only index, split and hash checks are in 08ef394. The loopback page is served at `/trials`. An empty index remains visible until a complete formal analysis is loaded.

### E1 checkpoint verified · 17:31:25

Revision fcae585, training wrapper duration 36 min 11 s including decoding, peak allocated CUDA memory 7,359,006,208 bytes on GPU 1. The 20,000-step save at `outputs/train/e1/lerobot/checkpoints/020000/pretrained_model` has SHA-256 `0f137d86e00d309acf050a572a4d0db41ec124624d365c3e67246236a41142d6` for model.safetensors. All 234 tensors were finite at each save. The final 50-update mean was 0.04786 and the final 500-update mean 0.04686. The earlier 500-update means ending at steps 5,000, 10,000 and 15,000 were 0.18571, 0.08205 and 0.05727. LeRobot normalization, reload and finite [1, 8] inference passed, then all seven dataset hashes matched. The metrics, chart and evidence are `outputs/train/e1/{metrics.csv,loss.pdf,run.json,reload.json}`. Training loss alone does not measure control success.

### E1 development and E2 fit · started 17:31:29

Both at c3c52ef. GPU 0 ran the eight-environment official evaluation in `cup-e1-dev`. GPU 1 ran `cup-fit-e2`. Formal study settings are in the [protocol](PROTOCOL.md) and the immutable command files.

```bash
bash scripts/cup_pipeline/evaluate.sh e1 dev
bash scripts/cup_pipeline/fit.sh e2
python3 -m scripts.cup_pipeline.replay --development
```

The E2 dataset manifest SHA-256 is `4af0992d7cb9af0f25fbea2ff4d0ad3c22d450f4bb647797634fea7132f9cf9d`. All 100 episodes passed strict final checks and had two gripper transitions each. The original spec is unmet with four violations, five warnings, 13/16 blue cells and 15/16 pink. Lighting has seven violations. There are 57 distinct in-bounds joint cell pairs and only eight repeated pairs. Compared with reset, 33 examples changed at least one first-recorded cell. Keep the same spec. See `outputs/study/e2/{verify,lighting,quality.csv}`.

The first E1 development hit at index 7 occurred on step 476, 7.93 s. Blue minus pink was (13.18, −10.02, 97.12) mm at the simulator's last pre-reset sample. The gap measured 50.3 mm. This counts under the first-hit rule. The evaluation stops before observing a stable post-release stack. Windows replayed the actual 1280 × 480 clip in a second tab. Evidence `outputs/coord/{e1-win-approach,win-e1-dev-hit,win-e1-dev-end}.jpg`, `outputs/coord/development.json` and `outputs/live/rec-development.mp4`.

### E1 development result and E3 feedback · 17:37

The eight-slot development run finished at 17:37:05 (5 min 36 s). Seed 4107, 32 finished, no aborts. The score was 3/32, 9.4% with a Wilson 95% interval of 3.2–24.2%. The inside group was small, 2/3 [20.8%, 93.9%]. The outside result was 1/29 [0.6%, 17.2%]. Blue alone gave 3/14 inside and 0/18 outside, pink 2/4 and 1/28. The V-AUG split gave 1/3 and 2/29. All three hits had a training example within 50 mm of both cups. Of 22 more distant trials, none succeeded. Reset-based membership agreed in 32/32. These are development associations with very few successes. The locked coverage policy now directs collection toward missing cells and observed failures.

The official outcomes matched all 32 pre-reset labels and all 32 terminal geometry checks. Seven trials reached sustained clearance. Of 29 failures, four met the conservative approach rule, one the transport rule and three the alignment rule. Of the remaining 21, twelve showed lateral blue motion without sustained lift, eight lacked a clear grasp diagnosis and one had excessive pink displacement. The three hits at indices 7, 14 and 31 occurred at steps 476, 502 and 442. Gaps were 50.3, 52.0 and 67.6 mm. None had a fully open hand under the 75 mm descriptive threshold. The 93 labeled frames and per-step telemetry are under `outputs/study/e1/dev_trace`. See `outputs/runs/e1_dev/{audit,rollout}.jsonl` and `outputs/study/e1/dev{,_lighting,_proximity}`. Windows played index 7 in the one-policy trial browser. Screenshot `outputs/coord/win-trials-e1.jpg`.

```bash
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1
bash scripts/cup_pipeline/sim.sh live add_target 1103 240 4 collect local/cup_target 50 targeted outputs/study/e1/dev/regions.csv
```

E3 collection started at 17:37:14, revision 6005d0c in tmux `cup-target`. GPU 0, four slots, unchanged scripted timing, original lighting. E2 training on GPU 1 validated the cache against five LeRobot samples from 0 to 59,499.

### E1 first closing position · 17:43

After inspecting the E1 development traces we added the descriptive check in [the protocol](PROTOCOL.md#first-closing-position--added-after-e1-development-and-before-e2-evaluation). The first measured gap of 60 mm or less following six open readings occurred at median step 224, with a median horizontal end-effector offset of 44.54 mm. All 32 had measurable events. Six were within 10 mm and all six reached sustained clearance, including all three official hits. Of four more than 10 through 25 mm away, none reached clearance. Of 22 above 25 mm, one reached clearance and none hit. The displaced case can involve a later recovery. We did not reclassify failures from this proxy. Summary `outputs/coord/e1-dev-closing.json` and function `report.closing.summarize` on the original `episodes.csv` and `trajectory.csv` under `outputs/study/e1/dev_trace`. The final evidence builder repeats the measurement for every evaluated configuration and hashes the sources.

### E5 rationale and collection checks · 17:47–17:49

The [extension](PROTOCOL.md#independent-extension--during-e3-collection-before-e2-development) was fixed at ac09688 during E3 collection, after 19 of 60 slots had been accepted. The far two blue cells still had zero accepted of 20. The staged sampler replayed all 76 E2 proposals within 0.00144 mm per axis and the first 60 E3 proposals within 0.00142 mm. The synthetic all-pass check for seed 1105 produced 100 distinct pairs in 100 slots. This is a sampler test only. The real collection will have rejected attempts and settling motion.

We used `report.acquisition.audit_acquisition` to verify the first 100 distinct demonstration fingerprints and the E1 prefix of E2. Replaying the generator's RectLight draws, including RGB and discarded attempts, reproduced every saved intensity and color temperature value exactly at float32 precision. All 59,500 frame annotations matched. This check applies to every collection before model selection. It checks logged factors, not the photometric accuracy of rendered images.

### Integrated checks and Windows report access · 17:55–17:57

At bd35853 the integrated suite passed 285 tests in 105.87 s with four torchvision video-API deprecation warnings. See `outputs/coord/suite7.log`. Six further isolated tests checked the reserved-split launcher against mismatched identities, horizons, weights and development logs with a fake simulator. No reserved episode ran. D completed native follow-up task `task_c726b1f84539`, dependent on the camera viewer, in commit e2ae33b. The coordinator integrated the four files at 0847555 and reran 35 browser-service and artifact tests with warnings as errors. The separate local Chrome fixture also passed. Logs `outputs/coord/d-report-test.log` and `outputs/coord/d-final-viewer-fixtures.log`. The Windows service exposes fixed read-only routes for the checked draft after the preview manifest is staged. A pending page does not count as final report acceptance.

```bash
env CUDA_VISIBLE_DEVICES='' bash scripts/cup_pipeline/general.sh python -m pytest -W error -q tests/test_cup_view.py tests/test_cup_view_report.py tests/test_cup_preview.py
node tests/cup_view_trials.mjs "$HOME/.local/share/phyai-tools/bin/ffmpeg" /usr/bin/google-chrome
```

### E3 targeted addition complete · 17:59:53

The run at 6005d0c took 22 min 39 s. Of 132 slots, 80 failed the scripted predicate, two more failed final geometry and 50 were accepted with no unused successes. Strict geometry occurred at some point in 56 attempts. Six lost it before the last step. The recorded blue and pink poses shifted by median distances 6.10 and 4.71 mm during the first five steps, yet no accepted addition crossed a marginal cell boundary. The 7 mm margin helped in this run. Reconstructing all proposals from seed 1103 and the E1 feedback gave a maximum per-axis error of 0.00143 mm. The process printed the same one-semaphore warning seen at shutdown in E1 and E2. All 50 saved episodes and all frame checks passed.

```bash
bash scripts/cup_pipeline/assemble.sh e3
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/add_target/audit.jsonl --out-dir outputs/diagnostics/add_target
bash scripts/cup_pipeline/grid_probe.sh
```

The two merge manifests have identical E1 entries and 50 identical prefix fingerprints. Their addition fingerprints are disjoint. All 150 source trajectories passed the integrity check and the lighting replay matched 89,250 frame annotations. E3 passed all 200 LeRobot boundary checks with 100-step action chunks. From the first saved positions, E3 covers 13 blue and 15 pink cells, like E2. Blue gaps in both are (0,2), (0,3) and (1,3). Pink has one sample at (3,0) in E3 and none at (3,3) in E2. All indices start at 0. E3 has 53 distinct pairs and 16 repeated pairs compared with E2's 57 and eight. See `outputs/coord/e3-{merge,scripted}.log`, `outputs/runs/add_target`, `outputs/diagnostics/add_target` and `datasets/local/cup_e3/merge_manifest.json`.

The far two blue cells received 32 targeted attempts with no terminal successes, only three peak rises ≥80 mm and 29 minimum finger gaps ≤10 mm. E2 had ten attempts, no terminal successes, one such rise and nine such gaps. This supports testing the controller. The predeclared whole-grid check started at 18:00:00 at d8b020d in `cup-grid`. It has no training recorder. The report server was restarted between jobs. Win32 automation became temporarily unavailable, while the remote sessions and localhost camera and telemetry services continued.

### Whole-grid timing result · 18:04:11

The four scripted batches finished on GPU 0 in 4 min 11 s with all 32 starts matched. For seed 2213, terminal hits changed from 10/16 to 7/16. For seed 2214 they changed from 9/16 to 10/16. In aggregate the original timing gave 19/32 [42.3%, 74.5%], versus 17/32 [36.4%, 69.1%] after the 15-step delay. Four gained and six lost. The delayed script had more first hits (24 versus 21) but seven transient placements versus two. Peak lifts of 80 mm increased from 27 to 32, near-empty closure decreased from five to zero and the median pre-close horizontal offset decreased from 7.38 to 5.58 mm. The better lifts did not translate into more terminal placements. By the recorded decision rule, E5 uses delay 0 and the original phase durations. No probe enters a training or policy evaluation set. Evidence `outputs/coord/grid.log`, `outputs/coord/probe-{2213,2214}.csv`, `outputs/runs/probe_221{3,4}_{0,late}` and corresponding diagnostic folders.

### Balanced collection preflight · 18:04:37–18:05:44

Before the independent 100-episode collection, used revision 7cd5237, seed 1104 and four slots in a separate technical job. Two of four attempts were accepted. Neither episode is used in any formal dataset. The logged schedule was [160, 80, 20, 100, 120, 40, 80]. All four proposals replayed to within 0.00125 mm of the logged reset per axis. For the two saved episodes, all 1,190 light records exactly matched the wider ranges and seed. The report link and live ACT metrics rendered alongside the camera in a separate Linux Chrome check, `outputs/coord/balanced-check-live.jpg`. The two earlier Windows live validations remain separate.

```bash
bash scripts/cup_pipeline/sim.sh live balanced_check 1104 12 4 collect local/cup_balanced_check 2 balanced 0
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/collection_evidence.py outputs/runs/balanced_check datasets/local/cup_balanced_check --balanced
```

### E2 verified checkpoint · 18:08:37

The full fitting wrapper took 37 min 08 s from 17:31:29 including the initial data checks. ACT training and reload took 36 min 45 s from 17:31:52. GPU 1 peak CUDA allocation was 7,359,601,664 bytes. We checked all 234 tensors for finite values at each save. The mean losses over the last 500 steps ending at 5,000, 10,000, 15,000 and 20,000 were 0.19951, 0.09199, 0.06376 and 0.05181. The final 50-step mean was 0.04999. Normalization and the finite [1,8] prediction passed. SHA-256 for `outputs/train/e2/lerobot/checkpoints/020000/pretrained_model/model.safetensors` is `92c03fcb05097c8e1c407424ceb1fab061ae7be0d95f2c16204fb0397d90d636`. All 12 dataset files still matched the pre-training manifest. See `outputs/train/e2/{loss.pdf,metrics.csv,run.json,reload.json}`.

### E2 development and E3 fit · 18:08:43–18:08:44 start

Both at revision 4516f78. GPU 0, eight slots, 32 development trials with seed 4107, ACT horizon 100. GPU 1, the frozen 20,000-step protocol. The E3 training manifest SHA-256 is `44674406d2f935aa34757aea45e18ab409eccb04b868b25ce7f08b47d0077d0a`. Its official verification confirmed 13/16 blue and 15/16 pink cells, four violations and one warning. The lighting specification was unmet in seven cells.

```bash
bash scripts/cup_pipeline/evaluate.sh e2 dev
bash scripts/cup_pipeline/fit.sh e3
```

### E2 development and E5 collection · 18:14

E2 under 4516f78 finished simulating at 18:14:06 (5 min 22 s), with analysis complete by 18:14:27. Of 32 trials, 6 succeeded and none aborted, 18.8% [8.9%, 35.3%]. Inside the E2 training coverage, 4/26 [6.2%, 33.5%]. Outside, 2/6 [9.7%, 70.0%]. The first recorded and reset-based comparisons differed on one membership. Blue alone gave 5/27 inside and 1/5 outside. Pink gave 5/31 and 1/1. Lighting gave 0/3 and 6/29. Median nearest joint distance fell from E1’s 70.5 mm to 35.3 mm. Five successes used a pair of cells absent from training. Coverage membership alone did not predict success reliably in this small sample.

The pre-reset audit and strict terminal geometry each agreed in 32/32 trials. Thirteen trials attained sustained clearance. Of the 26 failures, one met the alignment rule. Of 25 unclassified failures, 18 had lateral blue motion without a clear lift, six reached horizontal alignment but never met all three constraints at once, and one had excessive pink movement. The first closing event occurred at median step 230 with median displacement 16.97 mm. In six trials within 10 mm, five attained clearance and two succeeded. In 14 over 10 through 25 mm, five attained clearance and three succeeded. In 12 further away, three attained clearance and one succeeded. None of the six successes had a gap at least 75 mm. There are 90 labeled images in `outputs/study/e2/dev_trace`. All diagnostic data are separate from the official log in `outputs/runs/e2_dev`.

The 32 starts matched across E1 and E2. E2 gained six but lost all three previous successes. This includes five gains and one loss among the 29 originally outside coverage. In the 23 newly covered trials the count rose from 1 to 3. See `outputs/study/pairs/dev/e1-vs-e2`. The paired trial viewer indexed 64 clips. The independent Linux Chrome test decoded both original 1280 × 480 videos at the same play time on episode 1. See `outputs/coord/e1-e2-dev.jpg`. The Windows tab service was unavailable at this point.

```bash
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/e1/dev --candidate outputs/study/e2/dev --output outputs/study/pairs/dev/e1-vs-e2
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2
bash scripts/cup_pipeline/sim.sh live e5 1105 360 4 collect local/cup_e5 100 balanced 0
```

The E5 run began at 18:14:30, revision 18c45cd, `cup-balanced`, GPU 0 alongside the E3 optimizer on GPU 1. Recorded controller phase lengths and light ranges matched the whole-grid decision. C is independently testing support for an optional 100-episode prefix in the append tool.

### Preparing the second feedback comparison · 18:21–18:24

Task `task_aa265103a39f` delivered commit 407b762. Coordinator verification passed all 25 CPU tests before integration as 016d98f. For a separate layout check, we temporarily appended the 50 targeted trajectories to a copy of the 100 E2 episodes using the new baseline option. The tool validated 150 distinct trajectories, 89,250 frames, 300 episode boundaries and 300 object positions, while retaining the source order. See `outputs/coord/{merge-c-accept,check-150}.log`. This temporary layout was discarded after the check and never used for learning or evaluation.

The independent sampler replay matched 76 random and 132 targeted starts, including rejected slots, within 0.00144 mm per axis. The E1, random and targeted sources contained 150 distinct trajectory hashes. All 89,250 saved light records matched their seeded draws. The E3 checkpoint at 5,000 steps contained 234 finite tensors, SHA-256 `4acc3b51fd661ff811bd79278c187cb980e35ba6cb050f6582a8f7bd252ea925`.

### Interim diagnostics · 18:28–18:30

The E3 checkpoint after 10,000 updates passed the finite tensor check (234 tensors), SHA-256 `957b4c2ad1b10653426a206bfbcefd34db68b31ede075df1cb6928d26cca770b`. Mean training loss over the last 500 updates changed from 0.197103 at 5k to 0.090480 at 10k. The same 20k endpoint remains mandatory for every fit. The E1–E2 development difference of 9.375 percentage points gives a paired percentile bootstrap range from −9.375 to +28.125 points across 32 starts. These data alone do not resolve the direction of the change. Seven CPU tests compare the exact resampling calculation against exhaustive enumeration on small samples and check count consistency.

### Reassembly and viewing checks · 18:34–18:38

328 integrated CPU tests passed with seven dependency deprecation warnings. Four new table tests and three preview tests passed separately. See `outputs/coord/suite8.log`. The live E3 fit reached step 15,000 with 234 finite tensors, SHA-256 `58c9e5c50f4eb694b499c0f0800bd4e3ef482e9cec175664edae4b3fe35098d1`, and mean loss 0.061930 over the prior 500 steps. A separate replay verified every position in the first 120 E5 attempts to within 0.00143 mm per axis. E5 retained 50 of 128 attempts by 18:36, with zero from 27 attempts in the two distal blue cells.

The append tool aggregates a Python set of statistic names. We repeated each assembly twice in separate processes with `PYTHONHASHSEED=0`. E2 and E3 were each identical over all 11 file digests and the temporary 100 + 50 layout over all 15 digests. Comparing those new E2 and E3 copies with the original archives showed only a byte difference in `meta/stats.json`. Parsed statistics and trajectory identities matched exactly. The original data, fingerprints and checkpoints were retained. See `outputs/coord/verify-reassembly.log`. Run this equivalence check on the archived sources when diagnosing a different manifest digest.

```bash
python3 -m scripts.cup_pipeline.watch scripted --check
python3 -m scripts.cup_pipeline.watch act --policy e2 --check
```

These two commands resolved the official simulator, camera settings, policy horizon and verified weights. No extra simulator instance was started. The preview entry point still needs a direct launch after the scheduled jobs.

### Development and final video catalogs · 18:43

Worker D completed `task_c77e454e546a` at e0c2162, integrated as 0f75164. The coordinator reran 50 focused CPU tests, the Chrome fixture, a private ephemeral loopback test with the original E1 and E2 metadata, and the live loopback viewer at 127.0.0.1:8765. All 64 development MP4 responses had the recorded SHA-256 and decoded an initial 1280 × 480 frame. The browser verified synchronized playback of episode 1 and displayed 2/3 vs 4/26 inside and 1/29 vs 2/6 outside. The final catalog was absent as expected before testing. See `outputs/coord/d-splits-accept.log` and `outputs/coord/d-splits-genuine-dev.jpg`. These checks used Linux Chrome. The earlier Win32 tests of the camera and E1 recordings stand separately.

### E3 checkpoint verified · 18:44:38

The E3 training wrapper started at 18:09:07 and finished at 18:44:37, 35 min 30 s including cache and reload. The full validation and training session ran from 18:08:43 to 18:44:38. Revision 4516f78, 100 episodes and 59,500 frames, 320,000 training windows and 5.378 equivalent passes. All 100 gripper command sequences contained a close and reopen. Peak allocated device memory was 7,358,375,936 bytes. The last 50 updates averaged 0.050877 loss and the last 500 averaged 0.051167. All 234 tensors were finite, the reloaded policy passed normalization and predicted a finite 1 × 8 action. The post-fit source checksums matched. The weights at `outputs/train/e3/lerobot/checkpoints/020000/pretrained_model` have SHA-256 `ec3cb47f2e6c195c12b5f7e419ba8abf20c6ae6dcc9e113fdb244279c47d1b52`. The final loss provides no policy score. The next step uses the fixed development seed and the same weights at both horizons.

### E5 collection and activation of the second comparison · 19:03:02

At revision 18c45cd, E5 ran for 48 min 32 s (18:14:30–19:03:02). Of 292 scripted attempts, 191 failed the script, one passed after the quota and 100 entered the dataset. The stricter pose criterion held at some point in 114 attempts. Thirteen of those lost it before the final step. The distal blue cells (0,3) and (1,3) produced one retained demonstration in 50 attempts, including failures. The last attempt was followed by the same interpreter shutdown semaphore warning as earlier collections. All saved episode and file checks passed.

```bash
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/collection_evidence.py outputs/runs/e5 datasets/local/cup_e5 --balanced
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/e5/audit.jsonl --out-dir outputs/diagnostics/e5
```

All 292 proposals matched the sampler within 0.00143 mm per axis. The minimum initial separation was 110.31 mm. No accepted episode changed a cell during settling. All 100 first-recorded cell pairs were different, compared with 57 for E2 and 53 for E3. The distribution is still uneven because rejected attempts never enter training. We verified every saved light record for all 250 distinct training trajectories collected so far. All 59,500 E5 samples matched the seeded broad lighting settings.

The three blue gaps were (0,3) with zero demonstrations, (1,3) with one and (2,3) with one. Pink cell (3,2) contained one demonstration. This triggered the predeclared second comparison. The sampler and paired timing checks were prepared in isolation while E5 was running. The staged sampler replayed all three additional collections before integration at c01fad5. The extra fits are E7 and E8. Their sampling reference will be E5 development. The held-out seed remains closed.

### E3 development and E5 fit · 19:03:21

```bash
bash scripts/cup_pipeline/evaluate.sh e3 dev
bash scripts/cup_pipeline/fit.sh e5
```

At c01fad5, GPU 0 began the 32 matched trials with E3 at horizon 100, seed 4107, eight slots and the public 20 s evaluator. GPU 1 began the original training protocol for E5. The data manifest SHA-256 is `477618653a9c9da7c8078a7dc4462c738a1e0b3aca1a980a9175637bb4e784bf`. The store verified 13/16 blue cells, 15/16 pink cells, four pose violations, no warnings and 9/9 lighting cells (8–15 episodes per cell). The lighting requirement passed for the first time. The maximum absolute horizontal offsets at the final recorded step were 16.56 and 15.75 mm. Vertical differences ranged from 91.60 to 92.59 mm. Every episode had a close and reopen command. See `outputs/study/e5/{verify,lighting,quality.csv,local_cup_e5_episode_99.rrd}`.

### E3 development complete · 19:09:33

The simulator ran 19:03:21–19:09:14 (5 min 53 s). All 32 trials matched the official status and first strict pose check, 81 evidence frames, no aborted trials. E3 reached 15/32 (46.9%, Wilson 95% interval 30.9–63.6%). Both cups were inside their official training coverage for 27 trials with 13 successes (48.1%, 30.7–66.0%). The other five trials produced two successes (40.0%, 11.8–76.9%). Blue alone split 13/27 and 2/5. Pink split 15/31 and 0/1. The V-AUG grouping split 1/3 and 14/29, too sparse inside for a reliable lighting conclusion.

Relative to E1, E3 gained twelve placements and lost none. The matched change was +37.5 percentage points, with a descriptive paired bootstrap range of +21.9 to +53.1. Eleven gains were outside E1's coverage, including nine among the 24 newly covered starts. Relative to E2, E3 gained eleven and lost two, a change of +28.1 points (+9.4 to +46.9). Ten of those gains occurred inside E2 coverage. E2 and E3 have equal numbers of demonstrations and equal counts of covered marginal cells, yet differ in local densities, pairings and policy behavior. Generalization must be checked independently of this development comparison.

Median distance to a complete demonstration was 30.1 mm. E3 scored 6/11 on observed cell pairs and 9/21 on unseen ones. There were 17 sustained clearances. Median first-closing distance fell to 14.19 mm. The 0–10, over 10 through 25 and over 25 mm bands yielded 9/11, 4/10 and 2/11. In fifteen of seventeen failures the blue cup moved laterally without sustained lift. Two more cleared the target and came close laterally, but their best maximum horizontal errors in the grading height band were 29.4 and 33.9 mm. All seventeen remain unknown under the conservative stage rules. All fifteen hits had gaps at or below 60 mm at termination. The official score therefore cannot establish that ACT released a stable stack.

```bash
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/e1/dev --candidate outputs/study/e3/dev --output outputs/study/pairs/dev/e1-vs-e3
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/e2/dev --candidate outputs/study/e3/dev --output outputs/study/pairs/dev/e2-vs-e3
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3
```

All 96 local HTTP video responses matched their SHA-256 values and decoded 1280 × 480 first frames. The CPU suite after integration passed 347 tests with seven torchvision warnings, see `outputs/coord/suite9.log`. The E5 cache matched the LeRobot PyAV reference at indices 0, 594, 29750, 58905 and 59499. Its optimizer began at 19:08:46.

### E4 development · 19:09:34 start

Revision 7be0061. The same 32 starts, seed 4107, official evaluator and E3 checkpoint with the query interval shortened from 100 to 25 executed actions. No other policy or environment setting changed.

```bash
bash scripts/cup_pipeline/evaluate.sh e4 dev e3 25
```

### E4 development complete · 19:15:16

The simulator ended at 19:14:56 after 5 min 22 s. ACT used the identical E3 model and configuration files. Only the number of actions executed per inference changed. All 32 official statuses matched the first valid pose or timeout, with 87 evidence frames and no aborted trials. E4 scored 9/32 (28.1%, Wilson 95% interval 15.6–45.4%). It scored 8/27 when both cups were covered (29.6%, 15.9–48.5%) and 1/5 elsewhere (20.0%, 3.6–62.4%). The blue-only counts were identical. Pink split 9/31 and 0/1. Lighting split 0/3 and 9/29.

E4 gained two and lost eight placements relative to E3, a difference of −18.75 percentage points (paired bootstrap range −37.5 to 0.0). It gained nine and lost three versus E1. Median first closure shifted from step 234.5 to 303 while the median offset was similar at 14.6 mm. E4 succeeded in 5/9, 4/12 and 0/11 trials in the three increasing offset bands. Fifteen trials cleared the target for a sustained interval, compared with seventeen in E3. Two failures met the alignment rule. Of the 21 unresolved failures, 16 involved lateral blue motion without sustained lift, four reached horizontal alignment at another height and one had no observed lift. All nine hits ended with measured gaps at or below 60 mm. More frequent inference did not improve this checkpoint on development starts. E3 remains the provisional leader.

```bash
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/e1/dev --candidate outputs/study/e4/dev --output outputs/study/pairs/dev/e1-vs-e4
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/e3/dev --candidate outputs/study/e4/dev --output outputs/study/pairs/dev/e3-vs-e4
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4
```

All 128 clips passed the local HTTP hash and first-frame decoding check. The report preflight read the original comparison and trace files and reproduced all four measured development totals.

### Recovery sampler check · 19:15:16 start

Two small collections at 01fcfae use seed 1106, the E2 development table, four slots and a six-episode target. They check the implementation only. Neither dataset enters training, feedback, selection or evaluation. E5's step 5,000 checkpoint passed all 234 tensor finiteness checks at 19:17:06 (mean loss 0.200886 over the last 500 steps).

```bash
bash scripts/cup_pipeline/sim.sh live check_standard 1106 40 4 collect local/cup_check_standard 6 recovery outputs/study/e2/dev/regions.csv 0
bash scripts/cup_pipeline/sim.sh live check_delayed 1106 40 4 collect local/cup_check_delayed 6 recovery outputs/study/e2/dev/regions.csv 15
for arm in standard delayed; do
    delay=0
    if [[ $arm == delayed ]]; then delay=15; fi
    run=outputs/runs/check_$arm
    data=datasets/local/cup_check_$arm
    bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/collection_evidence.py "$run" "$data" --recovery
    bash scripts/cup_pipeline/general.sh python -m report.recovery "$run" outputs/study/e2/dev/regions.csv "$delay" --seed 1106 --target 6 --limit 40
    bash scripts/cup_pipeline/general.sh python -m scripts.cup_merge check --dataset "$data"
done
```

The original schedule ran 19:15:16–19:18:42 (206 s). It retained six of 20 attempts, with 13 rejected and one unused. The other schedule ran 19:18:46–19:21:20 (154 s). It retained six of 12 attempts, with five rejected and one unused. The first 12 proposals matched in both runs. Terminal hits rose from 0/4 to 2/4 on the affected blue starts and stayed at 5/8 elsewhere. The end times include shutdown. Both processes warned about one semaphore during exit. The files were complete. Both datasets passed the 12 boundary samples, camera decoding and 3,570 lighting checks each. All 32 attempted slots matched the phase schedule over all 600 control steps, with no first-recorded cell changes. See `outputs/runs/check_{standard,delayed}/{collection.json,recovery.jsonl,audit.jsonl}`. This check supports using the prescribed comparison with E5's grid and seed 1107. It does not estimate ACT performance.

### E5 fit complete · 19:42:05

Training at c01fad5 used the 100-episode E5 collection and the original 20,000 updates. Validation, cache, training and reload took 38 min 44 s from 19:03:21. The training wrapper alone took 2,302 s from 19:03:43. Peak allocated CUDA memory reached 7,358,375,936 bytes. The final 500-update means at steps 5,000, 10,000, 15,000 and 20,000 were 0.200886, 0.088285, 0.060774 and 0.049984. All four checks found 234 finite tensors. The verified final model in `outputs/train/e5/lerobot/checkpoints/020000/pretrained_model` has SHA-256 `cdbf02cce82222b55f0911428d5d739fbd39a961c56f592475d5633d4ccb6627`. Reload passed normalization and an eight-component action. All dataset file hashes still matched. See `outputs/train/e5/{metrics.csv,run.json,reload.json}`, `outputs/study/e5/process.log` and `outputs/coord/e5-*.sha256`.

During training, two single-environment live preview commands passed the transport and video checks. See [streaming validation](STREAMING.md#quick-launcher-validation--20-december-2026). They do not enter the experimental split. After adding the aggregate table downloads the CPU suite passed 350 tests with seven torchvision deprecation warnings in 100.26 s. See `outputs/coord/suite10.log`.

### E5 development · 19:42 start

At 8353640, launch the 32 matched starts at seed 4107, eight slots and horizon 100 with the same public 20 s evaluator. E5 simultaneously changes the distribution of positions and the lighting range. We compare the combined intervention with E3. The follow-up E6 uses identical weights with 25 executed actions.

```bash
bash scripts/cup_pipeline/evaluate.sh e5 dev
```

### E5 development complete · 19:47:28

The simulator ran 19:42:08–19:47:10 (302 s). All 32 official outcomes and strict verdicts matched, with 89 evidence frames and no aborts. E5 reached 7/32 (21.9%, Wilson 95% interval 11.0–38.8%). Inside its pose coverage it reached 6/22 (27.3%, 13.2–48.2%) and outside 1/10 (10.0%, 1.8–40.4%). Blue alone split 7/24 and 0/8. Pink split 6/30 and 1/2. All 32 starts were inside its verified lighting coverage. Lighting beyond coverage is N/A.

Compared with E1, E5 gained seven and lost three placements (+12.5 percentage points, paired range −6.25 to +31.25). Compared with E3, it gained two and lost ten (−25.0 points, −43.75 to −6.25). The same marginal coverage counts hide different cells and trial memberships. Five of 17 observed pairs and two of 15 unseen pairs succeeded. The median distance to the closest complete demonstration was 31.0 mm. A larger number of observed cell pairs alone did not ensure better control.

The first closure occurred at median step 236 with median offset 20.92 mm. The three increasing bands scored 4/5, 3/22 and 0/5. Only nine trials reached sustained clearance. All 25 failures remained uncertain. In 23 cases blue moved laterally without sustained lift. In two it reached horizontal alignment outside the grading height band. Six hits ended at gaps of 60 mm or less. Trial 11 had an 80.0 mm gap, but the initial success alone cannot establish stability.

```bash
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/e1/dev --candidate outputs/study/e5/dev --output outputs/study/pairs/dev/e1-vs-e5
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/e3/dev --candidate outputs/study/e5/dev --output outputs/study/pairs/dev/e3-vs-e5
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4 e5
```

The E7 and E8 reference `outputs/study/e5/dev/regions.csv` has SHA-256 `f7e90f7a168ac35324f05174495c1ae9697f57affefc85f52d7cf592485b0018`. The three under-covered blue cells had 0/0, 0/3 and 0/5 development placements in order of increasing x. The first is N/A. The under-covered pink cell had 1/2. A dry replay of the entire seed-1107 proposal budget reproduced all 288 positions twice, with 32 proposals in each of the three blue gaps and 96 for the pink gap. The minimum separation was 111.58 mm. The actual runs stop after retaining 50 each.

### E6 development · 19:47:32 start

Revision 8353640. The same ACT weights and starting conditions as E5, querying every 25 executed actions. No training or change to the grading rule.

```bash
bash scripts/cup_pipeline/evaluate.sh e6 dev e5 25
```

### E6 development complete · 19:52:52

The simulator ran for 302 s, ending at 19:52:34. All 32 official outcomes and strict verdicts agreed. There were no aborts and 87 evidence frames. E6 scored 9/32 (28.1%, 95% Wilson interval 15.6–45.4%). The rates were 6/22 inside the two-cup pose coverage (27.3%, 13.2–48.2%) and 3/10 outside (30.0%, 10.8–60.3%). Blue alone split 7/24 and 2/8. Pink split 8/30 and 1/2. All 32 were inside lighting coverage. Observed pairs yielded 4/17 and unseen pairs 5/15.

Relative to E5, E6 gained seven and lost five placements. The difference of +6.25 percentage points has a paired range of −15.6 to +28.1 points. Four gains and four losses within coverage yielded an unchanged total. The other three gains and one loss came from the ten starts outside. E4 and E6 tied, with six gains and six losses. Relative to E1 there were eight gains and two losses. Changing the query interval had a different direction on the two checkpoints in development. The comparison does not support choosing 25 as a general default.

The median closing offset fell to 16.19 mm while the median step increased to 278. The three offset bands produced 3/6, 6/19 and 0/7. Eleven trials achieved sustained clearance. One failure met the grasp rule and 22 remained unresolved. In 19 of those blue moved laterally without a sustained lift. Two reached horizontal alignment at another height and one moved the pink cup beyond the diagnostic limit. Of the nine hits, seven had gaps at or below 60 mm and one at least 75 mm.

```bash
for previous in e1 e4 e5; do
    bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/$previous/dev --candidate outputs/study/e6/dev --output outputs/study/pairs/dev/$previous-vs-e6
done
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4 e5 e6
```

All 192 videos passed HTTP byte and first-frame checks. The browser matched all 70 common groups in ten development pair archives including the empty groups and the 95% intervals.

### E7 control collection · 19:52:56 start

Revision bd3e32b. The two additions follow the [conditional protocol](PROTOCOL.md#conditional-second-feedback-round--during-e5-collection-before-e3-development). The control arm uses the original controller throughout. The second changes only the descent and retreat durations for blue-gap batches. The common experimental unit here is the attempted starting configuration. Only the first 50 accepted episodes from each set are used in the associated fit. Equal numbers of proposals are unnecessary once one arm fills its quota.

```bash
bash scripts/cup_pipeline/sim.sh live add_standard 1107 288 4 collect local/cup_standard 50 recovery outputs/study/e5/dev/regions.csv 0
```

### E7 control collection complete · 20:14:15

The 1,279 s collection retained 50/116 proposals. The script rejected 64 attempts and two more failed terminal geometry. Fifty-seven reached the strict placement geometry at least once and seven no longer satisfied it at the end. All 116 proposals reproduced within 0.00142 mm on either axis, with no settling-related cell changes. Minimum separation was 111.96 mm. Five of the 40 blue-gap proposals were accepted, all at (2,3). The other two gaps together yielded 0/27. The pink gap at (3,2) yielded 19/40. The complete audit is in `outputs/runs/add_standard/`.

### E8 collection and E7 fit · 20:14

At revision 534f024, the delayed arm started at 20:14:18 on GPU 0 with the same reference SHA-256. The original arm's assembly ran 20:14:21–20:14:40. It verified 116 starting positions and lights, 600 phase labels per attempt, 50 terminal hits, the unchanged E5 files, 300 boundary samples and 300 cup positions across 150 episodes. All 300 source trajectories collected through E7 have distinct fingerprints. The seeded light draws agreed at all 178,500 recorded source steps.

```bash
bash scripts/cup_pipeline/sim.sh live add_delayed 1107 288 4 collect local/cup_delayed 50 recovery outputs/study/e5/dev/regions.csv 15
bash scripts/cup_pipeline/assemble.sh e7
bash scripts/cup_pipeline/fit.sh e7
```

GPU 1 validation started at 20:14:44, followed by the original training command at 20:15:09. E7 contains 89,250 recorded steps. Its manifest SHA-256 is `30c45cbe006e8110c3d3f7a1822fb93dafbc5b7b3840d428e6ea0de0eea20d6a`. All 150 had close and reopen commands. The largest final horizontal errors were 17.61 and 15.75 mm. Height differences ranged from 91.60 to 92.59 mm. E7 met 14/16 blue and 16/16 pink cells, with two pose violations and no warnings. All nine lighting cells met the minimum, with 12–24 episodes each. See `outputs/study/e7/{verify,lighting,quality.csv,local_cup_e7_episode_149.rrd}` and `outputs/coord/e7-assembly.log`.

### Matched additions verified · 20:32:19

The delayed collection ended at 20:31:31 after 17 min 13 s (revision 534f024). Fifty of 80 attempts were accepted. The script rejected 28 and two more failed terminal geometry. Fifty-eight met the target at least once and eight lost the placement by the final step. All 80 positions replayed within 0.00142 mm on each axis and none of the first recorded cells crossed a boundary. The first 80 positions and the light values matched the control sequence exactly.

| Common proposals | Interpreted terminal pose, control | Interpreted terminal pose, delayed | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| All | 35/80 | 50/80 | 15 | 0 |
| Blue gaps | 4/28 | 19/28 | 15 | 0 |
| Two far blue cells within these gaps | 0/19 | 11/19 | 11 | 0 |
| Other starts, unchanged timing | 31/52 | 31/52 | 0 | 0 |

The control continued for 36 additional attempts to fill the same 50-episode budget. All 600 phase assignments per attempt matched the prescribed schedule in both arms. E8 retained 3, 8 and 8 demonstrations in the three blue gaps in increasing x order. These counts should fill all three blue gaps when added to E5. Verify the combined dataset independently. The timing change also reduced the number of accepted starts outside the blue gaps from 45 to 31. The two fits cannot isolate the effect of cell coverage from changed motions and sample composition.

```bash
bash scripts/cup_pipeline/assemble.sh e8
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 bash scripts/cup_pipeline/general.sh python - <<'PY'
from report import evidence as e
runs, audit, timings = e.acquisition(e.read(e.ROOT / 'report/study.json'))
print(audit['distinct'], len(audit['matched_overlap']), audit['matched'])
PY
```

Assembly at ca8f5fb ran 20:31:35–20:31:54. The combined E8 data have 150 episodes, 89,250 frames, 300 boundary samples and 300 cup positions. Across the six source collections, all 208,250 light observations matched their seeded values. The two 50-episode additions shared 31 identical trajectory hashes over states, actions and both cup positions. Each training set has no internal duplicate. There are 350 source episodes and 319 distinct trajectories. The 100-episode E5 prefix is shared intentionally. See `outputs/coord/{e8-assembly.log,checked-collections.json}` and `outputs/runs/add_delayed/{collection.json,audit.jsonl,starts.csv,attempts.csv,recovery.jsonl}`.

The E7 camera cache used 153.21 GiB and matched PyAV at 0, 594, 44625, 88655 and 89249. Its first optimizer loop began at 20:18:59. At 5,000 steps, mean loss for the previous 500 updates was 0.199701. All 234 tensors were finite.

### E7 fit complete · 20:52:04

Starting at 20:14:44, the full E7 check and fit took 37 min 20 s. The training command took 2,215 s with peak allocated memory 7,357,243,392 bytes. Mean loss over the preceding 500 steps was 0.199701, 0.089194, 0.062102 and 0.052385 at the four checkpoints. All 234 tensors in each file were finite. Reload from `outputs/train/e7/lerobot/checkpoints/020000/pretrained_model` verified the normalization and an eight-component output. SHA-256 `a25c6e2a545ae0271c6b4a721d33e42be05ca885c08383127462a8c25acaa31a`. All training files matched the manifest. At 20:50 the Windows viewer reconnected to a three-trial scripted preview and then E7 development. See [the Win32 evidence](STREAMING.md#windows-live-reconnection--20-december-20502052).

### E8 fit and E7 development · 20:52

Revision 1815a4b. E8 checks started at 20:52:08 on GPU 1, the training command at 20:52:32. E7 development started at 20:52:11 on GPU 0 using the same 32 starts, seed 4107, eight slots and 100 executed actions. E8's 150-episode manifest SHA-256 is `5eb2c90656c553ab75163dea4268ce3e6652a286f13737e2f35efde84e5c11ef`. Its 89,250 frames include 150 close and reopen sequences, with final absolute x and y errors of at most 16.56 and 15.75 mm. Vertical differences span 91.52–92.59 mm.

```bash
bash scripts/cup_pipeline/fit.sh e8
bash scripts/cup_pipeline/evaluate.sh e7 dev
```

E8 is the first dataset that met all three grids. It covered 16/16 blue, 16/16 pink and 9/9 light cells (12–24 per lighting cell), with zero violations and warnings. This refers to the marginal specifications. Coverage of all pairs is not required. With a full pose grid and the public position bounds, the outside group can be empty. Use N/A and retain earlier fixed subsets. See `outputs/study/e8/{verify,lighting,quality.csv,local_cup_e8_episode_149.rrd}`.

### E7 display diagnostic · decision during development

The simulator printed one SyntheticData frame-discard message (`OgnSdOnNewFrame`, renderer frame 259) at 20:52:43 during the first eight-slot round. We retained the original log and all of its scores. Before the end of this development run we chose to repeat the entire first batch once under the same weights, actions per query, public evaluator, seed, cameras and eight slots. This engineering check is excluded from feedback, model ranking, final testing and all aggregate trial denominators. Compare decoded recordings and the per-step pose histories, retaining any differences. The recordings sample every fifth control step and cannot establish that every tensor sent to ACT was identical.

### E7 development complete · 20:57:50

The simulator ran 20:52:11–20:57:29 for 318 s. All 32 official outcomes and first strict pose checks agreed, with no aborts and 86 evidence frames. E7 scored 10/32 (31.25%, 95% Wilson interval 18.0–48.6%). Inside both cups' training coverage it scored 8/29 (27.6%, 14.7–45.7%). Outside it scored 2/3 (66.7%, 20.8–93.9%). Blue membership was identical. All starts fell inside pink and lighting coverage. Three outside trials are too few to conclude that the policy handles unfamiliar positions better.

E7 gained seven placements and lost none versus E1 (+21.9 percentage points, paired range +9.4 to +37.5). It gained five and lost two versus E5 (+9.4 points, −6.25 to +25.0). The seven starts newly covered relative to E5 produced zero hits for E7 and one for E5. E7 succeeded in 7/19 observed and 3/13 unseen cell pairs. It had 119 different demonstration pairs. The median distance to a complete demonstration was 28.03 mm.

Fifteen trials showed sustained clearance. Of the 22 unresolved failures, 17 had lateral blue motion without sustained lift and five achieved horizontal alignment at an unsuitable height. Median first closure was step 237 at 16.34 mm, with 5/7, 5/19 and 0/6 successes in the three bands. Seven hit gaps were at or below 60 mm and one was at least 75 mm.

```bash
for previous in e1 e5; do
    bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/$previous/dev --candidate outputs/study/e7/dev --output outputs/study/pairs/dev/$previous-vs-e7
done
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4 e5 e6 e7
```

### Separate E7 repeat · 20:57:34–20:59:09

Revision 9b7431b. The frame check below overlapped CPU analysis of the original results. It ran one round of eight cases. The source and repeat had 2/8 and 3/8 successes. Episode 6 changed from timeout to success and the other seven verdicts were unchanged. Every logged initial scene matched. All 1,574 comparable pairs of decoded video frames differed, beginning at frame zero, and all eight position histories differed at step one. The two runs logged one and zero frame discards. The difference in the earliest frames predates the logged event. Camera compression, rendering and dynamics can all introduce differences. We cannot infer a specific cause. See the separate [repeatability design](PROTOCOL.md#repeatability-check--after-e7-development-and-before-e8-development).

```bash
bash scripts/cup_pipeline/sim.sh record e7_framecheck 4107 8 8 act "$PWD/outputs/train/e7/lerobot/checkpoints/020000/pretrained_model" 100
.venv/bin/python -m report.repetition outputs/runs/e7_dev outputs/runs/e7_framecheck > outputs/coord/e7-framecheck.json
```

At 20:59:17, `python3 -m scripts.cup_pipeline.watch act --policy e3 --episodes 12 --record` launched a separate live single-environment preview while GPU 1 trained E8. Only runs with the formal eight-slot setup and the original trial counts enter development or held-out scoring.

### Repeatability checks and E8 checkpoints · 21:21:47

E3's Win32 live preview decoded all 2,465 frames of its 12 separate episodes. Three reached the geometric endpoint. See [the preview notes](STREAMING.md#act-preview-at-2059-taipei). Only the following eight-slot runs enter the diagnostic comparison. Each reused one development batch. Revision d75100a, 21:08:49–21:19:41, on GPU 0 alongside the E8 fit.

```bash
bash scripts/cup_pipeline/repeat.sh e1 e2 e3 e4 e5 e6
```

| Policy | Simulator start–end | Original hits | Repeated hits | Gains | Losses | Frame-discard logs, original/repeat |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 21:08:49–21:10:28 | 1/8 | 1/8 | 0 | 0 | 0/0 |
| E2 | 21:10:38–21:12:20 | 1/8 | 2/8 | 1 | 0 | 0/0 |
| E3 | 21:12:30–21:14:11 | 3/8 | 2/8 | 0 | 1 | 0/0 |
| E4 | 21:14:20–21:15:59 | 2/8 | 1/8 | 0 | 1 | 0/0 |
| E5 | 21:16:09–21:17:46 | 2/8 | 2/8 | 1 | 1 | 0/0 |
| E6 | 21:17:55–21:19:31 | 2/8 | 1/8 | 0 | 1 | 0/0 |
| E7 | 20:57:34–20:59:09 | 2/8 | 3/8 | 1 | 0 | 1/0 |

The audit reread 203 evidence files. Of 56 verdicts, 49 were unchanged. Six changes occurred even in runs with no reported frame discard. Equivalent initial logged factors therefore do not guarantee identical outcomes. The original and repeated settings differ only in trial count and the staging directory for the checkpoint copy. Earlier manifests omit the scene-factor source. Both original revisions gave the same SHA-256 for this file as the later ones. The changed parts of the shell launcher applied only to collection and to listing additional files in the manifest.

The E8 image cache matched PyAV at 0, 594, 44625, 88655 and 89249 before the optimizer started at 20:54:01. All 234 tensors passed the finiteness check at each of the first three checkpoints. Mean losses over the previous 500 steps were 0.200103, 0.089451 and 0.061372. The integrated CPU suite passed 353 tests in 112.87 s with seven torchvision warnings, see `outputs/coord/suite11.log`. A separate three-way test covered agreement, both directions of change, and rejection of invalid or unmatched trials.

### E8 fit complete and final development run · 21:27

The verification and fit for E8 took 34 min 49 s in total, ending at 21:26:57. The fit wrapper took 2,065 s including reload. The trainer reported 2,059.9 s and 7,357,364,224 peak allocated bytes. All 234 tensors were finite in each of the four checkpoints. The 20,000-step checkpoint had a trailing 500-step mean loss of 0.051276. Reload validated normalization and a finite 1 × 8 prediction on GPU 1. The model file at `outputs/train/e8/lerobot/checkpoints/020000/pretrained_model/model.safetensors` has SHA-256 `5bbb8e629beb8e9fe9782ac140ec981ea783c06f4b45428e513ea94f8a375f11`. All source files matched the fixed manifest.

At 21:27:01, revision d65e42b, E8 development started with seed 4107, eight slots and 100 executed actions per query on GPU 0. At 21:28:58 the Windows browser displayed E8 live with both the external camera and the wrist camera. See `outputs/coord/win-e8-development.jpg`.

```bash
bash scripts/cup_pipeline/evaluate.sh e8 dev
```

### E8 development complete · 21:32:14

All 32 official verdicts matched the recorded statuses and the first simultaneous geometry check. The simulator finished at 21:31:55 (294 s). E8 had 14 hits (43.8%, 95% Wilson interval 28.2–60.7%). All 32 initial conditions fell inside both pose grids and lighting coverage. Every outside rate is undefined. The training set has 129 cell pairs. E8 achieved 10/22 for familiar pairs and 4/10 for unseen pairs. The median distance to one complete demonstration was 28.03 mm.

Relative to E1, E8 gained 12 hits and lost one (+34.4 percentage points, paired bootstrap range +15.6 to +53.1). Versus E5 it gained nine and lost two (+21.9, +3.1 to +40.6). On the ten starts outside E5 coverage, E5 achieved one hit and E8 seven. The equal-size comparison with E7 yielded five gains and one loss (+12.5, 0 to +28.1). Only one gain came from E7's three uncovered starts. This limits an explanation based on filling marginal cells alone.

The 32 episodes yielded 5,793 recorded frames and 82 extracted stills. E8 achieved sustained clearance in 22 trials. Of the 18 unclassified failures, ten showed lateral motion without sustained clearance and eight reached horizontal alignment without meeting all three criteria. First closure had medians of 10.38 mm and step 238. The three bands yielded 9/14, 5/13 and 0/5 hits. Twelve hits had gaps of at most 60 mm and two at least 75 mm. The server returned all 256 original development clips with the correct SHA-256 and a decodable 1280 × 480 first frame. Chromium agreed with all 105 matched group summaries.

```bash
for previous in e1 e5 e7; do
    bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval pair --baseline outputs/study/$previous/dev --candidate outputs/study/e8/dev --output outputs/study/pairs/dev/$previous-vs-e8
done
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4 e5 e6 e7 e8
```

See `outputs/runs/e8_dev/{rollout.jsonl,audit.jsonl,console.log,clips}`, `outputs/study/e8/{dev,dev_lighting,dev_trace,dev_proximity}`, `outputs/coord/e8-dev-closing.json` and `outputs/study/pairs/dev/`. Results remain separate from previews and repeats.

### Development selection · 21:34:07, 20 December 2026

Revision d65e42b. The last separate diagnostic used the first eight E8 starts at 21:31:58–21:33:31. Both launches produced 3/8 and agreed on every outcome. Both showed no discard messages. The comparisons covered 1,515 shared video frames. The full audit of eight configurations used 232 evidence files. Fifty-seven of 64 verdicts agreed, with three gains and four losses. The shared starts number only eight. No repeat supplied any ranking input.

```bash
bash scripts/cup_pipeline/repeat.sh e8
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 bash scripts/cup_pipeline/general.sh python report/selection.py freeze >outputs/coord/freeze.log 2>&1
sha256sum report/design.json
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4 e5 e6 e7 e8
python3 -m scripts.cup_pipeline.watch act --check
```

The seal verified 319 distinct demonstrations from 350 accepted recordings, six fits, the development logs and 15 pair archives. In E1–E8 order, the original hit totals were 3, 6, 15, 9, 7, 9, 10 and 14, each out of 32. E3 won by one hit over E8. Its 100-action queries, 20,000-step checkpoint and full model hash `ec3cb47f2e6c195c12b5f7e419ba8abf20c6ae6dcc9e113fdb244279c47d1b52` are fixed. The selection file `report/design.json` has SHA-256 `49f6aaa828bf9a42b692113b4fc85ba541649195546adaecc44cf9c52a4a2221`. The viewer index and default preview command both selected E3. No reserved-seed run directory existed at this point. All eight configurations enter the reserved split exactly once.
