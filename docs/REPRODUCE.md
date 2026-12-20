# Reproducing the Cup Stacking study

Use a clean local output directory per experiment. Existing runs are immutable. The initial fork was imported at `0f5a621` from course revision `60e3e6e`. Use the integration revision recorded by each run. The on-host GPU UUIDs are deliberately pinned in [sim.sh](../scripts/cup_pipeline/sim.sh) and [train.sh](../scripts/cup_pipeline/train.sh). Change those IDs only when reproducing on another host. The checked-in evaluation file must retain SHA-256 `5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf`.

## Prepare

Follow the original [setup](getting_started.md) if starting on another machine. On lab-6000 reuse both virtual environments. Select `.venv` for CPU checks and `.venv-sim` for camera work and Blackwell ACT. Avoid using uv run to launch the simulator. The system toolkit reports CUDA 12.0 but the wheels include their own runtime. The offline training command checks the ImageNet weights against the hash listed in [the ACT guide](../scripts/cup_act/README.md). No Hugging Face credentials are needed locally.

```bash
cd /home/shuzen001/PHYAI-final
export PATH="$HOME/.local/share/phyai-tools/bin:$PATH"
git rev-parse HEAD
git submodule status
nvidia-smi --query-gpu=index,uuid,name,memory.free --format=csv
sha256sum eval/cup_stacking_eval.py outputs/cache/torch/hub/checkpoints/resnet18-f37072fd.pth
bash scripts/cup_pipeline/general.sh python -m pytest -q tests scripts/cup_act scripts/cup_eval scripts/cup_merge scripts/cup_trace
```

The general wrapper exposes FFmpeg 7 libraries already shipped in PyAV under the major-version filenames TorchCodec expects, only for the invoked process. The simulator uses the NVIDIA Vulkan ICD. Monitor disk, GPU, completed episodes, loss and measured outcomes with `python3 scripts/cup_pipeline/monitor.py`. [Quick start](QUICKSTART.md) covers the viewer, disconnection, restart, TensorBoard and tmux.

## Course specification and implementation choices

The 23-page English course brief supplied as `Course_Project_Robot_Learning_from_Evaluation_Feedback.pdf` is the source for the Entry requirements. The project brief selects Cup Stacking and ACT. The precise implementation is pinned to the supplied repository and installed packages.

| Subject | Course specification | Decision and evidence |
| --- | --- | --- |
| Task and endpoint | Sections 3.5 and 5.7 specify the public evaluation and a 20-second limit. | `eval/cup_stacking_eval.py` matches the stated 2 cm axis tolerances and 8–10 cm height interval. Its SHA-256 is unchanged. Use a positive trial count. |
| Training environment | Sections 5.1 and 5.6 normally use the general environment for training. | On this host PyTorch 2.7.0+cu126 reports no kernel image for sm_120. The existing cu128 build passed convolution, matrix multiplication and backward on the same GPU. See `outputs/coord/handoffs/check_gpu.venv{,-sim}.log`. ACT uses this build without launching Kit. Verification stays on the CPU. |
| Demonstration quality | Section 5.4 permits changes to collection. The supplied state machine checks only horizontal offsets under 5 cm. | Save formal episodes only when the script accepts them and they also satisfy all three public geometric constraints at the end. The grader still accepts the first qualifying step. |
| Actions | Section 5.7 defines seven absolute arm targets in radians and a binary gripper. | The shared template comment only mentions positive/negative. Isaac Lab closes for values below zero and opens otherwise. The recorded command takes values −1 and +1. State entries are seven arm angles followed by two finger positions in metres. |
| Visualization | Section 5.4.5 recommends the hosted LeRobot dataset visualizer. | Public posting is pending. Use the official local LeRobot visualizer with PyAV, record to Rerun and extract the two original camera streams and synchronized signals. |
| Evaluation factors | The public file samples a wider pose range, lighting range and different descriptions. | Hold the training light range and description weights constant across the main study. ACT ignores text. V-AUG is a separate diagnostic. The two marginal pose grids define the primary inside/outside groups. |
| Publication | Sections 6 and 7 require public artifact links, contributions and a flat archive. | Retain local hashes and mark public versions and team data TODO. No login, publication, remote push, submission or claim about private leaderboard performance. |

The 50/100/100 episode budgets, exact 20,000 steps, 32 development trials and 100 held-out trials are experimental choices. The course fixes the task, contract, success test and reporting requirements. See [protocol](PROTOCOL.md).

## Smoke test

Use new IDs on a nonempty machine. The original first preview and P2 used a temporary camera reader, now replaced by the integrated live hook. Seeds and control settings below match the experiment.

```bash
bash scripts/cup_pipeline/sim.sh record preview 73 3 1 demo
bash scripts/cup_pipeline/sim.sh live smoke_collect 2026 8 1 collect local/cup_p2
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/inspect_data.py datasets/local/cup_p2 outputs/p2 --visualize 0
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval verify --dataset datasets/local/cup_p2 --output outputs/p2/verify
bash scripts/cup_pipeline/train.sh datasets/local/cup_p2 p2 10 2 10
bash scripts/cup_pipeline/sim.sh record p2_act 47 2 1 act outputs/train/p2/lerobot/checkpoints/000010/pretrained_model
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval compare --verification outputs/p2/verify --rollout-log outputs/runs/p2_act/rollout.jsonl --expected-trials 2 --output outputs/p2/compare
```

Inspect the first and last images, duration, frame counts and values in quality.csv and open the .rrd with the Rerun viewer. Compare against the official JSONL. A new verify or ingest must use a new output path. Successive comparisons copy the verified store. Where the script reports coverage unmet, inspect the violations and do not treat them as a runtime crash.

## Formal protocol

The [predeclared protocol](PROTOCOL.md) specifies the data, budget and analysis. These are intended reproduction commands. [Status](PROJECT_STATUS.md) and [log](EXPERIMENT_LOG.md) identify which have actually finished. The second positional count is a ceiling on attempts. Each round completes all four slots. Unused valid final slots are counted separately.

```bash
bash scripts/cup_pipeline/sim.sh live e1 1101 100 4 collect local/cup_e1 50
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/collection_evidence.py outputs/runs/e1 datasets/local/cup_e1
bash scripts/cup_pipeline/fit.sh e1
bash scripts/cup_pipeline/sim.sh live add_random 1102 200 4 collect local/cup_random 50 random
bash scripts/cup_pipeline/assemble.sh e2
bash scripts/cup_pipeline/evaluate.sh e1 dev
bash scripts/cup_pipeline/fit.sh e2
bash scripts/cup_pipeline/sim.sh live add_target 1103 240 4 collect local/cup_target 50 targeted outputs/study/e1/dev/regions.csv
bash scripts/cup_pipeline/assemble.sh e3
bash scripts/cup_pipeline/evaluate.sh e2 dev
bash scripts/cup_pipeline/fit.sh e3
bash scripts/cup_pipeline/evaluate.sh e3 dev
```

Random collection may overlap E1 training. The targeted sampler requires the E1 development report. The first four position bins on each axis each span 5 cm. E3 starts from the accepted E1 counts, prioritizes cells below two examples, then prefers lower counts. Attempts add a penalty of 0.15 each and development failures subtract 0.25 each up to three failures. A provisional count within each batch encourages diversity. After eight proposals to a still-underfilled cell, only one slot retains the original priority for that cup. The other three rank the difficult cell last. See the E2 evidence in the protocol amendment. The sampler rejects separations below 11 cm and leaves 7 mm margins within chosen cells to reduce drift during initial settling. This latter choice affects within-cell diversity. Additional sets use eight background PNG writers with the same AV1 export settings, synchronized before reset. Keep object positions as verification data only.

Formal training uses the same official LeRobot training loop, policy, action chunks and preprocessor as the smoke run. A process-local CPU cache decodes immutable videos sequentially, checks presentation timestamps, validates action and image equality against the official reader at boundary and midpoint samples and releases RAM on exit. Budget approximately 51 GiB for 50 episodes or 102 GiB for 100 episodes plus worker buffers. Run only one training job. The uncached train.sh route is available when RAM is limited.

The official configuration patcher may remove training-only fields during inference. Subsequent formal runs copy the model first and record the immutable source and its hashes. Evaluation uses the public 20-second file with eight parallel slots, the same seed sequence and a fixed positive number of trials. Keep seeds reserved until the development choice is locked. A held-out result cannot guide more tuning.

## Inspect the evidence

Each collection saves attempts.csv. The launch version used for E1 predated that check, so the coordinator ran `.venv/bin/python scripts/cup_pipeline/check_collection.py outputs/runs/e1 datasets/local/cup_e1 50` separately. Run it only once. The current launcher already includes it. The supplementary collection check validates the positions of the first and last recorded sample against the accepted slot, and measures the settling displacement before step six. It writes collection.json and starts.csv. See [dataset assembly](../scripts/cup_merge/README.md) for input hashes, duplicate checks, statistics and video references. Compare the two manifests' E1 entries before treating E2 and E3 as a shared-prefix study.

Each evaluate command checks the reloaded checkpoint hash, runs the public evaluator, then invokes [analyze.sh](../scripts/cup_pipeline/analyze.sh) on the completed official log. The VB-POSE comparison uses the preserved training snapshot. V-AUG uses a separate snapshot and the same log. [Trajectory diagnostics](cup_trace.md) check status and strict geometry against every official outcome and extract labeled evidence from the saved clips. The encoder excludes auto-reset frames. The final recorded image can precede task termination by up to five steps.

```bash
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/p2_act/audit.jsonl --rollout-log outputs/runs/p2_act/rollout.jsonl --out-dir outputs/diagnostics/p2_act --frames
bash scripts/cup_pipeline/general.sh python -m scripts.cup_merge check --dataset datasets/local/cup_p2
```
