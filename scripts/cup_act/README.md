# Local ACT training for Cup Stacking

`train.py` calls the official LeRobot 0.4.4 trainer with a `TrainPipelineConfig`.
LeRobot owns sampling, action padding, normalization, optimization, and checkpoint
serialization. The wrapper adds local input checks, exact metrics, plots, and a
strict checkpoint reload. It disables Hub access, model publication, telemetry,
W&B, and in-training environment evaluation. Run the [course rollout](../../docs/rollout.md)
separately to measure task success.

## Environment on this host

Run from the repository root. Use the paths below on lab-6000. For a separate
worktree, keep the paths to the main installation and data absolute.

```bash
MAIN=/home/shuzen001/PHYAI-final
PY="$MAIN/.venv-sim/bin/python"
DATA="$MAIN/datasets/local/cup_p2"
RUN="$PWD/outputs/train/cup_p2_smoke"
export TORCH_HOME="$MAIN/outputs/cache/torch"
export OMP_NUM_THREADS=4
```

The general environment works for CPU checks. On this host its PyTorch
2.7.0+cu126 build lacks `sm_120` kernels. The existing simulator interpreter has
PyTorch 2.7.0+cu128, torchvision 0.22.0+cu128 and LeRobot 0.4.4. This command
uses the interpreter directly, without launching Isaac Sim. The wrapper selects
LeRobot's PyAV decoder because TorchCodec cannot load the system FFmpeg
libraries here. Neither environment needs package changes.

The official ACT preset initializes its ResNet-18 from ImageNet weights.
Training checks the cached file before constructing the model. The course
rollout also instantiates the backbone, so keep the same `TORCH_HOME` for it.
If preparing another host, copy the verified file into the same relative cache
location. The wrapper never fetches it.

```bash
sha256sum "$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth"
# f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
```

## Smoke test

Use a finalized, fixed dataset. A recorder can create `meta/info.json` while
its episode index and Parquet files are still open. The dry run checks their
row counts, the camera and joint layout, and the requested options. It does
not read frames, create a run, initialize CUDA or train.

```bash
"$MAIN/.venv/bin/python" scripts/cup_act/train.py \
  --dataset "$DATA" --output-dir "$RUN" --steps 10 --batch-size 2 \
  --num-workers 2 --save-freq 10 --device cuda --dry-run
```

After the assigned GPU is available, start one process. The command scopes
CUDA visibility to training. Physical GPU 1 appears as `cuda:0` inside that
process. Use a fresh output directory for each attempt.

```bash
GPU=GPU-20e6ce9c-a1ad-b1b9-2351-a0983a7e8aed
nvidia-smi -i "$GPU" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/cup_act/train.py \
  --dataset "$DATA" --output-dir "$RUN" --device cuda \
  --steps 10 --batch-size 2 --num-workers 2 --log-freq 1 --save-freq 10 --seed 1000
```

The dataset ID defaults to the last two path components, such as
`local/cup_p2`. Set `--repo-id owner/name` if those differ from the recording
ID. The dataset root always comes from the local `--dataset` argument.
Use `--device cpu --num-workers 0` for CPU debugging.

The baseline consumes nine Franka joint positions and two 480 × 640 RGB
views (`front`, `wrist`). Its output contains seven absolute arm joint targets
in radians and one gripper command. Negative closes the gripper and
nonnegative opens it. ACT uses the stored feature order, with no task-text or
object-position input. The default action chunk and execution horizon are
both 100. `--lr` defaults to 1e-5 for both AdamW parameter groups.
`--temporal-ensemble-coeff` is off by default. Setting it selects
`--n-action-steps 1`, which the rollout must also respect.

## Inspect a run

```bash
tail -n 5 "$RUN/metrics.csv"
"$PY" scripts/cup_act/plot_loss.py "$RUN"
CKPT="$RUN/lerobot/checkpoints/last/pretrained_model"
"$MAIN/.venv/bin/python" scripts/cup_act/train.py \
  --dataset "$DATA" --output-dir "${RUN}_cpu_check" --device cpu \
  --check-checkpoint "$CKPT"
```

| File under `$RUN` | Contents |
| --- | --- |
| `run.json` | Command, version information, dataset metadata hashes, runtime device, elapsed time, and status |
| `train.log`, `metrics.csv` | Training log and unrounded metrics, flushed at each logging interval |
| `loss.png`, `loss.pdf` | Headless 300 dpi and vector plots generated on completion or by the plotting command |
| `lerobot/checkpoints/<step>/pretrained_model/` | Native policy, processor states, and `train_config.json` |
| `reload.json` | Resolved checkpoint, model hash, normalization check, and the first frame's finite eight-value action |

The CSV captures LeRobot's interval averages before console rounding. Choose
a log frequency dividing the step count to include the final update in the
plot. LeRobot still saves the last step independently of the logging interval.
Each full checkpoint including optimizer state uses about 592 MiB on this
host. Keep the numbered path for reproducible evaluation as `last` moves.

Reload uses the training dataset to compare saved state and action statistics
with the recorded values, and both cameras with LeRobot's ImageNet statistics.
It restores all model weights strictly, so its own check can run with an empty
backbone cache. A verified reload establishes inference compatibility only.
The course rollout can edit `config.json` in place. Point it at a separate
copy of `pretrained_model` to preserve the training artifacts.

Run the wrapper regression tests on CPU with
`CUDA_VISIBLE_DEVICES='' "$MAIN/.venv/bin/python" -m pytest -q scripts/cup_act`.
