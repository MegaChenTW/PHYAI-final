#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  smoke) run=p6_smoke; steps=7; save=3; log_frequency=1 ;;
  train) run=cup_v5_p6_150; steps=169075; save=56170; log_frequency=500 ;;
  *) echo 'Usage: bash run-act-vm.sh smoke|train' >&2; exit 2 ;;
esac
sha256sum --check --quiet SHA256SUMS

bundle=$PWD
export TORCH_HOME="$bundle/torch"
export HF_HUB_OFFLINE=1
cd physical-ai26-course-project
source "${ACT_ENV:-$PWD/.act}/bin/activate"
export PYTHONPATH="$VIRTUAL_ENV/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
test -x "$VIRTUAL_ENV/bin/lerobot-train"
out="outputs/train/$run"
log="$bundle/$run-train.log"
test ! -e "$out" && test ! -e "$log" || { echo "Existing output for $run" >&2; exit 1; }
if [[ $run == cup_v5_p6_150 ]]; then
  test -s "$bundle/p6_smoke.verified" || { echo 'Complete the P6 smoke run first' >&2; exit 1; }
fi

python - <<'PYTHON'
import json
import sys
from importlib.metadata import version
import torch
import torchcodec
import torchvision

assert sys.version_info[:2] == (3, 11)
assert torch.cuda.is_available()
assert torch.__version__ == "2.7.0+cu128"
assert torchvision.__version__ == "0.22.0+cu128"
assert version("lerobot") == "0.4.4" and version("torchcodec") == "0.5"
with open("datasets/local/cup_v5_p6_150/meta/info.json") as source:
    info = json.load(source)
assert (info["total_episodes"], info["total_frames"], info["fps"]) == (150, 135258, 60)
print(torch.cuda.get_device_name(), torch.__version__, torchvision.__version__, version("lerobot"), version("torchcodec"))
PYTHON

mkdir -p outputs/train
command_args=("$VIRTUAL_ENV/bin/lerobot-train"
  --dataset.repo_id=local/cup_v5_p6_150 --dataset.root=datasets/local/cup_v5_p6_150
  --dataset.image_transforms.enable=false --dataset.video_backend=torchcodec
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100
  --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5
  --policy.push_to_hub=false --wandb.enable=false --seed=123 --batch_size=4 --num_workers=4
  --resume=false --save_checkpoint=true --steps="$steps" --save_freq="$save" --log_freq="$log_frequency"
  --output_dir="$out" --job_name="$run")

set -o noclobber
printf '%q ' "${command_args[@]}" > "$log"
printf '\n' >> "$log"
nvidia-smi >> "$log"
python -m pip list --format=freeze >> "$log"
PYTHONUNBUFFERED=1 "${command_args[@]}" 2>&1 | tee -a "$log"

cd "$bundle"
OMP_NUM_THREADS=2 python verify-checkpoints.py "$1"
if [[ $run == cup_v5_p6_150 ]]; then
  base="physical-ai26-course-project/$out/checkpoints"
  find "$base/168510/pretrained_model" "$run-train.log" -type f -print0 |
    sort -z | xargs -0 sha256sum > "$run-candidate.sha256"
  sha256sum --check --quiet "$run-candidate.sha256"
  find "physical-ai26-course-project/$out" "$run-train.log" -type f -print0 |
    sort -z | xargs -0 sha256sum > "$run.sha256"
fi
printf '%s\n' "$steps" > "$run.verified"
echo "VERIFIED $run ($steps steps)"
