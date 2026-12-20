#!/usr/bin/env bash
# Usage: bash scripts/cup_pipeline/train.sh DATASET RUN_ID STEPS BATCH SAVE_FREQ [extra ACT flags]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/share/phyai-tools/bin:$PATH"
export CUDA_VISIBLE_DEVICES=GPU-20e6ce9c-a1ad-b1b9-2351-a0983a7e8aed
export TORCH_HOME="$PWD/outputs/cache/torch" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 DO_NOT_TRACK=1 HF_LEROBOT_HOME="$PWD/datasets"
export PYTHONUNBUFFERED=1
mkdir -p outputs/train
exec 9>outputs/training.lock
flock -n 9 || { echo 'An ACT training process holds the lock'; exit 1; }
[[ $2 =~ ^[a-zA-Z0-9_-]+$ && ! -e outputs/train/$2 && ! -e outputs/train/$2.log ]] || exit 2
entry=scripts/cup_act/train.py
if [[ ${CUP_CACHE:-0} == 1 ]]; then entry=scripts/cup_pipeline/train_cached.py; fi
exec > >(tee "outputs/train/$2.log") 2>&1
date -Is
printf 'CUP_CACHE=%s ' "${CUP_CACHE:-0}"
printf '%q ' bash scripts/cup_pipeline/train.sh "$@"
echo
.venv-sim/bin/python "$entry" --dataset "$1" --output-dir "outputs/train/$2" --device cuda --steps "$3" --batch-size "$4" --num-workers 4 --save-freq "$5" --seed 1000 "${@:6}"
date -Is
