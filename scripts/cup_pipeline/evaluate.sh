#!/usr/bin/env bash
# Use only completed checkpoints. Never reuse a test run for development.
set -euo pipefail
cd "$(dirname "$0")/../.."
id=$1
split=$2
case "$split" in
    dev) seed=4107; trials=32;;
    final) seed=95173; trials=100;;
    *) exit 2;;
esac
model=${3:-$id}
horizon=${4:-100}
run="${id}_${split}"
root="outputs/train/$model"
test -f "$root/reload.json"
checkpoint=$(realpath "$root/lerobot/checkpoints/last/pretrained_model")
out="outputs/study/$id"
mkdir -p "$out"
bash scripts/cup_pipeline/sim.sh record "$run" "$seed" "$trials" 8 act "$checkpoint" "$horizon"
log="outputs/runs/$run/rollout.jsonl"
check=(bash scripts/cup_pipeline/general.sh python)
"${check[@]}" -m scripts.cup_eval compare --verification "outputs/study/$model/verify" --rollout-log "$log" --expected-trials "$trials" --output "$out/$split"
"${check[@]}" -m scripts.cup_pipeline.lighting "datasets/local/cup_$model" "$out/${split}_lighting" --log "$log"
