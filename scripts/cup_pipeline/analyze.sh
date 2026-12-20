#!/usr/bin/env bash
# Work only with a finished official log and its immutable verification snapshot.
set -euo pipefail
cd "$(dirname "$0")/../.."
id=$1 split=$2 model=${3:-$1}
case "$split" in
    dev) trials=32;;
    final) trials=100;;
    *) exit 2;;
esac
src="outputs/runs/${id}_${split}"
out="outputs/study/$id"
log="$src/rollout.jsonl"
test -s "$log"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
check=(bash scripts/cup_pipeline/general.sh python)
"${check[@]}" -m scripts.cup_eval compare --verification "outputs/study/$model/verify" --rollout-log "$log" --expected-trials "$trials" --output "$out/$split"
"${check[@]}" -m scripts.cup_pipeline.lighting "datasets/local/cup_$model" "$out/${split}_lighting" --log "$log"
"${check[@]}" -m scripts.cup_trace --audit "$src/audit.jsonl" --rollout-log "$log" --out-dir "$out/${split}_trace" --frames
starts=(outputs/runs/e1/starts.csv)
case "$model" in
    e1) ;;
    e2) starts+=(outputs/runs/add_random/starts.csv);;
    e3) starts+=(outputs/runs/add_target/starts.csv);;
    e5) starts=(outputs/runs/e5/starts.csv);;
    e7) starts=(outputs/runs/e5/starts.csv outputs/runs/add_standard/starts.csv);;
    e8) starts=(outputs/runs/e5/starts.csv outputs/runs/add_delayed/starts.csv);;
    *) exit 2;;
esac
"${check[@]}" -m scripts.cup_pipeline.proximity --study "outputs/study/$model" --starts "${starts[@]}" --analysis "$out/$split" --out "$out/${split}_proximity"
