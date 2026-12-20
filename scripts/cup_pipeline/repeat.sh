#!/usr/bin/env bash
# Record the first eight development starts for a descriptive repeatability check only.
set -euo pipefail
cd "$(dirname "$0")/../.."
(( $# > 0 )) || { echo 'Usage: bash scripts/cup_pipeline/repeat.sh e1 [e2 ...]'; exit 2; }
mkdir -p outputs/coord
for id in "$@"; do
    case "$id" in
        e1|e2|e3|e5|e7|e8) model=$id; horizon=100;;
        e4) model=e3; horizon=25;;
        e6) model=e5; horizon=25;;
        *) exit 2;;
    esac
    original="outputs/runs/${id}_dev"
    target="${id}_framecheck"
    result="outputs/coord/$id-framecheck.json"
    weights="$PWD/outputs/train/$model/lerobot/checkpoints/020000/pretrained_model"
    test -s "$original/rollout.jsonl" && test -s "$weights/model.safetensors" || exit 1
    test ! -e "$result"
    test ! -e "outputs/runs/$target"
    sha256sum -c "$original/checkpoint.sha256"
    cmp "$original/checkpoint-source.txt" <(printf '%s\n' "$weights")
    echo "Repeating development episodes 0 through 7 for $id"
    bash scripts/cup_pipeline/sim.sh record "$target" 4107 8 8 act "$weights" "$horizon"
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m report.repetition \
        "$original" "outputs/runs/$target" >"$result.tmp"
    mv "$result.tmp" "$result"
    echo "Saved $result"
done
