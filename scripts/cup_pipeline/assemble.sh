#!/usr/bin/env bash
# Complete one immutable training set from E1 and the verified addition.
set -euo pipefail
cd "$(dirname "$0")/../.."
id=$1
case "$id" in
    e2) run=add_random; addition=cup_random; replay=(--replay);;
    e3) run=add_target; addition=cup_target; replay=(--feedback outputs/study/e1/dev/regions.csv);;
    *) exit 2;;
esac
input="datasets/local/$addition"
dest="datasets/local/cup_$id"
out="outputs/runs/$run"
check=(bash scripts/cup_pipeline/general.sh python)
test ! -e "$dest"
test -s "$out/attempts.csv"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
(cd datasets/local/cup_e1 && sha256sum -c ../../../outputs/study/e1/dataset.sha256)
if [[ ! -e "$out/collection.json" ]]; then
    "${check[@]}" scripts/cup_pipeline/collection_evidence.py "$out" "$input" "${replay[@]}"
fi
"${check[@]}" -m scripts.cup_merge merge --e1 datasets/local/cup_e1 --addition "$input" --expected-addition 50 --output "$dest"
(cd datasets/local/cup_e1 && sha256sum -c ../../../outputs/study/e1/dataset.sha256)
