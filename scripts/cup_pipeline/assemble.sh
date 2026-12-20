#!/usr/bin/env bash
# Complete one immutable training set from a frozen prefix and a verified addition.
set -euo pipefail
cd "$(dirname "$0")/../.."
id=$1
base=e1
case "$id" in
    e2) run=add_random; addition=cup_random; replay=(--replay);;
    e3) run=add_target; addition=cup_target; replay=(--feedback outputs/study/e1/dev/regions.csv);;
    e7) run=add_standard; addition=cup_standard; base=e5; delay=0; replay=(--recovery);;
    e8) run=add_delayed; addition=cup_delayed; base=e5; delay=15; replay=(--recovery);;
    *) exit 2;;
esac
input="datasets/local/$addition"
dest="datasets/local/cup_$id"
out="outputs/runs/$run"
check=(bash scripts/cup_pipeline/general.sh python)
test ! -e "$dest"
test -s "$out/attempts.csv"
# LeRobot aggregates a set of feature keys. Pin the JSON key order for repeat builds.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0
prefix=(--e1 datasets/local/cup_e1)
if [[ $base == e5 ]]; then
    cmp "$out/reference.csv" outputs/study/e5/dev/regions.csv
    "${check[@]}" -m report.recovery "$out" outputs/study/e5/dev/regions.csv "$delay"
    prefix=(--baseline datasets/local/cup_e5 --expected-baseline 100)
fi
(cd "datasets/local/cup_$base" && sha256sum -c "../../../outputs/study/$base/dataset.sha256")
if [[ ! -e "$out/collection.json" ]]; then
    "${check[@]}" scripts/cup_pipeline/collection_evidence.py "$out" "$input" "${replay[@]}"
fi
"${check[@]}" -m scripts.cup_merge merge "${prefix[@]}" --addition "$input" --expected-addition 50 --output "$dest"
(cd "datasets/local/cup_$base" && sha256sum -c "../../../outputs/study/$base/dataset.sha256")
