#!/usr/bin/env bash
# Validate an immutable training version, then fit the preregistered ACT configuration.
set -euo pipefail
cd "$(dirname "$0")/../.."
id=$1
case "$id" in
    e1) count=50;;
    e2|e3|e5) count=100;;
    e7|e8) count=150;;
    *) exit 2;;
esac
dataset="datasets/local/cup_$id"
out="outputs/study/$id"
mkdir -p outputs/study
mkdir "$out"
exec > >(tee "$out/process.log") 2>&1
export OMP_NUM_THREADS=2
check=(bash scripts/cup_pipeline/general.sh python)
date -Is
"${check[@]}" scripts/cup_pipeline/inspect_data.py "$dataset" "$out" --visualize "$((count-1))"
python3 - "$out" "$count" <<'PY'
import csv, sys
from pathlib import Path
rows=list(csv.DictReader((Path(sys.argv[1])/'quality.csv').open()))
if len(rows)!=int(sys.argv[2]) or not all(r['final']=='True' and int(r['frames'])==595 for r in rows):
    raise ValueError('Check final cup geometry, length and demonstration count before training')
PY
"${check[@]}" -m scripts.cup_eval verify --dataset "$dataset" --output "$out/verify"
"${check[@]}" -m scripts.cup_pipeline.lighting "$dataset" "$out/lighting"
CUP_CACHE=1 bash scripts/cup_pipeline/train.sh "$dataset" "$id" 20000 16 5000 --log-freq 50
(cd "$dataset" && sha256sum -c "../../../$out/dataset.sha256")
date -Is
