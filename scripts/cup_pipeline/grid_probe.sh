#!/usr/bin/env bash
# Compare the two scripted timings across the whole training grid without saving demonstrations.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p outputs/coord
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 2213 2214; do
    starts=outputs/coord/grid-$seed.json
    result=outputs/coord/probe-$seed.csv
    .venv/bin/python -m scripts.cup_pipeline.expert_probe "$starts" --grid "$seed"
    runs=()
    for variant in 0 late; do
        id=probe_${seed}_$variant
        delay=0
        if [[ $variant == late ]]; then delay=15; fi
        bash scripts/cup_pipeline/sim.sh record "$id" "$seed" 16 16 probe "$starts" 0 "$delay"
        runs+=("outputs/runs/$id")
        bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace \
            --audit "outputs/runs/$id/audit.jsonl" --out-dir "outputs/diagnostics/$id" --frames
    done
    .venv/bin/python -m scripts.cup_pipeline.expert_probe "$result" --grid "$seed" --runs "${runs[@]}"
done
