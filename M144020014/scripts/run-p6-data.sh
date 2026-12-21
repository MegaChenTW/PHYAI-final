#!/usr/bin/env bash
# Continue after the seed-1010 recording. Run from any directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
p6_records=experiment_records/p6
p6_python=physical-ai26-course-project/.venv/bin/python
p6_name=cup_v5_p6_150
p6_batches=(cup_v5_p6_add100)
p6_seed=1011

exec 9>"$p6_records/continue.lock"
flock -n 9
export HF_HOME
HF_HOME=$(mktemp -d /tmp/p6-hf-cache.XXXXXX)
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MPLCONFIGDIR="$HF_HOME/matplotlib"

printf 'Waiting for the seed-1010 recorder to finalize.\n'
while pgrep -f '^python -u ../record-cups.py auto .*--name cup_v5_p6_add100$' >/dev/null
do
    sleep 15
done

while true
do
    p6_remaining=$("$p6_python" offline-checks/p6_merge.py remaining "${p6_batches[@]}")
    printf 'New successful episodes remaining: %s\n' "$p6_remaining"
    if [[ $p6_remaining == 0 ]]; then
        break
    fi
    p6_batch="cup_v5_p6_add_seed$p6_seed"
    p6_log="$p6_records/record-seed$p6_seed.log"
    if [[ -e $p6_log || -e physical-ai26-course-project/datasets/local/$p6_batch ]]; then
        printf 'P6 source already exists. Inspect %s and %s before continuing.\n' "$p6_log" "$p6_batch" >&2
        exit 1
    fi
    bash record-cups.sh auto --sm v5 --cup-range eval --light-range eval --save-rule eval \
        --seed "$p6_seed" --count "$p6_remaining" --name "$p6_batch" >"$p6_log" 2>&1
    p6_batches+=("$p6_batch")
    p6_seed=$((p6_seed + 1))
done

sha256sum --check "$p6_records/inputs.sha256" >"$p6_records/inputs-check.log"
"$p6_python" offline-checks/p6_merge.py merge "${p6_batches[@]}"

cd physical-ai26-course-project
p6_records=../experiment_records/p6
.venv/bin/python scripts/store.py ingest --dataset "datasets/local/$p6_name" \
    --task HCIS-CupStacking-SingleArm-v0 >"$p6_records/ingest.log" 2>&1
.venv/bin/python scripts/store.py verify --store "stores/$p6_name" \
    --spec my_specs/object_pose.ttl --format text --json "$p6_records/coverage-verification.json" \
    >"$p6_records/verify.log" 2>&1
printf 'P6 DATA VERIFIED\n'
