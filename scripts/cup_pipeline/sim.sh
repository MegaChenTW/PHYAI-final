#!/usr/bin/env bash
# Usage: bash scripts/cup_pipeline/sim.sh live|batch|record ID SEED COUNT ENVS demo|collect|act [DATASET_ID|CHECKPOINT] [TARGET|HORIZON] [PROFILE] [FEEDBACK|DELAY] [RECOVERY_DELAY]
set -eo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/share/phyai-tools/bin:$PATH"
source scripts/sim_env.sh
set -u
mode=$1 id=$2 seed=$3 count=$4 envs=$5 job=$6
[[ $id =~ ^[a-zA-Z0-9_-]+$ && $seed =~ ^[0-9]+$ && $count =~ ^[1-9][0-9]*$ && $envs =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p outputs/runs outputs/live
exec 9>outputs/simulation.lock
flock -n 9 || { echo 'An experiment is already using the simulator'; exit 1; }
out=outputs/runs/$id
mkdir "$out"
exec > >(tee "$out/console.log") 2>&1
export CUDA_VISIBLE_DEVICES=GPU-dc2faf2a-b0c9-6156-b7bc-6c43b8c18202
export TORCH_HOME="$PWD/outputs/cache/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1 CUP_EXPERIMENT_ID=$id CUP_AUDIT="$PWD/$out/audit.jsonl"
unset CUP_LIVE_PATH CUP_RECORD_DIR CUP_BATCH
case "$mode" in
    record) export CUP_RECORD_DIR="$PWD/$out/clips" CUP_LIVE_PATH="$PWD/outputs/live/current.jpg";;
    live) export CUP_LIVE_PATH="$PWD/outputs/live/current.jpg";;
    batch) export CUP_BATCH=1;;
    *) exit 2;;
esac
case "$job" in
    act)
        label=ACT
        test -s "$7/model.safetensors"
        # The course loader removes training-only fields from config.json in place.
        realpath "$7" > "$out/checkpoint-source.txt"
        sha256sum "$7"/{config.json,model.safetensors} > "$out/checkpoint.sha256"
        cp -rL --reflink=auto "$7" "$out/pretrained_model"
        args=(scripts/rollout.py --policy_type lerobot-act --policy_checkpoint_path "$out/pretrained_model" --task eval/cup_stacking_eval.py --eval_rounds "$count")
        if [[ -n ${8:-} ]]; then args+=(--policy_action_horizon "$8"); fi
        ;;
    demo|collect|probe)
        label='State machine'
        args=(scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos "$count")
        if [[ $job == probe ]]; then
            label='State machine diagnostic'
            cp "$7" "$out/starts.json"
            args+=(--cup_probe "$out/starts.json" --cup_early_descent "$8")
            if [[ -n ${9:-} ]]; then args+=(--cup_close_delay "$9"); fi
        fi
        if [[ $job == collect ]]; then
            [[ $7 =~ ^local/[a-zA-Z0-9_-]+$ && ! -e datasets/$7 ]] || exit 2
            args+=(--record --use_lerobot_recorder --lerobot_dataset_repo_id "$7" --dataset_file "$out/placeholder.hdf5")
            if [[ -n ${8:-} ]]; then args+=(--cup_target "$8"); fi
            if [[ -n ${9:-} ]]; then args+=(--cup_sampling "$9"); fi
            if [[ ${9:-} == balanced ]]; then
                [[ ${10:-} == 0 || ${10:-} == 15 ]] || { echo 'Balanced collection needs an explicit 0 or 15 step delay'; exit 2; }
                args+=(--cup_close_delay "${10}")
            elif [[ ${9:-} == recovery ]]; then
                [[ -s ${10:-} && ( ${11:-} == 0 || ${11:-} == 15 ) ]] || { echo 'Recovery needs the reference CSV and 0 or 15 step delay'; exit 2; }
                cp -- "${10}" "$out/reference.csv"
                args+=(--cup_feedback "$out/reference.csv" --cup_close_delay "${11}")
            elif [[ -n ${10:-} ]]; then args+=(--cup_feedback "${10}"); fi
        fi
        ;;
    *) exit 2;;
esac
if [[ -n ${CUP_LIVE_PATH:-} ]]; then
    # Discard only the transient display frame after acquiring the single-simulator lock.
    rm -f -- "$CUP_LIVE_PATH" outputs/live/current.done
    printf '%s | %s\n' "$label" "$id" >outputs/live/new.txt
    mv outputs/live/new.txt outputs/live/current.txt
fi
args+=(--device cuda:0 --enable_cameras --headless --livestream 0 --seed "$seed" --num_envs "$envs" '--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0')
printf '%q ' bash scripts/cup_pipeline/sim.sh "$@" >"$out/command.sh"
printf '\n' >>"$out/command.sh"
date -Is
git rev-parse HEAD
sha256sum "${args[0]}" eval/cup_stacking_eval.py scripts/cup_pipeline/sim.sh \
    packages/simulator/src/simulator/utils/{cup_capture,cup_sampling,domain_randomization,scene_factors}.py \
    packages/simulator/src/simulator/{tasks/cup_stacking/cup_stacking_env_cfg,datagen/state_machine/cup_stacking}.py > "$out/sources.sha256"
printf '%q ' python "${args[@]}"
echo
python "${args[@]}"
date -Is
if grep -qE '^Traceback |^\[ERROR\] An error occurred:' "$out/console.log"; then exit 1; fi
if [[ $job == collect ]]; then
    python scripts/cup_pipeline/check_collection.py "$out" "datasets/$7" "${8:-0}"
elif [[ $job == act ]]; then
    python - "$out" "$count" <<'PY'
import json,sys,shutil
from pathlib import Path
out=Path(sys.argv[1])
with (out/'audit.jsonl').open() as audit:
    header=json.loads(next(audit))
src=Path(header['rollout_log'])
shutil.copy2(src,out/'rollout.jsonl')
if len(src.read_text().splitlines())!=int(sys.argv[2])+1:
    raise ValueError('Incomplete rollout')
PY
fi
if [[ -n ${CUP_LIVE_PATH:-} ]]; then
    cp outputs/live/current.txt outputs/live/new.done
    mv outputs/live/new.done outputs/live/current.done
fi
