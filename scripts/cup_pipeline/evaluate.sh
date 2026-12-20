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
[[ "$id" =~ ^[a-zA-Z0-9_-]+$ && "$model" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
run="${id}_${split}"
root="outputs/train/$model"
test -f "$root/reload.json"
checkpoint=$(realpath "$root/lerobot/checkpoints/last/pretrained_model")
out="outputs/study/$id"
mkdir -p "$out"
test ! -e "$out/$split"
python3 - "$root" "$checkpoint" "$horizon" <<'PY'
import hashlib, json, sys
from pathlib import Path
root, ckpt = map(Path, sys.argv[1:3])
run = json.loads((root / "run.json").read_text())
report = json.loads((root / "reload.json").read_text())
if run["status"] != "verified" or run["options"]["steps"] != 20000:
    raise ValueError("Use a verified 20k training run for the formal comparison")
if not 1 <= int(sys.argv[3]) <= report["chunk_size"]:
    raise ValueError("Invalid action horizon")
with (ckpt / "model.safetensors").open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != report["model_sha256"]:
        raise ValueError("Checkpoint changed after verification")
if hashlib.sha256(Path("eval/cup_stacking_eval.py").read_bytes()).hexdigest() != "5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf":
    raise ValueError("Public evaluator changed")
PY
bash scripts/cup_pipeline/sim.sh record "$run" "$seed" "$trials" 8 act "$checkpoint" "$horizon"
bash scripts/cup_pipeline/analyze.sh "$id" "$split" "$model"
