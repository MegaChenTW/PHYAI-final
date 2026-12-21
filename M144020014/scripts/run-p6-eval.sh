#!/usr/bin/env bash
# P6 local evaluation of V5 056170 and T15 168510 (both trained on the original 50 episodes),
# and, alone afterwards, V5-150 168510 (150 episodes, downloaded from Glows.ai).
# Two rollouts may run at once. Each run claims its official log from its own stdout line
# "[rollout] per-episode log: <path>", because official file names only resolve to seconds.
#   bash run-p6-eval.sh --stage dev    [--sequential] [--dry-run]   # seed 20261231, 2 rounds, outputs/p6/dev
#   bash run-p6-eval.sh --stage formal [--sequential] [--dry-run]   # seed 20261230, 50 rounds, outputs/p6/eval
#   bash run-p6-eval.sh --stage formal --only t15                   # rerun one model after an interruption
#   bash run-p6-eval.sh --stage formal --only v150                  # V5-150 alone, same seed and settings
#   bash run-p6-eval.sh --stage seed42-tera                         # V5-150 alone, seed 42, outputs/p6/seed42-tera
#     (cross-team supplement: seed 42 matches the teammates' tera0406 logs, so the duplicate-seed check is skipped)
set -u
WS="$(cd "$(dirname "$0")" && pwd)"
REPO="$WS/physical-ai26-course-project"
fail() { echo "STOP: $*" >&2; exit 1; }
[[ ${1:-} == --stage && ${2:-} =~ ^(dev|overlap|formal|seed42-tera)$ ]] || fail 'expected --stage dev|overlap|formal|seed42-tera [--sequential] [--dry-run] [--only v5|t15|v150]'
STAGE=$2; shift 2
DRY=0; SEQ=0; models=(v5 t15); [ "$STAGE" = seed42-tera ] && models=(v150)
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --sequential) SEQ=1 ;;
    --only) [[ ${2:-} =~ ^(v5|t15|v150)$ ]] || fail "--only v5|t15|v150"; models=("$2"); shift ;;
    *) fail "unknown flag $1" ;;
  esac
  shift
done
declare -A ROUNDS
case $STAGE in
  formal)  SEED=20261230; ROUNDS=([v5]=50 [t15]=50 [v150]=50); ROOT="$REPO/outputs/p6/eval" ;;
  dev)     SEED=20261231; ROUNDS=([v5]=2 [t15]=2);   ROOT="$REPO/outputs/p6/dev" ;;
  seed42-tera) SEED=42; ROUNDS=([v150]=50); ROOT="$REPO/outputs/p6/seed42-tera" ;;
  overlap) SEED=20261232; ROUNDS=([v5]=6 [t15]=2);   ROOT="$REPO/outputs/p6/dev-overlap" ;;  # V5 longer, so both step together
esac
EVAL_SHA=5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf
ROLL_SHA=0179bb5a0c15afca50319fa4117fd15bd1ef864ec13d9b418b9561abe7fcbe41
GAP=5            # seconds between the first run's official log and the second launch
CLAIM_WAIT=900   # seconds allowed for Isaac Sim start-up until the official log line appears
[[ " ${models[*]} " == *" v150 "* && ! $STAGE =~ ^(formal|seed42-tera)$ ]] && fail "v150 runs only in the formal or seed42-tera stage"
[[ $STAGE == seed42-tera && ${models[*]} != v150 ]] && fail "seed42-tera runs only v150"
declare -A LABEL=([v5]="V5 056170" [t15]="T15 168510" [v150]="V5-150 168510")
declare -A SRC=([v5]="$REPO/outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model"
                [t15]="$WS/glows-results/p5t/physical-ai26-course-project/outputs/train/cup_p5t_r1/checkpoints/168510/pretrained_model"
                [v150]="$WS/glows-results/p6/physical-ai26-course-project/outputs/train/cup_v5_p6_150/checkpoints/168510/pretrained_model")
declare -A LIST=([v5]="$REPO/outputs/p5/t-formal/v5/source_sha256.txt" [t15]="$REPO/outputs/p5/t-dev/t15/source_sha256.txt")
V150_MANIFEST="$WS/glows-results/p6/cup_v5_p6_150-candidate.sha256"   # remote hashes, paths relative to glows-results/p6
declare -A STORE=([v5]=cup_v5_eval [t15]=cup_v5_eval [v150]=cup_v5_p6_150)
declare -A SHA=([v5]=963cbf4ed7aac8d41b65e1e55d026e3c4f2abea2aad071e7f85a60ffba943513
                [t15]=f21ef295e33ef9bc427db2eed65f6787dd9883f10bdd51f266a0ee993b0fd481
                [v150]=ff73105a98e06a163aa72675ee155b6fbe6dfcbf85b11f1590d57ede9b908cfa)
cd "$WS" || exit 1

# ---------------- checks before any simulation ----------------------------------------------------------------
test -x "$REPO/.venv-sim/bin/python" || fail "simulation environment missing"
[ "$(sha256sum "$REPO/eval/cup_stacking_eval.py" | cut -d' ' -f1)" = "$EVAL_SHA" ] || fail "evaluator hash changed"
[ "$(sha256sum "$REPO/scripts/rollout.py" | cut -d' ' -f1)" = "$ROLL_SHA" ] || fail "rollout.py hash changed"
[ -n "${DISPLAY:-}" ] || fail "DISPLAY not set"
(cd glows-results/p5t && sha256sum -c --quiet cup_p5t_r1.sha256) || fail "T source manifest"
[ -d "$REPO/stores/cup_v5_eval" ] && [ -f "$REPO/my_specs/object_pose.ttl" ] || fail "store or spec missing"
# the seed may appear only in official logs that this stage already archived (seed42-tera reuses 42 on purpose)
[ "$STAGE" = seed42-tera ] || for f in "$REPO"/outputs/rollout/*.jsonl; do
  s=$(head -1 "$f" 2>/dev/null | python3 -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("seed"))
except Exception: print("")')
  [ "$s" = "$SEED" ] || continue
  own=0; for o in "$ROOT"/*/official.jsonl; do [ -f "$o" ] && cmp -s "$f" "$o" && own=1; done
  [ $own -eq 1 ] || fail "seed $SEED already used in $(basename "$f") (not archived by P6 $STAGE)"
done
[ "$STAGE" = seed42-tera ] || ! grep -l "seed[\"=: ]*$SEED" "$WS"/diagnostics/*.jsonl 2>/dev/null | grep -q . || fail "seed $SEED appears in diagnostics/"
for m in "${models[@]}"; do
  src=${SRC[$m]}
  if [ "$m" = v150 ]; then
    (cd "$WS/glows-results/p6" && sha256sum --quiet -c "$V150_MANIFEST") || fail "v150 differs from the remote manifest"
    [ -f "$REPO/stores/${STORE[$m]}/dataset.ttl" ] || fail "store ${STORE[$m]} missing"
  else
    (cd "$src" && sha256sum --quiet -c "${LIST[$m]}") || fail "$m source differs from earlier evaluations"
  fi
  [ "$(sha256sum "$src/model.safetensors" | cut -d' ' -f1)" = "${SHA[$m]}" ] || fail "$m model hash"
  python3 - "$src/config.json" <<'PY' || fail "$m: expected h100 TE off"
import json,sys
c=json.load(open(sys.argv[1]))
assert c['chunk_size']==c['n_action_steps']==100 and c.get('temporal_ensemble_coeff') is None
PY
  [ -e "$ROOT/$m" ] && fail "refusing to reuse $ROOT/$m (move it to a failed_* folder first)"
done
echo "checks ok: stage $STAGE, seed $SEED, models ${models[*]}, rounds $(for m in "${models[@]}"; do printf '%s=%s ' $m ${ROUNDS[$m]}; done), evaluator + rollout.py hashes, display $DISPLAY, sources, dirs free"
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader || fail "GPU unavailable"
df -h "$REPO" | awk 'NR==2{print "disk free: "$4}'

cmd_for() {
  local run="$ROOT/$1"
  CMD=(python -u ../rollout-p5w.py --diag-out "$run/diag.jsonl" --task=eval/cup_stacking_eval.py
       --policy_type=lerobot-act --policy_checkpoint_path="$run/pretrained_model" --device=cuda --enable_cameras
       --eval_rounds=${ROUNDS[$1]} --seed=$SEED --num_envs=1 --policy_action_horizon=100 --episode_length_s=20)
}
if [ $DRY -eq 1 ]; then
  for m in "${models[@]}"; do cmd_for "$m"; echo "[dry-run] $m (${LABEL[$m]}) -> $ROOT/$m"; echo "[dry-run]   ${CMD[*]}"; done
  echo "[dry-run] mode: $([ $SEQ -eq 1 ] || [ ${#models[@]} -eq 1 ] && echo sequential || echo parallel, second start ${GAP}s after first official log)"
  exit 0
fi

# ---------------- runs ----------------------------------------------------------------------------------------
xdpyinfo >/dev/null || fail "display unavailable"
mkdir -p "$ROOT" || exit 1
declare -A PID CLAIM
prepare() {
  local m=$1 src=${SRC[$1]} run="$ROOT/$1"
  mkdir "$run" "$run/shots" "$run/compare" || fail "cannot create $run"
  ( cd "$src" && sha256sum * ) > "$run/source_sha256.txt"
  cp -r "$src" "$run/pretrained_model"
  chmod u+w "$run/pretrained_model" "$run"/pretrained_model/*
  diff -qr "$src" "$run/pretrained_model" >/dev/null || fail "$m copy differs"
  ( cd "$run/pretrained_model" && sha256sum * ) > "$run/sha256_before.txt"
  sha256sum "$REPO/scripts/rollout.py" "$REPO/eval/cup_stacking_eval.py" "$WS/rollout-diag.py" "$WS/cup_diag.py" \
    "$WS/rollout-p5w.py" > "$run/evaluator_sha256.txt"
  nvidia-smi --query-gpu=name,driver_version,memory.used,memory.free --format=csv,noheader > "$run/gpu_start.txt"
}
launch() {
  local m=$1 run="$ROOT/$1"
  cmd_for "$m"
  printf '%q ' "${CMD[@]}" > "$run/command.txt"; echo >> "$run/command.txt"
  echo "=== $m (${LABEL[$m]}) start $(date '+%F %T') run=$run"
  ( cd "$REPO" && source "$WS/activate-sim.sh" >/dev/null && exec "${CMD[@]}" ) > "$run/rollout.log" 2>&1 &
  PID[$m]=$!
  echo "${PID[$m]}" > "$run/pid"
}
claim() {  # wait for this run's own official log line, then check its header
  local m=$1 run="$ROOT/$1" t=0 rel
  while :; do
    rel=$(sed -n 's/^\[rollout\] per-episode log: //p' "$run/rollout.log" | head -1)
    [ -n "$rel" ] && [ -s "$REPO/$rel" ] && break
    kill -0 "${PID[$m]}" 2>/dev/null || fail "$m exited before its official log appeared (see $run/rollout.log)"
    [ $t -ge $CLAIM_WAIT ] && fail "$m: no official log after ${CLAIM_WAIT}s"
    sleep 2; t=$((t+2))
  done
  CLAIM[$m]=$(readlink -f "$REPO/$rel")
  python3 - "${CLAIM[$m]}" "$run/pretrained_model" "$SEED" <<'PY' || fail "$m official header"
import json,sys
h=json.loads(open(sys.argv[1]).readline())
assert h['type']=='header' and h['checkpoint']==sys.argv[2] and h['seed']==int(sys.argv[3]) and h['num_envs']==1, h
PY
  echo "${CLAIM[$m]}" > "$run/official_path.txt"
  echo "    $m claimed $(basename "${CLAIM[$m]}") (header checkpoint ok) $(date '+%T')"
}
for m in "${models[@]}"; do prepare "$m"; done
# a single-model run keeps its GPU samples in its own folder, so earlier stage-level samples stay untouched
SAMPLES="$ROOT/gpu_samples.csv"; [ ${#models[@]} -eq 1 ] && SAMPLES="$ROOT/${models[0]}/gpu_samples.csv"
( while :; do printf '%s,%s,' "$(date +%T)" "$(pgrep -fc 'rollout-p5w.py --diag-out '"$ROOT")"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; sleep 10; done ) > "$SAMPLES" 2>/dev/null &
SAMPLER=$!; trap 'kill $SAMPLER 2>/dev/null' EXIT
if [ $SEQ -eq 0 ] && [ ${#models[@]} -eq 2 ]; then
  launch v5; claim v5
  sleep $GAP
  launch t15; claim t15
  [ "${CLAIM[v5]}" != "${CLAIM[t15]}" ] || fail "both runs claimed the same official log"
  if kill -0 "${PID[v5]}" 2>/dev/null && kill -0 "${PID[t15]}" 2>/dev/null; then
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader > "$ROOT/gpu_both_running.txt"
    echo "    both alive after T15 claim; GPU $(cat "$ROOT/gpu_both_running.txt")"
  else echo "    note: v5 already finished before T15 claimed its log (no stepping overlap)"; fi
  for m in v5 t15; do wait "${PID[$m]}"; echo $? > "$ROOT/$m/exit_code"; done
else
  for m in "${models[@]}"; do launch "$m"; claim "$m"; wait "${PID[$m]}"; echo $? > "$ROOT/$m/exit_code"; done
fi

# ---------------- per-run checks and compare (one at a time) --------------------------------------------------
for m in "${models[@]}"; do
  run="$ROOT/$m"; src=${SRC[$m]}; rc=$(cat "$run/exit_code"); off=${CLAIM[$m]}; name=$(basename "$off")
  echo "=== $m end rc=$rc official=$name shots=$(ls "$run/shots" | grep -c jpg)"
  grep -E "Final success rate|attach failed" "$run/rollout.log" | tail -3
  ( cd "$run/pretrained_model" && sha256sum * ) > "$run/sha256_after.txt"
  ( cd "$src" && sha256sum -c --quiet "$run/source_sha256.txt" ) || fail "$m SOURCE CHANGED"
  [ "$rc" -eq 0 ] || fail "$m exited $rc (outputs kept in $run)"
  cp "$off" "$run/$name" && cp "$off" "$run/official.jsonl"
  python3 - "$run/official.jsonl" "$SEED" "${ROUNDS[$m]}" "$run/pretrained_model" <<'PY' || fail "$m official log check failed"
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
h, eps = rows[0], [r['episode'] for r in rows[1:] if r.get('type') == 'episode']
assert h.get('type') == 'header' and h.get('seed') == int(sys.argv[2]) and h.get('num_envs') == 1, h
assert h.get('checkpoint') == sys.argv[4] and h.get('episode_length_s') == 20, h
assert eps == list(range(int(sys.argv[3]))), eps
print('    official log ok:', len(eps), 'episodes,', sum(r.get('status') == 'succeeded' for r in rows[1:]), 'succeeded')
PY
  ts=${name%.jsonl}
  store="$REPO/stores/${STORE[$m]}"
  [[ ! -e "$store/findings/object_pose__${ts}.ttl" ]] || fail "duplicate compare"
  (cd "$REPO" && source "$WS/activate-act.sh" >/dev/null &&
    python scripts/store.py compare --store "stores/${STORE[$m]}" --spec my_specs/object_pose.ttl \
      --rollout-log "$run/$name" --format text --json "$run/compare/compare.json") > "$run/compare/compare.log" 2>&1 || fail "$m compare"
  cp "$store/figures/compare/object_pose__${ts}__"*.png "$store/findings/object_pose__${ts}.ttl" "$run/compare/" || fail "$m artifacts"
  echo "    compare ok: $(grep -m1 -iE 'success' "$run/compare/compare.log")"
done
echo "P6 $STAGE runs complete $(date '+%F %T')"
