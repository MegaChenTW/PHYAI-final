#!/usr/bin/env bash
# Rebuild the checked local PDF from tracked evidence, or regenerate the evidence from raw runs.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/outputs/report_deps${PYTHONPATH:+:$PYTHONPATH}"
python=.venv/bin/python
reader=(bash scripts/cup_pipeline/general.sh python)
facts=report/facts.json
plots=report/figures
case "${1:-typeset}" in
    evidence|full)
        "${reader[@]}" report/evidence.py "${CUP_DESIGN:-report/design.json}" "$facts"
        "$python" -m report.tables "$facts" report/tables
        # This first preview was captured outside the 12-fps rollout recorder.
        # Retain its tracked figure if the original camera recording is unavailable.
        if [[ -s outputs/coord/state-machine-seed73.mp4 ]]; then
            "$python" "$plots/gen_fig_task.py" outputs/coord/state-machine-seed73.mp4 "$plots/task"
        fi
        "${reader[@]}" "$plots/gen_fig_visualizer.py" outputs/study/e1/local_cup_e1_episode_49.rrd datasets/local/cup_e1 49 "$plots/visualizer"
        "$python" "$plots/gen_fig_study.py" "$facts" "$plots"
        "$python" "$plots/gen_fig_timing.py" "$facts" "$plots"
        candidate=$("$python" -c 'import json; print(json.load(open("report/facts.json"))["selected"])')
        if [[ $candidate == e1 ]]; then candidate=e3; fi
        "$python" "$plots/gen_fig_trials.py" outputs/study "$candidate" "$plots" --also e8
        if [[ $1 == evidence ]]; then exit 0; fi
        ;;
    typeset) ;;
    *) echo "Usage: bash report/make.sh [typeset|evidence|full]" >&2; exit 2;;
esac
"$python" report/build.py
"$python" report/package.py
"$python" -m report.preview
