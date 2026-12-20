"""A reserved-seed evaluation must use the recorded configuration and dev artifacts."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize(
    "variant",
    [
        "complete",
        "wrong_model",
        "wrong_horizon",
        "wrong_hash",
        "changed_log",
        "no_choice",
    ],
)
def test_reserved_protocol(tmp_path, variant):
    # A fake simulator in a temporary root records whether execution reached it.
    root = Path(__file__).resolve().parents[1]
    folder = tmp_path / "scripts/cup_pipeline"
    folder.mkdir(parents=True)
    shutil.copy(root / "scripts/cup_pipeline/evaluate.sh", folder)
    (folder / "sim.sh").write_text('printf "%s " "$@" > simulated\n')
    (folder / "analyze.sh").write_text("exit 0\n")
    (tmp_path / "eval").mkdir()
    shutil.copy(root / "eval/cup_stacking_eval.py", tmp_path / "eval")
    train = tmp_path / "outputs/train/e3"
    model = train / "lerobot/checkpoints/last/pretrained_model"
    model.mkdir(parents=True)
    (model / "model.safetensors").write_bytes(b"fixture")
    weights = hashlib.sha256(b"fixture").hexdigest()
    (train / "reload.json").write_text(
        json.dumps({"chunk_size": 100, "model_sha256": weights})
    )
    (train / "run.json").write_text(
        json.dumps({"status": "verified", "options": {"steps": 20000}})
    )
    dev = tmp_path / "outputs/runs/e4_dev"
    dev.mkdir(parents=True)
    (dev / "rollout.jsonl").write_text("changed" if variant == "changed_log" else "dev")
    study = tmp_path / "decision.json"
    if variant != "no_choice":
        study.write_text(
            json.dumps(
                {
                    "trials": {
                        "e4": {
                            "heldout": True,
                            "model": "e2" if variant == "wrong_model" else "e3",
                            "horizon": 100 if variant == "wrong_horizon" else 25,
                        }
                    },
                    "weights": {
                        "e3": "unknown" if variant == "wrong_hash" else weights
                    },
                    "development_logs": {"e4": hashlib.sha256(b"dev").hexdigest()},
                    "selected": "e4",
                }
            )
        )
    r = subprocess.run(
        ["bash", str(folder / "evaluate.sh"), "e4", "final", "e3", "25"],
        cwd=tmp_path,
        env={**os.environ, "CUP_DESIGN": str(study)},
        capture_output=True,
        text=True,
    )
    if variant == "complete":
        assert r.returncode == 0, r.stderr
        args = (tmp_path / "simulated").read_text().split()
        assert (
            args[:6] == ["record", "e4_final", "95173", "100", "8", "act"]
            and args[-1] == "25"
        )
    else:
        assert r.returncode != 0 and not (tmp_path / "simulated").exists()
