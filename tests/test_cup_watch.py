"""The preview entry point always uses new run IDs and the recorded execution horizon."""

import hashlib
import json
import pytest

from scripts.cup_pipeline.watch import command


def spec(root):
    path = root / "outputs/train/e3"
    ckpt = path / "lerobot/checkpoints/020000/pretrained_model"
    ckpt.mkdir(parents=True)
    data = b"checkpoint test"
    checksum = hashlib.sha256(data).hexdigest()
    (ckpt / "model.safetensors").write_bytes(data)
    (path / "run.json").write_text(
        json.dumps(dict(status="verified", options=dict(steps=20000)))
    )
    (path / "reload.json").write_text(
        json.dumps(
            dict(
                normalization_verified=True,
                chunk_size=100,
                temporal_ensemble_coeff=None,
                action_shape=[1, 8],
                model_sha256=checksum,
            )
        )
    )
    report = root / "report"
    report.mkdir()
    trials = dict(e3=dict(model="e3", horizon=100), e4=dict(model="e3", horizon=25))
    (report / "study.json").write_text(json.dumps(dict(trials=trials)))
    design = report / "design.json"
    design.write_text(
        json.dumps(dict(trials=trials, selected="e4", weights=dict(e3=checksum)))
    )
    return design, ckpt


def test_scripted_preview_has_one_slot_and_no_training_inputs(tmp_path):
    args = command(tmp_path, "scripted", None, 3, False, tmp_path / "missing")
    assert args[2] == "live" and args[3].startswith("watch_scripted_")
    assert args[4:] == ["73", "3", "1", "demo"]
    with pytest.raises(ValueError, match="only"):
        command(tmp_path, "scripted", "e3", 2, False, tmp_path / "missing")
    with pytest.raises(ValueError, match="positive"):
        command(tmp_path, "scripted", None, 0, False, tmp_path / "missing")


def test_short_policy_reuses_the_correct_weights_and_validates_them(tmp_path):
    design, ckpt = spec(tmp_path)
    args = command(tmp_path, "act", None, 5, True, design)
    assert args[2] == "record" and args[3].startswith("watch_e4_")
    assert args[4:] == ["4107", "5", "1", "act", str(ckpt), "25"]
    assert command(tmp_path, "act", "e3", 5, False, design)[-1] == "100"
    with pytest.raises(ValueError, match="Unknown"):
        command(tmp_path, "act", "../e3", 5, False, design)
    (ckpt / "model.safetensors").write_bytes(b"another run")
    with pytest.raises(ValueError, match="weights"):
        command(tmp_path, "act", None, 5, True, design)


def test_no_implicit_winner_before_freeze(tmp_path):
    design, _ = spec(tmp_path)
    design.unlink()
    with pytest.raises(ValueError, match="pending"):
        command(tmp_path, "act", None, 1, False, design)
    assert command(tmp_path, "act", "e4", 1, False, design)[-1] == "25"
