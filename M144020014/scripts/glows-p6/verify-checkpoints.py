"""Verify the P6 ACT checkpoints and the configuration used to train them."""

import json
import math
import re
import sys
from pathlib import Path

import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


def read_json(path):
    return json.loads(path.read_text())


def verify(mode):
    run, steps, save, log_frequency = {
        "smoke": ("p6_smoke", (3, 6, 7), 3, 1),
        "train": ("cup_v5_p6_150", (56170, 112340, 168510, 169075), 56170, 500),
    }[mode]
    root = Path("physical-ai26-course-project/outputs/train") / run / "checkpoints"
    log = Path(f"{run}-train.log").read_text()
    assert "End of training" in log
    assert tuple(map(int, re.findall(r"Checkpoint policy after step (\d+)", log))) == steps
    losses = [float(value) for value in re.findall(r"\bloss:(\S+)", log)]
    assert len(losses) == steps[-1] // log_frequency and all(map(math.isfinite, losses))
    assert sorted(path.name for path in root.iterdir()) == [f"{step:06}" for step in steps] + ["last"]
    reference = read_json(Path("v5-train-reference.json"))
    policy_fields = tuple(key for key in reference["policy"] if key not in {"pretrained_path"})
    for step in steps:
        checkpoint = root / f"{step:06}"
        model = checkpoint / "pretrained_model"
        state = checkpoint / "training_state"
        cfg = read_json(model / "train_config.json")
        for key in ("seed", "batch_size", "num_workers", "resume", "optimizer", "scheduler", "save_checkpoint"):
            assert cfg[key] == reference[key], key
        assert cfg["steps"] == steps[-1] and cfg["save_freq"] == save
        assert cfg["dataset"]["repo_id"] == "local/cup_v5_p6_150"
        assert not cfg["dataset"]["image_transforms"]["enable"]
        assert cfg["dataset"]["video_backend"] == reference["dataset"]["video_backend"]
        assert not cfg["policy"]["pretrained_path"]
        for key in policy_fields:
            assert cfg["policy"][key] == reference["policy"][key], key
        assert read_json(state / "training_step.json")["step"] == step
        for name in ("rng_state.safetensors", "optimizer_state.safetensors", "optimizer_param_groups.json"):
            assert (state / name).stat().st_size > 0
        # Reload on CPU to check the model and both processors without retaining VRAM.
        policy = ACTPolicy.from_pretrained(model, cli_overrides=["--device=cpu"], strict=True)
        make_pre_post_processors(
            policy.config,
            pretrained_path=str(model),
            preprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        assert all(torch.isfinite(value).all() for value in policy.state_dict().values())
        del policy
        print(f"Checkpoint {step} passed")
    assert (root / "last").samefile(root / f"{steps[-1]:06}")


if __name__ == "__main__":
    verify(sys.argv[1])
