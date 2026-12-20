"""CPU-only regression tests for the Cup Stacking wrapper."""

import json
import logging
import os
import sys
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from . import plot_loss, train


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "local" / "cup_p2"
    for folder in ("meta/episodes", "data"):
        chunk = root / folder / "chunk-000"
        chunk.mkdir(parents=True)
        pq.write_table(pa.table({"index": [0]}), chunk / "file-000.parquet")
    pq.write_table(pa.table({"index": [0]}), root / "meta/tasks.parquet")
    info = {
        "codebase_version": "v3.0",
        "total_episodes": 1,
        "total_frames": 1,
        "fps": 60,
        "features": {
            "action": {"dtype": "float32", "shape": [8]},
            "observation.state": {"dtype": "float32", "shape": [9], "names": train.STATE_NAMES},
            "object_position.blue_cup": {"dtype": "float32", "shape": [3]},
            **{key: {"dtype": "image", "shape": [480, 640, 3]} for key in train.CAMERAS},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/stats.json").write_text("{}")
    return root


@pytest.fixture
def cli(tmp_path, dataset):
    return ["--dataset", str(dataset), "--output-dir", str(tmp_path / "run"), "--steps", "10"]


def test_dry_run_needs_no_gpu_and_writes_nothing(cli, tmp_path, capsys):
    train.main([*cli, "--dry-run"])
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["options"]["repo_id"] == "local/cup_p2"
    assert manifest["dataset"]["total_frames"] == 1
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "flags",
    [
        ["--steps", "0"],
        ["--log-freq", "0"],
        ["--log-freq", "20"],
        ["--batch-size", "-1"],
        ["--lr", "nan"],
        ["--n-action-steps", "101"],
        ["--n-action-steps", "2", "--temporal-ensemble-coeff", "0.01"],
        ["--dataset", "hf://datasets/local/cup_p2"],
        ["--output-dir", "s3://bucket/run"],
        ["--policy.push_to_hub=true"],
        ["--wandb.enable=true"],
    ],
)
def test_reject_bad_or_remote_options(cli, flags):
    with pytest.raises(SystemExit):
        train.parse_args([*cli, *flags])


def test_new_run_only(cli, dataset, tmp_path):
    for path in (tmp_path, dataset / "new_run"):
        with pytest.raises(SystemExit):
            train.parse_args([*cli, "--output-dir", str(path)])


def test_temporal_ensembling(cli):
    args = train.parse_args([*cli, "--temporal-ensemble-coeff", "0.01"])
    assert args.n_action_steps == 1
    assert train.parse_args([*cli, "--chunk-size", "25"]).n_action_steps == 25


@pytest.mark.parametrize("gpu", ["", "0", "0,1", "GPU-1234", "GPU-1234,GPU-5678"])
def test_cuda_requires_one_complete_uuid(tmp_path, monkeypatch, gpu):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
    with pytest.raises(ValueError, match="GPU UUID"):
        train.configure_environment(tmp_path, "cuda")


def test_local_official_act_config(cli):
    args = train.parse_args([*cli, "--device", "cpu"])
    with (
        patch.dict(os.environ, HF_HUB_OFFLINE="0", WANDB_MODE="online", WORLD_SIZE="1", LOCAL_RANK="-1"),
        patch.object(sys, "dont_write_bytecode", True),
    ):
        train.configure_environment(args.output_dir, "cpu")
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert os.environ["WANDB_MODE"] == "disabled"
        for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
            assert os.environ[key] == "1"
        cfg = train.train_config(args)
        cfg.validate()
        assert cfg.policy.type == "act" and cfg.policy.device == "cpu"
        assert cfg.policy.chunk_size == cfg.policy.n_action_steps == 100
        assert cfg.policy.temporal_ensemble_coeff is None
        assert cfg.optimizer.lr == cfg.policy.optimizer_lr_backbone == 1e-5
        assert cfg.dataset.root == str(args.dataset) and cfg.dataset.video_backend == "pyav"
        assert cfg.output_dir == args.output_dir / "lerobot"
        assert cfg.save_checkpoint and not cfg.eval_freq
        assert not cfg.policy.push_to_hub and not cfg.wandb.enable and cfg.wandb.disable_artifact


def test_reject_unfinished_recording(dataset):
    (dataset / "meta/episodes/chunk-000/file-000.parquet").unlink()
    with pytest.raises(ValueError, match="finalized dataset"):
        train.dataset_summary(dataset)


def test_capture_unrounded_tracker_and_restore_precision(cli, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    import torch
    from lerobot.scripts import lerobot_train
    from lerobot.utils.logging_utils import AverageMeter, MetricsTracker

    args = train.parse_args([*cli, "--device", "cpu", "--steps", "1200"])
    args.output_dir.mkdir()
    tf32, benchmark = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark

    def emit_metrics(cfg):
        torch.backends.cuda.matmul.allow_tf32 = not tf32
        torch.backends.cudnn.benchmark = not benchmark
        meters = {k: AverageMeter(k) for k in ("loss", "grad_norm", "lr", "update_s", "dataloading_s")}
        tracker = MetricsTracker(8, 600, 1, meters, initial_step=1200)
        tracker.loss = 0.000123456
        logging.info(tracker)
        state = cfg.output_dir / "checkpoints/last/training_state"
        state.mkdir(parents=True)
        (state / "training_step.json").write_text('{"step": 1200}')

    monkeypatch.setattr(lerobot_train, "train", emit_metrics)
    monkeypatch.setattr(logging.getLogger(), "level", logging.INFO)
    monkeypatch.setattr(train, "plot_loss", lambda run: None)
    train.train(args)
    assert plot_loss.read_loss(args.output_dir / "metrics.csv") == ([1200], [0.000123456])
    assert torch.backends.cuda.matmul.allow_tf32 == tf32
    assert torch.backends.cudnn.benchmark == benchmark


def test_normalization_requires_matching_data(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.factory import IMAGENET_STATS
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.processor_act import make_act_pre_post_processors

    config = ACTConfig(
        device="cpu",
        push_to_hub=False,
        input_features={
            k: PolicyFeature(FeatureType.VISUAL if k in train.CAMERAS else FeatureType.STATE, shape)
            for k, shape in train.INPUTS.items()
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (8,))},
    )
    stats = {
        **{key: IMAGENET_STATS for key in train.CAMERAS},
        "action": {"mean": [0.0] * 8, "std": [1.0] * 8},
        "observation.state": {"mean": [0.0] * 9, "std": [1.0] * 9},
    }
    pre, post = make_act_pre_post_processors(config, stats)
    train.verify_normalization(pre, post, stats)
    changed = {**stats, "action": {"mean": [1.0] * 8, "std": [1.0] * 8}}
    with pytest.raises(ValueError, match="action.mean"):
        train.verify_normalization(pre, post, changed)


@pytest.mark.parametrize("error", ["state", "action", "camera", "extra", "video"])
def test_reject_incompatible_dataset(dataset, error):
    path = dataset / "meta/info.json"
    data = json.loads(path.read_text())
    features = data["features"]
    if error == "state":
        features["observation.state"]["names"].reverse()
    elif error == "action":
        features["action"]["shape"] = [7]
    elif error == "camera":
        features["observation.images.front"]["shape"] = [640, 480, 3]
    elif error == "extra":
        features["observation.extra"] = {"dtype": "float32", "shape": [3]}
    elif error == "video":
        features["observation.images.wrist"]["dtype"] = "video"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        train.dataset_summary(dataset)


@pytest.mark.parametrize("rows", ["", "1,nan", "1,inf", "2,1\n2,0", "2,1\n1,0"])
def test_reject_invalid_loss(rows, tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text(f"steps,loss\n{rows}\n")
    with pytest.raises(ValueError):
        plot_loss.read_loss(path)


def test_exact_steps_and_headless_plot(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    path = tmp_path / "metrics.csv"
    path.write_text("steps,loss\n1000,1.00123456\n2000,0.5\n")
    assert plot_loss.read_loss(path) == ([1000, 2000], [1.00123456, 0.5])
    plot_loss.plot_loss(tmp_path)
    assert (tmp_path / "loss.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "loss.png").read_bytes().startswith(b"\x89PNG")
