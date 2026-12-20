"""Train official LeRobot 0.4.4 ACT on local Cup Stacking data and verify the checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

if __package__:
    from .plot_loss import plot_loss
else:
    from plot_loss import plot_loss


CAMERAS = ("observation.images.front", "observation.images.wrist")
INPUTS = {"observation.state": (9,), **{key: (3, 480, 640) for key in CAMERAS}}
STATE_NAMES = [f"panda_joint{i}.pos" for i in range(1, 8)] + [
    "panda_finger_joint1.pos",
    "panda_finger_joint2.pos",
]
RESNET_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def local_path(value: str) -> Path:
    if "://" in value or not value.strip():
        raise argparse.ArgumentTypeError("Use a local filesystem path")
    return Path(value).expanduser().resolve()


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", required=True, type=local_path, help="Local LeRobot v3 root")
    parser.add_argument("--repo-id", help="Recording ID, defaults to the last two dataset path components")
    parser.add_argument("--output-dir", required=True, type=local_path, help="New run directory")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="CUDA requires CUDA_VISIBLE_DEVICES set to one full GPU UUID",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--steps", type=int, help="Explicit number of optimizer steps")
    mode.add_argument(
        "--check-checkpoint",
        type=local_path,
        metavar="PRETRAINED_MODEL",
        help="Only reload and test an existing local checkpoint",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate for both parameter groups")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument(
        "--n-action-steps", type=int, help="Default is chunk size, or 1 for temporal ensembling"
    )
    parser.add_argument("--temporal-ensemble-coeff", type=float, help="Off by default")
    parser.add_argument("--log-freq", type=int, default=1)
    parser.add_argument("--save-freq", type=int, default=20_000)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check local metadata and options only, without writing or using CUDA",
    )
    args = parser.parse_args(argv)
    if args.output_dir.exists() or args.output_dir.is_relative_to(args.dataset):
        parser.error("--output-dir must be new and outside the dataset")
    if args.repo_id is None:
        args.repo_id = f"{args.dataset.parent.name}/{args.dataset.name}"
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo_id):
        parser.error("Specify --repo-id as owner/name")
    if args.check_checkpoint:
        if not (args.check_checkpoint / "model.safetensors").is_file():
            parser.error("--check-checkpoint must name a local pretrained_model directory")
        if args.output_dir.is_relative_to(args.check_checkpoint):
            parser.error("--output-dir must be outside the checkpoint")
        return args
    if min(args.steps, args.batch_size, args.log_freq, args.save_freq, args.chunk_size) < 1:
        parser.error("Steps, batch size, frequencies and chunk size must be positive")
    if args.log_freq > args.steps:
        parser.error("--log-freq cannot exceed --steps")
    if args.num_workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("Workers must be nonnegative and seed must be a 32-bit unsigned integer")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    coeff = args.temporal_ensemble_coeff
    if args.n_action_steps is None:
        args.n_action_steps = args.chunk_size if coeff is None else 1
    if not 1 <= args.n_action_steps <= args.chunk_size:
        parser.error("--n-action-steps must be between 1 and --chunk-size")
    if coeff is not None and (not math.isfinite(coeff) or args.n_action_steps != 1):
        parser.error("Temporal ensembling requires a finite coefficient and --n-action-steps 1")
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_summary(root: Path) -> dict:
    from pyarrow.parquet import read_metadata

    info_path, stats_path = root / "meta/info.json", root / "meta/stats.json"
    info = json.loads(info_path.read_text())
    if (
        info["codebase_version"] != "v3.0"
        or min(info["total_episodes"], info["total_frames"], info["fps"]) < 1
    ):
        raise ValueError("Expected a non-empty LeRobot v3.0 dataset")
    features = info["features"]
    policy_keys = {
        k
        for k, f in features.items()
        if k.startswith(("observation.", "action")) or f["dtype"] in ("image", "video")
    }
    if policy_keys != set(INPUTS) | {"action"}:
        raise ValueError(f"Unexpected Cup Stacking policy features: {sorted(policy_keys)}")
    for key, size in (("action", 8), ("observation.state", 9)):
        if features[key]["dtype"] != "float32" or features[key]["shape"] != [size]:
            raise ValueError(f"{key} must be a float32 vector of length {size}")
    if features["observation.state"]["names"] != STATE_NAMES:
        raise ValueError("State joint order differs from the Franka rollout contract")
    # A live recorder updates info.json before it finalizes the episode index
    # and Parquet footers. LeRobot otherwise attempts a Hub fallback.
    for name, total in (("meta/episodes", "total_episodes"), ("data", "total_frames")):
        files = (root / name).glob("*/*.parquet")
        try:
            rows = sum(read_metadata(file).num_rows for file in files)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable {name} Parquet files. Use a finalized dataset.") from exc
        if rows != info[total]:
            raise ValueError(f"Expected {info[total]} rows in {name}, found {rows}. Use a finalized dataset.")
    if not (root / "meta/tasks.parquet").is_file():
        raise ValueError("Missing local meta/tasks.parquet")
    for key in CAMERAS:
        feature = features[key]
        if feature["dtype"] not in ("video", "image") or feature["shape"] != [480, 640, 3]:
            raise ValueError(f"{key} must contain 480 x 640 RGB frames")
        if feature["dtype"] == "video" and not any((root / "videos" / key).glob("*/*.mp4")):
            raise ValueError(f"Missing local videos for {key}")
    return {
        **{key: info[key] for key in ("codebase_version", "total_episodes", "total_frames", "fps")},
        "info_sha256": sha256(info_path),
        "stats_sha256": sha256(stats_path),
    }


def configure_environment(run: Path, device: str) -> None:
    # These libraries read environment variables at import time.
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif not re.fullmatch(
        r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", os.getenv("CUDA_VISIBLE_DEVICES", "")
    ):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one complete assigned GPU UUID")
    if os.getenv("WORLD_SIZE", "1") != "1" or os.getenv("LOCAL_RANK", "-1") != "-1":
        raise ValueError("Launch directly with Python in a single process")
    cache = run / ".cache"
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        DISABLE_TELEMETRY="1",
        WANDB_DISABLED="true",
        WANDB_MODE="disabled",
        HF_HOME=str(cache / "hf"),
        HF_DATASETS_CACHE=str(cache / "datasets"),
        HF_LEROBOT_HOME=str(cache / "lerobot"),
        CUDA_CACHE_PATH=str(cache / "cuda"),
        ACCELERATE_USE_CPU=str(device == "cpu").lower(),
        ACCELERATE_MIXED_PRECISION="no",
        PYTHONDONTWRITEBYTECODE="1",
    )
    sys.dont_write_bytecode = True


def check_runtime(device: str, *, training: bool) -> dict:
    import torch

    details = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "device": device}
    if training:
        # HF offline mode does not cover torchvision's independent weight downloader.
        weights = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
        if not weights.is_file() or sha256(weights) != RESNET_SHA256:
            raise ValueError(
                f"Missing or invalid ImageNet weights at {weights}. Set TORCH_HOME to a verified cache."
            )
        details.update(backbone_path=str(weights), backbone_sha256=RESNET_SHA256)
    if device == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible CUDA device")
        props = torch.cuda.get_device_properties(0)
        uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
        if uuid.lower() != os.environ["CUDA_VISIBLE_DEVICES"].lower():
            raise RuntimeError("cuda:0 does not match the assigned physical UUID")
        arch = f"sm_{props.major}{props.minor}"
        if arch not in torch.cuda.get_arch_list():
            raise RuntimeError(f"{torch.__version__} lacks {arch}. Use the cu128 build for Blackwell.")
        if torch.ones(1, device="cuda:0").item() != 1:
            raise RuntimeError("CUDA kernel check failed")
        details.update(device="cuda:0", gpu_uuid=uuid, name=props.name, architecture=arch)
    return details


def train_config(args: argparse.Namespace):
    from lerobot.configs.default import DatasetConfig, WandBConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.act.configuration_act import ACTConfig

    return TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=args.repo_id, root=str(args.dataset), video_backend="pyav"),
        policy=ACTConfig(
            device=args.device,
            push_to_hub=False,
            chunk_size=args.chunk_size,
            n_action_steps=args.n_action_steps,
            temporal_ensemble_coeff=args.temporal_ensemble_coeff,
            optimizer_lr=args.lr,
            optimizer_lr_backbone=args.lr,
        ),
        output_dir=args.output_dir / "lerobot",
        job_name=args.output_dir.name,
        steps=args.steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        save_checkpoint=True,
        eval_freq=0,
        wandb=WandBConfig(enable=False, disable_artifact=True, mode="disabled"),
    )


def train(args: argparse.Namespace) -> Path:
    import torch
    from lerobot.scripts import lerobot_train
    from lerobot.utils.logging_utils import MetricsTracker
    from lerobot.utils.train_utils import load_training_step

    config = train_config(args)
    run = args.output_dir
    with (
        (run / "train.log").open("x", buffering=1) as log,
        (run / "metrics.csv").open("x", newline="", buffering=1) as csv_file,
    ):
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "steps",
                "loss",
                "grad_norm",
                "lr",
                "update_s",
                "dataloading_s",
                "samples",
                "episodes",
                "epochs",
            ],
        )
        writer.writeheader()
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

        # LeRobot replaces root handlers and rounds steps to "1K" etc. Read the
        # original MetricsTracker on the root logger before text formatting.
        def capture(record: logging.LogRecord) -> bool:
            if record.levelno >= logging.INFO:
                print(formatter.format(record), file=log)
            if isinstance(record.msg, MetricsTracker):
                metrics = record.msg.to_dict()
                writer.writerow(metrics)
                if not all(math.isfinite(metrics[key]) for key in ("loss", "grad_norm")):
                    raise FloatingPointError(f"Non-finite metrics at step {metrics['steps']}")
            return True

        logger = logging.getLogger()
        logger.addFilter(capture)
        # The official trainer enables TF32 and cuDNN benchmarking globally.
        # Restore the startup settings before comparing with a fresh reload.
        tf32 = torch.backends.cuda.matmul.allow_tf32
        benchmark = torch.backends.cudnn.benchmark
        try:
            lerobot_train.train(config)
        except BaseException:
            traceback.print_exc(file=log)
            raise
        finally:
            logger.removeFilter(capture)
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.benchmark = benchmark

    plot_loss(run)
    last = (config.output_dir / "checkpoints/last").resolve(strict=True)
    if load_training_step(last / "training_state") != args.steps:
        raise RuntimeError("The last checkpoint is not the requested final optimizer step")
    return last / "pretrained_model"


def verify_normalization(pre, post, dataset_stats: dict) -> None:
    """Check saved statistics without injecting replacement values at load time."""
    import torch
    from lerobot.configs.types import NormalizationMode
    from lerobot.datasets.factory import IMAGENET_STATS
    from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep

    for pipeline, cls, keys in (
        (pre, NormalizerProcessorStep, [*INPUTS, "action"]),
        (post, UnnormalizerProcessorStep, ["action"]),
    ):
        step = next((s for s in pipeline.steps if isinstance(s, cls)), None)
        if step is None:
            raise ValueError(f"Missing {cls.__name__} in checkpoint")
        state = step.state_dict()
        for key in keys:
            if step.norm_map.get(step.features[key].type) != NormalizationMode.MEAN_STD:
                raise ValueError(f"Expected mean/std normalization for {key}")
            expected = IMAGENET_STATS if key in CAMERAS else dataset_stats[key]
            for name in ("mean", "std"):
                tensor = torch.as_tensor(expected[name], dtype=torch.float32)
                saved = state.get(f"{key}.{name}")
                if saved is None or not torch.isfinite(saved).all() or not torch.equal(saved, tensor):
                    raise ValueError(f"Checkpoint {key}.{name} differs from the training statistics")


def verify_checkpoint(args: argparse.Namespace, path: Path) -> dict:
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    # LeRobot writes a temporary config with delete=False. Keep it in the
    # run only during reload. Long TMPDIR paths break DataLoader Unix sockets.
    previous = tempfile.tempdir
    try:
        tempfile.tempdir = str(args.output_dir / ".cache/tmp")
        config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    finally:
        tempfile.tempdir = previous
    if config.type != "act" or {k: tuple(v.shape) for k, v in config.input_features.items()} != INPUTS:
        raise ValueError("Checkpoint does not match the ACT Cup Stacking inputs")
    if set(config.output_features) != {"action"} or tuple(config.output_features["action"].shape) != (8,):
        raise ValueError("Expected eight action values in the checkpoint")
    config.device = args.device
    # Strict restoration includes the entire backbone. Avoid an unnecessary
    # ImageNet download on machines that only need to check a checkpoint.
    config.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(path, config=config, local_files_only=True, strict=True)
    device = {"device": args.device}
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(path),
        preprocessor_overrides={
            "device_processor": device,
            "rename_observations_processor": {"rename_map": {}},
        },
        postprocessor_overrides={"device_processor": device},
    )
    dataset = LeRobotDataset(repo_id=args.repo_id, root=args.dataset, video_backend="pyav")
    verify_normalization(pre, post, dataset.meta.stats)
    frame = dataset[0]
    with torch.inference_mode():
        obs = pre({key: frame[key] for key in INPUTS})
        policy.reset()
        action = post(policy.select_action(obs))
        if tuple(action.shape) != (1, 8) or not torch.isfinite(action).all():
            raise RuntimeError("Reloaded ACT did not produce a finite [1, 8] action")
    return {
        "checkpoint": str(path),
        "model_sha256": sha256(path / "model.safetensors"),
        "normalization_verified": True,
        "frame_index": 0,
        "device": str(action.device),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "action_shape": list(action.shape),
        "action": action.cpu().tolist(),
        "chunk_size": config.chunk_size,
        "n_action_steps": config.n_action_steps,
        "temporal_ensemble_coeff": config.temporal_ensemble_coeff,
    }


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=str, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(argv=None) -> None:
    args = parse_args(argv)
    run = args.output_dir
    if version("lerobot") != "0.4.4":
        raise RuntimeError("This wrapper targets LeRobot 0.4.4")
    manifest = {"options": vars(args), "dataset": dataset_summary(args.dataset)}
    if args.dry_run:
        print(json.dumps(manifest, indent=2, default=str))
        return

    configure_environment(run, args.device)
    run.mkdir(parents=True, exist_ok=False)
    (run / ".cache/tmp").mkdir(parents=True)
    start = time.monotonic()
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    manifest.update(
        status="running",
        started_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join([sys.executable, sys.argv[0], *(sys.argv[1:] if argv is None else argv)]),
        python=sys.version.split()[0],
        cwd=str(Path.cwd()),
        pid=os.getpid(),
        git_commit=git.stdout.strip() or None,
        script_sha256=sha256(Path(__file__)),
        packages={p: version(p) for p in ("lerobot", "torchvision", "accelerate", "av", "datasets")},
    )
    save_json(run / "run.json", manifest)
    try:
        manifest["runtime"] = check_runtime(args.device, training=args.check_checkpoint is None)
        save_json(run / "run.json", manifest)
        print(json.dumps(manifest["runtime"]), flush=True)
        checkpoint = args.check_checkpoint or train(args)
        result = verify_checkpoint(args, checkpoint)
        if dataset_summary(args.dataset) != manifest["dataset"]:
            raise RuntimeError("Dataset metadata changed during this run")
        if args.device == "cuda":
            import torch

            manifest["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        save_json(run / "reload.json", result)
        manifest.update(status="verified", checkpoint=str(checkpoint))
        print(f"Verified local ACT checkpoint {checkpoint}", flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        manifest["elapsed_s"] = time.monotonic() - start
        save_json(run / "run.json", manifest)


if __name__ == "__main__":
    main()
