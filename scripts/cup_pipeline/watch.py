"""Start a fresh single-environment camera session using a verified ACT or the course script."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def resolve_policy(root, requested, design):
    sealed = design.is_file()
    if not sealed and requested is None:
        raise ValueError(
            "Selection is pending. Use --policy with a completed model for a development preview."
        )
    spec = read(design if sealed else root / "report/study.json")
    policy = requested if requested is not None else spec["selected"]
    if policy not in spec["trials"] or not re.fullmatch(r"e[1-9]", policy):
        raise ValueError("Unknown ACT configuration")
    item = spec["trials"][policy]
    model, horizon = item["model"], item["horizon"]
    if not re.fullmatch(r"e[1-9]", model) or horizon not in (100, 25):
        raise ValueError("Invalid model or action interval")
    train = root / "outputs/train" / model
    run, check = read(train / "run.json"), read(train / "reload.json")
    if (
        run["status"] != "verified"
        or run["options"]["steps"] != 20000
        or not check["normalization_verified"]
        or check["chunk_size"] != 100
        or check["action_shape"] != [1, 8]
        or check["temporal_ensemble_coeff"] is not None
    ):
        raise ValueError("Choose a completed, verified study checkpoint")
    checkpoint = train / "lerobot/checkpoints/020000/pretrained_model"
    with (checkpoint / "model.safetensors").open("rb") as file:
        weights = hashlib.file_digest(file, "sha256").hexdigest()
    if weights != check["model_sha256"] or (
        sealed and weights != spec["weights"][model]
    ):
        raise ValueError("Checkpoint differs from the verified study weights")
    return policy, checkpoint, horizon


def command(root, controller, requested, episodes, record, design):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    mode = "record" if record else "live"
    if controller == "scripted":
        if requested:
            raise ValueError("--policy applies only to ACT")
        label, seed, args = "scripted", 73, ["demo"]
    elif controller == "act":
        label, path, horizon = resolve_policy(root, requested, design)
        seed, args = 4107, ["act", str(path), str(horizon)]
    else:
        raise ValueError("Choose scripted or act")
    if episodes <= 0:
        raise ValueError("The episode count must be positive")
    return [
        "bash",
        "scripts/cup_pipeline/sim.sh",
        mode,
        f"watch_{label}_{stamp}",
        str(seed),
        str(episodes),
        "1",
        *args,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller", choices=("scripted", "act"))
    parser.add_argument(
        "--policy",
        help="Specific study configuration. ACT defaults to the development selection.",
    )
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument(
        "--record",
        action="store_true",
        help="Save the synchronized videos as well as showing them live.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the model and print the simulator command without launching it.",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    design = Path(os.environ.get("CUP_DESIGN", "report/design.json"))
    try:
        cmd = command(
            ROOT, args.controller, args.policy, args.episodes, args.record, design
        )
    except (OSError, ValueError, KeyError) as err:
        parser.error(str(err))
    print(
        "Viewer at http://127.0.0.1:8765/ through the lab tunnel. Demonstration only.",
        flush=True,
    )
    print(shlex.join(cmd), flush=True)
    if not args.check:
        os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
