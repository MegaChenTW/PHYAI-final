"""Independent V-AUG store so the primary VB-POSE analysis never changes."""

import argparse
import json
import shutil
from pathlib import Path

from scripts.cup_eval.__main__ import ROOT, official


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--log", type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    spec = out / "image_augmentation.ttl"
    shutil.copyfile(ROOT / "my_specs" / spec.name, spec)
    manifest = {"commands": []}
    try:
        official(
            out,
            manifest,
            "ingest",
            "--dataset",
            args.dataset.resolve(),
            "--task",
            "HCIS-CupStacking-SingleArm-v0",
            "--stores",
            out,
            "--name",
            "store",
        )
        opts = ["--store", out / "store", "--spec", spec]
        result = official(out, manifest, "verify", *opts)
        check = result["checks"][0]
        print("Light coverage violations", len(check["violations"]))
        if args.log:
            shutil.copyfile(args.log, out / "rollout.jsonl")
            official(
                out, manifest, "compare", *opts, "--rollout-log", out / "rollout.jsonl"
            )
        manifest["status"] = "completed"
    finally:
        (out / "commands.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
