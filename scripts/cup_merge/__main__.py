"""Assemble or check local Cup Stacking LeRobot v3 datasets without Hub or GPU access."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.cup_merge", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("merge", help="Create a new E1 + addition dataset in source order")
    build.add_argument("--e1", required=True, type=Path, help="Frozen 50-episode baseline")
    build.add_argument("--addition", required=True, type=Path, help="One distinct, complete addition")
    build.add_argument("--expected-addition", type=int, help="Require this many added episodes")
    build.add_argument("--output", required=True, type=Path, help="New local dataset root")
    audit = commands.add_parser("check", help="Read-only checks on an existing dataset of any size")
    audit.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args(argv)

    # These switches must be set before importing Hugging Face libraries and torch.
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from .merge import check, merge

    try:
        if args.command == "merge":
            result = merge(args.e1, args.addition, args.output, args.expected_addition)
        else:
            result = check(args.dataset)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"ERROR  {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
