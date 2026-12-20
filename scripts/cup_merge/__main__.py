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
    build = commands.add_parser("merge", help="Append to a frozen dataset in source order")
    source = build.add_mutually_exclusive_group(required=True)
    source.add_argument("--e1", type=Path, help="Frozen 50-episode E1 dataset")
    source.add_argument("--baseline", type=Path, help="Frozen dataset of a specified size")
    build.add_argument("--expected-baseline", type=int, help="Positive episode count required with --baseline")
    build.add_argument("--addition", required=True, type=Path, help="One distinct, complete addition")
    build.add_argument("--expected-addition", type=int, help="Require this many added episodes")
    build.add_argument("--output", required=True, type=Path, help="New local dataset root")
    audit = commands.add_parser("check", help="Read-only checks on an existing dataset of any size")
    audit.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "merge":
        if args.baseline is not None:
            if args.expected_baseline is None or args.expected_baseline <= 0:
                build.error("--baseline requires a positive --expected-baseline")
        elif args.expected_baseline is not None:
            build.error("--expected-baseline is only valid with --baseline")

    # These switches must be set before importing Hugging Face libraries and torch.
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from .merge import check, merge, merge_baseline

    try:
        if args.command == "check":
            result = check(args.dataset)
        elif args.e1 is not None:
            result = merge(args.e1, args.addition, args.output, args.expected_addition)
        else:
            result = merge_baseline(
                args.baseline,
                args.addition,
                args.output,
                expected_baseline=args.expected_baseline,
                expected_addition=args.expected_addition,
            )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"ERROR  {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
