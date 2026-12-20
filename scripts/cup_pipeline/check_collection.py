"""Check the persisted data and report attempt outcomes including unused quota slots."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def summarize(out, root, target):
    if not (root / "meta/episodes").is_dir():
        raise ValueError("No finalized episode metadata")
    info = json.loads((root / "meta/info.json").read_text())
    outcomes = []
    accepted = 0
    with (out / "audit.jsonl").open() as f:
        for line in f:
            if not line.startswith('{"type":"result"'):
                continue
            row = json.loads(line)
            if row["episode"] != len(outcomes):
                raise ValueError("Unexpected attempt sequence")
            tag = row["reason"]
            if row["status"] == "succeeded":
                if target and not row["strict_success"]:
                    raise ValueError(
                        "Saved demonstration failed the final geometry check"
                    )
                tag = "accepted"
                accepted += 1
            elif row["status"] == "aborted":
                tag = "interrupted"
            elif tag == "state_machine_done":
                tag = "script_check_failed"
            outcomes.append(
                dict(
                    attempt=row["episode"] + 1,
                    env=row["env_id"],
                    outcome=tag,
                    first_hit=row["first_strict_step"],
                    final_hit=row["strict_success"],
                    episode=accepted - 1 if tag == "accepted" else None,
                )
            )
    totals = Counter(r["outcome"] for r in outcomes)
    print(
        f"{len(outcomes)} attempted slots, {dict(totals)}, {info['total_episodes']} persisted"
    )
    if (
        not outcomes
        or not accepted
        or totals["interrupted"]
        or accepted != info["total_episodes"]
        or (target and accepted != target)
    ):
        raise ValueError("Incomplete collection or inconsistent counts")
    with (out / "attempts.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=outcomes[0].keys())
        writer.writeheader()
        writer.writerows(outcomes)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=int)
    args = parser.parse_args()
    summarize(args.out, args.root, args.target)
