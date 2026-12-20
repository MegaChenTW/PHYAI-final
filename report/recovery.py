"""Verify the matched training additions and compare their demonstration outcomes."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from report.acquisition import light_draws
from scripts.cup_eval.pairing import outcomes
from scripts.cup_pipeline.collection_evidence import attempt_poses, replay_positions


def verify_schedule(journal, seed, size, delay):
    """Require an explicit duration and independent light reading for every attempt."""
    if size % 4 or len(journal) != size // 4 or delay not in (0, 15):
        raise ValueError("Incomplete recovery batches or invalid delay")
    observed = []
    for i, batch in enumerate(journal):
        added = delay if i % 3 == 0 else 0
        expected = [160, 80 + added, 20, 100, 120, 40, 80 - added]
        if (
            batch["batch"] != i
            or batch["durations"] != expected
            or len(batch["lights"]) != 4
        ):
            raise ValueError(f"Wrong controller schedule in batch {i}")
        observed.extend(batch["lights"])
    expected_lights = np.array(
        list(light_draws(seed, size, wide=True)), dtype=np.float32
    )
    if not np.array_equal(np.asarray(observed), expected_lights):
        raise ValueError("Recovery lighting differs from the proposed sequence")
    return observed


def verify_arm(run: Path, reference: Path, delay, *, seed=1107, target=50, limit=288):
    if reference.read_bytes() != (run / "reference.csv").read_bytes():
        raise ValueError("Recovery grid differs from its development reference")
    audit = run / "audit.jsonl"
    head, reset, first, results = attempt_poses(audit)
    n = len(reset)
    if (head["num_envs"], head["seed"]) != (4, seed) or n > limit:
        raise ValueError("Wrong matched collection budget or seed")
    replay_positions(head, reset, first, results, reference, recovery=True)
    journal = [
        json.loads(line) for line in (run / "recovery.jsonl").read_text().splitlines()
    ]
    lights = verify_schedule(journal, seed, n, delay)
    steps = [0] * n
    with audit.open() as src:
        for event in map(json.loads, src):
            if event["type"] != "step":
                continue
            i = event["episode"]
            expected = journal[i // 4]["durations"]
            steps[i] += 1
            t = steps[i]
            # Compare all seven phases, including the shorter retreat in delayed batches.
            current = 0
            for phase, length in enumerate(expected):
                current += length
                if t <= current:
                    break
            if event["step"] != t or t > current or event["phase"] != phase:
                raise ValueError(
                    f"Unexpected controller phase in episode {i}, step {t}"
                )
    rows = []
    kept = 0
    for i in range(n):
        end = results[i]
        if end["step"] != steps[i] or steps[i] != 600:
            raise ValueError(f"Truncated matched attempt {i}")
        dx, dy, dz = end["delta_xyz"]
        final = abs(dx) <= 0.02 and abs(dy) <= 0.02 and 0.08 <= dz <= 0.10
        if final != end["strict_success"]:
            raise ValueError("Logged terminal geometry is inconsistent")
        accepted = end["status"] == "succeeded"
        # The expert's pass check and the public pose bounds are both required.
        eligible = final and end["reason"] in ("state_machine_done", "quota_complete")
        if accepted != (eligible and kept < target) or kept >= target and i % 4 == 0:
            raise ValueError("A demonstration was skipped or retained out of order")
        kept += int(accepted)
        rows.append(
            {
                "start": [reset[i]["blue_xyz"], reset[i]["pink_xyz"], lights[i]],
                "gap": (i // 4) % 3 == 0,
                "terminal": final,
                "accepted": accepted,
            }
        )
    if kept != target:
        raise ValueError("Training quota not reached")
    return rows


def compare(left, right):
    """Keep full quotas for learning and use aligned complete rounds for diagnostics."""
    n = min(len(left), len(right))
    if not n or len(left) % 4 or len(right) % 4:
        raise ValueError("Require matched full rounds")
    pairs = list(zip(left[:n], right[:n], strict=True))
    if any(a["start"] != b["start"] or a["gap"] != b["gap"] for a, b in pairs):
        raise ValueError("Mismatched positions, lights or blue-gap assignments")
    summary = {"common": n, "extra": [len(left) - n, len(right) - n]}
    for group, gap in (("overall", None), ("blue_gap", True), ("other", False)):
        eligible = [(a, b) for a, b in pairs if gap is None or a["gap"] == gap]
        summary[group] = outcomes([(a["terminal"], b["terminal"]) for a, b in eligible])
        summary[group]["both_accepted"] = sum(
            a["accepted"] and b["accepted"] for a, b in eligible
        )
    for condition, arm in (("standard", left), ("delayed", right)):
        summary[condition] = dict(
            Counter("blue_gap" if r["gap"] else "other" for r in arm if r["accepted"])
        )
    return summary


def audit_recovery(root, collections, remember):
    reference = root / "outputs/study/e5/dev/regions.csv"
    digest = remember(reference)
    arms = []
    for key, delay in (("standard", 0), ("delayed", 15)):
        run = root / "outputs/runs" / collections[key]["id"]
        for name in ("reference.csv", "recovery.jsonl", "audit.jsonl"):
            remember(run / name)
        arms.append(verify_arm(run, reference, delay))
    return {"reference_sha256": digest, **compare(*arms)}


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("delay", type=int, choices=(0, 15))
    parser.add_argument("--seed", type=int, default=1107)
    parser.add_argument("--target", type=int, default=50)
    parser.add_argument("--limit", type=int, default=288)
    args = parser.parse_args()
    rows = verify_arm(
        args.run,
        args.reference,
        args.delay,
        seed=args.seed,
        target=args.target,
        limit=args.limit,
    )
    print(
        f"Verified {len(rows)} starts, light draws and controller traces. "
        f"Terminal hits {sum(r['terminal'] for r in rows)}. "
        f"Accepted {sum(r['accepted'] for r in rows)}."
    )


if __name__ == "__main__":
    main()
