"""Produce portable aggregate tables from the same audited records as the PDF."""

import argparse
import csv
import json
from pathlib import Path

from report.paired import paired_range


def fraction(value):
    return "N/A" if value is None else round(value, 9)


def score(row):
    n, k = row["trials"], row["successes"]
    if not 0 <= k <= n or row["rate"] != (k / n if n else None):
        raise ValueError("Inconsistent score")
    if n and not 0 <= row["wilson_low"] <= k / n <= row["wilson_high"] <= 1:
        raise ValueError("Inconsistent interval")
    if not n and any(row[k] is not None for k in ("wilson_low", "wilson_high")):
        raise ValueError("Empty cells cannot have a measured interval")
    return {
        "successes": k,
        "trials": n,
        **{key: fraction(row[key]) for key in ("rate", "wilson_low", "wilson_high")},
    }


def bins(axis, records, overall):
    size = 3 if axis == "rect_light" else 4
    keys = {(r["i"], r["j"]) for r in records}
    if len(records) != size * size or keys != {
        (i, j) for i in range(size) for j in range(size)
    }:
        raise ValueError(f"Missing or duplicated {axis} cell")
    if any(sum(r[k] for r in records) != overall[k] for k in ("trials", "successes")):
        raise ValueError(f"{axis} regional totals differ from the official outcome")
    for r in sorted(records, key=lambda v: (v["j"], v["i"])):
        if r["covered"] != (r["episodes"] >= 2):
            raise ValueError(f"Wrong coverage for {axis}")
        yield {
            "axis": axis,
            "i": r["i"],
            "j": r["j"],
            "demos": r["episodes"],
            "covered": r["covered"],
            **score(r),
        }


def export(facts, output):
    datasets, groups, regions, failures, pairs = [], [], [], [], []
    findings = []
    phases = (
        "approach",
        "grasp",
        "lift",
        "transport",
        "alignment",
        "release",
        "unknown",
    )
    for key, m in facts["models"].items():
        datasets.append(
            dict(
                model=key,
                demos=m["episodes"],
                frames=m["frames"],
                blue_cells=m["covered"]["blue_cup"],
                pink_cells=m["covered"]["pink_cup"],
                pose_violations=m["pose_violations"],
                pose_warnings=m["pose_warnings"],
                light_cells=9 - m["light_violations"],
                light_violations=m["light_violations"],
                light_warnings=m["light_warnings"],
                mean_loss_last_500=m["tail_mean"],
                dataset_sha256=m["dataset_sha256"],
                model_sha256=m["weights"],
                revision=m["git"],
            )
        )
    for split in ("dev", "final"):
        for key, policy in facts["trials"].items():
            if split not in policy:
                continue
            r = policy[split]
            common = dict(
                split=split,
                seed=r["seed"],
                policy=key,
                model=policy["model"],
                actions=policy["horizon"],
            )
            overall = r["groups"]["overall"]
            for family, items in [
                ("pose", r["groups"]),
                ("light", {k: r[k] for k in ("light_in", "light_out")}),
                ("distance", r["proximity"]["groups"]),
                (
                    "first_close",
                    {k: s["hit"] for k, s in r["first_closing"]["groups"].items()},
                ),
            ]:
                for name, group in items.items():
                    groups.append(
                        {**common, "family": family, "group": name, **score(group)}
                    )
            for axis in ("blue_cup", "pink_cup", "rect_light"):
                cells = (
                    r["light_regions"]
                    if axis == "rect_light"
                    else [
                        c for c in r["regions"] if c["object"] == axis and c["in_area"]
                    ]
                )
                for b in bins(axis, cells, overall):
                    regions.append({**common, **b})
            stages = {k: r["stages"].get(k, 0) for k in phases}
            if overall["successes"] + sum(stages.values()) != overall["trials"] or set(
                r["stages"]
            ) - set(phases):
                raise ValueError("Unaccounted failure")
            if sum(row["trials"] for row in r["failure_observations"]) != sum(
                stages.values()
            ):
                raise ValueError("Missing failure observations")
            for row in r["failure_observations"]:
                findings.append(
                    {
                        **common,
                        **row,
                        "median_max_shift_mm": fraction(row["median_max_shift_mm"]),
                    }
                )
            failures.append(
                {
                    **common,
                    **score(overall),
                    **stages,
                    "sustained_clearance": r["with_clearance"],
                    "first_close_count": r["first_closing"]["observed"],
                    "median_close_mm": r["first_closing"]["median_mm"]
                    if r["first_closing"]["observed"]
                    else "N/A",
                }
            )
        for name, comparison in facts.get("pairs", {}).get(split, {}).items():
            a, b = name.split("-vs-")
            if not comparison["matched"]:
                raise ValueError("Pairing must pass before tabulation")
            for group, g in comparison["groups"].items():
                span = paired_range(g)
                share = score(g["share_gained_among_changes"])
                pairs.append(
                    dict(
                        split=split,
                        before=a,
                        after=b,
                        group=group,
                        trials=g["baseline"]["trials"],
                        before_hits=g["baseline"]["successes"],
                        after_hits=g["candidate"]["successes"],
                        both_hits=g["both_succeeded"],
                        gained=g["gained"],
                        lost=g["lost"],
                        both_failed=g["both_failed"],
                        change=fraction(g["rate_change"]),
                        bootstrap_low=fraction(span["low"]),
                        bootstrap_high=fraction(span["high"]),
                        gain_share=share["rate"],
                        gain_wilson_low=share["wilson_low"],
                        gain_wilson_high=share["wilson_high"],
                    )
                )
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (
        ("datasets", datasets),
        ("groups", groups),
        ("regions", regions),
        ("failures", failures),
        ("observations", findings),
        ("pairs", pairs),
    ):
        if not records:
            continue
        with (output / (name + ".csv")).open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        print(f"{name} · {len(records)} rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("facts", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    export(json.loads(args.facts.read_text()), args.output)
