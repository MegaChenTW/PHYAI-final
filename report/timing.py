"""Audit the paired diagnoses of the demonstration controller independently of ACT."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from scripts.cup_eval.pairing import outcomes
from scripts.cup_eval.report import rate
from scripts.cup_pipeline.collection_evidence import attempt_poses
from scripts.cup_pipeline.expert_probe import fresh, select, stratified

TIMINGS = {"0": (160, 80, 80), "15": (145, 95, 80), "late": (160, 95, 65)}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def aggregate(rows):
    n = len(rows)
    return {
        "trials": n,
        "median_xy": median(r["xy"] for r in rows),
        "median_z": median(r["z"] for r in rows),
        **{
            key: rate(sum(r[key] for r in rows), n)
            for key in ("rise", "empty", "any", "terminal")
        },
    }


def timing(root, table, read, remember, seeds=(2210, 2211, 2212)):
    runs = root / "outputs/runs"
    pools = defaultdict(list)
    cases = []
    for seed in seeds:
        fresh_set = seed != 2210
        group = "grid" if seed in (2213, 2214) else "fresh" if fresh_set else "initial"
        suffix = "" if fresh_set else "-extended"
        source = table(root / f"outputs/coord/probe-{seed}{suffix}.csv")
        if group == "grid":
            input_poses = stratified(seed)
        elif fresh_set:
            input_poses = fresh(seed)
        else:
            input_poses = select(runs / "add_random/audit.jsonl")
        batch = 16 if group == "grid" else 10
        reference = None
        schedules = ["0", "late"] if fresh_set else ["0", "15", "late"]
        check(len(source) == len(schedules) * batch, "Unexpected timing check size")
        for profile in schedules:
            key = f"probe_{seed}_{profile}"
            run = runs / key
            trace = root / "outputs/diagnostics" / key
            check(
                read(run / "starts.json") == list(input_poses.values()),
                "Proposal positions changed",
            )
            head, resets, _, results = attempt_poses(run / "audit.jsonl")
            remember(run / "audit.jsonl")
            remember(run / "command.sh")
            a, b, c = TIMINGS[profile]
            expected = [a, b, 20, 100, 120, 40, c]
            check(
                f"[expert diagnostic] phase durations {expected}"
                in (run / "console.log").read_text()
                and head["seed"] == seed
                and len(resets) == batch,
                "Wrong demonstration schedule or seed",
            )
            remember(run / "console.log")
            starts = [
                (resets[i]["blue_xyz"], resets[i]["pink_xyz"]) for i in range(batch)
            ]
            if reference is None:
                reference = starts
            check(reference == starts, "Unmatched initial positions")
            stats = read(trace / "summary.json")
            check(
                not stats["issues"] and not stats["evidence_errors"], "Faulty capture"
            )
            by_attempt = {
                int(r["source_attempt"]): r for r in source if r["experiment"] == key
            }
            traces = {int(r["episode"]): r for r in table(trace / "episodes.csv")}
            with (run / "audit.jsonl").open() as f:
                grips = {
                    r["episode"]: r
                    for r in map(json.loads, f)
                    if r["type"] == "step" and r["step"] == a + b
                }
            for i, attempt in enumerate(input_poses):
                r, event, motion = by_attempt[attempt], grips[i], traces[i]
                check(
                    int(r["last_open_step"]) == a + b
                    and event["phase"] == 1
                    and results[i]["step"] == 600
                    and motion["video_frames"] == "121",
                    "Inconsistent trajectory duration or timing",
                )
                x, y, z = [
                    1000 * (e - p)
                    for e, p in zip(event["ee_xyz"], event["blue_xyz"], strict=True)
                ]
                check(
                    abs(float(r["ee_xy_before_close_mm"]) - (x * x + y * y) ** 0.5)
                    < 1e-5
                    and abs(float(r["ee_z_before_close_mm"]) - z) < 1e-5,
                    "Inconsistent hand offset",
                )
                won = results[i]["strict_success"]
                check(
                    won
                    == (r["terminal_hit"] == "True")
                    == (motion["strict_final"] == "True"),
                    "Inconsistent final geometry",
                )
                item = dict(
                    seed=seed,
                    episode=i,
                    source_attempt=attempt,
                    xy=float(r["ee_xy_before_close_mm"]),
                    z=z,
                    any=results[i]["first_strict_step"] is not None,
                    terminal=won,
                    rise=float(motion["peak_rise_m"]) >= 0.08,
                    empty=float(motion["min_finger_gap_m"]) <= 0.01,
                )
                if fresh_set:
                    item["clip"] = str(
                        (run / "clips" / head["run_id"] / motion["video"]).relative_to(
                            root
                        )
                    )
                pools[group + "_" + profile].append(item)
    differences = {}
    for group in ("initial", "fresh", "grid"):
        if group + "_0" not in pools:
            continue
        pairs = list(zip(pools[group + "_0"], pools[group + "_late"], strict=True))
        differences[group] = outcomes(
            [(x["terminal"], y["terminal"]) for x, y in pairs]
        )
        if group == "fresh":
            cases = pairs
    output = {
        "groups": {k: aggregate(v) for k, v in pools.items()},
        "pairs": differences,
    }
    if cases:
        chosen = next(
            ((x, y) for x, y in cases if y["terminal"] and not x["terminal"]), cases[0]
        )
        for row in chosen:
            row["clip_sha256"] = remember(root / Path(row["clip"]))
        output["example"] = list(chosen)
    return output
