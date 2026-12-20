"""Describe the first measured closing motion in a verified ACT trace."""

import csv
import math
from itertools import groupby
from statistics import median

from scripts.cup_eval.report import rate

BANDS = ("0–10 mm", ">10–25 mm", ">25 mm", "unobserved")


def first_closing(episode, trajectory):
    """Require a sustained opening after initialization, then a measured narrowing."""
    item = {
        "episode": int(episode["episode"]),
        "step": None,
        "dx_mm": None,
        "dy_mm": None,
        "distance_mm": None,
        "band": BANDS[-1],
        "clearance": bool(episode["first_clearance_step"]),
        "hit": episode["official_status"] == "succeeded",
    }
    complete, opened, streak = True, False, 0
    count = 0
    for step, r in enumerate(trajectory):
        if (
            int(r["step"]) != step
            or int(r["episode"]) != item["episode"]
            or r["run_id"] != episode["run_id"]
        ):
            raise ValueError("Mismatched closing trace")
        count += 1
        if step < 30 or item["step"] is not None or not complete:
            continue
        if not r["finger_gap_m"]:
            complete = False
            continue
        gap = float(r["finger_gap_m"])
        if not math.isfinite(gap) or not -0.006 <= gap <= 0.086:
            raise ValueError("Invalid finger measurement")
        streak = streak + 1 if gap >= 0.075 else 0
        opened |= streak >= 6
        if opened and gap <= 0.060:
            complete = False
            if not (r["ee_x_m"] and r["ee_y_m"]):
                continue
            dx, dy = (
                1000 * (float(r[f"ee_{a}_m"]) - float(r[f"blue_{a}_m"])) for a in "xy"
            )
            distance = math.hypot(dx, dy)
            if not math.isfinite(distance):
                raise ValueError("Invalid closing position")
            item.update(
                step=step,
                dx_mm=dx,
                dy_mm=dy,
                distance_mm=distance,
                band=BANDS[0]
                if distance <= 10
                else BANDS[1]
                if distance <= 25
                else BANDS[2],
            )
    if count != int(episode["end_step"]) + 1:
        raise ValueError("Incomplete closing trace")
    return item


def summarize(episodes, path):
    source = {int(r["episode"]): r for r in episodes}
    records = []
    with path.open() as stream:
        for eid, series in groupby(
            csv.DictReader(stream), key=lambda r: int(r["episode"])
        ):
            if eid not in source:
                raise ValueError("Duplicated or unknown episode")
            records.append(first_closing(source.pop(eid), series))
    if source or not records or len(records) != len(episodes):
        raise ValueError("Closing trace coverage does not match trials")
    groups = {}
    for band in BANDS:
        group = [x for x in records if x["band"] == band]
        groups[band] = {
            key: rate(sum(r[key] for r in group), len(group))
            for key in ("clearance", "hit")
        }
    seen = [r for r in records if r["distance_mm"] is not None]
    return {
        "observed": len(seen),
        "median_mm": median(x["distance_mm"] for x in seen) if seen else None,
        "median_step": median(x["step"] for x in seen) if seen else None,
        "groups": groups,
        "episodes": records,
    }
