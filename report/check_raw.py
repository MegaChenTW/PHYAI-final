"""Cross-check the frozen cup study without the grading, store or trace libraries."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/runs"
STUDY = ROOT / "outputs/study"
NAMES = ("blue_cup", "pink_cup")
FIELDS = ("object_position.blue_cup", "object_position.pink_cup", "lighting.rect_light")
# Lower and upper bounds and the number of cells along each axis.
GRIDS = (
    ((8.8, 9, 4), (6.38, 6.58, 4)),
    ((9, 9.2, 4), (6.38, 6.58, 4)),
    ((2500, 8000, 3), (3000, 6500, 3)),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(value, lo, hi, bins):
    # Exact arithmetic on the printed coordinates. Exclude out-of-bounds poses.
    v, a, b = (Fraction(str(x)) for x in (value, lo, hi))
    if not a <= v <= b:
        return None
    return min((v - a) * bins // (b - a), bins - 1)


def cells(points):
    result = []
    for pos, axes in zip(points, GRIDS, strict=True):
        xy = tuple(index(x, *axis) for x, axis in zip(pos[:2], axes, strict=True))
        result.append(xy if None not in xy else None)
    return result


def factors(row):
    f = row["factors"]
    return [
        *(f["object_position"][name] for name in NAMES),
        f["lighting"]["rect_light"],
    ]


def position(points):
    return tuple(points[0][:2] + points[1][:2])


def starts(collections):
    """Include every accepted two-cup XY pair both at reset and when recording began."""
    seen = {"first": set(), "reset": set()}
    for source in collections.values():
        with (RUNS / source / "starts.csv").open() as f:
            for r in csv.DictReader(f):
                for tag, known in seen.items():
                    known.add(
                        tuple(float(r[f"{k}_{tag}_{a}"]) for k in NAMES for a in "xy")
                    )
    return seen


def training(model, known):
    source = ROOT / "datasets/local" / ("cup_" + model) / "data"
    data = pq.read_table(
        source, columns=[*FIELDS, "episode_index"], filters=[("frame_index", "=", 0)]
    ).to_pylist()
    require(
        sorted(r["episode_index"] for r in data) == list(range(len(data))),
        f"Invalid episode IDs in {model}",
    )
    require(
        len(data) == dict(e1=50, e2=100, e3=100, e5=100, e7=150, e8=150)[model],
        f"Wrong size for {model}",
    )
    points = [[row[key] for key in FIELDS] for row in data]
    require(
        all(position(p) in known for p in points), f"Unknown demonstration in {model}"
    )
    counts = [Counter(a) for a in zip(*map(cells, points), strict=True)]
    v = STUDY / model
    regions = json.loads((v / "verify/summary.json").read_text())["regions"]
    for j, name in enumerate(NAMES):
        grid = [r for r in regions if r["object"] == name and r["in_area"]]
        require(
            len({(r["i"], r["j"]) for r in grid}) == len(grid) == 16,
            f"Missing {name} region in {model}",
        )
        for r in grid:
            n = counts[j][r["i"], r["j"]]
            require(
                n == r["episodes"] and (n >= 2) == r["covered"],
                f"Wrong {name} bin in {model}",
            )
    recorded = json.loads((v / "lighting/verify.json").read_text())["checks"][0][
        "axes"
    ][0]["coverage"][0]["counts"]
    require(
        recorded == [[counts[2][i, j] for i in range(3)] for j in range(3)],
        f"Wrong lighting bins in {model}",
    )
    return counts


def rollout(key, split, design):
    path = RUNS / (key + "_" + split) / "rollout.jsonl"
    if split == "dev":
        require(
            hashlib.sha256(path.read_bytes()).hexdigest()
            == design["development_logs"][key],
            f"Changed {path}",
        )
    with path.open() as f:
        h = json.loads(next(f))
        rows = list(map(json.loads, f))
    seed, n = (4107, 32) if split == "dev" else (95173, 100)
    require(
        (h["seed"], h["num_envs"], h["episode_length_s"]) == (seed, 8, 20),
        f"Wrong settings in {path}",
    )
    require(
        h["eval_sha256"]
        == hashlib.sha256(
            (ROOT / "eval/cup_stacking_eval.py").read_bytes()
        ).hexdigest(),
        f"Unexpected evaluator in {path}",
    )
    require(
        len(rows) == len({position(factors(q)) for q in rows}) == n,
        f"Repeated or missing start in {path}",
    )
    for i, row in enumerate(rows):
        require(
            row["episode"] == i and row["status"] in {"succeeded", "failed"},
            f"Invalid episode {i} in {path}",
        )
    return rows


def verify_steps(path, rows):
    """Recover the first hit directly from every synchronous step, before automatic reset."""
    seen, last, hit, ended = set(), {}, {}, set()
    coordinates = {}
    with path.open() as f:
        header = json.loads(next(f))
        require(
            header["num_envs"] == 8
            and header["step_dt"] == 1 / 60
            and header["video_stride"] == 5
            and header["video_fps"] == 12,
            f"Wrong timing in {path}",
        )
        for x in map(json.loads, f):
            i, step = x["episode"], x["step"]
            loc = f"{path.parent.name}, episode {i}, step {step}"
            require(
                0 <= i < len(rows) and x["env_id"] == i % 8 and i not in ended,
                f"Invalid slot at {loc}",
            )
            require(
                0 <= step <= 1200 and abs(x["sim_time_s"] - step / 60) < 1e-9,
                f"Wrong time at {loc}",
            )
            a, b, delta = x["blue_xyz"], x["pink_xyz"], x["delta_xyz"]
            # Local cup coordinates are rounded after subtraction of the environment origin.
            require(
                len(delta) == 3
                and all(
                    abs(u - v - d) < 2e-6 for u, v, d in zip(a, b, delta, strict=True)
                ),
                f"Wrong displacement at {loc}",
            )
            ok = max(abs(delta[0]), abs(delta[1])) <= 0.02 and 0.08 <= delta[2] <= 0.10
            require(ok == x["strict_success"], f"Geometry mismatch at {loc}")
            if x["type"] == "reset":
                require(
                    step == 0
                    and not ok
                    and i not in seen
                    and [a, b] == factors(rows[i])[:2],
                    f"Wrong reset at {loc}",
                )
                seen.add(i)
            elif x["type"] == "step":
                require(
                    i in seen and i not in hit and step == last.get(i, 0) + 1,
                    f"Broken step sequence at {loc}",
                )
                last[i] = step
                coordinates[i] = (a, b, delta)
                if ok:
                    hit[i] = step
            else:
                require(
                    x["type"] == "result"
                    and step == last.get(i)
                    and coordinates[i] == (a, b, delta),
                    f"Invalid terminal step at {loc}",
                )
                require(
                    x["first_strict_step"] == hit.get(i)
                    and x["frames"] == (step + 4) // 5,
                    f"Inconsistent trace length at {loc}",
                )
                if ok:
                    require(
                        hit.get(i) == step and x["reason"] == "terminated",
                        f"Late termination at {loc}",
                    )
                else:
                    require(
                        step == 1200 and i not in hit and x["reason"] == "time_out",
                        f"Invalid timeout at {loc}",
                    )
                require(
                    x["status"]
                    == rows[i]["status"]
                    == ("succeeded" if ok else "failed"),
                    f"Wrong score at {loc}",
                )
                ended.add(i)
    require(len(ended) == len(rows), f"Missing result in {path}")
    return sum(last.values())


def check(key, split, design, reference, counts):
    rows = rollout(key, split, design)
    mask = [set(), set(), set()]
    wins = set()
    for i, (q, r) in enumerate(zip(rows, reference, strict=True)):
        require(
            q["instruction"] == r["instruction"] and q["factors"] == r["factors"],
            f"{key} unmatched at {i}",
        )
        if q["status"] == "succeeded":
            wins.add(i)
        for j, cell in enumerate(cells(factors(q))):
            if cell is not None and counts[j][cell] >= 2:
                mask[j].add(i)
    ids = set(range(len(rows)))
    inside = mask[0] & mask[1]
    expected = {
        "overall": ids,
        "in": inside,
        "blue_cup_in": mask[0],
        "pink_cup_in": mask[1],
    }
    expected.update(
        {k[:-2] + "out": ids - v for k, v in expected.items() if k.endswith("in")}
    )
    stats = json.loads((STUDY / key / split / "summary.json").read_text())["groups"]
    require(expected.keys() == stats.keys(), f"Missing group in {key}")
    for name, members in expected.items():
        require(
            (len(members), len(members & wins))
            == (stats[name]["trials"], stats[name]["successes"]),
            f"Wrong {name} group in {key}",
        )
    for suffix, members in [("", inside), ("_lighting", mask[2])]:
        c = json.loads((STUDY / key / (split + suffix) / "compare.json").read_text())[
            "comparisons"
        ][0]
        require(
            set(c["inside_runs"]) == members
            and c["successes_in_distribution"] == len(members & wins),
            f"Wrong {suffix or 'pose'} membership in {key}",
        )
    total = verify_steps(RUNS / (key + "_" + split) / "audit.jsonl", rows)
    return dict(
        policy=key,
        split=split,
        steps=total,
        hits=len(wins),
        trials=len(rows),
        pose_inside=len(inside),
        light_inside=len(mask[2]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "final"))
    parser.add_argument("ids", nargs="*")
    args = parser.parse_args()
    design = json.loads(
        Path(os.environ.get("CUP_DESIGN", ROOT / "report/design.json")).read_text()
    )
    keys = args.ids or list(design["trials"])
    require(
        len(keys) == len(set(keys)) and set(keys) <= design["trials"].keys(),
        "Unknown or duplicate experiment",
    )
    sources = starts(design["collections"])
    other = (
        {position(factors(q)) for q in rollout("e1", "dev", design)}
        if args.split == "final"
        else set()
    )
    ref = rollout("e1", args.split, design)
    ref_xy = {position(factors(q)) for q in ref}
    require(
        ref_xy.isdisjoint(sources["first"] | sources["reset"] | other),
        "Exact XY pair reused across splits or from training",
    )
    counts = {}
    for key in keys:
        model = design["trials"][key]["model"]
        if model not in counts:
            counts[model] = training(model, sources["first"])
        print(
            json.dumps(check(key, args.split, design, ref, counts[model])), flush=True
        )


if __name__ == "__main__":
    main()
