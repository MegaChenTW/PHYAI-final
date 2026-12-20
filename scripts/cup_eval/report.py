"""Aggregate official store JSON without reclassifying any rollout."""

from __future__ import annotations

import csv
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

from data_verification.grid import cell_edge, dec

Z = NormalDist().inv_cdf(0.975)
CUPS = ("blue_cup", "pink_cup")


def rate(successes: int, trials: int) -> dict:
    """Two-sided 95% Wilson score interval without continuity correction."""
    if not 0 <= successes <= trials:
        raise ValueError(f"Invalid success count {successes}/{trials}")
    p = low = high = None
    if trials:
        p = successes / trials
        centre = successes + Z**2 / 2
        margin = Z * sqrt(successes * (1 - p) + Z**2 / 4)
        low = (centre - margin) / (trials + Z**2) if successes else 0.0
        high = (centre + margin) / (trials + Z**2) if successes < trials else 1.0
    return dict(successes=successes, trials=trials, rate=p, wilson_low=low, wilson_high=high)


def display(r: dict) -> str:
    if not r["trials"]:
        return "0/0 · N/A"
    return f"{r['successes']}/{r['trials']} · {r['rate']:.1%} [{r['wilson_low']:.1%}, {r['wilson_high']:.1%}]"


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def coverage(check: dict) -> dict:
    """Index all required cells, including those with zero demonstrations."""
    (axis,) = check["axes"]
    if axis["axis"] != "object_pose" or sorted(t["object_name"] for t in axis["coverage"]) != list(CUPS):
        raise ValueError("The verification must cover both cups on the Object Poses axis")
    cells = {}
    for obj in axis["coverage"]:
        name, minimum = obj["object_name"], obj["min_episodes_per_cell"]
        if minimum != 2 or [len(row) for row in obj["counts"]] != [4] * 4:
            raise ValueError(f"Expected a 4 x 4 grid with 2 episodes per cell for {name}")
        x, y = [
            [float(cell_edge(dec(lo), dec(hi), 4, k)) for k in range(5)]
            for lo, hi in (obj["x_range"], obj["y_range"])
        ]
        for j, row in enumerate(obj["counts"]):
            for i, count in enumerate(row):
                cells[name, i, j] = dict(
                    object=name,
                    i=i,
                    j=j,
                    x_min=x[i],
                    x_max=x[i + 1],
                    y_min=y[j],
                    y_max=y[j + 1],
                    in_area=True,
                    episodes=count,
                    minimum=minimum,
                    needed=max(0, minimum - count),
                    covered=count >= minimum,
                )
    gaps = sum(not cell["covered"] for cell in cells.values())
    if gaps != len(check["violations"]) or any(
        v["verifier"] != "object_pose" or not all("/cell/" in node for node in v["focus_nodes"])
        for v in check["violations"]
    ):
        raise ValueError("Unexpected verification violation. Inspect verify.json before comparing.")
    return cells


def groups(comparisons: list[dict]) -> dict:
    """Pool counts across independent seeds. In distribution requires both cups."""
    n = sum(c["runs"] for c in comparisons)
    s = sum(c["successes"] for c in comparisons)
    inside = sum(c["runs_in_distribution"] for c in comparisons)
    hits = sum(c["successes_in_distribution"] for c in comparisons)
    result = {"overall": rate(s, n), "in": rate(hits, inside), "out": rate(s - hits, n - inside)}
    for name in CUPS:
        objects = [o for c in comparisons for o in c["axes"][0]["objects"] if o["object_name"] == name]
        inside = sum(o["runs_covered"] for o in objects)
        hits = sum(o["successes_covered"] for o in objects)
        result[name + "_in"] = rate(hits, inside)
        result[name + "_out"] = rate(s - hits, n - inside)
    return result


def add_outcomes(cells: dict, comparisons: list[dict]) -> None:
    for row in cells.values():
        row.update(rate(0, 0))
    for comparison in comparisons:
        for obj in comparison["axes"][0]["objects"]:
            name = obj["object_name"]
            for c in [c for grid_row in obj["cells"] for c in grid_row] + obj["outside"]:
                key = (name, c["i"], c["j"])
                if not c["inside"]:
                    # Outside is uncovered. The spec never counted training episodes here.
                    cells.setdefault(
                        key,
                        dict(
                            object=name,
                            i=c["i"],
                            j=c["j"],
                            x_min=c["x_range"][0],
                            x_max=c["x_range"][1],
                            y_min=c["y_range"][0],
                            y_max=c["y_range"][1],
                            in_area=False,
                            episodes=None,
                            minimum=None,
                            needed=None,
                            covered=False,
                            **rate(0, 0),
                        ),
                    )
                row = cells[key]
                if c["inside"] and (c["episodes"], c["min_episodes"]) != (row["episodes"], row["minimum"]):
                    raise ValueError(f"Verification and comparison coverage disagree at {key}")
                row.update(rate(row["successes"] + c["successes"], row["trials"] + c["runs"]))
    for name in CUPS:
        rows = [r for r in cells.values() if r["object"] == name]
        for key, field in (("successes", "successes"), ("trials", "runs")):
            if sum(r[key] for r in rows) != sum(c[field] for c in comparisons):
                raise ValueError(f"{name} region counts disagree with official {field}")


def write_report(out: Path, check: dict, comparisons: list[dict], notes: list[str]) -> dict:
    cells = coverage(check)
    result = dict(
        episodes=check["num_episodes"],
        spec_met=check["passed"],
        notes=notes,
        violations=len(check["violations"]),
        warnings=len(check["warnings"]),
        coverage={},
    )
    verdict = "met" if check["passed"] else "unmet"
    lines = [
        f"# Cup Stacking · {out.name}",
        "",
        f"Object Poses requirement **{verdict}** across {result['episodes']} demonstrations.",
        f"Violations {result['violations']} · warnings {result['warnings']}",
        "",
    ]
    for name in CUPS:
        rows = [c for c in cells.values() if c["object"] == name]
        count = sum(c["covered"] for c in rows)
        outside = result["episodes"] - sum(c["episodes"] for c in rows)
        result["coverage"][name] = dict(covered=count, total=len(rows), outside_episodes=outside)
        lines.append(
            f"- {name} met the minimum in {count}/{len(rows)} cells. "
            f"It started outside the area in {outside} of {result['episodes']} demonstrations."
        )
    lines += ["", *[f"**Note** — {note}\n" for note in notes]]
    if comparisons:
        add_outcomes(cells, comparisons)
        result["aborted"] = sum(c["aborted"] for c in comparisons)
        result["groups"] = groups(comparisons)
        result["by_seed"] = {c["seed"]: groups([c]) for c in comparisons}
        lines += [
            "## Rollout success",
            "",
            f"Seeds {', '.join(str(c['seed']) for c in comparisons)}. "
            f"Excluded {result['aborted']} aborted episodes. Rates include 95% Wilson intervals.",
            "A trial is in coverage when both cups start in covered cells. "
            "Cup-specific groups check just the named cup.",
            "",
            "| Group | Successes/trials · rate [95% CI] |",
            "| --- | --- |",
            *[f"| {k} | {display(v)} |" for k, v in result["groups"].items()],
            "",
        ]
    result["regions"] = sorted(cells.values(), key=lambda r: (r["object"], r["j"], r["i"]))
    lines += [
        "## Regions",
        "",
        "Indices start at zero. Bounds are in metres. Each finished trial contributes once per cup. "
        "An outside cell has no training count under this spec.",
        "",
        "| Cup | (i, j) | x | y | Demos | Needed | Successes/trials · rate [95% CI] |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for r in result["regions"]:
        lines.append(
            f"| {r['object']} | ({r['i']}, {r['j']}) | {r['x_min']:.2f} to {r['x_max']:.2f} | "
            f"{r['y_min']:.2f} to {r['y_max']:.2f} | {r['episodes'] if r['in_area'] else 'outside'} | "
            f"{r['needed'] if r['in_area'] else 'N/A'} | {display(r) if comparisons else 'N/A'} |"
        )
    save_json(out / "summary.json", result)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    with (out / "regions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result["regions"][0].keys())
        writer.writeheader()
        for row in result["regions"]:
            writer.writerow({k: v if v is not None else "N/A" for k, v in row.items()})
    return result
