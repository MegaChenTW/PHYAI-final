"""Check reset conditions before comparing outcomes across two experiments."""

from __future__ import annotations

from pathlib import Path

from data_verification.rollout_log import RolloutLog

from .report import CUPS, display, rate, save_json


def differences(left: RolloutLog, right: RolloutLog) -> list[str]:
    """Check logged values directly. Matching seed numbers alone are insufficient."""
    issues = []
    for field in ("seed", "task", "eval_sha256", "num_envs", "episode_length_s", "robot_base", "fixed_objects"):
        if field not in left.header or field not in right.header or left.header[field] != right.header[field]:
            issues.append(f"Missing or different header field {field}")
    for log in (left, right):
        base = log.header.get("robot_base")
        if not isinstance(base, dict) or not all(base.get(k) for k in ("pos", "rot")):
            issues.append(f"Missing robot base pose in {log.path}")
        if {r.index for r in log.runs} != set(range(len(log.runs))):
            issues.append(f"Episode indices are not contiguous from zero in {log.path}")
    a, b = ({r.index: r for r in log.runs} for log in (left, right))
    for index in sorted(a.keys() | b.keys()):
        if index not in a or index not in b:
            issues.append(f"Episode {index} missing from {'baseline' if index not in a else 'candidate'}")
            continue
        x, y = a[index], b[index]
        if not x.finished or not y.finished:
            issues.append(f"Episode {index} aborted")
            continue
        for name in CUPS:
            if name not in x.object_positions or x.object_positions.get(name) != y.object_positions.get(name):
                issues.append(f"Episode {index} missing or different {name} xyz")
        if "rect_light" not in x.lighting or x.lighting != y.lighting:
            issues.append(f"Episode {index} missing or different lighting")
        if not x.instruction or x.instruction != y.instruction:
            issues.append(f"Episode {index} missing or different instruction")
    return issues


def outcomes(pairs: list[tuple[bool, bool]]) -> dict:
    n = len(pairs)
    before = sum(a for a, _ in pairs)
    after = sum(b for _, b in pairs)
    gained = sum(not a and b for a, b in pairs)
    lost = sum(a and not b for a, b in pairs)
    return dict(
        baseline=rate(before, n),
        candidate=rate(after, n),
        gained=gained,
        lost=lost,
        share_gained_among_changes=rate(gained, gained + lost),
        both_succeeded=sum(a and b for a, b in pairs),
        both_failed=sum(not a and not b for a, b in pairs),
        rate_change=(after - before) / n if n else None,
    )


# A comparison maps each seed to its archived log and the official in-distribution indices.
Experiment = dict[int, tuple[RolloutLog, set[int]]]


def pair(
    out: Path,
    baseline: Experiment,
    candidate: Experiment,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
) -> bool:
    problems = []
    for seed in sorted(baseline.keys() | candidate.keys()):
        if seed not in baseline or seed not in candidate:
            problems.append(f"Seed {seed} missing from {'baseline' if seed not in baseline else 'candidate'}")
            continue
        problems.extend(f"Seed {seed} — {s}" for s in differences(baseline[seed][0], candidate[seed][0]))
    result = {
        "baseline": baseline_name,
        "candidate": candidate_name,
        "matched": not problems,
        "seeds": sorted(baseline),
        "issues": problems,
    }
    lines = [f"# Paired Cup Stacking trials · {baseline_name} vs {candidate_name}", ""]
    if problems:
        lines += ["**Pairing failed.** No paired effects were calculated.", "", *[f"- {s}" for s in problems]]
    else:
        inside, outside = [], []
        by_coverage = {(True, True): [], (False, True): [], (True, False): [], (False, False): []}
        newly_covered = no_longer_covered = 0
        for seed, (log, old_in) in baseline.items():
            other, new_in = candidate[seed]
            newly_covered += len(new_in - old_in)
            no_longer_covered += len(old_in - new_in)
            by_episode = {r.index: r for r in other.runs}
            for r in log.runs:
                group = inside if r.index in old_in else outside
                outcome = (r.succeeded, by_episode[r.index].succeeded)
                group.append(outcome)
                by_coverage[r.index in old_in, r.index in new_in].append(outcome)
        result.update(
            groups={
                "overall": outcomes(inside + outside),
                "baseline_in": outcomes(inside),
                "baseline_out": outcomes(outside),
                "inside_both": outcomes(by_coverage[True, True]),
                "newly_covered": outcomes(by_coverage[False, True]),
                "lost_coverage": outcomes(by_coverage[True, False]),
                "outside_both": outcomes(by_coverage[False, False]),
            },
            newly_covered=newly_covered,
            no_longer_covered=no_longer_covered,
        )
        lines += [
            f"All {len(inside) + len(outside)} recorded trials matched on logged initial conditions. "
            f"The candidate dataset newly covered {newly_covered} trials and lost coverage of {no_longer_covered}.",
            "",
            "The first two subgroups use baseline coverage. The last four partition trials by coverage in both "
            "datasets. Wilson intervals describe each rate separately. Gained and lost count failure-to-success "
            "and success-to-failure transitions. Gain share uses only trials on which the outcomes differ.",
            "",
            "| Group | Baseline [95% CI] | Candidate [95% CI] | Gained | Lost | Gain share [95% CI] |",
            "| --- | --- | --- | ---: | ---: | --- |",
            *[
                f"| {k} | {display(v['baseline'])} | {display(v['candidate'])} | {v['gained']} | {v['lost']} "
                f"| {display(v['share_gained_among_changes'])} |"
                for k, v in result["groups"].items()
            ],
        ]
    save_json(out / "pair.json", result)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return result["matched"]
