"""Build typeset rows directly from the numeric export used by the course PDF."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FACTS = json.loads((HERE.parent / "facts.json").read_text())
MODELS = FACTS["models"]
TRIALS = FACTS["trials"]
PAIRS = FACTS["pairs"]["final"]
OUT = ["% Rows generated from report/facts.json by make_tables.py.", ""]


def block(name, rows):
    OUT.append("\\newcommand{\\" + name + "}{%")
    for row in rows:
        OUT.append("  " + " & ".join(map(str, row)) + r" \\")
    OUT.extend(["}", ""])


def fraction(g):
    return f"{g['successes']}/{g['trials']}" if g["trials"] else "---"


def bounds(g):
    if not g["trials"]:
        return "---"
    return f"{100 * g['wilson_low']:.1f}--{100 * g['wilson_high']:.1f}"


def emph(value, yes):
    return r"\textbf{" + str(value) + "}" if yes else value


def signed(x):
    return f"{x:+.0f}" if x else "0"


def data_tables():
    acquisitions = []
    quality = []
    fits = []
    coverage = []
    identities = []
    for k, record in zip(MODELS, FACTS["collections"].values(), strict=True):
        code = k.upper()
        m = MODELS[k]
        n = record["attempts"]
        saved = record["outcomes"]["accepted"]
        extra = record["outcomes"].get("quota_complete", 0)
        rejected = n - saved - extra
        assert record["ever_hit"] == saved + extra + record["transient_hits"]
        acquisitions.append(
            [code, record["seed"], n, saved, rejected, extra, record["transient_hits"]]
        )
        assert (
            m["gripper_pairs"] == m["episodes"] and m["frames"] == m["episodes"] * 595
        )
        assert m["steps"] == 20000 and m["batch"] == 16 and m["seed"] == 1000
        quality.append(
            [
                code,
                m["episodes"],
                f"{m['frames']:,}",
                f"{m['max_abs_dx_mm']:.1f}",
                f"{m['max_abs_dy_mm']:.1f}",
                f"{m['min_dz_mm']:.1f}--{m['max_dz_mm']:.1f}",
            ]
        )
        fits.append(
            [
                code,
                f"{m['curve'][0][1]:.3f}",
                emph(f"{m['tail_mean']:.3f}", k == "e1"),
                f"{m['curve'][-1][1]:.3f}",
                f"{m['interval']['seconds'] / 60:.1f}",
            ]
        )
        prox = TRIALS[k]["final"]["proximity"]
        t = prox["training"]
        blue, pink = t["recorded_covered"]
        assert [blue, pink] == list(m["covered"].values())
        assert (32 - blue - pink) == m["pose_violations"]
        assert m["light_warnings"] == 0
        coverage.append(
            [
                code,
                blue,
                pink,
                m["pose_violations"],
                m["pose_warnings"],
                9 - m["light_violations"],
                m["light_violations"],
                t["observed_pairs"],
            ]
        )
        identities.append(
            [code]
            + [
                r"\texttt{" + v + "}"
                for v in (m["dataset_sha256"][:14], m["weights"][:14], m["git"][:10])
            ]
        )
    block("AcquisitionRows", acquisitions)
    block("GeometryRows", quality)
    block("LossRows", fits)
    block("CoverageRows", coverage)
    block("HashRows", identities)


def rollout_tables():
    results, inside, control, distance, errors, offsets, sensitivity = (
        [] for _ in range(7)
    )
    for k, run in TRIALS.items():
        code = k.upper()
        dev, test = run["dev"], run["final"]
        dg, tg = dev["groups"], test["groups"]
        for split, seed, n in [(dev, 4107, 32), (test, 95173, 100)]:
            assert split["seed"] == seed and split["envs"] == 8
            g = split["groups"]
            assert g["overall"]["trials"] == n
            for metric in ("successes", "trials"):
                assert g["in"][metric] + g["out"][metric] == g["overall"][metric]
                assert (
                    split["light_in"][metric] + split["light_out"][metric]
                    == g["overall"][metric]
                )
        results.append(
            [
                code,
                run["model"].upper(),
                run["horizon"],
                emph(fraction(dg["overall"]), k == FACTS["selected"]),
                bounds(dg["overall"]),
                fraction(dg["in"]),
                fraction(dg["out"]),
                emph(fraction(tg["overall"]), k == "e8"),
                bounds(tg["overall"]),
                fraction(tg["in"]),
                fraction(tg["out"]),
            ]
        )
        inside.append(
            [
                code,
                fraction(tg["in"]),
                bounds(tg["in"]),
                fraction(tg["out"]),
                bounds(tg["out"]),
                fraction(test["light_in"]),
                fraction(test["light_out"]),
            ]
        )
        if k != "e1":
            p = PAIRS["e1-vs-" + k]["groups"]
            outside = p["baseline_out"]
            control.append(
                [
                    code,
                    fraction(p["baseline_in"]["candidate"]),
                    fraction(outside["candidate"]),
                    fraction(p["newly_covered"]["candidate"]),
                    fraction(p["outside_both"]["candidate"]),
                    outside["gained"],
                    outside["lost"],
                ]
            )
        prox = test["proximity"]
        t = prox["training"]
        if k in MODELS:
            sensitivity.append(
                [
                    code,
                    t["changed_episodes"],
                    "/".join(map(str, t["reset_covered"])),
                    "/".join(map(str, t["recorded_covered"])),
                    prox["changed_trials"],
                    fraction(prox["groups"]["observed_pair"]),
                    fraction(prox["groups"]["unseen_pair"]),
                ]
            )
        distance.append(
            [code]
            + [
                fraction(prox["groups"][b])
                for b in ["0–<25 mm", "25–<50 mm", "50–<100 mm", "100+ mm"]
            ]
            + [f"{prox['median_distance_mm']:.1f}"]
        )
        hit = tg["overall"]["successes"]
        assert sum(test["stages"].values()) + hit == 100
        errors.append(
            [code, hit]
            + [
                test["stages"].get(stage, 0)
                for stage in (
                    "approach",
                    "grasp",
                    "lift",
                    "transport",
                    "alignment",
                    "release",
                    "unknown",
                )
            ]
        )
        close = test["first_closing"]
        assert close["observed"] == 100
        offsets.append(
            [code, f"{close['median_mm']:.1f}"]
            + [
                fraction(close["groups"][b]["clearance"])
                for b in ["0–10 mm", ">10–25 mm", ">25 mm"]
            ]
            + [test["with_clearance"]]
        )
    block("ResultRows", results)
    block("GroupRows", inside)
    block("FixedRows", control)
    block("ProximityRows", distance)
    block("SensitivityRows", sensitivity)
    block("FailureRows", errors)
    block("ClosureRows", offsets)


def comparisons():
    pairs = []
    for a, b in [
        (1, 2),
        (1, 3),
        (2, 3),
        (3, 4),
        (3, 5),
        (4, 6),
        (5, 6),
        (5, 7),
        (5, 8),
        (7, 8),
    ]:
        g = PAIRS[f"e{a}-vs-e{b}"]["groups"]["overall"]
        plus, minus = g["gained"], g["lost"]
        ci = g["bootstrap_change_95"]
        assert plus - minus == g["candidate"]["successes"] - g["baseline"]["successes"]
        gain = g["share_gained_among_changes"]
        pairs.append(
            [
                f"E{a}$\\to$E{b}",
                g["both_succeeded"],
                plus,
                minus,
                g["both_failed"],
                "$" + signed(plus - minus) + "$",
                "$[" + signed(100 * ci["low"]) + ", " + signed(100 * ci["high"]) + "]$",
                f"{100 * gain['rate']:.1f}",
                bounds(gain),
            ]
        )
    block("PairedRows", pairs)
    timing = []
    for k, name in [
        ("initial_0", "Replay, original"),
        ("initial_15", "Replay, early"),
        ("initial_late", "Replay, delay"),
        ("fresh_0", "New, original"),
        ("fresh_late", "New, delay"),
        ("grid_0", "Grid, original"),
        ("grid_late", "Grid, delay"),
    ]:
        g = FACTS["expert_timing"]["groups"][k]
        timing.append(
            [
                name,
                f"{g['median_xy']:.1f}",
                f"${g['median_z']:+.1f}$",
                fraction(g["rise"]),
                fraction(g["any"]),
                fraction(g["terminal"]),
            ]
        )
    block("TimingRows", timing)


if __name__ == "__main__":
    data_tables()
    rollout_tables()
    comparisons()
    (HERE / "numbers.tex").write_text("\n".join(OUT), encoding="utf-8")
