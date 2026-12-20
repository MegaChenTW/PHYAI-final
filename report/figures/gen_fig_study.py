"""Print-ready coverage, training and outcome charts from the verified study export."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter

from style import GRAY, INK, PALETTE, plt, save

CUPS = ("blue_cup", "pink_cup")
ROWS = {"blue_cup": "Blue cup", "pink_cup": "Pink cup"}
MARKERS = ("o", "s", "^", "D", "v", "X", "P", "h")


def series(label, index):
    """Retain each experiment's symbol in figures that omit the shorter horizons."""
    code = label.split()[0].upper()
    if code.startswith("E") and code[1:].isdigit():
        index = int(code[1:]) - 1
    else:
        code = label
    return code, PALETTE[index], MARKERS[index]


def matrix(records, name):
    cells = {
        (r["i"], r["j"]): r for r in records if r["object"] == name and r["in_area"]
    }
    if set(cells) != {(i, j) for i in range(4) for j in range(4)}:
        raise ValueError("Expected a complete four-by-four grid")
    if any(
        r["covered"] != (r["episodes"] >= 2) or r["minimum"] != 2
        for r in cells.values()
    ):
        raise ValueError("Coverage differs from the fixed minimum")
    return cells


def location_grids(records, prefix, show_outcomes=False):
    count = len(records)
    fig, axes = plt.subplots(2, count, figsize=(7, 5.00), squeeze=False)
    fig.subplots_adjust(
        left=0.085, right=0.975, top=0.925, bottom=0.152, wspace=0.21, hspace=0.37
    )
    for col, (name, rows) in enumerate(records.items()):
        for row, cup in enumerate(CUPS):
            ax = axes[row, col]
            cells = matrix(rows, cup)
            if row == 0:
                ax.set_title(name, pad=7)
            for (i, j), info in cells.items():
                n = info["episodes"]
                if show_outcomes:
                    t, k = info["trials"], info["successes"]
                    label = f"{k}/{t}" if t else "–"
                    p = k / t if t else 0
                    bg = plt.cm.Blues(0.16 + 0.82 * p) if t else "#F2F2F2"
                    fg = "white" if p > 0.52 else INK
                else:
                    label = str(n)
                    bg = "#FFD4B8" if n < 2 else "#CBEBE0" if n < 5 else "#006B61"
                    fg = INK if n < 5 else "white"
                ax.add_patch(
                    Rectangle(
                        (i, j), 1, 1, facecolor=bg, edgecolor="white", linewidth=1.4
                    )
                )
                ax.text(
                    i + 0.5,
                    j + 0.5,
                    label,
                    ha="center",
                    va="center",
                    color=fg,
                    size=9.2,
                    weight="bold" if not show_outcomes else "normal",
                )
            ax.set(xlim=(0, 4), ylim=(0, 4), aspect="equal")
            ax.set_xticks(
                [0, 2, 4],
                labels=[
                    f"{v:.2f}"
                    for v in [
                        cells[0, 0]["x_min"],
                        cells[2, 0]["x_min"],
                        cells[3, 0]["x_max"],
                    ]
                ],
            )
            ax.set_yticks(
                [0, 2, 4], labels=["6.38", "6.48", "6.58"] if col == 0 else ["", "", ""]
            )
            if col == 0:
                ax.set_ylabel(ROWS[cup] + "   ·   y (m)", labelpad=4, fontsize=9)
            if row == 1:
                ax.set_xlabel("x (m)", labelpad=2)
            ax.tick_params(length=2, pad=2)
    if show_outcomes:
        fig.text(
            0.5,
            0.031,
            "Entries show successes / trials. A dash indicates no trials. Darker blue means higher success.",
            ha="center",
            color=GRAY,
            fontsize=8.4,
        )
    else:
        fig.legend(
            handles=[
                Patch(color=color, label=title)
                for color, title in [
                    ("#FFD4B8", "0–1   Below minimum"),
                    ("#CBEBE0", "2–4   Covered"),
                    ("#006B61", "5+   Covered"),
                ]
            ],
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(0.5, 0),
        )
    save(fig, prefix)


def losses(training, prefix):
    fig, ax = plt.subplots(figsize=(7, 2.36))
    fig.subplots_adjust(left=0.10, right=0.964, bottom=0.233, top=0.83)
    for j, (label, run) in enumerate(training.items()):
        x, y = np.array(run["curve"]).T
        if np.any(y <= 0) or np.any(np.diff(x) <= 0):
            raise ValueError("Bad training log")
        code, color, marker = series(label, j)
        # Nonoverlapping means retain short-term variation in the faint source curve.
        width = max(1, len(x) // 50)
        centers = np.arange(0, len(x), width)
        ax.plot(x, y, lw=0.5, color=color, alpha=0.26)
        ax.plot(
            [x[i : i + width].mean() for i in centers],
            [y[i : i + width].mean() for i in centers],
            lw=1.5,
            color=color,
            label=code,
            marker=marker,
            markevery=(j, 9),
            ms=3.7,
        )
    ax.set_yscale("log")
    ax.set(
        xlabel="Optimizer step",
        ylabel="ACT loss (log scale)",
        xlim=(0, max(run["curve"][-1][0] for run in training.values())),
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, p: f"{y:g}"))
    ax.grid(axis="both", which="major")
    ax.grid(axis="y", which="minor", alpha=0.08)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(training),
        borderaxespad=0,
    )
    save(fig, prefix)


def rates(evaluations, prefix):
    height = max(1.75, 0.26 * len(evaluations) + 0.94)
    fig, ax = plt.subplots(figsize=(7, height))
    fig.subplots_adjust(
        left=0.19, right=0.75, bottom=0.58 / height, top=1 - 0.36 / height
    )
    results = [r["groups"]["overall"] for r in evaluations.values()]
    high = max(r["wilson_high"] for r in results)
    limit = min(100, max(10, int(np.ceil(high * 10 + 0.1)) * 10))
    ax.set(xlim=(0, limit), ylim=(-0.48, len(results) - 0.52))
    ax.set_yticks(np.arange(len(results)), labels=list(evaluations.keys()))
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=8, labelsize=9.5)
    ax.set_xlabel("Success rate (%)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    for x, title in [(1.05, "Successes"), (1.235, "95% CI")]:
        ax.text(
            x,
            1.035,
            title,
            transform=ax.transAxes,
            weight="bold",
            fontsize=8.5,
            color=GRAY,
        )
    for j, (label, r) in enumerate(zip(evaluations, results, strict=True)):
        _, color, marker = series(label, j)
        y, low, high = 100 * r["rate"], 100 * r["wilson_low"], 100 * r["wilson_high"]
        ax.errorbar(
            y,
            j,
            xerr=[[max(0, y - low)], [max(0, high - y)]],
            marker=marker,
            color=color,
            ecolor=GRAY,
            markersize=6,
            capsize=4,
            lw=1.25,
            clip_on=False,
        )
        ax.text(
            1.05,
            j,
            f"{r['successes']}/{r['trials']}",
            va="center",
            ha="left",
            transform=ax.get_yaxis_transform(),
            fontsize=9,
        )
        ax.text(
            1.235,
            j,
            f"{low:.1f}–{high:.1f}%",
            va="center",
            ha="left",
            transform=ax.get_yaxis_transform(),
            fontsize=9,
        )
    save(fig, prefix)


def first_closing(evaluations, prefix):
    """The same cumulative fractions on a magnified interval and the full range."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.04), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.97, bottom=0.185, top=0.765, wspace=0.14)
    maximum = 50.0
    samples = {}
    for label, trial in evaluations.items():
        readings = trial["first_closing"]
        seen = sorted(
            e["distance_mm"]
            for e in readings["episodes"]
            if e["distance_mm"] is not None
        )
        if (
            not readings["episodes"]
            or len(seen) != readings["observed"]
            or any(not np.isfinite(x) or x < 0 for x in seen)
        ):
            raise ValueError("Inconsistent closing distance sample")
        samples[label] = (seen, len(readings["episodes"]))
        if seen:
            maximum = max(maximum, seen[-1])
    limit = float(25 * np.ceil(maximum / 25))
    for j, (label, (seen, count)) in enumerate(samples.items()):
        code, color, marker = series(label, j)
        x = np.r_[0, seen, limit]
        y = np.r_[0, np.arange(1, len(seen) + 1), len(seen)] / count
        for ax in axes:
            ax.step(
                x,
                y,
                where="post",
                color=color,
                lw=1.35,
                label=code,
                marker=marker,
                markersize=3.2,
                markevery=(j + 1, 14),
                alpha=0.95,
            )
    axes[0].set(xlim=(0, 25), ylabel="Share of all trials")
    axes[1].set(xlim=(0, limit))
    axes[0].set_title("Offsets up to 25 mm")
    axes[1].set_title("Full range")
    for ax, line in zip(axes, [10, 25], strict=True):
        ax.set_ylim(-0.02, 1.025)
        ax.set_yticks(np.arange(5) / 4)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.grid(axis="y")
        ax.axvline(line, ls=":", color=GRAY, lw=1, zorder=0)
        ax.set_xlabel("Horizontal offset (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=len(evaluations),
        loc="upper center",
        bbox_to_anchor=(0.53, 1.0),
        columnspacing=1.1,
        handlelength=1.8,
    )
    save(fig, prefix)


def extension(trial, prefix):
    """Keep the two spatial projections and the separate light factors on their own axes."""
    fig, axes = plt.subplots(2, 3, figsize=(7, 3.40))
    fig.subplots_adjust(
        left=0.113, right=0.965, top=0.897, bottom=0.16, wspace=0.26, hspace=0.23
    )
    grids = [matrix(trial["regions"], k) for k in CUPS] + [
        {(r["i"], r["j"]): r for r in trial["light_regions"]}
    ]
    for column, grid in enumerate(grids):
        size = 3 if column == 2 else 4
        axes[0, column].set_title(("Blue cup", "Pink cup", "Lighting")[column])
        for row in range(2):
            ax = axes[row, column]
            for (i, j), d in grid.items():
                if row:
                    total, wins = d["trials"], d["successes"]
                    label = f"{wins}/{total}" if total else "–"
                    share = wins / total if total else 0
                    bg = plt.cm.Blues(0.16 + 0.82 * share) if total else "#F2F2F2"
                    fg = "white" if share > 0.52 else INK
                else:
                    n = d["episodes"]
                    label = str(n)
                    bg = "#FFD4B8" if n < 2 else "#CBEBE0" if n < 5 else "#006B61"
                    fg = INK if n < 5 else "white"
                ax.add_patch(
                    Rectangle((i, j), 1, 1, facecolor=bg, edgecolor="white", lw=1.5)
                )
                ax.text(
                    i + 0.5,
                    j + 0.5,
                    label,
                    ha="center",
                    va="center",
                    color=fg,
                    fontsize=9,
                )
            ax.set(xlim=(0, size), ylim=(0, size), aspect="auto")
            if not column:
                ax.set_ylabel(
                    ("Demos", "Hits / trials")[row], labelpad=5, weight="bold"
                )
            xt = (
                [8.8, 9.0]
                if column == 0
                else [9.0, 9.2]
                if column == 1
                else [2500, 8000]
            )
            yt = [6.38, 6.58] if column < 2 else [3000, 6500]
            ax.set_xticks([0, size], labels=xt if row else ["", ""])
            ax.set_yticks([0, size], labels=yt if column != 1 else ["", ""])
            ax.tick_params(length=2, pad=2)
            if row:
                ax.set_xlabel("x (m)" if column < 2 else "Intensity", labelpad=2)
    save(fig, prefix)


def build(data, folder):
    models = data["models"]
    primary = ["e1", "e2", "e3"]
    location_grids(
        {models[k]["label"]: models[k]["regions"] for k in primary}, folder / "coverage"
    )
    location_grids(
        {models[k]["label"]: data["trials"][k]["final"]["regions"] for k in primary},
        folder / "regional",
        show_outcomes=True,
    )
    losses({v["label"]: v for v in models.values()}, folder / "loss")
    rates(
        {t["short"]: t["final"] for t in data["trials"].values() if "final" in t},
        folder / "heldout",
    )
    first_closing(
        {t["short"]: t["final"] for t in data["trials"].values() if "final" in t},
        folder / "closing",
    )
    extension(data["trials"]["e5"]["final"], folder / "extension")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("facts", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(json.loads(args.facts.read_text()), args.folder)
