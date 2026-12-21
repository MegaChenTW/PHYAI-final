"""Render the paper figures from the frozen study, without running new trials.

The checked-in PDF figures are sufficient for LaTeX. The camera figures need
the archived runs, Rerun recording and Parquet rows for regeneration.
"""

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1]
ROOT = REPORT.parent
PNG = ROOT / "outputs/conference/qa/png"
FACTS = json.loads((REPORT / "facts.json").read_text())
TRIALS = FACTS["trials"]
MODELS = FACTS["models"]
assert list(TRIALS) == [f"e{i}" for i in range(1, 9)]
assert list(MODELS) == ["e1", "e2", "e3", "e5", "e7", "e8"]
assert FACTS["selected"] == "e3"
INK, SLATE, GRID = "#152739", "#465665", "#d8dfe6"
BLUE, VERMILION, TEAL, GOLD = "#0072b2", "#d55e00", "#007661", "#e69f00"
SINGLE, FULL = 3.487, 7.14


def style():
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.size": 8.2,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.55,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": SLATE,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "xtick.major.size": 2.1,
            "ytick.major.size": 2.1,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "grid.linewidth": 0.45,
            "grid.color": GRID,
            "grid.alpha": 1.0,
            "legend.fontsize": 7.8,
            "legend.frameon": False,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
            "pdf.compression": 9,
        }
    )


def save(fig, name):
    PNG.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        HERE / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(PNG / (name + ".png"))
    plt.close(fig)
    print("Rendered", name, flush=True)


def image_panel(fig, rect, pixels):
    ax = fig.add_axes(rect)
    ax.imshow(pixels, interpolation="antialiased")
    ax.set_axis_off()
    return ax


def overview():
    """Front camera frames and a forest plot on the held-out scene set."""
    import av
    from hashlib import sha256

    info = json.loads((REPORT / "figures/task.json").read_text())
    movie = ROOT / "outputs/coord" / info["source"]
    assert sha256(movie.read_bytes()).hexdigest() == info["sha256"]
    fig = plt.figure(figsize=(SINGLE, 3.16))
    with av.open(str(movie)) as stream:
        views = [
            (float(f.time), f.to_ndarray(format="rgb24")[:, :640])
            for i, f in enumerate(stream.decode(video=0))
            if i in info["front_frames"]
        ]
    for i, ((time, rgb), label) in enumerate(
        zip(views, ["Start", "Transfer", "End"], strict=True)
    ):
        assert abs(time - info["front_frames"][i] / 30) < 1.0e-5
        x = 0.002 + i * 0.334
        image_panel(fig, [x, 0.675, 0.328, 0.272], rgb)
        fig.text(
            x + 0.164,
            0.963,
            f"{label}   {time:.2f} s",
            ha="center",
            weight="bold",
            size=7.9,
        )
    ax = fig.add_axes([0.34, 0.111, 0.512, 0.528])
    ax.set(xlim=(-1, 42), ylim=(7.55, -0.55), xticks=[0, 10, 20, 30, 40], yticks=[])
    ax.set_xlabel("Held-out success (%)", labelpad=2)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    labels = (
        "Original",
        "Random",
        "Targeted",
        "E3, 25 steps",
        "Balanced",
        "E5, 25 steps",
        "Control",
        "Delayed",
    )
    for i, (key, label) in enumerate(zip(TRIALS, labels, strict=True)):
        g = TRIALS[key]["final"]["groups"]["overall"]
        assert g["trials"] == 100
        rate = 100 * g["rate"]
        color, marker = {"e3": (BLUE, "s"), "e8": (VERMILION, "D")}.get(
            key, (SLATE, "o")
        )
        ax.errorbar(
            rate,
            i,
            xerr=[[rate - 100 * g["wilson_low"]], [100 * g["wilson_high"] - rate]],
            color=color,
            linewidth=1.0,
            marker=marker,
            ms=4.3,
            capsize=2.1,
            capthick=0.8,
            markeredgewidth=0.7,
        )
        transform = ax.get_yaxis_transform()
        for x, s, align, weight in [
            (-0.657, key.upper(), "left", "bold"),
            (-0.482, label, "left", "normal"),
            (1.28, f"{rate:.0f}%", "right", "bold"),
        ]:
            ax.text(
                x,
                i,
                s,
                transform=transform,
                color=color if weight == "bold" else INK,
                va="center",
                ha=align,
                weight=weight,
                size=8.1,
            )
    save(fig, "overview")


def recording():
    from gen_fig_visualizer import read_recording

    style()
    meta = json.loads((REPORT / "figures/visualizer.json").read_text())
    rec = ROOT / "outputs/study/e1" / meta["rrd"]
    table, time, data, z = read_recording(rec, ROOT / "datasets/local/cup_e1", 49)
    close, release = np.flatnonzero(np.diff(data["action"][:, -1])) + 1
    assert [0, close, np.argmax(z), len(z) - 1] == meta["frame_indices"]
    assert release == meta["release_index"]
    fig = plt.figure(figsize=(FULL, 2.00))
    for c, index in enumerate(meta["frame_indices"]):
        for j, camera in enumerate(("front", "wrist")):
            buf = table[f"/observation.images.{camera}:EncodedImage:blob"][index]
            pixels = Image.open(BytesIO(buf.values[0].values.to_numpy().tobytes()))
            assert pixels.size == (640, 480)
            x, y = 0.032 + 0.154 * c, 0.470 - 0.425 * j
            image_panel(fig, [x, y, 0.151, 0.414], pixels)
            if not j:
                fig.text(
                    x + 0.0755, 0.92, f"{time[index]:.2f} s", ha="center", weight="bold"
                )
            if not c:
                fig.text(
                    0.012,
                    y + 0.207,
                    camera.title(),
                    ha="center",
                    va="center",
                    rotation=90,
                    weight="bold",
                )
    joint = fig.add_axes([0.738, 0.565, 0.25, 0.282])
    gap = fig.add_axes([0.738, 0.188, 0.25, 0.282])
    for ax in (joint, gap):
        ax.set_xlim(0, 10)
        ax.set_xticks(range(0, 11, 2))
        ax.grid(axis="y")
        ax.axvspan(time[close], time[release], color=GOLD, alpha=0.18, lw=0)
    joint.set_ylabel("Joint 2\n(rad)", labelpad=2, fontsize=7.8)
    joint.plot(time, data["state"][:, 1], lw=1.6, color=BLUE, label="Measured")
    joint.plot(
        time, data["action"][:, 1], lw=1.0, color=VERMILION, ls="--", label="Target"
    )
    joint.tick_params(labelbottom=False)
    joint.set_yticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"])
    joint.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.46, 1.03),
        borderaxespad=0,
        handlelength=1.55,
        handletextpad=0.38,
        columnspacing=0.8,
    )
    gap.plot(time, 1000 * data["state"][:, -2:].sum(1), color=BLUE, lw=1.35)
    gap.set(yticks=[0, 40, 80], ylim=(0, 90))
    gap.set_ylabel("Gap\n(mm)", labelpad=3, fontsize=7.8)
    gap.set_xlabel("Recorded time (s)", labelpad=1.5)
    save(fig, "recording")


def cases():
    from gen_fig_trials import trial_map, load_case, select

    style()
    source = json.loads((REPORT / "figures/matched.json").read_text())
    names = list(source["cases"])
    roots = [ROOT / "outputs/study" / k.lower() / "final_trace" for k in names]
    records = [trial_map(p) for p in roots]
    episode, reason = select(*records[:2])
    assert (
        (episode, reason) == (source["episode"], source["reason"]) == (8, "first gain")
    )
    fig = plt.figure(figsize=(FULL, 3.09))
    axes = [fig.add_axes([0.663, 0.659 - i * 0.259, 0.32, 0.203]) for i in range(3)]
    for i, (name, root, rows) in enumerate(zip(names, roots, records, strict=True)):
        views, trace, meta = load_case(root, rows[episode])
        assert meta == source["cases"][name]
        y = 0.639 - 0.309 * i
        for j, im in enumerate(views):
            x = 0.037 + 0.173 * j
            image_panel(fig, [x, y, 0.169, 0.296], im)
            if not i:
                fig.text(
                    x + 0.0845,
                    0.959,
                    ("Wrist, 4.17 s", "Front, 6.50 s", "Last front view")[j],
                    ha="center",
                    weight="bold",
                )
        fig.text(
            0.013,
            y + 0.148,
            f"{name}   {meta['outcome'].title()}",
            ha="center",
            va="center",
            rotation=90,
            weight="bold",
            size=8,
        )
        color = (SLATE, BLUE, VERMILION)[i]
        for ax, key in zip(axes, ["gap", "z", "xy"], strict=True):
            ax.plot(
                trace["time"],
                trace[key],
                label=name,
                lw=1.12,
                color=color,
                ls=("-", "--", ":")[i],
            )
            ax.scatter(
                trace["time"][-1],
                trace[key][-1],
                marker=("o", "s", "D")[i],
                s=14,
                c=color,
                edgecolor="white",
                lw=0.35,
                clip_on=False,
                zorder=5,
            )
    axes[0].legend(
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.07),
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=1.2,
        borderaxespad=0,
    )
    for i, (ax, ylabel, ticks, lims) in enumerate(
        zip(
            axes,
            ("Gap\n(mm)", "Height\n(mm)", "Error\n(mm)"),
            ([0, 40, 80], [0, 100], [0, 200]),
            ((-6, 88), (-14, 198), (-18, 318)),
            strict=True,
        )
    ):
        ax.set_ylabel(ylabel, fontsize=7.8, labelpad=2.5)
        ax.set(xlim=(0, 20), yticks=ticks, ylim=lims, xticks=[0, 5, 10, 15, 20])
        ax.tick_params(labelbottom=i == 2)
        ax.grid(axis="y")
    axes[1].axhspan(80, 100, color=TEAL, alpha=0.23, lw=0)
    axes[2].axhspan(0, 20, color=TEAL, alpha=0.23, lw=0)
    axes[-1].set_xlabel("Time from reset (s)", labelpad=1.6)
    save(fig, "matched")


def timing():
    from gen_fig_timing import frames

    style()
    fig = plt.figure(figsize=(SINGLE, 2.03))
    for i, case in enumerate(FACTS["expert_timing"]["example"]):
        indices = [[48, 73, 120], [51, 73, 120]][i]
        views = frames(ROOT, case, indices)
        y = 0.47 - 0.46 * i
        for j, img in enumerate(views):
            x = 0.06 + 0.315 * j
            image_panel(fig, [x, y, 0.309, 0.407], img)
            if not i:
                fig.text(
                    x + 0.1545,
                    0.919,
                    ["Before close", "Lift, 6.08 s", "End, 10.00 s"][j],
                    ha="center",
                    weight="bold",
                    size=8,
                )
        fig.text(
            0.021,
            y + 0.206,
            ["4.00 s", "4.25 s"][i],
            weight="bold",
            rotation=90,
            va="center",
            ha="center",
        )
    save(fig, "timing")


def grid(outcomes):
    """Aligned small multiples. One grid per fitted model, one projection per row."""
    fig = plt.figure(figsize=(FULL, 3.0))
    labels = ("Blue y (m)", "Pink y (m)", "Light (K)")
    left, step, width = 0.081, 0.1547, 0.145
    for c, (key, model) in enumerate(MODELS.items()):
        evaluation = TRIALS[key]["final"]
        x = left + step * c
        fig.text(
            x + width / 2, 0.954, model["label"], ha="center", weight="bold", size=8.5
        )
        for r, name in enumerate(("blue_cup", "pink_cup", "light")):
            n = [4, 4, 3][r]
            y, h = [(0.663, 0.262), (0.335, 0.262), (0.073, 0.196)][r]
            rows = (
                evaluation["light_regions"]
                if r == 2
                else [p for p in evaluation["regions"] if p["object"] == name]
            )
            assert len(rows) == n * n
            assert sum(g["trials"] for g in rows) == 100
            assert (
                sum(g["successes"] for g in rows)
                == evaluation["groups"]["overall"]["successes"]
            )
            missing = model["episodes"] - sum(g["episodes"] for g in rows)
            expected = {"e1": (1, 0), "e2": (3, 2), "e3": (1, 0)}.get(key, (0, 0))
            assert missing == (*expected, 0)[r], (key, r, missing)
            if not c:
                fig.text(
                    0.008,
                    y + h / 2,
                    labels[r],
                    weight="bold",
                    rotation=90,
                    ha="center",
                    va="center",
                    size=8.1,
                )
                for p, tag in enumerate(
                    [["6.38", "6.58"], ["6.38", "6.58"], ["3000", "6500"]][r]
                ):
                    fig.text(
                        left - 0.007,
                        y + 0.016 + p * (h - 0.032),
                        tag,
                        ha="right",
                        va="center",
                        size=7.4,
                        color=SLATE,
                    )
            ax = fig.add_axes([x, y, width, h])
            ax.set(xlim=(0, n), ylim=(0, n))
            ax.set_axis_off()
            for d in rows:
                count = d["episodes"]
                assert d["covered"] == (count >= 2)
                if outcomes:
                    wins, trials = d["successes"], d["trials"]
                    label = f"{wins}/{trials}" if trials else "–"
                    rate = wins / trials if trials else 0.0
                    bg = plt.cm.Blues(0.05 + 0.88 * rate**0.65) if trials else "#e3e3e3"
                    fg = "white" if rate >= 0.51 else INK
                    weight = "normal"
                else:
                    label = str(count)
                    bg = (
                        "#f0f2f4"
                        if not count
                        else "#ffdaa3"
                        if count == 1
                        else "#c3e4ec"
                        if count < 5
                        else "#43829c"
                        if count < 10
                        else "#134b68"
                    )
                    fg = "white" if count >= 5 else INK
                    weight = "bold" if count >= 2 else "normal"
                i, j = d["i"], d["j"]
                ax.add_patch(
                    Rectangle(
                        (i, j), 1, 1, facecolor=bg, edgecolor="white", linewidth=0.64
                    )
                )
                ax.text(
                    i + 0.5,
                    j + 0.49,
                    label,
                    ha="center",
                    va="center",
                    color=fg,
                    fontsize=7.35 if outcomes else 8.0,
                    weight=weight,
                )
            ends = [("8.80", "9.00"), ("9.00", "9.20"), ("2500", "8000")][r]
            for pos, tick in enumerate(ends):
                fig.text(
                    x + pos * width,
                    y - 0.008,
                    tick,
                    ha=("left", "right")[pos],
                    va="top",
                    size=7.35,
                    color=SLATE,
                )
    save(fig, "regional" if outcomes else "coverage")


def training():
    fig, axes = plt.subplots(2, 3, figsize=(SINGLE, 1.98), sharey=True, sharex=True)
    fig.subplots_adjust(
        left=0.16, bottom=0.204, top=0.957, right=0.964, wspace=0.205, hspace=0.16
    )
    for i, (ax, (key, m)) in enumerate(zip(axes.flat, MODELS.items(), strict=True)):
        steps, values = np.array(m["curve"]).T
        assert np.array_equal(steps, np.arange(50, 20001, 50)) and np.all(values > 0)
        assert np.isclose(m["tail_mean"], values[-10:].mean())
        color = {"e3": BLUE, "e8": VERMILION}.get(key, SLATE)
        ax.set_yscale("log")
        ax.set_xlim(0, 20)
        ax.set_ylim(0.032, 21)
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        ax.minorticks_off()
        ax.tick_params(length=1.5, pad=1.3)
        ax.grid(axis="y")
        ax.plot(steps / 1.0e3, values, lw=0.48, color=color, alpha=0.42)
        ax.plot(
            steps.reshape(50, 8).mean(1) / 1.0e3,
            values.reshape(50, 8).mean(1),
            lw=1.2,
            color=color,
        )
        ax.text(
            0.90,
            0.92,
            key.upper(),
            transform=ax.transAxes,
            weight="bold",
            ha="right",
            va="top",
            size=8.4,
            color=color,
            bbox={"pad": 0.6, "facecolor": "white", "edgecolor": "none"},
        )
    fig.text(0.022, 0.58, "ACT loss", rotation=90, ha="center", va="center")
    fig.text(0.548, 0.012, "Optimizer updates (thousands)", ha="center", va="bottom")
    save(fig, "training")


def closing():
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 2.02), sharey=True)
    fig.subplots_adjust(left=0.127, bottom=0.207, right=0.966, top=0.72, wspace=0.185)
    colors = [SLATE, "#8d5c14", BLUE, "#934f89", TEAL, "#836ac1", "#8e3426", VERMILION]
    for i, (k, run) in enumerate(TRIALS.items()):
        close = run["final"]["first_closing"]
        assert close["observed"] == 100
        v = np.sort([d["distance_mm"] for d in close["episodes"]])
        assert np.isclose(np.median(v), close["median_mm"])
        for j, ax in enumerate(axes):
            width = [25, 180][j]
            ax.step(
                np.r_[0, v, 180],
                np.r_[0, np.arange(1, 101), 100],
                where="post",
                marker=list("os^DvXP<")[i],
                markevery=(i * 2 + 2, 23),
                ms=2.35,
                color=colors[i],
                lw=1.0 if k in ("e1", "e3", "e8") else 0.78,
                ls=["-", "--", "-", ":", "-.", "--", ":", "-"][i],
                label=k.upper(),
            )
            ax.set(xlim=(0, width), ylim=(-1, 102), yticks=[0, 25, 50, 75, 100])
            ax.set_xticks([0, 5, 10, 15, 20, 25] if j == 0 else [0, 50, 100, 150])
            ax.grid(axis="y")
    axes[0].axvline(10, ls=":", color=SLATE, lw=0.6)
    axes[1].axvline(25, ls=":", color=SLATE, lw=0.6)
    axes[0].set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    fig.text(
        0.52, 0.008, "Horizontal offset at first closure (mm)", ha="center", va="bottom"
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.525, 1.025),
        columnspacing=1.3,
        handlelength=2.4,
        handletextpad=0.45,
        labelspacing=0.33,
        borderaxespad=0.2,
    )
    save(fig, "closing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numeric-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(REPORT / "figures"))
    style()
    grid(False)
    grid(True)
    training()
    closing()
    if not args.numeric_only:
        overview()
        recording()
        timing()
        cases()
