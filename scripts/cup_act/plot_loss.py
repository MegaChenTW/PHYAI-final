"""Plot the exact training metrics recorded by the local ACT wrapper."""

import argparse
import csv
import logging
import math
import os
from pathlib import Path


def read_loss(path: Path) -> tuple[list[int], list[float]]:
    steps, losses = [], []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            step, loss = int(row["steps"]), float(row["loss"])
            if step <= (steps[-1] if steps else 0) or not math.isfinite(loss):
                raise ValueError(f"Invalid step or loss in {path} at step {step}")
            steps.append(step)
            losses.append(loss)
    if not steps:
        raise ValueError(f"No training metrics yet in {path}")
    return steps, losses


def plot_loss(run: Path) -> None:
    steps, losses = read_loss(run / "metrics.csv")
    os.environ["MPLCONFIGDIR"] = str(run / ".cache" / "matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    logging.getLogger("fontTools").setLevel(logging.WARNING)
    with plt.rc_context({"font.family": "DejaVu Serif", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(5.5, 2.8), layout="constrained")
        ax.plot(steps, losses, color="#0072B2", lw=1.4, marker="o" if len(steps) <= 25 else None, ms=4)
        interval = steps[0]
        label = "ACT training loss"
        if interval > 1:
            label += f"\n({interval}-step mean)"
        ax.set(xlabel="Optimizer step", ylabel=label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        if len(steps) <= 8:
            ax.set_xticks(steps)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        for ext in ("png", "pdf"):
            tmp = run / f".loss-{os.getpid()}.{ext}"
            fig.savefig(tmp, dpi=300)
            tmp.replace(run / f"loss.{ext}")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory containing metrics.csv")
    plot_loss(parser.parse_args().run.resolve())
