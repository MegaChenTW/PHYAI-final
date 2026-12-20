"""Common print settings and palette for the quantitative figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#14293D"
BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#D55E00"
GOLD = "#E69F00"
PINK = "#CC79A7"
GRAY = "#52697E"
PALETTE = [BLUE, GOLD, GREEN, ORANGE, PINK, "#604C98", "#7E542F", "#135063"]
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": INK,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "grid.alpha": 0.16,
        "pdf.fonttype": 42,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    }
)


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)
