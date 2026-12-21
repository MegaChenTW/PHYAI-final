"""Training loss of the three P6 policies (V5, T15 continuation, V5-150) against update count."""
import csv, json, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "../.."
v5 = json.load(open(f"{ROOT}/experiment_records/figures/p4_loss.json"))["V5"]
t15 = [(int(r["global_step"]), float(r["loss"])) for r in csv.DictReader(open(f"{ROOT}/experiment_records/loss/cup_p5t_r1.csv"))]
t15 = [(s, l) for s, l in t15 if s <= 168510]
v150 = []
for line in open(f"{ROOT}/glows-results/p6/cup_v5_p6_150-train.log"):
    m = re.search(r"step:\S+ smpl:\S+ ep:\S+ epch:\S+ loss:([0-9.]+)", line)
    if m: v150.append(float(m.group(1)))
v150 = [(500 * (i + 1), l) for i, l in enumerate(v150)]
print("v150 points", len(v150), "last step", v150[-1], file=sys.stderr)
B, O, A, TXT, SEC = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
ax.plot(v5["updates"], v5["loss"], color=B, lw=2, label="V5 (50 demos, 0–56,170)")
ax.plot([s for s, _ in t15], [l for _, l in t15], color=O, lw=2, label="T15 (V5 continued to 168,510)")
ax.plot([s for s, _ in v150], [l for _, l in v150], color=A, lw=2, label="V5-150 (150 demos, from scratch)")
ax.set_yscale("log"); ax.set_xlim(0, 172000)
ax.set_xlabel("Training updates (batch 4)", fontsize=9, color=SEC); ax.set_ylabel("Training loss (log scale)", fontsize=9, color=SEC)
ax.axvline(168510, color="#cccccc", lw=1, ls="--"); ax.text(166000, 0.25, "evaluated\ncheckpoint\n168,510", ha="right", fontsize=7.5, color=SEC)
ax.grid(color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#cccccc")
ax.tick_params(colors=SEC, labelsize=8)
ax.legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(0.9, 1.0))
ax.set_title("P6 training loss (success on the same 50 scenes: V5 25, T15 34, V5-150 45)", fontsize=10, color=TXT)
fig.tight_layout(); fig.savefig("figures/fig_loss_p6.png"); print("ok")
