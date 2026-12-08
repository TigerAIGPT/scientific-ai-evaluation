"""Generate Paper A figures from results JSONs (Phase 2 + Phase 3)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

# ---------------- Figure 1: mean depth error vs budget ----------------
p2 = json.load(open(os.path.join(HERE, "results_phase2.json")))
budgets = [10, 15, 25]
policies = [
    ("random", "Random", "o", "#4C72B0"),
    ("fixed-grid", "Fixed-grid", "s", "#DD8452"),
    ("uncertainty", "Uncertainty sampling", "^", "#C44E52"),
    ("info-gain", "Greedy info-gain", "D", "#55A868"),
]
fig, ax = plt.subplots(figsize=(5.6, 3.9))
for key, label, marker, color in policies:
    means = [p2["policies"][key][str(b)]["depth_error"]["mean"] for b in budgets]
    medians = [p2["policies"][key][str(b)]["depth_error"]["median"] for b in budgets]
    ax.plot(budgets, means, marker=marker, color=color, lw=1.8, ms=6, label=label)
    ax.plot(budgets, medians, marker=marker, color=color, lw=1.0, ms=4,
            ls="--", alpha=0.65)
ax.set_xlabel("Measurement budget")
ax.set_ylabel("Depth error (m)")
ax.set_xticks(budgets)
ax.set_ylim(bottom=0)
ax.grid(axis="y", lw=0.4, alpha=0.5)
ax.legend(frameon=False, loc="upper right")
from matplotlib.lines import Line2D
handles, labels = ax.get_legend_handles_labels()
extra = [Line2D([0], [0], color="0.35", lw=1.8, label="mean"),
         Line2D([0], [0], color="0.35", lw=1.0, ls="--", label="median")]
leg1 = ax.legend(handles + extra, labels + ["mean", "median"],
                 frameon=False, loc="upper right", ncol=1)
ax.add_artist(leg1)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig1_error_vs_budget.{ext}"),
                bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 2: action histograms ----------------
p3 = json.load(open(os.path.join(HERE, "results_phase3.json")))
offsets = [10, 20, 40, 80]
freqs = [100, 400, 1600, 6400]
labels = [f"{o} m\n{f} Hz" for f in freqs for o in offsets]
x = np.arange(16)
fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
for ax, key, title, color in [
    (axes[0], "uncertainty", "Uncertainty sampling (3,000 picks)", "#C44E52"),
    (axes[1], "info-gain", "Greedy info-gain (3,000 picks)", "#55A868"),
]:
    counts = p3["histograms"][key]["counts"]
    ax.bar(x, counts, color=color, width=0.72, edgecolor="none")
    ax.set_title(title, loc="left")
    ax.set_ylabel("Picks")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels, fontsize=7.5)
axes[1].set_xlabel("Action (offset / frequency)")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig2_action_hist.{ext}"),
                bbox_inches="tight")
plt.close(fig)
print("figures written to", OUT)
