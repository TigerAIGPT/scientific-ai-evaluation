#!/usr/bin/env python
"""Figure 1 for Paper B: mean ROC-AUC and PR-AUC by CV protocol.

Reads ../results.json (produced by run_experiment.py); numbers are never
recomputed here.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))  # release layout: scripts sit in paper-b/ directly (was ".." when they lived in paper-b/code/)
ORDER = ["random", "block10", "block25", "block50", "buffered25_10"]
LABELS = ["Random\n5-fold", "Blocks\n10 km", "Blocks\n25 km",
          "Blocks\n50 km", "Blocks 25 km\n+ 10 km buffer"]


def main():
    with open(os.path.join(ROOT, "results.json")) as f:
        res = json.load(f)
    roc = [res["protocols"][k]["summary"]["roc_auc_mean"] for k in ORDER]
    roc_sd = [res["protocols"][k]["summary"]["roc_auc_sd"] for k in ORDER]
    pr = [res["protocols"][k]["summary"]["pr_auc_mean"] for k in ORDER]
    pr_sd = [res["protocols"][k]["summary"]["pr_auc_sd"] for k in ORDER]
    prev = res["protocol"]["prevalence"]

    x = np.arange(len(ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    axes[0].bar(x, roc, yerr=roc_sd, capsize=3, color="#4C72B0",
                error_kw={"lw": 1})
    axes[0].set_ylim(0.5, 1.02)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("(a) ROC-AUC", fontsize=10)
    axes[1].bar(x, pr, yerr=pr_sd, capsize=3, color="#C44E52",
                error_kw={"lw": 1})
    axes[1].axhline(prev, color="grey", ls="--", lw=1)
    axes[1].text(4.45, prev * 1.15, "prevalence", ha="right",
                 fontsize=7.5, color="grey")
    axes[1].set_ylabel("PR-AUC (average precision)")
    axes[1].set_title("(b) PR-AUC", fontsize=10)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ROOT, "figs", "fig1_auc_by_protocol.png")
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
