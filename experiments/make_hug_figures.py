"""Figure for the HUG-scale comparison (reads results/hug_weeks.csv)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent.parent / "results"

label = {
    "baseline_specialty_mean": "Baseline\n(specialty mean)",
    "baseline_ops_mean": "Baseline\n+ OPS mean",
    "wl_q70": "Waiting-list fit\n+ OPS q70",
    "rand_q70_wlorder": "Randomized\n+ OPS q70, list order",
    "rand_q70_svf": "Proposed method\n(q70, randomized, SVF)",
    "mip60_q70_svf": "MIP 60 s\n(q70, SVF)",
}
colors = ["#94a3b8", "#64748b", "#cbd5e1", "#60a5fa", "#2563eb", "#7c3aed"]


def main():
    weeks = list(csv.DictReader(open(R / "hug_weeks.csv")))
    order = list(label)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=170)
    for ax, n, title in zip(axes, ("420", "600"),
                            ("420 candidate cases (about 90% load)", "600 candidate cases (about 128% load, stress test)")):
        for i, m in enumerate(order):
            vals = np.array([float(r["cost"]) for r in weeks if r["method"] == m and r["n_cases"] == n])
            ax.bar(i, vals.mean(), color=colors[i], width=0.62, zorder=2)
            jit = np.linspace(-0.18, 0.18, len(vals))
            ax.scatter(i + jit, vals, color="#0f172a", s=10, zorder=3, alpha=0.75)
            ax.text(i, vals.max() * 1.02, f"{vals.mean():,.0f}", ha="center", fontsize=8,
                    fontweight="bold" if m == "rand_q70_svf" else "normal")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([label[m] for m in order], fontsize=7.5, rotation=20, ha="right")
        ax.set_ylim(0, max(float(r["cost"]) for r in weeks if r["n_cases"] == n) * 1.15)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", ls=":", alpha=0.5, zorder=0)
    axes[0].set_ylabel("Simulated weekly cost (weighted minutes)", fontsize=9)
    fig.suptitle("HUG scale, 29 rooms: 10 weeks, 500 CRN replications (dots = individual weeks)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(R / "fig_hug_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
