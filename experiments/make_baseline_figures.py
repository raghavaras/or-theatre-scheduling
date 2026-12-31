"""Figures and decomposition table for the baseline comparison (reads results/baseline_*.csv)."""
from __future__ import annotations

import csv
import itertools
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent.parent / "results"


def rd(name):
    return list(csv.DictReader(open(R / name)))


def main():
    weeks = rd("baseline_weeks.csv")
    grid = rd("baseline_grid_weeks.csv")
    # align week 10 randomized q70 run of the grid with the main comparison (wall-clock budget variability)
    main_q = {int(r["week_seed"]): float(r["cost"]) for r in weeks if r["method"] == "rand_q70_svf"}
    for r in grid:
        if r["booking"] == "ops_q70" and r["planner"] == "rand_svf":
            r["cost"] = main_q[int(r["week_seed"])]

    label = {
        "baseline_specialty_mean": "Baseline\n(specialty mean)",
        "baseline_ops_mean": "Baseline\n+ OPS mean",
        "wl_q70": "Waiting-list fit\n+ OPS q70",
        "rand_q70_wlorder": "Randomized\n+ OPS q70, list order",
        "rand_q70_svf": "Our method\n(q70, randomized, SVF)",
        "mip60_q70_svf": "MIP 60 s\n(q70, SVF)",
    }
    order = list(label)
    colors = ["#94a3b8", "#64748b", "#cbd5e1", "#60a5fa", "#2563eb", "#7c3aed"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=170)
    xs = np.arange(len(order))
    for i, m in enumerate(order):
        vals = np.array([float(r["cost"]) for r in weeks if r["method"] == m])
        ax.bar(i, vals.mean(), color=colors[i], width=0.62, zorder=2)
        jit = np.linspace(-0.18, 0.18, len(vals))
        ax.scatter(i + jit, vals, color="#0f172a", s=12, zorder=3, alpha=0.75)

        ax.text(i, vals.max() + 250, f"{vals.mean():,.0f}", ha="center", fontsize=8.5,
                fontweight="bold" if m == "rand_q70_svf" else "normal")
    ax.set_xticks(xs)
    ax.set_xticklabels([label[m] for m in order], fontsize=8.5)
    ax.set_ylabel("Simulated weekly cost (weighted minutes)", fontsize=9.5)
    ax.set_ylim(0, 16000)
    ax.set_title("Baseline vs our method: 10 weeks, 500 CRN replications (dots = individual weeks)", fontsize=10)
    ax.grid(axis="y", ls=":", alpha=0.5, zorder=0)
    fig.tight_layout()
    fig.savefig(R / "fig_baseline_comparison.png")
    plt.close(fig)

    # Shapley decomposition over booking / assignment / sequencing
    cell = defaultdict(dict)
    for r in grid:
        cell[(r["booking"], r["planner"])][int(r["week_seed"])] = float(r["cost"])
    M = {k: float(np.mean(list(v.values()))) for k, v in cell.items()}

    def val(B, A, S):
        return M[("ops_q70" if B else "specialty_mean", ("rand" if A else "wl") + "_" + ("svf" if S else "wlorder"))]

    fac = ["B", "A", "S"]
    sh = {f: 0.0 for f in fac}
    for perm in itertools.permutations(fac):
        st = {f: 0 for f in fac}
        for f in perm:
            before = val(st["B"], st["A"], st["S"])
            st[f] = 1
            sh[f] += (before - val(st["B"], st["A"], st["S"])) / 6
    total = val(0, 0, 0) - val(1, 1, 1)
    names = {"B": "booking (specialty mean -> OPS q70)", "A": "assignment (waiting-list fit -> randomized)",
             "S": "sequencing (list order -> smallest-variance-first)"}
    rows = [{"factor": names[f], "shapley_gain": sh[f], "share_pct": 100 * sh[f] / total} for f in fac]
    rows.append({"factor": "total (baseline -> our method)", "shapley_gain": total, "share_pct": 100.0})
    with open(R / "baseline_decomposition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)

    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=170)
    vals = [sh[f] for f in fac]
    cols = ["#f59e0b", "#2563eb", "#059669"]
    y = np.arange(3)
    ax.barh(y, vals, color=cols, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 30, i, f"{v:,.0f}  ({100*v/total:.1f}%)", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(["Booking\n(OPS q70)", "Assignment\n(randomized)", "Sequencing\n(SVF)"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.35)
    ax.set_xlabel(f"Shapley share of the mean cost reduction ({total:,.0f} weighted min/week)", fontsize=9)
    ax.set_title("Where the gain over the baseline comes from", fontsize=10)
    ax.grid(axis="x", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(R / "fig_baseline_decomposition.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
