"""Layer 2 experiment: Value of Information (Kleinberg, Papadimitriou & Raghavan 1998).

Compares duration-forecast levels (global mean, specialty mean, per-OPS mean, and per-OPS
quantiles 60%-80%) by BOTH statistical prediction error (MAE, RMSE, bias) and microeconomic
decision value (500-replication SimPy DES operating cost).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from theatre.data import MAIN_STAGES, load_german_dataset
from theatre.instance import check_schedule, evaluate_planned_schedule, generate_weekly_instance
from theatre.simulator import simulate_schedule
from theatre.solvers import solve_random_sampling

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ds = load_german_dataset(loc="University Clinics")
    base_inst = generate_weekly_instance(ds, seed=42)

    global_mean = ds.global_mean_duration()
    spec_means = ds.specialty_mean_durations()

    # Pre-draw 500 realised durations per case to measure exact statistical prediction error (MAE/RMSE/Bias)
    rng = np.random.default_rng(777)
    n_err_reps = 500
    realised = np.zeros((n_err_reps, len(base_inst.cases)), dtype=float)
    for j, c in enumerate(base_inst.cases):
        proc = ds.procedures[c.proc_idx]
        tot = np.zeros(n_err_reps, dtype=float)
        for st in MAIN_STAGES:
            tot += proc.stages[st].sample(rng, size=n_err_reps)
        realised[:, j] = tot

    levels = [
        ("global_mean", "Global mean", [global_mean for _ in base_inst.cases]),
        ("specialty_mean", "Specialty mean", [spec_means[c.specialty] for c in base_inst.cases]),
        ("procedure_mean", "OPS mean", [c.true_mean for c in base_inst.cases]),
        ("procedure_q60", "OPS q60", [ds.procedure_quantile(c.proc_idx, 0.60) for c in base_inst.cases]),
        ("procedure_q70", "OPS q70", [ds.procedure_quantile(c.proc_idx, 0.70) for c in base_inst.cases]),
        ("procedure_q75", "OPS q75", [ds.procedure_quantile(c.proc_idx, 0.75) for c in base_inst.cases]),
        ("procedure_q80", "OPS q80", [ds.procedure_quantile(c.proc_idx, 0.80) for c in base_inst.cases]),
    ]

    rows = []
    print("=== Layer 2: Value of Information (Prediction Error vs Simulated Decision Cost) ===")
    for key, label, booked in levels:
        booked_arr = np.array(booked, dtype=float)
        err = booked_arr[None, :] - realised  # positive = over-booking (buffer)
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))

        inst_l = base_inst.with_booked_durations(booked, forecast_level=key)
        sched = solve_random_sampling(inst_l, time_limit_s=0.5, seed=0)
        check_schedule(inst_l, sched)
        pm = evaluate_planned_schedule(inst_l, sched)

        sim = simulate_schedule(inst_l, sched, ds, n_replications=500, seed=1000)

        row = {
            "level": key,
            "label": label,
            "mean_booked_min": float(booked_arr.mean()),
            "mae_min": mae,
            "rmse_min": rmse,
            "bias_min": bias,
            "planned_cancelled_cases": pm.cancelled_cases,
            "sim_mean_cost": sim.mean_cost,
            "sim_std_cost": sim.std_cost,
            "sim_p90_cost": sim.p90_cost,
            "sim_mean_ot_min": sim.mean_overtime,
            "sim_mean_cancel_min": sim.mean_cancelled_min,
            "sim_mean_cancel_cases": sim.mean_cancelled_cases,
            "sim_mean_idle_min": sim.mean_idle,
            "sim_mean_util": sim.mean_utilisation,
            "ot_cost": inst_l.weights.overtime * sim.mean_overtime,
            "cancel_cost": inst_l.weights.cancel * sim.mean_cancelled_min,
            "idle_cost": inst_l.weights.idle * sim.mean_idle,
        }
        rows.append(row)
        print(
            f"  {label:15s} | MAE={mae:5.1f}m RMSE={rmse:5.1f}m Bias={bias:+5.1f}m | "
            f"SimCost={sim.mean_cost:7.1f} (OT={sim.mean_overtime:5.1f}m, Canc={sim.mean_cancelled_min:5.1f}m "
            f"[{sim.mean_cancelled_cases:.2f} cases], Idle={sim.mean_idle:6.1f}m)"
        )

    with open(RESULTS_DIR / "layer2_voi.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(RESULTS_DIR / "layer2_summary.json", "w") as f:
        json.dump(rows, f, indent=2)

    # Dual-panel colour plot: Prediction Error vs Microeconomic Decision Cost
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    # Left: Statistical prediction error (MAE & RMSE)
    ax1.plot(x, [r["mae_min"] for r in rows], color="#2563eb", marker="o", linewidth=2.2, label="MAE (min)")
    ax1.plot(x, [r["rmse_min"] for r in rows], color="#0891b2", marker="s", linestyle="--", linewidth=2.0, label="RMSE (min)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax1.set_ylabel("Prediction error (minutes)", fontsize=10)
    ax1.set_title("Statistical Error (Lower = Better Forecast)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=9)

    # Right: Stacked cost breakdown in 500-rep DES
    ot_c = np.array([r["ot_cost"] for r in rows])
    ca_c = np.array([r["cancel_cost"] for r in rows])
    id_c = np.array([r["idle_cost"] for r in rows])

    ax2.bar(x, id_c, width=0.58, color="#93c5fd", label="Idle cost (w=1)")
    ax2.bar(x, ot_c, width=0.58, bottom=id_c, color="#f59e0b", label="Overtime cost (w=3)")
    ax2.bar(x, ca_c, width=0.58, bottom=id_c + ot_c, color="#ef4444", label="Cancellation cost (w=6)")
    totals = id_c + ot_c + ca_c
    best_i = int(np.argmin(totals))
    for i, tot in enumerate(totals):
        weight = "bold" if i == best_i else "normal"
        ax2.text(i, tot + 120, f"{tot:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight=weight)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax2.set_ylabel("Simulated weekly cost (weighted minutes)", fontsize=10)
    ax2.set_title("Decision Value in DES (Kleinberg et al.)", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, float(totals.max()) * 1.15)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Layer 2: Value of Information — Forecast Accuracy vs Theatre Operating Cost", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_layer2_voi.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Layer 2 results and plot to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
