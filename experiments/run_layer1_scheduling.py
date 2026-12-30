"""Layer 1 experiment: LP certificates, anytime solver comparison, and 500-rep SimPy DES."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from theatre.bounds import solve_lp_bound
from theatre.data import load_german_dataset
from theatre.instance import check_schedule, evaluate_planned_schedule, generate_weekly_instance
from theatre.simulator import simulate_schedule
from theatre.solvers import (
    sequence_room_days,
    solve_cpsat,
    solve_ffd,
    solve_lp_randomized_rounding,
    solve_lpt,
    solve_lvl,
    solve_random_sampling,
    solve_randomized_rollout,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ds = load_german_dataset(loc="University Clinics")
    inst = generate_weekly_instance(ds, seed=42)
    lp = solve_lp_bound(inst)
    print(f"Instance: {inst.name} | cases={len(inst.cases)} | weekly_cap={inst.config.weekly_capacity:.0f} min")
    print(f"HiGHS LP lower bound: {lp.bound:.2f} (solved in {lp.solve_time_s*1000:.1f} ms, status={lp.status})")

    budgets = [0.05, 0.2, 0.5, 1.0, 2.0, 5.0]
    seeds = [0, 1, 2, 3, 4]

    budget_rows = []

    # Deterministic baselines
    det_schedules = {}
    for name, fn in [("ffd", solve_ffd), ("lpt", solve_lpt), ("lvl", solve_lvl)]:
        sc = fn(inst)
        check_schedule(inst, sc)
        m = evaluate_planned_schedule(inst, sc)
        det_schedules[name] = sc
        for b in budgets:
            budget_rows.append(
                {
                    "method": name,
                    "budget_s": b,
                    "seed": 0,
                    "planned_cost": m.total_cost,
                    "lp_bound": lp.bound,
                    "ratio_to_lp": m.total_cost / lp.bound,
                    "overtime_min": m.overtime_min,
                    "idle_min": m.idle_min,
                    "cancelled_min": m.cancelled_min,
                    "solve_time_s": sc.solve_time_s,
                }
            )
        print(f"  {name:16s}: cost={m.total_cost:7.2f} (ratio={m.total_cost/lp.bound:.4f}, time={sc.solve_time_s*1000:.1f} ms)")

    # Randomized methods across budgets & seeds
    best_at_1s = {}
    for method_name, solver_fn in [
        ("random_sampling", lambda b, s: solve_random_sampling(inst, time_limit_s=b, seed=s)),
        ("lp_rounding", lambda b, s: solve_lp_randomized_rounding(inst, time_limit_s=b, seed=s, lp_result=lp)),
        ("rollout", lambda b, s: solve_randomized_rollout(inst, time_limit_s=b, seed=s)),
    ]:
        for b in budgets:
            costs = []
            best_sc = None
            best_c = float("inf")
            for s in (seeds if b <= 1.0 else seeds[:3]):
                sc = solver_fn(b, s)
                check_schedule(inst, sc)
                m = evaluate_planned_schedule(inst, sc)
                costs.append(m.total_cost)
                if m.total_cost < best_c:
                    best_c = m.total_cost
                    best_sc = sc
                budget_rows.append(
                    {
                        "method": method_name,
                        "budget_s": b,
                        "seed": s,
                        "planned_cost": m.total_cost,
                        "lp_bound": lp.bound,
                        "ratio_to_lp": m.total_cost / lp.bound,
                        "overtime_min": m.overtime_min,
                        "idle_min": m.idle_min,
                        "cancelled_min": m.cancelled_min,
                        "solve_time_s": sc.solve_time_s,
                    }
                )
            if abs(b - 1.0) < 1e-9:
                best_at_1s[method_name] = best_sc
            print(
                f"  {method_name:16s} @ {b:4.2f}s: min={min(costs):7.2f} med={np.median(costs):7.2f} "
                f"ratio_med={np.median(costs)/lp.bound:.4f}"
            )

    # CP-SAT (cold and warm-started, 1 core)
    warm_seed_sched = solve_random_sampling(inst, time_limit_s=0.1, seed=0)
    for b in budgets:
        sc_cold = solve_cpsat(inst, time_limit_s=b, num_workers=1)
        check_schedule(inst, sc_cold)
        m_cold = evaluate_planned_schedule(inst, sc_cold)
        budget_rows.append(
            {
                "method": "cpsat_1core",
                "budget_s": b,
                "seed": 0,
                "planned_cost": m_cold.total_cost,
                "lp_bound": lp.bound,
                "ratio_to_lp": m_cold.total_cost / lp.bound,
                "overtime_min": m_cold.overtime_min,
                "idle_min": m_cold.idle_min,
                "cancelled_min": m_cold.cancelled_min,
                "solve_time_s": sc_cold.solve_time_s,
            }
        )
        if abs(b - 1.0) < 1e-9:
            best_at_1s["cpsat_1core"] = sc_cold

        sc_warm = solve_cpsat(inst, time_limit_s=b, num_workers=1, warm_start=warm_seed_sched)
        check_schedule(inst, sc_warm)
        m_warm = evaluate_planned_schedule(inst, sc_warm)
        budget_rows.append(
            {
                "method": "cpsat_warm_1core",
                "budget_s": b,
                "seed": 0,
                "planned_cost": m_warm.total_cost,
                "lp_bound": lp.bound,
                "ratio_to_lp": m_warm.total_cost / lp.bound,
                "overtime_min": m_warm.overtime_min,
                "idle_min": m_warm.idle_min,
                "cancelled_min": m_warm.cancelled_min,
                "solve_time_s": sc_warm.solve_time_s,
            }
        )
        if abs(b - 1.0) < 1e-9:
            best_at_1s["cpsat_warm_1core"] = sc_warm

        print(
            f"  cpsat_1core      @ {b:4.2f}s: cost={m_cold.total_cost:7.2f} (ratio={m_cold.total_cost/lp.bound:.4f}, method={sc_cold.method}) | "
            f"warm={m_warm.total_cost:7.2f} (ratio={m_warm.total_cost/lp.bound:.4f})"
        )

    # Save budget CSV
    with open(RESULTS_DIR / "layer1_budgets.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(budget_rows[0].keys()))
        writer.writeheader()
        writer.writerows(budget_rows)

    # 500-replication SimPy DES evaluation of each method's schedule (at 1.0s budget) + LVF ablation
    eval_list = [
        ("ffd", det_schedules["ffd"]),
        ("lpt_lvf_ablation", sequence_room_days(inst, det_schedules["lpt"], rule="lvf")),
        ("lvl_svf", det_schedules["lvl"]),
        ("random_sampling_1s", best_at_1s["random_sampling"]),
        ("lp_rounding_1s", best_at_1s["lp_rounding"]),
        ("rollout_1s", best_at_1s["rollout"]),
        ("cpsat_1core_1s", best_at_1s["cpsat_1core"]),
        ("cpsat_warm_1s", best_at_1s["cpsat_warm_1core"]),
    ]

    sim_rows = []
    print("\n=== 500-Replication SimPy DES (planned vs realised) ===")
    for label, sc in eval_list:
        pm = evaluate_planned_schedule(inst, sc)
        sim = simulate_schedule(inst, sc, ds, n_replications=500, seed=1000)
        row = {
            "method": label,
            "planned_cost": pm.total_cost,
            "lp_bound": lp.bound,
            "ratio_to_lp": pm.total_cost / lp.bound,
            "planned_ot_min": pm.overtime_min,
            "planned_idle_min": pm.idle_min,
            "planned_cancel_min": pm.cancelled_min,
            "sim_mean_cost": sim.mean_cost,
            "sim_std_cost": sim.std_cost,
            "sim_p90_cost": sim.p90_cost,
            "sim_p95_cost": sim.p95_cost,
            "sim_mean_ot_min": sim.mean_overtime,
            "sim_p90_ot_min": sim.p90_overtime,
            "sim_mean_idle_min": sim.mean_idle,
            "sim_mean_cancel_min": sim.mean_cancelled_min,
            "sim_mean_cancel_cases": sim.mean_cancelled_cases,
            "sim_mean_util": sim.mean_utilisation,
            "sim_mean_emerg": sim.mean_emergencies,
        }
        sim_rows.append(row)
        print(
            f"  {label:20s} | plan={pm.total_cost:7.1f} (x{pm.total_cost/lp.bound:.3f}) | "
            f"sim_cost={sim.mean_cost:7.1f} (p90={sim.p90_cost:7.1f}) | "
            f"ot={sim.mean_overtime:5.1f}m canc={sim.mean_cancelled_min:5.1f}m ({sim.mean_cancelled_cases:.2f} cases) "
            f"idle={sim.mean_idle:6.1f}m util={sim.mean_utilisation*100:.1f}%"
        )

    with open(RESULTS_DIR / "layer1_sim.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sim_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sim_rows)

    with open(RESULTS_DIR / "layer1_summary.json", "w") as f:
        json.dump(
            {
                "instance": inst.name,
                "num_cases": len(inst.cases),
                "lp_bound": lp.bound,
                "lp_solve_time_s": lp.solve_time_s,
                "sim_rows": sim_rows,
            },
            f,
            indent=2,
        )

    # Colour plot: Planned cost vs wall-clock budget (no box plots!)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    styles = {
        "ffd": ("#94a3b8", "--", "o", "FFD (greedy)"),
        "lvl": ("#64748b", ":", "s", "LVL / LPT (greedy)"),
        "random_sampling": ("#2563eb", "-", "o", "Random sampling + LS (median)"),
        "lp_rounding": ("#059669", "-", "^", "LP randomized rounding + LS (median)"),
        "rollout": ("#d97706", "-", "D", "Randomized rollout (median)"),
        "cpsat_1core": ("#dc2626", "-", "x", "CP-SAT (1 core, cold)"),
        "cpsat_warm_1core": ("#7c3aed", "-", "P", "CP-SAT (1 core, warm-started)"),
    }
    for m_key, (color, ls, mk, lbl) in styles.items():
        ys = []
        xs = []
        for b in budgets:
            vals = [r["planned_cost"] for r in budget_rows if r["method"] == m_key and abs(r["budget_s"] - b) < 1e-9]
            if vals:
                med = float(np.median(vals))
                if med < 20000:  # exclude unfeasible cold-start spikes if any
                    xs.append(b)
                    ys.append(med)
        if xs:
            ax.plot(xs, ys, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, label=lbl)

    ax.axhline(lp.bound, color="#0f172a", linestyle="-.", linewidth=1.8, label=f"HiGHS LP lower bound ({lp.bound:.1f})")
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b:g}s" for b in budgets])
    ax.set_xlabel("Wall-clock budget (single core, log scale)", fontsize=10.5)
    ax.set_ylabel("Planned weekly cost (weighted minutes)", fontsize=10.5)
    ax.set_title("Layer 1: Anytime Planned Cost vs HiGHS LP Lower Bound", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, frameon=True, loc="center left", bbox_to_anchor=(0.01, 0.48))
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_layer1_anytime.png")
    plt.close(fig)
    print(f"Saved Layer 1 results and plot to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
