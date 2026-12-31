"""Common-sense baseline vs our method, ablation, exact MIP reference, and scaling check.

Baseline ("current practice"): waiting-list order (seeded random order), first fit into the
earliest eligible room-day within the regular 480-min session, overtime cap only if nothing
fits, otherwise postponed; booked at the specialty mean; within-day order = waiting-list order.

Our method: per-procedure (OPS) 70% quantile booking + randomized sampling (1 s) +
smallest-variance-first sequencing.

All schedules of a week are evaluated with the same CRN SimPy draws (500 replications).
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from theatre.baseline import reorder_waiting_list, solve_waiting_list_first_fit, waiting_list_order
from theatre.bounds import solve_lp_bound
from theatre.crn_sim import make_crn_draws, simulate_crn
from theatre.data import load_german_dataset
from theatre.instance import check_schedule, evaluate_planned_schedule, generate_weekly_instance
from theatre.mip import solve_mip
from theatre.solvers import sequence_room_days, solve_random_sampling, solve_randomized_rollout

RESULTS = Path(__file__).resolve().parent.parent / "results"
WEEKS = list(range(1, 11))
N_REPS = 500
BUDGET = 1.0


def book(inst, ds, level):
    if level == "specialty_mean":
        sm = ds.specialty_mean_durations()
        vals = [sm[c.specialty] for c in inst.cases]
    elif level == "ops_mean":
        vals = [c.true_mean for c in inst.cases]
    elif level == "ops_q70":
        vals = [ds.procedure_quantile(c.proc_idx, 0.70) for c in inst.cases]
    else:
        raise ValueError(level)
    return inst.with_booked_durations(vals, level)


def metrics(inst, sched, draws):
    check_schedule(inst, sched)
    r = simulate_crn(inst, sched, draws)
    pm = evaluate_planned_schedule(inst, sched)
    return {
        "overtime_min": float(r.overtime.mean()),
        "cancelled_cases": float(r.cancelled_cases.mean()),
        "cancelled_min": float(r.cancelled_min.mean()),
        "idle_min": float(r.idle.mean()),
        "utilisation": float(r.utilisation.mean()),
        "cost": float(r.cost.mean()),
        "planned_cost": pm.total_cost,
        "planned_cancelled": len(sched.unscheduled),
    }


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t_all = time.perf_counter()
    ds = load_german_dataset(loc="University Clinics")
    rows = []
    mip_rows = []
    for wk in WEEKS:
        inst0 = generate_weekly_instance(ds, seed=wk)
        draws = make_crn_draws(inst0, ds, n_reps=N_REPS, seed=5000 + wk)
        order = waiting_list_order(inst0, seed=900 + wk)
        scheds = {}

        i_spec = book(inst0, ds, "specialty_mean")
        i_mean = book(inst0, ds, "ops_mean")
        i_q70 = book(inst0, ds, "ops_q70")

        scheds["baseline_specialty_mean"] = solve_waiting_list_first_fit(i_spec, 900 + wk)
        scheds["baseline_ops_mean"] = solve_waiting_list_first_fit(i_mean, 900 + wk)
        scheds["wl_q70"] = solve_waiting_list_first_fit(i_q70, 900 + wk)

        lp = solve_lp_bound(i_q70)
        rs = solve_random_sampling(i_q70, time_limit_s=BUDGET, seed=0)
        ro = solve_randomized_rollout(i_q70, time_limit_s=BUDGET, seed=0)
        # randomized outputs are already SVF-sequenced; assignment-only keeps waiting-list order
        scheds["rand_q70_wlorder"] = reorder_waiting_list(rs, order)
        scheds["rand_q70_svf"] = sequence_room_days(i_q70, rs, "svf")
        scheds["rollout_q70_svf"] = sequence_room_days(i_q70, ro, "svf")
        scheds["rand_q70_lvf"] = sequence_room_days(i_q70, rs, "lvf")

        insts = {
            "baseline_specialty_mean": i_spec, "baseline_ops_mean": i_mean, "wl_q70": i_q70,
            "rand_q70_wlorder": i_q70, "rand_q70_svf": i_q70, "rollout_q70_svf": i_q70, "rand_q70_lvf": i_q70,
        }

        # exact MIP reference on the q70 planning problem, warm-started from randomized sampling
        for tl in (1.0, 10.0, 60.0):
            m = solve_mip(i_q70, tl, warm_start=rs)
            mip_rows.append({
                "week_seed": wk, "booking": "ops_q70", "start": "warm", "time_limit_s": tl,
                "objective": m.objective, "best_bound": m.best_bound, "mip_gap": m.mip_gap,
                "status": m.status, "optimal": m.optimal, "solve_time_s": m.solve_time_s,
                "lp_bound": lp.bound,
            })
            if tl == 60.0 and m.schedule is not None:
                scheds["mip60_q70_svf"] = sequence_room_days(i_q70, m.schedule, "svf")
                insts["mip60_q70_svf"] = i_q70

        for name, sc in scheds.items():
            inst = insts[name]
            mt = metrics(inst, sc, draws)
            lb = solve_lp_bound(inst).bound
            rows.append({"week_seed": wk, "n_cases": len(inst0.cases), "method": name,
                         "lp_bound": lb, "ratio_to_lp": mt["planned_cost"] / lb, **mt})
        print(f"week {wk}: " + " | ".join(
            f"{n}={metrics(insts[n], s, draws)['cost']:.0f}" for n, s in scheds.items()), flush=True)

    write_csv(RESULTS / "baseline_weeks.csv", rows)
    write_csv(RESULTS / "baseline_mip_weeks.csv", mip_rows)

    # aggregate
    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    keys = ["overtime_min", "cancelled_cases", "cancelled_min", "idle_min", "utilisation", "cost", "planned_cost", "ratio_to_lp"]
    agg = []
    base_cost = {r["week_seed"]: r["cost"] for r in rows if r["method"] == "baseline_specialty_mean"}
    for m in methods:
        rs_ = [r for r in rows if r["method"] == m]
        row = {"method": m, "n_weeks": len(rs_)}
        for k in keys:
            v = np.array([r[k] for r in rs_])
            row[f"{k}_mean"] = float(v.mean())
            row[f"{k}_sd"] = float(v.std(ddof=1))
            row[f"{k}_min"] = float(v.min())
            row[f"{k}_max"] = float(v.max())
        imp = np.array([100.0 * (base_cost[r["week_seed"]] - r["cost"]) / base_cost[r["week_seed"]] for r in rs_])
        row["cost_improvement_vs_baseline_pct_mean"] = float(imp.mean())
        row["cost_improvement_vs_baseline_pct_sd"] = float(imp.std(ddof=1))
        row["cost_improvement_vs_baseline_pct_min"] = float(imp.min())
        row["cost_improvement_vs_baseline_pct_max"] = float(imp.max())
        row["weeks_better_than_baseline"] = int((imp > 0).sum())
        agg.append(row)
    write_csv(RESULTS / "baseline_summary.csv", agg)

    # ablation decomposition (mean simulated cost across weeks)
    chain = ["baseline_specialty_mean", "baseline_ops_mean", "wl_q70", "rand_q70_wlorder", "rand_q70_svf"]
    mean_cost = {a["method"]: a["cost_mean"] for a in agg}
    total_gain = mean_cost[chain[0]] - mean_cost[chain[-1]]
    abl = []
    labels = {
        ("baseline_specialty_mean", "baseline_ops_mean"): "booking: specialty mean -> OPS mean",
        ("baseline_ops_mean", "wl_q70"): "booking: OPS mean -> OPS q70",
        ("baseline_specialty_mean", "wl_q70"): "booking: specialty mean -> OPS q70 (combined)",
        ("wl_q70", "rand_q70_wlorder"): "assignment: waiting-list first fit -> randomized (1 s)",
        ("rand_q70_wlorder", "rand_q70_svf"): "sequencing: waiting-list order -> smallest-variance-first",
    }
    for a, b in zip(chain[:-1], chain[1:]):
        g = mean_cost[a] - mean_cost[b]
        abl.append({"step": labels[(a, b)], "from": a, "to": b, "cost_before": mean_cost[a],
                    "cost_after": mean_cost[b], "gain": g, "share_of_total_gain_pct": 100.0 * g / total_gain})
    g = mean_cost["baseline_specialty_mean"] - mean_cost["wl_q70"]
    abl.insert(2, {"step": labels[("baseline_specialty_mean", "wl_q70")], "from": "baseline_specialty_mean", "to": "wl_q70",
                   "cost_before": mean_cost["baseline_specialty_mean"], "cost_after": mean_cost["wl_q70"],
                   "gain": g, "share_of_total_gain_pct": 100.0 * g / total_gain})
    write_csv(RESULTS / "baseline_ablation.csv", abl)

    for a in agg:
        print(f"{a['method']:26s} cost={a['cost_mean']:8.1f} sd={a['cost_sd']:6.1f} "
              f"OT={a['overtime_min_mean']:6.1f} canc={a['cancelled_cases_mean']:5.2f} ({a['cancelled_min_mean']:6.1f}m) "
              f"idle={a['idle_min_mean']:6.1f} util={a['utilisation_mean']*100:4.1f}% "
              f"impr={a['cost_improvement_vs_baseline_pct_mean']:5.1f}% [{a['cost_improvement_vs_baseline_pct_min']:.1f},{a['cost_improvement_vs_baseline_pct_max']:.1f}] "
              f"ratio={a['ratio_to_lp_mean']:.3f}")
    for a in abl:
        print(a)
    print("elapsed", time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
