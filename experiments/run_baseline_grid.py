"""Forecast x planning-method grid for the ablation (10 weeks, CRN, 500 replications).

Crosses the booking forecast (specialty mean, OPS mean, OPS q70) with the planning method
(waiting-list first fit, randomized sampling 1 s) and the within-day order (waiting-list order,
smallest-variance-first), so that the contribution of booking can be measured both under the
manual rule and under optimized assignment.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from theatre.baseline import reorder_waiting_list, solve_waiting_list_first_fit, waiting_list_order
from theatre.crn_sim import make_crn_draws, simulate_crn
from theatre.data import load_german_dataset
from theatre.instance import check_schedule, generate_weekly_instance
from theatre.solvers import sequence_room_days, solve_random_sampling

RESULTS = Path(__file__).resolve().parent.parent / "results"
WEEKS = list(range(1, 11))


def book(inst, ds, level):
    if level == "specialty_mean":
        sm = ds.specialty_mean_durations(); vals = [sm[c.specialty] for c in inst.cases]
    elif level == "ops_mean":
        vals = [c.true_mean for c in inst.cases]
    else:
        vals = [ds.procedure_quantile(c.proc_idx, 0.70) for c in inst.cases]
    return inst.with_booked_durations(vals, level)


def main():
    ds = load_german_dataset(loc="University Clinics")
    rows = []
    for wk in WEEKS:
        inst0 = generate_weekly_instance(ds, seed=wk)
        draws = make_crn_draws(inst0, ds, n_reps=500, seed=5000 + wk)
        order = waiting_list_order(inst0, seed=900 + wk)
        for level in ("specialty_mean", "ops_mean", "ops_q70"):
            inst = book(inst0, ds, level)
            wl = solve_waiting_list_first_fit(inst, 900 + wk)
            rs = solve_random_sampling(inst, time_limit_s=1.0, seed=0)
            variants = {
                "wl_wlorder": wl,
                "wl_svf": sequence_room_days(inst, wl, "svf"),
                "rand_wlorder": reorder_waiting_list(rs, order),
                "rand_svf": sequence_room_days(inst, rs, "svf"),
            }
            for v, sc in variants.items():
                check_schedule(inst, sc)
                r = simulate_crn(inst, sc, draws)
                rows.append({"week_seed": wk, "booking": level, "planner": v,
                             "overtime_min": float(r.overtime.mean()),
                             "cancelled_cases": float(r.cancelled_cases.mean()),
                             "cancelled_min": float(r.cancelled_min.mean()),
                             "idle_min": float(r.idle.mean()),
                             "utilisation": float(r.utilisation.mean()),
                             "cost": float(r.cost.mean()),
                             "planned_cancelled": len(sc.unscheduled)})
        print("week", wk, "done", flush=True)
    with open(RESULTS / "baseline_grid_weeks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    out = []
    for level in ("specialty_mean", "ops_mean", "ops_q70"):
        for v in ("wl_wlorder", "wl_svf", "rand_wlorder", "rand_svf"):
            sel = [r for r in rows if r["booking"] == level and r["planner"] == v]
            c = np.array([r["cost"] for r in sel])
            out.append({"booking": level, "planner": v, "cost_mean": c.mean(), "cost_sd": c.std(ddof=1),
                        "cost_min": c.min(), "cost_max": c.max(),
                        "overtime_mean": np.mean([r["overtime_min"] for r in sel]),
                        "cancelled_cases_mean": np.mean([r["cancelled_cases"] for r in sel]),
                        "cancelled_min_mean": np.mean([r["cancelled_min"] for r in sel]),
                        "idle_mean": np.mean([r["idle_min"] for r in sel]),
                        "utilisation_mean": np.mean([r["utilisation"] for r in sel]),
                        "planned_cancelled_mean": np.mean([r["planned_cancelled"] for r in sel])})
            print(level, v, round(c.mean(), 1), round(c.std(ddof=1), 1))
    with open(RESULTS / "baseline_grid_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
