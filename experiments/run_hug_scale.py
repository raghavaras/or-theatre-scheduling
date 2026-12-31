"""HUG-scale experiments: baseline vs proposed method, 2^3 ablation grid with Shapley split,
LP-bound and randomized-method runtimes, and the HiGHS MIP reference (warm, 1/10/60 s) on every week.

Instances: theatre.hug.generate_hug_week (29 rooms x 5 days). Two case volumes:
  * 600 candidate cases (HUG volume: about 31,000 operations a year, about 600 a week);
  * 420 candidate cases (load-matched to the small instance, about 90% nominal load).
Protocol as in run_baseline_comparison.py: 10 seeded weeks, 500 CRN replications, sim seed 5000+wk,
waiting-list order seed 900+wk, randomized sampling budget 1 s.
"""
from __future__ import annotations

import csv
import itertools
import sys
import time
from math import factorial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from theatre.baseline import reorder_waiting_list, solve_waiting_list_first_fit, waiting_list_order
from theatre.bounds import solve_lp_bound
from theatre.crn_sim import make_crn_draws, simulate_crn
from theatre.data import load_german_dataset
from theatre.hug import generate_hug_week, nominal_load
from theatre.instance import check_schedule, evaluate_planned_schedule
from theatre.mip import solve_mip
from theatre.solvers import sequence_room_days, solve_random_sampling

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
    else:
        vals = [ds.procedure_quantile(c.proc_idx, 0.70) for c in inst.cases]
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


def run_week(args):
    n_cases, wk = args
    ds = load_german_dataset(loc="University Clinics")
    inst0 = generate_hug_week(ds, seed=wk, num_cases=n_cases)
    draws = make_crn_draws(inst0, ds, n_reps=N_REPS, seed=5000 + wk)
    order = waiting_list_order(inst0, seed=900 + wk)
    booked = {lv: book(inst0, ds, lv) for lv in ("specialty_mean", "ops_mean", "ops_q70")}
    rows, grid, mips, times = [], [], [], []

    scheds = {}
    insts = {}
    scheds["baseline_specialty_mean"] = solve_waiting_list_first_fit(booked["specialty_mean"], 900 + wk)
    insts["baseline_specialty_mean"] = booked["specialty_mean"]
    scheds["baseline_ops_mean"] = solve_waiting_list_first_fit(booked["ops_mean"], 900 + wk)
    insts["baseline_ops_mean"] = booked["ops_mean"]
    iq = booked["ops_q70"]
    scheds["wl_q70"] = solve_waiting_list_first_fit(iq, 900 + wk)
    t = time.perf_counter(); lp = solve_lp_bound(iq); t_lp = time.perf_counter() - t
    t = time.perf_counter(); rs = solve_random_sampling(iq, time_limit_s=BUDGET, seed=0); t_rs = time.perf_counter() - t
    scheds["rand_q70_wlorder"] = reorder_waiting_list(rs, order)
    scheds["rand_q70_svf"] = sequence_room_days(iq, rs, "svf")
    scheds["rand_q70_lvf"] = sequence_room_days(iq, rs, "lvf")
    for k in ("wl_q70", "rand_q70_wlorder", "rand_q70_svf", "rand_q70_lvf"):
        insts[k] = iq

    mip60 = None
    for tl in (1.0, 10.0, 60.0):
        m = solve_mip(iq, tl, warm_start=rs)
        mips.append({"n_cases": n_cases, "week_seed": wk, "booking": "ops_q70", "start": "warm",
                     "time_limit_s": tl, "objective": m.objective, "best_bound": m.best_bound,
                     "mip_gap": m.mip_gap, "status": m.status, "optimal": m.optimal,
                     "solve_time_s": m.solve_time_s, "lp_bound": lp.bound,
                     "rand_planned_cost": evaluate_planned_schedule(iq, rs).total_cost})
        if tl == 60.0 and m.schedule is not None:
            mip60 = sequence_room_days(iq, m.schedule, "svf")
    if mip60 is not None:
        scheds["mip60_q70_svf"] = mip60
        insts["mip60_q70_svf"] = iq

    for name, sc in scheds.items():
        inst = insts[name]
        lb = lp.bound if inst is iq else solve_lp_bound(inst).bound
        rows.append({"n_cases": n_cases, "week_seed": wk, "n_elective": len(inst0.cases),
                     "nominal_load": nominal_load(inst0), "method": name, "lp_bound": lb,
                     "ratio_to_lp": evaluate_planned_schedule(inst, sc).total_cost / lb,
                     **metrics(inst, sc, draws)})

    for lv in ("specialty_mean", "ops_mean", "ops_q70"):
        inst = booked[lv]
        wl = solve_waiting_list_first_fit(inst, 900 + wk)
        r_ = rs if lv == "ops_q70" else solve_random_sampling(inst, time_limit_s=BUDGET, seed=0)
        variants = {
            "wl_wlorder": wl,
            "wl_svf": sequence_room_days(inst, wl, "svf"),
            "rand_wlorder": reorder_waiting_list(r_, order),
            "rand_svf": sequence_room_days(inst, r_, "svf"),
        }
        for v, sc in variants.items():
            mm = metrics(inst, sc, draws)
            grid.append({"n_cases": n_cases, "week_seed": wk, "booking": lv, "planner": v,
                         **{k: mm[k] for k in ("overtime_min", "cancelled_cases", "cancelled_min",
                                               "idle_min", "utilisation", "cost", "planned_cancelled")}})

    times.append({"n_cases": n_cases, "week_seed": wk, "n_elective": len(inst0.cases),
                  "lp_time_s": t_lp, "lp_bound": lp.bound, "rand_time_s": t_rs,
                  "rand_planned_cost": evaluate_planned_schedule(iq, rs).total_cost})
    print(f"cases {n_cases} week {wk}: " + " | ".join(
        f"{n}={metrics(insts[n], s, draws)['cost']:.0f}" for n, s in scheds.items()), flush=True)
    return rows, grid, mips, times


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def shapley(v):
    factors = ["booking", "assignment", "sequencing"]
    out = {}
    for f in factors:
        others = [g for g in factors if g != f]
        s = 0.0
        for k in range(len(others) + 1):
            for S in itertools.combinations(others, k):
                wgt = factorial(k) * factorial(3 - k - 1) / factorial(3)
                s += wgt * (v[frozenset(S)] - v[frozenset(S) | {f}])
        out[f] = s
    return out


def main():
    volumes = [int(x) for x in sys.argv[1:]] or [600, 420]
    jobs = [(n, wk) for n in volumes for wk in WEEKS]
    with Pool(min(8, len(jobs))) as pool:
        res = pool.map(run_week, jobs)
    rows = [r for x in res for r in x[0]]
    grid = [r for x in res for r in x[1]]
    mips = [r for x in res for r in x[2]]
    times = [r for x in res for r in x[3]]
    write_csv(RESULTS / "hug_weeks.csv", rows)
    write_csv(RESULTS / "hug_grid_weeks.csv", grid)
    write_csv(RESULTS / "hug_mip_weeks.csv", mips)
    write_csv(RESULTS / "hug_runtimes.csv", times)

    agg, dec = [], []
    for n in volumes:
        rn = [r for r in rows if r["n_cases"] == n]
        methods = list(dict.fromkeys(r["method"] for r in rn))
        base = {r["week_seed"]: r["cost"] for r in rn if r["method"] == "baseline_specialty_mean"}
        for m in methods:
            sel = [r for r in rn if r["method"] == m]
            row = {"n_cases": n, "method": m, "n_weeks": len(sel), "n_reps": N_REPS}
            for k in ("overtime_min", "cancelled_cases", "cancelled_min", "idle_min", "utilisation",
                      "cost", "planned_cost", "planned_cancelled", "ratio_to_lp"):
                v = np.array([r[k] for r in sel])
                row[k + "_mean"] = float(v.mean()); row[k + "_sd"] = float(v.std(ddof=1))
                row[k + "_min"] = float(v.min()); row[k + "_max"] = float(v.max())
            imp = np.array([100 * (base[r["week_seed"]] - r["cost"]) / base[r["week_seed"]] for r in sel])
            row.update({"improvement_pct_mean": float(imp.mean()), "improvement_pct_sd": float(imp.std(ddof=1)),
                        "improvement_pct_min": float(imp.min()), "improvement_pct_max": float(imp.max()),
                        "weeks_better": int((imp > 0).sum())})
            agg.append(row)
            print(n, f"{m:26s} cost={row['cost_mean']:9.1f} sd={row['cost_sd']:7.1f} OT={row['overtime_min_mean']:7.1f} "
                  f"canc={row['cancelled_cases_mean']:6.2f} ({row['cancelled_min_mean']:7.1f}m) idle={row['idle_min_mean']:7.1f} "
                  f"util={row['utilisation_mean']*100:5.1f}% planned_post={row['planned_cancelled_mean']:6.1f} "
                  f"impr={row['improvement_pct_mean']:5.1f}% [{row['improvement_pct_min']:.1f},{row['improvement_pct_max']:.1f}] "
                  f"better={row['weeks_better']}", flush=True)
        g = [r for r in grid if r["n_cases"] == n]
        v = {}
        for b, a, s in itertools.product((0, 1), repeat=3):
            lv = "ops_q70" if b else "specialty_mean"
            pl = ("rand" if a else "wl") + "_" + ("svf" if s else "wlorder")
            v[frozenset(f for f, on in zip(("booking", "assignment", "sequencing"), (b, a, s)) if on)] = \
                float(np.mean([r["cost"] for r in g if r["booking"] == lv and r["planner"] == pl]))
        sh = shapley(v)
        tot = v[frozenset()] - v[frozenset({"booking", "assignment", "sequencing"})]
        for f, val in sh.items():
            dec.append({"n_cases": n, "factor": f, "shapley_gain": val, "share_pct": 100 * val / tot})
        dec.append({"n_cases": n, "factor": "total", "shapley_gain": tot, "share_pct": 100.0})
        print(n, "grid means", {tuple(sorted(k)): round(x, 1) for k, x in v.items()})
        print(n, "shapley", {k: round(x, 1) for k, x in sh.items()}, "total", round(tot, 1),
              {k: round(100 * x / tot, 1) for k, x in sh.items()})
    write_csv(RESULTS / "hug_summary.csv", agg)
    write_csv(RESULTS / "hug_decomposition.csv", dec)


if __name__ == "__main__":
    main()
