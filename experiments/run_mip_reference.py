"""Exact MIP reference (HiGHS) for the weekly planning problem, base week seed 42, OPS-mean booking
(the booking used in the Layer 1 anytime comparison), cold and warm-started from randomized sampling."""
from __future__ import annotations

import csv
from pathlib import Path

from theatre.bounds import solve_lp_bound
from theatre.crn_sim import make_crn_draws, simulate_crn
from theatre.data import load_german_dataset
from theatre.instance import check_schedule, evaluate_planned_schedule, generate_weekly_instance
from theatre.mip import solve_mip
from theatre.solvers import sequence_room_days, solve_random_sampling

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    ds = load_german_dataset(loc="University Clinics")
    inst = generate_weekly_instance(ds, seed=42)  # default booking = OPS mean
    lp = solve_lp_bound(inst)
    rs = solve_random_sampling(inst, time_limit_s=1.0, seed=0)
    draws = make_crn_draws(inst, ds, n_reps=500, seed=1000)
    rows = []
    for start in ("cold", "warm"):
        for tl in (1.0, 10.0, 60.0, 300.0):
            m = solve_mip(inst, tl, warm_start=rs if start == "warm" else None)
            row = {"start": start, "time_limit_s": tl, "objective": m.objective, "best_bound": m.best_bound,
                   "mip_gap": m.mip_gap, "status": m.status, "optimal": m.optimal, "solve_time_s": m.solve_time_s,
                   "lp_bound": lp.bound}
            if m.schedule is not None:
                sc = sequence_room_days(inst, m.schedule, "svf")
                check_schedule(inst, sc)
                row["planned_cost_svf"] = evaluate_planned_schedule(inst, sc).total_cost
                if tl == 60.0:
                    r = simulate_crn(inst, sc, draws)
                    row.update({"sim_cost": float(r.cost.mean()), "sim_overtime": float(r.overtime.mean()),
                                "sim_cancelled_cases": float(r.cancelled_cases.mean()),
                                "sim_cancelled_min": float(r.cancelled_min.mean()),
                                "sim_idle": float(r.idle.mean()), "sim_util": float(r.utilisation.mean())})
            rows.append(row)
            print(row, flush=True)
    r = simulate_crn(inst, sequence_room_days(inst, rs, "svf"), draws)
    print("randomized sampling 1 s sim cost", float(r.cost.mean()), "planned", evaluate_planned_schedule(inst, rs).total_cost)
    keys = []
    for row in rows:
        for k in row:
            if k not in keys: keys.append(k)
    with open(RESULTS / "baseline_mip_reference.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
