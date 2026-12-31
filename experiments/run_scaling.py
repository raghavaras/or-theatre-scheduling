"""Tiny scaling check: LP bound and randomized sampling (1 s) solve time for 1x, 2x and 4x suites.

Rooms and weekly case volume are scaled together (6, 12, 24 rooms); the room-specialty pattern
of the base suite is repeated. Booking: OPS q70.
"""
from __future__ import annotations

import csv
import time
from dataclasses import replace
from pathlib import Path

from theatre.bounds import solve_lp_bound
from theatre.data import load_german_dataset
from theatre.instance import TheatreConfig, check_schedule, evaluate_planned_schedule, generate_weekly_instance
from theatre.solvers import solve_random_sampling

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    ds = load_german_dataset(loc="University Clinics")
    base = TheatreConfig()
    rows = []
    for k in (1, 2, 4):
        cfg = replace(base, num_rooms=6 * k, room_specialties=tuple(base.room_specialties) * k)
        for seed in (1, 2, 3):
            inst = generate_weekly_instance(ds, seed=seed, config=cfg)
            q = [ds.procedure_quantile(c.proc_idx, 0.70) for c in inst.cases]
            inst = inst.with_booked_durations(q, "ops_q70")
            t0 = time.perf_counter(); lp = solve_lp_bound(inst); t_lp = time.perf_counter() - t0
            t0 = time.perf_counter(); rs = solve_random_sampling(inst, time_limit_s=1.0, seed=0); t_rs = time.perf_counter() - t0
            check_schedule(inst, rs)
            pc = evaluate_planned_schedule(inst, rs).total_cost
            row = {"scale": k, "rooms": 6 * k, "week_seed": seed, "n_cases": len(inst.cases),
                   "lp_time_s": t_lp, "lp_bound": lp.bound, "rand_time_s": t_rs,
                   "rand_planned_cost": pc, "ratio_to_lp": pc / lp.bound}
            rows.append(row); print(row, flush=True)
    with open(RESULTS / "baseline_scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
