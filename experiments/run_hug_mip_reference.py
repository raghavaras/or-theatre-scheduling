"""Exact MIP reference (HiGHS, single thread) at HUG scale, week seed 1, OPS-q70 booking
(the booking of the proposed method), cold and warm-started from randomized sampling (1 s).
Also reports the LP bound time and a specialty-decomposed LP bound (rooms are dedicated to one
specialty, so the weekly LP separates exactly into four specialty LPs)."""
from __future__ import annotations

import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

from theatre.bounds import solve_lp_bound
from theatre.crn_sim import make_crn_draws, simulate_crn
from theatre.data import load_german_dataset
from theatre.hug import generate_hug_week
from theatre.instance import check_schedule, evaluate_planned_schedule
from theatre.mip import solve_mip
from theatre.solvers import sequence_room_days, solve_random_sampling

RESULTS = Path(__file__).resolve().parent.parent / "results"


def specialty_decomposed_lp(inst):
    """Sum of LP bounds of the specialty sub-instances (exact when rooms are specialty-dedicated)."""
    t0 = time.perf_counter()
    total = 0.0
    specs = sorted({s for r in inst.config.room_specialties for s in r})
    for sp in specs:
        rooms = [r for r, ss in enumerate(inst.config.room_specialties) if sp in ss]
        idx = {r: k for k, r in enumerate(rooms)}
        cfg = replace(inst.config, num_rooms=len(rooms),
                      room_specialties=tuple(inst.config.room_specialties[r] for r in rooms))
        cases = [replace(c, case_id=k) for k, c in enumerate(c for c in inst.cases if c.specialty == sp)]
        sub = replace(inst, config=cfg, cases=cases)
        total += solve_lp_bound(sub).bound
    return total, time.perf_counter() - t0


def main():
    ds = load_german_dataset(loc="University Clinics")
    volumes = [int(x) for x in sys.argv[1:]] or [600, 420]
    rows = []
    for n in volumes:
        inst0 = generate_hug_week(ds, seed=1, num_cases=n)
        inst = inst0.with_booked_durations([ds.procedure_quantile(c.proc_idx, 0.70) for c in inst0.cases], "ops_q70")
        t = time.perf_counter(); lp = solve_lp_bound(inst); t_lp = time.perf_counter() - t
        dlp, t_dlp = specialty_decomposed_lp(inst)
        t = time.perf_counter(); rs = solve_random_sampling(inst, time_limit_s=1.0, seed=0); t_rs = time.perf_counter() - t
        print(n, "LP", round(lp.bound, 2), "time", round(t_lp, 2), "| decomposed LP", round(dlp, 2),
              "time", round(t_dlp, 2), "| rand", round(evaluate_planned_schedule(inst, rs).total_cost, 2),
              "time", round(t_rs, 2), flush=True)
        draws = make_crn_draws(inst, ds, n_reps=500, seed=5001)
        for start in ("cold", "warm"):
            for tl in (60.0, 300.0):
                m = solve_mip(inst, tl, warm_start=rs if start == "warm" else None)
                row = {"n_cases": n, "week_seed": 1, "booking": "ops_q70", "start": start, "time_limit_s": tl,
                       "objective": m.objective, "best_bound": m.best_bound, "mip_gap": m.mip_gap,
                       "status": m.status, "optimal": m.optimal, "solve_time_s": m.solve_time_s,
                       "lp_bound": lp.bound, "lp_time_s": t_lp, "decomposed_lp_bound": dlp,
                       "decomposed_lp_time_s": t_dlp, "rand_planned_cost": evaluate_planned_schedule(inst, rs).total_cost,
                       "rand_time_s": t_rs}
                if m.schedule is not None:
                    sc = sequence_room_days(inst, m.schedule, "svf")
                    check_schedule(inst, sc)
                    row["planned_cost_svf"] = evaluate_planned_schedule(inst, sc).total_cost
                    r = simulate_crn(inst, sc, draws)
                    row.update({"sim_cost": float(r.cost.mean()), "sim_cancelled_cases": float(r.cancelled_cases.mean()),
                                "sim_util": float(r.utilisation.mean())})
                rows.append(row)
                print(row, flush=True)
        for name, sc in (("randomized 1 s", rs),):
            r = simulate_crn(inst, sequence_room_days(inst, sc, "svf"), draws)
            print(n, name, "sim cost", round(float(r.cost.mean()), 1), flush=True)
    keys = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(RESULTS / "hug_mip_reference.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
