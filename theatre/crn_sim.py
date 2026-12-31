"""Common-random-numbers (CRN) SimPy evaluation of weekly schedules.

Identical dynamics to theatre.simulator (same SimPy processes, priorities, cancellation cutoff,
emergency assignment), but every random quantity is drawn in advance and keyed by
(replication, case) or (replication, day), so all schedules of a given week see identical
realised durations and identical emergency arrivals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import simpy

from theatre.data import GermanDataset, MAIN_STAGES
from theatre.instance import Schedule, TheatreInstance


@dataclass
class CRNDraws:
    case_dur: Dict[int, np.ndarray]
    case_clean: Dict[int, np.ndarray]
    emerg: List[List[List[Tuple[float, str, float, float]]]]  # [rep][day] -> (arrival, specialty, dur, clean)
    n_reps: int


@dataclass
class CRNResult:
    cost: np.ndarray
    overtime: np.ndarray
    idle: np.ndarray
    cancelled_min: np.ndarray
    cancelled_cases: np.ndarray
    utilisation: np.ndarray


def make_crn_draws(instance: TheatreInstance, dataset: GermanDataset, n_reps: int = 500, seed: int = 1000) -> CRNDraws:
    cfg = instance.config
    rng = np.random.default_rng(seed)
    case_dur: Dict[int, np.ndarray] = {}
    case_clean: Dict[int, np.ndarray] = {}
    for c in instance.cases:
        p = dataset.procedures[c.proc_idx]
        dur = np.zeros(n_reps)
        for st in MAIN_STAGES:
            dur += p.stages[st].sample(rng, size=n_reps)
        case_dur[c.case_id] = dur
        case_clean[c.case_id] = p.cleaning.sample(rng, size=n_reps)

    emerg_idx = [i for i, p in enumerate(dataset.procedures)
                 if p.specialty in ("Trauma", "General") and p.patient_type == "inpatient"]
    wts = np.array([dataset.procedures[i].yearly_cases for i in emerg_idx], dtype=float)
    probs = wts / wts.sum()
    emerg = []
    for _ in range(n_reps):
        days = []
        for _d in range(cfg.num_days):
            n_em = int(rng.poisson(cfg.emergency_rate_per_day)) if cfg.emergency_rate_per_day > 0 else 0
            arr = sorted(float(x) for x in rng.uniform(0.0, cfg.cancel_cutoff, size=n_em))
            lst = []
            for a in arr:
                p = dataset.procedures[emerg_idx[int(rng.choice(len(emerg_idx), p=probs))]]
                dur = sum(float(p.stages[st].sample(rng)) for st in MAIN_STAGES)
                clean = float(p.cleaning.sample(rng))
                lst.append((a, p.specialty, dur, clean))
            days.append(lst)
        emerg.append(days)
    return CRNDraws(case_dur, case_clean, emerg, n_reps)


def _one_week(instance: TheatreInstance, schedule: Schedule, draws: CRNDraws, rep: int):
    cfg = instance.config
    w = instance.weights
    case_map = {c.case_id: c for c in instance.cases}
    tot_ot = tot_idle = tot_busy = 0.0
    canc_min = 0.0
    canc_cases = 0
    planned_min = sum(case_map[cid].true_mean for cid in schedule.unscheduled)
    planned_n = len(schedule.unscheduled)

    for d in range(cfg.num_days):
        env = simpy.Environment()
        rooms = [simpy.PriorityResource(env, capacity=1) for _ in range(cfg.num_rooms)]
        room_end = [0.0] * cfg.num_rooms
        room_busy = [0.0] * cfg.num_rooms

        def run_room(r, seq):
            nonlocal canc_min, canc_cases
            for pos, cid in enumerate(seq):
                c = case_map[cid]
                with rooms[r].request(priority=1) as req:
                    yield req
                    if float(env.now) > cfg.cancel_cutoff:
                        canc_min += c.true_mean
                        canc_cases += 1
                        continue
                    dur = float(draws.case_dur[cid][rep])
                    clean = float(draws.case_clean[cid][rep])
                    yield env.timeout(dur)
                    if pos < len(seq) - 1:
                        yield env.timeout(clean)
                        room_busy[r] += dur + clean
                    else:
                        room_busy[r] += dur
                    room_end[r] = float(env.now)

        def run_emergencies():
            lst = draws.emerg[rep][d]
            last_t = 0.0
            for (arr_t, spec, dur, clean) in lst:
                yield env.timeout(arr_t - last_t)
                last_t = arr_t
                elig = cfg.eligible_rooms(spec)
                chosen = min(elig, key=lambda r: (rooms[r].count + len(rooms[r].queue), room_end[r]))

                def handle(r, dur, clean):
                    with rooms[r].request(priority=0) as req:
                        yield req
                        yield env.timeout(dur + clean)
                        room_busy[r] += dur + clean
                        room_end[r] = max(room_end[r], float(env.now))

                env.process(handle(chosen, dur, clean))

        for r in range(cfg.num_rooms):
            seq = schedule.room_days.get((r, d), [])
            if seq:
                env.process(run_room(r, seq))
        env.process(run_emergencies())
        env.run()
        for r in range(cfg.num_rooms):
            e = room_end[r]
            tot_ot += max(0.0, e - cfg.session_length)
            tot_idle += max(0.0, cfg.session_length - e)
            tot_busy += min(room_busy[r], cfg.session_length)

    cmin = planned_min + canc_min
    cost = w.overtime * tot_ot + w.idle * tot_idle + w.cancel * cmin
    return cost, tot_ot, tot_idle, cmin, planned_n + canc_cases, tot_busy / cfg.weekly_capacity


def simulate_crn(instance: TheatreInstance, schedule: Schedule, draws: CRNDraws) -> CRNResult:
    rows = [_one_week(instance, schedule, draws, rep) for rep in range(draws.n_reps)]
    a = np.array(rows, dtype=float)
    return CRNResult(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5])
