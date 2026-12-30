"""SimPy discrete-event simulation (DES) of weekly operating-theatre schedules under uncertainty.

Models:
  - 5 perioperative patient-in-OR stages (AN induction, Surgical Lead-in, Incision-to-closure,
    Surgical Lead-out, AN emergence) + OR cleaning drawn from the German 2019 Zenodo distributions.
  - Poisson emergency arrivals drawn from University Clinics Trauma/General inpatient distributions;
    emergencies enter the earliest-available eligible room between cases (non-preemptive).
  - Cancellation cutoff rule: an elective case that cannot start by config.cancel_cutoff is cancelled.
  - Optional PACU bed capacity constraint (disabled by default to avoid inventing PACU durations).
  - Exact deterministic mode reproducing planned overtime, idle, and cancellation metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import simpy

from theatre.data import GermanDataset, MAIN_STAGES
from theatre.instance import Case, Schedule, TheatreInstance


@dataclass(frozen=True)
class ReplicationResult:
    """Realised metrics for one simulated week."""

    total_cost: float
    overtime_min: float
    idle_min: float
    cancelled_min: float
    cancelled_cases: int
    planned_cancelled_cases: int
    sim_cancelled_cases: int
    utilisation: float
    emergency_cases: int


@dataclass(frozen=True)
class SimSummary:
    """Summary statistics over n_replications simulated weeks."""

    n_replications: int
    mean_cost: float
    std_cost: float
    p50_cost: float
    p90_cost: float
    p95_cost: float
    mean_overtime: float
    p90_overtime: float
    mean_idle: float
    mean_cancelled_min: float
    mean_cancelled_cases: float
    mean_utilisation: float
    mean_emergencies: float


def _sample_case_duration(
    dataset: GermanDataset,
    proc_idx: int,
    rng: np.random.Generator,
    stage_scales: Optional[Dict[Tuple[str, str], float]] = None,
) -> Tuple[float, float]:
    """Sample (patient_in_or_minutes, cleaning_minutes) for a procedure class."""
    proc = dataset.procedures[proc_idx]
    spec = proc.specialty
    dur = 0.0
    for st in MAIN_STAGES:
        sc = stage_scales.get((spec, st), 1.0) if stage_scales else 1.0
        dur += float(proc.stages[st].sample(rng, scale_factor=sc))
    c_sc = stage_scales.get((spec, "OR cleaning"), 1.0) if stage_scales else 1.0
    clean = float(proc.cleaning.sample(rng, scale_factor=c_sc))
    return dur, clean


def _simulate_one_week(
    instance: TheatreInstance,
    schedule: Schedule,
    dataset: GermanDataset,
    rng: np.random.Generator,
    stage_scales: Optional[Dict[Tuple[str, str], float]] = None,
    deterministic: bool = False,
    pacu_beds: Optional[int] = None,
    pacu_stay_min: float = 45.0,
) -> ReplicationResult:
    """Run one SimPy discrete-event replication of a 5-day operating-theatre week."""
    cfg = instance.config
    w = instance.weights
    case_map: Dict[int, Case] = {c.case_id: c for c in instance.cases}

    emerg_indices = [
        i
        for i, p in enumerate(dataset.procedures)
        if p.specialty in ("Trauma", "General") and p.patient_type == "inpatient"
    ]
    emerg_weights = np.array([dataset.procedures[i].yearly_cases for i in emerg_indices], dtype=float)
    emerg_probs = emerg_weights / emerg_weights.sum()

    total_overtime = 0.0
    total_idle = 0.0
    total_busy_regular = 0.0
    sim_cancelled_min = 0.0
    sim_cancelled_cases = 0
    total_emergencies = 0

    planned_cancelled_cases = len(schedule.unscheduled)
    planned_cancelled_min = sum(
        (case_map[cid].booked_duration if deterministic else case_map[cid].true_mean)
        for cid in schedule.unscheduled
    )

    for d in range(cfg.num_days):
        env = simpy.Environment()
        rooms = [simpy.PriorityResource(env, capacity=1) for _ in range(cfg.num_rooms)]
        pacu = simpy.Resource(env, capacity=pacu_beds) if pacu_beds is not None else None
        room_end_time = [0.0 for _ in range(cfg.num_rooms)]
        room_busy_time = [0.0 for _ in range(cfg.num_rooms)]

        def run_elective_room(r: int, seq: List[int]):
            nonlocal sim_cancelled_min, sim_cancelled_cases
            for pos, cid in enumerate(seq):
                c = case_map[cid]
                with rooms[r].request(priority=1) as req:
                    yield req
                    start = float(env.now)
                    if not deterministic and start > cfg.cancel_cutoff:
                        sim_cancelled_min += c.true_mean
                        sim_cancelled_cases += 1
                        continue

                    if deterministic:
                        dur = c.booked_duration
                        clean = c.booked_turnover
                    else:
                        dur, clean = _sample_case_duration(dataset, c.proc_idx, rng, stage_scales)

                    yield env.timeout(dur)

                    if pacu is not None:
                        with pacu.request() as preq:
                            yield preq
                            def pacu_recovery():
                                yield env.timeout(pacu_stay_min)
                            env.process(pacu_recovery())

                    has_next = pos < len(seq) - 1
                    if has_next:
                        yield env.timeout(clean)
                        room_busy_time[r] += dur + clean
                    else:
                        room_busy_time[r] += dur
                    room_end_time[r] = float(env.now)

        def run_emergencies():
            nonlocal total_emergencies
            if deterministic or cfg.emergency_rate_per_day <= 0.0:
                return
            n_em = int(rng.poisson(cfg.emergency_rate_per_day))
            if n_em == 0:
                return
            arrival_times = sorted(float(x) for x in rng.uniform(0.0, cfg.cancel_cutoff, size=n_em))
            last_t = 0.0
            for arr_t in arrival_times:
                yield env.timeout(arr_t - last_t)
                last_t = arr_t
                e_idx = int(rng.choice(emerg_indices, p=emerg_probs))
                e_spec = dataset.procedures[e_idx].specialty
                elig_rooms = cfg.eligible_rooms(e_spec)
                chosen_r = min(elig_rooms, key=lambda r: (rooms[r].count + len(rooms[r].queue), room_end_time[r]))
                total_emergencies += 1

                def handle_emergency(r: int, p_idx: int):
                    with rooms[r].request(priority=0) as req:
                        yield req
                        dur, clean = _sample_case_duration(dataset, p_idx, rng, stage_scales)
                        yield env.timeout(dur + clean)
                        room_busy_time[r] += dur + clean
                        room_end_time[r] = max(room_end_time[r], float(env.now))

                env.process(handle_emergency(chosen_r, e_idx))

        for r in range(cfg.num_rooms):
            seq = schedule.room_days.get((r, d), [])
            if seq:
                env.process(run_elective_room(r, seq))
        env.process(run_emergencies())
        env.run()

        for r in range(cfg.num_rooms):
            end_t = room_end_time[r]
            ot = max(0.0, end_t - cfg.session_length)
            idle = max(0.0, cfg.session_length - end_t)
            total_overtime += ot
            total_idle += idle
            total_busy_regular += min(room_busy_time[r], cfg.session_length)

    total_cancelled_min = planned_cancelled_min + sim_cancelled_min
    total_cancelled_cases = planned_cancelled_cases + sim_cancelled_cases
    total_cost = (
        w.overtime * total_overtime
        + w.idle * total_idle
        + w.cancel * total_cancelled_min
    )
    return ReplicationResult(
        total_cost=total_cost,
        overtime_min=total_overtime,
        idle_min=total_idle,
        cancelled_min=total_cancelled_min,
        cancelled_cases=total_cancelled_cases,
        planned_cancelled_cases=planned_cancelled_cases,
        sim_cancelled_cases=sim_cancelled_cases,
        utilisation=total_busy_regular / cfg.weekly_capacity,
        emergency_cases=total_emergencies,
    )


def simulate_schedule(
    instance: TheatreInstance,
    schedule: Schedule,
    dataset: GermanDataset,
    n_replications: int = 500,
    seed: int = 1000,
    stage_scales: Optional[Dict[Tuple[str, str], float]] = None,
    deterministic: bool = False,
    pacu_beds: Optional[int] = None,
) -> SimSummary:
    """Run n_replications of the SimPy discrete-event simulator and aggregate summary statistics."""
    rng = np.random.default_rng(seed)
    n_reps = 1 if deterministic else n_replications
    results: List[ReplicationResult] = [
        _simulate_one_week(
            instance=instance,
            schedule=schedule,
            dataset=dataset,
            rng=rng,
            stage_scales=stage_scales,
            deterministic=deterministic,
            pacu_beds=pacu_beds,
        )
        for _ in range(n_reps)
    ]

    costs = np.array([r.total_cost for r in results], dtype=float)
    ots = np.array([r.overtime_min for r in results], dtype=float)
    idles = np.array([r.idle_min for r in results], dtype=float)
    canc_m = np.array([r.cancelled_min for r in results], dtype=float)
    canc_c = np.array([r.cancelled_cases for r in results], dtype=float)
    utils = np.array([r.utilisation for r in results], dtype=float)
    emergs = np.array([r.emergency_cases for r in results], dtype=float)

    return SimSummary(
        n_replications=n_reps,
        mean_cost=float(costs.mean()),
        std_cost=float(costs.std(ddof=1)) if n_reps > 1 else 0.0,
        p50_cost=float(np.quantile(costs, 0.50)),
        p90_cost=float(np.quantile(costs, 0.90)),
        p95_cost=float(np.quantile(costs, 0.95)),
        mean_overtime=float(ots.mean()),
        p90_overtime=float(np.quantile(ots, 0.90)),
        mean_idle=float(idles.mean()),
        mean_cancelled_min=float(canc_m.mean()),
        mean_cancelled_cases=float(canc_c.mean()),
        mean_utilisation=float(utils.mean()),
        mean_emergencies=float(emergs.mean()),
    )
