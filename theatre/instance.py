"""Weekly operating-theatre instance generator, schedule representation, and feasibility checker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from theatre.data import GermanDataset, ProcedureClass


@dataclass(frozen=True)
class CostWeights:
    """Explicit cost weights per minute of overtime, cancelled surgery, and idle regular time."""

    overtime: float = 3.0
    cancel: float = 6.0
    idle: float = 1.0


@dataclass(frozen=True)
class TheatreConfig:
    """Explicit operating-theatre parameters (all modelling choices live here)."""

    num_rooms: int = 6
    num_days: int = 5
    session_length: float = 480.0      # 8-hour regular shift (minutes)
    max_planned_overtime: float = 120.0  # hard cap on planned overtime per room-day
    cancel_cutoff: float = 420.0       # DES rule: no new elective case starts after 420 min
    emergency_rate_per_day: float = 1.0  # Poisson emergency arrivals per day across the suite
    target_load_factor: float = 0.90   # target weekly nominal load / weekly capacity
    # Room-specialty eligibility: realistic dedicated/shared equipment in a 6-room university suite
    room_specialties: Tuple[Tuple[str, ...], ...] = (
        ("General", "Gyn & Obstetrics"),
        ("General", "Gyn & Obstetrics"),
        ("General", "Otolaryngology"),
        ("Otolaryngology",),
        ("General", "Trauma"),
        ("Trauma",),
    )

    @property
    def num_room_days(self) -> int:
        return self.num_rooms * self.num_days

    @property
    def weekly_capacity(self) -> float:
        return self.num_rooms * self.num_days * self.session_length

    def eligible_rooms(self, specialty: str) -> List[int]:
        return [r for r, specs in enumerate(self.room_specialties) if specialty in specs]


@dataclass(frozen=True)
class Case:
    """One elective surgical case in a weekly instance."""

    case_id: int
    proc_idx: int
    specialty: str
    patient_type: str
    ops_code: str
    booked_duration: float   # planned patient-in-OR duration (min)
    booked_turnover: float   # planned OR cleaning/turnover after this case (min)
    true_mean: float         # true expected patient-in-OR duration from dataset (min)
    true_var: float          # true variance of patient-in-OR duration (min^2)
    true_cleaning_mean: float


@dataclass
class TheatreInstance:
    """A weekly elective OR scheduling instance."""

    name: str
    seed: int
    config: TheatreConfig
    weights: CostWeights
    cases: List[Case]
    forecast_level: str = "procedure_mean"

    def eligible_room_days(self, case: Case) -> List[Tuple[int, int]]:
        rooms = self.config.eligible_rooms(case.specialty)
        return [(r, d) for d in range(self.config.num_days) for r in rooms]

    def with_booked_durations(
        self,
        booked_durations: Sequence[float],
        forecast_level: str,
        booked_turnovers: Optional[Sequence[float]] = None,
    ) -> "TheatreInstance":
        """Return a copy of this instance with new booked durations (for Layer 2 forecast comparison)."""
        new_cases = []
        for idx, c in enumerate(self.cases):
            bt = float(booked_turnovers[idx]) if booked_turnovers is not None else c.booked_turnover
            new_cases.append(
                Case(
                    case_id=c.case_id,
                    proc_idx=c.proc_idx,
                    specialty=c.specialty,
                    patient_type=c.patient_type,
                    ops_code=c.ops_code,
                    booked_duration=float(booked_durations[idx]),
                    booked_turnover=bt,
                    true_mean=c.true_mean,
                    true_var=c.true_var,
                    true_cleaning_mean=c.true_cleaning_mean,
                )
            )
        return TheatreInstance(
            name=self.name,
            seed=self.seed,
            config=self.config,
            weights=self.weights,
            cases=new_cases,
            forecast_level=forecast_level,
        )


@dataclass
class Schedule:
    """An elective weekly schedule: ordered case_ids per (room, day) plus unscheduled case_ids."""

    room_days: Dict[Tuple[int, int], List[int]]
    unscheduled: List[int] = field(default_factory=list)
    method: str = ""
    solve_time_s: float = 0.0

    def copy(self) -> "Schedule":
        return Schedule(
            room_days={k: list(v) for k, v in self.room_days.items()},
            unscheduled=list(self.unscheduled),
            method=self.method,
            solve_time_s=self.solve_time_s,
        )


@dataclass(frozen=True)
class PlannedMetrics:
    """Deterministic metrics of a schedule under booked durations."""

    total_cost: float
    overtime_min: float
    idle_min: float
    cancelled_min: float
    scheduled_cases: int
    cancelled_cases: int
    utilisation: float
    max_room_overtime: float


def generate_weekly_instance(
    dataset: GermanDataset,
    seed: int = 42,
    config: Optional[TheatreConfig] = None,
    weights: Optional[CostWeights] = None,
    num_cases: Optional[int] = None,
    name: Optional[str] = None,
) -> TheatreInstance:
    """Sample a weekly elective case list from the German University Clinics case-count mix.

    If num_cases is None, draws cases sequentially from the yearly case-count distribution
    until total expected patient-in-OR + cleaning minutes reaches
    config.target_load_factor * config.weekly_capacity.
    """
    cfg = config or TheatreConfig()
    wts = weights or CostWeights()
    rng = np.random.default_rng(seed)

    procs = dataset.procedures
    counts = np.array([p.yearly_cases for p in procs], dtype=float)
    probs = counts / counts.sum()

    target_minutes = cfg.target_load_factor * cfg.weekly_capacity
    cases: List[Case] = []
    acc_minutes = 0.0

    while True:
        if num_cases is not None and len(cases) >= num_cases:
            break
        if num_cases is None and acc_minutes >= target_minutes:
            break
        p_idx = int(rng.choice(len(procs), p=probs))
        p: ProcedureClass = procs[p_idx]
        # Exclude extreme single procedures longer than session + max_planned_overtime
        if p.mean_duration > cfg.session_length + cfg.max_planned_overtime:
            continue
        cases.append(
            Case(
                case_id=len(cases),
                proc_idx=p_idx,
                specialty=p.specialty,
                patient_type=p.patient_type,
                ops_code=p.ops_code,
                booked_duration=p.mean_duration,
                booked_turnover=p.mean_cleaning,
                true_mean=p.mean_duration,
                true_var=p.var_duration,
                true_cleaning_mean=p.mean_cleaning,
            )
        )
        acc_minutes += p.mean_duration + p.mean_cleaning

    return TheatreInstance(
        name=name or f"univ_week_seed{seed}",
        seed=seed,
        config=cfg,
        weights=wts,
        cases=cases,
        forecast_level="procedure_mean",
    )


def evaluate_planned_schedule(instance: TheatreInstance, schedule: Schedule) -> PlannedMetrics:
    """Compute exact deterministic planned cost and metrics under booked durations."""
    cfg = instance.config
    w = instance.weights
    case_map = {c.case_id: c for c in instance.cases}

    overtime_min = 0.0
    idle_min = 0.0
    busy_regular_min = 0.0
    max_ot = 0.0
    scheduled_count = 0

    for r in range(cfg.num_rooms):
        for d in range(cfg.num_days):
            seq = schedule.room_days.get((r, d), [])
            scheduled_count += len(seq)
            if not seq:
                load = 0.0
            else:
                load = sum(case_map[cid].booked_duration for cid in seq) + sum(
                    case_map[cid].booked_turnover for cid in seq[:-1]
                )
            ot = max(0.0, load - cfg.session_length)
            idle = max(0.0, cfg.session_length - load)
            overtime_min += ot
            idle_min += idle
            busy_regular_min += min(load, cfg.session_length)
            if ot > max_ot:
                max_ot = ot

    cancelled_min = sum(case_map[cid].booked_duration for cid in schedule.unscheduled)
    total_cost = (
        w.overtime * overtime_min
        + w.idle * idle_min
        + w.cancel * cancelled_min
    )
    return PlannedMetrics(
        total_cost=total_cost,
        overtime_min=overtime_min,
        idle_min=idle_min,
        cancelled_min=cancelled_min,
        scheduled_cases=scheduled_count,
        cancelled_cases=len(schedule.unscheduled),
        utilisation=busy_regular_min / cfg.weekly_capacity,
        max_room_overtime=max_ot,
    )


def check_schedule(instance: TheatreInstance, schedule: Schedule, check_overtime_cap: bool = True) -> None:
    """Independent feasibility checker. Raises AssertionError on any violation."""
    cfg = instance.config
    case_map = {c.case_id: c for c in instance.cases}
    seen: List[int] = []

    for (r, d), seq in schedule.room_days.items():
        assert 0 <= r < cfg.num_rooms, f"Invalid room {r}"
        assert 0 <= d < cfg.num_days, f"Invalid day {d}"
        eligible_specs = set(cfg.room_specialties[r])
        load = 0.0
        for pos, cid in enumerate(seq):
            assert cid in case_map, f"Unknown case_id {cid}"
            c = case_map[cid]
            assert c.specialty in eligible_specs, (
                f"Case {cid} ({c.specialty}) ineligible for room {r} ({eligible_specs})"
            )
            seen.append(cid)
            load += c.booked_duration
            if pos < len(seq) - 1:
                load += c.booked_turnover
        if check_overtime_cap:
            assert load <= cfg.session_length + cfg.max_planned_overtime + 1e-6, (
                f"Room-day {(r, d)} load {load:.2f} exceeds cap {cfg.session_length + cfg.max_planned_overtime:.2f}"
            )

    for cid in schedule.unscheduled:
        assert cid in case_map, f"Unknown unscheduled case_id {cid}"
        seen.append(cid)

    assert len(seen) == len(set(seen)), "Duplicate case_id in schedule"
    assert set(seen) == set(case_map.keys()), (
        f"Case set mismatch: missing={set(case_map.keys()) - set(seen)}, extra={set(seen) - set(case_map.keys())}"
    )
