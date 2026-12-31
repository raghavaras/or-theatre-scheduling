"""Unit and integration tests for the operating-theatre scheduling package."""

from __future__ import annotations

import numpy as np
import pytest

from theatre.bounds import solve_lp_bound
from theatre.data import MAIN_STAGES, load_german_dataset
from theatre.instance import (
    CostWeights,
    Schedule,
    TheatreConfig,
    check_schedule,
    evaluate_planned_schedule,
    generate_weekly_instance,
)
from theatre.deviation_analysis import DEFAULT_SYNTHETIC_DEVIATIONS, detect_deviations, rank_deviation_actions
from theatre.simulator import simulate_schedule
from theatre.solvers import (
    solve_cpsat,
    solve_ffd,
    solve_lp_randomized_rounding,
    solve_lpt,
    solve_lvl,
    solve_random_sampling,
    solve_randomized_rollout,
)


@pytest.fixture(scope="module")
def dataset():
    return load_german_dataset(loc="University Clinics")


@pytest.fixture(scope="module")
def weekly_instance(dataset):
    return generate_weekly_instance(dataset, seed=42)


def test_dataset_integrity(dataset):
    assert dataset.loc == "University Clinics"
    assert len(dataset.procedures) == 368
    assert set(dataset.specialties()) == {"General", "Gyn & Obstetrics", "Otolaryngology", "Trauma"}
    assert dataset.total_yearly_cases() == 37111
    for p in dataset.procedures:
        assert set(p.stages.keys()) == set(MAIN_STAGES)
        assert p.mean_duration > 0
        assert p.mean_cleaning > 0


def test_distribution_sampling_matches_expval(dataset):
    rng = np.random.default_rng(123)
    for proc in dataset.procedures[:15]:
        for st in MAIN_STAGES:
            d = proc.stages[st]
            draws = d.sample(rng, size=20000)
            # Within 5% relative tolerance (or 0.5 min)
            assert abs(float(draws.mean()) - d.expval) <= max(0.05 * d.expval, 0.5)


def test_checker_catches_violations(weekly_instance):
    sched = solve_lpt(weekly_instance)
    check_schedule(weekly_instance, sched)

    # 1. Missing case
    bad1 = sched.copy()
    first_rd = next(rd for rd, seq in bad1.room_days.items() if seq)
    removed = bad1.room_days[first_rd].pop()
    with pytest.raises(AssertionError):
        check_schedule(weekly_instance, bad1)

    # 2. Duplicate case
    bad2 = sched.copy()
    bad2.unscheduled.append(removed)
    with pytest.raises(AssertionError):
        check_schedule(weekly_instance, bad2)

    # 3. Ineligible room
    bad3 = sched.copy()
    # Find a Trauma case and move it to room 0 (General, Gyn & Obstetrics only)
    trauma_case = next(c for c in weekly_instance.cases if c.specialty == "Trauma")
    for rd, seq in bad3.room_days.items():
        if trauma_case.case_id in seq:
            seq.remove(trauma_case.case_id)
            break
    if trauma_case.case_id in bad3.unscheduled:
        bad3.unscheduled.remove(trauma_case.case_id)
    bad3.room_days[(0, 0)].append(trauma_case.case_id)
    with pytest.raises(AssertionError):
        check_schedule(weekly_instance, bad3)


def test_lp_bound_below_all_solvers(weekly_instance):
    lp = solve_lp_bound(weekly_instance)
    assert lp.bound > 0

    schedules = [
        solve_ffd(weekly_instance),
        solve_lpt(weekly_instance),
        solve_lvl(weekly_instance),
        solve_random_sampling(weekly_instance, time_limit_s=0.15, seed=1),
        solve_lp_randomized_rounding(weekly_instance, time_limit_s=0.15, seed=1, lp_result=lp),
        solve_randomized_rollout(weekly_instance, time_limit_s=0.15, seed=1),
        solve_cpsat(weekly_instance, time_limit_s=0.5, num_workers=1),
    ]
    for sched in schedules:
        check_schedule(weekly_instance, sched)
        m = evaluate_planned_schedule(weekly_instance, sched)
        assert lp.bound <= m.total_cost + 1e-4, (
            f"LP bound {lp.bound:.4f} exceeded {sched.method} cost {m.total_cost:.4f}"
        )


def test_lp_bound_tight_on_small_instance(dataset):
    cfg = TheatreConfig(
        num_rooms=2,
        num_days=2,
        session_length=480.0,
        room_specialties=(("General", "Gyn & Obstetrics", "Otolaryngology", "Trauma"),) * 2,
    )
    small = generate_weekly_instance(dataset, seed=7, config=cfg, num_cases=10)
    lp = solve_lp_bound(small)
    opt = solve_cpsat(small, time_limit_s=2.0, num_workers=1)
    check_schedule(small, opt)
    opt_cost = evaluate_planned_schedule(small, opt).total_cost
    assert lp.bound <= opt_cost + 1e-3


def test_deterministic_simulator_reproduces_plan(dataset, weekly_instance):
    sched = solve_random_sampling(weekly_instance, time_limit_s=0.15, seed=2)
    check_schedule(weekly_instance, sched)
    planned = evaluate_planned_schedule(weekly_instance, sched)
    sim = simulate_schedule(weekly_instance, sched, dataset, deterministic=True)

    assert abs(sim.mean_overtime - planned.overtime_min) < 1e-6
    assert abs(sim.mean_idle - planned.idle_min) < 1e-6
    assert abs(sim.mean_cancelled_min - planned.cancelled_min) < 1e-6
    assert abs(sim.mean_cost - planned.total_cost) < 1e-6


def test_stochastic_simulator_emergencies_and_pacu(dataset, weekly_instance):
    sched = solve_lpt(weekly_instance)
    sim_no_em = simulate_schedule(
        TheatreInstance_with_em(weekly_instance, 0.0), sched, dataset, n_replications=40, seed=99
    )
    sim_hi_em = simulate_schedule(
        TheatreInstance_with_em(weekly_instance, 2.5), sched, dataset, n_replications=40, seed=99
    )
    assert sim_hi_em.mean_emergencies > 5.0
    assert sim_hi_em.mean_cost > sim_no_em.mean_cost

    # Optional PACU constraint runs cleanly
    sim_pacu = simulate_schedule(weekly_instance, sched, dataset, n_replications=20, seed=99, pacu_beds=4)
    assert sim_pacu.mean_cost > 0


def TheatreInstance_with_em(inst, rate: float):
    from dataclasses import replace
    cfg2 = replace(inst.config, emergency_rate_per_day=rate)
    return replace(inst, config=cfg2)


def test_deviation_detects_all_injected_deviations(dataset, weekly_instance):
    summary, detected = detect_deviations(
        dataset, deviations=DEFAULT_SYNTHETIC_DEVIATIONS, n_observed_cases=3000, seed=2026
    )
    assert summary["overall_excess_min"] > 0
    found_keys = {(d.specialty, d.stage) for d in detected}
    expected_keys = {(d.specialty, d.stage) for d in DEFAULT_SYNTHETIC_DEVIATIONS}
    assert expected_keys.issubset(found_keys), f"Missed deviations: {expected_keys - found_keys}"

    sched = solve_lpt(weekly_instance)
    base_sim, cf_sims, ranked = rank_deviation_actions(
        weekly_instance, sched, dataset, detected, n_replications=50, seed=500
    )
    assert len(ranked) == len(detected)
    assert ranked[0].priority_score > 0
    assert ranked[0].cost_benefit > 0
