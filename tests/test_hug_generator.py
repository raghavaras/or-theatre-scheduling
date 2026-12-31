"""Tests for the HUG-scale instance generator."""

from __future__ import annotations

from collections import Counter

import pytest

from theatre.data import load_german_dataset
from theatre.hug import (
    HUG_CASES_PER_WEEK,
    allocate_rooms,
    generate_hug_week,
    hug_room_specialties,
    nominal_load,
)
from theatre.instance import check_schedule
from theatre.solvers import solve_ffd


@pytest.fixture(scope="module")
def dataset():
    return load_german_dataset(loc="University Clinics")


def test_allocate_rooms_largest_remainder():
    shares = {"A": 0.5, "B": 0.3, "C": 0.2}
    alloc = allocate_rooms(shares, 10)
    assert sum(alloc.values()) == 10
    assert alloc == {"A": 5, "B": 3, "C": 2}
    # every specialty keeps at least one room
    alloc = allocate_rooms({"A": 0.97, "B": 0.02, "C": 0.01}, 5)
    assert sum(alloc.values()) == 5 and min(alloc.values()) >= 1


def test_hug_room_split(dataset):
    rooms = hug_room_specialties(dataset)
    assert len(rooms) == 29
    assert all(len(r) == 1 for r in rooms)  # rooms dedicated to one specialty
    counts = Counter(r[0] for r in rooms)
    assert counts == {"General": 12, "Otolaryngology": 9, "Trauma": 5, "Gyn & Obstetrics": 3}
    by_cases = Counter(r[0] for r in hug_room_specialties(dataset, split="cases"))
    assert by_cases == {"Otolaryngology": 12, "General": 8, "Trauma": 5, "Gyn & Obstetrics": 4}


def test_hug_week_size_and_calibration(dataset):
    inst = generate_hug_week(dataset, seed=1)
    cfg = inst.config
    assert cfg.num_rooms == 29 and cfg.num_days == 5
    assert cfg.weekly_capacity == 29 * 5 * 480
    assert len(inst.cases) == HUG_CASES_PER_WEEK == 600
    assert cfg.emergency_rate_per_day == pytest.approx(1.0 * 29 / 6)
    # 600 cases with German university-clinic durations exceed capacity (documented calibration caveat)
    assert 1.2 < nominal_load(inst) < 1.35
    # load-matched volume gives about the 90% load of the small instance
    inst420 = generate_hug_week(dataset, seed=1, num_cases=420)
    assert len(inst420.cases) == 420
    assert 0.85 < nominal_load(inst420) < 0.95


def test_hug_week_reproducible_and_seeded(dataset):
    a = generate_hug_week(dataset, seed=3)
    b = generate_hug_week(dataset, seed=3)
    c = generate_hug_week(dataset, seed=4)
    assert [x.proc_idx for x in a.cases] == [x.proc_idx for x in b.cases]
    assert [x.proc_idx for x in a.cases] != [x.proc_idx for x in c.cases]
    specs = Counter(x.specialty for x in a.cases)
    assert set(specs) == {"General", "Gyn & Obstetrics", "Otolaryngology", "Trauma"}


def test_hug_week_cases_have_eligible_rooms_and_feasible_plan(dataset):
    inst = generate_hug_week(dataset, seed=2, num_cases=420)
    for c in inst.cases:
        assert inst.config.eligible_rooms(c.specialty), c.specialty
    sched = solve_ffd(inst)
    check_schedule(inst, sched)
