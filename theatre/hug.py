"""HUG-scale weekly instance generator.

Calibration (public HUG figures, see README):
  * 29 adult operating rooms (HUG, inaugurated 2025).
  * About 31,000 operations in 2025 (31,149 key figures / 31,291 annual report),
    i.e. about 120 per working day and about 600 per week.
  * Case-level HUG data are not public: durations and the specialty mix come from the
    German University Clinics data (4 specialties), and the case mix is an assumption.

Case volume. 600 cases with German university-clinic durations (about 149 min per case
including cleaning) need about 128% of the 29-room weekly capacity, whereas the small
instance targeted 90%. The generator therefore fixes the NUMBER of candidate cases and
reports the resulting load. Two volumes are studied:
  * 600 candidate cases: the HUG weekly volume (overloaded with German durations);
  * 420 candidate cases: about 600 x 29/41, the share of HUG's 41 rooms that are adult
    rooms, which gives about the 90% load of the small instance.

Rooms. Rooms are dedicated to one specialty. Splitting them in proportion to the case
COUNT (ENT 12, General 8, Trauma 5, Gyn 4) starves general surgery, whose cases are about
twice as long as ENT cases. The default split is therefore proportional to each specialty's
share of operating MINUTES (General 12, ENT 9, Trauma 5, Gyn 3); the case-count split is
kept as a sensitivity option.
Emergency arrivals are scaled with the number of rooms: 1.0/day * 29/6 = 4.833/day.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional

from theatre.data import GermanDataset
from theatre.instance import CostWeights, TheatreConfig, TheatreInstance, generate_weekly_instance

HUG_ROOMS = 29
HUG_CASES_PER_WEEK = 600
HUG_LOAD_MATCHED_CASES = 420
BASE_ROOMS = 6
BASE_EMERGENCY_RATE = 1.0


def allocate_rooms(shares: Dict[str, float], num_rooms: int) -> Dict[str, int]:
    """Largest-remainder allocation of rooms to specialties, at least one room each."""
    raw = {s: shares[s] * num_rooms for s in shares}
    alloc = {s: max(1, int(raw[s])) for s in shares}
    while sum(alloc.values()) < num_rooms:
        s = max(shares, key=lambda k: raw[k] - alloc[k])
        alloc[s] += 1
    while sum(alloc.values()) > num_rooms:
        s = max((k for k in shares if alloc[k] > 1), key=lambda k: alloc[k] - raw[k])
        alloc[s] -= 1
    return alloc


def specialty_shares(dataset: GermanDataset, by: str = "minutes") -> Dict[str, float]:
    tot: Dict[str, float] = defaultdict(float)
    for p in dataset.procedures:
        if by == "minutes":
            tot[p.specialty] += (p.mean_duration + p.mean_cleaning) * p.yearly_cases
        elif by == "cases":
            tot[p.specialty] += p.yearly_cases
        else:
            raise ValueError(by)
    s = sum(tot.values())
    return {k: v / s for k, v in tot.items()}


def hug_room_specialties(dataset: GermanDataset, num_rooms: int = HUG_ROOMS,
                         split: str = "minutes") -> tuple:
    alloc = allocate_rooms(specialty_shares(dataset, split), num_rooms)
    rooms: List[tuple] = []
    for s in sorted(alloc):
        rooms.extend([(s,)] * alloc[s])
    return tuple(rooms)


def hug_config(dataset: GermanDataset, num_rooms: int = HUG_ROOMS, split: str = "minutes") -> TheatreConfig:
    return replace(
        TheatreConfig(),
        num_rooms=num_rooms,
        emergency_rate_per_day=BASE_EMERGENCY_RATE * num_rooms / BASE_ROOMS,
        room_specialties=hug_room_specialties(dataset, num_rooms, split),
    )


def generate_hug_week(
    dataset: GermanDataset,
    seed: int = 1,
    num_cases: int = HUG_CASES_PER_WEEK,
    num_rooms: int = HUG_ROOMS,
    weights: Optional[CostWeights] = None,
    split: str = "minutes",
) -> TheatreInstance:
    cfg = hug_config(dataset, num_rooms, split)
    return generate_weekly_instance(dataset, seed=seed, config=cfg, weights=weights,
                                    num_cases=num_cases, name=f"hug_week_seed{seed}")


def nominal_load(inst: TheatreInstance) -> float:
    """Expected patient-in-OR + cleaning minutes divided by weekly regular capacity."""
    tot = sum(c.true_mean + c.true_cleaning_mean for c in inst.cases)
    return tot / inst.config.weekly_capacity
