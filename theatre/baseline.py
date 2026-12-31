"""Common-sense baseline: waiting-list order, first-fit into the earliest eligible room-day.

Mimics a plausible manual booking rule:
  1. Elective cases are taken in waiting-list order (a seeded random permutation of the week's
     cases, independent of duration).
  2. Each case goes to the earliest eligible room-day (day by day, rooms in index order) whose
     booked load, including the turnover before the new case, stays within the regular session
     (480 min).
  3. If no eligible room-day can take it within the regular session, it goes to the earliest
     eligible room-day where it fits within the planned overtime cap (480 + 120 min).
  4. Otherwise it is postponed (left unscheduled for this week).
  5. Within a room-day, cases are operated in waiting-list order (no variance-based sequencing).
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

from theatre.instance import Schedule, TheatreInstance
from theatre.solvers import _room_load


def waiting_list_order(instance: TheatreInstance, seed: int = 0) -> List[int]:
    rng = np.random.default_rng(seed)
    ids = [c.case_id for c in instance.cases]
    return [int(i) for i in rng.permutation(ids)]


def solve_waiting_list_first_fit(instance: TheatreInstance, order_seed: int = 0) -> Schedule:
    t0 = time.perf_counter()
    cfg = instance.config
    case_map = {c.case_id: c for c in instance.cases}
    cap = cfg.session_length + cfg.max_planned_overtime
    room_days: Dict[Tuple[int, int], List[int]] = {
        (r, d): [] for r in range(cfg.num_rooms) for d in range(cfg.num_days)
    }
    unscheduled: List[int] = []
    order = waiting_list_order(instance, order_seed)
    for cid in order:
        c = case_map[cid]
        eligible = sorted(instance.eligible_room_days(c), key=lambda rd: (rd[1], rd[0]))
        chosen = None
        for rd in eligible:  # regular session
            if _room_load(room_days[rd] + [cid], case_map) <= cfg.session_length + 1e-9:
                chosen = rd
                break
        if chosen is None:  # overtime allowed only if nothing fits in regular time
            for rd in eligible:
                if _room_load(room_days[rd] + [cid], case_map) <= cap + 1e-9:
                    chosen = rd
                    break
        if chosen is None:
            unscheduled.append(cid)
        else:
            room_days[chosen].append(cid)
    sched = Schedule(room_days=room_days, unscheduled=unscheduled, method="waiting_list_first_fit")
    sched.solve_time_s = time.perf_counter() - t0
    return sched


def reorder_waiting_list(schedule: Schedule, order: List[int]) -> Schedule:
    rank = {cid: i for i, cid in enumerate(order)}
    out = schedule.copy()
    for rd, seq in out.room_days.items():
        out.room_days[rd] = sorted(seq, key=lambda cid: rank[cid])
    return out
