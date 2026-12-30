"""HiGHS LP lower bound for weekly operating-theatre scheduling.

Exact linear relaxation of the integer room-day assignment problem with exact
last-case turnover handling:
  - x[i, r, d] in [0, 1]: case i assigned to eligible room-day (r, d)
  - z[i, r, d] in [0, 1]: case i is the LAST case in room-day (r, d) (no turnover after it)
  - u[i] in [0, 1]: case i unscheduled (planned-cancelled)
  - O[r, d] in [0, max_planned_overtime], I[r, d] >= 0: overtime and idle time

Every feasible integer schedule satisfies all constraints with equality on L[r, d],
so the LP optimum is a mathematically valid lower bound on the planned cost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import highspy
import numpy as np

from theatre.instance import TheatreInstance


@dataclass
class LPBoundResult:
    """Result of the assignment LP relaxation."""

    bound: float
    solve_time_s: float
    status: str
    # Fractional assignment probabilities: case_id -> list of ((r, d) or None, weight)
    fractional_assign: Dict[int, List[Tuple[Tuple[int, int] | None, float]]]


def solve_lp_bound(instance: TheatreInstance) -> LPBoundResult:
    """Solve the assignment LP relaxation with HiGHS and return the lower bound + fractional solution."""
    t0 = time.perf_counter()
    cfg = instance.config
    w = instance.weights
    cases = instance.cases

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)

    inf = highspy.kHighsInf

    # Index variables
    x_idx: Dict[Tuple[int, int, int], int] = {}
    z_idx: Dict[Tuple[int, int, int], int] = {}
    u_idx: Dict[int, int] = {}
    ot_idx: Dict[Tuple[int, int], int] = {}
    id_idx: Dict[Tuple[int, int], int] = {}

    col_cost: List[float] = []
    col_lb: List[float] = []
    col_ub: List[float] = []

    def add_col(cost: float, lb: float, ub: float) -> int:
        idx = len(col_cost)
        col_cost.append(cost)
        col_lb.append(lb)
        col_ub.append(ub)
        return idx

    # Eligible (case, room, day) variables
    rd_cases: Dict[Tuple[int, int], List[int]] = {
        (r, d): [] for r in range(cfg.num_rooms) for d in range(cfg.num_days)
    }

    for c in cases:
        u_idx[c.case_id] = add_col(w.cancel * c.booked_duration, 0.0, 1.0)
        for r, d in instance.eligible_room_days(c):
            x_idx[(c.case_id, r, d)] = add_col(0.0, 0.0, 1.0)
            z_idx[(c.case_id, r, d)] = add_col(0.0, 0.0, 1.0)
            rd_cases[(r, d)].append(c.case_id)

    for r in range(cfg.num_rooms):
        for d in range(cfg.num_days):
            ot_idx[(r, d)] = add_col(w.overtime, 0.0, cfg.max_planned_overtime)
            id_idx[(r, d)] = add_col(w.idle, 0.0, cfg.session_length)

    num_cols = len(col_cost)
    h.addCols(
        num_cols,
        np.array(col_cost, dtype=np.double),
        np.array(col_lb, dtype=np.double),
        np.array(col_ub, dtype=np.double),
        0,
        np.array([], dtype=np.int32),
        np.array([], dtype=np.int32),
        np.array([], dtype=np.double),
    )

    # Build rows in CSR format
    row_lb: List[float] = []
    row_ub: List[float] = []
    row_starts: List[int] = [0]
    row_cols: List[int] = []
    row_vals: List[float] = []

    def add_row(cols: List[int], vals: List[float], lb: float, ub: float) -> None:
        row_cols.extend(cols)
        row_vals.extend(vals)
        row_starts.append(len(row_cols))
        row_lb.append(lb)
        row_ub.append(ub)

    case_map = {c.case_id: c for c in cases}

    # 1. Each case either assigned to one eligible room-day or unscheduled
    for c in cases:
        cols = [u_idx[c.case_id]]
        vals = [1.0]
        for r, d in instance.eligible_room_days(c):
            cols.append(x_idx[(c.case_id, r, d)])
            vals.append(1.0)
        add_row(cols, vals, 1.0, 1.0)

    # 2. z[i,r,d] <= x[i,r,d]
    for (cid, r, d), xi in x_idx.items():
        zi = z_idx[(cid, r, d)]
        add_row([zi, xi], [1.0, -1.0], -inf, 0.0)

    # 3. For each room-day:
    #    - sum_i z[i,r,d] <= 1
    #    - sum_i z[i,r,d] >= x[j,r,d]  for each eligible j  (if any case placed, one is last)
    #    - load balance: sum_i (b_i + t_i) x[i,r,d] - sum_i t_i z[i,r,d] - O[r,d] + I[r,d] = H
    for r in range(cfg.num_rooms):
        for d in range(cfg.num_days):
            cids = rd_cases[(r, d)]
            if cids:
                z_cols = [z_idx[(cid, r, d)] for cid in cids]
                add_row(z_cols, [1.0] * len(z_cols), 0.0, 1.0)
                for cid in cids:
                    # sum_{k} z[k,r,d] - x[cid,r,d] >= 0
                    cols = list(z_cols) + [x_idx[(cid, r, d)]]
                    vals = [1.0] * len(z_cols) + [-1.0]
                    add_row(cols, vals, 0.0, inf)

            # Load balance
            cols = []
            vals = []
            for cid in cids:
                c = case_map[cid]
                cols.append(x_idx[(cid, r, d)])
                vals.append(c.booked_duration + c.booked_turnover)
                cols.append(z_idx[(cid, r, d)])
                vals.append(-c.booked_turnover)
            cols.append(ot_idx[(r, d)])
            vals.append(-1.0)
            cols.append(id_idx[(r, d)])
            vals.append(1.0)
            add_row(cols, vals, cfg.session_length, cfg.session_length)

    h.addRows(
        len(row_lb),
        np.array(row_lb, dtype=np.double),
        np.array(row_ub, dtype=np.double),
        len(row_cols),
        np.array(row_starts[:-1], dtype=np.int32),
        np.array(row_cols, dtype=np.int32),
        np.array(row_vals, dtype=np.double),
    )

    h.run()
    status = str(h.getModelStatus())
    sol = h.getSolution()
    val = float(h.getObjectiveValue())
    col_vals = sol.col_value

    frac: Dict[int, List[Tuple[Tuple[int, int] | None, float]]] = {}
    for c in cases:
        entries: List[Tuple[Tuple[int, int] | None, float]] = []
        uv = float(col_vals[u_idx[c.case_id]])
        if uv > 1e-9:
            entries.append((None, uv))
        for r, d in instance.eligible_room_days(c):
            xv = float(col_vals[x_idx[(c.case_id, r, d)]])
            if xv > 1e-9:
                entries.append(((r, d), xv))
        frac[c.case_id] = entries

    return LPBoundResult(
        bound=val,
        solve_time_s=time.perf_counter() - t0,
        status=status,
        fractional_assign=frac,
    )
