"""Exact MIP reference: the planning model of theatre.bounds with x, u, z binary, solved by HiGHS."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import highspy
import numpy as np

from theatre.instance import Schedule, TheatreInstance
from theatre.solvers import sequence_room_days


@dataclass
class MIPResult:
    schedule: Optional[Schedule]
    objective: float
    best_bound: float
    mip_gap: float
    status: str
    optimal: bool
    solve_time_s: float
    warm_started: bool


def solve_mip(
    instance: TheatreInstance,
    time_limit_s: float = 60.0,
    warm_start: Optional[Schedule] = None,
    threads: int = 1,
    seq_rule: str = "svf",
) -> MIPResult:
    t0 = time.perf_counter()
    cfg = instance.config
    w = instance.weights
    cases = instance.cases
    case_map = {c.case_id: c for c in cases}
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", float(time_limit_s))
    inf = highspy.kHighsInf

    x_idx: Dict[Tuple[int, int, int], int] = {}
    z_idx: Dict[Tuple[int, int, int], int] = {}
    u_idx: Dict[int, int] = {}
    ot_idx: Dict[Tuple[int, int], int] = {}
    id_idx: Dict[Tuple[int, int], int] = {}
    col_cost: List[float] = []
    col_lb: List[float] = []
    col_ub: List[float] = []
    integer: List[bool] = []

    def add_col(cost, lb, ub, is_int):
        col_cost.append(cost); col_lb.append(lb); col_ub.append(ub); integer.append(is_int)
        return len(col_cost) - 1

    rd_cases: Dict[Tuple[int, int], List[int]] = {(r, d): [] for r in range(cfg.num_rooms) for d in range(cfg.num_days)}
    for c in cases:
        u_idx[c.case_id] = add_col(w.cancel * c.booked_duration, 0.0, 1.0, True)
        for r, d in instance.eligible_room_days(c):
            x_idx[(c.case_id, r, d)] = add_col(0.0, 0.0, 1.0, True)
            z_idx[(c.case_id, r, d)] = add_col(0.0, 0.0, 1.0, True)
            rd_cases[(r, d)].append(c.case_id)
    for r in range(cfg.num_rooms):
        for d in range(cfg.num_days):
            ot_idx[(r, d)] = add_col(w.overtime, 0.0, cfg.max_planned_overtime, False)
            id_idx[(r, d)] = add_col(w.idle, 0.0, cfg.session_length, False)

    n = len(col_cost)
    h.addCols(n, np.array(col_cost), np.array(col_lb), np.array(col_ub), 0,
              np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([]))
    int_cols = np.array([i for i, f in enumerate(integer) if f], dtype=np.int32)
    h.changeColsIntegrality(len(int_cols), int_cols,
                            np.array([highspy.HighsVarType.kInteger.value] * len(int_cols), dtype=np.uint8))

    row_lb: List[float] = []; row_ub: List[float] = []; starts = [0]; cols: List[int] = []; vals: List[float] = []

    def add_row(c_, v_, lb, ub):
        cols.extend(c_); vals.extend(v_); starts.append(len(cols)); row_lb.append(lb); row_ub.append(ub)

    for c in cases:
        cc = [u_idx[c.case_id]]; vv = [1.0]
        for r, d in instance.eligible_room_days(c):
            cc.append(x_idx[(c.case_id, r, d)]); vv.append(1.0)
        add_row(cc, vv, 1.0, 1.0)
    for (cid, r, d), xi in x_idx.items():
        add_row([z_idx[(cid, r, d)], xi], [1.0, -1.0], -inf, 0.0)
    for r in range(cfg.num_rooms):
        for d in range(cfg.num_days):
            cids = rd_cases[(r, d)]
            if cids:
                zc = [z_idx[(cid, r, d)] for cid in cids]
                add_row(zc, [1.0] * len(zc), 0.0, 1.0)
                for cid in cids:
                    add_row(list(zc) + [x_idx[(cid, r, d)]], [1.0] * len(zc) + [-1.0], 0.0, inf)
            cc = []; vv = []
            for cid in cids:
                c = case_map[cid]
                cc.append(x_idx[(cid, r, d)]); vv.append(c.booked_duration + c.booked_turnover)
                cc.append(z_idx[(cid, r, d)]); vv.append(-c.booked_turnover)
            cc.append(ot_idx[(r, d)]); vv.append(-1.0)
            cc.append(id_idx[(r, d)]); vv.append(1.0)
            add_row(cc, vv, cfg.session_length, cfg.session_length)
    h.addRows(len(row_lb), np.array(row_lb), np.array(row_ub), len(cols),
              np.array(starts[:-1], dtype=np.int32), np.array(cols, dtype=np.int32), np.array(vals))

    if warm_start is not None:
        sol = np.zeros(n)
        where: Dict[int, Tuple[int, int]] = {}
        for rd, seq in warm_start.room_days.items():
            for cid in seq:
                where[cid] = rd
        for c in cases:
            sol[u_idx[c.case_id]] = 0.0 if c.case_id in where else 1.0
        for rd, seq in warm_start.room_days.items():
            r, d = rd
            for k, cid in enumerate(seq):
                if (cid, r, d) in x_idx:
                    sol[x_idx[(cid, r, d)]] = 1.0
                    if k == len(seq) - 1:
                        sol[z_idx[(cid, r, d)]] = 1.0
            load = 0.0
            if seq:
                load = sum(case_map[c].booked_duration for c in seq) + sum(case_map[c].booked_turnover for c in seq[:-1])
            sol[ot_idx[rd]] = max(0.0, load - cfg.session_length)
            sol[id_idx[rd]] = max(0.0, cfg.session_length - load)
        h.setSolution(n, np.arange(n, dtype=np.int32), sol.astype(np.float64))

    h.run()
    elapsed = time.perf_counter() - t0
    info = h.getInfo()
    status = h.modelStatusToString(h.getModelStatus())
    s = h.getSolution()
    sched = None
    obj = float("nan")
    if s.value_valid:
        cv = s.col_value
        room_days: Dict[Tuple[int, int], List[int]] = {(r, d): [] for r in range(cfg.num_rooms) for d in range(cfg.num_days)}
        unsched: List[int] = []
        for c in cases:
            placed = False
            for r, d in instance.eligible_room_days(c):
                if cv[x_idx[(c.case_id, r, d)]] > 0.5:
                    room_days[(r, d)].append(c.case_id); placed = True; break
            if not placed:
                unsched.append(c.case_id)
        sched = Schedule(room_days=room_days, unscheduled=unsched, method="mip", solve_time_s=elapsed)
        sched = sequence_room_days(instance, sched, rule=seq_rule)
        sched.method = "mip"
        obj = float(info.objective_function_value)
    return MIPResult(sched, obj, float(info.mip_dual_bound), float(info.mip_gap), status,
                     status.lower() == "optimal", elapsed, warm_start is not None)
