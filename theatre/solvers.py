"""Planning solvers for weekly operating-theatre scheduling.

Includes:
  - Deterministic greedy/dispatch rules: FFD, LPT, LVL (longest-variance-last sequencing)
  - Randomized methods with LP certificates:
      * random_sampling (randomized greedy + fast local search)
      * lp_randomized_rounding (HiGHS LP -> randomized rounding + repair + local search)
      * randomized_rollout (rollout of randomized base policy with restarts)
  - Exact reference solver: OR-Tools CP-SAT (single-core or multi-core, optional warm start)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ortools.sat.python import cp_model

from theatre.bounds import LPBoundResult, solve_lp_bound
from theatre.instance import (
    Case,
    Schedule,
    TheatreInstance,
    evaluate_planned_schedule,
)


def _room_load(seq: Sequence[int], case_map: Dict[int, Case]) -> float:
    if not seq:
        return 0.0
    return sum(case_map[cid].booked_duration for cid in seq) + sum(
        case_map[cid].booked_turnover for cid in seq[:-1]
    )


def _room_cost(load: float, session_length: float, w_ot: float, w_idle: float) -> float:
    if load >= session_length:
        return w_ot * (load - session_length)
    return w_idle * (session_length - load)


def sequence_room_days(
    instance: TheatreInstance,
    schedule: Schedule,
    rule: str = "svf",
) -> Schedule:
    """Re-order cases within each room-day according to a sequencing rule.

    Rules:
      - 'svf' (smallest-variance-first / longest-variance-last): low-variance cases first
        so high-variance surgeries sit at the end of the day and cannot cascade delays.
      - 'lvf' (largest-variance-first): ablation baseline.
      - 'lpt' (longest-booked-duration-first).
      - 'spt' (shortest-booked-duration-first).
    Note: re-ordering can slightly change the last-case turnover (which is omitted),
    so we only keep a re-ordering if it stays within max_planned_overtime.
    """
    case_map = {c.case_id: c for c in instance.cases}
    cap = instance.config.session_length + instance.config.max_planned_overtime
    out = schedule.copy()
    for rd, seq in out.room_days.items():
        if len(seq) <= 1:
            continue
        if rule == "svf":
            cand = sorted(seq, key=lambda cid: (case_map[cid].true_var, case_map[cid].booked_duration))
        elif rule == "lvf":
            cand = sorted(seq, key=lambda cid: (-case_map[cid].true_var, -case_map[cid].booked_duration))
        elif rule == "lpt":
            cand = sorted(seq, key=lambda cid: -case_map[cid].booked_duration)
        elif rule == "spt":
            cand = sorted(seq, key=lambda cid: case_map[cid].booked_duration)
        else:
            raise ValueError(f"Unknown sequencing rule: {rule}")
        if _room_load(cand, case_map) <= cap + 1e-6:
            out.room_days[rd] = cand
    return out


def _empty_room_days(instance: TheatreInstance) -> Dict[Tuple[int, int], List[int]]:
    return {
        (r, d): []
        for r in range(instance.config.num_rooms)
        for d in range(instance.config.num_days)
    }


def _incremental_insert_cost(
    seq: List[int],
    case: Case,
    case_map: Dict[int, Case],
    session_length: float,
    max_load: float,
    w_ot: float,
    w_idle: float,
) -> Optional[float]:
    """Return marginal cost of appending case to seq, or None if it exceeds max_load."""
    old_load = _room_load(seq, case_map)
    added = case.booked_duration + (case_map[seq[-1]].booked_turnover if seq else 0.0)
    new_load = old_load + added
    if new_load > max_load + 1e-9:
        return None
    return _room_cost(new_load, session_length, w_ot, w_idle) - _room_cost(
        old_load, session_length, w_ot, w_idle
    )


def solve_ffd(instance: TheatreInstance, seq_rule: str = "svf") -> Schedule:
    """First-Fit Decreasing: sort cases by booked duration descending, place in first eligible room-day
    that fits within regular session length (else least-loaded eligible room-day within overtime cap)."""
    t0 = time.perf_counter()
    cfg = instance.config
    w = instance.weights
    case_map = {c.case_id: c for c in instance.cases}
    max_load = cfg.session_length + cfg.max_planned_overtime

    room_days = _empty_room_days(instance)
    loads = {rd: 0.0 for rd in room_days}
    unscheduled: List[int] = []

    ordered = sorted(instance.cases, key=lambda c: -c.booked_duration)
    for c in ordered:
        eligible = instance.eligible_room_days(c)
        chosen: Optional[Tuple[int, int]] = None
        for rd in eligible:
            seq = room_days[rd]
            added = c.booked_duration + (case_map[seq[-1]].booked_turnover if seq else 0.0)
            if loads[rd] + added <= cfg.session_length + 1e-9:
                chosen = rd
                break
        if chosen is None:
            best_rd = None
            best_delta = w.cancel * c.booked_duration
            for rd in eligible:
                delta = _incremental_insert_cost(
                    room_days[rd], c, case_map, cfg.session_length, max_load, w.overtime, w.idle
                )
                if delta is not None and delta < best_delta:
                    best_delta = delta
                    best_rd = rd
            chosen = best_rd

        if chosen is None:
            unscheduled.append(c.case_id)
        else:
            seq = room_days[chosen]
            added = c.booked_duration + (case_map[seq[-1]].booked_turnover if seq else 0.0)
            seq.append(c.case_id)
            loads[chosen] += added

    sched = Schedule(room_days=room_days, unscheduled=unscheduled, method="ffd")
    sched = sequence_room_days(instance, sched, rule=seq_rule)
    sched.solve_time_s = time.perf_counter() - t0
    return sched


def solve_lpt(instance: TheatreInstance, seq_rule: str = "svf") -> Schedule:
    """Longest Processing Time first, assigning each case to the eligible room-day with
    minimum marginal planned cost (or cancelling if all exceed cancellation cost)."""
    t0 = time.perf_counter()
    cfg = instance.config
    w = instance.weights
    case_map = {c.case_id: c for c in instance.cases}
    max_load = cfg.session_length + cfg.max_planned_overtime

    room_days = _empty_room_days(instance)
    unscheduled: List[int] = []

    ordered = sorted(instance.cases, key=lambda c: -c.booked_duration)
    for c in ordered:
        best_rd: Optional[Tuple[int, int]] = None
        best_delta = w.cancel * c.booked_duration
        for rd in instance.eligible_room_days(c):
            delta = _incremental_insert_cost(
                room_days[rd], c, case_map, cfg.session_length, max_load, w.overtime, w.idle
            )
            if delta is not None and delta < best_delta:
                best_delta = delta
                best_rd = rd
        if best_rd is None:
            unscheduled.append(c.case_id)
        else:
            room_days[best_rd].append(c.case_id)

    sched = Schedule(room_days=room_days, unscheduled=unscheduled, method="lpt")
    sched = sequence_room_days(instance, sched, rule=seq_rule)
    sched.solve_time_s = time.perf_counter() - t0
    return sched


def solve_lvl(instance: TheatreInstance) -> Schedule:
    """Longest-Variance-Last: LPT cost-aware assignment with explicit smallest-variance-first
    (longest-variance-last) sequencing inside each room-day."""
    sched = solve_lpt(instance, seq_rule="svf")
    sched.method = "lvl"
    return sched


def _polish_schedule(
    instance: TheatreInstance,
    schedule: Schedule,
    max_iters: int = 200,
    deadline: Optional[float] = None,
) -> Schedule:
    """Fast deterministic local search (single-case moves + pairwise swaps) on planned cost."""
    cfg = instance.config
    w = instance.weights
    case_map = {c.case_id: c for c in instance.cases}
    max_load = cfg.session_length + cfg.max_planned_overtime
    eligible_map = {c.case_id: set(instance.eligible_room_days(c)) for c in instance.cases}

    room_days = {rd: list(seq) for rd, seq in schedule.room_days.items()}
    unscheduled = list(schedule.unscheduled)
    rds = list(room_days.keys())

    def rload(rd: Tuple[int, int]) -> float:
        return _room_load(room_days[rd], case_map)

    def rcost(load: float) -> float:
        return _room_cost(load, cfg.session_length, w.overtime, w.idle)

    loads = {rd: rload(rd) for rd in rds}

    for _ in range(max_iters):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        improved = False

        # 1. Try inserting unscheduled cases into any eligible room-day
        for cid in list(unscheduled):
            c = case_map[cid]
            best_rd = None
            best_gain = 1e-6
            for rd in eligible_map[cid]:
                seq = room_days[rd]
                new_seq = seq + [cid]
                nl = _room_load(new_seq, case_map)
                if nl > max_load + 1e-9:
                    continue
                gain = w.cancel * c.booked_duration - (rcost(nl) - rcost(loads[rd]))
                if gain > best_gain:
                    best_gain = gain
                    best_rd = rd
            if best_rd is not None:
                unscheduled.remove(cid)
                room_days[best_rd].append(cid)
                loads[best_rd] = rload(best_rd)
                improved = True

        # 2. Single-case moves between room-days (prioritise overtime rooms)
        over_rds = [rd for rd in rds if loads[rd] > cfg.session_length + 1e-6]
        under_rds = [rd for rd in rds if loads[rd] < cfg.session_length - 1e-6]
        src_rds = over_rds + [rd for rd in rds if rd not in over_rds]

        for rd1 in src_rds:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            seq1 = room_days[rd1]
            if not seq1:
                continue
            for idx1, cid in enumerate(list(seq1)):
                rem1 = seq1[:idx1] + seq1[idx1 + 1 :]
                l1_new = _room_load(rem1, case_map)
                delta1 = rcost(l1_new) - rcost(loads[rd1])

                best_rd2 = None
                best_delta = -1e-6
                targets = [rd for rd in under_rds if rd in eligible_map[cid] and rd != rd1]
                targets += [rd for rd in eligible_map[cid] if rd != rd1 and rd not in under_rds]
                for rd2 in targets:
                    seq2 = room_days[rd2]
                    l2_new = _room_load(seq2 + [cid], case_map)
                    if l2_new > max_load + 1e-9:
                        continue
                    delta = delta1 + (rcost(l2_new) - rcost(loads[rd2]))
                    if delta < best_delta:
                        best_delta = delta
                        best_rd2 = rd2
                if best_rd2 is not None:
                    room_days[rd1] = rem1
                    loads[rd1] = l1_new
                    room_days[best_rd2].append(cid)
                    loads[best_rd2] = rload(best_rd2)
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # 3. Pairwise swaps between overtime and under-loaded room-days
        for rd1 in over_rds:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            seq1 = room_days[rd1]
            for rd2 in under_rds:
                seq2 = room_days[rd2]
                if not seq2:
                    continue
                for i1, c1 in enumerate(seq1):
                    if rd2 not in eligible_map[c1]:
                        continue
                    for i2, c2 in enumerate(seq2):
                        if rd1 not in eligible_map[c2]:
                            continue
                        nseq1 = seq1[:i1] + [c2] + seq1[i1 + 1 :]
                        nseq2 = seq2[:i2] + [c1] + seq2[i2 + 1 :]
                        nl1 = _room_load(nseq1, case_map)
                        nl2 = _room_load(nseq2, case_map)
                        if nl1 > max_load + 1e-9 or nl2 > max_load + 1e-9:
                            continue
                        delta = (rcost(nl1) + rcost(nl2)) - (rcost(loads[rd1]) + rcost(loads[rd2]))
                        if delta < -1e-6:
                            room_days[rd1] = nseq1
                            room_days[rd2] = nseq2
                            loads[rd1] = nl1
                            loads[rd2] = nl2
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break

        if not improved:
            break

    out = Schedule(room_days=room_days, unscheduled=unscheduled, method=schedule.method)
    return sequence_room_days(instance, out, rule="svf")


def _randomized_greedy_construct(
    instance: TheatreInstance,
    rng: np.random.Generator,
    temperature: float = 25.0,
) -> Schedule:
    """Construct one randomized schedule: perturbed LPT order + softmax room-day selection."""
    cfg = instance.config
    w = instance.weights
    case_map = {c.case_id: c for c in instance.cases}
    max_load = cfg.session_length + cfg.max_planned_overtime

    room_days = _empty_room_days(instance)
    unscheduled: List[int] = []

    keys = [c.booked_duration * float(rng.uniform(0.75, 1.25)) for c in instance.cases]
    order = [instance.cases[i] for i in np.argsort(keys)[::-1]]

    for c in order:
        cands: List[Tuple[Optional[Tuple[int, int]], float]] = [(None, w.cancel * c.booked_duration)]
        for rd in instance.eligible_room_days(c):
            delta = _incremental_insert_cost(
                room_days[rd], c, case_map, cfg.session_length, max_load, w.overtime, w.idle
            )
            if delta is not None:
                cands.append((rd, delta))

        deltas = np.array([d for _, d in cands], dtype=float)
        min_d = float(deltas.min())
        if len(cands) > 4:
            top_idx = np.argsort(deltas)[:4]
            cands = [cands[i] for i in top_idx]
            deltas = deltas[top_idx]
        logits = -(deltas - min_d) / max(temperature, 1e-3)
        logits = np.clip(logits, -50.0, 0.0)
        probs = np.exp(logits)
        probs /= probs.sum()
        pick = int(rng.choice(len(cands), p=probs))
        chosen_rd = cands[pick][0]
        if chosen_rd is None:
            unscheduled.append(c.case_id)
        else:
            room_days[chosen_rd].append(c.case_id)

    return Schedule(room_days=room_days, unscheduled=unscheduled, method="random_sampling")


def solve_random_sampling(
    instance: TheatreInstance,
    time_limit_s: float = 0.5,
    seed: int = 0,
) -> Schedule:
    """Randomized sampling + local search within wall-clock budget."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit_s
    rng = np.random.default_rng(seed)

    best = _polish_schedule(instance, solve_lpt(instance), deadline=deadline)
    best_cost = evaluate_planned_schedule(instance, best).total_cost

    while time.perf_counter() < deadline:
        temp = float(rng.choice([10.0, 25.0, 60.0]))
        cand = _randomized_greedy_construct(instance, rng, temperature=temp)
        cand = _polish_schedule(instance, cand, max_iters=60, deadline=deadline)
        cost = evaluate_planned_schedule(instance, cand).total_cost
        if cost < best_cost - 1e-6:
            best = cand
            best_cost = cost

    best.method = "random_sampling"
    best.solve_time_s = time.perf_counter() - t0
    return best


def solve_lp_randomized_rounding(
    instance: TheatreInstance,
    time_limit_s: float = 0.5,
    seed: int = 0,
    lp_result: Optional[LPBoundResult] = None,
) -> Schedule:
    """LP -> randomized rounding -> repair -> local search within wall-clock budget."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit_s
    rng = np.random.default_rng(seed)

    if lp_result is None:
        lp_result = solve_lp_bound(instance)

    cfg = instance.config
    w = instance.weights
    case_map = {c.case_id: c for c in instance.cases}
    max_load = cfg.session_length + cfg.max_planned_overtime

    best = _polish_schedule(instance, solve_lpt(instance), deadline=deadline)
    best_cost = evaluate_planned_schedule(instance, best).total_cost

    ordered_cases = sorted(instance.cases, key=lambda c: -c.booked_duration)

    while time.perf_counter() < deadline:
        room_days = _empty_room_days(instance)
        unscheduled: List[int] = []
        order = list(ordered_cases)
        if rng.random() < 0.5:
            rng.shuffle(order)

        for c in order:
            entries = lp_result.fractional_assign.get(c.case_id, [])
            placed = False
            if entries:
                weights = np.array([max(wt, 0.0) for _, wt in entries], dtype=float)
                s = weights.sum()
                if s > 0:
                    weights /= s
                    pick_idx = int(rng.choice(len(entries), p=weights))
                    target = entries[pick_idx][0]
                    if target is None:
                        unscheduled.append(c.case_id)
                        placed = True
                    else:
                        nl = _room_load(room_days[target] + [c.case_id], case_map)
                        if nl <= max_load + 1e-9:
                            room_days[target].append(c.case_id)
                            placed = True
            if not placed:
                best_rd = None
                best_delta = w.cancel * c.booked_duration
                for rd in instance.eligible_room_days(c):
                    delta = _incremental_insert_cost(
                        room_days[rd], c, case_map, cfg.session_length, max_load, w.overtime, w.idle
                    )
                    if delta is not None and delta < best_delta:
                        best_delta = delta
                        best_rd = rd
                if best_rd is None:
                    unscheduled.append(c.case_id)
                else:
                    room_days[best_rd].append(c.case_id)

        cand = Schedule(room_days=room_days, unscheduled=unscheduled, method="lp_rounding")
        cand = _polish_schedule(instance, cand, max_iters=60, deadline=deadline)
        cost = evaluate_planned_schedule(instance, cand).total_cost
        if cost < best_cost - 1e-6:
            best = cand
            best_cost = cost

    best.method = "lp_rounding"
    best.solve_time_s = time.perf_counter() - t0
    return best


def solve_randomized_rollout(
    instance: TheatreInstance,
    time_limit_s: float = 0.5,
    seed: int = 0,
    rollouts_per_action: int = 2,
    top_k_actions: int = 3,
) -> Schedule:
    """Rollout of a randomized base policy with restarts while wall-clock budget remains."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit_s
    rng = np.random.default_rng(seed)

    cfg = instance.config
    w = instance.weights
    case_map = {c.case_id: c for c in instance.cases}
    max_load = cfg.session_length + cfg.max_planned_overtime

    best = _polish_schedule(instance, solve_lpt(instance), deadline=deadline)
    best_cost = evaluate_planned_schedule(instance, best).total_cost

    def complete_from(
        partial_rd: Dict[Tuple[int, int], List[int]],
        partial_unsched: List[int],
        remaining: List[Case],
    ) -> Tuple[Schedule, float]:
        rd_copy = {k: list(v) for k, v in partial_rd.items()}
        un_copy = list(partial_unsched)
        for c in remaining:
            cands: List[Tuple[Optional[Tuple[int, int]], float]] = [
                (None, w.cancel * c.booked_duration)
            ]
            for rd in instance.eligible_room_days(c):
                delta = _incremental_insert_cost(
                    rd_copy[rd], c, case_map, cfg.session_length, max_load, w.overtime, w.idle
                )
                if delta is not None:
                    cands.append((rd, delta))
            deltas = np.array([d for _, d in cands], dtype=float)
            min_d = float(deltas.min())
            logits = np.clip(-(deltas - min_d) / 15.0, -50.0, 0.0)
            probs = np.exp(logits)
            probs /= probs.sum()
            chosen = cands[int(rng.choice(len(cands), p=probs))][0]
            if chosen is None:
                un_copy.append(c.case_id)
            else:
                rd_copy[chosen].append(c.case_id)
        sc = Schedule(room_days=rd_copy, unscheduled=un_copy, method="rollout")
        return sc, evaluate_planned_schedule(instance, sc).total_cost

    base_order = sorted(instance.cases, key=lambda c: -c.booked_duration)

    while time.perf_counter() < deadline:
        room_days = _empty_room_days(instance)
        unscheduled: List[int] = []
        order = list(base_order)
        if rng.random() < 0.7:
            keys = [c.booked_duration * float(rng.uniform(0.85, 1.15)) for c in order]
            order = [order[i] for i in np.argsort(keys)[::-1]]

        for pos, c in enumerate(order):
            if time.perf_counter() >= deadline:
                break
            actions: List[Tuple[Optional[Tuple[int, int]], float]] = [
                (None, w.cancel * c.booked_duration)
            ]
            for rd in instance.eligible_room_days(c):
                delta = _incremental_insert_cost(
                    room_days[rd], c, case_map, cfg.session_length, max_load, w.overtime, w.idle
                )
                if delta is not None:
                    actions.append((rd, delta))
            actions.sort(key=lambda x: x[1])
            actions = actions[:top_k_actions]

            if len(actions) == 1 or pos >= len(order) - 1:
                chosen = actions[0][0]
            else:
                rem = order[pos + 1 :]
                best_act = actions[0][0]
                best_act_score = float("inf")
                for act, _ in actions:
                    if time.perf_counter() >= deadline:
                        break
                    if act is None:
                        unscheduled.append(c.case_id)
                    else:
                        room_days[act].append(c.case_id)

                    scores = []
                    for _ in range(rollouts_per_action):
                        sc, sc_cost = complete_from(room_days, unscheduled, rem)
                        scores.append(sc_cost)
                        if sc_cost < best_cost - 1e-6:
                            pol = _polish_schedule(instance, sc, max_iters=40, deadline=deadline)
                            pol_cost = evaluate_planned_schedule(instance, pol).total_cost
                            if pol_cost < best_cost - 1e-6:
                                best = pol
                                best_cost = pol_cost
                    avg_score = float(np.mean(scores))
                    if avg_score < best_act_score:
                        best_act_score = avg_score
                        best_act = act

                    if act is None:
                        unscheduled.pop()
                    else:
                        room_days[act].pop()
                chosen = best_act

            if chosen is None:
                unscheduled.append(c.case_id)
            else:
                room_days[chosen].append(c.case_id)

        if len(unscheduled) + sum(len(v) for v in room_days.values()) == len(instance.cases):
            cand = _polish_schedule(
                instance,
                Schedule(room_days=room_days, unscheduled=unscheduled, method="rollout"),
                max_iters=60,
                deadline=deadline,
            )
            cost = evaluate_planned_schedule(instance, cand).total_cost
            if cost < best_cost - 1e-6:
                best = cand
                best_cost = cost

    best.method = "rollout"
    best.solve_time_s = time.perf_counter() - t0
    return best


def solve_cpsat(
    instance: TheatreInstance,
    time_limit_s: float = 2.0,
    num_workers: int = 1,
    warm_start: Optional[Schedule] = None,
    scale: int = 100,
) -> Schedule:
    """OR-Tools CP-SAT exact model (durations scaled by scale, default 0.1-min resolution)."""
    t0 = time.perf_counter()
    cfg = instance.config
    w = instance.weights
    cases = instance.cases

    model = cp_model.CpModel()
    H = int(round(cfg.session_length * scale))
    max_ot = int(round(cfg.max_planned_overtime * scale))

    x: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    z: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    u: Dict[int, cp_model.IntVar] = {}
    ot: Dict[Tuple[int, int], cp_model.IntVar] = {}
    idle: Dict[Tuple[int, int], cp_model.IntVar] = {}

    rd_cases: Dict[Tuple[int, int], List[int]] = {
        (r, d): [] for r in range(cfg.num_rooms) for d in range(cfg.num_days)
    }
    b_int = {c.case_id: int(math.ceil(c.booked_duration * scale)) for c in cases}
    t_int = {c.case_id: int(math.ceil(c.booked_turnover * scale)) for c in cases}

    for c in cases:
        u[c.case_id] = model.NewBoolVar(f"u_{c.case_id}")
        elig = instance.eligible_room_days(c)
        x_vars = []
        for r, d in elig:
            xv = model.NewBoolVar(f"x_{c.case_id}_{r}_{d}")
            zv = model.NewBoolVar(f"z_{c.case_id}_{r}_{d}")
            x[(c.case_id, r, d)] = xv
            z[(c.case_id, r, d)] = zv
            model.Add(zv <= xv)
            rd_cases[(r, d)].append(c.case_id)
            x_vars.append(xv)
        model.Add(sum(x_vars) + u[c.case_id] == 1)

    for r in range(cfg.num_rooms):
        for d in range(cfg.num_days):
            cids = rd_cases[(r, d)]
            ot[(r, d)] = model.NewIntVar(0, max_ot, f"ot_{r}_{d}")
            idle[(r, d)] = model.NewIntVar(0, H, f"idle_{r}_{d}")
            if cids:
                z_sum = sum(z[(cid, r, d)] for cid in cids)
                model.Add(z_sum <= 1)
                for cid in cids:
                    model.Add(z_sum >= x[(cid, r, d)])
                load_expr = sum(
                    (b_int[cid] + t_int[cid]) * x[(cid, r, d)] - t_int[cid] * z[(cid, r, d)]
                    for cid in cids
                )
                model.Add(load_expr - ot[(r, d)] + idle[(r, d)] == H)
            else:
                model.Add(ot[(r, d)] == 0)
                model.Add(idle[(r, d)] == H)

    w_scale = 10
    w_ot_i = int(round(w.overtime * w_scale))
    w_idle_i = int(round(w.idle * w_scale))
    w_cancel_i = int(round(w.cancel * w_scale))

    model.Minimize(
        sum(w_ot_i * ot[(r, d)] + w_idle_i * idle[(r, d)] for r in range(cfg.num_rooms) for d in range(cfg.num_days))
        + sum(w_cancel_i * b_int[c.case_id] * u[c.case_id] for c in cases)
    )

    if warm_start is not None:
        assigned_map: Dict[int, Tuple[int, int]] = {}
        last_map: Dict[Tuple[int, int], int] = {}
        for rd, seq in warm_start.room_days.items():
            for cid in seq:
                assigned_map[cid] = rd
            if seq:
                last_map[rd] = seq[-1]
        for c in cases:
            cid = c.case_id
            is_un = 1 if cid not in assigned_map else 0
            model.AddHint(u[cid], is_un)
            for r, d in instance.eligible_room_days(c):
                model.AddHint(x[(cid, r, d)], 1 if assigned_map.get(cid) == (r, d) else 0)
                model.AddHint(z[(cid, r, d)], 1 if last_map.get((r, d)) == cid else 0)
        for r in range(cfg.num_rooms):
            for d in range(cfg.num_days):
                seq = warm_start.room_days.get((r, d), [])
                if seq:
                    ld = sum(b_int[cid] for cid in seq) + sum(t_int[cid] for cid in seq[:-1])
                else:
                    ld = 0
                model.AddHint(ot[(r, d)], min(max_ot, max(0, ld - H)))
                model.AddHint(idle[(r, d)], max(0, H - ld))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(num_workers)
    solver.parameters.random_seed = 42

    status = solver.Solve(model)
    elapsed = time.perf_counter() - t0

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        room_days = _empty_room_days(instance)
        unscheduled: List[int] = []
        for c in cases:
            cid = c.case_id
            if solver.Value(u[cid]) == 1:
                unscheduled.append(cid)
                continue
            placed = False
            for r, d in instance.eligible_room_days(c):
                if solver.Value(x[(cid, r, d)]) == 1:
                    room_days[(r, d)].append(cid)
                    placed = True
                    break
            if not placed:
                unscheduled.append(cid)
        sched = Schedule(
            room_days=room_days,
            unscheduled=unscheduled,
            method="cpsat_warm" if warm_start is not None else "cpsat",
            solve_time_s=elapsed,
        )
        sched = sequence_room_days(instance, sched, rule="svf")
        if warm_start is not None:
            if evaluate_planned_schedule(instance, warm_start).total_cost < evaluate_planned_schedule(instance, sched).total_cost:
                out = warm_start.copy()
                out.method = "cpsat_warm"
                out.solve_time_s = elapsed
                return out
        return sched

    if warm_start is not None:
        out = warm_start.copy()
        out.method = "cpsat_warm"
        out.solve_time_s = elapsed
        return out
    return Schedule(
        room_days=_empty_room_days(instance),
        unscheduled=[c.case_id for c in cases],
        method="cpsat_nofeas",
        solve_time_s=elapsed,
    )
