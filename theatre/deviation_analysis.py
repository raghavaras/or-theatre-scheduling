"""Layer 3: actionable deviation analysis: detection, drill-down, and action ranking.

Inspired by Piatetsky-Shapiro & Matheus (1994), "The Interestingness of Deviations":
  - Compare a hospital's observed surgical process times against external norms
    (the German University Clinics 2019 dataset).
  - Drill down: Overall -> Specialty -> Stage -> Top contributing OPS procedures.
  - Score each detected deviation by:
        priority score = Estimated Benefit (simulated weekly cost saved if restored to norm)
                      * p_success (probability the management intervention succeeds).
  - Run sensitivity analysis across varied cost-weight regimes and success-probability scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from theatre.data import ALL_STAGES, GermanDataset
from theatre.instance import CostWeights, Schedule, TheatreInstance
from theatre.simulator import SimSummary, simulate_schedule


@dataclass(frozen=True)
class SyntheticDeviation:
    """One documented synthetic deviation injected into the test hospital."""

    specialty: str
    stage: str
    scale_factor: float
    action_label: str
    p_success: float


@dataclass(frozen=True)
class DetectedDeviation:
    """A deviation detected by comparing observed hospital data against German norms."""

    specialty: str
    stage: str
    norm_mean_min: float
    obs_mean_min: float
    excess_min: float
    rel_gap_pct: float
    n_obs: int
    top_ops: List[Tuple[str, float, float]]


@dataclass(frozen=True)
class RankedAction:
    """One actionable deviation analysis-ranked management action with counterfactual DES savings."""

    rank: int
    specialty: str
    stage: str
    action_label: str
    excess_min_per_case: float
    rel_gap_pct: float
    overtime_saved_min: float
    cancelled_saved_min: float
    idle_delta_min: float
    cost_benefit: float
    p_success: float
    priority_score: float


DEFAULT_SYNTHETIC_DEVIATIONS: Tuple[SyntheticDeviation, ...] = (
    SyntheticDeviation(
        specialty="General",
        stage="OR cleaning",
        scale_factor=1.80,
        action_label="Parallel OR turnover team (General cleaning)",
        p_success=0.75,
    ),
    SyntheticDeviation(
        specialty="Trauma",
        stage="AN induction",
        scale_factor=1.80,
        action_label="Dedicated anaesthesia induction bay (Trauma)",
        p_success=0.65,
    ),
    SyntheticDeviation(
        specialty="Otolaryngology",
        stage="Surgical Lead-in",
        scale_factor=1.55,
        action_label="Standardised instrument trays (ENT lead-in)",
        p_success=0.60,
    ),
    SyntheticDeviation(
        specialty="General",
        stage="Incision-to-closure",
        scale_factor=1.18,
        action_label="Surgical workflow coaching (General incision-to-closure)",
        p_success=0.25,
    ),
    SyntheticDeviation(
        specialty="Gyn & Obstetrics",
        stage="AN emergence",
        scale_factor=1.70,
        action_label="Standardised emergence protocol (Gyn & Obs)",
        p_success=0.50,
    ),
)


def detect_deviations(
    dataset: GermanDataset,
    deviations: Tuple[SyntheticDeviation, ...] = DEFAULT_SYNTHETIC_DEVIATIONS,
    n_observed_cases: int = 3000,
    seed: int = 2026,
    min_rel_gap_pct: float = 10.0,
    min_excess_min: float = 2.0,
) -> Tuple[Dict[str, float], List[DetectedDeviation]]:
    """Simulate an observed dataset from the synthetic hospital and drill down vs German norms."""
    rng = np.random.default_rng(seed)
    stage_scales: Dict[Tuple[str, str], float] = {
        (d.specialty, d.stage): d.scale_factor for d in deviations
    }

    procs = dataset.procedures
    counts = np.array([p.yearly_cases for p in procs], dtype=float)
    probs = counts / counts.sum()

    sampled_indices = rng.choice(len(procs), size=n_observed_cases, p=probs)

    obs_stage: Dict[Tuple[str, str], List[float]] = {}
    norm_stage: Dict[Tuple[str, str], List[float]] = {}
    obs_ops: Dict[Tuple[str, str, str], List[float]] = {}
    norm_ops: Dict[Tuple[str, str, str], float] = {}

    overall_obs = 0.0
    overall_norm = 0.0
    spec_obs: Dict[str, List[float]] = {}
    spec_norm: Dict[str, List[float]] = {}

    for idx in sampled_indices:
        p = procs[int(idx)]
        spec = p.specialty
        case_obs_total = 0.0
        case_norm_total = 0.0

        for st in ALL_STAGES:
            dist = p.cleaning if st == "OR cleaning" else p.stages[st]
            sc = stage_scales.get((spec, st), 1.0)
            val = float(dist.sample(rng, scale_factor=sc))
            norm_v = dist.expval

            obs_stage.setdefault((spec, st), []).append(val)
            norm_stage.setdefault((spec, st), []).append(norm_v)
            obs_ops.setdefault((spec, st, p.ops_code), []).append(val)
            norm_ops[(spec, st, p.ops_code)] = norm_v

            case_obs_total += val
            case_norm_total += norm_v

        overall_obs += case_obs_total
        overall_norm += case_norm_total
        spec_obs.setdefault(spec, []).append(case_obs_total)
        spec_norm.setdefault(spec, []).append(case_norm_total)

    drilldown_summary: Dict[str, float] = {
        "overall_obs_min": overall_obs / n_observed_cases,
        "overall_norm_min": overall_norm / n_observed_cases,
        "overall_excess_min": (overall_obs - overall_norm) / n_observed_cases,
    }
    for spec in sorted(spec_obs.keys()):
        drilldown_summary[f"{spec}_excess_min"] = float(
            np.mean(spec_obs[spec]) - np.mean(spec_norm[spec])
        )

    detected: List[DetectedDeviation] = []
    for (spec, st), vals in sorted(obs_stage.items()):
        obs_m = float(np.mean(vals))
        norm_m = float(np.mean(norm_stage[(spec, st)]))
        excess = obs_m - norm_m
        rel_gap = 100.0 * excess / max(norm_m, 1e-9)
        if rel_gap >= min_rel_gap_pct and excess >= min_excess_min:
            ops_cands = []
            for (sp2, st2, ops), ovals in obs_ops.items():
                if sp2 == spec and st2 == st and len(ovals) >= 5:
                    om = float(np.mean(ovals))
                    nm = norm_ops[(sp2, st2, ops)]
                    ops_cands.append((ops, om, nm, (om - nm) * len(ovals)))
            ops_cands.sort(key=lambda x: -x[3])
            top_ops = [(o, om, nm) for o, om, nm, _ in ops_cands[:3]]
            detected.append(
                DetectedDeviation(
                    specialty=spec,
                    stage=st,
                    norm_mean_min=norm_m,
                    obs_mean_min=obs_m,
                    excess_min=excess,
                    rel_gap_pct=rel_gap,
                    n_obs=len(vals),
                    top_ops=top_ops,
                )
            )

    detected.sort(key=lambda d: -d.excess_min)
    return drilldown_summary, detected


def rank_deviation_actions(
    instance: TheatreInstance,
    schedule: Schedule,
    dataset: GermanDataset,
    detected: List[DetectedDeviation],
    deviations: Tuple[SyntheticDeviation, ...] = DEFAULT_SYNTHETIC_DEVIATIONS,
    n_replications: int = 500,
    seed: int = 3000,
) -> Tuple[SimSummary, Dict[Tuple[str, str], SimSummary], List[RankedAction]]:
    """Run counterfactual DES for each detected deviation and compute priority rankings."""
    full_scales: Dict[Tuple[str, str], float] = {
        (d.specialty, d.stage): d.scale_factor for d in deviations
    }
    meta_map: Dict[Tuple[str, str], SyntheticDeviation] = {
        (d.specialty, d.stage): d for d in deviations
    }

    baseline_sim = simulate_schedule(
        instance, schedule, dataset,
        n_replications=n_replications, seed=seed, stage_scales=full_scales,
    )

    cf_sims: Dict[Tuple[str, str], SimSummary] = {}
    raw_actions: List[RankedAction] = []

    for det in detected:
        key = (det.specialty, det.stage)
        cf_scales = dict(full_scales)
        cf_scales.pop(key, None)

        cf_sim = simulate_schedule(
            instance, schedule, dataset,
            n_replications=n_replications, seed=seed, stage_scales=cf_scales,
        )
        cf_sims[key] = cf_sim

        ot_saved = baseline_sim.mean_overtime - cf_sim.mean_overtime
        canc_saved = baseline_sim.mean_cancelled_min - cf_sim.mean_cancelled_min
        idle_delta = cf_sim.mean_idle - baseline_sim.mean_idle
        benefit = baseline_sim.mean_cost - cf_sim.mean_cost

        meta = meta_map.get(key)
        label = meta.action_label if meta else f"Restore {det.specialty} {det.stage} to norm"
        p_succ = meta.p_success if meta else 0.50

        raw_actions.append(
            RankedAction(
                rank=0,
                specialty=det.specialty,
                stage=det.stage,
                action_label=label,
                excess_min_per_case=det.excess_min,
                rel_gap_pct=det.rel_gap_pct,
                overtime_saved_min=ot_saved,
                cancelled_saved_min=canc_saved,
                idle_delta_min=idle_delta,
                cost_benefit=benefit,
                p_success=p_succ,
                priority_score=benefit * p_succ,
            )
        )

    raw_actions.sort(key=lambda a: -a.priority_score)
    ranked = [
        RankedAction(**{**a.__dict__, "rank": i + 1})
        for i, a in enumerate(raw_actions)
    ]
    return baseline_sim, cf_sims, ranked


def run_deviation_sensitivity(
    baseline_sim: SimSummary,
    cf_sims: Dict[Tuple[str, str], SimSummary],
    ranked_baseline: List[RankedAction],
) -> List[Dict[str, object]]:
    """Re-score actions across varied cost-weight regimes and p_success scenarios."""
    weight_regimes: List[Tuple[str, CostWeights]] = [
        ("baseline (3/6/1)", CostWeights(overtime=3.0, cancel=6.0, idle=1.0)),
        ("cancel-heavy (3/12/1)", CostWeights(overtime=3.0, cancel=12.0, idle=1.0)),
        ("overtime-averse (6/6/1)", CostWeights(overtime=6.0, cancel=6.0, idle=1.0)),
        ("utilisation-focused (2/4/2)", CostWeights(overtime=2.0, cancel=4.0, idle=2.0)),
        ("equal-minutes (1/1/1)", CostWeights(overtime=1.0, cancel=1.0, idle=1.0)),
    ]

    p_scenarios: List[Tuple[str, Dict[str, float]]] = [
        ("baseline p_success", {a.action_label: a.p_success for a in ranked_baseline}),
        ("uniform p=0.50", {a.action_label: 0.50 for a in ranked_baseline}),
        (
            "clinical-conservative",
            {
                a.action_label: (0.15 if a.stage == "Incision-to-closure" else min(0.85, a.p_success + 0.05))
                for a in ranked_baseline
            },
        ),
    ]

    rows: List[Dict[str, object]] = []
    for p_name, p_map in p_scenarios:
        for w_name, w in weight_regimes:
            scored = []
            for a in ranked_baseline:
                key = (a.specialty, a.stage)
                cf = cf_sims[key]
                ot_s = baseline_sim.mean_overtime - cf.mean_overtime
                ca_s = baseline_sim.mean_cancelled_min - cf.mean_cancelled_min
                id_s = baseline_sim.mean_idle - cf.mean_idle
                ben = w.overtime * ot_s + w.cancel * ca_s + w.idle * id_s
                ps = p_map[a.action_label]
                scored.append((a.action_label, ben, ps, ben * ps))
            scored.sort(key=lambda x: -x[3])
            for rk, (lbl, ben, ps, sc) in enumerate(scored, start=1):
                rows.append(
                    {
                        "p_scenario": p_name,
                        "weight_regime": w_name,
                        "rank": rk,
                        "action_label": lbl,
                        "benefit": ben,
                        "p_success": ps,
                        "priority_score": sc,
                    }
                )
    return rows
