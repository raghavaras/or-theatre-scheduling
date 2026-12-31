"""Layer 3 experiment: actionable deviation detection, counterfactual DES ranking, and sensitivity."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from theatre.data import load_german_dataset
from theatre.instance import check_schedule, generate_weekly_instance
from theatre.deviation_analysis import (
    DEFAULT_SYNTHETIC_DEVIATIONS,
    detect_deviations,
    rank_deviation_actions,
    run_deviation_sensitivity,
)
from theatre.solvers import solve_random_sampling

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ds = load_german_dataset(loc="University Clinics")
    inst = generate_weekly_instance(ds, seed=42)
    sched = solve_random_sampling(inst, time_limit_s=0.5, seed=0)
    check_schedule(inst, sched)

    # 1. Drill-down detection on synthetic hospital (3,000 observed cases vs German University Clinics norms)
    drilldown, detected = detect_deviations(
        ds,
        deviations=DEFAULT_SYNTHETIC_DEVIATIONS,
        n_observed_cases=3000,
        seed=2026,
    )
    print("=== Layer 3: Synthetic Hospital Drill-Down vs German University Clinics Norms ===")
    print(
        f"Overall: obs={drilldown['overall_obs_min']:.1f}m vs norm={drilldown['overall_norm_min']:.1f}m "
        f"(+{drilldown['overall_excess_min']:.1f}m/case)"
    )
    for det in detected:
        top_str = ", ".join(f"{o} (+{om-nm:.1f}m)" for o, om, nm in det.top_ops)
        print(
            f"  DETECTED: {det.specialty:16s} | {det.stage:20s} | "
            f"obs={det.obs_mean_min:5.1f}m vs norm={det.norm_mean_min:5.1f}m "
            f"(+{det.excess_min:4.1f}m, +{det.rel_gap_pct:4.1f}%, n={det.n_obs}) | top OPS: {top_str}"
        )

    # 2. Counterfactual 500-rep DES & actionable deviation analysis ranking
    base_sim, cf_sims, ranked = rank_deviation_actions(
        inst,
        sched,
        ds,
        detected,
        deviations=DEFAULT_SYNTHETIC_DEVIATIONS,
        n_replications=500,
        seed=3000,
    )
    print(
        f"\nSynthetic hospital baseline DES: mean_cost={base_sim.mean_cost:.1f}, "
        f"OT={base_sim.mean_overtime:.1f}m, Canc={base_sim.mean_cancelled_min:.1f}m, Idle={base_sim.mean_idle:.1f}m"
    )
    print("=== Ranked action list ===")
    action_rows = []
    for a in ranked:
        print(
            f"  #{a.rank} {a.action_label:56s} | OT saved={a.overtime_saved_min:5.1f}m "
            f"Canc saved={a.cancelled_saved_min:5.1f}m | Benefit={a.cost_benefit:6.1f} * p={a.p_success:.2f} "
            f"=> priority score={a.priority_score:6.1f}"
        )
        action_rows.append(a.__dict__)

    with open(RESULTS_DIR / "layer3_ranked_actions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(action_rows[0].keys()))
        writer.writeheader()
        writer.writerows(action_rows)

    # 3. Sensitivity analysis across 5 cost-weight regimes x 3 p_success scenarios = 15 regimes
    sens_rows = run_deviation_sensitivity(base_sim, cf_sims, ranked)
    with open(RESULTS_DIR / "layer3_sensitivity.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sens_rows)

    # Rank stability summary
    rank_counts = defaultdict(lambda: defaultdict(int))
    for r in sens_rows:
        rank_counts[r["action_label"]][int(r["rank"])] += 1

    print("\n=== Sensitivity Analysis (15 weight x p_success regimes) ===")
    for a in ranked:
        rc = rank_counts[a.action_label]
        dist_str = ", ".join(f"#{k}:{v}" for k, v in sorted(rc.items()))
        print(f"  {a.action_label:56s} | ranks: {dist_str}")

    with open(RESULTS_DIR / "layer3_drilldown.json", "w") as f:
        json.dump(
            {
                "drilldown": drilldown,
                "detected": [
                    {
                        "specialty": d.specialty,
                        "stage": d.stage,
                        "norm_mean_min": d.norm_mean_min,
                        "obs_mean_min": d.obs_mean_min,
                        "excess_min": d.excess_min,
                        "rel_gap_pct": d.rel_gap_pct,
                        "n_obs": d.n_obs,
                        "top_ops": d.top_ops,
                    }
                    for d in detected
                ],
                "baseline_sim": base_sim.__dict__,
                "ranked_actions": action_rows,
            },
            f,
            indent=2,
        )

    # Colour horizontal bar chart: Raw Counterfactual Benefit vs priority score
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=160)
    y = np.arange(len(ranked))
    h = 0.36

    labels = [f"#{a.rank} {a.action_label}" for a in ranked]
    benefits = [a.cost_benefit for a in ranked]
    scores = [a.priority_score for a in ranked]

    ax.barh(y - h / 2, benefits, height=h, color="#93c5fd", edgecolor="#2563eb", label="Raw DES cost benefit (if 100% fixed)")
    ax.barh(y + h / 2, scores, height=h, color="#059669", edgecolor="#065f46", label="priority score (Benefit × p_success)")

    for i, (b, s, a) in enumerate(zip(benefits, scores, ranked)):
        ax.text(b + 15, i - h / 2, f"{b:.0f}", va="center", fontsize=8.5, color="#1e40af")
        ax.text(s + 15, i + h / 2, f"{s:.0f}  (p={a.p_success:.2f})", va="center", fontsize=8.5, fontweight="bold", color="#065f46")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Expected weekly operating-cost reduction (weighted minutes)", fontsize=10)
    fig.suptitle("Layer 3: Actionable Deviation Analysis — Raw Benefit vs Actionable Priority", fontsize=11.5, fontweight="bold", y=0.98)
    ax.set_xlim(0, max(benefits) * 1.28)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_layer3_deviation_actions.png")
    plt.close(fig)
    print(f"Saved Layer 3 results and plot to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
