# Operating-Theatre Scheduling under Uncertainty, Value of Information, and Actionable Deviation Analysis

**Raghav Aras, Ph.D.** · [github.com/raghavaras](https://github.com/raghavaras) · raghav.aras@gmail.com

Weekly operating-room (OR) scheduling under stochastic perioperative durations and emergency arrivals, built on real 2019 German university-hospital process distributions (Zenodo 7147921).

**Main idea:** combine three layers into a single, reproducible OR operations-research pipeline:
1. **Fast randomized scheduling with LP certificates + SimPy discrete-event simulation (DES):** pair randomized construction/rounding/rollout with a HiGHS linear-programming (LP) lower bound that certifies every schedule's worst-case ratio, then stress-test planned schedules under random stage durations, emergency arrivals, and cutoff cancellations (500 replications).
2. **Value of Information** (*Kleinberg, Papadimitriou & Raghavan, 1998*): evaluate duration forecasts (global mean → specialty mean → per-OPS mean → per-OPS quantiles) by the **simulated operating cost** of the schedules they produce rather than prediction error — showing where statistical accuracy and decision value disagree.
3. **Actionable deviation analysis** (*Piatetsky-Shapiro & Matheus, 1994*): compare a hospital's observed stage times against external peer norms (German University Clinics), drill down from hospital → specialty → stage → OPS procedure, and rank management interventions by **counterfactual DES cost saved × intervention success probability**, with full weight/probability sensitivity analysis.

**Tools:** Python, HiGHS (`highspy`), OR-Tools CP-SAT, SimPy, NumPy, SciPy, openpyxl, matplotlib, pytest, with an independent feasibility checker run on every schedule. Coding assisted by Grok.

---

## Key Results Summary

### Layer 1 — Weekly Scheduling, LP Certificates, and 500-Replication DES

Reference instance: `univ_week_seed42` — **91 elective surgeries** sampled from the `University Clinics` yearly case mix across 4 specialties (`General`, `Gyn & Obstetrics`, `Otolaryngology`, `Trauma`), scheduled across **6 operating rooms × 5 days × 480 min** (14,400 min weekly capacity; 90% nominal load target; max planned overtime 120 min/room-day; cost weights: overtime = 3, cancellation = 6, idle = 1 per minute; DES cutoff = 420 min; Poisson emergencies = 1.0/day).

* **HiGHS LP lower bound:** **2,112.94** weighted min (solved in **117 ms** on 1 core).
* **Randomized methods vs cold single-core CP-SAT:** within **0.05–0.50 s** on 1 core, `random_sampling`, `lp_rounding`, and `rollout` reach **2,308.7–2,322.2** (**1.093×–1.099× the LP lower bound**). Cold single-core CP-SAT finds **no feasible schedule** at 0.05 s, 0.20 s, and 0.50 s, reaching 9,192.4 at 1 s and 4,149.8 at 5 s. Warm-starting CP-SAT with a 0.1 s randomized schedule gives a 1.099×-certified schedule immediately.
* **Sequencing matters in stochastic execution:** keeping the exact same room-day assignment (`lpt`) and switching within-day ordering from largest-variance-first (`lpt_lvf_ablation`) to smallest-variance-first / longest-variance-last (`lvl_svf`) cuts simulated weekly cost by **14.4%** (13,728 → 11,753) and more than **halves** cancelled cases (21.2 → 9.5 cases/week).

| Method (1 s budget, 1 core) | Planned cost | Ratio to LP (2,112.9) | DES mean cost (500 reps) | DES p90 cost | Overtime (min) | Cancelled (min / cases) | Idle (min) | Utilisation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ffd` (greedy, SVF) | 7,324.1 | 3.466× | 12,847.4 | 15,813.2 | 1,167.2 | 1,119.7 (12.02) | 2,627.7 | 80.1% |
| `lpt_lvf_ablation` (LVF) | 6,612.1 | 3.129× | 13,728.0 | 16,583.2 | 778.9 | 1,477.1 (21.23) | 2,528.9 | 80.7% |
| `lvl_svf` (greedy, SVF) | 6,587.2 | 3.118× | 11,752.8 | 14,471.7 | 1,254.8 | 934.4 (9.52) | 2,382.2 | 81.7% |
| `random_sampling_1s` | **2,308.7** | **1.093×** | 8,991.0 | 11,894.7 | 1,174.3 | 566.3 (4.25) | 2,070.2 | 84.5% |
| `lp_rounding_1s` | 2,320.2 | 1.098× | 8,866.9 | 11,592.2 | 1,247.7 | **516.1 (3.34)** | 2,027.3 | 84.8% |
| `rollout_1s` | 2,322.2 | 1.099× | **8,671.6** | 11,505.7 | **1,073.3** | 571.4 (5.02) | 2,023.4 | 85.1% |
| `cpsat_1core_1s` (cold) | 9,192.4 | 4.351× | 13,894.1 | 16,905.4 | 1,253.6 | 1,243.1 (7.76) | 2,674.5 | 79.3% |
| `cpsat_warm_1s` | 2,322.2 | 1.099× | 8,690.2 | **11,468.5** | 1,079.5 | 573.4 (5.18) | **2,011.3** | **85.2%** |

![Layer 1: Anytime Planned Cost vs LP Bound](results/fig_layer1_anytime.png)

---

### Layer 2 — Value of Information (Kleinberg, Papadimitriou & Raghavan, 1998)

Booking the same 91 weekly surgeries with progressively richer forecasts (all scheduled with `random_sampling` at 0.5 s and evaluated over 500 DES replications with common random numbers):

| Forecast level | MAE (min) | RMSE (min) | Bias (min) | DES mean cost | Overtime (min) | Cancelled (min / cases) | Idle (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Global mean | 74.6 | 104.0 | +3.4 | 19,526.0 | 1,292.2 | 2,025.9 (12.13) | 3,493.8 |
| Specialty mean | 62.6 | 90.1 | −1.8 | 12,525.4 | 1,397.9 | 946.9 (4.36) | 2,650.4 |
| **OPS mean** | **34.1** | **53.4** | **−0.1** | 8,782.9 | 1,157.3 | 537.9 (3.78) | 2,083.8 |
| OPS q60 | 34.6 | 53.8 | +3.1 | 8,837.8 | 1,121.1 | 571.7 (4.54) | 2,044.5 |
| **OPS q70** | 38.4 | 56.6 | +15.5 | **8,454.4** | 1,104.5 | **523.7 (3.64)** | **1,998.8** |
| OPS q75 | 41.8 | 60.0 | +22.9 | 9,660.0 | 974.3 | 752.1 (8.97) | 2,224.3 |
| OPS q80 | 46.6 | 65.1 | +31.6 | 11,564.1 | **878.3** | 1,068.7 (14.49) | 2,516.8 |

**Where statistical accuracy and decision value disagree:** `OPS mean` achieves the lowest MAE (34.1 min) and near-zero bias (−0.1 min), yet **`OPS q70`** — despite +4.3 min worse MAE (38.4 min) and +15.5 min upward bias — achieves the **lowest simulated operating cost (8,454.4, −3.7% vs OPS mean and −56.7% vs global mean)** because asymmetric penalties ($w_{	ext{cancel}} = 6 > w_{	ext{ot}} = 3 > w_{	ext{idle}} = 1$) reward buffering right-skewed lognormal/gamma surgical times. Beyond q70 (`q75`, `q80`), excessive buffering triggers planned cancellations and total cost rises sharply.

![Layer 2: Value of Information](results/fig_layer2_voi.png)

---

### Layer 3 — Actionable deviation analysis, benefit-ranked deviations from external norms (Piatetsky-Shapiro & Matheus, 1994)

A clearly labelled **synthetic university hospital** is generated by injecting 5 documented process-time deviations into the German `University Clinics` norms (3,000 observed cases, seeded). The drill-down detector compares observed times against the German norms (Overall: +15.9 min/case → Specialty → Stage → Top-3 OPS codes), recovering all 5 deviations with zero false positives. Counterfactual 500-replication DES (common random numbers) measures the weekly cost saved if each deviation returned to the norm, then multiplies by an explicit intervention success probability $p_{	ext{success}}$:

| Rank | Management Action (Synthetic Hospital) | Obs vs Norm (min/case) | OT saved (min/wk) | Canc saved (min/wk) | Raw DES Benefit | $p_{	ext{success}}$ | **Priority score** | Rank Stability (15 regimes) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **#1** | Standardised instrument trays (ENT lead-in) | 25.5 vs 16.0 (+9.5) | 79.1 | 164.2 | 1,131.7 | 0.60 | **679.0** | **#1 in 10/15**, #2 in 5/15 |
| **#2** | Parallel OR turnover team (General cleaning) | 24.6 vs 13.5 (+11.1) | 30.7 | 88.7 | 617.9 | 0.75 | **463.4** | #2 in 9/15, #3 in 6/15 |
| **#3** | Surgical workflow coaching (General incision-to-closure) | 145.1 vs 121.1 (+24.1) | 408.1 | 98.9 | **1,647.0** | 0.25 | **411.8** | #1 in 5/15 (only if uniform $p$), #3 in 9/15 |
| **#4** | Standardised emergence protocol (Gyn & Obs) | 12.5 vs 7.6 (+4.9) | 27.6 | 39.2 | 258.8 | 0.50 | **129.4** | #4 in 15/15 |
| **#5** | Dedicated anaesthesia induction bay (Trauma) | 34.0 vs 18.7 (+15.4) | 22.2 | 10.2 | 59.3 | 0.65 | **38.5** | #5 in 15/15 |

**Management takeaway:** `General incision-to-closure` has the largest raw deviation (+24.1 min/case) and largest raw counterfactual saving (1,647.0), yet ranks **#3** once clinical feasibility ($p_{	ext{success}} = 0.25$) is factored in. Meanwhile, `ENT surgical lead-in` (+9.5 min/case — 4th by raw gap) ranks **#1** in 10 of 15 sensitivity regimes because ENT accounts for 42% of case volume and instrument-tray standardisation is actionable ($p_{	ext{success}} = 0.60$). Conversely, `Trauma induction` (+15.4 min/case — 2nd largest raw gap!) ranks **#5 in all 15 regimes** because Trauma volume is smaller and its dedicated rooms absorb much of the delay without triggering cancellations.

![Layer 3: Actionable Deviation Analysis](results/fig_layer3_deviation_actions.png)

---

## HUG-scale experiments (headline results)

The article now reports weeks calibrated to the size of the Geneva University Hospitals (HUG). Generator: `theatre/hug.py` (`generate_hug_week`). Experiments: `experiments/run_hug_scale.py` (baseline comparison, 2^3 ablation grid with Shapley split, runtimes, warm MIP on every week), `experiments/run_hug_mip_reference.py` (cold and warm MIP at 60 s and 300 s, LP and specialty-decomposed LP timing), `experiments/make_hug_figures.py`.

**Calibration assumptions (case-level HUG data are not public):**

* 29 adult operating rooms x 5 days x 480 min = 69,600 min per week ([HUG, 29 operating rooms](https://www.hug.ch/actualite/construire-hopital-demain/chirurgie-du-futur-hug-inaugurent-29-salles-operatoires-pointe)).
* About 31,000 operations in 2025 (31,149 on the [key-figures page](https://www.hug.ch/faits-et-chiffres), 31,291 in the [annual report](https://www.hug.ch/actualite/publication-rapport-annuel-2025-hug-annoncent-resultat-financier-2025-solide-annee-riche)), about 120 per working day and about 600 per week.
* Durations and the specialty mix come from the German University Clinics data (mean 149 min per case including cleaning). 600 such cases need about 128% of the 29-room capacity, because the 31,000 operations also include the maternity and paediatric rooms (41 rooms in total) and day-surgery cases are shorter.
* **420 candidate cases** (about 600 x 29/41, about 90% load) is the load-matched headline comparison; **600 candidate cases** (about 128% load) is an overloaded stress test.
* Rooms are dedicated to one specialty and split in proportion to each specialty's share of operating minutes: General 12, ENT 9, Trauma 5, Gyn & Obstetrics 3. A split by case count (ENT 12, General 8, Trauma 5, Gyn 4) starves general surgery, whose cases are about twice as long as ENT cases; it is kept as a sensitivity check (`split="cases"`, files `results/*_casesplit.csv`).
* Emergencies are scaled with the number of rooms: 1.0 x 29/6 = 4.83 per day. Sessions, overtime cap, cancellation cutoff and cost weights are unchanged.

**Results** (10 seeded weeks, 500 CRN replications, same protocol as the small instance):

| Volume | Method | Cost (weighted min) | Cancelled cases | Utilisation | Reduction vs baseline |
|---|---|---:|---:|---:|---:|
| 420 | Baseline (specialty mean) | 53,846 | 32.9 | 81.8% | |
| 420 | Proposed method | 33,493 | 14.0 | 86.0% | 37.4% (sd 6.7, range 24.6-49.0%, 10/10 weeks) |
| 420 | MIP 60 s warm, q70, SVF | 33,490 | 14.0 | 86.0% | 37.4% |
| 600 | Baseline (specialty mean) | 168,165 | 169.9 | 88.7% | |
| 600 | Proposed method | 124,978 | 160.8 | 95.5% | 25.7% (sd 2.0, range 23.3-29.9%, 10/10 weeks) |

* Shapley split: 420 cases booking 65.3%, assignment 18.7%, sequencing 16.0%; 600 cases 64.2% / 21.8% / 14.0% ([results/hug_decomposition.csv](results/hug_decomposition.csv)).
* MIP reference, week 1, q70 booking ([results/hug_mip_reference.csv](results/hug_mip_reference.csv)): 420 cases cold gap 93.1% at 60 s and 300 s; warm gap 17.0% at 60 s and 300 s, no improvement over the randomized plan. 600 cases cold gap 47.5% at 60 s and 36.0% at 300 s; warm gap 7.6% at 60 s and 300 s, no improvement.
* Runtimes: randomized sampling 1 s; LP bound about 7 s (420 cases) and about 10 s (600 cases); specialty-decomposed LP (exact, rooms are specialty-dedicated) about 5.6 s and 7.5 s.

![HUG-scale comparison](results/fig_hug_comparison.png)

## Article and baseline comparison

* Two-page executive summary: [docs/theatre_summary.pdf](docs/theatre_summary.pdf) (source [docs/theatre_summary.tex](docs/theatre_summary.tex)).
* Short article: [docs/theatre_article.pdf](docs/theatre_article.pdf) (source [docs/theatre_article.tex](docs/theatre_article.tex)). The headline results are now the HUG-scale experiments above; the small-instance results below are kept for reference.
* Simplified two-page article: [docs/theatre_article_short.pdf](docs/theatre_article_short.pdf) (source [docs/theatre_article_short.tex](docs/theatre_article_short.tex)).
* Common-sense baseline vs proposed method, 10 weeks, 500 CRN replications: [results/baseline_summary.csv](results/baseline_summary.csv), per week [results/baseline_weeks.csv](results/baseline_weeks.csv). Baseline = waiting-list order (seeded random order), first fit into the earliest eligible room-day within the regular 480-min session, overtime cap only if nothing fits, otherwise postponed; booked at the specialty mean; within-day order = waiting-list order. Proposed method = OPS q70 booking + randomized sampling (1 s) + smallest-variance-first sequencing.
* Mean simulated weekly cost: baseline 11,683; baseline + OPS-mean booking 9,617; proposed method 6,925 (average week-by-week reduction 40.3%, sd 5.4 points, range 32.8-52.6%, better in 10/10 weeks); MIP 60 s 6,881.
* Decomposition (Shapley values over booking, assignment, sequencing): [results/baseline_decomposition.csv](results/baseline_decomposition.csv) and [results/baseline_grid_summary.csv](results/baseline_grid_summary.csv): booking 42.0%, assignment 39.3%, sequencing 18.7%.
* Exact MIP reference (HiGHS, base week, cold and warm start, 1/10/60/300 s): [results/baseline_mip_reference.csv](results/baseline_mip_reference.csv); per-week MIP on q70 booking: [results/baseline_mip_weeks.csv](results/baseline_mip_weeks.csv).
* Scaling check: [results/baseline_scaling.csv](results/baseline_scaling.csv).

![Baseline comparison](results/fig_baseline_comparison.png)
![Decomposition](results/fig_baseline_decomposition.png)

Reproduce: `PYTHONPATH=. .venv/bin/python experiments/run_baseline_comparison.py`, then `run_baseline_grid.py`, `run_mip_reference.py`, `run_scaling.py`, `make_baseline_figures.py`.

## Data Source, Structure, and Caveats

* **Dataset:** Korzhenevich, G., & Zander, A. (2022). *Surgical case mixes and distributions of perioperative surgical process durations for German hospitals* (Version 1) [Data set]. Zenodo. [https://doi.org/10.5281/zenodo.7147921](https://doi.org/10.5281/zenodo.7147921). **Licence:** CC-BY-4.0.
* **Scope:** 2,035,126 recorded surgeries across 212 German hospitals in 2019 (digmed GmbH OR benchmarking program), covering 4 hospital Levels of Care (LOC) and 4 surgical specialties.
* **Selected LOC:** `University Clinics` (368 OPS procedure classes, 37,111 yearly cases: General 10,617 [all inpatient], Gyn & Obstetrics 5,068 [4,269 in / 799 out], Otolaryngology 15,653 [15,044 in / 609 out], Trauma 5,773 [5,634 in / 139 out]).
* **Distributions:** `lognormal` ($mu, sigma$), `gamma` (shape, scale), and `weibull` (shape, scale) fitted to the 5 GPPTG patient-in-OR stages (`AN induction` K2, `Surgical Lead-in` K7, `Incision-to-closure` K8, `Surgical Lead-out` K9, `AN emergence` K3), plus `OR cleaning` and `closure-to-incision` (K16).
* **Observed data caveats (handled transparently in `theatre/data.py`):**
  1. `Case Mix` stores OPS codes in uppercase (`5-793.1N`) while `main_distributions` stores them in lowercase (`5-793.1n`); case-insensitive normalisation yields an exact 368/368 join.
  2. `OR cleaning_distributions` has only 17 rows overall and 3 for `University Clinics` (General, Gyn & Obstetrics, Otolaryngology inpatient); it lacks Trauma and outpatient rows for `University Clinics`. We use an explicit fallback hierarchy documented in `theatre/data.py` (outpatient falls back to same-LOC inpatient; Trauma falls back to `Specialized / Trauma / inpatient`, mean 11.7 min).

---

## Repository Layout & Reproduction

~~~
theatre/
  data.py        # Zenodo 7147921 Excel loader, distribution sampling, quantiles
  instance.py    # Weekly instance generator, TheatreConfig, CostWeights, check_schedule
  bounds.py      # HiGHS LP lower bound (exact last-case turnover relaxation)
  solvers.py     # FFD, LPT, LVL, random sampling, LP rounding, rollout, CP-SAT
  simulator.py   # SimPy DES (5 stages, cleaning, Poisson emergencies, cutoff, optional PACU)
  deviation_analysis.py    # Layer 3 drill-down detector, counterfactual DES, sensitivity analysis
experiments/
  run_layer1_scheduling.py
  run_layer2_voi.py
  run_layer3_deviation_analysis.py
tests/
  test_theatre.py  # 8 pytest tests (data integrity, checker, LP bound, DES sanity, actionable deviation analysis)
results/           # CSVs, JSON summaries, and colour PNG plots
data/              # Surgical_process_data_collection_Germany_2019.xlsx (CC-BY-4.0)
~~~

Reproduce everything:

~~~bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHONPATH=. .venv/bin/python -m pytest -v tests
PYTHONPATH=. .venv/bin/python experiments/run_layer1_scheduling.py
PYTHONPATH=. .venv/bin/python experiments/run_layer2_voi.py
PYTHONPATH=. .venv/bin/python experiments/run_layer3_deviation_analysis.py
~~~

---

## Limitations

* **Stage independence:** the Zenodo workbook provides marginal stage distributions rather than joint covariance matrices, so stage durations within a case are sampled independently.
* **No surgeon/staff or PACU duration data:** the dataset does not include surgeon calendars, nursing rosters, or PACU recovery-time distributions. Room-specialty eligibility, shift length (480 min), cancellation cutoff (420 min), emergency arrival rate (1.0/day), and cost weights are explicit configurable parameters in `TheatreConfig` / `CostWeights`, not empirical HUG figures.
* **Synthetic hospital in Layer 3:** the deviations and intervention success probabilities $p_{	ext{success}}$ in Layer 3 are synthetic, explicitly documented assumptions designed to demonstrate the actionable deviation analysis methodology and sensitivity analysis; a real hospital deployment would plug in its own observed timestamps, local cost weights, and clinical feasibility estimates.
