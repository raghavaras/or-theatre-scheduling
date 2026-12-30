"""Loader and distribution utilities for the German 2019 perioperative dataset (Zenodo 7147921).

Source:
  Korzhenevich, G., & Zander, A. (2022). Surgical case mixes and distributions of
  perioperative surgical process durations for German hospitals (Version 1) [Data set].
  Zenodo. https://doi.org/10.5281/zenodo.7147921  (CC-BY-4.0)

Derived from 2,035,126 recorded surgeries across 212 German hospitals in 2019
(digmed GmbH Operating Room benchmarking program).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl

MAIN_STAGES: Tuple[str, ...] = (
    "AN induction",
    "Surgical Lead-in",
    "Incision-to-closure",
    "Surgical Lead-out",
    "AN emergence",
)

ALL_STAGES: Tuple[str, ...] = MAIN_STAGES + ("OR cleaning",)

DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "Surgical_process_data_collection_Germany_2019.xlsx"
)


@dataclass(frozen=True)
class DistSpec:
    """Parametric distribution from the Zenodo dataset (durations in minutes)."""

    dist_type: str  # "lognormal", "gamma", or "weibull"
    param1: float   # lognormal: mu; gamma: shape; weibull: shape
    param2: float   # lognormal: sigma; gamma: scale; weibull: scale
    expval: float
    var: float

    @property
    def std(self) -> float:
        return float(np.sqrt(max(self.var, 0.0)))

    def sample(self, rng: np.random.Generator, size: Optional[int] = None, scale_factor: float = 1.0):
        """Draw positive duration(s) in minutes, optionally scaled by scale_factor."""
        dt = self.dist_type.lower()
        if dt == "lognormal":
            val = rng.lognormal(mean=self.param1, sigma=self.param2, size=size)
        elif dt == "gamma":
            val = rng.gamma(shape=self.param1, scale=self.param2, size=size)
        elif dt == "weibull":
            val = self.param2 * rng.weibull(a=self.param1, size=size)
        else:
            raise ValueError(f"Unknown distribution type: {self.dist_type}")
        return val * scale_factor

    def scaled(self, scale_factor: float) -> "DistSpec":
        """Return a scaled copy (multiplying the random variable by scale_factor > 0)."""
        if scale_factor <= 0:
            raise ValueError("scale_factor must be positive")
        dt = self.dist_type.lower()
        if dt == "lognormal":
            p1 = self.param1 + float(np.log(scale_factor))
            p2 = self.param2
        elif dt in ("gamma", "weibull"):
            p1 = self.param1
            p2 = self.param2 * scale_factor
        else:
            raise ValueError(f"Unknown distribution type: {self.dist_type}")
        return DistSpec(
            dist_type=self.dist_type,
            param1=p1,
            param2=p2,
            expval=self.expval * scale_factor,
            var=self.var * (scale_factor ** 2),
        )


@dataclass(frozen=True)
class ProcedureClass:
    """One (LOC, specialty, patient_type, ops_code) entry from Case Mix + main_distributions."""

    loc: str
    specialty: str
    patient_type: str
    ops_code: str
    yearly_cases: int
    stages: Dict[str, DistSpec]  # keys = MAIN_STAGES
    cleaning: DistSpec           # OR cleaning distribution (with documented fallback if needed)
    cleaning_source: str         # exact LOC/specialty/patient_type row used for cleaning

    @property
    def mean_duration(self) -> float:
        """Expected total patient-in-OR time (K2+K7+K8+K9+K3), in minutes."""
        return float(sum(self.stages[s].expval for s in MAIN_STAGES))

    @property
    def var_duration(self) -> float:
        """Variance of total patient-in-OR time assuming independent stages."""
        return float(sum(self.stages[s].var for s in MAIN_STAGES))

    @property
    def std_duration(self) -> float:
        return float(np.sqrt(max(self.var_duration, 0.0)))

    @property
    def mean_cleaning(self) -> float:
        return float(self.cleaning.expval)


@dataclass
class GermanDataset:
    """Parsed German 2019 perioperative dataset for a given hospital Level of Care."""

    loc: str
    procedures: List[ProcedureClass]
    closure_incision: Dict[str, DistSpec]  # specialty -> K16 closure-to-incision dist
    cleaning_notes: List[str]
    _quantile_cache: Dict[Tuple[int, float], float]

    def specialties(self) -> List[str]:
        return sorted({p.specialty for p in self.procedures})

    def total_yearly_cases(self) -> int:
        return sum(p.yearly_cases for p in self.procedures)

    def global_mean_duration(self) -> float:
        tot = self.total_yearly_cases()
        return sum(p.mean_duration * p.yearly_cases for p in self.procedures) / tot

    def specialty_mean_durations(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for spec in self.specialties():
            ps = [p for p in self.procedures if p.specialty == spec]
            tot = sum(p.yearly_cases for p in ps)
            out[spec] = sum(p.mean_duration * p.yearly_cases for p in ps) / tot
        return out

    def procedure_quantile(self, proc_idx: int, q: float, n_mc: int = 8000, seed: int = 2026) -> float:
        """Monte Carlo quantile of the sum of the 5 patient-in-OR stages for procedures[proc_idx]."""
        key = (proc_idx, round(float(q), 4))
        if key not in self._quantile_cache:
            proc = self.procedures[proc_idx]
            rng = np.random.default_rng(seed + proc_idx * 97)
            total = np.zeros(n_mc, dtype=float)
            for s in MAIN_STAGES:
                total += proc.stages[s].sample(rng, size=n_mc)
            # Cache common quantiles at once for speed
            for qq in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
                self._quantile_cache[(proc_idx, qq)] = float(np.quantile(total, qq))
            if key not in self._quantile_cache:
                self._quantile_cache[key] = float(np.quantile(total, q))
        return self._quantile_cache[key]


def _resolve_cleaning(
    cleaning_rows: Dict[Tuple[str, str, str], DistSpec],
    loc: str,
    specialty: str,
    patient_type: str,
) -> Tuple[DistSpec, str]:
    """Resolve OR cleaning distribution with explicit, transparent fallback hierarchy.

    The Zenodo OR cleaning_distributions sheet only has 17 rows (3 for University Clinics:
    General/inpatient, Gyn & Obstetrics/inpatient, Otolaryngology/inpatient).
    Hierarchy:
      1. Exact (loc, specialty, patient_type)
      2. Same (loc, specialty, 'inpatient')
      3. Closest higher-acuity LOC ('Specialized') with same (specialty, patient_type)
      4. Closest higher-acuity LOC ('Specialized') with same (specialty, 'inpatient')
    """
    candidates = [
        (loc, specialty, patient_type),
        (loc, specialty, "inpatient"),
        ("Specialized", specialty, patient_type),
        ("Specialized", specialty, "inpatient"),
        ("Basic & Regular", specialty, patient_type),
        ("Basic & Regular", specialty, "inpatient"),
    ]
    for key in candidates:
        if key in cleaning_rows:
            return cleaning_rows[key], f"{key[0]} / {key[1]} / {key[2]}"
    raise KeyError(f"No OR cleaning distribution available for {(loc, specialty, patient_type)}")


def load_german_dataset(
    path: Path | str = DEFAULT_DATA_PATH,
    loc: str = "University Clinics",
) -> GermanDataset:
    """Load the Zenodo 7147921 Excel workbook for the chosen hospital Level of Care."""
    path = Path(path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)

    # 1. Load main_distributions indexed by normalized (loc, specialty, ptype, ops.lower())
    main_dists: Dict[Tuple[str, str, str, str], Dict[str, DistSpec]] = {}
    for row in list(wb["main_distributions"].iter_rows(values_only=True))[1:]:
        if row[0] is None:
            continue
        r_loc, r_spec, r_ptype, r_ops, r_proc, r_dtype, p1, p2, ev, var = row[:10]
        if r_loc != loc:
            continue
        key = (str(r_loc).strip(), str(r_spec).strip(), str(r_ptype).strip(), str(r_ops).strip().lower())
        main_dists.setdefault(key, {})[str(r_proc).strip()] = DistSpec(
            dist_type=str(r_dtype).strip().lower(),
            param1=float(p1),
            param2=float(p2),
            expval=float(ev),
            var=float(var),
        )

    # 2. Load OR cleaning_distributions (all LOCs for documented fallback)
    cleaning_rows: Dict[Tuple[str, str, str], DistSpec] = {}
    for row in list(wb["OR cleaning_distributions"].iter_rows(values_only=True))[1:]:
        if row[0] is None:
            continue
        r_loc, r_spec, r_ptype, r_dtype, p1, p2, ev, var = row[:8]
        key = (str(r_loc).strip(), str(r_spec).strip(), str(r_ptype).strip())
        cleaning_rows[key] = DistSpec(
            dist_type=str(r_dtype).strip().lower(),
            param1=float(p1),
            param2=float(p2),
            expval=float(ev),
            var=float(var),
        )

    # 3. Load closure-incision_distributions (K16)
    closure_incision: Dict[str, DistSpec] = {}
    for row in list(wb["closure-incision_distributions"].iter_rows(values_only=True))[1:]:
        if row[0] is None:
            continue
        r_loc, r_spec, r_dtype, p1, p2, ev, var = row[:7]
        if str(r_loc).strip() != loc:
            continue
        closure_incision[str(r_spec).strip()] = DistSpec(
            dist_type=str(r_dtype).strip().lower(),
            param1=float(p1),
            param2=float(p2),
            expval=float(ev),
            var=float(var),
        )

    # 4. Load Case Mix and join with main_distributions
    procedures: List[ProcedureClass] = []
    fallback_notes = set()
    for row in list(wb["Case Mix"].iter_rows(values_only=True))[1:]:
        if row[0] is None:
            continue
        r_loc, r_spec, r_ptype, r_ops, cnt = row[:5]
        if str(r_loc).strip() != loc:
            continue
        spec = str(r_spec).strip()
        ptype = str(r_ptype).strip()
        ops_raw = str(r_ops).strip()
        key = (loc, spec, ptype, ops_raw.lower())
        stages = main_dists.get(key)
        if stages is None or any(s not in stages for s in MAIN_STAGES):
            raise ValueError(f"Missing main_distributions stages for {key}")
        clean_dist, clean_src = _resolve_cleaning(cleaning_rows, loc, spec, ptype)
        if clean_src != f"{loc} / {spec} / {ptype}":
            fallback_notes.add(f"{spec} ({ptype}) -> {clean_src}")
        procedures.append(
            ProcedureClass(
                loc=loc,
                specialty=spec,
                patient_type=ptype,
                ops_code=ops_raw,
                yearly_cases=int(cnt),
                stages=stages,
                cleaning=clean_dist,
                cleaning_source=clean_src,
            )
        )

    wb.close()
    return GermanDataset(
        loc=loc,
        procedures=procedures,
        closure_incision=closure_incision,
        cleaning_notes=sorted(fallback_notes),
        _quantile_cache={},
    )
