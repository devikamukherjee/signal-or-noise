"""Stage 1 - Synthetic longitudinal telemonitoring cohort.

WHY SYNTHETIC
-------------
Real HF telemonitoring data (e.g. TIM-HF2, MIMIC-derived cohorts) is either
access-controlled or lacks the daily home-measured signals this project is
about. Synthetic data is used deliberately because this project studies an
INTERACTION problem, not a prediction problem: it needs (a) known ground truth
for every alert, (b) full control over the false-alarm rate, which is the
independent variable of interest, and (c) no ethics gate. Every parameter below
is stated explicitly and sourced in docs/DATA_MODEL.md so a reader can dispute
it.

THE GENERATIVE MODEL
--------------------
A latent, unobserved congestion state c(t) in [0, 1] drives every observed
signal. Decompensation is a slow ramp in c(t) over a prodrome of ~7-14 days,
ending in an event (hospitalisation). Observed signals are noisy, partially
missing functions of c(t).

Critically, the generator ALSO emits confounded weight excursions: transient
weight rises with c(t) = 0 (dietary sodium, scale/clothing variation, a week
away). These produce textbook "2 kg in 3 days" rule triggers with no underlying
congestion. They are the entire reason a naive weight rule drowns a nurse in
false alarms, and reproducing them is the point.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Parameters. All are documented in docs/DATA_MODEL.md with justification.
# --------------------------------------------------------------------------


@dataclass
class CohortConfig:
    n_patients: int = 200
    n_days: int = 180
    seed: int = 20260814

    # --- Event epidemiology ---
    # Annualised HF hospitalisation ~30-40% in a monitored population; over a
    # 180-day window that gives roughly 1 in 5 patients experiencing >=1 event.
    p_patient_has_event: float = 0.22
    prodrome_min_days: int = 7
    prodrome_max_days: int = 14

    # --- Confounded (non-congestion) weight excursions ---
    # These are the false-alarm engine. Rate is per patient per 180 days.
    confounder_rate_per_180d: float = 2.2
    confounder_min_days: int = 3
    confounder_max_days: int = 8
    confounder_peak_kg: tuple[float, float] = (1.2, 3.0)

    # --- Signal coupling: how strongly congestion moves each observed signal ---
    kg_per_congestion: float = 3.4      # full congestion ~= +3.4 kg fluid
    hr_per_congestion: float = 14.0     # bpm rise at full congestion
    sbp_per_congestion: float = -12.0   # mmHg fall at full congestion
    symptom_per_congestion: float = 4.0  # 0-5 self-reported dyspnoea scale

    # --- Measurement noise (day-to-day, includes scale/cuff/diurnal variation) ---
    weight_noise_kg: float = 0.45
    hr_noise_bpm: float = 5.5
    sbp_noise_mmhg: float = 8.0

    # --- Slow non-pathological weight drift (season, true weight change) ---
    weight_drift_kg_per_180d: float = 1.5

    # --- Adherence: probability a given day is measured at all ---
    adherence_mean: float = 0.82
    adherence_sd: float = 0.13


# --------------------------------------------------------------------------
# Latent congestion trajectory
# --------------------------------------------------------------------------


def _congestion_trace(n_days: int, event_days: list[int],
                      prodromes: list[int], rng) -> np.ndarray:
    """Build latent congestion c(t) in [0,1].

    Each event is preceded by a prodrome over which congestion ramps from 0 to
    a peak. The ramp is convex (accelerating), which is what makes the last
    3-4 days the strongly detectable ones and the first week the clinically
    valuable but subtle ones - the whole tension the interface has to serve.
    """
    c = np.zeros(n_days, dtype=float)
    for day, prod in zip(event_days, prodromes):
        start = max(0, day - prod)
        span = day - start
        if span <= 0:
            continue
        # convex ramp: t^1.8 normalised, peaking just below 1
        t = np.linspace(0.0, 1.0, span, endpoint=False)
        peak = rng.uniform(0.75, 1.0)
        ramp = peak * (t ** 1.8)
        c[start:day] = np.maximum(c[start:day], ramp)
    return c


def _confounder_trace(n_days: int, cfg: CohortConfig, rng) -> np.ndarray:
    """Weight-only excursions with NO underlying congestion.

    Returns a kg offset applied to weight and to nothing else. This is what a
    naive weight rule cannot distinguish from real fluid retention.
    """
    offset = np.zeros(n_days, dtype=float)
    n_events = rng.poisson(cfg.confounder_rate_per_180d * n_days / 180.0)
    for _ in range(n_events):
        dur = int(rng.integers(cfg.confounder_min_days, cfg.confounder_max_days + 1))
        start = int(rng.integers(0, max(1, n_days - dur)))
        peak = rng.uniform(*cfg.confounder_peak_kg)
        # rise then decay - a bump, not a step
        shape = np.sin(np.linspace(0, np.pi, dur)) ** 0.8
        offset[start:start + dur] = np.maximum(offset[start:start + dur], peak * shape)
    return offset


# --------------------------------------------------------------------------
# Cohort generation
# --------------------------------------------------------------------------


def generate_cohort(cfg: CohortConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the cohort.

    Returns
    -------
    obs : long-format daily observations, one row per patient-day.
          Columns: patient_id, day, weight_kg, hr_bpm, sbp_mmhg, symptom_score,
                   measured (bool), congestion (latent - TRUTH, not for models),
                   event_within_7d (bool - the label)
    pts : one row per patient with static attributes and event days.
    """
    cfg = cfg or CohortConfig()
    rng = np.random.default_rng(cfg.seed)

    obs_frames = []
    patient_rows = []

    for pid in range(1, cfg.n_patients + 1):
        # --- static patient attributes ---
        base_weight = float(rng.normal(84.0, 15.0))
        base_weight = float(np.clip(base_weight, 48.0, 140.0))
        base_hr = float(np.clip(rng.normal(74.0, 9.0), 48.0, 110.0))
        base_sbp = float(np.clip(rng.normal(124.0, 15.0), 88.0, 175.0))
        age = int(np.clip(rng.normal(72, 11), 38, 96))
        nyha = int(rng.choice([1, 2, 3, 4], p=[0.10, 0.42, 0.36, 0.12]))
        adherence = float(np.clip(
            rng.normal(cfg.adherence_mean, cfg.adherence_sd), 0.35, 0.99))

        # --- events ---
        event_days: list[int] = []
        prodromes: list[int] = []
        if rng.random() < cfg.p_patient_has_event:
            n_events = 1 if rng.random() < 0.82 else 2
            for _ in range(n_events):
                # keep events clear of the first 21 days so a baseline exists
                day = int(rng.integers(28, cfg.n_days))
                prod = int(rng.integers(cfg.prodrome_min_days,
                                        cfg.prodrome_max_days + 1))
                # avoid overlapping events
                if all(abs(day - d) > 30 for d in event_days):
                    event_days.append(day)
                    prodromes.append(prod)
        event_days.sort()

        # --- latent state and signals ---
        c = _congestion_trace(cfg.n_days, event_days, prodromes, rng)
        confound_kg = _confounder_trace(cfg.n_days, cfg, rng)

        days = np.arange(cfg.n_days)
        drift = np.linspace(0, rng.normal(0, cfg.weight_drift_kg_per_180d),
                            cfg.n_days)

        weight = (base_weight + drift + cfg.kg_per_congestion * c
                  + confound_kg + rng.normal(0, cfg.weight_noise_kg, cfg.n_days))
        hr = (base_hr + cfg.hr_per_congestion * c
              + rng.normal(0, cfg.hr_noise_bpm, cfg.n_days))
        sbp = (base_sbp + cfg.sbp_per_congestion * c
               + rng.normal(0, cfg.sbp_noise_mmhg, cfg.n_days))
        symptom = np.clip(
            np.round(cfg.symptom_per_congestion * c
                     + rng.normal(0, 0.45, cfg.n_days)), 0, 5)

        # --- adherence: which days actually got measured ---
        measured = rng.random(cfg.n_days) < adherence
        # patients feeling unwell measure slightly MORE often (realistic, and
        # it means missingness is not independent of the outcome)
        measured = measured | ((c > 0.5) & (rng.random(cfg.n_days) < 0.5))
        measured[0] = True

        # --- label: is an event coming within the next 7 days? ---
        label = np.zeros(cfg.n_days, dtype=bool)
        for d in event_days:
            label[max(0, d - 7):d] = True

        df = pd.DataFrame({
            "patient_id": pid,
            "day": days,
            "weight_kg": np.round(weight, 2),
            "hr_bpm": np.round(hr).astype(int),
            "sbp_mmhg": np.round(sbp).astype(int),
            "symptom_score": symptom.astype(int),
            "measured": measured,
            "congestion": np.round(c, 4),
            "event_within_7d": label,
        })
        # unmeasured days carry no observation
        for col in ["weight_kg", "hr_bpm", "sbp_mmhg", "symptom_score"]:
            df[col] = df[col].astype("float64")
            df.loc[~df["measured"], col] = np.nan

        obs_frames.append(df)
        patient_rows.append({
            "patient_id": pid,
            "age": age,
            "nyha_class": nyha,
            "baseline_weight_kg": round(base_weight, 1),
            "baseline_hr_bpm": round(base_hr, 1),
            "baseline_sbp_mmhg": round(base_sbp, 1),
            "adherence": round(adherence, 3),
            "n_events": len(event_days),
            "event_days": ";".join(str(d) for d in event_days),
        })

    obs = pd.concat(obs_frames, ignore_index=True)
    pts = pd.DataFrame(patient_rows)
    return obs, pts


def cohort_summary(obs: pd.DataFrame, pts: pd.DataFrame) -> dict:
    """Sanity-check numbers to print after generation."""
    return {
        "patients": int(pts["patient_id"].nunique()),
        "patient_days": int(len(obs)),
        "patients_with_event": int((pts["n_events"] > 0).sum()),
        "total_events": int(pts["n_events"].sum()),
        "pct_days_measured": round(100 * obs["measured"].mean(), 1),
        "pct_days_in_risk_window": round(100 * obs["event_within_7d"].mean(), 2),
        "median_weight_kg": round(float(obs["weight_kg"].median()), 1),
    }


if __name__ == "__main__":
    import json
    o, p = generate_cohort()
    print(json.dumps(cohort_summary(o, p), indent=2))
