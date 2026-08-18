"""Stage 2 - Three competing alert rules.

Every rule sees ONLY what a real system would see: measured values, no latent
congestion, no future data. Each returns a continuous score plus a boolean
alert at a default threshold, so Stage 3 can sweep the threshold and draw the
alert-burden / PPV tradeoff.

RULE A  Fixed-threshold weight rule. The clinical rule of thumb: >2 kg in 3
        days or >2.3 kg (5 lb) in 7 days. Population-level, patient-agnostic.

RULE B  Personalised baseline deviation. Each patient is compared to their own
        trailing median weight, scaled by their own day-to-day variability, so
        a patient whose weight naturally swings 1.5 kg is not punished for it.

RULE C  Multivariate composite. Congestion moves weight UP, heart rate UP,
        systolic BP DOWN and symptoms UP together. A confounded weight
        excursion moves weight alone. Requiring corroboration across signals
        is what separates them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Observations older than this are treated as unavailable, not carried forward.
MAX_STALENESS_DAYS = 3

# Trailing window used to establish a patient's own baseline.
BASELINE_WINDOW = 28
BASELINE_MIN_OBS = 10

DEFAULT_THRESHOLDS = {"A": 2.0, "B": 3.0, "C": 3.0}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _stale_limited_ffill(s: pd.Series) -> pd.Series:
    """Carry an observation forward, but only for MAX_STALENESS_DAYS."""
    return s.ffill(limit=MAX_STALENESS_DAYS)


def _rolling_baseline(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Trailing personal baseline (median) and robust scale (MAD).

    shift(1) so today's value never contributes to the baseline it is judged
    against - otherwise the rule silently leaks the present into its own
    reference and looks better than it is.
    """
    prior = s.shift(1)
    roll = prior.rolling(BASELINE_WINDOW, min_periods=BASELINE_MIN_OBS)
    med = roll.median()
    mad = roll.apply(lambda w: np.nanmedian(np.abs(w - np.nanmedian(w))), raw=True)
    return med, mad


def _robust_z(s: pd.Series, floor: float) -> pd.Series:
    """Deviation from own trailing baseline in robust SD units."""
    med, mad = _rolling_baseline(s)
    scale = (mad * 1.4826).clip(lower=floor)
    return (s - med) / scale


# --------------------------------------------------------------------------
# The rules
# --------------------------------------------------------------------------


def _rule_a(g: pd.DataFrame) -> pd.Series:
    """Fixed-threshold weight gain, in kg.

    Score is expressed so that a threshold of 2.0 reproduces the standard
    clinical rule exactly: >2 kg/3 d OR >2.3 kg/7 d.
    """
    w = _stale_limited_ffill(g["weight_kg"])
    gain_3d = w - w.shift(3)
    gain_7d = w - w.shift(7)
    return pd.concat([gain_3d, gain_7d - 0.3], axis=1).max(axis=1)


def _rule_b(g: pd.DataFrame) -> pd.Series:
    """Personalised weight deviation, in robust SD units."""
    w = _stale_limited_ffill(g["weight_kg"])
    # floor of 0.35 kg stops a very stable patient from having a degenerate
    # scale that makes ordinary scale noise look like a 10-sigma event
    return _robust_z(w, floor=0.35)


def _rule_c(g: pd.DataFrame) -> pd.Series:
    """Multivariate composite score.

    Weighted sum of corroborating deviations. Weights are design choices, not
    fitted parameters - stated here so they can be argued with, and swept in
    the sensitivity analysis.
    """
    w = _stale_limited_ffill(g["weight_kg"])
    hr = _stale_limited_ffill(g["hr_bpm"])
    sbp = _stale_limited_ffill(g["sbp_mmhg"])
    sym = _stale_limited_ffill(g["symptom_score"])

    z_w = _robust_z(w, floor=0.35)
    z_hr = _robust_z(hr, floor=3.0)
    z_sbp = -_robust_z(sbp, floor=5.0)          # a FALL in BP is the danger sign
    z_sym = _robust_z(sym, floor=0.5)

    parts = pd.concat([z_w, z_hr, z_sbp, z_sym], axis=1)
    parts.columns = ["w", "hr", "sbp", "sym"]
    weights = np.array([0.45, 0.20, 0.15, 0.20])

    # missing channels are treated as 0 contribution but the score is
    # renormalised by the weight actually available, so a patient who only
    # weighs themselves is not silently scored as "everything else is fine"
    available = parts.notna()
    contrib = parts.fillna(0.0).to_numpy() * weights
    denom = (available.to_numpy() * weights).sum(axis=1)
    denom = np.where(denom < 0.30, np.nan, denom)   # too little data to score
    return pd.Series(contrib.sum(axis=1) / denom, index=g.index)


RULES = {
    "A": ("Fixed weight rule (>2 kg/3 d)", _rule_a),
    "B": ("Personalised baseline", _rule_b),
    "C": ("Multivariate composite", _rule_c),
}


def score_cohort(obs: pd.DataFrame) -> pd.DataFrame:
    """Attach score_A, score_B, score_C to every patient-day.

    Scores are computed strictly within patient and strictly causally.
    """
    obs = obs.sort_values(["patient_id", "day"]).copy()
    for key, (_label, fn) in RULES.items():
        out = []
        for _pid, g in obs.groupby("patient_id", sort=True):
            out.append(fn(g))
        obs[f"score_{key}"] = pd.concat(out).reindex(obs.index)
    return obs


def apply_thresholds(scored: pd.DataFrame,
                     thresholds: dict | None = None) -> pd.DataFrame:
    """Add boolean alert_A/B/C columns at the given thresholds."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    out = scored.copy()
    for key in RULES:
        out[f"alert_{key}"] = out[f"score_{key}"].fillna(-np.inf) >= thresholds[key]
    return out


if __name__ == "__main__":
    from src.cohort import generate_cohort

    obs, _pts = generate_cohort()
    scored = apply_thresholds(score_cohort(obs))
    for key, (label, _) in RULES.items():
        n = int(scored[f"alert_{key}"].sum())
        cov = float(scored[f"score_{key}"].notna().mean())
        print(f"{key}  {label:34s} alerts={n:6d}  scoreable days={cov:.1%}")
