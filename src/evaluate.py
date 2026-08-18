"""Stage 3 - Evaluation. The load-bearing analysis of the whole project.

The claim this stage exists to test: in remote HF monitoring the binding
constraint is not model accuracy, it is HUMAN ATTENTION. A rule that catches
every event while generating forty alerts a morning is not a good rule,
because the nurse stops reading them.

So the headline metric is not AUC. It is the tradeoff between:

  ALERT BURDEN   alert episodes per nurse per day, at a stated panel size
  PPV            of the episodes a nurse works through, what fraction are real
  SENSITIVITY    of the events that happened, what fraction were flagged
  LEAD TIME      how many days of warning the flagged ones actually bought

EPISODES, NOT DAYS
------------------
Consecutive alert days for one patient are ONE piece of work for a nurse, not
five. Counting alert-days inflates burden and flatters PPV. Everything here is
computed over merged alert episodes, which is also how a real system would
behave (it does not re-page you daily about the same patient).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.rules import RULES

# Consecutive alert days separated by <= this many quiet days are one episode.
EPISODE_GAP_DAYS = 2

# The clinically actionable window: an alert is useful if it lands in the
# 7 days before an event. Earlier than that and it is not actionable; after
# the event it is not a warning.
RISK_WINDOW_DAYS = 7

# A nurse's panel. Burden is reported per nurse per day at this size.
DEFAULT_PANEL_SIZE = 200


# --------------------------------------------------------------------------
# Episode construction
# --------------------------------------------------------------------------


def build_episodes(df: pd.DataFrame, alert_col: str,
                   gap_days: int = EPISODE_GAP_DAYS) -> pd.DataFrame:
    """Merge consecutive alert days into episodes.

    Returns one row per episode: patient_id, start_day, end_day, n_days,
    is_true_positive.
    """
    a = df.loc[df[alert_col], ["patient_id", "day", "event_within_7d"]].copy()
    if a.empty:
        return pd.DataFrame(columns=["patient_id", "start_day", "end_day",
                                     "n_days", "is_true_positive"])
    a = a.sort_values(["patient_id", "day"])
    prev = a.groupby("patient_id")["day"].shift(1)
    gap = a["day"] - prev
    new_ep = gap.isna() | (gap > gap_days + 1)
    a["ep_id"] = new_ep.groupby(a["patient_id"]).cumsum()

    eps = a.groupby(["patient_id", "ep_id"], as_index=False).agg(
        start_day=("day", "min"),
        end_day=("day", "max"),
        n_days=("day", "size"),
        is_true_positive=("event_within_7d", "any"),
    )
    return eps.drop(columns="ep_id")


# --------------------------------------------------------------------------
# Event-level detection
# --------------------------------------------------------------------------


def _alert_lookup(df: pd.DataFrame, alert_col: str,
                  n_patients: int, n_days: int) -> np.ndarray:
    """Dense (patient, day) boolean grid - fast membership tests."""
    grid = np.zeros((n_patients + 1, n_days), dtype=bool)
    a = df.loc[df[alert_col], ["patient_id", "day"]]
    grid[a["patient_id"].to_numpy(), a["day"].to_numpy()] = True
    return grid


def event_detection(df: pd.DataFrame, pts: pd.DataFrame, alert_col: str,
                    window: int = RISK_WINDOW_DAYS) -> pd.DataFrame:
    """One row per real event: was it detected, and with how much lead time."""
    n_patients = int(pts["patient_id"].max())
    n_days = int(df["day"].max()) + 1
    grid = _alert_lookup(df, alert_col, n_patients, n_days)

    rows = []
    for _, r in pts.iterrows():
        if not r["event_days"]:
            continue
        for d in (int(x) for x in str(r["event_days"]).split(";") if x):
            lo, hi = max(0, d - window), d
            fired = np.flatnonzero(grid[int(r["patient_id"]), lo:hi])
            detected = fired.size > 0
            lead = int(d - (lo + fired[0])) if detected else np.nan
            rows.append({
                "patient_id": int(r["patient_id"]),
                "event_day": d,
                "detected": detected,
                "lead_time_days": lead,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Headline metrics
# --------------------------------------------------------------------------


def evaluate_rule(df: pd.DataFrame, pts: pd.DataFrame, alert_col: str,
                  panel_size: int = DEFAULT_PANEL_SIZE) -> dict:
    """Compute the four headline numbers for one rule at one threshold."""
    n_patients = int(pts["patient_id"].nunique())
    n_days = int(df["day"].max()) + 1

    eps = build_episodes(df, alert_col)
    n_eps = len(eps)
    n_tp = int(eps["is_true_positive"].sum()) if n_eps else 0

    ev = event_detection(df, pts, alert_col)
    n_events = len(ev)
    n_detected = int(ev["detected"].sum()) if n_events else 0

    # Episodes per nurse per day, scaled to the stated panel size.
    burden = (n_eps / (n_patients * n_days)) * panel_size

    return {
        "episodes": n_eps,
        "true_positive_episodes": n_tp,
        "ppv": (n_tp / n_eps) if n_eps else np.nan,
        "events": n_events,
        "events_detected": n_detected,
        "sensitivity": (n_detected / n_events) if n_events else np.nan,
        "alerts_per_nurse_per_day": burden,
        "median_lead_time_days": (
            float(ev.loc[ev["detected"], "lead_time_days"].median())
            if n_detected else np.nan),
        "false_alarms_per_nurse_per_week": (
            ((n_eps - n_tp) / (n_patients * n_days)) * panel_size * 7),
    }


# --------------------------------------------------------------------------
# The tradeoff sweep - the chart the whole project is built around
# --------------------------------------------------------------------------


def sweep_rule(scored: pd.DataFrame, pts: pd.DataFrame, key: str,
               n_points: int = 26,
               panel_size: int = DEFAULT_PANEL_SIZE) -> pd.DataFrame:
    """Sweep a rule's threshold and record the tradeoff at each point.

    Thresholds are taken from quantiles of the rule's own score distribution,
    so every rule is swept across a comparable range of operating burdens
    rather than an arbitrary fixed grid.
    """
    col = f"score_{key}"
    s = scored[col].dropna()
    # Log-spaced in the UPPER TAIL. A linear quantile grid wastes most of its
    # points on burdens no service would ever run at, and leaves the low-burden
    # region - where the actual staffing decision is made - almost unsampled.
    tail = np.logspace(np.log10(0.25), np.log10(0.0004), n_points)
    qs = 1.0 - tail
    thresholds = np.unique(np.quantile(s, qs))

    rows = []
    work = scored.copy()
    for t in thresholds:
        work["_alert"] = work[col].fillna(-np.inf) >= t
        m = evaluate_rule(work, pts, "_alert", panel_size=panel_size)
        m["rule"] = key
        m["rule_label"] = RULES[key][0]
        m["threshold"] = float(t)
        rows.append(m)
    return pd.DataFrame(rows)


def sweep_all(scored: pd.DataFrame, pts: pd.DataFrame, **kw) -> pd.DataFrame:
    return pd.concat([sweep_rule(scored, pts, k, **kw) for k in RULES],
                     ignore_index=True)


def operating_point(sweep: pd.DataFrame, key: str,
                    max_alerts_per_day: float) -> pd.Series:
    """Best achievable sensitivity for a rule WITHIN a nurse's attention budget.

    This is the question a service actually asks: given that my nurse can work
    through N alerts a morning, which rule finds the most patients?
    """
    sub = sweep[(sweep["rule"] == key)
                & (sweep["alerts_per_nurse_per_day"] <= max_alerts_per_day)]
    if sub.empty:
        return pd.Series(dtype=float)
    return sub.loc[sub["sensitivity"].idxmax()]


if __name__ == "__main__":
    from src.cohort import generate_cohort
    from src.rules import score_cohort, apply_thresholds, DEFAULT_THRESHOLDS

    obs, pts = generate_cohort()
    scored = apply_thresholds(score_cohort(obs))

    print(f"{'rule':36s} {'alerts/day':>10s} {'PPV':>7s} {'sens':>7s} "
          f"{'lead':>6s} {'false/wk':>9s}")
    for key, (label, _) in RULES.items():
        m = evaluate_rule(scored, pts, f"alert_{key}")
        print(f"{label:36s} {m['alerts_per_nurse_per_day']:10.1f} "
              f"{m['ppv']:7.1%} {m['sensitivity']:7.1%} "
              f"{m['median_lead_time_days']:6.1f} "
              f"{m['false_alarms_per_nurse_per_week']:9.1f}")
