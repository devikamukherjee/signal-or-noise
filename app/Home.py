"""Signal or Noise - clinician triage interface.

The interface is deliberately a WORKLIST, not a dashboard. A heart-failure
nurse's morning question is not "how is the cohort trending", it is "which of
my 200 patients do I phone before lunch, and why". So the primary surface is a
ranked, workable, dismissable queue - and the number the user is asked to
control is not a model threshold but their own attention budget.

Run:  streamlit run app/Home.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src.cohort import generate_cohort, CohortConfig
from src.rules import score_cohort, RULES
from src.evaluate import sweep_all, evaluate_rule, build_episodes
from src.charts import (tradeoff_chart, patient_timeline, risk_band,
                        status_chip_html)
from src.theme import STATUS, STATUS_ICON
from src.rationale import explain_alert

st.set_page_config(page_title="Signal or Noise · HF triage",
                   page_icon="◆", layout="wide")


# --------------------------------------------------------------------------
# Data (cached - generation + scoring is ~8s)
# --------------------------------------------------------------------------


@st.cache_data(show_spinner="Generating cohort and scoring rules…")
def load(n_patients: int = 200, seed: int = 20260814):
    obs, pts = generate_cohort(CohortConfig(n_patients=n_patients, seed=seed))
    scored = score_cohort(obs)
    sweep = sweep_all(scored, pts, n_points=18)
    return scored, pts, sweep


scored, pts, sweep = load()
MAX_DAY = int(scored["day"].max())


# --------------------------------------------------------------------------
# Controls - phrased in the nurse's units, not the model's
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Service settings")
    rule_key = st.radio(
        "Alerting rule",
        options=list(RULES.keys()),
        format_func=lambda k: f"{k} · {RULES[k][0]}",
        index=2,
    )
    budget = st.slider(
        "Alerts I can work per day", 0.2, 5.0, 1.0, 0.1,
        help="Your attention budget. The threshold is set to fit it, rather "
             "than you being asked to pick an abstract score cutoff.",
    )
    today = st.slider("Simulated day", 30, MAX_DAY, min(120, MAX_DAY))
    st.divider()
    st.caption("Synthetic cohort. No real patient data. "
               "Ground truth is known by construction, which is the point.")

# Translate the attention budget into the threshold that delivers it.
rs = sweep[sweep["rule"] == rule_key].sort_values("alerts_per_nurse_per_day")
feasible = rs[rs["alerts_per_nurse_per_day"] <= budget]
op = feasible.iloc[-1] if len(feasible) else rs.iloc[0]
threshold = float(op["threshold"])

score_col = f"score_{rule_key}"
work = scored.copy()
work["alert"] = work[score_col].fillna(-np.inf) >= threshold
metrics = evaluate_rule(work, pts, "alert")


# --------------------------------------------------------------------------
# Header - the operating point, stated honestly
# --------------------------------------------------------------------------

st.markdown("## Morning worklist")
st.caption(f"Rule {rule_key} · {RULES[rule_key][0]} · "
           f"threshold {threshold:.2f} · panel of 200")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Alerts per day", f"{metrics['alerts_per_nurse_per_day']:.1f}")
c2.metric("Of those, real", f"{metrics['ppv']:.0%}",
          help="Positive predictive value at this operating point.")
c3.metric("Events caught", f"{metrics['sensitivity']:.0%}")
c4.metric("Median warning", f"{metrics['median_lead_time_days']:.0f} d")

st.warning(
    f"At this setting you will work about "
    f"**{metrics['false_alarms_per_nurse_per_week']:.0f} false alarms a week** "
    f"to catch **{metrics['sensitivity']:.0%}** of events. "
    "That trade is the design decision, and it belongs to the service, "
    "not to the model.",
    icon="⚠️",
)


# --------------------------------------------------------------------------
# The worklist
# --------------------------------------------------------------------------

LOOKBACK = 3   # an alert stays on the list for this many days
todays = work[(work["day"] <= today) & (work["day"] > today - LOOKBACK)
              & work["alert"]]

if "dismissed" not in st.session_state:
    st.session_state.dismissed = set()

rows = []
for pid, g in todays.groupby("patient_id"):
    latest = g.sort_values("day").iloc[-1]
    band = risk_band(float(latest[score_col]))
    rows.append({
        "patient_id": int(pid),
        "score": float(latest[score_col]),
        "band": band,
        "day": int(latest["day"]),
        "_truth": bool(latest["event_within_7d"]),
    })

wl = pd.DataFrame(rows).sort_values("score", ascending=False)
wl = wl[~wl["patient_id"].isin(st.session_state.dismissed)]

left, right = st.columns([1.05, 1.45], gap="large")

with left:
    st.markdown(f"#### {len(wl)} patient(s) flagged · day {today}")
    if wl.empty:
        st.success("Nothing on the list. A quiet morning is a valid outcome — "
                   "and a rule that never produces one is not tuned.",
                   icon="✓")
    for _, r in wl.iterrows():
        pid = int(r["patient_id"])
        with st.container(border=True):
            a, b = st.columns([3, 1])
            with a:
                st.markdown(
                    f"**Patient {pid}** &nbsp; "
                    f"{status_chip_html(r['band'])}"
                    f"<br><span style='color:#52514e;font-size:0.86rem'>"
                    f"{explain_alert(scored, pid, int(r['day']), rule_key)}"
                    f"</span>",
                    unsafe_allow_html=True,
                )
            with b:
                st.markdown(f"<div style='text-align:right;font-size:1.4rem;"
                            f"font-variant-numeric:tabular-nums'>"
                            f"{r['score']:.1f}</div>",
                            unsafe_allow_html=True)
                if st.button("Review", key=f"rev{pid}", width='stretch'):
                    st.session_state.selected = pid
                if st.button("Dismiss", key=f"dis{pid}", width='stretch'):
                    st.session_state.dismissed.add(pid)
                    st.rerun()

with right:
    sel = st.session_state.get("selected") or (
        int(wl.iloc[0]["patient_id"]) if not wl.empty else None)
    if sel is None:
        st.info("Select a patient to review their signals.")
    else:
        prow = pts[pts["patient_id"] == sel].iloc[0]
        st.markdown(f"#### Patient {sel}")
        st.caption(f"Age {prow['age']} · NYHA {prow['nyha_class']} · "
                   f"adherence {prow['adherence']:.0%}")
        edays = [int(x) for x in str(prow["event_days"]).split(";") if x]
        d = scored[scored["patient_id"] == sel]
        fig = patient_timeline(d, event_days=edays,
                               window=(max(0, today - 45), today))
        st.plotly_chart(fig, width='stretch',
                        config={"displayModeBar": False})


# --------------------------------------------------------------------------
# The service-level view
# --------------------------------------------------------------------------

st.divider()
st.markdown("### What this setting costs")
st.caption("Every rule swept across every threshold. The x axis is the nurse's "
           "day, not the model's score.")

tab1, tab2 = st.tabs(["Events caught", "Alerts that were real"])
with tab1:
    st.plotly_chart(tradeoff_chart(sweep, "sensitivity", budget_line=budget),
                    width='stretch')
with tab2:
    st.plotly_chart(tradeoff_chart(sweep, "ppv", budget_line=budget),
                    width='stretch')
