"""Render every figure used in the case study.

Kaleido needs a local Chrome. If it is not on the default path:

    BROWSER_PATH=/path/to/chrome python scripts/make_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cohort import generate_cohort
from src.rules import score_cohort, apply_thresholds
from src.evaluate import sweep_all, event_detection
from src.charts import tradeoff_chart, patient_timeline, lead_time_chart

obs, pts = generate_cohort()
scored = apply_thresholds(score_cohort(obs))
sweep = sweep_all(scored, pts, n_points=18)

Path("docs").mkdir(exist_ok=True)

tradeoff_chart(sweep, "sensitivity", budget_line=1.0).write_image(
    "docs/fig_tradeoff_sens.png", width=900, height=380, scale=2)
tradeoff_chart(sweep, "ppv", budget_line=1.0).write_image(
    "docs/fig_tradeoff_ppv.png", width=900, height=380, scale=2)

# A patient who actually had an event, windowed around it.
ev_pts = pts[pts["n_events"] > 0]
row = ev_pts.iloc[0]
pid = int(row["patient_id"])
edays = [int(x) for x in str(row["event_days"]).split(";") if x]
lo, hi = max(0, edays[0] - 45), min(int(obs["day"].max()), edays[0] + 10)

patient_timeline(scored[scored["patient_id"] == pid],
                 event_days=edays, window=(lo, hi)).write_image(
    "docs/fig_patient.png", width=900, height=620, scale=2)

evs = {k: event_detection(scored, pts, f"alert_{k}") for k in "ABC"}
lead_time_chart(evs).write_image(
    "docs/fig_leadtime.png", width=900, height=320, scale=2)

print(f"Rendered 4 figures to docs/ (example patient {pid}, events {edays})")
