"""Run the full evaluation and write the tables the case study quotes.

    python scripts/run_evaluation.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.cohort import generate_cohort
from src.rules import score_cohort, apply_thresholds, RULES
from src.evaluate import sweep_all, evaluate_rule, operating_point

obs, pts = generate_cohort()
scored = apply_thresholds(score_cohort(obs))
sweep = sweep_all(scored, pts, n_points=22)
sweep.to_csv("data/sweep.csv", index=False)

rows = []
for budget in [0.5, 1.0, 2.0, 4.0]:
    for k in RULES:
        op = operating_point(sweep, k, budget)
        if op.empty:
            continue
        rows.append({
            "attention_budget": budget, "rule": k, "label": RULES[k][0],
            "threshold": round(op["threshold"], 3),
            "burden": round(op["alerts_per_nurse_per_day"], 2),
            "sensitivity": round(op["sensitivity"], 3),
            "ppv": round(op["ppv"], 3),
            "median_lead_days": op["median_lead_time_days"],
            "false_alarms_per_week": round(op["false_alarms_per_nurse_per_week"], 1),
        })
matched = pd.DataFrame(rows)
matched.to_csv("data/burden_matched.csv", index=False)

print("\n=== BURDEN-MATCHED COMPARISON ===")
print(matched.to_string(index=False))
print("\nWrote data/sweep.csv and data/burden_matched.csv")
