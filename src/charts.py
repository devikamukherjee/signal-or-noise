"""Charts. Every figure in the app and the case study is built here.

DESIGN RULES ENFORCED IN THIS FILE
----------------------------------
1. Never a dual y-axis. Two measures on different scales become two panels or
   small multiples. (The single most common chart error, and especially
   tempting for vitals - weight and heart rate on one plot with two scales is
   unreadable and invites false visual correlation.)
2. Categorical colours are assigned in FIXED slot order and never cycled. Rule
   A is always slot 1, B always slot 2, C always slot 3, whatever is filtered.
3. Status colours (good/warning/serious/critical) are reserved. They never
   double as a series colour, and they always ship with an icon + text label
   so meaning never rides on hue alone.
4. Grid and axes recede; data is the only prominent ink.
5. Every chart has a hover layer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.theme import tokens, apply_layout, STATUS, STATUS_ICON
from src.rules import RULES

RULE_SLOT = {"A": 0, "B": 1, "C": 2}   # fixed, never reassigned


# --------------------------------------------------------------------------
# The headline chart: attention budget vs how much you catch
# --------------------------------------------------------------------------


def tradeoff_chart(sweep: pd.DataFrame, y: str = "sensitivity",
                   mode: str = "light", budget_line: float | None = 1.0,
                   max_burden: float = 6.0) -> go.Figure:
    """Sensitivity (or PPV) against alert burden, one line per rule.

    Form choice: a relationship between two continuous quantities, read as a
    trajectory -> line with markers. Not a bar chart, because the x axis is
    continuous and the ORDER along it is the meaning.
    """
    t = tokens(mode)
    fig = go.Figure()

    ylab = {"sensitivity": "Events detected",
            "ppv": "Alerts that were real (PPV)"}[y]

    for key in ["A", "B", "C"]:
        sub = (sweep[(sweep["rule"] == key)
                     & (sweep["alerts_per_nurse_per_day"] <= max_burden)]
               .sort_values("alerts_per_nurse_per_day"))
        colour = t["series"][RULE_SLOT[key]]
        fig.add_trace(go.Scatter(
            x=sub["alerts_per_nurse_per_day"],
            y=sub[y],
            name=f"{key} · {RULES[key][0]}",
            mode="lines+markers",
            line=dict(color=colour, width=2),
            marker=dict(size=8, color=colour,
                        line=dict(width=2, color=t["surface"])),
            customdata=np.stack([sub["ppv"], sub["sensitivity"],
                                 sub["threshold"]], axis=-1),
            hovertemplate=(
                "<b>%{fullData.name}</b><br>"
                "Alerts/nurse/day: %{x:.2f}<br>"
                "Sensitivity: %{customdata[1]:.0%}<br>"
                "PPV: %{customdata[0]:.0%}<br>"
                "Threshold: %{customdata[2]:.2f}<extra></extra>"),
        ))

    if budget_line is not None:
        fig.add_vline(
            x=budget_line, line_width=1, line_dash="dash",
            line_color=t["muted"],
            # bottom-right: the top-right corner is where the curves saturate,
            # so a label there sits on top of the data
            annotation_text=f"  attention budget · {budget_line:g}/day",
            annotation_position="bottom right",
            annotation_font=dict(color=t["muted"], size=11),
        )

    apply_layout(fig, mode, height=380)
    fig.update_yaxes(title_text=ylab, tickformat=".0%", range=[0, 1.02])
    fig.update_xaxes(title_text="Alert episodes per nurse per day (panel of 200)")
    return fig


# --------------------------------------------------------------------------
# Patient detail: small multiples, NEVER a dual axis
# --------------------------------------------------------------------------


SIGNAL_PANELS = [
    ("weight_kg",     "Weight (kg)",        0),
    ("hr_bpm",        "Heart rate (bpm)",   1),
    ("sbp_mmhg",      "Systolic BP (mmHg)", 2),
    ("symptom_score", "Breathlessness (0-5)", 3),
]


def patient_timeline(obs_p: pd.DataFrame, event_days: list[int] | None = None,
                     baseline_window: int = 28, mode: str = "light",
                     window: tuple[int, int] | None = None) -> go.Figure:
    """Four stacked panels on a shared time axis.

    Small multiples rather than one overloaded plot: the four signals have
    incompatible units, and the clinical read is 'do these move TOGETHER',
    which aligned panels answer and a dual axis actively obscures.
    """
    t = tokens(mode)
    d = obs_p.sort_values("day")
    if window:
        d = d[(d["day"] >= window[0]) & (d["day"] <= window[1])]

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.055,
        subplot_titles=[lbl for _c, lbl, _s in SIGNAL_PANELS],
    )

    for row, (col, _lbl, slot) in enumerate(SIGNAL_PANELS, start=1):
        colour = t["series"][slot]
        vals = d[col]
        # personal baseline: trailing median, the reference the nurse reads against
        base = vals.rolling(baseline_window, min_periods=5).median().shift(1)

        fig.add_trace(go.Scatter(
            x=d["day"], y=base, name="personal baseline",
            mode="lines", line=dict(color=t["muted"], width=1, dash="dot"),
            hoverinfo="skip", showlegend=(row == 1),
        ), row=row, col=1)

        fig.add_trace(go.Scatter(
            x=d["day"], y=vals, name=_lbl,
            mode="lines+markers",
            connectgaps=False,           # missed days are VISIBLE, not smoothed over
            line=dict(color=colour, width=2),
            marker=dict(size=5, color=colour),
            showlegend=False,
            hovertemplate="Day %{x} · %{y}<extra></extra>",
        ), row=row, col=1)

    for d0 in (event_days or []):
        if window and not (window[0] <= d0 <= window[1]):
            continue
        fig.add_vline(x=d0, line_width=1.5, line_color=STATUS["critical"],
                      line_dash="solid", opacity=0.55)

    apply_layout(fig, mode, height=620)
    fig.update_layout(hovermode="x unified", margin=dict(l=64, r=20, t=44, b=40))
    fig.update_xaxes(title_text="Day in programme", row=4, col=1)
    for ann in fig.layout.annotations:
        ann.font.update(size=12, color=t["ink_2"])
    return fig


# --------------------------------------------------------------------------
# Worklist support: sparkline + status chip
# --------------------------------------------------------------------------


def risk_band(score: float, thresholds=(1.5, 2.5, 3.5)) -> str:
    """Map a composite score to a RESERVED status role.

    Returned as a role name, not a colour - the caller pairs it with an icon
    and a text label so the state is never carried by hue alone.
    """
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return "good"
    if score >= thresholds[2]:
        return "critical"
    if score >= thresholds[1]:
        return "serious"
    if score >= thresholds[0]:
        return "warning"
    return "good"


def status_chip_html(role: str, label: str | None = None) -> str:
    """Icon + colour + text. Never colour alone."""
    label = label or role.capitalize()
    return (f'<span style="white-space:nowrap;color:{STATUS[role]};'
            f'font-weight:600">{STATUS_ICON[role]} '
            f'<span style="color:inherit">{label}</span></span>')


def sparkline(values: pd.Series, mode: str = "light",
              slot: int = 0, height: int = 40) -> go.Figure:
    """Bare trend mark for a worklist row. No axes, no legend, no chrome."""
    t = tokens(mode)
    fig = go.Figure(go.Scatter(
        y=values.to_numpy(), mode="lines",
        line=dict(color=t["series"][slot], width=2),
        hoverinfo="skip",
    ))
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


# --------------------------------------------------------------------------
# Lead-time distribution
# --------------------------------------------------------------------------


def lead_time_chart(ev_by_rule: dict[str, pd.DataFrame],
                    mode: str = "light") -> go.Figure:
    """How much warning did the detected events actually buy?

    Form: distribution across a small ordinal range (1-7 days) -> grouped bars,
    with a 2px surface gap between adjacent bars.
    """
    t = tokens(mode)
    fig = go.Figure()
    for key, ev in ev_by_rule.items():
        det = ev[ev["detected"]]
        counts = (det["lead_time_days"].value_counts()
                  .reindex(range(1, 8), fill_value=0).sort_index())
        colour = t["series"][RULE_SLOT[key]]
        fig.add_trace(go.Bar(
            x=counts.index, y=counts.to_numpy(),
            name=f"{key} · {RULES[key][0]}",
            marker=dict(color=colour, line=dict(width=2, color=t["surface"])),
            hovertemplate="%{y} events · %{x} days warning<extra></extra>",
        ))
    apply_layout(fig, mode, height=320)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06,
                      hovermode="closest")
    fig.update_xaxes(title_text="Days of warning before event",
                     dtick=1)
    fig.update_yaxes(title_text="Events detected")
    return fig
