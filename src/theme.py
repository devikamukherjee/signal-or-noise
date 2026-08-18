"""Validated colour tokens for every chart in the project.

Charts are written against ROLES (series_1, status_critical), never raw hex,
so light/dark and any future rebrand change in exactly one place.

Palette provenance: validated categorical order (adjacent-pair CVD dE >= 8,
normal-vision dE >= 15) plus a reserved status palette that is never used for
a data series.
"""

# --- Categorical series slots: assigned in FIXED order, never cycled. ---
SERIES_LIGHT = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]

SERIES_DARK = [
    "#3987e5", "#d95926", "#199e70", "#c98500",
    "#d55181", "#008300", "#9085e9", "#e66767",
]

# --- Status palette: RESERVED. Never reused as a series colour. ---
# Always shipped with an icon + text label, never colour alone.
STATUS = {
    "good":     "#0ca30c",
    "warning":  "#fab219",
    "serious":  "#ec835a",
    "critical": "#d03b3b",
}

STATUS_ICON = {
    "good":     "●",   # filled circle
    "warning":  "▲",   # triangle
    "serious":  "◆",   # diamond
    "critical": "■",   # square
}

# --- Chart chrome ---
LIGHT = {
    "surface":   "#fcfcfb",
    "plane":     "#f9f9f7",
    "ink":       "#0b0b0b",
    "ink_2":     "#52514e",
    "muted":     "#898781",
    "grid":      "#e1e0d9",
    "axis":      "#c3c2b7",
}

DARK = {
    "surface":   "#1a1a19",
    "plane":     "#0d0d0d",
    "ink":       "#ffffff",
    "ink_2":     "#c3c2b7",
    "muted":     "#898781",
    "grid":      "#2c2c2a",
    "axis":      "#383835",
}

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def tokens(mode: str = "light") -> dict:
    """Return the full token set for a render mode."""
    base = dict(LIGHT if mode == "light" else DARK)
    base["series"] = SERIES_LIGHT if mode == "light" else SERIES_DARK
    base["status"] = STATUS
    base["font"] = FONT
    return base


def apply_layout(fig, mode: str = "light", height: int = 320):
    """Apply recessive chrome to a Plotly figure. Grid and axes stay quiet."""
    t = tokens(mode)
    fig.update_layout(
        height=height,
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        font=dict(family=t["font"], color=t["ink_2"], size=12),
        margin=dict(l=56, r=20, t=32, b=36),
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False,
        linecolor=t["axis"], tickcolor=t["axis"], tickfont=dict(color=t["muted"]),
    )
    fig.update_yaxes(
        gridcolor=t["grid"], griddash="dot", zeroline=False,
        linecolor="rgba(0,0,0,0)", tickfont=dict(color=t["muted"]),
    )
    return fig
