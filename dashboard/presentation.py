"""Small reusable presentation primitives for the Streamlit dashboard."""

from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import streamlit as st

INK = "#EFF3FC"
MUTED = "#AFBDD3"
CYAN = "#84DCEF"
VIOLET = "#B6A3FC"
BLUE = "#5678A8"
GRID = "#26354F"

STYLES = """
<style>
.atlas-kicker { color: #84DCEF; font: 650 .83rem/1.45 system-ui; letter-spacing: .14em; text-transform: uppercase; margin: 0 0 .65rem; }
.atlas-heading { margin: .2rem 0 .65rem; }
.atlas-heading h1 { margin: 0; padding: 0; color: #EFF3FC; font: 400 clamp(2.15rem, 4.8vw, 3.45rem)/1.03 Georgia, serif; letter-spacing: -.052em; }
.atlas-heading .atlas-lead { max-width: 66ch; color: #B9C7DA; font-size: 1rem; line-height: 1.56; margin: .7rem 0 .1rem; }
.atlas-heading .atlas-lead strong { display: block; color: #EFF3FC; margin-bottom: .2rem; }
.stMain [data-testid="stHeading"] h2 { font-size: clamp(1.4rem, 2.35vw, 1.85rem); }
.atlas-hero h1 { font-size: clamp(3rem, 5.8vw, 5.25rem); max-width: 14ch; text-wrap: balance; }
.atlas-hero { padding-top: .8rem; padding-bottom: .7rem; }
.atlas-mark { border-bottom: 1px solid #30415D; margin: .95rem 0 .65rem; padding: 0 0 1.2rem; }
.atlas-mark i { position: relative; width: 30px; height: 30px; border: 1px solid #84DCEF; border-radius: 50%; float: left; margin: .2rem .62rem 0 0; }
.atlas-mark i::before { content: ""; position: absolute; inset: 0 7px; border: 1px solid #84DCEF; border-radius: 50%; }
.atlas-mark i::after { content: ""; position: absolute; top: 50%; left: 0; right: 0; border-top: 1px solid #84DCEF; }
.atlas-mark strong { display: block; color: #EFF3FC; font: 400 1.35rem Georgia, serif; }
.atlas-mark span { display: block; color: #AFBDD3; font-size: .82rem; margin-top: .1rem; }
.atlas-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 135px),1fr)); gap: .65rem; }
.atlas-metric { background: #131F34; border: 1px solid #2A3B55; border-radius: .75rem; padding: .85rem .9rem .95rem; }
.atlas-metric span { display: block; color: #B9C7DA; font: 550 .88rem/1.35 system-ui; }
.atlas-metric strong { display: block; color: #EFF3FC; font: 550 clamp(1.32rem, 2.25vw, 2.05rem)/1.15 system-ui; font-variant-numeric: tabular-nums; margin: .3rem 0 0; }
.atlas-metric small { display: block; color: #AFBDD3; font-size: .81rem; line-height: 1.36; margin-top: .32rem; }
.atlas-violet { border-color: #514874; }
.atlas-cyan { border-color: #366372; }
.atlas-evidence { padding: .85rem 1rem; margin: .24rem 0; background: #101B30; border-left: 3px solid #84DCEF; border-radius: 0 .55rem .55rem 0; color: #E1EAF9; font-size: .98rem; line-height: 1.55; }
.atlas-evidence strong { color: #EFF3FC; margin-inline-end: .27rem; }
.atlas-source { color: #AFBDD3; font: 500 .82rem/1.45 system-ui; margin: .15rem 0 .5rem; }
:focus-visible { outline: 2px solid #84DCEF; outline-offset: 3px; }
@media (max-width: 640px) { .atlas-hero { padding-top: 0; } .atlas-hero h1 { max-width: 11ch; } }
</style>
"""

MARK = """
<div class="atlas-mark">
<i aria-hidden="true"></i>
<strong>Research Atlas</strong>
</div>
"""


def number(value: int) -> str:
    return f"{value:,}"


def percent(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}%}"


def heading(kicker: str, title: str, lead: str, *, hero: bool = False) -> None:
    css = "atlas-heading atlas-hero" if hero else "atlas-heading"
    st.html(
        f'<header class="{css}"><p class="atlas-kicker">{escape(kicker)}</p>'
        f'<h1>{escape(title)}</h1><p class="atlas-lead">'
        f"<strong>What am I looking at?</strong>{escape(lead)}</p></header>"
    )


def metrics(items: list[tuple[str, str, str]], accent: str = "") -> None:
    tiles = "".join(
        f'<div class="atlas-metric {accent}"><span>{escape(label)}</span>'
        f"<strong>{escape(value)}</strong><small>{escape(note)}</small></div>"
        for label, value, note in items
    )
    st.html(f'<div class="atlas-metrics">{tiles}</div>')


def evidence(label: str, text: str) -> None:
    st.html(
        f'<div class="atlas-evidence"><strong>{escape(label)}</strong> {escape(text)}</div>'
    )


def source(text: str) -> None:
    st.html(f'<p class="atlas-source">{escape(text)}</p>')


def chart(fig: go.Figure, key: str, *, height: int = 300) -> None:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        font={"family": "system-ui, sans-serif", "color": INK, "size": 13},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 8, "r": 12, "b": 30, "t": 38},
        legend={
            "orientation": "h",
            "y": 1.025,
            "yanchor": "bottom",
            "x": 0,
            "font": {"size": 12},
        },
        hoverlabel={"bgcolor": "#192841", "font": {"color": INK}},
    )
    fig.update_xaxes(gridcolor=GRID, automargin=True, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, automargin=True, zerolinecolor=GRID)
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "scrollZoom": False},
        key=key,
    )
