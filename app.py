"""
DeepPoly: interactive companion demo for a paper presentation.

Paper: G. Singh, T. Gehr, M. Püschel, M. Vechev.
       "An Abstract Domain for Certifying Neural Networks", POPL 2019.

Run:   streamlit run app.py
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from deeppoly_engine import (
    BackSubstitutionEngine,
    DeepPolyVerifier,
    IBPVerifier,
    LinearForm,
    NeuronRegime,
    TracePartitioningVerifier,
    compute_rotation_interval_box,
    rotate_image,
)
from models.mnist_model import load_mnist_network, load_mnist_samples
from models.paper_example import get_paper_example_network

# ==============================================================================
# Presenter details: edit these two lines
# ==============================================================================
COURSE = "CS528"
PRESENTER = "Gaurav Dewangan/Ashutosh Shrivastava"

# ==============================================================================
# Design tokens (taken from the slide deck)
# ==============================================================================
BG = "#0E131B"
CARD = "#182130"
CARD_2 = "#141C29"
LINE = "#26324A"
TEXT = "#EAF0F6"
MUTED = "#8E9BB0"
TEAL = "#2DD4BF"
BLUE = "#6EA8FE"
AMBER = "#F0B75D"
CORAL = "#F26B6B"
GREEN = "#4ADE80"
GREY = "#5B6880"

SERIF = "Cambria, 'Source Serif 4', Georgia, 'Times New Roman', serif"
SANS = "'Segoe UI', Calibri, 'Helvetica Neue', Arial, sans-serif"
MONO = "Consolas, 'Cascadia Mono', 'JetBrains Mono', Menlo, monospace"

st.set_page_config(
    page_title="DeepPoly · Interactive demo",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
:root {
  --bg: #0E131B; --card: #182130; --card2: #141C29; --line: #26324A;
  --text: #EAF0F6; --muted: #8E9BB0; --teal: #2DD4BF; --blue: #6EA8FE;
  --amber: #F0B75D; --coral: #F26B6B; --green: #4ADE80;
  --serif: Cambria, 'Source Serif 4', Georgia, 'Times New Roman', serif;
  --sans: 'Segoe UI', Calibri, 'Helvetica Neue', Arial, sans-serif;
  --mono: Consolas, 'Cascadia Mono', 'JetBrains Mono', Menlo, monospace;
}
html, body, .stApp, [class*="css"] { font-family: var(--sans); }
.stApp { background: var(--bg); color: var(--text); }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1440px; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], .stDeployButton, footer { display: none !important; }

/* typography: larger for projectors */
.stApp p, .stApp li, .stApp label, .stMarkdown { font-size: 1.02rem; line-height: 1.55; }
h1, h2, h3, h4, h5 { font-family: var(--serif) !important; letter-spacing: -0.01em; color: var(--text); }
h3 { font-size: 1.45rem !important; font-weight: 700 !important; }
h4 { font-size: 1.18rem !important; font-weight: 700 !important; }
code { font-family: var(--mono) !important; color: var(--text); background: rgba(110,168,254,.10); padding: .05rem .3rem; border-radius: 4px; }

/* masthead */
.mast { display:flex; justify-content:space-between; align-items:flex-end; gap:1.5rem;
        border-bottom:1px solid var(--line); padding-bottom: 1rem; margin-bottom: .6rem; }
.eyebrow { font-size:.78rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; color: var(--teal); }
.mast h1 { font-family: var(--serif); font-size: 2.35rem; line-height:1.1; margin:.25rem 0 .35rem 0; padding:0; font-weight:700; }
.mast .sub { color: var(--muted); font-size: 1.0rem; }
.mast .sub i { color: var(--text); font-style: italic; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height: 3rem; padding: 0 1.1rem; border-radius: 8px 8px 0 0; }
.stTabs [data-baseweb="tab"] p { font-size: 1.02rem !important; font-weight: 600; color: var(--muted); }
.stTabs [aria-selected="true"] p { color: var(--text) !important; }
.stTabs [aria-selected="true"] { background: var(--card); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--teal); height: 3px; }

/* section kicker + lede */
.kicker { font-size:.74rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; color: var(--teal); margin: .9rem 0 .15rem 0; }
.lede { color: var(--muted); font-size: 1.04rem; margin-bottom: .6rem; max-width: 70rem; }
.lede b { color: var(--text); }

/* cards */
.card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.15rem; margin-bottom: .75rem; }
.card.slim { padding: .7rem .95rem; }
.card h5 { margin: 0 0 .35rem 0; font-size: .78rem !important; font-family: var(--sans) !important; letter-spacing: .12em;
           text-transform: uppercase; color: var(--muted); font-weight: 700 !important; }
.card .big { font-family: var(--mono); font-size: 1.5rem; font-weight: 700; }
.card .small { color: var(--muted); font-size: .92rem; margin-top: .3rem; line-height: 1.5; }
.card.ok    { border-left: 4px solid var(--teal); }
.card.fail  { border-left: 4px solid var(--coral); }
.card.warn  { border-left: 4px solid var(--amber); }
.card.info  { border-left: 4px solid var(--blue); }
.verdict { display:inline-block; font-weight:800; letter-spacing:.06em; font-size:.82rem; padding:.22rem .6rem; border-radius:6px; }
.verdict.ok   { background: rgba(45,212,191,.15); color: var(--teal); }
.verdict.fail { background: rgba(242,107,107,.15); color: var(--coral); }
.verdict.warn { background: rgba(240,183,93,.15); color: var(--amber); }
.mono { font-family: var(--mono); }
.teal { color: var(--teal); } .coral { color: var(--coral); } .amber { color: var(--amber); } .blue { color: var(--blue); } .muted { color: var(--muted); } .green { color: var(--green); }

/* step explanation rows */
.row { display:grid; grid-template-columns: 4.2rem 1fr; gap:.7rem; padding:.45rem 0; border-top:1px solid var(--line); }
.row:first-of-type { border-top: none; }
.tag { font-size:.7rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase; border-radius:5px; padding:.15rem .35rem; text-align:center; height: fit-content; }
.tag.aff { background: rgba(45,212,191,.13); color: var(--teal); }
.tag.relu { background: rgba(240,183,93,.13); color: var(--amber); }
.tag.in { background: rgba(110,168,254,.13); color: var(--blue); }
.tag.goal { background: rgba(242,107,107,.13); color: var(--coral); }

/* legend */
.legend { display:flex; flex-wrap:wrap; gap: .3rem .8rem; font-size:.8rem; white-space:nowrap; color: var(--muted); margin: -.4rem 0 .2rem 0; }
.legend span.dot { display:inline-block; width:.8rem; height:.8rem; border-radius:50%; border:2px solid; margin-right:.35rem; vertical-align:-1px; }
.legend span.sq { display:inline-block; width:.8rem; height:.8rem; border-radius:3px; border:2px solid; margin-right:.35rem; vertical-align:-1px; }
.legend span.ln { display:inline-block; width:1.2rem; height:3px; margin-right:.35rem; vertical-align:3px; border-radius:2px; }

/* presenter note */
.note { background: rgba(240,183,93,.08); border: 1px dashed rgba(240,183,93,.55); color: #F6D9A6; border-radius: 10px;
        padding: .7rem .95rem; margin: .4rem 0 .8rem 0; font-size: .95rem; }
.note b { color: var(--amber); }

/* widgets */
.stButton > button { border-radius: 8px; border: 1px solid var(--line); background: var(--card); color: var(--text); font-weight: 600; }
.stButton > button:hover { border-color: var(--teal); color: var(--teal); }
[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 12px !important; background: var(--card2); }
[data-testid="stExpander"] summary p { font-weight: 600; }
[data-testid="stImage"] img { border-radius: 8px; border: 1px solid var(--line); image-rendering: pixelated; }
[data-testid="stImageCaption"], [data-testid="caption"] { color: var(--muted) !important; font-size: .85rem !important; }
div[role="radiogroup"] { gap: .35rem; flex-wrap: wrap; }
div[role="radiogroup"] > label { background: var(--card); border: 1px solid var(--line); border-radius: 999px; padding: .25rem .85rem .25rem .55rem; margin-right: 0 !important; }
div[role="radiogroup"] > label:has(input:checked) { border-color: var(--teal); background: rgba(45,212,191,.10); }
table { font-size: .95rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ==============================================================================
# Small helpers
# ==============================================================================
_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def xn(idx: int) -> str:
    """Display name with subscript for variable index idx (0-based)."""
    return "x" + str(idx + 1).translate(_SUB)


def f(v: float, d: int = 3) -> str:
    """Compact number formatting with a real minus sign."""
    if v is None or not np.isfinite(v):
        return "∞" if (v is not None and v > 0) else "−∞"
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace("-", "−")


def iv(lo: float, hi: float, d: int = 3) -> str:
    return f"[{f(lo, d)}, {f(hi, d)}]"


def form_str(lf: LinearForm, names: List[str], d: int = 3) -> str:
    parts = []
    for j, c in enumerate(lf.coeffs):
        if abs(c) < 1e-9:
            continue
        name = names[j] if j < len(names) else f"x{j+1}"
        mag = abs(c)
        coef = "" if abs(mag - 1) < 1e-9 else f"{f(mag, d)}·"
        if not parts:
            parts.append(("−" if c < 0 else "") + coef + name)
        else:
            parts.append(("− " if c < 0 else "+ ") + coef + name)
    if abs(lf.bias) > 1e-9 or not parts:
        if not parts:
            parts.append(f(lf.bias, d))
        else:
            parts.append(("− " if lf.bias < 0 else "+ ") + f(abs(lf.bias), d))
    return " ".join(parts)


def card(title: str, big: str = "", small: str = "", kind: str = "", slim: bool = False) -> str:
    cls = "card" + (f" {kind}" if kind else "") + (" slim" if slim else "")
    body = f"<h5>{title}</h5>" if title else ""
    if big:
        body += f'<div class="big">{big}</div>'
    if small:
        body += f'<div class="small">{small}</div>'
    return f'<div class="{cls}">{body}</div>'


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def kicker(text: str, lede: str = "") -> None:
    html(f'<div class="kicker">{text}</div>' + (f'<div class="lede">{lede}</div>' if lede else ""))


def note(text: str) -> None:
    """Speaker note: only visible when presenter notes are switched on."""
    if st.session_state.get("presenter_notes", False):
        html(f'<div class="note"><b>Presenter note.</b> {text}</div>')


def style_fig(fig: go.Figure, height: int, title: str = "", legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=40 if title else 10, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, size=13, color=TEXT),
        template="plotly_dark",
        title=dict(text=title or "", font=dict(family=SERIF, size=16, color=TEXT), x=0.01, xanchor="left"),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=12, color=MUTED)),
        hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font=dict(family=MONO, color=TEXT)),
    )
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(color=MUTED))
    return fig


PLOT_CFG = {"displayModeBar": False, "responsive": True}


def upscale(img: np.ndarray, k: int = 6) -> np.ndarray:
    return np.kron(np.clip(img, 0, 1), np.ones((k, k)))


def show_img(where, img: np.ndarray, caption: str) -> None:
    """st.image across Streamlit versions (use_container_width arrived in 1.40)."""
    try:
        where.image(upscale(img), caption=caption, use_container_width=True, clamp=True)
    except TypeError:
        where.image(upscale(img), caption=caption, use_column_width=True, clamp=True)


# ==============================================================================
# Interval baseline over *all* variables (same ordering as the DeepPoly domain)
# ==============================================================================
def interval_all(W_list, b_list, lo, hi) -> List[Tuple[float, float]]:
    out = [(float(a), float(b)) for a, b in zip(lo, hi)]
    cl, cu = np.array(lo, float), np.array(hi, float)
    for k, (W, b) in enumerate(zip(W_list, b_list)):
        Wp, Wn = np.maximum(W, 0), np.minimum(W, 0)
        nl, nu = Wp @ cl + Wn @ cu + b, Wp @ cu + Wn @ cl + b
        out += list(zip(nl.tolist(), nu.tolist()))
        if k < len(W_list) - 1:
            cl, cu = np.maximum(nl, 0), np.maximum(nu, 0)
            out += list(zip(cl.tolist(), cu.tolist()))
    return out


# ==============================================================================
# Cached computations
# ==============================================================================
@st.cache_resource
def mnist_net():
    return load_mnist_network()


@st.cache_data
def mnist_samples():
    return load_mnist_samples(num_samples=10)


def _forward(W, B, x):
    for k, (w, b) in enumerate(zip(W, B)):
        x = w @ x + b
        if k < len(W) - 1:
            x = np.maximum(0, x)
    return x


@st.cache_data(show_spinner=False)
def mnist_verify(s_idx: int, eps: float) -> Dict:
    W, B = mnist_net()
    s = mnist_samples()[s_idx]
    label = int(s["label"])
    lo = np.clip(s["pixels"] - eps, 0, 1)
    hi = np.clip(s["pixels"] + eps, 0, 1)
    t0 = time.perf_counter()
    rep = DeepPolyVerifier.verify_feedforward(W, B, lo, hi, target_class=label, record_traces=False)
    dp_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ibp = IBPVerifier.verify_feedforward(W, B, lo, hi, target_class=label)
    ibp_s = time.perf_counter() - t0
    clean = _forward(W, B, s["pixels"])
    dp_iv = [(float(rep.domain.neurons[i].concrete_bounds.lower), float(rep.domain.neurons[i].concrete_bounds.upper))
             for i in rep.output_indices]
    ibp_iv = [(float(i.lower), float(i.upper)) for i in ibp.output_intervals]
    return dict(
        label=label,
        predicted=int(np.argmax(clean)),
        dp_robust=bool(rep.is_robust),
        dp_margin=float(rep.min_margin),
        dp_margins={m.competitor_class: float(m.concrete_lower) for m in rep.margins},
        dp_iv=dp_iv,
        ibp_robust=bool(ibp.is_robust),
        ibp_margin=float(ibp.min_margin),
        ibp_iv=ibp_iv,
        layer_stats=rep.layer_stats,
        dp_s=dp_s,
        ibp_s=ibp_s,
        lo=lo.reshape(28, 28),
        hi=hi.reshape(28, 28),
    )


EPS_GRID = tuple(np.round(np.arange(0.0, 0.0501, 0.005), 3).tolist())


@st.cache_data(show_spinner=False)
def mnist_curve(s_idx: int) -> Dict:
    dp, ib = [], []
    for e in EPS_GRID:
        r = mnist_verify(s_idx, float(e))
        dp.append(r["dp_margin"])
        ib.append(r["ibp_margin"])
    return dict(eps=list(EPS_GRID), dp=dp, ibp=ib)


@st.cache_data(show_spinner=False)
def rotation_verify(s_idx: int, a: float, b: float, eps: float, n: int, m: int) -> Dict:
    W, B = mnist_net()
    s = mnist_samples()[s_idx]
    t0 = time.perf_counter()
    rep = TracePartitioningVerifier.verify_rotation(
        image=s["image_2d"], weights_list=W, biases_list=B, alpha_deg=a, beta_deg=b,
        num_batches=n, sub_samples_per_batch=m, epsilon=eps, target_class=int(s["label"]),
    )
    return dict(
        ok=bool(rep.is_verified), n_ok=rep.verified_batches, n=rep.total_batches,
        batches=[(r.alpha_batch, r.beta_batch, r.is_verified, r.min_margin) for r in rep.batch_results],
        lo=rep.overall_lower_box, hi=rep.overall_upper_box, secs=time.perf_counter() - t0,
    )


@st.cache_data(show_spinner=False)
def rotated(s_idx: int, theta: float) -> np.ndarray:
    return rotate_image(mnist_samples()[s_idx]["image_2d"], theta)


# ==============================================================================
# Session state
# ==============================================================================
def load_paper_network() -> None:
    d = get_paper_example_network()
    ss = st.session_state
    ss.net_W = [w.copy() for w in d["weights"]]
    ss.net_b = [b.copy() for b in d["biases"]]
    ss.net_in = [[-1.0, 1.0], [-1.0, 1.0]]
    ss.spec_terms = [(1.0, 10), (-1.0, 11)]
    ss.spec_op = ">"
    ss.spec_thr = 0.0
    ss.inspect_node = -1
    ss.net_version = ss.get("net_version", 0) + 1
    ss.wx_step = 0


def _net_add_layer() -> None:
    ss = st.session_state
    d = ss.net_W[-1].shape[0]
    ss.net_W.append(np.eye(d)); ss.net_b.append(np.zeros(d)); ss.net_version += 1


def _net_remove_layer() -> None:
    ss = st.session_state
    if len(ss.net_W) > 1:
        ss.net_W.pop(); ss.net_b.pop(); ss.net_version += 1
        ss.wx_step = 0
        ss.inspect_node = -1


def _net_add_output() -> None:
    ss = st.session_state
    Wl = ss.net_W[-1]
    ss.net_W[-1] = np.vstack([Wl, np.zeros((1, Wl.shape[1]))]); ss.net_b[-1] = np.append(ss.net_b[-1], 0.0)
    ss.net_version += 1


def _wx_move(delta: int, n_steps: int) -> None:
    ss = st.session_state
    ss.wx_step = max(0, min(n_steps - 1, ss.get("wx_step", 0) + delta))


def _spec_paper() -> None:
    ss = st.session_state
    ss.spec_terms = [(1.0, 10), (-1.0, 11)]
    ss.spec_op, ss.spec_thr = ">", 0.0


if "net_W" not in st.session_state:
    load_paper_network()
st.session_state.setdefault("last_graph_sig", None)
st.session_state.setdefault("relu_l", -2.0)
st.session_state.setdefault("relu_u", 2.0)

# ==============================================================================
# Masthead
# ==============================================================================
eyebrow = " · ".join(p for p in [COURSE, "Paper presentation", PRESENTER] if p)
try:
    m_left, m_right = st.columns([5, 1.2], vertical_alignment="bottom")
except TypeError:  # Streamlit < 1.36
    m_left, m_right = st.columns([5, 1.2])
with m_left:
    html(
        f"""<div class="mast"><div>
        <div class="eyebrow">{eyebrow}</div>
        <h1>DeepPoly: proving a network is robust</h1>
        <div class="sub">Interactive demo for Singh, Gehr, Püschel &amp; Vechev,
        <i>An Abstract Domain for Certifying Neural Networks</i>, POPL 2019.</div>
        </div></div>"""
    )
with m_right:
    _toggle = getattr(st, "toggle", st.checkbox)
    _toggle("Presenter notes", key="presenter_notes", help="Shows short speaking cues on every tab. Keep this off when projecting.")

tab_ex, tab_relu, tab_mnist, tab_rot, tab_ref = st.tabs([
    "1 · Worked example",
    "2 · ReLU relaxation",
    "3 · MNIST: certify a digit",
    "4 · Rotations",
    "5 · ERAN & reference",
])

# ==============================================================================
# TAB 1: Worked example (paper Figures 2-3)
# ==============================================================================
with tab_ex:
    ss = st.session_state
    W_list, b_list = ss.net_W, ss.net_b
    n_in = W_list[0].shape[1]
    in_lo = np.array([ss.net_in[i][0] for i in range(n_in)], float)
    in_hi = np.array([ss.net_in[i][1] for i in range(n_in)], float)

    rep = DeepPolyVerifier.verify_feedforward(W_list, b_list, in_lo, in_hi, target_class=0, record_traces=False)
    dom = rep.domain
    neurons = dom.neurons
    N = len(neurons)
    names = [xn(i) for i in range(N)]
    box = interval_all(W_list, b_list, in_lo, in_hi)
    bounds_all = [n.concrete_bounds for n in neurons]
    n_layers = len(W_list)
    is_relu = lambda n: n.regime.value.startswith("RELU")

    kicker(
        "Worked example · paper Figures 2–3",
        "Two inputs in <b>[−1, 1]</b> and three layers; every neuron is split into an affine node and a ReLU node. "
        "Use <b>Next →</b> to compute the network one step at a time. The lit edges feed the step being computed.",
    )
    note("Slides 7–10. Overview: introduce the network and the goal. 1·ReLU: x₅, x₆ cross 0, areas tie, so y ≥ 0. "
         "2·Affine: the key moment, intervals give u₇ = 4 but back-substitution gives 3. Proof: x₁₁ − x₁₂ ≥ 1 > 0, "
         "while plain intervals only reach −1. Recap: stay here for questions.")

    # ---------------- property (needed by the graph and the side panel) ----------------
    ss.spec_terms = [(c, i) for c, i in ss.spec_terms if i < N]
    terms = ss.spec_terms
    has_prop = bool(terms)
    if has_prop:
        lhs = form_str(LinearForm.from_sparse(N, terms), names, 2)
        q = BackSubstitutionEngine.verify_custom_query(dom, terms, ss.spec_op, ss.spec_thr)
        box_lo = sum(c * (box[i][0] if c > 0 else box[i][1]) for c, i in terms)
        box_hi = sum(c * (box[i][1] if c > 0 else box[i][0]) for c, i in terms)
        op, thr = ss.spec_op, float(ss.spec_thr)
        box_ok = {">": box_lo > thr, ">=": box_lo >= thr, "<": box_hi < thr, "<=": box_hi <= thr}[op]
        opg = {">": ">", ">=": "≥", "<": "<", "<=": "≤"}[op]
        use_lo = op in (">", ">=")
        dp_b = q["lower_bound"] if use_lo else q["upper_bound"]
        bx_b = box_lo if use_lo else box_hi
        bound_sym = "≥" if use_lo else "≤"

    # ---------------- steps ----------------
    steps: List[Tuple[str, int]] = [("overview", 0), ("setup", 0)]
    for k in range(1, n_layers + 1):
        steps.append(("affine", k))
        if k < n_layers:
            steps.append(("relu", k))
    steps += [("proof", n_layers), ("recap", n_layers)]
    n_steps = len(steps)

    def step_label(i: int) -> str:
        kind, k = steps[i]
        return {"overview": "Overview", "setup": "Setup", "proof": "Proof", "recap": "Recap"}.get(
            kind, f"{k} · {'Affine' if kind == 'affine' else 'ReLU'}")

    if ss.get("wx_step", 0) >= n_steps:
        ss.wx_step = n_steps - 1
    sc1, sc2, sc3 = st.columns([7.4, 1, 1])
    with sc1:
        step = st.radio("Step", options=list(range(n_steps)), format_func=step_label, horizontal=True,
                        key="wx_step", label_visibility="collapsed")
    sc2.button("← Previous", use_container_width=True, on_click=_wx_move, args=(-1, n_steps), disabled=step == 0)
    sc3.button("Next →", use_container_width=True, on_click=_wx_move, args=(1, n_steps), disabled=step == n_steps - 1)
    kind, cur_k = steps[step]
    full = kind in ("overview", "recap")
    show_bounds = kind != "overview"

    PROP = -1
    step_of: Dict[int, int] = {}
    for n in neurons:
        if n.regime == NeuronRegime.INPUT:
            step_of[n.var_idx] = 1
        elif n.regime == NeuronRegime.AFFINE:
            step_of[n.var_idx] = steps.index(("affine", n.layer_idx))
        else:
            step_of[n.var_idx] = steps.index(("relu", n.layer_idx))
    step_of[PROP] = steps.index(("proof", n_layers))

    def state(i: int) -> str:
        if full:
            return "all"
        s_i = step_of[i]
        return "done" if s_i < step else ("current" if s_i == step else "future")

    # ---------------- layout of the graph ----------------
    cols: List[List[int]] = [[n.var_idx for n in neurons if n.regime == NeuronRegime.INPUT]]
    col_kind = ["input"]
    for k in range(1, n_layers + 1):
        cols.append([n.var_idx for n in neurons if n.layer_idx == k and n.regime == NeuronRegime.AFFINE])
        col_kind.append("affine" if k < n_layers else "output")
        rel = [n.var_idx for n in neurons if n.layer_idx == k and is_relu(n)]
        if rel:
            cols.append(rel)
            col_kind.append("ReLU")
    ROW = 1.6
    pos: Dict[int, Tuple[float, float]] = {}
    for ci, c in enumerate(cols):
        ys = np.linspace((len(c) - 1) / 2, -(len(c) - 1) / 2, len(c)) * ROW if len(c) > 1 else [0.0]
        for vi, y in zip(c, ys):
            pos[vi] = (float(ci), float(y))
    if has_prop:
        pos[PROP] = (len(cols) - 1 + 1.25, float(np.mean([pos[i][1] for _, i in terms])))

    # edges: (src, dst, weight or None for ReLU links)
    edges: List[Tuple[int, int, Optional[float]]] = []
    for k in range(1, n_layers + 1):
        src = cols[0] if k == 1 else [n.var_idx for n in neurons if n.layer_idx == k - 1 and is_relu(n)]
        dst = [n.var_idx for n in neurons if n.layer_idx == k and n.regime == NeuronRegime.AFFINE]
        for d_i, d in enumerate(dst):
            for s_i, s in enumerate(src):
                w = float(W_list[k - 1][d_i, s_i])
                if abs(w) > 1e-12:
                    edges.append((s, d, w))
    for n in neurons:
        if is_relu(n):
            edges.append((n.input_var_idx, n.var_idx, None))
    if has_prop:
        for c, i in terms:
            if abs(c) > 1e-12:
                edges.append((i, PROP, float(c)))

    def rgba(hex_c: str, a: float) -> str:
        h = hex_c.lstrip("#")
        return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"

    def node_color(n) -> str:
        if kind == "overview" and is_relu(n):
            return "#B8C2D3"  # regime not known before the analysis
        return {NeuronRegime.INPUT: BLUE, NeuronRegime.AFFINE: TEAL, NeuronRegime.RELU_ACTIVE: GREEN,
                NeuronRegime.RELU_INACTIVE: GREY, NeuronRegime.RELU_CROSSING: AMBER}.get(n.regime, MUTED)

    fig = go.Figure()
    ann: List[dict] = []
    shapes: List[dict] = []
    edge_groups: Dict[Tuple[str, float], Tuple[list, list]] = {}
    lit_sources = set()
    GHOST = "#4F5B73"

    for s, d, w in edges:
        stt = state(d)
        if stt == "future":
            continue
        base = AMBER if w is None else (BLUE if w > 0 else CORAL)
        if stt == "current":
            color, width = base, 3.2
            lit_sources.add(s)
        elif stt == "all":
            color, width = rgba(base, 0.75), 2.0
        else:
            color, width = "rgba(142,155,176,0.22)", 1.3
        (x0, y0), (x1, y1) = pos[s], pos[d]
        xs_, ys_ = edge_groups.setdefault((color, width), ([], []))
        xs_ += [x0, x1, None]
        ys_ += [y0, y1, None]
        if w is not None and stt in ("current", "all"):
            t = 0.42 if d == PROP else 0.6
            ann.append(dict(x=x0 + (x1 - x0) * t, y=y0 + (y1 - y0) * t, text=f(w, 2), showarrow=False,
                            font=dict(family=MONO, size=12 if stt == "current" else 11, color=base),
                            bgcolor=BG, borderpad=2))
    for (color, width), (xs_, ys_) in edge_groups.items():
        fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="lines", line=dict(color=color, width=width),
                                 hoverinfo="skip", showlegend=False))

    # halo around the sources of the lit edges
    halo = [i for i in lit_sources if i != PROP]
    if halo:
        fig.add_trace(go.Scatter(
            x=[pos[i][0] for i in halo], y=[pos[i][1] for i in halo], mode="markers", hoverinfo="skip", showlegend=False,
            marker=dict(size=60, color="rgba(0,0,0,0)", symbol=["square" if is_relu(neurons[i]) else "circle" for i in halo],
                        line=dict(color="rgba(234,240,246,0.45)", width=1.6))))

    # neurons
    nx, ny, nfill, nline, nwidth, nsym, nsize, ntext, ntcol, nhover, nid = ([] for _ in range(11))
    for n in neurons:
        i = n.var_idx
        x, y = pos[i]
        stt = state(i)
        c = node_color(n)
        sym = "square" if is_relu(n) else "circle"
        nx.append(x); ny.append(y); nid.append(i); nsym.append(sym)
        if stt == "future":
            shapes.append(dict(type="rect" if sym == "square" else "circle", xref="x", yref="y", xsizemode="pixel",
                               ysizemode="pixel", xanchor=x, yanchor=y, x0=-21, x1=21, y0=-21, y1=21, layer="below",
                               line=dict(color=GHOST, width=1.5, dash="dot"), fillcolor=BG))
            nfill.append("rgba(0,0,0,0)"); nline.append("rgba(0,0,0,0)"); nwidth.append(0); nsize.append(42)
            ntext.append(names[i]); ntcol.append(GHOST)
            nhover.append(f"{names[i]}: not computed yet")
            continue
        if stt == "current":
            nfill.append(rgba(c, 0.24)); nline.append(c); nwidth.append(3.5); nsize.append(48)
            ntext.append(f"<b>{names[i]}</b>"); ntcol.append(TEXT)
        elif stt == "done":
            nfill.append(CARD); nline.append(rgba(c, 0.55)); nwidth.append(2); nsize.append(42)
            ntext.append(names[i]); ntcol.append("#C3CCDA")
        else:
            nfill.append(CARD); nline.append(c); nwidth.append(2.4); nsize.append(44)
            ntext.append(f"<b>{names[i]}</b>"); ntcol.append(TEXT)
        b = n.concrete_bounds
        nhover.append(f"{names[i]}  {iv(b.lower, b.upper)}" if show_bounds else names[i])

        # bias tag
        if n.regime == NeuronRegime.AFFINE:
            bias = float(n.lower_form.bias)
            if abs(bias) > 1e-12:
                ann.append(dict(x=x - 0.36, y=y + 0.3, text=("+" if bias > 0 else "−") + f(abs(bias), 2), showarrow=False,
                                font=dict(family=MONO, size=11, color=TEXT if stt != "done" else MUTED),
                                bgcolor=CARD, bordercolor=LINE, borderwidth=1, borderpad=2))
        # bounds + what happened (current step only)
        if show_bounds:
            ann.append(dict(x=x, y=y - 0.48, text=iv(b.lower, b.upper, 2), showarrow=False, bgcolor=BG, borderpad=1,
                            font=dict(family=MONO, size=13 if stt == "current" else 12,
                                      color=TEAL if stt == "current" else ("#C3CCDA" if stt == "all" else MUTED))))
        if stt == "current":
            tip, tcol = "", MUTED
            if n.regime == NeuronRegime.AFFINE:
                nl, nu = n.lower_form.evaluate_concrete(bounds_all)
                if b.lower > nl + 1e-9 or b.upper < nu - 1e-9:
                    tip, tcol = f"intervals gave {iv(nl, nu, 2)}", CORAL
                else:
                    tip, tcol = "exact", MUTED
            elif n.regime == NeuronRegime.RELU_CROSSING:
                tip, tcol = "crosses 0 → relaxed", AMBER
            elif n.regime == NeuronRegime.RELU_ACTIVE:
                tip, tcol = "always active → exact", GREEN
            elif n.regime == NeuronRegime.RELU_INACTIVE:
                tip, tcol = "always 0 → exact", MUTED
            if tip:
                ann.append(dict(x=x, y=(y + 0.58) if y > 1e-9 else (y - 0.78), text=tip, showarrow=False,
                                bgcolor=BG, borderpad=1, font=dict(family=SANS, size=11.5, color=tcol)))

    # selected neuron ring (inspector)
    sel = ss.get("inspect_node", -1)
    if sel is not None and 0 <= sel < N:
        fig.add_trace(go.Scatter(x=[pos[sel][0]], y=[pos[sel][1]], mode="markers", hoverinfo="skip", showlegend=False,
                                 marker=dict(size=66, color="rgba(0,0,0,0)", symbol="square" if is_relu(neurons[sel]) else "circle",
                                             line=dict(color="#FFFFFF", width=2.2))))

    fig.add_trace(go.Scatter(
        x=nx, y=ny, mode="markers+text", text=ntext, textposition="middle center",
        textfont=dict(family=SANS, size=14, color=ntcol),
        marker=dict(size=nsize, color=nfill, symbol=nsym, line=dict(color=nline, width=nwidth)),
        customdata=nid, hovertext=nhover, hoverinfo="text", showlegend=False,
    ))

    # dashed property node
    if has_prop:
        px_, py_ = pos[PROP]
        pst = state(PROP)
        wpx = max(96, int(8.6 * len(lhs)) + 30)
        if pst == "future":
            pl, pf, ptc = GHOST, BG, GHOST
        else:
            evaluated = pst == "current" or kind == "recap"
            good = evaluated and q["verified"]
            pl = (TEAL if good else CORAL) if evaluated else CORAL
            pf = rgba(pl, 0.16 if pst == "current" else 0.10)
            ptc = TEXT
        shapes.append(dict(type="rect", xref="x", yref="y", xsizemode="pixel", ysizemode="pixel", xanchor=px_, yanchor=py_,
                           x0=-wpx / 2, x1=wpx / 2, y0=-23, y1=23, layer="above",
                           line=dict(color=pl, width=2.2 if pst == "current" else 1.6, dash="dash"), fillcolor=pf))
        ann.append(dict(x=px_, y=py_, text=f"<b>{lhs}</b>" if pst != "future" else lhs, showarrow=False,
                        font=dict(family=MONO, size=13, color=ptc)))
        if pst == "current" or kind == "recap":
            ann.append(dict(x=px_, y=py_ - 0.48, text=f"{bound_sym} {f(dp_b, 2)}", showarrow=False, bgcolor=BG,
                            font=dict(family=MONO, size=13, color=TEAL if q["verified"] else CORAL)))
        if pst == "current":
            ann.append(dict(x=px_, y=py_ - 0.78, text=f"intervals gave {bound_sym} {f(bx_b, 2)}", showarrow=False, bgcolor=BG,
                            font=dict(family=SANS, size=11.5, color=CORAL if not box_ok else MUTED)))
        fig.add_trace(go.Scatter(x=[px_], y=[py_], mode="markers", marker=dict(size=40, color="rgba(0,0,0,0)"),
                                 customdata=[-2], hovertext=[f"property: {lhs} {opg} {f(thr)}"], hoverinfo="text",
                                 showlegend=False))

    # column headers
    for ci, c in enumerate(cols):
        top = max(pos[i][1] for i in c)
        ann.append(dict(x=ci, y=top + 0.98, text=col_kind[ci], showarrow=False, font=dict(family=SANS, size=12.5, color=MUTED)))
    if has_prop:
        ann.append(dict(x=pos[PROP][0], y=max(p[1] for p in pos.values()) + 0.98, text="property", showarrow=False,
                        font=dict(family=SANS, size=12.5, color=MUTED)))

    ymax = max(p[1] for p in pos.values()) + 1.22
    ymin = min(p[1] for p in pos.values()) - 1.05
    xmax = (pos[PROP][0] + 0.75) if has_prop else (len(cols) - 0.5)
    fig.update_layout(annotations=ann, shapes=shapes, dragmode=False, clickmode="event+select")
    fig.update_xaxes(visible=False, range=[-0.5, xmax], fixedrange=True)
    fig.update_yaxes(visible=False, range=[ymin, ymax], fixedrange=True)
    style_fig(fig, height=max(330, int(112 * (ymax - ymin))))

    g_left, g_right = st.columns([1.75, 1], gap="large")
    with g_left:
        ev = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points",
                             key="net_graph", config=PLOT_CFG, theme=None)
        sig = None
        try:
            pts = ev["selection"]["points"] if ev else []
            if pts:
                cd = pts[0].get("customdata")
                cd = cd[0] if isinstance(cd, (list, tuple)) else cd
                if cd is not None and int(cd) >= 0:
                    sig = int(cd)
        except Exception:
            sig = None
        if sig != ss.last_graph_sig:
            ss.last_graph_sig = sig
            if sig is not None and sig != ss.get("inspect_node", -1):
                ss.inspect_node = sig
                st.rerun()
        html(
            '<div class="legend">'
            f'<span><span class="dot" style="border-color:{BLUE}"></span>input</span>'
            f'<span><span class="dot" style="border-color:{TEAL}"></span>affine</span>'
            f'<span><span class="sq" style="border-color:{GREEN}"></span>ReLU active</span>'
            f'<span><span class="sq" style="border-color:{AMBER}"></span>ReLU crosses 0</span>'
            f'<span><span class="sq" style="border-color:{GREY}"></span>ReLU always 0</span>'
            f'<span><span class="sq" style="border-color:{CORAL};border-style:dashed"></span>property</span>'
            f'<span><span class="ln" style="background:{BLUE}"></span>weight &gt; 0</span>'
            f'<span><span class="ln" style="background:{CORAL}"></span>weight &lt; 0</span>'
            f'<span><span class="ln" style="background:{AMBER}"></span>ReLU link</span>'
            "</div>"
        )
        st.caption("Click a neuron to inspect it below. Hover for its bounds.")

    # ---------------- side panel: what happens in this step ----------------
    def goal_line() -> str:
        if not has_prop:
            return card("", "", "No property defined. Add one under “Edit the property”.", "warn", True)
        return (f'<div class="card info slim"><h5>Goal</h5><div class="mono" style="font-size:1.15rem;font-weight:700">'
                f'{lhs} {opg} {f(thr)}</div><div class="small">for every input in the box</div></div>')

    def verdict_cards() -> None:
        word = "lower" if use_lo else "upper"
        c1, c2 = st.columns(2)
        with c1:
            html(card("DeepPoly", f'<span class="{"teal" if q["verified"] else "coral"}">{f(dp_b)}</span>',
                      f'{word} bound<br><span class="verdict {"ok" if q["verified"] else "fail"}">'
                      f'{"PROVED" if q["verified"] else "NOT PROVED"}</span>', "ok" if q["verified"] else "fail"))
        with c2:
            html(card("Plain intervals", f'<span class="{"teal" if box_ok else "coral"}">{f(bx_b)}</span>',
                      f'{word} bound<br><span class="verdict {"ok" if box_ok else "fail"}">'
                      f'{"PROVED" if box_ok else "NOT PROVED"}</span>', "ok" if box_ok else "fail"))

    with g_right:
        html(f'<div class="kicker">Step {step + 1} of {n_steps} · {step_label(step)}</div>')
        rows: List[str] = []
        if kind == "overview":
            n_aff = sum(1 for n in neurons if n.regime == NeuronRegime.AFFINE)
            rows.append(f'<div class="row"><span class="tag in">net</span><div>{n_in} inputs, {n_layers} layers. '
                        f'Circles are affine nodes (weighted sum + bias), squares are ReLUs.</div></div>')
            rows.append('<div class="row"><span class="tag aff">edges</span><div>Numbers on edges are weights '
                        '(<span class="blue">blue</span> positive, <span class="coral">red</span> negative); '
                        'small tags above a node are biases.</div></div>')
            if has_prop:
                rows.append(f'<div class="row"><span class="tag goal">goal</span><div>The dashed node is the property: prove '
                            f'<span class="mono">{lhs} {opg} {f(thr)}</span> for <i>every</i> input, not just a few samples.</div></div>')
        elif kind == "setup":
            for i in cols[0]:
                b = neurons[i].concrete_bounds
                rows.append(f'<div class="row"><span class="tag in">input</span><div><span class="mono">{names[i]} ∈ '
                            f'<span class="teal">{iv(b.lower, b.upper)}</span></span></div></div>')
            rows.append('<div class="row"><span class="tag aff">idea</span><div>For every neuron DeepPoly keeps an interval '
                        '[l, u] plus <b>one linear lower and one linear upper bound</b> in terms of earlier neurons.</div></div>')
        elif kind == "affine":
            for n in neurons:
                if n.layer_idx != cur_k or n.regime != NeuronRegime.AFFINE:
                    continue
                i, b = n.var_idx, n.concrete_bounds
                nl, nu = n.lower_form.evaluate_concrete(bounds_all)
                txt = (f'<span class="mono">{names[i]} = {form_str(n.lower_form, names)}</span><br>'
                       f'<span class="mono teal">{names[i]} ∈ {iv(b.lower, b.upper)}</span>')
                if b.lower > nl + 1e-9 or b.upper < nu - 1e-9:
                    txt += (f'<div class="small">Adding the intervals of the previous layer gives <span class="mono coral">'
                            f'{iv(nl, nu)}</span>. Back-substituting to the inputs lets terms cancel, so DeepPoly gets the '
                            f'tighter <span class="mono teal">{iv(b.lower, b.upper)}</span>.</div>')
                else:
                    txt += '<div class="small">Exact: an affine node loses no information.</div>'
                rows.append(f'<div class="row"><span class="tag aff">affine</span><div>{txt}</div></div>')
        elif kind == "relu":
            for n in neurons:
                if n.layer_idx != cur_k or not is_relu(n):
                    continue
                i, p = n.var_idx, n.input_var_idx
                l, u = n.input_bounds.lower, n.input_bounds.upper
                head = f'<span class="mono">{names[i]} = ReLU({names[p]})</span>, <span class="mono">{names[p]} ∈ {iv(l, u)}</span>'
                if n.regime == NeuronRegime.RELU_ACTIVE:
                    body = f'<span class="green">Always active</span> (l ≥ 0): <span class="mono">{names[i]} = {names[p]}</span>, exact.'
                elif n.regime == NeuronRegime.RELU_INACTIVE:
                    body = f'Always 0 (u ≤ 0): <span class="mono">{names[i]} = 0</span>, exact.'
                else:
                    up = f"{f(n.upper_slope)}·{names[p]} + {f(n.upper_intercept)}"
                    if "y >= 0" in (n.chosen_candidate or ""):
                        why = "areas tie" if abs(n.area_candidate_b - n.area_candidate_c) < 1e-9 else "u ≤ −l"
                        body = (f'<span class="amber">Crosses 0 → relaxed</span>: <span class="mono">0 ≤ {names[i]} ≤ {up}</span>'
                                f'<div class="small">{why}, so the lower bound y ≥ 0 (smaller area).</div>')
                    else:
                        body = (f'<span class="amber">Crosses 0 → relaxed</span>: <span class="mono">{names[p]} ≤ {names[i]} ≤ {up}</span>'
                                f'<div class="small">u &gt; −l, so the lower bound y ≥ x (smaller area).</div>')
                rows.append(f'<div class="row"><span class="tag relu">ReLU</span><div>{head}<br>{body}</div></div>')
        if rows:
            html('<div class="card">' + "".join(rows) + "</div>")

        if kind in ("proof", "recap"):
            if has_prop:
                html(goal_line())
                verdict_cards()
                if kind == "proof":
                    html(f'<div class="small muted">DeepPoly back-substitutes the property itself to the inputs: '
                         f'<span class="mono">{lhs} {bound_sym} '
                         f'{form_str(q["input_lower_form"] if use_lo else q["input_upper_form"], names[:n_in], 2)}</span>. '
                         f'Plain intervals bound each term on its own and lose the links between them.</div>')
                else:
                    relaxed = [names[n.var_idx] for n in neurons if n.regime == NeuronRegime.RELU_CROSSING]
                    html(f'<div class="small muted">All bounds are shown. Only the crossing ReLUs '
                         f'({", ".join(relaxed) if relaxed else "none"}) were approximated; everything else is exact.</div>')
            else:
                html(goal_line())
        elif kind != "overview":
            html(goal_line())

        with st.expander("Edit the property"):
            pc1, pc2 = st.columns([1, 1.4])
            with pc1:
                coef = st.number_input("Coefficient", value=1.0, step=0.5, key="spec_c")
            with pc2:
                if ss.get("spec_v", 0) >= N:
                    ss.spec_v = N - 1
                var = st.selectbox("Neuron", options=list(range(N)), format_func=lambda i: names[i],
                                   index=N - 1, key="spec_v")
            b1, b2, b3 = st.columns(3)
            if b1.button("Add term", use_container_width=True):
                ss.spec_terms.append((float(coef), int(var)))
                st.rerun()
            if b2.button("Clear", use_container_width=True):
                ss.spec_terms = []
                st.rerun()
            b3.button("Paper: x₁₁ − x₁₂", use_container_width=True, on_click=_spec_paper)
            o1, o2 = st.columns(2)
            ops = [">", ">=", "<", "<="]
            new_op = o1.selectbox("Comparison", ops, index=ops.index(ss.spec_op))
            new_thr = o2.number_input("Threshold", value=float(ss.spec_thr), step=0.5)
            if new_op != ss.spec_op or new_thr != ss.spec_thr:
                ss.spec_op, ss.spec_thr = new_op, float(new_thr)
                st.rerun()

    # ---------------- neuron inspector ----------------
    html('<div class="kicker">Neuron inspector</div>')
    if ss.get("inspect_node", -1) >= N:
        ss.inspect_node = -1
    i_left, i_right = st.columns([1.75, 1], gap="large")
    with i_left:
        st.selectbox("Neuron", options=[-1] + list(range(N)),
                     format_func=lambda i: "Click a neuron in the graph, or pick one here" if i < 0
                     else f"{names[i]} · {neurons[i].regime.value.replace('_', ' ').lower()}",
                     key="inspect_node", label_visibility="collapsed")
        sel = ss.inspect_node
        if sel < 0:
            html(card("", "", "The inspector shows a neuron's interval, its two linear bounds, the same bounds rewritten "
                              "in terms of the inputs, and every back-substitution step.", "", True))
        else:
            cn = neurons[sel]
            b = cn.concrete_bounds
            low_in, up_in, _ = BackSubstitutionEngine.get_node_input_bounds(dom, cn.var_idx)
            regime_txt = {"INPUT": "input", "AFFINE": f"affine · layer {cn.layer_idx}",
                          "RELU_ACTIVE": f"ReLU · layer {cn.layer_idx} · always active",
                          "RELU_INACTIVE": f"ReLU · layer {cn.layer_idx} · always 0",
                          "RELU_CROSSING": f"ReLU · layer {cn.layer_idx} · crosses 0"}.get(cn.regime.value, cn.regime.value)
            rel = ""
            if cn.regime != NeuronRegime.INPUT:
                rel = (f'<div class="small"><b>Linear bounds</b> (earlier neurons):<br>'
                       f'<span class="mono">{form_str(cn.lower_form, names)} ≤ {names[sel]} ≤ {form_str(cn.upper_form, names)}</span></div>'
                       f'<div class="small"><b>In terms of the inputs</b> (after back-substitution):<br>'
                       f'<span class="mono">{form_str(low_in, names[:n_in])} ≤ {names[sel]} ≤ {form_str(up_in, names[:n_in])}</span></div>')
            html(card(regime_txt, f'{names[sel]} ∈ <span class="teal">{iv(b.lower, b.upper)}</span>',
                      f'Plain intervals would give <span class="mono">{iv(*box[sel])}</span>.' + rel, "ok"))
            if cn.regime != NeuronRegime.INPUT:
                with st.expander("Back-substitution, step by step"):
                    total = dom.total_vars
                    _, trace = BackSubstitutionEngine.backsubstitute(
                        dom, LinearForm.variable(sel, total), LinearForm.variable(sel, total), record_trace=True)
                    for title, key in (("Lower bound", "lower_steps"), ("Upper bound", "upper_steps")):
                        st.markdown(f"**{title}** of {names[sel]}")
                        lines = [names[sel]] + [form_str(s_.resulting_expression, names) for s_ in trace[key]]
                        st.code(("\n≥ " if key == "lower_steps" else "\n≤ ").join(lines), language=None)
    with i_right:
        sel = ss.inspect_node
        if 0 <= sel < N and neurons[sel].regime == NeuronRegime.RELU_CROSSING:
            cn = neurons[sel]
            l, u = cn.input_bounds.lower, cn.input_bounds.upper
            xs = np.linspace(l - 0.3 * (u - l), u + 0.3 * (u - l), 60)
            rf = go.Figure()
            poly = ([l, u, u, l], [0, u, 0, 0]) if "y >= 0" in (cn.chosen_candidate or "") else ([l, u, l, l], [l, u, 0, l])
            rf.add_trace(go.Scatter(x=poly[0], y=poly[1], fill="toself", fillcolor="rgba(240,183,93,.22)",
                                    line=dict(color=AMBER, width=2), hoverinfo="skip"))
            rf.add_trace(go.Scatter(x=xs, y=np.maximum(xs, 0), line=dict(color=TEXT, width=2.5), hoverinfo="skip"))
            rf.update_xaxes(title=names[cn.input_var_idx])
            rf.update_yaxes(title=names[sel], scaleanchor="x")
            st.plotly_chart(style_fig(rf, 260, f"Relaxation of {names[sel]} (shaded)"), use_container_width=True,
                            config=PLOT_CFG, theme=None)
    note("Click x₇ for the back-substitution story, x₁₀ for a crossing ReLU and its triangle.")

    # ---------------- network editor ----------------
    with st.expander("Edit the network (inputs, weights, biases)"):
        st.caption("Change anything and the whole analysis reruns. DeepPoly is general: nothing is hard-coded to the paper's example.")
        v = ss.net_version
        ic = st.columns(max(n_in, 2) + 1)
        changed = False
        for i in range(n_in):
            with ic[i]:
                lo_v = st.number_input(f"{names[i]} lower", value=float(ss.net_in[i][0]), step=0.25, key=f"inl_{v}_{i}")
                hi_v = st.number_input(f"{names[i]} upper", value=float(ss.net_in[i][1]), step=0.25, key=f"inh_{v}_{i}")
                if lo_v > hi_v:
                    st.error("lower must be ≤ upper")
                elif [lo_v, hi_v] != ss.net_in[i]:
                    ss.net_in[i] = [lo_v, hi_v]
                    changed = True
        if changed:
            st.rerun()
        for k in range(n_layers):
            src = cols[0] if k == 0 else [n.var_idx for n in neurons if n.layer_idx == k and is_relu(n)]
            dst = [n.var_idx for n in neurons if n.layer_idx == k + 1 and n.regime == NeuronRegime.AFFINE]
            df = pd.DataFrame(W_list[k], index=[names[d] for d in dst], columns=[names[s] for s in src])
            df["bias"] = b_list[k]
            st.markdown(f"**Layer {k+1}**: rows are the new neurons, columns the inputs they read")
            ed = st.data_editor(df, key=f"ed_{v}_{k}_{df.shape}", use_container_width=True)
            newW = ed.drop(columns=["bias"]).to_numpy(dtype=float)
            newb = ed["bias"].to_numpy(dtype=float)
            if not (np.allclose(newW, W_list[k]) and np.allclose(newb, b_list[k])):
                ss.net_W[k], ss.net_b[k] = newW, newb
                st.rerun()
        a1, a2, a3, a4 = st.columns(4)
        a1.button("Reset to the paper's network", use_container_width=True, on_click=load_paper_network)
        a2.button("Add a layer", use_container_width=True, on_click=_net_add_layer)
        a3.button("Remove last layer", use_container_width=True, disabled=n_layers <= 1, on_click=_net_remove_layer)
        a4.button("Add an output neuron", use_container_width=True, on_click=_net_add_output)

# ==============================================================================
# TAB 2: ReLU relaxation (paper Figure 4)
# ==============================================================================
def _set_relu(l: float, u: float) -> None:
    st.session_state.relu_l, st.session_state.relu_u = l, u


with tab_relu:
    kicker("The key transformer · paper Figure 4",
           "When a ReLU's input can be negative <i>and</i> positive (<b>l &lt; 0 &lt; u</b>), DeepPoly cannot represent it exactly. "
           "The tightest convex shape (a) needs <b>two</b> lower bounds. Keeping two per neuron makes back-substitution blow up "
           "exponentially, so DeepPoly keeps <b>one</b>: it picks (b) or (c), whichever has the smaller area.")
    note("Slide 6. Show the tie (l = −2, u = 2, like x₅ in the example), then drag u up past |l| and watch the choice flip to (c).")

    s1, s2, s3 = st.columns([1.2, 1.2, 2])
    with s1:
        st.slider("Lower bound l of the ReLU input", -5.0, -0.1, step=0.1, key="relu_l")
    with s2:
        st.slider("Upper bound u of the ReLU input", 0.1, 5.0, step=0.1, key="relu_u")
    with s3:
        st.write("")
        p1, p2, p3 = st.columns(3)
        p1.button("Tie: l=−2, u=2", on_click=_set_relu, args=(-2.0, 2.0), use_container_width=True)
        p2.button("u < |l|: l=−4, u=1", on_click=_set_relu, args=(-4.0, 1.0), use_container_width=True)
        p3.button("u > |l|: l=−1, u=4", on_click=_set_relu, args=(-1.0, 4.0), use_container_width=True)

    l, u = float(st.session_state.relu_l), float(st.session_state.relu_u)
    lam = u / (u - l)
    area_a = 0.5 * (-l) * u
    area_b = 0.5 * u * (u - l)
    area_c = 0.5 * (-l) * (u - l)
    pick = "b" if u <= -l else "c"
    xs = np.linspace(l - 0.25 * (u - l), u + 0.25 * (u - l), 80)
    panels = [
        ("a", "(a) Tightest convex shape", f"two lower bounds: y ≥ 0 and y ≥ x", ([l, 0, u, l], [0, 0, u, 0]), area_a, CORAL),
        ("b", "(b) Lower bound y ≥ 0", "one lower bound", ([l, u, u, l], [0, u, 0, 0]), area_b, TEAL if pick == "b" else MUTED),
        ("c", "(c) Lower bound y ≥ x", "one lower bound", ([l, u, l, l], [l, u, 0, l]), area_c, TEAL if pick == "c" else MUTED),
    ]
    pcols = st.columns(3)
    for (key, title, sub, poly, area, col), pc in zip(panels, pcols):
        with pc:
            chosen = key == pick
            fill = {"a": "rgba(242,107,107,.18)", "b": "rgba(45,212,191,.22)", "c": "rgba(45,212,191,.22)"}[key]
            if key != "a" and not chosen:
                fill = "rgba(142,155,176,.14)"
            fg = go.Figure()
            fg.add_trace(go.Scatter(x=poly[0], y=poly[1], fill="toself", fillcolor=fill, line=dict(color=col, width=2), hoverinfo="skip"))
            fg.add_trace(go.Scatter(x=xs, y=np.maximum(xs, 0), line=dict(color=TEXT, width=2.5), hoverinfo="skip"))
            fg.update_yaxes(range=[min(l, -0.5) - 0.3, u + 0.6])
            st.plotly_chart(style_fig(fg, 280, title), use_container_width=True, config=PLOT_CFG, theme=None)
            verdict = ""
            if key == "a":
                verdict = '<span class="verdict fail">NOT USED</span> exponential blow-up'
            elif chosen:
                verdict = '<span class="verdict ok">DEEPPOLY PICKS THIS</span>'
            elif abs(area_b - area_c) < 1e-9:
                verdict = '<span class="muted">same area; ties go to (b)</span>'
            html(card("", f"area = {f(area, 2)}", f"{sub}<br>{verdict}", "ok" if chosen else ("fail" if key == "a" else ""), True))
    html(card("Upper bound (same in (b) and (c))",
              f'y ≤ {f(lam)}·(x − ({f(l)})) = {f(lam)}·x + {f(-lam * l)}',
              "The line through (l, 0) and (u, u). Rule: choose (b) when u ≤ −l, otherwise (c).", "info"))

# ==============================================================================
# TAB 3: MNIST certification
# ==============================================================================
with tab_mnist:
    samples = mnist_samples()
    kicker("Live demo · real network",
           "A fully connected MNIST network (784 → 50 → 50 → 10, ReLU). Every pixel may move by up to <b>ε</b>. "
           "DeepPoly tries to prove that <b>every</b> image in that box gets the correct label.")
    note("Slide 13. (1) Say what the page does. (2) Image #0, ε = 0.02: DeepPoly proves it (+4.48), intervals fail (−14.56). "
         "(3) Grow ε to 0.03 and it fails: 'fails to verify does NOT mean unsafe; the over-approximation got too loose.' "
         "Optional: image #8 is misclassified, so no proof is possible.")
    if not samples:
        st.error("MNIST test data not found at data/mnist_test.csv.")
    else:
        c1, c2, c3 = st.columns([1.1, 1.6, 2.3])
        with c1:
            s_idx = st.selectbox("Test image", options=list(range(len(samples))),
                                 format_func=lambda i: f"#{samples[i]['sample_idx']} · digit {samples[i]['label']}", key="mn_idx")
        with c2:
            eps = st.slider("Perturbation ε (per pixel, pixels in [0, 1])", 0.0, 0.05, 0.02, 0.005, format="%.3f", key="mn_eps")
        with st.spinner("Running DeepPoly…"):
            r = mnist_verify(int(s_idx), round(float(eps), 3))

        img_col, res_col = st.columns([1.15, 2], gap="large")
        with img_col:
            i1, i2, i3 = st.columns(3)
            show_img(i1, samples[s_idx]["image_2d"], "original")
            show_img(i2, r["lo"], "lower (−ε)")
            show_img(i3, r["hi"], "upper (+ε)")
            html(f'<div class="small muted">The input region contains every image whose pixels lie between '
                 f'“lower” and “upper”: about 2<sup>784</sup> images even if each pixel took just two values.</div>')
        with res_col:
            if r["predicted"] != r["label"]:
                html(card("Misclassified image",
                          f'network says <span class="coral">{r["predicted"]}</span>, true label {r["label"]}',
                          "The network gets this image wrong even without any perturbation, so there is nothing to prove.", "warn"))
            v1, v2 = st.columns(2)
            with v1:
                ok = r["dp_robust"]
                html(card("DeepPoly", f'<span class="{"teal" if ok else "coral"}">{f(r["dp_margin"], 2)}</span>',
                          f'smallest certified margin (true score − best other score)<br>'
                          f'<span class="verdict {"ok" if ok else "fail"}">{"PROVED ROBUST" if ok else "NOT PROVED"}</span>'
                          f' &nbsp;<span class="muted">{r["dp_s"]*1000:.0f} ms</span>', "ok" if ok else "fail"))
            with v2:
                ok2 = r["ibp_robust"]
                html(card("Plain intervals", f'<span class="{"teal" if ok2 else "coral"}">{f(r["ibp_margin"], 2)}</span>',
                          f'smallest certified margin<br><span class="verdict {"ok" if ok2 else "fail"}">'
                          f'{"PROVED ROBUST" if ok2 else "NOT PROVED"}</span> &nbsp;<span class="muted">{r["ibp_s"]*1000:.1f} ms</span>',
                          "ok" if ok2 else "fail"))
            if not r["dp_robust"] and r["predicted"] == r["label"]:
                html('<div class="small muted">“Not proved” does <b>not</b> mean an adversarial image exists. DeepPoly is sound but '
                     'incomplete: the over-approximation may simply be too loose.</div>')

        ch1, ch2 = st.columns(2, gap="large")
        with ch1:
            fg = go.Figure()
            lab = r["label"]
            for c in range(10):
                bl, bu = r["ibp_iv"][c]
                dl, du = r["dp_iv"][c]
                col = TEAL if c == lab else (CORAL if du >= r["dp_iv"][lab][0] else MUTED)
                fg.add_trace(go.Scatter(x=[c, c], y=[bl, bu], mode="lines", line=dict(color="rgba(142,155,176,.28)", width=14),
                                        hovertemplate=f"digit {c} · intervals [{bl:.2f}, {bu:.2f}]<extra></extra>",
                                        name="plain intervals", showlegend=(c == 0), legendgroup="ibp"))
                fg.add_trace(go.Scatter(x=[c, c], y=[dl, du], mode="lines+markers", line=dict(color=col, width=6),
                                        marker=dict(size=7, color=col),
                                        hovertemplate=f"digit {c} · DeepPoly [{dl:.2f}, {du:.2f}]<extra></extra>",
                                        name="DeepPoly", showlegend=(c == 0), legendgroup="dp"))
            fg.update_xaxes(tickmode="array", tickvals=list(range(10)), ticktext=[str(c) for c in range(10)], title="digit")
            fg.update_yaxes(title="output score bounds")
            st.plotly_chart(style_fig(fg, 330, "Bounds on each output score", legend=True), use_container_width=True, config=PLOT_CFG, theme=None)
            st.caption("Grey: plain intervals. Coloured: DeepPoly. Box-overlap is only a rough picture; DeepPoly proves the "
                       "property by bounding the differences (true − other) directly, which is tighter.")
        with ch2:
            with st.spinner("Computing margin for each ε (first time per image only)…"):
                cv = mnist_curve(int(s_idx))
            fg2 = go.Figure()
            fg2.add_hrect(y0=0, y1=max(max(cv["dp"]), 1) * 1.1, fillcolor="rgba(45,212,191,.07)", line_width=0)
            fg2.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dash"))
            fg2.add_trace(go.Scatter(x=cv["eps"], y=cv["dp"], mode="lines+markers", name="DeepPoly",
                                     line=dict(color=TEAL, width=3), marker=dict(size=7)))
            fg2.add_trace(go.Scatter(x=cv["eps"], y=cv["ibp"], mode="lines+markers", name="plain intervals",
                                     line=dict(color=CORAL, width=2, dash="dot"), marker=dict(size=6)))
            fg2.add_vline(x=eps, line=dict(color=AMBER, width=2))
            fg2.add_annotation(x=eps, y=max(cv["dp"]), text=f"ε = {eps:.3f}", showarrow=False, yshift=12,
                               font=dict(color=AMBER, family=MONO, size=12))
            lo_y = min(min(cv["dp"]), -5)
            fg2.update_yaxes(range=[max(lo_y, -30), max(max(cv["dp"]), 1) * 1.1], title="certified margin")
            fg2.update_xaxes(title="ε")
            st.plotly_chart(style_fig(fg2, 330, "Grow ε until the proof fails", legend=True), use_container_width=True, config=PLOT_CFG, theme=None)
            proved = [e for e, m in zip(cv["eps"], cv["dp"]) if m > 0]
            st.caption(f"Above the dashed line the image is proved robust. DeepPoly proves this image up to "
                       f"ε = {max(proved):.3f} on this grid." if proved else "DeepPoly cannot prove this image at any ε on this grid.")

        with st.expander("Details: ReLU states and per-class margins"):
            d1, d2 = st.columns([1, 1.4])
            with d1:
                rows = ["| Layer | always active | always 0 | crosses 0 (relaxed) |", "|:--|--:|--:|--:|"]
                for s_ in r["layer_stats"]:
                    rows.append(f"| {s_['layer']} | {s_['active']} | {s_['inactive']} | {s_['crossing']} |")
                st.markdown("\n".join(rows))
                st.caption("Only crossing ReLUs lose precision. As ε grows, more ReLUs cross 0 and the bounds loosen.")
            with d2:
                rows = ["| Other digit j | DeepPoly lower bound of x_true − x_j | Proved? |", "|:--|--:|:--|"]
                for j, mval in sorted(r["dp_margins"].items()):
                    rows.append(f"| {j} | {mval:+.3f} | {'yes' if mval > 0 else 'no'} |")
                st.markdown("\n".join(rows))

# ==============================================================================
# TAB 4: Rotations (paper Section 5)
# ==============================================================================
def _rot_preset(n: int) -> None:
    st.session_state.rot_range = (-5, 5)
    st.session_state.rot_n = n
    st.session_state.rot_m = 10
    st.session_state.rot_eps = 0.0


with tab_rot:
    samples = mnist_samples()
    kicker("Beyond L∞ · paper Section 5",
           "Rotate the image by <b>any</b> angle θ in [α, β] (with linear interpolation, the paper's Algorithm 1). "
           "Pixel bounds come from <b>interval analysis of the rotation code</b>, so they cover every angle, not a few samples. "
           "One box for the whole range is too loose, so the range is split into <b>batches</b> and DeepPoly checks each one.")
    note("Slide 11. Click '±5°, 1 batch': fails. Then '±5°, 4 batches': every batch is proved, so the whole range is. "
         "The paper needed 220 batches × 300 parts for its large range; that takes minutes.")
    st.session_state.setdefault("rot_range", (-5, 5))
    st.session_state.setdefault("rot_n", 1)
    st.session_state.setdefault("rot_m", 10)
    st.session_state.setdefault("rot_eps", 0.0)
    if samples:
        r1, r2, r3, r4, r5 = st.columns([1.1, 1.6, 1, 1, 1])
        with r1:
            rs = st.selectbox("Test image", options=list(range(len(samples))),
                              format_func=lambda i: f"#{samples[i]['sample_idx']} · digit {samples[i]['label']}", key="rot_idx")
        with r2:
            a_b = st.slider("Angle range [α, β] in degrees", -20, 20, step=1, key="rot_range")
        with r3:
            n_b = st.select_slider("Batches", options=[1, 2, 4, 8, 10, 20], key="rot_n",
                                   help="DeepPoly runs once per batch (≈0.5 s each).")
        with r4:
            m_b = st.select_slider("Parts per batch", options=[1, 5, 10, 20], key="rot_m",
                                   help="Each batch is split again for the cheap interval step, then joined into one box.")
        with r5:
            e_b = st.select_slider("Extra ε", options=[0.0, 0.001, 0.005, 0.01], key="rot_eps",
                                   help="L∞ noise applied to the image before rotating.")
        q1, q2, _ = st.columns([1, 1, 3])
        q1.button("±5°, 1 batch", on_click=_rot_preset, args=(1,), use_container_width=True)
        q2.button("±5°, 4 batches", on_click=_rot_preset, args=(4,), use_container_width=True)

        alpha, beta = float(a_b[0]), float(a_b[1])
        if alpha == beta:
            st.info("Choose a range with α < β.")
        else:
            with st.spinner(f"Running DeepPoly on {n_b} batch(es)…"):
                rr = rotation_verify(int(rs), alpha, beta, float(e_b), int(n_b), int(m_b))
            left, right = st.columns([1.25, 2], gap="large")
            with left:
                th = st.slider("Preview one angle θ", alpha, beta, value=(alpha + beta) / 2, step=0.5, key=f"rot_prev_{alpha}_{beta}")
                j1, j2, j3, j4 = st.columns(4)
                show_img(j1, samples[rs]["image_2d"], "original")
                show_img(j2, rotated(int(rs), float(th)), f"rotated {th:.1f}°")
                show_img(j3, rr["lo"], "lower bound")
                show_img(j4, rr["hi"], "upper bound")
                html('<div class="small muted">Lower and upper bound: per-pixel box that contains the image rotated by '
                     '<b>every</b> angle in the range. DeepPoly then checks this box.</div>')
            with right:
                ok = rr["ok"]
                html(card(f"Rotations in [{f(alpha)}°, {f(beta)}°]",
                          f'<span class="{"teal" if ok else "coral"}">{rr["n_ok"]} / {rr["n"]}</span> batches proved',
                          f'<span class="verdict {"ok" if ok else "fail"}">{"PROVED FOR EVERY ANGLE" if ok else "NOT PROVED"}</span>'
                          f' &nbsp;<span class="muted">{rr["secs"]:.1f} s</span>', "ok" if ok else "fail"))
                bf = go.Figure()
                n_bt = len(rr["batches"])
                gap = (beta - alpha) * 0.004
                strip_shapes, strip_ann = [], []
                for (a0, b0, okb, mg) in rr["batches"]:
                    col = TEAL if okb else CORAL
                    strip_shapes.append(dict(type="rect", xref="x", yref="y", x0=a0 + gap, x1=b0 - gap, y0=0, y1=1,
                                             fillcolor=f"rgba({'45,212,191' if okb else '242,107,107'},0.22)",
                                             line=dict(color=col, width=1.5)))
                    if n_bt <= 10:
                        strip_ann.append(dict(x=(a0 + b0) / 2, y=0.5, showarrow=False,
                                              text=f"<b>{'proved' if okb else 'not proved'}</b><br>margin {f(mg, 2)}",
                                              font=dict(family=SANS, size=15 if n_bt <= 4 else 12, color=col)))
                    bf.add_trace(go.Scatter(x=[(a0 + b0) / 2], y=[0.5], mode="markers", marker=dict(size=30, opacity=0),
                                            hovertemplate=f"[{a0:.2f}°, {b0:.2f}°]  margin {mg:+.2f}<extra></extra>",
                                            showlegend=False))
                bf.update_layout(shapes=strip_shapes, annotations=strip_ann)
                bf.update_xaxes(title="angle θ (degrees)", range=[alpha, beta], showgrid=False, ticksuffix="°")
                bf.update_yaxes(visible=False, range=[-0.05, 1.05], fixedrange=True)
                bf.update_xaxes(fixedrange=True)
                st.plotly_chart(style_fig(bf, 190, f"The angle range in {n_bt} batch{'es' if n_bt > 1 else ''}"),
                                use_container_width=True, config=PLOT_CFG, theme=None)
                st.caption("Each block is one batch of angles; DeepPoly runs once per block. The whole range is proved only "
                           "when every block is. Not proved means the box was too loose, not that a bad rotation exists.")

# ==============================================================================
# TAB 5: ERAN & reference
# ==============================================================================
with tab_ref:
    samples = mnist_samples()
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        kicker("The authors' tool",
               "ERAN (ETH Robustness Analyzer) is the authors' open-source verifier; its DeepPoly runs in C (the ELINA library). "
               "Run it on the same network and image to compare with the Python engine used in this demo.")
        note("Optional. Only if WSL + ERAN are set up on this machine; otherwise skip this tab.")
        e1, e2, e3 = st.columns(3)
        with e1:
            er_idx = st.selectbox("Test image", options=list(range(len(samples))) if samples else [0],
                                  format_func=lambda i: f"#{i} · digit {samples[i]['label']}" if samples else str(i), key="er_idx")
        with e2:
            er_eps = st.select_slider("ε", options=[0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05], value=0.02, key="er_eps")
        with e3:
            er_dom = st.selectbox("Domain", ["deeppoly", "deepzono", "refinepoly"], key="er_dom")
        cmd_show = (f"python3 . --netname models/mnist_relu_3_50.onnx --dataset mnist --domain {er_dom} "
                    f"--epsilon {er_eps} --num_tests 1 --from_test {er_idx} --numproc 1")
        st.code(cmd_show, language="bash")
        if st.button("Run ERAN (via WSL)", type="primary"):
            with st.spinner("Running ERAN…"):
                try:
                    repo = os.path.abspath(os.path.dirname(__file__))
                    drive, rest = os.path.splitdrive(repo)
                    root = f"/mnt/{drive.replace(':', '').lower()}{rest.replace(os.sep, '/')}" if drive else repo
                    cmd = (f'export LD_LIBRARY_PATH="{root}/ERAN/local_install/lib:$LD_LIBRARY_PATH" && '
                           f'export PYTHONPATH="{root}/ERAN/ELINA/python_interface:$PYTHONPATH" && '
                           f'cd "{root}/ERAN/tf_verify" && '
                           f'python3 . --netname "{root}/models/mnist_relu_3_50.onnx" --dataset mnist --domain {er_dom} '
                           f'--epsilon {er_eps} --num_tests 1 --from_test {er_idx} --numproc 1')
                    runner = ["wsl", "bash", "-c", cmd] if os.name == "nt" else ["bash", "-c", cmd]
                    t0 = time.perf_counter()
                    res = subprocess.run(runner, capture_output=True, text=True, timeout=60)
                    st.session_state.eran_out = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
                    st.session_state.eran_secs = time.perf_counter() - t0
                    st.session_state.eran_args = (er_idx, er_eps, er_dom)
                except Exception as err:
                    st.session_state.eran_out = f"Could not run ERAN: {err}"
                    st.session_state.eran_secs = None
                    st.session_state.eran_args = (er_idx, er_eps, er_dom)
        out = st.session_state.get("eran_out")
        if out:
            args = st.session_state.get("eran_args", (None, None, None))
            m_ok = re.search(r"img\s+\d+\s+Verified", out)
            m_fail = re.search(r"img\s+\d+\s+Failed", out)
            m_skip = re.search(r"img\s+\d+\s+not considered", out)
            if m_ok:
                html(card("ERAN result", '<span class="teal">Verified</span>', f"image #{args[0]}, ε = {args[1]}, {args[2]}", "ok", True))
            elif m_fail:
                html(card("ERAN result", '<span class="coral">Failed (not proved)</span>', f"image #{args[0]}, ε = {args[1]}, {args[2]}", "fail", True))
            elif m_skip:
                html(card("ERAN result", '<span class="amber">Not considered</span>', "ERAN skips images the network misclassifies.", "warn", True))
            else:
                html(card("ERAN result", "", "No verdict found in the output. See the log below.", "warn", True))
            if samples and args[2] == "deeppoly" and args[0] is not None:
                ours = mnist_verify(int(args[0]), float(args[1]))
                html(f'<div class="small muted">This demo\'s Python DeepPoly on the same input: '
                     f'<b>{"proved" if ours["dp_robust"] else "not proved"}</b> (margin {f(ours["dp_margin"], 2)}). '
                     + (f'ERAN wall time incl. start-up: {st.session_state.eran_secs:.1f} s.' if st.session_state.get("eran_secs") else "")
                     + "</div>")
            with st.expander("Full ERAN output"):
                st.code(out, language=None)

    with right:
        kicker("Reference", "The definitions behind the demo, in one place.")
        st.markdown(r"""
**Abstract element.** For every neuron $x_i$ DeepPoly stores
- a concrete interval $l_i \le x_i \le u_i$, and
- two linear bounds over *earlier* neurons: $a_i^{\le} \le x_i \le a_i^{\ge}$.

**Transformers.**
- *Affine* $x_i = \sum_j w_j x_j + b$: both bounds equal the expression (exact). Concrete bounds come from back-substituting to the inputs.
- *ReLU*, $u \le 0$: $x_i = 0$. $\;l \ge 0$: $x_i = x_j$. Both exact.
- *ReLU*, $l < 0 < u$: upper $x_i \le \frac{u}{u-l}(x_j - l)$; lower $x_i \ge 0$ if $u \le -l$, else $x_i \ge x_j$.

**Proving robustness.** For true class $t$ and every other class $j$, back-substitute $x_t - x_j$ to the inputs. If every lower bound is $> 0$, no input in the region can change the label.

**Sound, not complete.** “Proved” is a guarantee. “Not proved” only means the bounds were too loose.
""")
        st.markdown("""
| Domain | Keeps relations? | Cost | Precision |
|:--|:--:|:--|:--|
| Intervals (Box) | no | very cheap | loosest |
| Zonotopes (DeepZ) | yes | polynomial | good |
| **DeepPoly** | yes (1 lower + 1 upper per neuron) | polynomial | tighter than DeepZ in the paper's experiments |
| Full polyhedra | yes | exponential | most precise; does not scale |
""")
        with st.expander("Cite the paper"):
            st.code("""@article{singh2019deeppoly,
  author  = {Singh, Gagandeep and Gehr, Timon and P{\\"u}schel, Markus and Vechev, Martin},
  title   = {An Abstract Domain for Certifying Neural Networks},
  journal = {Proc. ACM Program. Lang.},
  volume  = {3}, number = {POPL}, pages = {41:1--41:30}, year = {2019},
  doi     = {10.1145/3290354}
}""", language="bibtex")
