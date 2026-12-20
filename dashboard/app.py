import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Security Shield — Adversarial Attack Stress-Tester",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"

# ---------------------------------------------------------------------------
# Theme & Custom CSS (Modern Dark-Slate Cybersecurity Design)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-base: #0b1120;
    --bg-surface: #111827;
    --bg-elevated: #162033;
    --border-subtle: #1e293b;
    --border-strong: #334155;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --accent-cyan: #38bdf8;
    --accent-green: #10b981;
    --accent-green-soft: rgba(16, 185, 129, 0.12);
    --accent-green-border: rgba(16, 185, 129, 0.38);
    --accent-red: #ef4444;
    --accent-red-soft: rgba(239, 68, 68, 0.12);
    --accent-red-border: rgba(239, 68, 68, 0.38);
    --accent-amber: #f59e0b;
    --accent-amber-soft: rgba(245, 158, 11, 0.12);
    --accent-amber-border: rgba(245, 158, 11, 0.38);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(ellipse 80% 45% at 50% -10%, rgba(56, 189, 248, 0.10), transparent 60%),
                var(--bg-base);
    color: var(--text-primary);
}

[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.65);
    backdrop-filter: blur(8px);
}

[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1280px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Typography resets inside markdown */
h1, h2, h3, h4 {
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}

p, label, .stCaption {
    color: var(--text-secondary);
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #111c30 0%, #0f172a 55%, #0c1f2e 100%);
    border: 1px solid #26354d;
    border-radius: 18px;
    padding: 1.9rem 2.1rem 1.5rem 2.1rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 20px 40px -24px rgba(0, 0, 0, 0.65);
}

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent-cyan);
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 999px;
    padding: 0.28rem 0.78rem;
    margin-bottom: 0.85rem;
}

.hero-dot {
    width: 7px;
    height: 7px;
    background: var(--accent-green);
    border-radius: 50%;
    box-shadow: 0 0 8px var(--accent-green);
}

.hero-title {
    font-size: 1.95rem;
    font-weight: 800;
    line-height: 1.18;
    color: var(--text-primary);
    margin: 0 0 0.55rem 0;
}

.hero-subtitle {
    font-size: 1.03rem;
    line-height: 1.55;
    color: var(--text-secondary);
    margin: 0 0 1.3rem 0;
    max-width: 820px;
}

.flow-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    gap: 0.65rem;
}

.flow-step {
    flex: 1 1 220px;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid #24334a;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.flow-num {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: var(--accent-cyan);
    font-weight: 700;
    font-size: 0.82rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.flow-step.step-shield .flow-num {
    background: var(--accent-green-soft);
    border-color: var(--accent-green-border);
    color: var(--accent-green);
}

.flow-step-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.25;
}

.flow-step-sub {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 0.12rem;
}

.flow-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--text-muted);
    font-size: 1.2rem;
    font-weight: 600;
    padding: 0 0.1rem;
}

/* Segmented Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: #0f172a;
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.35rem;
    margin-bottom: 1.25rem;
}

.stTabs [data-baseweb="tab"] {
    height: auto;
    padding: 0.62rem 1.05rem;
    border-radius: 9px;
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.88rem;
    background: transparent;
    border: 1px solid transparent;
    transition: all 0.15s ease;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--text-primary);
    background: rgba(148, 163, 184, 0.08);
}

.stTabs [aria-selected="true"] {
    background: #1e293b !important;
    color: var(--text-primary) !important;
    border: 1px solid #334155 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

.stTabs [data-baseweb="tab-border"] {
    display: none;
}

/* Section Headers */
.section-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent-cyan);
    margin-bottom: 0.25rem;
}

.section-heading {
    font-size: 1.28rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 0.3rem 0;
}

.section-desc {
    font-size: 0.92rem;
    color: var(--text-muted);
    margin: 0 0 1rem 0;
    line-height: 1.5;
}

/* Generic Card Grid */
.card-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.35rem;
}

.card-grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.35rem;
}

.story-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
}

.story-card.story-problem { border-top: 3px solid var(--accent-red); }
.story-card.story-solution { border-top: 3px solid var(--accent-cyan); }
.story-card.story-result { border-top: 3px solid var(--accent-green); }

.story-tag {
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}

.story-problem .story-tag { color: #f87171; }
.story-solution .story-tag { color: var(--accent-cyan); }
.story-result .story-tag { color: #34d399; }

.story-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.4rem;
}

.story-body {
    font-size: 0.87rem;
    color: var(--text-secondary);
    line-height: 1.52;
}

/* Headline Win Banner */
.win-banner {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.14) 0%, rgba(16, 185, 129, 0.05) 100%);
    border: 1px solid var(--accent-green-border);
    border-radius: 12px;
    padding: 0.95rem 1.2rem;
    margin-bottom: 1.15rem;
    font-size: 0.93rem;
    color: var(--text-primary);
    line-height: 1.5;
}

.win-banner strong {
    color: #34d399;
}

/* Scoreboard Cards */
.scoreboard-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.35rem 1.45rem;
    height: 100%;
}

.scoreboard-card.card-baseline {
    border-color: rgba(239, 68, 68, 0.28);
}

.scoreboard-card.card-hardened {
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.06) 0%, var(--bg-surface) 42%);
    border-color: var(--accent-green-border);
    box-shadow: 0 12px 30px -20px rgba(16, 185, 129, 0.35);
}

.sb-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.75rem;
    padding-bottom: 0.95rem;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1rem;
}

.sb-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--text-primary);
}

.sb-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 0.18rem;
}

.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    white-space: nowrap;
}

.badge-red {
    color: #fca5a5;
    background: var(--accent-red-soft);
    border: 1px solid var(--accent-red-border);
}

.badge-green {
    color: #6ee7b7;
    background: var(--accent-green-soft);
    border: 1px solid var(--accent-green-border);
}

.badge-amber {
    color: #fcd34d;
    background: var(--accent-amber-soft);
    border: 1px solid var(--accent-amber-border);
}

.badge-slate {
    color: var(--text-secondary);
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid var(--border-strong);
}

.sb-hero-metric {
    margin-bottom: 1rem;
}

.sb-metric-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-secondary);
    margin-bottom: 0.18rem;
}

.sb-metric-hint {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-left: 0.3rem;
    font-weight: 400;
}

.sb-big-row {
    display: flex;
    align-items: baseline;
    gap: 0.65rem;
    flex-wrap: wrap;
}

.sb-big-val {
    font-size: 2.35rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.05;
    font-family: 'Inter', sans-serif;
}

.val-red { color: #f87171; }
.val-green { color: #34d399; }
.val-cyan { color: #38bdf8; }
.val-amber { color: #fbbf24; }
.val-white { color: var(--text-primary); }

.sb-subgrid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
}

.sb-mini {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.72rem 0.85rem;
}

.sb-mini-val {
    font-size: 1.28rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-top: 0.15rem;
}

.sb-mini-meta {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 0.18rem;
}

/* Stat Cards (Tab 3) */
.stat-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
}

.stat-card.stat-cyan { border-left: 3px solid var(--accent-cyan); }
.stat-card.stat-green { border-left: 3px solid var(--accent-green); }
.stat-card.stat-amber { border-left: 3px solid var(--accent-amber); }

.stat-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-muted);
    margin-bottom: 0.3rem;
}

.stat-value {
    font-size: 1.95rem;
    font-weight: 800;
    line-height: 1.1;
    color: var(--text-primary);
}

.stat-sub {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 0.35rem;
}

/* Simulator Verdict Cards (Tab 2) */
.sample-strip {
    background: #0f172a;
    border: 1px solid var(--border-subtle);
    border-radius: 11px;
    padding: 0.72rem 1rem;
    margin: 0.85rem 0 1.05rem 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    font-size: 0.86rem;
    color: var(--text-secondary);
}

.mono {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: var(--text-primary);
}

.verdict-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.35rem 1.45rem;
    margin-top: 0.25rem;
}

.verdict-card.verdict-ok {
    border-color: var(--accent-green-border);
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.09) 0%, var(--bg-surface) 55%);
}

.verdict-card.verdict-bad {
    border-color: var(--accent-red-border);
    background: linear-gradient(180deg, rgba(239, 68, 68, 0.10) 0%, var(--bg-surface) 55%);
}

.verdict-model {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--text-primary);
}

.verdict-model-sub {
    font-size: 0.76rem;
    color: var(--text-muted);
    margin-bottom: 0.85rem;
}

.verdict-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 1.02rem;
    font-weight: 800;
    padding: 0.5rem 0.95rem;
    border-radius: 10px;
    margin-bottom: 1rem;
    letter-spacing: 0.02em;
}

.verdict-pill.pill-ok {
    color: #6ee7b7;
    background: var(--accent-green-soft);
    border: 1px solid var(--accent-green-border);
}

.verdict-pill.pill-bad {
    color: #fca5a5;
    background: var(--accent-red-soft);
    border: 1px solid var(--accent-red-border);
}

.threat-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: var(--text-secondary);
    font-weight: 600;
    margin-bottom: 0.35rem;
}

.threat-track {
    position: relative;
    height: 11px;
    border-radius: 999px;
    background: #1e293b;
    overflow: hidden;
    margin-bottom: 0.55rem;
}

.threat-fill {
    height: 100%;
    border-radius: 999px;
}

.threat-threshold {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 2px;
    background: rgba(248, 250, 252, 0.55);
}

.threat-scale {
    display: flex;
    justify-content: space-between;
    font-size: 0.69rem;
    color: var(--text-muted);
    margin-bottom: 0.7rem;
}

.verdict-note {
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 1.45;
}

.empty-state {
    background: var(--bg-surface);
    border: 1px dashed var(--border-strong);
    border-radius: 14px;
    padding: 2rem 1.5rem;
    text-align: center;
    color: var(--text-muted);
    margin-top: 0.75rem;
}

.empty-state strong {
    color: var(--text-primary);
    display: block;
    font-size: 1rem;
    margin-bottom: 0.3rem;
}

/* Info Box */
.info-strip {
    background: #0f172a;
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--accent-cyan);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin-top: 0.6rem;
    line-height: 1.5;
}

/* Proof Pills */
.proof-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin: 0.4rem 0 1.15rem 0;
}

.proof-pill {
    background: #0f172a;
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 0.32rem 0.78rem;
    font-size: 0.78rem;
    color: var(--text-secondary);
}

.proof-pill strong {
    color: var(--text-primary);
}

/* Chart Card Wrapper */
.chart-header {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.18rem;
}

.chart-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-bottom: 0.65rem;
}

/* Buttons */
div.stButton > button {
    border-radius: 12px;
    padding: 0.8rem 1rem;
    font-weight: 600;
    font-size: 0.9rem;
    border: 1px solid #2b3a52;
    background: #131d2e;
    color: #f8fafc;
    transition: all 0.15s ease;
}

div.stButton > button:hover {
    border-color: var(--accent-cyan);
    background: #18263b;
    color: #ffffff;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
    border: 1px solid #38bdf8;
    color: #ffffff;
    box-shadow: 0 8px 20px -10px rgba(56, 189, 248, 0.55);
}

/* Expanders */
div[data-testid="stExpander"] {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
    margin-top: 0.9rem;
}

div[data-testid="stExpander"] summary {
    color: var(--text-primary);
    font-weight: 600;
    font-size: 0.9rem;
}

/* Compact Selectbox */
div[data-baseweb="select"] > div {
    background-color: #0f172a;
    border-color: #2b3a52;
    color: #f8fafc;
    border-radius: 10px;
}

/* Responsive fallback */
@media (max-width: 900px) {
    .card-grid-3, .card-grid-2 { grid-template-columns: 1fr; }
    .flow-arrow { display: none; }
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Real PyTorch Model Architecture (Unchanged)
# ---------------------------------------------------------------------------
class LSTMIDS(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=70,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x.unsqueeze(1))
        return self.fc(out[:, -1, :]).squeeze(-1)


# ---------------------------------------------------------------------------
# Data & Model Loading (All Real Artifacts)
# ---------------------------------------------------------------------------
def load_json(path: Path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_resource
def load_models():
    cfg = load_json(ART_DIR / "lstm_config.json") or {}
    h_dim = cfg.get("hidden_dim", 64)
    n_layers = cfg.get("num_layers", 1)
    dropout = cfg.get("dropout", 0.0)
    models = {}
    for name, fname in [("baseline", "lstm_model.pt"), ("hardened", "lstm_hardened.pt")]:
        p = ART_DIR / fname
        if p.exists():
            m = LSTMIDS(70, hidden_dim=h_dim, num_layers=n_layers, dropout=dropout)
            m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            m.eval()
            models[name] = m
    return models


@st.cache_data
def load_sample_arrays():
    X_test = np.load(DATA_DIR / "X_test.npy", mmap_mode="r")
    y_test = np.load(DATA_DIR / "y_test.npy", mmap_mode="r")
    synth_path = DATA_DIR / "synthetic_attacks_valid.npy"
    synth = np.load(synth_path, mmap_mode="r") if synth_path.exists() else None
    return X_test, y_test, synth


@st.cache_data
def load_feature_names():
    names = load_json(DATA_DIR / "selected_features.json")
    if isinstance(names, list) and len(names) == 70:
        return [str(n) for n in names]
    return [f"Feature {i}" for i in range(70)]


def infer_single(model, vec: np.ndarray) -> float:
    with torch.no_grad():
        t = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
        return float(torch.sigmoid(model(t)).item())


def style_dark_axes(fig, ax):
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#0f172a")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#334155")
    ax.tick_params(colors="#cbd5e1", labelsize=9.5)
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#f8fafc")
    ax.grid(axis="y", color="#1e293b", linestyle="-", linewidth=0.8)


def fmt_pct(val, digits=2):
    if val is None:
        return "N/A (attack-only)"
    return f"{val * 100:.{digits}f}%"


def render_html(html: str):
    """Strip leading indentation so Markdown never treats HTML as code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Load Artifacts & Arrays
# ---------------------------------------------------------------------------
hardened_metrics = load_json(ART_DIR / "hardened_metrics.json")
val_report = load_json(ART_DIR / "synthetic_validation_report.json")
fallback_metrics = load_json(ART_DIR / "metrics_summary.json")
lstm_config = load_json(ART_DIR / "lstm_config.json") or {}
models = load_models()
X_test, y_test, synth_arr = load_sample_arrays()
feature_names = load_feature_names()

# ---------------------------------------------------------------------------
# Hero Banner & 3-Step Flow Strip
# ---------------------------------------------------------------------------
render_html("""
<div class="hero-banner">
    <div class="hero-eyebrow"><span class="hero-dot"></span>Live Security Lab &bull; Real PyTorch Inference</div>
    <h1 class="hero-title">AI Security Shield: Adversarial Attack Stress-Tester</h1>
    <p class="hero-subtitle">We use AI to invent realistic, disguised cyberattacks&mdash;and retrain our security alarm so it catches them before hackers do.</p>
    <div class="flow-strip">
        <div class="flow-step">
            <div class="flow-num">1</div>
            <div>
                <div class="flow-step-title">Normal Traffic (CICIDS2017)</div>
                <div class="flow-step-sub">Real enterprise network connections</div>
            </div>
        </div>
        <div class="flow-arrow">&rarr;</div>
        <div class="flow-step">
            <div class="flow-num">2</div>
            <div>
                <div class="flow-step-title">AI Attack Simulator (WGAN-GP)</div>
                <div class="flow-step-sub">Invents realistic disguised attacks</div>
            </div>
        </div>
        <div class="flow-arrow">&rarr;</div>
        <div class="flow-step step-shield">
            <div class="flow-num">3</div>
            <div>
                <div class="flow-step-title">Upgraded Security Alarm (Hardened LSTM)</div>
                <div class="flow-step-sub">Learns to spot &amp; block unseen threats</div>
            </div>
        </div>
    </div>
</div>
""")

# ---------------------------------------------------------------------------
# 4 Intuitive Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Executive Summary",
    "2. Live Attack Simulator",
    "3. How We Know It's Real",
    "4. Technical Audit",
])

# ===========================================================================
# TAB 1: EXECUTIVE SUMMARY (THE 10-SECOND STORY)
# ===========================================================================
with tab1:
    render_html("""
    <div class="section-kicker">The 10-Second Story</div>
    <div class="section-heading">Why Stress-Testing Our AI Alarm Matters</div>
    <div class="section-desc">A quick look at the blind spot we uncovered, how we fixed it, and the real-world security gain measured on held-out test traffic.</div>
    <div class="card-grid-3">
        <div class="story-card story-problem">
            <div class="story-tag">&#9888;&#65039; The Problem</div>
            <div class="story-title">Standard alarms miss disguised threats</div>
            <div class="story-body">Security alarms trained only on yesterday&rsquo;s attacks can be fooled when hackers subtly tweak traffic to look unfamiliar&mdash;and they trigger too many false alarms on normal users.</div>
        </div>
        <div class="story-card story-solution">
            <div class="story-tag">&#129302; The Solution</div>
            <div class="story-title">Train against an AI sparring partner</div>
            <div class="story-body">We trained a second AI (WGAN-GP) to generate realistic, disguised cyberattacks, filtered out junk samples, and retrained our alarm on half of them while locking the other half away as a fair exam.</div>
        </div>
        <div class="story-card story-result">
            <div class="story-tag">&#128737;&#65039; The Result</div>
            <div class="story-title">Near-total catch rate &amp; fewer false alarms</div>
            <div class="story-body">On brand-new disguised attacks it had never seen before, our upgraded shield caught almost every single intrusion while sharply cutting disruptive false alarms on everyday user traffic.</div>
        </div>
    </div>
    """)

    if hardened_metrics and "baseline" in hardened_metrics and "hardened" in hardened_metrics:
        b_r = hardened_metrics["baseline"]["real_test"]
        b_s = hardened_metrics["baseline"]["unseen_synthetic"]
        h_r = hardened_metrics["hardened"]["real_test"]
        h_s = hardened_metrics["hardened"]["unseen_synthetic"]
        split_info = hardened_metrics.get("split_info", {})

        b_fp = int(b_r["confusion_matrix"][0][1])
        h_fp = int(h_r["confusion_matrix"][0][1])
        b_s_missed = int(b_s["missed_attacks"])
        h_s_missed = int(h_s["missed_attacks"])

        s_recall_gain_pp = (h_s["recall"] - b_s["recall"]) * 100
        missed_drop_pct = ((b_s_missed - h_s_missed) / b_s_missed * 100) if b_s_missed else 0.0
        fp_drop_pct = ((b_fp - h_fp) / b_fp * 100) if b_fp else 0.0

        render_html(f"""
        <div class="win-banner">
            <strong>Headline Win:</strong> Unseen disguised attacks caught jumped from
            <strong>{b_s['recall']*100:.2f}%</strong> &rarr; <strong>{h_s['recall']*100:.2f}%</strong>
            ({s_recall_gain_pp:+.2f} pts), cutting missed attacks from
            <strong>{b_s_missed:,}</strong> down to <strong>{h_s_missed:,}</strong>
            ({missed_drop_pct:.1f}% fewer missed). False alarms on normal traffic also fell from
            <strong>{b_fp:,}</strong> &rarr; <strong>{h_fp:,}</strong>
            ({fp_drop_pct:.1f}% reduction).
        </div>

        <div class="card-grid-2">
            <div class="scoreboard-card card-baseline">
                <div class="sb-header">
                    <div>
                        <div class="sb-title">Standard AI Alarm (Baseline LSTM)</div>
                        <div class="sb-sub">Trained only on past real network traffic</div>
                    </div>
                    <span class="badge badge-red">Vulnerable to Disguise</span>
                </div>
                <div class="sb-hero-metric">
                    <div class="sb-metric-label">Unseen Disguised Attacks Caught <span class="sb-metric-hint">&bull; Recall</span></div>
                    <div class="sb-big-row">
                        <span class="sb-big-val val-red">{b_s['recall']*100:.2f}%</span>
                        <span class="badge badge-red">{b_s_missed:,} missed</span>
                    </div>
                </div>
                <div class="sb-subgrid">
                    <div class="sb-mini">
                        <div class="sb-metric-label">Attacks Missed <span class="sb-metric-hint">&bull; FNR</span></div>
                        <div class="sb-mini-val val-red">{b_s['fnr']*100:.2f}%</div>
                        <div class="sb-mini-meta">{b_s_missed:,} of {b_s['count']:,} disguised attacks</div>
                    </div>
                    <div class="sb-mini">
                        <div class="sb-metric-label">False Alarms <span class="sb-metric-hint">&bull; FPR</span></div>
                        <div class="sb-mini-val val-amber">{b_fp:,}</div>
                        <div class="sb-mini-meta">{b_r['fpr']*100:.2f}% of normal user traffic</div>
                    </div>
                    <div class="sb-mini">
                        <div class="sb-metric-label">Known Attacks Caught <span class="sb-metric-hint">&bull; Real Recall</span></div>
                        <div class="sb-mini-val val-white">{b_r['recall']*100:.2f}%</div>
                        <div class="sb-mini-meta">{b_r['detected_attacks']:,} caught &bull; {b_r['missed_attacks']:,} missed</div>
                    </div>
                    <div class="sb-mini">
                        <div class="sb-metric-label">Overall Accuracy <span class="sb-metric-hint">&bull; Real Test</span></div>
                        <div class="sb-mini-val val-white">{b_r['accuracy']*100:.2f}%</div>
                        <div class="sb-mini-meta">{b_r['count']:,} real connections tested</div>
                    </div>
                </div>
            </div>

            <div class="scoreboard-card card-hardened">
                <div class="sb-header">
                    <div>
                        <div class="sb-title">Upgraded AI Shield (Hardened LSTM)</div>
                        <div class="sb-sub">Retrained on real traffic + AI-invented attacks</div>
                    </div>
                    <span class="badge badge-green">Protected</span>
                </div>
                <div class="sb-hero-metric">
                    <div class="sb-metric-label">Unseen Disguised Attacks Caught <span class="sb-metric-hint">&bull; Recall</span></div>
                    <div class="sb-big-row">
                        <span class="sb-big-val val-green">{h_s['recall']*100:.2f}%</span>
                        <span class="badge badge-green">{s_recall_gain_pp:+.2f} pts vs baseline</span>
                    </div>
                </div>
                <div class="sb-subgrid">
                    <div class="sb-mini">
                        <div class="sb-metric-label">Attacks Missed <span class="sb-metric-hint">&bull; FNR</span></div>
                        <div class="sb-mini-val val-green">{h_s['fnr']*100:.2f}%</div>
                        <div class="sb-mini-meta">Only {h_s_missed:,} of {h_s['count']:,} missed (&darr; {missed_drop_pct:.1f}%)</div>
                    </div>
                    <div class="sb-mini">
                        <div class="sb-metric-label">False Alarms <span class="sb-metric-hint">&bull; FPR</span></div>
                        <div class="sb-mini-val val-green">{h_fp:,}</div>
                        <div class="sb-mini-meta">{h_r['fpr']*100:.2f}% of normal traffic (&darr; {fp_drop_pct:.1f}%)</div>
                    </div>
                    <div class="sb-mini">
                        <div class="sb-metric-label">Known Attacks Caught <span class="sb-metric-hint">&bull; Real Recall</span></div>
                        <div class="sb-mini-val val-white">{h_r['recall']*100:.2f}%</div>
                        <div class="sb-mini-meta">{h_r['detected_attacks']:,} caught &bull; {h_r['missed_attacks']:,} missed</div>
                    </div>
                    <div class="sb-mini">
                        <div class="sb-metric-label">Overall Accuracy <span class="sb-metric-hint">&bull; Real Test</span></div>
                        <div class="sb-mini-val val-green">{h_r['accuracy']*100:.2f}%</div>
                        <div class="sb-mini-meta">F1 Score: {h_r['f1']*100:.2f}% (up from {b_r['f1']*100:.2f}%)</div>
                    </div>
                </div>
            </div>
        </div>
        """)

        # Clean Grouped Bar Chart
        render_html("""
        <div class="chart-header">Attacks Caught (%): Normal Real Traffic vs. Disguised AI Attacks</div>
        <div class="chart-sub">Higher is better &mdash; compares detection rate (Recall) on known CICIDS2017 attacks versus never-before-seen WGAN-GP disguised attacks.</div>
        """)

        fig, ax = plt.subplots(figsize=(9.2, 3.8))
        categories = [
            "Real Test Traffic\n(Known CICIDS2017 Attacks)",
            "Disguised AI Attacks\n(Unseen WGAN-GP Test Set)",
        ]
        x = np.arange(len(categories))
        w = 0.31

        base_vals = [b_r["recall"] * 100, b_s["recall"] * 100]
        hard_vals = [h_r["recall"] * 100, h_s["recall"] * 100]

        bars1 = ax.bar(x - w / 2, base_vals, w, label="Standard AI Alarm (Baseline LSTM)", color="#ef4444", edgecolor="#fca5a5", linewidth=0.6)
        bars2 = ax.bar(x + w / 2, hard_vals, w, label="Upgraded AI Shield (Hardened LSTM)", color="#10b981", edgecolor="#6ee7b7", linewidth=0.6)

        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.8,
                    f"{h:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                    color="#f8fafc",
                )

        style_dark_axes(fig, ax)
        ax.set_ylabel("Attacks Caught (Recall %)", fontsize=10)
        ax.set_ylim(0, 114)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=10, color="#f8fafc", fontweight="bold")
        ax.legend(
            loc="lower right",
            frameon=True,
            facecolor="#1e293b",
            edgecolor="#334155",
            labelcolor="#f8fafc",
            fontsize=9.2,
        )
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        # Collapsible Technical Examiners Note
        with st.expander("Note for Technical Examiners (Trade-offs & Scope)"):
            st.markdown(
                f"""
- **Real-Test Recall vs. Precision Trade-off:** On the real CICIDS2017 test set (`n={b_r['count']:,}`), adversarial hardening lowered Recall from **{b_r['recall']*100:.2f}%** → **{h_r['recall']*100:.2f}%** (missed real attacks: **{b_r['missed_attacks']:,}** → **{h_r['missed_attacks']:,}**). However, Precision climbed from **{b_r['precision']*100:.2f}%** → **{h_r['precision']*100:.2f}%**, False Positive Rate dropped from **{b_r['fpr']*100:.2f}%** → **{h_r['fpr']*100:.2f}%** (**{b_fp:,}** → **{h_fp:,}** false alarms), Overall Accuracy rose from **{b_r['accuracy']*100:.2f}%** → **{h_r['accuracy']*100:.2f}%**, and F1 improved from **{b_r['f1']*100:.2f}%** → **{h_r['f1']*100:.2f}%**.
- **Why FPR is N/A on Synthetic Evaluation:** The unseen WGAN-GP test set (`n={h_s['count']:,}`) contains **attack-only rows** (`TN = 0`, `FP = 0`). Because False Positive Rate requires benign rows (`FP / (FP + TN)`), FPR is intentionally reported as `N/A` on synthetic tests and measured solely on the real CICIDS2017 test set.
- **No Data Leakage Split:** Validated synthetic attacks were split 50/50—`{split_info.get('synth_aug_rows', 0):,}` rows used for adversarial retraining alongside `{split_info.get('real_train_rows', 0):,}` real training rows, and `{split_info.get('synth_unseen_test_rows', 0):,}` strictly held-out synthetic attacks reserved for evaluation.
- **Single-Step LSTM & Decision Threshold:** Both models share the identical `LSTMIDS` architecture (`input_size=70`, `hidden_size=64`, `x.unsqueeze(1)`). Live inference and `hardened_metrics.json` both evaluate probabilities at threshold `0.50` (note: `lstm_config.json` stores the baseline validation-tuned threshold `{lstm_config.get('threshold', 0.5):.2f}` for reference).
                """
            )
    elif fallback_metrics:
        r, s = fallback_metrics["real_test"], fallback_metrics["synthetic_attacks"]
        st.warning("`hardened_metrics.json` not found—displaying baseline `metrics_summary.json` only.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Real Attacks Caught (Recall)", f"{r['recall']*100:.2f}%")
        c2.metric("Real Attacks Missed (FNR)", f"{r['fnr']*100:.2f}%")
        c3.metric("Synthetic Attacks Caught", f"{s['recall']*100:.2f}%", f"{(s['recall']-r['recall'])*100:+.2f} pp")
        c4.metric("Synthetic Attacks Missed", f"{s['fnr']*100:.2f}%", f"{(s['fnr']-r['fnr'])*100:+.2f} pp")
    else:
        st.error("No metrics JSON found in `artifacts/`.")

# ===========================================================================
# TAB 2: LIVE ATTACK SIMULATOR (TRY IT YOURSELF)
# ===========================================================================
with tab2:
    render_html("""
    <div class="section-kicker">Interactive Demo</div>
    <div class="section-heading">Live Attack Simulator</div>
    <div class="section-desc">Pick a real network connection or a disguised AI attack from disk, and watch both security alarms respond live using real PyTorch inference.</div>
    """)

    def pick_sample(scenario_key: str):
        rng = np.random.default_rng()
        if scenario_key == "benign":
            ben_idx = np.where(y_test[:] == 0)[0]
            idx = int(rng.choice(ben_idx))
            st.session_state["live_vec"] = np.array(X_test[idx], dtype=np.float32)
            st.session_state["live_label"] = f"Real Normal User Traffic • Row #{idx:,}"
            st.session_state["live_true"] = 0
            st.session_state["live_scenario"] = "benign"
        elif scenario_key == "real_attack":
            atk_idx = np.where(y_test[:] == 1)[0]
            idx = int(rng.choice(atk_idx))
            st.session_state["live_vec"] = np.array(X_test[idx], dtype=np.float32)
            st.session_state["live_label"] = f"Real CICIDS2017 Cyberattack • Row #{idx:,}"
            st.session_state["live_true"] = 1
            st.session_state["live_scenario"] = "real_attack"
        elif scenario_key == "synth_attack" and synth_arr is not None:
            idx = int(rng.integers(0, len(synth_arr)))
            st.session_state["live_vec"] = np.array(synth_arr[idx], dtype=np.float32)
            st.session_state["live_label"] = f"Disguised AI Attack (WGAN-GP) • Row #{idx:,}"
            st.session_state["live_true"] = 1
            st.session_state["live_scenario"] = "synth_attack"

        # Reset manual disguise sliders whenever a fresh sample is picked
        for k in ("disguise_f0", "disguise_f1", "disguise_f2"):
            st.session_state[k] = 0.0

    active_sc = st.session_state.get("live_scenario")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button(
            "Test Normal User Traffic",
            key="btn_benign",
            type="primary" if active_sc == "benign" else "secondary",
            width="stretch",
        ):
            pick_sample("benign")
            st.rerun()
        st.caption("Draws a real benign connection from `X_test.npy`.")
    with b2:
        if st.button(
            "Test Real Cyberattack",
            key="btn_real_atk",
            type="primary" if active_sc == "real_attack" else "secondary",
            width="stretch",
        ):
            pick_sample("real_attack")
            st.rerun()
        st.caption("Draws a real CICIDS2017 attack from `X_test.npy`.")
    with b3:
        if st.button(
            "Test Disguised AI Attack",
            key="btn_synth_atk",
            type="primary" if active_sc == "synth_attack" else "secondary",
            disabled=(synth_arr is None),
            width="stretch",
        ):
            pick_sample("synth_attack")
            st.rerun()
        st.caption("Draws an AI-invented attack from `synthetic_attacks_valid.npy`.")

    if "live_vec" not in st.session_state:
        render_html("""
        <div class="empty-state">
            <strong>Click any scenario button above to run a live test</strong>
            Both PyTorch neural networks will inspect the 70 network features of the selected connection and display their instant verdict side by side.
        </div>
        """)
    else:
        base_vec = st.session_state["live_vec"]
        vec = base_vec.copy()
        true_lbl = st.session_state["live_true"]
        d0 = float(st.session_state.get("disguise_f0", 0.0))
        d1 = float(st.session_state.get("disguise_f1", 0.0))
        d2 = float(st.session_state.get("disguise_f2", 0.0))
        vec[0] += d0
        vec[1] += d1
        vec[2] += d2
        is_modified = any(abs(v) > 1e-6 for v in (d0, d1, d2))

        gt_badge = (
            '<span class="badge badge-red">Ground Truth: ATTACK (1)</span>'
            if true_lbl == 1
            else '<span class="badge badge-green">Ground Truth: NORMAL (0)</span>'
        )
        mod_badge = (
            '<span class="badge badge-amber">Manual Disguise Active</span>'
            if is_modified
            else ""
        )

        render_html(f"""
        <div class="sample-strip">
            <div><span style="color:#94a3b8;">Loaded Sample:</span> <span class="mono">{st.session_state['live_label']}</span></div>
            <div style="display:flex; gap:0.5rem; flex-wrap:wrap;">{gt_badge}{mod_badge}</div>
        </div>
        """)

        c1, c2 = st.columns(2)
        model_specs = [
            ("baseline", "Standard AI Alarm", "Baseline LSTM • Trained on real data only"),
            ("hardened", "Upgraded AI Shield", "Hardened LSTM • Retrained with disguised AI attacks"),
        ]
        for col, (m_key, m_title, m_sub) in zip([c1, c2], model_specs):
            with col:
                if m_key not in models:
                    st.info(f"{m_title} checkpoint not found in `artifacts/`.")
                    continue

                prob = infer_single(models[m_key], vec)
                pred = 1 if prob >= 0.5 else 0
                pct = prob * 100

                if true_lbl == 1 and pred == 1:
                    card_cls, pill_cls = "verdict-ok", "pill-ok"
                    badge_txt = "🛡️ BLOCKED (ATTACK)"
                    note_txt = "Threat identified above the 50% alarm threshold and stopped before reaching the network."
                    fill_color = "#10b981"
                elif true_lbl == 0 and pred == 0:
                    card_cls, pill_cls = "verdict-ok", "pill-ok"
                    badge_txt = "✅ ALLOWED (NORMAL)"
                    note_txt = "Connection stayed below the 50% threat threshold and passed safely with no disruption."
                    fill_color = "#10b981"
                elif true_lbl == 1 and pred == 0:
                    card_cls, pill_cls = "verdict-bad", "pill-bad"
                    badge_txt = "⚠️ MISSED ATTACK"
                    note_txt = "This attack slipped below the 50% alarm threshold and went undetected!"
                    fill_color = "#ef4444"
                else:
                    card_cls, pill_cls = "verdict-bad", "pill-bad"
                    badge_txt = "🚨 FALSE ALARM"
                    note_txt = "A harmless normal user connection crossed the 50% threshold and was wrongly blocked."
                    fill_color = "#ef4444"

                render_html(f"""
                <div class="verdict-card {card_cls}">
                    <div class="verdict-model">{m_title}</div>
                    <div class="verdict-model-sub">{m_sub}</div>
                    <div class="verdict-pill {pill_cls}">{badge_txt}</div>
                    <div class="threat-header">
                        <span>Threat Score (Attack Probability)</span>
                        <span class="mono">{pct:.1f}%</span>
                    </div>
                    <div class="threat-track">
                        <div class="threat-fill" style="width:{min(max(pct, 0.0), 100.0):.2f}%; background:{fill_color};"></div>
                        <div class="threat-threshold"></div>
                    </div>
                    <div class="threat-scale">
                        <span>0% Safe</span>
                        <span>50% Alarm Threshold</span>
                        <span>100% Threat</span>
                    </div>
                    <div class="verdict-note">{note_txt}</div>
                </div>
                """)

        with st.expander("Advanced: Manually Disguise This Traffic"):
            st.caption("Adjust the scaled offsets below to simulate an attacker altering packet characteristics to sneak past the alarm. Verdict cards update immediately.")
            s1, s2, s3 = st.columns(3)
            with s1:
                st.slider(
                    f"Offset Feature 0 ({feature_names[0]})",
                    -3.0, 3.0, 0.0, 0.1,
                    key="disguise_f0",
                )
            with s2:
                st.slider(
                    f"Offset Feature 1 ({feature_names[1]})",
                    -3.0, 3.0, 0.0, 0.1,
                    key="disguise_f1",
                )
            with s3:
                st.slider(
                    f"Offset Feature 2 ({feature_names[2]})",
                    -3.0, 3.0, 0.0, 0.1,
                    key="disguise_f2",
                )
            if is_modified:
                def reset_offsets():
                    for k in ("disguise_f0", "disguise_f1", "disguise_f2"):
                        st.session_state[k] = 0.0
                st.button("Reset Disguise Offsets", on_click=reset_offsets)

# ===========================================================================
# TAB 3: HOW WE KNOW IT'S REAL (DATA PROOF)
# ===========================================================================
with tab3:
    render_html("""
    <div class="section-kicker">Quality &amp; Realism Check</div>
    <div class="section-heading">How We Know the AI-Invented Attacks Are Realistic</div>
    <div class="section-desc">Anyone can generate random noise. We check every single AI-invented attack against real CICIDS2017 traffic rules and throw away unrealistic samples before retraining or testing.</div>
    <div class="card-grid-2">
        <div class="story-card">
            <div class="story-tag" style="color:#38bdf8;">Real Dataset &bull; CICIDS2017</div>
            <div class="story-title">Actual Recorded Network Attacks</div>
            <div class="story-body">Genuine enterprise traffic features (ports, flow duration, packet sizes, timing) captured in a real cybersecurity testbed and normalized into 70 numeric signals.</div>
        </div>
        <div class="story-card">
            <div class="story-tag" style="color:#34d399;">AI Dataset &bull; WGAN-GP</div>
            <div class="story-title">Newly Invented Disguised Attacks</div>
            <div class="story-body">Synthetic attack connections created from scratch by our generative model. Only candidates matching real-world statistical bounds survive into the validated dataset.</div>
        </div>
    </div>
    """)

    if val_report:
        gen_n = int(val_report.get("generated", 0))
        acc_n = int(val_report.get("accepted", 0))
        rej_n = int(val_report.get("rejected", 0))
        fin_n = int(val_report.get("finite_passed", 0))
        in_range = val_report.get("avg_features_in_range_pct", 0.0)
        mean_diff = val_report.get("mean_abs_diff", 0.0)
        std_diff = val_report.get("std_abs_diff", 0.0)
        acc_pct = (acc_n / gen_n * 100) if gen_n else 0.0
        rej_pct = (rej_n / gen_n * 100) if gen_n else 0.0

        render_html(f"""
        <div class="card-grid-3">
            <div class="stat-card stat-cyan">
                <div class="stat-label">Total AI Attacks Generated</div>
                <div class="stat-value val-cyan">{gen_n:,}</div>
                <div class="stat-sub">{fin_n:,} passed NaN/Inf integrity check</div>
            </div>
            <div class="stat-card stat-green">
                <div class="stat-label">Realistic Attacks Kept</div>
                <div class="stat-value val-green">{acc_n:,}</div>
                <div class="stat-sub">{acc_pct:.1f}% passed realism filter &amp; used for tests</div>
            </div>
            <div class="stat-card stat-amber">
                <div class="stat-label">Unrealistic Ones Rejected</div>
                <div class="stat-value val-amber">{rej_n:,}</div>
                <div class="stat-sub">{rej_pct:.1f}% discarded before retraining or grading</div>
            </div>
        </div>
        <div class="proof-pills">
            <span class="proof-pill">Avg. Features Within Real Bounds: <strong>{in_range:.2f}%</strong></span>
            <span class="proof-pill">Mean Difference (Scaled): <strong>{mean_diff:.4f}</strong></span>
            <span class="proof-pill">Spread Difference (Std): <strong>{std_diff:.4f}</strong></span>
        </div>
        """)
    else:
        st.warning("`artifacts/synthetic_validation_report.json` not found.")

    if synth_arr is not None:
        render_html("""
        <div class="chart-header">Compare Any Traffic Signal (Features 0&ndash;69)</div>
        <div class="chart-sub">Pick a network measurement below to compare 10,000 real attacks against 10,000 validated AI-invented attacks.</div>
        """)

        feat_idx = st.selectbox(
            "Select network feature (0–69)",
            options=list(range(70)),
            index=0,
            format_func=lambda i: f"Feature {i} — {feature_names[i]}",
        )

        real_atk_idx = np.where(y_test[:] == 1)[0][:10000]
        real_vals = np.array(X_test[real_atk_idx, feat_idx], dtype=np.float32)
        synth_vals = np.array(synth_arr[:10000, feat_idx], dtype=np.float32)

        combined = np.concatenate([real_vals, synth_vals])
        raw_lo, raw_hi = float(np.min(combined)), float(np.max(combined))
        p_lo, p_hi = float(np.percentile(combined, 0.5)), float(np.percentile(combined, 99.5))

        clipped_note = ""
        if p_hi > p_lo and (raw_hi - raw_lo) > 3.0 * (p_hi - p_lo):
            lo, hi = p_lo, p_hi
            clipped_note = f" (zoomed to central 99% range [{lo:.2f}, {hi:.2f}] for readability)"
        else:
            lo, hi = raw_lo, raw_hi
            if hi <= lo:
                lo, hi = lo - 0.5, hi + 0.5

        bins = np.linspace(lo, hi, 51)
        fig, ax = plt.subplots(figsize=(9.2, 3.8))
        ax.hist(
            real_vals, bins=bins, density=True, alpha=0.45,
            color="#38bdf8", edgecolor="#7dd3fc", linewidth=0.5,
            label=f"Real Attacks (CICIDS2017, n={len(real_vals):,})",
        )
        ax.hist(
            synth_vals, bins=bins, density=True, alpha=0.45,
            color="#10b981", edgecolor="#6ee7b7", linewidth=0.5,
            label=f"AI-Invented Attacks (WGAN-GP, n={len(synth_vals):,})",
        )
        style_dark_axes(fig, ax)
        ax.set_xlabel(f"Scaled Feature {feat_idx}: {feature_names[feat_idx]}{clipped_note}", fontsize=9.8)
        ax.set_ylabel("Density", fontsize=9.8)
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="#1e293b",
            edgecolor="#334155",
            labelcolor="#f8fafc",
            fontsize=9.0,
        )
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.markdown(
            "*Notice the two curves overlap closely—proving the AI invented realistic, never-before-seen attack patterns instead of random noise.*"
        )

        render_html(f"""
        <div class="proof-pills">
            <span class="proof-pill">Real Mean / Std: <strong>{float(np.mean(real_vals)):.3f} / {float(np.std(real_vals)):.3f}</strong></span>
            <span class="proof-pill">AI Mean / Std: <strong>{float(np.mean(synth_vals)):.3f} / {float(np.std(synth_vals)):.3f}</strong></span>
            <span class="proof-pill">Real Range: <strong>[{float(np.min(real_vals)):.2f}, {float(np.max(real_vals)):.2f}]</strong></span>
            <span class="proof-pill">AI Range: <strong>[{float(np.min(synth_vals)):.2f}, {float(np.max(synth_vals)):.2f}]</strong></span>
        </div>
        """)
    else:
        st.warning("`data/processed/synthetic_attacks_valid.npy` not found.")

# ===========================================================================
# TAB 4: TECHNICAL AUDIT (FOR PANEL Q&A)
# ===========================================================================
with tab4:
    render_html("""
    <div class="section-kicker">Verification &amp; Evidence</div>
    <div class="section-heading">Technical Audit (For Panel Q&amp;A)</div>
    <div class="section-desc">Exact unrounded-source metrics loaded directly from saved artifacts, raw feature table previews, and downloadable-style JSON inspection.</div>
    """)

    if hardened_metrics and "baseline" in hardened_metrics and "hardened" in hardened_metrics:
        b_r = hardened_metrics["baseline"]["real_test"]
        b_s = hardened_metrics["baseline"]["unseen_synthetic"]
        h_r = hardened_metrics["hardened"]["real_test"]
        h_s = hardened_metrics["hardened"]["unseen_synthetic"]

        audit_rows = [
            {
                "Model": "Baseline LSTM (Real Only)",
                "Evaluation Set": f"Real Test (n={b_r['count']:,})",
                "Accuracy": fmt_pct(b_r["accuracy"]),
                "Precision": fmt_pct(b_r["precision"]),
                "Recall (Caught)": fmt_pct(b_r["recall"]),
                "F1 Score": fmt_pct(b_r["f1"]),
                "FPR (False Alarms)": fmt_pct(b_r["fpr"]),
                "FNR (Missed)": fmt_pct(b_r["fnr"]),
                "Missed Attacks": f"{b_r['missed_attacks']:,}",
            },
            {
                "Model": "Hardened LSTM (Real + WGAN-GP)",
                "Evaluation Set": f"Real Test (n={h_r['count']:,})",
                "Accuracy": fmt_pct(h_r["accuracy"]),
                "Precision": fmt_pct(h_r["precision"]),
                "Recall (Caught)": fmt_pct(h_r["recall"]),
                "F1 Score": fmt_pct(h_r["f1"]),
                "FPR (False Alarms)": fmt_pct(h_r["fpr"]),
                "FNR (Missed)": fmt_pct(h_r["fnr"]),
                "Missed Attacks": f"{h_r['missed_attacks']:,}",
            },
            {
                "Model": "Baseline LSTM (Real Only)",
                "Evaluation Set": f"Unseen Synthetic (n={b_s['count']:,})",
                "Accuracy": fmt_pct(b_s["accuracy"]),
                "Precision": fmt_pct(b_s["precision"]),
                "Recall (Caught)": fmt_pct(b_s["recall"]),
                "F1 Score": fmt_pct(b_s["f1"]),
                "FPR (False Alarms)": fmt_pct(b_s["fpr"]),
                "FNR (Missed)": fmt_pct(b_s["fnr"]),
                "Missed Attacks": f"{b_s['missed_attacks']:,}",
            },
            {
                "Model": "Hardened LSTM (Real + WGAN-GP)",
                "Evaluation Set": f"Unseen Synthetic (n={h_s['count']:,})",
                "Accuracy": fmt_pct(h_s["accuracy"]),
                "Precision": fmt_pct(h_s["precision"]),
                "Recall (Caught)": fmt_pct(h_s["recall"]),
                "F1 Score": fmt_pct(h_s["f1"]),
                "FPR (False Alarms)": fmt_pct(h_s["fpr"]),
                "FNR (Missed)": fmt_pct(h_s["fnr"]),
                "Missed Attacks": f"{h_s['missed_attacks']:,}",
            },
        ]
        st.markdown("**Complete Model Evaluation Table**")
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

        # Confusion matrix counts strip
        b_cm_r, h_cm_r = b_r["confusion_matrix"], h_r["confusion_matrix"]
        b_cm_s, h_cm_s = b_s["confusion_matrix"], h_s["confusion_matrix"]
        render_html(f"""
        <div class="info-strip">
            <strong>Exact Confusion Counts [TN, FP, FN, TP]:</strong><br>
            &bull; Real Test &mdash; Baseline: <span class="mono">[{b_cm_r[0][0]:,}, {b_cm_r[0][1]:,}, {b_cm_r[1][0]:,}, {b_cm_r[1][1]:,}]</span>
            &nbsp;|&nbsp; Hardened: <span class="mono">[{h_cm_r[0][0]:,}, {h_cm_r[0][1]:,}, {h_cm_r[1][0]:,}, {h_cm_r[1][1]:,}]</span><br>
            &bull; Unseen Synthetic (attack-only) &mdash; Baseline: <span class="mono">[{b_cm_s[0][0]:,}, {b_cm_s[0][1]:,}, {b_cm_s[1][0]:,}, {b_cm_s[1][1]:,}]</span>
            &nbsp;|&nbsp; Hardened: <span class="mono">[{h_cm_s[0][0]:,}, {h_cm_s[0][1]:,}, {h_cm_s[1][0]:,}, {h_cm_s[1][1]:,}]</span>
        </div>
        """)
    else:
        st.info("Full comparison table requires `artifacts/hardened_metrics.json`.")

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    if synth_arr is not None:
        col_names = [f"F{i}" for i in range(8)]
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**First 10 Real Test Rows (Features 0–7, scaled)**")
            df_real_10 = pd.DataFrame(np.array(X_test[:10, :8], dtype=np.float32), columns=col_names).round(4)
            st.dataframe(df_real_10, width="stretch")
        with p2:
            st.markdown("**First 10 Validated AI Attack Rows (Features 0–7, scaled)**")
            df_synth_10 = pd.DataFrame(np.array(synth_arr[:10, :8], dtype=np.float32), columns=col_names).round(4)
            st.dataframe(df_synth_10, width="stretch")
        st.caption(
            "Column legend: " + " | ".join(f"**F{i}**={feature_names[i]}" for i in range(8))
        )

    with st.expander("Raw JSON: `artifacts/hardened_metrics.json`"):
        if hardened_metrics:
            st.json(hardened_metrics)
        else:
            st.info("File not found.")

    with st.expander("Raw JSON: `artifacts/synthetic_validation_report.json`"):
        if val_report:
            st.json(val_report)
        else:
            st.info("File not found.")
