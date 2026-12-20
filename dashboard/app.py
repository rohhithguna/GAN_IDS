import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="WGAN-GP IDS Robustness Dashboard", layout="wide")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"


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
            m.load_state_dict(torch.load(p, map_location="cpu"))
            m.eval()
            models[name] = m
    return models


@st.cache_data
def load_sample_arrays():
    X_test = np.load(DATA_DIR / "X_test.npy", mmap_mode="r")
    y_test = np.load(DATA_DIR / "y_test.npy", mmap_mode="r")
    synth = np.load(DATA_DIR / "synthetic_attacks_valid.npy", mmap_mode="r") if (DATA_DIR / "synthetic_attacks_valid.npy").exists() else None
    return X_test, y_test, synth


def infer_single(model, vec: np.ndarray) -> float:
    with torch.no_grad():
        t = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
        return float(torch.sigmoid(model(t)).item())


st.title("WGAN-GP IDS Robustness & Adversarial Hardening Dashboard")
st.caption("CICIDS2017 Binary IDS | Frozen Baseline LSTM vs. Adversarially Hardened LSTM")

metrics = load_json(ART_DIR / "metrics_summary.json")
val_report = load_json(ART_DIR / "synthetic_validation_report.json")
hardened_metrics = load_json(ART_DIR / "hardened_metrics.json")
models = load_models()
X_test, y_test, synth_arr = load_sample_arrays()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Robustness Proof",
    "2. Live Attack Tester",
    "3. Real vs. Synthetic Data",
    "4. Validation & Artifacts Audit",
])

with tab1:
    if hardened_metrics and "baseline" in hardened_metrics and "hardened" in hardened_metrics:
        b_r = hardened_metrics["baseline"]["real_test"]
        b_s = hardened_metrics["baseline"]["unseen_synthetic"]
        h_r = hardened_metrics["hardened"]["real_test"]
        h_s = hardened_metrics["hardened"]["unseen_synthetic"]

        st.subheader("Before vs. After Adversarial Retraining (Hardened LSTM)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baseline Real Recall", f"{b_r['recall']*100:.2f}%")
        c2.metric("Hardened Real Recall", f"{h_r['recall']*100:.2f}%", f"{(h_r['recall']-b_r['recall'])*100:+.2f} pp")
        c3.metric("Baseline Unseen Synth Recall", f"{b_s['recall']*100:.2f}%")
        c4.metric("Hardened Unseen Synth Recall", f"{h_s['recall']*100:.2f}%", f"{(h_s['recall']-b_s['recall'])*100:+.2f} pp")

        df_cmp = pd.DataFrame([
            {
                "Model": "Baseline LSTM (Real Only)",
                "Real Recall (%)": round(b_r["recall"]*100, 2),
                "Real FNR (%)": round(b_r["fnr"]*100, 2),
                "Unseen Synth Recall (%)": round(b_s["recall"]*100, 2),
                "Unseen Synth FNR (%)": round(b_s["fnr"]*100, 2),
                "Missed Synth Attacks": b_s["missed_attacks"],
            },
            {
                "Model": "Hardened LSTM (Real + WGAN-GP)",
                "Real Recall (%)": round(h_r["recall"]*100, 2),
                "Real FNR (%)": round(h_r["fnr"]*100, 2),
                "Unseen Synth Recall (%)": round(h_s["recall"]*100, 2),
                "Unseen Synth FNR (%)": round(h_s["fnr"]*100, 2),
                "Missed Synth Attacks": h_s["missed_attacks"],
            },
        ])
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(7, 3.5))
        labels = ["Real Test Recall", "Unseen Synthetic Recall"]
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w/2, [b_r["recall"]*100, b_s["recall"]*100], w, label="Baseline LSTM", color="#d9534f")
        ax.bar(x + w/2, [h_r["recall"]*100, h_s["recall"]*100], w, label="Hardened LSTM", color="#2e7d32")
        ax.set_ylabel("Recall (%)")
        ax.set_ylim(0, 105)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig)
        st.info("Note: Unseen synthetic test set contains attack-only rows (TN=0, FP=0), so FPR is N/A on synthetic evaluation.")
    elif metrics:
        st.subheader("Baseline Frozen LSTM Evaluation")
        r, s = metrics["real_test"], metrics["synthetic_attacks"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Real Test Recall", f"{r['recall']*100:.2f}%")
        c2.metric("Real Test FNR", f"{r['fnr']*100:.2f}%")
        c3.metric("Synthetic Recall", f"{s['recall']*100:.2f}%", f"{(s['recall']-r['recall'])*100:+.2f} pp")
        c4.metric("Synthetic FNR", f"{s['fnr']*100:.2f}%", f"{(s['fnr']-r['fnr'])*100:+.2f} pp")
        st.warning("Run src/train_hardened.py to unlock the side-by-side Hardened LSTM comparison.")
    else:
        st.error("No metrics JSON found in artifacts/.")

with tab2:
    st.subheader("Live PyTorch Inference Tester")
    st.write("Pick a real test row or a WGAN-GP synthetic attack directly from disk and run both models live.")
    source = st.radio("Sample source", ["Real Test Attack", "Real Test Benign", "WGAN-GP Synthetic Attack"], horizontal=True)

    if st.button("Pick Random Sample"):
        rng = np.random.default_rng()
        if source == "WGAN-GP Synthetic Attack" and synth_arr is not None:
            idx = int(rng.integers(0, len(synth_arr)))
            st.session_state["live_vec"] = np.array(synth_arr[idx], dtype=np.float32)
            st.session_state["live_label"] = f"Synthetic Attack #{idx}"
            st.session_state["live_true"] = 1
        elif source == "Real Test Attack":
            atk_idx = np.where(y_test[:] == 1)[0]
            idx = int(rng.choice(atk_idx))
            st.session_state["live_vec"] = np.array(X_test[idx], dtype=np.float32)
            st.session_state["live_label"] = f"Real Test Attack #{idx}"
            st.session_state["live_true"] = 1
        else:
            ben_idx = np.where(y_test[:] == 0)[0]
            idx = int(rng.choice(ben_idx))
            st.session_state["live_vec"] = np.array(X_test[idx], dtype=np.float32)
            st.session_state["live_label"] = f"Real Test Benign #{idx}"
            st.session_state["live_true"] = 0

    if "live_vec" in st.session_state:
        vec = st.session_state["live_vec"].copy()
        st.markdown(f"**Loaded:** `{st.session_state['live_label']}` | **Ground Truth:** `{'ATTACK (1)' if st.session_state['live_true']==1 else 'BENIGN (0)'}`")

        st.markdown("**Optional Live Perturbation (Scaled Features)**")
        s1, s2, s3 = st.columns(3)
        vec[0] += s1.slider("Offset Feature 0", -3.0, 3.0, 0.0, 0.1)
        vec[1] += s2.slider("Offset Feature 1", -3.0, 3.0, 0.0, 0.1)
        vec[2] += s3.slider("Offset Feature 2", -3.0, 3.0, 0.0, 0.1)

        c1, c2 = st.columns(2)
        for col, (m_key, m_title) in zip([c1, c2], [("baseline", "Baseline LSTM (Real Only)"), ("hardened", "Hardened LSTM (Real + WGAN-GP)")]):
            with col:
                if m_key in models:
                    prob = infer_single(models[m_key], vec)
                    pred = 1 if prob >= 0.5 else 0
                    label = "ATTACK" if pred == 1 else "BENIGN"
                    ok = (pred == st.session_state["live_true"])
                    status = "CORRECT" if ok else "MISSED / FALSE ALARM"
                    st.metric(m_title, f"{label} ({prob:.3f})", status)
                else:
                    st.info(f"{m_title} checkpoint not found.")

with tab3:
    st.subheader("Real Attacks vs. WGAN-GP Synthetic Attacks Distribution")
    if synth_arr is not None:
        feat_idx = st.selectbox("Select feature index (0–69)", list(range(70)), index=0)
        real_atk_idx = np.where(y_test[:] == 1)[0][:10000]
        real_vals = np.array(X_test[real_atk_idx, feat_idx], dtype=np.float32)
        synth_vals = np.array(synth_arr[:10000, feat_idx], dtype=np.float32)

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.hist(real_vals, bins=50, alpha=0.5, density=True, label="Real Attacks (n=10,000)")
        ax.hist(synth_vals, bins=50, alpha=0.5, density=True, label="WGAN-GP Synthetic Attacks (n=10,000)")
        ax.set_xlabel(f"Scaled Feature {feat_idx}")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
    else:
        st.warning("artifacts/synthetic_attacks_valid.npy not found.")

with tab4:
    st.subheader("Synthetic Validation Report & Raw Sample Audit")
    if val_report:
        st.json(val_report)
    if synth_arr is not None:
        st.markdown("**First 10 Real Test Rows (Features 0–7)**")
        st.dataframe(pd.DataFrame(np.array(X_test[:10, :8])), use_container_width=True)
        st.markdown("**First 10 WGAN-GP Synthetic Attack Rows (Features 0–7)**")
        st.dataframe(pd.DataFrame(np.array(synth_arr[:10, :8])), use_container_width=True)
