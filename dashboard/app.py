import json, os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ART_DIR = "artifacts"

st.set_page_config(page_title="WGAN-GP IDS Robustness", layout="wide")
st.title("WGAN-GP-Based IDS Robustness Evaluation")

metrics_path = os.path.join(ART_DIR, "metrics_summary.json")
val_path = os.path.join(ART_DIR, "synthetic_validation_report.json")

if not os.path.exists(metrics_path):
    st.warning("Run lstm_ids.py, validate_synthetic.py, and evaluate.py first.")
    st.stop()

with open(metrics_path) as f:
    metrics = json.load(f)

real = metrics["real_test"]
syn = metrics.get("synthetic_attacks")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Real Test Recall", f"{real['recall']:.4f}")
c2.metric("Real Test F1", f"{real['f1']:.4f}")
c3.metric("Real Test FPR", f"{real['fpr']:.4f}" if real["fpr"] is not None else "N/A")
c4.metric("Real Test FNR", f"{real['fnr']:.4f}" if real["fnr"] is not None else "N/A")

if syn:
    st.subheader("Synthetic Attack Robustness (Frozen LSTM)")
    s1, s2, s3 = st.columns(3)
    s1.metric("Synthetic Detection Rate (Recall)", f"{syn['recall']:.4f}")
    s2.metric("Synthetic FNR (Missed Rate)", f"{syn['fnr']:.4f}")
    s3.metric("Missed / Total Synthetic", f"{syn['missed_attacks']} / {syn['count']}")

    fig, ax = plt.subplots(figsize=(6, 3))
    labels = ["Real Test Recall", "Synthetic Recall"]
    values = [real["recall"], syn["recall"]]
    ax.bar(labels, values)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Detection Rate")
    st.pyplot(fig)

st.subheader("Real Test Confusion Matrix")
cm = np.array(real["confusion_matrix"])
st.dataframe(pd.DataFrame(cm, index=["Actual Benign", "Actual Attack"], columns=["Pred Benign", "Pred Attack"]))

if os.path.exists(val_path):
    st.subheader("Synthetic Validation Report")
    with open(val_path) as f:
        st.json(json.load(f))
