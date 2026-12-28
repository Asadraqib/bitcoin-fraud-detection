"""Streamlit research demo for illicit Bitcoin transaction detection.

Honest scope: this scores sampled Elliptic dataset transactions.
It is not live Bitcoin monitoring.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Illicit Bitcoin Transaction Demo", layout="centered")
st.title("Illicit Bitcoin Transaction Detection")
st.caption(
    "Research demo on the Elliptic dataset. "
    "Model trained on time steps 1-34 and tested on later time steps 35-49. "
    "This is not live Bitcoin monitoring."
)

bundle = joblib.load(APP_DIR / "model.pkl")
model = bundle["model"]
feature_cols = bundle["feature_cols"]
samples = pd.read_csv(APP_DIR / "sample_transactions.csv")

st.subheader("Model performance on future time steps")
col1, col2, col3 = st.columns(3)
col1.metric("Precision", "99.08%")
col2.metric("Recall", "69.25%")
col3.metric("F1-score", "0.8152")
st.write(
    "At threshold 0.50, Random Forest caught 750 of 1,083 illicit "
    "transactions with only 7 false alarms."
)

st.subheader("Score a sample transaction")
index = st.selectbox(
    "Choose a sample transaction",
    options=list(range(len(samples))),
    format_func=lambda i: (
        f"Transaction {int(samples.iloc[i]['txId'])} "
        f"(time step {int(samples.iloc[i]['time_step'])})"
    ),
)
threshold = st.slider("Risk threshold", 0.05, 0.95, 0.50, 0.05)

row = samples.iloc[[index]]
risk = float(model.predict_proba(row[feature_cols])[:, 1][0])
prediction = "Illicit" if risk >= threshold else "Licit"
true_label = "Illicit" if int(row.iloc[0]["true_label"]) == 1 else "Licit"

st.metric("Risk score", f"{risk:.3f}")
st.progress(risk)
st.write(f"**Prediction at threshold {threshold:.2f}: {prediction}**")

if st.checkbox("Reveal true label (research evaluation only)"):
    st.write(f"**True label:** {true_label}")
    if prediction == true_label:
        st.success("Correct prediction")
    else:
        st.error("Incorrect prediction")

st.info(
    "Feature names in Elliptic are anonymised, so this demo does not "
    "invent real-world meanings for individual features."
)
