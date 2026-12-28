"""Streamlit research demo for illicit Bitcoin transaction detection.

Honest scope: this scores sampled Elliptic dataset transactions.
It is not live Bitcoin monitoring.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Illicit Bitcoin Transaction Demo", layout="centered")
st.title("Illicit Bitcoin Transaction Detection")
st.caption(
    "Research demo on the Elliptic dataset. "
    "Model trained on time steps 1-34 and tested on later time steps 35-49. "
    "This is not live Bitcoin monitoring."
)


@st.cache_resource
def load_assets():
    bundle = joblib.load(APP_DIR / "model.pkl")
    samples = pd.read_csv(APP_DIR / "sample_transactions.csv")
    explainer = shap.TreeExplainer(bundle["model"])
    return bundle, samples, explainer


bundle, samples, explainer = load_assets()
model = bundle["model"]
feature_cols = bundle["feature_cols"]

st.subheader("Model performance on future time steps")
col1, col2, col3 = st.columns(3)
col1.metric("Precision", "99.08%")
col2.metric("Recall", "69.25%")
col3.metric("F1-score", "0.8152")
st.write(
    "At threshold 0.50, Random Forest caught 750 of 1,083 illicit "
    "transactions with only 7 false alarms. Overall performance hides a "
    "collapse after time step 42, analysed in the project notebooks."
)


st.subheader("Performance drift by time step")
st.write("Random Forest recall collapses after time step 42. Overall recall hides this failure.")
drift = pd.DataFrame({
    "Time step": list(range(35, 50)),
    "Illicit": [182,33,40,111,81,112,116,239,24,24,5,2,22,36,56],
    "Caught": [175,26,24,97,73,68,101,183,0,1,0,1,0,0,1],
    "False alarms": [1,0,0,0,0,0,0,0,0,4,0,1,0,0,0],
    "Recall": [.9615,.7879,.6000,.8739,.9012,.6071,.8707,.7657,0,.0417,0,.5000,0,0,.0179],
})
st.line_chart(drift.set_index("Time step")["Recall"])
periods = pd.DataFrame([
    {"Period":"35-42","Illicit":914,"Caught":747,"False alarms":1,"Precision":.9987,"Recall":.8173},
    {"Period":"43-49","Illicit":169,"Caught":3,"False alarms":6,"Precision":.3333,"Recall":.0178},
])
st.dataframe(periods, use_container_width=True, hide_index=True)
st.warning("Steps 45 and 46 contain only 5 and 2 illicit transactions, so their individual recall values are noisy. The period totals are more reliable.")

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

st.subheader("Why did the model give this score?")
st.write(
    "Positive SHAP values push toward illicit. Negative SHAP values push "
    "toward licit. Larger absolute values have stronger influence."
)

values = explainer.shap_values(row[feature_cols])
if isinstance(values, list):
    shap_row = np.asarray(values[1])[0]
elif isinstance(values, np.ndarray) and values.ndim == 3:
    shap_row = values[0, :, 1]
else:
    shap_row = np.asarray(values)[0]

order = np.argsort(-np.abs(shap_row))[:8]
reasons = pd.DataFrame(
    {
        "Feature": [feature_cols[j] for j in order],
        "Type": ["local" if j < 93 else "aggregated" for j in order],
        "Feature value": [float(row.iloc[0][feature_cols[j]]) for j in order],
        "SHAP value": [float(shap_row[j]) for j in order],
        "Direction": [
            "toward illicit" if shap_row[j] > 0 else "toward licit"
            for j in order
        ],
    }
)

st.dataframe(
    reasons.style.format(
        {"Feature value": "{:.4f}", "SHAP value": "{:+.4f}"}
    ),
    use_container_width=True,
    hide_index=True,
)
st.bar_chart(reasons.set_index("Feature")["SHAP value"])


st.subheader("Transaction neighbourhood")
st.write("Arrows show Bitcoin flow direction. Gold is the selected transaction; red is illicit, green is licit, and grey is unknown.")
edges = pd.read_csv(APP_DIR / "neighbourhood_edges.csv")
nodes = pd.read_csv(APP_DIR / "neighbourhood_nodes.csv")
selected_id = int(row.iloc[0]["txId"])
local_edges = edges[(edges["source"] == selected_id) | (edges["target"] == selected_id)].head(30)
node_lookup = nodes.set_index("txId")["label"].to_dict()
colours = {"Illicit": "#e45756", "Licit": "#54a24b", "Unknown": "#9d9d9d"}
dot = ["digraph {", "rankdir=LR;", "node [shape=circle, style=filled, fontsize=9];"]
visible_ids = set(local_edges["source"]) | set(local_edges["target"]) | {selected_id}
for node_id in visible_ids:
    label = node_lookup.get(node_id, "Unknown")
    colour = "#f2c14e" if node_id == selected_id else colours.get(label, "#9d9d9d")
    dot.append(f'"{int(node_id)}" [label="{int(node_id)}\\n{label}", fillcolor="{colour}"];')
for _, edge in local_edges.iterrows():
    dot.append(f'"{int(edge["source"])}" -> "{int(edge["target"])}";')
dot.append("}")
st.graphviz_chart("\n".join(dot))
st.caption(f"Showing {len(local_edges)} direct edges for the selected transaction. Neighbour labels are dataset labels, not model predictions.")

st.info(
    "Feature names in Elliptic are anonymised, so this demo does not "
    "invent real-world meanings for individual features. SHAP explains "
    "the model's behaviour, not the true cause of illicit activity."
)
