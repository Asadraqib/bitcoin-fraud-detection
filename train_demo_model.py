"""Train the demo Random Forest and create sample transactions.

Run from the project root:
    python train_demo_model.py

Expected folders:
    data/elliptic_txs_features.csv
    data/elliptic_txs_classes.csv
    app/  (created files go here)
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
APP = ROOT / "app"
APP.mkdir(exist_ok=True)

print("Loading Elliptic data...")
features = pd.read_csv(DATA / "elliptic_txs_features.csv", header=None)
features = features.rename(columns={0: "txId", 1: "time_step"})
classes = pd.read_csv(DATA / "elliptic_txs_classes.csv")
classes["class"] = classes["class"].astype(str)

df = features.merge(classes, on="txId", how="left")
labelled = df[df["class"] != "unknown"].copy()
labelled["y"] = (labelled["class"] == "1").astype(int)

feature_cols = [c for c in labelled.columns if c not in ["txId", "time_step", "class", "y"]]
feature_cols = [str(c) for c in feature_cols]
labelled.columns = [str(c) for c in labelled.columns]

train = labelled[labelled["time_step"] <= 34]
test = labelled[labelled["time_step"] > 34]

print(f"Train rows: {len(train)} | illicit: {int(train['y'].sum())}")
print(f"Test rows: {len(test)} | illicit: {int(test['y'].sum())}")
print("Training Random Forest (300 trees)...")

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42,
)
model.fit(train[feature_cols], train["y"])

joblib.dump({"model": model, "feature_cols": feature_cols}, APP / "model.pkl")
print("Saved app/model.pkl")

# Balanced sample for the demo: 100 illicit + 100 licit future transactions.
sample = pd.concat(
    [
        test[test["y"] == 1].sample(n=100, random_state=42),
        test[test["y"] == 0].sample(n=100, random_state=42),
    ]
).sample(frac=1, random_state=42)

sample_out = sample[["txId", "time_step", "y"] + feature_cols].rename(
    columns={"y": "true_label"}
)
sample_out.to_csv(APP / "sample_transactions.csv", index=False)
print("Saved app/sample_transactions.csv with 200 sample transactions")
print("Done. Next: streamlit run app/app.py")
