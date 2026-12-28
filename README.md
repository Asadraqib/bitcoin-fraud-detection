# Time-Aware Explainable Detection of Illicit Bitcoin Transactions

Research demo and experiments on the Elliptic Bitcoin transaction dataset.

**Live demo:** https://bitcoin-fraud-detection-model.streamlit.app

## Honest scope

- Nodes are Bitcoin transactions, not wallets.
- This is a research demo on sampled Elliptic transactions, not live Bitcoin monitoring.
- Feature names are anonymised; no real-world meanings are invented for individual features.
- Models are trained on earlier time steps and tested on later, unseen time steps.

## Temporal split

- Train: time steps 1-34 (29,894 labelled transactions, 3,462 illicit)
- Test: time steps 35-49 (16,670 labelled transactions, 1,083 illicit)
- Unknown-label transactions are excluded from training and scoring.

## Results at threshold 0.50

| Model | Precision | Recall | F1 | PR-AUC | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.3238 | 0.7599 | 0.4541 | 0.3897 | 823 | 1719 | 260 |
| Random Forest | 0.9908 | 0.6925 | 0.8152 | 0.7967 | 750 | 7 | 333 |
| LightGBM | 0.8869 | 0.7313 | 0.8016 | 0.8108 | 792 | 101 | 291 |

## Run locally

```bash
pip install streamlit joblib scikit-learn pandas
python train_demo_model.py
streamlit run app/app.py
```

The Elliptic dataset is not included in this repository. Download it separately and place the CSV files in `data/`.
