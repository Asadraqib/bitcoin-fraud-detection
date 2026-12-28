# Experiment Log

Project: Time-Aware Explainable Detection of Illicit Bitcoin Transactions on the Elliptic Dataset

## Dataset and protocol

- Transactions: 203,769
- Directed edges: 234,355
- Time steps: 49
- Unknown: 157,205
- Licit: 42,019
- Illicit: 4,545
- Labelled transactions used for supervised evaluation: 46,564
- Model features: 165 anonymised features after excluding transaction ID and time step
  - 93 local features
  - 72 aggregated neighbour features
- Main temporal split:
  - Train: time steps 1-34, 29,894 labelled transactions, 3,462 illicit
  - Test: time steps 35-49, 16,670 labelled transactions, 1,083 illicit
- Default threshold: 0.50 unless stated otherwise
- Main metrics: precision, recall, F1-score, PR-AUC
- Unknown-label transactions are excluded from supervised training and evaluation.
- Feature meanings are anonymised and must not be invented.

## Baseline models, test steps 35-49, threshold 0.50

| Model | TP | FP | FN | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 823 | 1719 | 260 | 0.3238 | 0.7599 | 0.4541 | 0.3897 |
| Random Forest | 750 | 7 | 333 | 0.9908 | 0.6925 | 0.8152 | 0.7967 |
| LightGBM | 792 | 101 | 291 | 0.8869 | 0.7313 | 0.8016 | 0.8108 |
| XGBoost | 794 | 126 | 289 | 0.8630 | 0.7331 | 0.7928 | 0.8005 |
| Logistic Regression | 951 | 4243 | 132 | 0.1831 | 0.8781 | 0.3030 | 0.2906 |

Model settings:

- Decision Tree: max_depth=6, class_weight=balanced, random_state=42
- Random Forest: 300 trees, class_weight=balanced_subsample, random_state=42
- LightGBM: 500 trees, learning_rate=0.05, num_leaves=31, class_weight=balanced, random_state=42
- XGBoost: 500 trees, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9, scale_pos_weight set from training class ratio, random_state=42
- Logistic Regression: StandardScaler pipeline, max_iter=1000, class_weight=balanced, random_state=42

## Temporal drift

### Random Forest

| Period | Illicit | TP | FP | FN | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 35-42 | 914 | 747 | 1 | 167 | 0.9987 | 0.8173 | 0.8989 | 0.9192 |
| 43-49 | 169 | 3 | 6 | 166 | 0.3333 | 0.0178 | 0.0337 | 0.0479 |
| 35-49 | 1083 | 750 | 7 | 333 | 0.9908 | 0.6925 | 0.8152 | 0.7967 |

### LightGBM

| Period | Illicit | TP | FP | FN | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 35-42 | 914 | 789 | 46 | 125 | 0.9449 | 0.8632 | 0.9022 | 0.9254 |
| 43-49 | 169 | 3 | 55 | 166 | 0.0517 | 0.0178 | 0.0264 | 0.0534 |
| 35-49 | 1083 | 792 | 101 | 291 | 0.8869 | 0.7313 | 0.8016 | 0.8108 |

### XGBoost

| Period | TP | FP | FN | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 35-42 | 791 | 64 | 123 | 0.9251 | 0.8654 | 0.8943 | 0.9205 |
| 43-49 | 3 | 62 | 166 | 0.0462 | 0.0178 | 0.0256 | 0.0450 |

### Logistic Regression

| Period | TP | FP | FN | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 35-42 | 845 | 2334 | 69 | 0.2658 | 0.9245 | 0.4129 | 0.4223 |
| 43-49 | 106 | 1909 | 63 | 0.0526 | 0.6272 | 0.0971 | 0.0545 |

Interpretation: tree ensembles perform strongly before step 43 and collapse afterward. Logistic Regression catches more post-shift illicit transactions only by producing an unusable number of false alarms; its PR-AUC remains low.

## Feature ablation, Random Forest

| Features | Period | TP | FP | FN | Precision | Recall | F1 | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Local only, 93 | 35-42 | 764 | 37 | 150 | 0.9538 | 0.8359 | 0.8910 | 0.9154 |
| Local only, 93 | 43-49 | 3 | 36 | 166 | 0.0769 | 0.0178 | 0.0288 | 0.0354 |
| Aggregated only, 72 | 35-42 | 466 | 20 | 448 | 0.9588 | 0.5098 | 0.6657 | 0.8064 |
| Aggregated only, 72 | 43-49 | 4 | 31 | 165 | 0.1143 | 0.0237 | 0.0392 | 0.0497 |
| All, 165 | 35-42 | 747 | 1 | 167 | 0.9987 | 0.8173 | 0.8989 | 0.9192 |
| All, 165 | 43-49 | 3 | 6 | 166 | 0.3333 | 0.0178 | 0.0337 | 0.0479 |

Interpretation: local features carry most pre-shift detection power. Aggregated features mainly reduce false alarms before the shift. No feature set prevents post-shift collapse.

## SHAP stability

Random Forest SHAP values were calculated for illicit test transactions in steps 35-42 and 43-49.

- Top-10 feature overlap: 7/10, Jaccard 0.5385
- Top-20 overlap: 16/20, Jaccard 0.6667
- Top-30 overlap: 21/30, Jaccard 0.5385
- Spearman rank correlation: 0.8078
- feature_56 remained rank 1; feature_54 remained rank 2.
- Mean signed SHAP direction flipped for leading features:
  - feature_56: +0.0276 to -0.0330
  - feature_54: +0.0250 to -0.0323
  - feature_48: +0.0192 to -0.0176
  - feature_42: +0.0159 to -0.0167

Interpretation: explanation identity was relatively stable, but explanation direction was not.

## Retraining on post-shift period 43-49

| Strategy | Training steps | Recall at 0.50 | PR-AUC |
|---|---|---:|---:|
| Original | 1-34 | 0.0178 | 0.0479 |
| Expanding | 1-42 | 0.0178 | 0.2050 |
| Recent only | 35-42 | 0.0059 | 0.2150 |
| Walk-forward | Retrain before each step | 0.0118 | 0.5670 |

Walk-forward score distribution on steps 43-49:

- Licit median risk score: 0.0100
- Illicit median risk score: 0.1633
- Licit mean: 0.0239
- Illicit mean: 0.1883

Exploratory threshold sweep on walk-forward scores:

| Threshold | TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 129 | 250 | 40 | 0.3404 | 0.7633 | 0.4708 |
| 0.15 | 96 | 52 | 73 | 0.6486 | 0.5680 | 0.6057 |
| 0.20 | 63 | 19 | 106 | 0.7683 | 0.3728 | 0.5020 |
| 0.50 | 2 | 3 | 167 | 0.4000 | 0.0118 | 0.0230 |

The 0.15 threshold was found using test labels and is exploratory only.

## Honest threshold selection

Static validation:

- Train steps 1-27
- Select threshold on validation steps 28-34
- Selected threshold: 0.24
- Validation precision: 0.9651
- Validation recall: 0.9642
- Validation F1: 0.9647
- Applied after retraining on steps 1-34:
  - Steps 35-42: precision 0.8457, recall 0.8698, F1 0.8576
  - Steps 43-49: precision 0.0207, recall 0.0178, F1 0.0191, FP 142

Adaptive previous-step threshold, steps 44-49:

- TP 104
- FP 105
- FN 41
- Precision 0.4976
- Recall 0.7172
- F1 0.5876
- PR-AUC 0.6218

Caveat: adaptive and walk-forward methods assume previous-step labels are available quickly. Real label delay would reduce performance.

## Case studies

Cases were selected by fixed rules.

| Case | Transaction | Step | Label | Prediction | Risk score |
|---|---:|---:|---|---|---:|
| TP pre, highest score | 70410578 | 35 | Illicit | Illicit | 1.0000 |
| FP pre, only/highest | 54915900 | 35 | Licit | Illicit | 0.5300 |
| FN post, lowest score | 159033526 | 49 | Illicit | Licit | 0.0033 |
| FN post, highest missed | 106342427 | 44 | Illicit | Licit | 0.2167 |
| TP post, highest score | 106001186 | 44 | Illicit | Illicit | 0.7733 |

Post-shift false negatives had leading SHAP features pushing toward licit. For example, feature_55 pushed toward illicit in the pre-shift true positive but toward licit in post-shift false negatives.

## Demo

- Live demo: https://bitcoin-fraud-detection-model.streamlit.app
- Repository: https://github.com/Asadraqib/bitcoin-fraud-detection
- Demo features:
  - Sample transaction scoring
  - Threshold slider
  - Optional true-label reveal for research evaluation
  - SHAP top-feature reasons
  - Drift dashboard
  - Transaction neighbourhood graph
- Honest scope: research demo on Elliptic sample transactions, not live Bitcoin monitoring.

## Main conclusions

1. Overall test metrics hide severe temporal degradation.
2. Tree ensembles perform strongly at steps 35-42 and almost completely fail at steps 43-49.
3. Neighbour features improve pre-shift precision but do not prevent collapse.
4. SHAP-important feature identity is relatively stable, while signed contributions reverse after the shift.
5. Static pre-shift validation thresholding does not rescue post-shift performance.
6. Walk-forward retraining restores ranking quality, but threshold recalibration is also required.
7. Adaptive previous-step thresholding recovers substantial detection after labelled post-shift examples arrive, but recovery is delayed, unstable, and dependent on label availability.

## Limitations

- Elliptic labels are incomplete; 77.15% of transactions are unknown.
- Features are anonymised, limiting semantic interpretation.
- Time steps are coarse snapshots, not exact transaction timestamps.
- There are no edges between time steps in the released graph snapshots.
- Post-shift illicit support is small, especially steps 45 and 46.
- Walk-forward and adaptive methods assume timely labels.
- Results describe this dataset and period; they do not prove identical behaviour on current Bitcoin activity.
