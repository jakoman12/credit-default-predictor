# Credit Card Default Prediction

Predicts whether a credit card client will default on next month's payment.
Built for ACS-5513 (Summer 2026) Solo project.

**Data:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(Yeh & Lien, 2009) — 30,000 clients, Taiwan, April–September 2005.

**Final model:** Random forest with balanced class weights.
Test ROC-AUC 0.772; catches 68% of defaulters at the recommended 0.40
decision threshold.

## Pipeline

Scripts in execution order:

| Script | Purpose |
|---|---|
| `data_exploration.py` | Profiles the raw data; evidence behind every cleaning decision |
| `data_cleaning.py` | Cleaning + feature engineering, writes the cleaned CSV |
| `model_training.py` | Trains and compares logistic regression, decision tree, random forest |
| `generate_figures.py` | Reproduces all report figures and tables |
| `imbalance_experiments.py` | SMOTE and decision-threshold experiments |
| `train_final_model.py` | Trains the final configuration, serializes model + scaler |
| `dashboard.py` | Interactive Gradio dashboard serving the final model |

## Quick start

```bash
pip install pandas scikit-learn matplotlib imbalanced-learn gradio joblib

# put the raw CSV at data/credit_default.csv, then:
python data_cleaning.py        # produces data/credit_default_clean.csv
python train_final_model.py    # produces model_rf.joblib, scaler.joblib
python dashboard.py            # opens at http://127.0.0.1:7860
```

All scripts use fixed random seeds, so results reproduce exactly.

## Dashboard

Enter a client profile, get a default probability and a flag decision.
The decision threshold is an adjustable slider (default 0.40)
