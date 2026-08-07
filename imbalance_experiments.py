"""
Class Imbalance Experiments

Deliverable 2 feedback: apply one of the proposed
imbalance-handling techniques and reassess the models.

We apply two and compare against the Deliverable 2 configuration:
  A. Baseline: class_weight='balanced', default 0.5 threshold
  B. SMOTE: oversample the minority class in TRAINING data only,
     no class weights, default 0.5 threshold
  C. Threshold tuning: keep the D2 random forest, sweep the decision
     threshold and report the precision/recall tradeoff
"""

import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix
)

CLEAN_PATH = 'data/credit_default_clean.csv'
TARGET = 'DEFAULT'
RANDOM_STATE = 67


def load_and_split():
    df = pd.read_csv(CLEAN_PATH)
    drop_cols = ['ID', TARGET, 'PAY_0', 'PAY_2', 'PAY_3',
                 'PAY_4', 'PAY_5', 'PAY_6']
    X = df.drop(columns=drop_cols)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train),
                             columns=X_train.columns, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test),
                            columns=X_test.columns, index=X_test.index)
    return X_train_s, X_test_s, y_train, y_test


def rf(class_weight=None):
    return RandomForestClassifier(
        class_weight=class_weight, n_estimators=200, max_depth=10,
        random_state=RANDOM_STATE, n_jobs=-1
    )


def report(name, y_test, y_pred, y_proba):
    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
    print(f"ROC-AUC: {auc:.4f}  F1(default): {f1:.4f}  "
          f"Precision: {prec:.4f}  Recall: {rec:.4f}")
    print(f"Confusion matrix:\n{cm}")
    return {'name': name, 'auc': auc, 'f1': f1, 'prec': prec, 'rec': rec}


def experiment_a_baseline(X_train, X_test, y_train, y_test):
    """Deliverable 2 configuration, reproduced as the comparison point."""
    model = rf(class_weight='balanced')
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return report("A. Baseline: balanced class weights, threshold 0.5",
                  y_test, (proba >= 0.5).astype(int), proba), model


def experiment_b_smote(X_train, X_test, y_train, y_test):
    """SMOTE oversampling of the minority class, training data only."""
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"\nSMOTE resampling: training set {len(y_train)} rows "
          f"({y_train.mean():.1%} default) -> {len(y_res)} rows "
          f"({y_res.mean():.1%} default)")
    model = rf(class_weight=None)  # imbalance handled by resampling instead
    model.fit(X_res, y_res)
    proba = model.predict_proba(X_test)[:, 1]
    return report("B. SMOTE oversampling, threshold 0.5",
                  y_test, (proba >= 0.5).astype(int), proba), model


def experiment_c_thresholds(model, X_test, y_test):
    """Sweep decision thresholds on the baseline model. The model and
    its ranking (ROC-AUC) are unchanged; only the cutoff moves."""
    proba = model.predict_proba(X_test)[:, 1]
    print(f"\n{'=' * 60}\nC. Threshold sweep on baseline model\n{'=' * 60}")
    print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} "
          f"{'Flagged':>8}")
    rows = []
    for t in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        pred = (proba >= t).astype(int)
        p = precision_score(y_test, pred)
        r = recall_score(y_test, pred)
        f = f1_score(y_test, pred)
        n = pred.sum()
        rows.append({'threshold': t, 'precision': p, 'recall': r,
                     'f1': f, 'flagged': n})
        print(f"{t:>10.2f} {p:>10.3f} {r:>8.3f} {f:>8.3f} {n:>8}")
    return pd.DataFrame(rows)


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_and_split()

    result_a, model_a = experiment_a_baseline(X_train, X_test, y_train, y_test)
    result_b, model_b = experiment_b_smote(X_train, X_test, y_train, y_test)
    sweep = experiment_c_thresholds(model_a, X_test, y_test)

    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    for r in [result_a, result_b]:
        print(f"{r['name']}: AUC={r['auc']:.4f} F1={r['f1']:.4f} "
              f"P={r['prec']:.3f} R={r['rec']:.3f}")
    sweep.to_csv('data/threshold_sweep.csv', index=False)
    print("\nThreshold sweep saved to data/threshold_sweep.csv")
