"""
Final Model Training

Trains the production configuration chosen after the imbalance
experiments (imbalance_experiments.py) and serializes everything the
dashboard needs.

Configuration decision:
- Random forest with balanced class weights (Deliverable 2 winner).
  SMOTE was tested and did not improve F1 or AUC, so the simpler
  class-weight approach is retained.
- The decision threshold is NOT baked into the model. The threshold
  sweep showed the operating point is a business tradeoff, so the
  dashboard exposes it as an adjustable input with 0.40 as the
  recommended default for a lender prioritizing recall
"""

import json
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score

CLEAN_PATH = 'data/credit_default_clean.csv'
TARGET = 'DEFAULT'
RANDOM_STATE = 42
RECOMMENDED_THRESHOLD = 0.40


def main():
    df = pd.read_csv(CLEAN_PATH)
    drop_cols = ['ID', TARGET, 'PAY_0', 'PAY_2', 'PAY_3',
                 'PAY_4', 'PAY_5', 'PAY_6']
    X = df.drop(columns=drop_cols)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = RandomForestClassifier(
        class_weight='balanced', n_estimators=200, max_depth=10,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(X_train_s, y_train)

    proba = model.predict_proba(X_test_s)[:, 1]
    auc = roc_auc_score(y_test, proba)
    f1_05 = f1_score(y_test, (proba >= 0.5).astype(int))
    f1_rec = f1_score(y_test, (proba >= RECOMMENDED_THRESHOLD).astype(int))
    print(f"Final model test ROC-AUC: {auc:.4f}")
    print(f"F1 at threshold 0.50: {f1_05:.4f}")
    print(f"F1 at recommended threshold {RECOMMENDED_THRESHOLD}: {f1_rec:.4f}")

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/model_rf.joblib')
    joblib.dump(scaler, 'models/scaler.joblib')
    metadata = {
        'feature_names': list(X.columns),
        'recommended_threshold': RECOMMENDED_THRESHOLD,
        'test_roc_auc': round(auc, 4),
        'trained_on_rows': len(X_train),
    }
    with open('models/model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print("Saved models/model_rf.joblib, models/scaler.joblib, models/model_metadata.json")


if __name__ == '__main__':
    main()
