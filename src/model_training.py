"""
Model Training & Evaluation — Default of Credit Card Clients Dataset
TDSP Deliverable 2: Modeling & Evaluation

Trains and compares three classifiers on the cleaned dataset produced
by data_cleaning.py, evaluated with metrics appropriate for the class
imbalance established during EDA (77.7% no-default / 22.3% default).
Accuracy alone is intentionally NOT the headline metric -- see the
Data Preparation writeup for why.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    precision_recall_curve, f1_score
)

CLEAN_PATH = 'data/credit_default_clean.csv'
TARGET = 'DEFAULT'
RANDOM_STATE = 67


def load_clean(path=CLEAN_PATH):
    return pd.read_csv(path)


def build_feature_set(df):
    """
    Feature selection notes:
    - Drop ID (not predictive, just a row identifier)
    - Drop raw PAY_0..PAY_6 in favor of the collapsed *_STATUS versions
      (justified in Data Preparation: the collapse loses no meaningful
      signal since {-2,-1,0} behave near-identically w.r.t. default rate)
    - Keep both UTIL_RATIO and ZERO_OR_NEG_BILL since EDA showed the
      ratio alone is non-monotonic without the flag to disambiguate
      the two populations it conflates
    """
    drop_cols = ['ID', TARGET, 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    X = df.drop(columns=drop_cols)
    y = df[TARGET]
    return X, y


def split_and_scale(X, y):
    """
    80/20 train/test split, stratified on the target to preserve the
    22.3% default rate in both splits. Features are scaled for
    logistic regression's benefit; tree-based models ignore scaling
    but it doesn't hurt them, so one scaled feature set is used for all
    three models to keep the comparison simple.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    return X_train_scaled, X_test_scaled, y_train, y_test


def train_models(X_train, y_train):
    """
    Three models spanning a complexity range:
    - Logistic regression: interpretable baseline, coefficients map
      directly to feature importance for the report
    - Decision tree: single interpretable non-linear model, useful as
      a stepping stone before the ensemble
    - Random forest: expected best performer, handles non-linear
      interactions (e.g. PAY_0_STATUS x LIMIT_BAL) that logistic
      regression can't capture on its own

    class_weight='balanced' is used on all three to address the 78/22
    imbalance found during EDA, rather than leaving models free to
    just predict the majority class.
    """
    models = {
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE
        ),
        'Decision Tree': DecisionTreeClassifier(
            class_weight='balanced', max_depth=6, random_state=RANDOM_STATE
        ),
        'Random Forest': RandomForestClassifier(
            class_weight='balanced', n_estimators=200, max_depth=10,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models


def evaluate_models(models, X_test, y_test):
    """
    Reports precision/recall/F1 per class (not just accuracy) plus
    ROC-AUC, since the default class (minority, 22.3%) is the one
    that matters most for a lender's risk use case. A missed
    defaulter (false negative) is more costly than a false alarm.
    """
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        print(classification_report(y_test, y_pred, target_names=['No default', 'Default']))

        auc = roc_auc_score(y_test, y_proba)
        f1_default = f1_score(y_test, y_pred, pos_label=1)
        print(f"ROC-AUC: {auc:.4f}")
        print(f"F1 (default class): {f1_default:.4f}")

        cm = confusion_matrix(y_test, y_pred)
        print(f"Confusion matrix:\n{cm}")

        results[name] = {'auc': auc, 'f1_default': f1_default, 'model': model}
    return results


def feature_importance_report(models, feature_names):
    """
    Interpretability check: what is each model actually relying on?
    Useful for the report's discussion of results and for sanity-
    checking against the EDA correlations (PAY_0_STATUS and LIMIT_BAL
    should dominate, matching the correlation analysis in Deliverable 1).
    """
    print(f"\n{'=' * 60}\nFEATURE IMPORTANCE\n{'=' * 60}")

    lr = models['Logistic Regression']
    lr_importance = pd.Series(lr.coef_[0], index=feature_names).sort_values(
        key=abs, ascending=False
    )
    print("\nLogistic Regression coefficients (top 10 by magnitude):")
    print(lr_importance.head(10))

    rf = models['Random Forest']
    rf_importance = pd.Series(rf.feature_importances_, index=feature_names).sort_values(
        ascending=False
    )
    print("\nRandom Forest feature importances (top 10):")
    print(rf_importance.head(10))


def baseline_comparison(y_test):
    """
    Naive baseline: always predict the majority class. Establishes the
    floor every real model must beat. Accuracy looks deceptively good
    (~78%) but F1 on the default class is 0 -- this is the number that
    justifies why accuracy alone was flagged as a weak metric back in
    the Business Understanding section.
    """
    majority_pred = pd.Series(0, index=y_test.index)
    print(f"\n{'=' * 60}\nNAIVE BASELINE (always predict no-default)\n{'=' * 60}")
    print(classification_report(y_test, majority_pred, target_names=['No default', 'Default'], zero_division=0))


if __name__ == '__main__':
    df = load_clean()
    X, y = build_feature_set(df)
    X_train, X_test, y_train, y_test = split_and_scale(X, y)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train default rate: {y_train.mean():.4f}, Test default rate: {y_test.mean():.4f}")

    baseline_comparison(y_test)

    models = train_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test)
    feature_importance_report(models, X_train.columns)

    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    for name, r in results.items():
        print(f"{name}: ROC-AUC={r['auc']:.4f}, F1(default)={r['f1_default']:.4f}")
