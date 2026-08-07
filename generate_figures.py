"""
Report Figures — Default of Credit Card Clients Dataset

Generates all charts referenced in the report:
  1. images/figures_class_balance.png      -- class distribution (Data Understanding)
  2. images/figures_default_by_pay0.png    -- default rate by payment status (Data Understanding)
  3. images/figures_roc_curves.png         -- model comparison ROC curves (Modeling)
  4. images/figures_rf_confusion.png       -- best model confusion matrix (Modeling)
  5. images/figures_rf_importance.png      -- random forest feature importances (Modeling)
"""

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('images', exist_ok=True)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    roc_curve, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

CLEAN_PATH = 'data/credit_default_clean.csv'
TARGET = 'DEFAULT'
RANDOM_STATE = 67


def load_and_split():
    """Identical feature set, split, and scaling as model_training.py."""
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
    return df, X_train_s, X_test_s, y_train, y_test


def train(X_train, y_train):
    """Same three models and hyperparameters as model_training.py."""
    models = {
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000,
            random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(
            class_weight='balanced', max_depth=6,
            random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(
            class_weight='balanced', n_estimators=200, max_depth=10,
            random_state=RANDOM_STATE, n_jobs=-1),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def fig_class_balance(df):
    plt.figure(figsize=(5.5, 4.5))
    df[TARGET].value_counts().plot(kind='bar', color=['#4878a8', '#c05038'])
    plt.xticks([0, 1], ['No default (77.7%)', 'Default (22.3%)'], rotation=0)
    plt.ylabel('Clients')
    plt.title('Class balance, cleaned dataset (n=29,601)')
    plt.tight_layout()
    plt.savefig('images/figures_class_balance.png', dpi=150)
    plt.close()


def fig_default_by_pay0(df):
    rates = df.groupby('PAY_0_STATUS')[TARGET].mean()
    plt.figure(figsize=(7, 5))
    plt.bar(rates.index.astype(str), rates.values, color='#c05038')
    plt.axhline(df[TARGET].mean(), ls='--', color='gray',
                label=f'Base rate ({df[TARGET].mean():.1%})')
    plt.xlabel('PAY_0_STATUS (months delinquent, 0 = not delinquent)')
    plt.ylabel('Default rate')
    plt.title('Default rate by most recent payment status')
    plt.legend()
    plt.tight_layout()
    plt.savefig('images/figures_default_by_pay0.png', dpi=150)
    plt.close()


def fig_roc_curves(models, X_test, y_test):
    plt.figure(figsize=(7, 5.5))
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random chance')
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('ROC curves, test set (n=5,921)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('images/figures_roc_curves.png', dpi=150)
    plt.close()


def fig_rf_confusion(models, X_test, y_test):
    rf = models['Random Forest']
    cm = confusion_matrix(y_test, rf.predict(X_test))
    disp = ConfusionMatrixDisplay(cm, display_labels=['No default', 'Default'])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title('Random Forest confusion matrix (test set)')
    plt.tight_layout()
    plt.savefig('images/figures_rf_confusion.png', dpi=150)
    plt.close()


def fig_rf_importance(models, feature_names):
    rf = models['Random Forest']
    imp = pd.Series(rf.feature_importances_, index=feature_names)
    imp = imp.sort_values(ascending=False).head(10)
    plt.figure(figsize=(7, 5))
    imp[::-1].plot(kind='barh', color='#4878a8')
    plt.xlabel('Importance')
    plt.title('Random Forest feature importances (top 10)')
    plt.tight_layout()
    plt.savefig('images/figures_rf_importance.png', dpi=150)
    plt.close()


def print_report_tables(df):
    """Sample rows and descriptive statistics used in the report."""
    cols = ['ID', 'LIMIT_BAL', 'AGE', 'PAY_0_STATUS', 'BILL_AMT1',
            'PAY_AMT1', 'UTIL_RATIO', 'DEFAULT']
    print("Sample rows (selected columns):")
    print(df[cols].head(8).to_string(index=False))
    print("\nDescriptive statistics (key numeric features):")
    stats = df[['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'PAY_AMT1', 'UTIL_RATIO']]
    print(stats.describe().round(2).to_string())


if __name__ == '__main__':
    df, X_train, X_test, y_train, y_test = load_and_split()
    models = train(X_train, y_train)

    fig_class_balance(df)
    fig_default_by_pay0(df)
    fig_roc_curves(models, X_test, y_test)
    fig_rf_confusion(models, X_test, y_test)
    fig_rf_importance(models, X_train.columns)
    print("All 5 figures saved.\n")

    print_report_tables(df)
