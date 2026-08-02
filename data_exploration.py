"""
Data Exploration — Default of Credit Card Clients Dataset
Deliverable 1

Source: UCI Machine Learning Repository / Yeh & Lien (2009)
30,000 credit card clients in Taiwan, April-September 2005.
Target: default.payment.next.month (1 = defaulted, 0 = did not)
"""

import pandas as pd

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 150)

DATA_PATH = 'data/credit_default.csv'
TARGET = 'default.payment.next.month'


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def basic_structure(df):
    """Shape, dtypes, nulls, duplicates — sanity check the raw file."""
    print("=" * 60)
    print("BASIC STRUCTURE")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nMissing values (total): {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"\nTarget distribution:\n{df[TARGET].value_counts(normalize=True)}")


def categorical_quality_check(df):
    """Look for undocumented/anomalous codes in categorical columns."""
    print("\n" + "=" * 60)
    print("CATEGORICAL QUALITY CHECK")
    print("=" * 60)

    print("\nEDUCATION value counts (docs define 1-4; 0,5,6 undocumented):")
    print(df['EDUCATION'].value_counts().sort_index())

    print("\nMARRIAGE value counts (docs define 1-3; 0 undocumented):")
    print(df['MARRIAGE'].value_counts().sort_index())

    print("\nSEX value counts:")
    print(df['SEX'].value_counts().sort_index())

    anomalous = df[(df['EDUCATION'].isin([0, 5, 6])) | (df['MARRIAGE'] == 0)]
    print(f"\nRows with anomalous EDUCATION or MARRIAGE codes: "
          f"{len(anomalous)} ({len(anomalous) / len(df) * 100:.2f}% of data)")


def payment_history_quality_check(df):
    """PAY_0..PAY_6 contain undocumented -2/0 codes alongside the
    documented -1 (paid duly) and 1-9 (months delinquent)."""
    print("\n" + "=" * 60)
    print("PAYMENT HISTORY (PAY_0..PAY_6) QUALITY CHECK")
    print("=" * 60)
    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    for col in pay_cols:
        print(f"{col} unique values: {sorted(df[col].unique())}")


def bill_amount_quality_check(df):
    """BILL_AMT columns contain negative values — worth confirming
    these represent overpayment/credit balances, not data errors."""
    print("\n" + "=" * 60)
    print("BILL AMOUNT QUALITY CHECK")
    print("=" * 60)
    bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
    for col in bill_cols:
        neg_count = (df[col] < 0).sum()
        print(f"{col}: {neg_count} negative values, min={df[col].min()}")


def numeric_summary(df):
    print("\n" + "=" * 60)
    print("NUMERIC SUMMARY (AGE, LIMIT_BAL)")
    print("=" * 60)
    print("\nAGE:\n", df['AGE'].describe())
    print("\nLIMIT_BAL:\n", df['LIMIT_BAL'].describe())


def default_rate_by_feature(df):
    """Early signal check: how does default rate vary across key features?"""
    print("\n" + "=" * 60)
    print("DEFAULT RATE BY FEATURE (early signal check)")
    print("=" * 60)

    print("\nBy PAY_0 (most recent repayment status):")
    print(df.groupby('PAY_0')[TARGET].agg(['mean', 'count']))

    print("\nBy EDUCATION:")
    print(df.groupby('EDUCATION')[TARGET].agg(['mean', 'count']))

    print("\nBy MARRIAGE:")
    print(df.groupby('MARRIAGE')[TARGET].agg(['mean', 'count']))

    print("\nBy SEX:")
    print(df.groupby('SEX')[TARGET].agg(['mean', 'count']))


def correlation_check(df):
    print("\n" + "=" * 60)
    print("CORRELATION WITH TARGET")
    print("=" * 60)
    corrs = df.drop(columns=['ID']).corr()[TARGET].sort_values(ascending=False)
    print(corrs)


def utilization_ratio_check(df):
    """Engineered feature candidate: bill amount relative to credit limit."""
    print("\n" + "=" * 60)
    print("UTILIZATION RATIO (BILL_AMT1 / LIMIT_BAL) vs DEFAULT")
    print("=" * 60)
    df = df.copy()
    df['util_ratio'] = df['BILL_AMT1'] / df['LIMIT_BAL']
    df['util_q'] = pd.qcut(df['util_ratio'], 4, duplicates='drop')
    print(df.groupby('util_q')[TARGET].agg(['mean', 'count']))


if __name__ == '__main__':
    df = load_data()
    basic_structure(df)
    categorical_quality_check(df)
    payment_history_quality_check(df)
    bill_amount_quality_check(df)
    numeric_summary(df)
    default_rate_by_feature(df)
    correlation_check(df)
    utilization_ratio_check(df)
