"""
Data Cleaning — Default of Credit Card Clients Dataset
Deliverable 1: Data Preparation

Cleaning decisions here are backed by the findings in
data_exploration.py. See report Data Preparation section for the
full justification of each choice
"""

import pandas as pd

RAW_PATH = 'data/credit_default.csv'
CLEAN_PATH = 'data/credit_default_clean.csv'
TARGET = 'default.payment.next.month'


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def drop_anomalous_categorical_rows(df):
    """
    EDUCATION and MARRIAGE contain undocumented codes:
      EDUCATION: docs define 1-4; data contains 0, 5, 6 (399 rows combined
      with MARRIAGE anomalies, 1.33% of data)
      MARRIAGE: docs define 1-3; data contains 0 (54 rows)

    Decision: drop these rows rather than impute or bucket. Justification:
    - Combined they're only 1.33% of the data -- negligible information loss
    - No principled way to map 0/5/6 back to a documented category without
      guessing (unlike PAY_0, there's no behavioral evidence pointing to
      a natural collapse -- EDUCATION=0 has n=14 and a 0% default rate,
      too small to trust as a signal rather than noise)
    - Dropping keeps the target distribution and modeling downstream
      simpler to reason about and defend versus an invented "Other" bucket
      that mixes genuinely different unknown meanings
    """
    before = len(df)
    mask = df['EDUCATION'].isin([0, 5, 6]) | (df['MARRIAGE'] == 0)
    df = df.loc[~mask].copy()
    removed = before - len(df)
    print(f"Dropped {removed} rows with anomalous EDUCATION/MARRIAGE codes "
          f"({removed / before * 100:.2f}% of data). Remaining: {len(df)}")
    return df


def collapse_pay_status_columns(df):
    """
    PAY_0..PAY_6 contain undocumented codes -2 and 0 alongside the
    documented -1 (paid duly) and 1-9 (months delinquent).

    Decision: collapse {-2, -1, 0} into a single value representing
    "not currently delinquent," leaving 1-9 (and above) untouched.

    Justification (empirical, from EDA):
    - Default rate for PAY_0 = -2, -1, 0 is 13.2%, 16.8%, 12.8% respectively
      -- all close together and near the dataset base rate
    - Default rate jumps to 34% at PAY_0=1 and 69% at PAY_0=2 -- a sharp
      discontinuity, not a smooth ordinal progression
    - This tells us the *meaningful* signal is "delinquent vs not," and how
      many months delinquent once that threshold is crossed -- not fine
      distinction between different flavors of "not yet late"

    Provenance note for the report: the official UCI/Yeh & Lien paper only
    documents -1 and 1-9. The -2/0 definitions used to interpret them
    (no consumption / revolving credit use) come from a secondhand Kaggle
    discussion (user 'ezboral', citing the original dataset author) rather
    than the primary source. Our collapse decision is empirically motivated
    off the target relationship rather than relying on that secondhand
    definition, so it holds regardless of whether that provenance is exact.
    """
    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    df = df.copy()
    for col in pay_cols:
        new_col = f'{col}_STATUS'
        df[new_col] = df[col].apply(lambda x: 0 if x <= 0 else x)
    print(f"Collapsed {{-2,-1,0}} into 0 ('not delinquent') across "
          f"{len(pay_cols)} PAY columns; positive values (months "
          f"delinquent) left unchanged.")
    return df


def engineer_utilization_ratio(df):
    """
    Engineered feature: BILL_AMT1 / LIMIT_BAL, i.e. how much of their
    credit limit the client is currently carrying as a balance.

    Note from EDA: this feature is *not* cleanly monotonic with default
    rate. The lowest-utilization quartile actually has a higher default
    rate than the second quartile, because it's a mixed population --
    35% of clients in that quartile have BILL_AMT1 <= 0 (paid off/credit
    balance), and that quartile also has the highest share of currently
    delinquent clients (PAY_0 > 0: 27.8% vs 12.1% in Q2). Utilization
    alone conflates "healthy, low balance" with "erratic/delinquent
    account" clients.

    Decision: keep the raw ratio as a feature, but also add an explicit
    zero_or_negative_bill flag so the model (and report) can separate
    these two populations rather than relying on the ratio alone to do it.
    """
    df = df.copy()
    df['UTIL_RATIO'] = df['BILL_AMT1'] / df['LIMIT_BAL']
    df['ZERO_OR_NEG_BILL'] = (df['BILL_AMT1'] <= 0).astype(int)
    print("Added UTIL_RATIO (BILL_AMT1 / LIMIT_BAL) and "
          "ZERO_OR_NEG_BILL flag.")
    return df


def rename_target(df):
    """Rename the awkward dotted target column name for easier downstream use."""
    df = df.rename(columns={TARGET: 'DEFAULT'})
    return df


def summarize(df):
    print("\n=== Final cleaned dataset ===")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target balance:\n{df['DEFAULT'].value_counts(normalize=True)}")


if __name__ == '__main__':
    df = load_raw()
    df = drop_anomalous_categorical_rows(df)
    df = collapse_pay_status_columns(df)
    df = engineer_utilization_ratio(df)
    df = rename_target(df)
    summarize(df)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"\nSaved cleaned dataset to {CLEAN_PATH}")
