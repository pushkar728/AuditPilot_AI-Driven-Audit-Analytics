import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
FRAUD_RATE = 0.005  # 0.5% of rows per pattern


def pick_rows(df, rng, n):
    """Pick n rows that have not been tampered with yet."""
    candidates = df.index[df["is_fraud"] == 0]
    return rng.choice(candidates, size=n, replace=False)


def inject_round_amounts(df, rng, n):
    idx = pick_rows(df, rng, n)
    round_values = np.array([1000, 2000, 5000, 10000, 25000, 50000], dtype=float)
    df.loc[idx, "amount"] = rng.choice(round_values, size=n)
    df.loc[idx, "is_fraud"] = 1
    df.loc[idx, "fraud_type"] = "round_amount"


def inject_weekend_postings(df, rng, n):
    idx = pick_rows(df, rng, n)
    dates = pd.to_datetime(df.loc[idx, "posting_date"])
    # Original dates are Mon-Fri (0-4). Push each one forward to Sat or Sun.
    days_to_saturday = 5 - dates.dt.day_of_week
    extra_day = rng.integers(0, 2, size=n)  # 0 = Saturday, 1 = Sunday
    new_dates = dates + pd.to_timedelta(days_to_saturday + extra_day, unit="D")
    df.loc[idx, "posting_date"] = new_dates.dt.strftime("%Y-%m-%d")
    df.loc[idx, "is_fraud"] = 1
    df.loc[idx, "fraud_type"] = "weekend_posting"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/ledger_clean.csv")
    parser.add_argument("--output", default="data/raw/ledger_labeled.csv")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    df = pd.read_csv(args.input)
    df["is_fraud"] = 0
    df["fraud_type"] = "none"

    n = int(len(df) * FRAUD_RATE)
    inject_round_amounts(df, rng, n)
    inject_weekend_postings(df, rng, n)

    df.to_csv(args.output, index=False)
    print(f"Saved {len(df):,} rows to {args.output}")
    print(df["fraud_type"].value_counts())

    weekend = pd.to_datetime(df["posting_date"]).dt.day_of_week >= 5
    print(f"\nRows posted on a weekend: {weekend.sum()}")


if __name__ == "__main__":
    main()