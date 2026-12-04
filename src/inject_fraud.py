import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
FRAUD_RATE = 0.005  # 0.5% of rows per pattern
APPROVAL_LIMIT = 50_000  # payments above this need a manager's approval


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

def make_variant(name, choice):
    """Create a near-copy of a vendor name."""
    if choice == 0:
        return name.upper()
    if choice == 1:
        return name + " Pvt Ltd"
    return name + " & Co"


def inject_duplicate_vendors(df, rng, n):
    idx = pick_rows(df, rng, n)

    # One fake variant per real vendor, so the "duplicate vendor" is consistent
    originals = df.loc[idx, ["vendor_id", "vendor_name"]].drop_duplicates("vendor_id")
    choices = rng.integers(0, 3, size=len(originals))
    variant_names = {
        vid: make_variant(name, c)
        for vid, name, c in zip(originals["vendor_id"], originals["vendor_name"], choices)
    }

    df.loc[idx, "vendor_name"] = df.loc[idx, "vendor_id"].map(variant_names)
    df.loc[idx, "vendor_id"] = "D" + df.loc[idx, "vendor_id"].str[1:]
    df.loc[idx, "is_fraud"] = 1
    df.loc[idx, "fraud_type"] = "duplicate_vendor"


def inject_split_invoices(df, rng, n):
    n_groups = n // 3
    groups = pick_rows(df, rng, n_groups * 3).reshape(n_groups, 3)

    shared = ["vendor_id", "vendor_name", "account_code",
              "account_name", "posted_by", "posting_date"]
    first = groups[:, 0]
    for k in (1, 2):
        df.loc[groups[:, k], shared] = df.loc[first, shared].values

    all_idx = groups.ravel()
    # Each piece lands just below the limit (90%-99% of it)
    pieces = rng.uniform(0.90, 0.99, size=len(all_idx)) * APPROVAL_LIMIT
    df.loc[all_idx, "amount"] = np.round(pieces, 2)
    df.loc[all_idx, "is_fraud"] = 1
    df.loc[all_idx, "fraud_type"] = "split_invoice"
    

def inject_benford_violations(df, rng, n):
    # Real fraud is concentrated: pick a few vendors and fabricate amounts there
    clean = df[df["is_fraud"] == 0]
    counts = clean.groupby("vendor_id").size()
    mid_sized = counts[(counts >= 300) & (counts <= 1500)]

    chosen, total = [], 0
    for vendor_id in rng.permutation(mid_sized.index.values):
        chosen.append(vendor_id)
        total += mid_sized[vendor_id]
        if total >= n:
            break

    pool = clean.index[clean["vendor_id"].isin(chosen)]
    idx = rng.choice(pool, size=n, replace=False)

    first_digit = rng.integers(4, 10, size=n)
    fraction = rng.uniform(0, 1, size=n)
    magnitude = rng.integers(2, 5, size=n)

    amounts = (first_digit + fraction) * (10.0 ** magnitude)
    df.loc[idx, "amount"] = np.round(amounts, 2)
    df.loc[idx, "is_fraud"] = 1
    df.loc[idx, "fraud_type"] = "benford_violation"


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
    inject_duplicate_vendors(df, rng, n)
    inject_split_invoices(df, rng, n)
    inject_benford_violations(df, rng, n)

    df.to_csv(args.output, index=False)
    print(f"Saved {len(df):,} rows to {args.output}")
    print(df["fraud_type"].value_counts())

    weekend = pd.to_datetime(df["posting_date"]).dt.day_of_week >= 5
    print(f"\nRows posted on a weekend: {weekend.sum()}")


if __name__ == "__main__":
    main()