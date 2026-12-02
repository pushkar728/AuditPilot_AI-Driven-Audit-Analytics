import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

SEED = 42

ACCOUNTS = {
    "5100": "Office Supplies",
    "5200": "Travel & Lodging",
    "5300": "Professional Fees",
    "5400": "Rent & Utilities",
    "5500": "IT & Software",
    "5600": "Marketing",
    "5700": "Maintenance",
    "5800": "Training",
}


def make_vendors(n_vendors, fake):
    names = set()
    while len(names) < n_vendors:
        names.add(fake.company())
    names = sorted(names)
    ids = [f"V{i:04d}" for i in range(1, n_vendors + 1)]
    return pd.DataFrame({"vendor_id": ids, "vendor_name": names})


def generate_clean_ledger(n_rows, n_vendors=500, seed=SEED):
    rng = np.random.default_rng(seed)
    Faker.seed(seed)
    fake = Faker("en_IN")

    vendors = make_vendors(n_vendors, fake)

    # Some vendors get paid far more often than others
    weights = 1 / np.arange(1, n_vendors + 1) ** 0.8
    weights /= weights.sum()
    vendor_idx = rng.choice(n_vendors, size=n_rows, p=weights)

    weekdays = pd.bdate_range("2025-01-01", "2025-12-31")
    codes = list(ACCOUNTS.keys())
    account_codes = rng.choice(codes, size=n_rows)

    df = pd.DataFrame(
        {
            "txn_id": np.arange(1, n_rows + 1),
            "posting_date": rng.choice(weekdays.values, size=n_rows),
            "vendor_id": vendors["vendor_id"].values[vendor_idx],
            "vendor_name": vendors["vendor_name"].values[vendor_idx],
            "invoice_no": [f"INV-{n}" for n in rng.integers(100000, 999999, n_rows)],
            "account_code": account_codes,
            "account_name": [ACCOUNTS[c] for c in account_codes],
            "amount": np.round(np.clip(rng.lognormal(7.5, 1.4, n_rows), 5, None), 2),
            "posted_by": [f"user{u:02d}" for u in rng.integers(1, 21, n_rows)],
        }
    )
    return df.sort_values("posting_date").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100_000)
    args = parser.parse_args()

    df = generate_clean_ledger(args.rows)
    out = Path("data/raw/ledger_clean.csv")
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")
    print(df.head())


if __name__ == "__main__":
    main()