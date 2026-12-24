import argparse
import json
import re

import numpy as np
import pandas as pd

FLAGGED_PATH = "data/processed/ledger_flagged.parquet"
SCORED_PATH = "data/processed/ledger_scored.parquet"
BENFORD_MIN_ROWS = 300
APPROVAL_LIMIT = 50_000

TESTS = {
    "flag_weekend": "Posted on a weekend",
    "flag_round_amount": "Exact round-sum amount",
    "flag_split_invoice": "Near-limit payment grouped with similar payments (possible split invoice)",
    "flag_dup_vendor": "Vendor name matches another vendor record (possible duplicate)",
    "flag_benford_vendor": "Vendor's first-digit pattern departs from Benford's Law",
    "flag_iforest": "Statistically unusual combination of features (Isolation Forest)",
}
LEGAL = r"\b(pvt|ltd|plc|llp|llc|inc|co|group|and)\b"


def name_key(name):
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    s = re.sub(LEGAL, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def benford_mad(amounts):
    amounts = amounts[amounts > 0]
    digit = (amounts / 10 ** np.floor(np.log10(amounts))).astype(int).clip(1, 9)
    shares = np.bincount(digit, minlength=10)[1:] / len(digit)
    expected = np.log10(1 + 1 / np.arange(1, 10))
    return float(np.abs(shares - expected).mean())


class Investigator:
    def __init__(self):
        details = pd.read_parquet(
            FLAGGED_PATH,
            columns=["txn_id", "posting_date", "vendor_id", "vendor_name", "invoice_no",
                     "account_code", "account_name", "amount", "posted_by",
                     "flag_weekend", "flag_round_amount", "flag_split_invoice"],
        )
        scored = pd.read_parquet(
            SCORED_PATH,
            columns=["txn_id", "flag_dup_vendor", "flag_benford_vendor",
                     "flag_iforest", "risk_score"],
        )
        df = details.merge(scored, on="txn_id")
        df["posting_date"] = pd.to_datetime(df["posting_date"])

        self.vendors = df[["vendor_id", "vendor_name"]].drop_duplicates("vendor_id").reset_index(drop=True)
        self.vendors["name_key"] = self.vendors["vendor_name"].map(name_key)
        self.vendor_stats = df.groupby("vendor_id")["amount"].agg(
            n_txn="size", median_amount="median", total_amount="sum"
        )
        self.df = df.set_index("txn_id")

    def top_risk(self, n, seed=1):
        top = self.df[self.df["risk_score"] == self.df["risk_score"].max()]
        return top.sample(min(n, len(top)), random_state=seed).index.tolist()

    def investigate(self, txn_id):
        if txn_id not in self.df.index:
            raise KeyError(f"txn_id {txn_id} not found")
        row = self.df.loc[txn_id]
        vendor_id = row["vendor_id"]
        vendor_rows = self.df[self.df["vendor_id"] == vendor_id]

        # Same vendor, account, poster and day (the grouping a split invoice would show)
        same_day = vendor_rows[
            (vendor_rows["posting_date"] == row["posting_date"])
            & (vendor_rows["account_code"] == row["account_code"])
            & (vendor_rows["posted_by"] == row["posted_by"])
        ].drop(index=txn_id)

        # Look-alike vendors: same cleaned name, different vendor ID
        key = name_key(row["vendor_name"])
        twins = self.vendors[(self.vendors["name_key"] == key) & (self.vendors["vendor_id"] != vendor_id)]

        stats = self.vendor_stats.loc[vendor_id]
        n_txn = int(stats["n_txn"])
        median = float(stats["median_amount"])

        split_analysis = None
        if row["flag_split_invoice"] == 1 and len(same_day) > 0:
            group_total = float(row["amount"]) + float(same_day["amount"].sum())
            split_analysis = {
                "approval_limit": APPROVAL_LIMIT,
                "payments_in_group": len(same_day) + 1,
                "group_total": round(group_total, 2),
                "group_total_vs_limit": round(group_total / APPROVAL_LIMIT, 2),
            }

        return {
            "transaction": {
                "txn_id": int(txn_id),
                "date": row["posting_date"].strftime("%Y-%m-%d"),
                "weekday": row["posting_date"].day_name(),
                "vendor_id": vendor_id,
                "vendor_name": row["vendor_name"],
                "invoice_no": row["invoice_no"],
                "account": f'{row["account_code"]} {row["account_name"]}',
                "amount": float(row["amount"]),
                "posted_by": row["posted_by"],
            },
            "risk_score": int(row["risk_score"]),
            "split_analysis": split_analysis,
            "tests_triggered": [text for flag, text in TESTS.items() if row[flag] == 1],
            "vendor_profile": {
                "transactions": n_txn,
                "total_paid": round(float(stats["total_amount"]), 2),
                "median_payment": round(median, 2),
                "this_payment_vs_median": round(float(row["amount"]) / median, 2),
                "benford_mad": round(benford_mad(vendor_rows["amount"].to_numpy()), 4)
                if n_txn >= BENFORD_MIN_ROWS else None,
            },
            "same_day_related_payments": [
                {"txn_id": int(i), "invoice_no": r["invoice_no"], "amount": float(r["amount"])}
                for i, r in same_day.head(10).iterrows()
            ],
            "look_alike_vendors": [
                {"vendor_id": t["vendor_id"], "vendor_name": t["vendor_name"],
                 "transactions": int(self.vendor_stats.loc[t["vendor_id"], "n_txn"])}
                for _, t in twins.iterrows()
            ],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--txn_id", type=int, help="investigate this transaction")
    parser.add_argument("--n", type=int, default=2, help="how many top-risk rows to show")
    args = parser.parse_args()

    inv = Investigator()
    ids = [args.txn_id] if args.txn_id else inv.top_risk(args.n)
    for txn_id in ids:
        print(json.dumps(inv.investigate(txn_id), indent=2))
        print("-" * 60)


if __name__ == "__main__":
    main()