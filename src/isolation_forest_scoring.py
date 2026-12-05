import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

PARQUET_PATH = "data/processed/ledger_flagged.parquet"
SCORES_PATH = "data/processed/iforest_scores.parquet"
REPORT_PATH = "reports/isolation_forest_results.json"
REVIEW_RATE = 0.03  # we can afford to review the top 3% of rows

FEATURES = [
    "log_amount",
    "day_of_week",
    "is_round",
    "near_limit",
    "first_digit",
    "vendor_txn_count",
    "amount_vs_vendor",
    "same_day_vendor",
]


def build_features(df):
    df["posting_date"] = pd.to_datetime(df["posting_date"])
    df["log_amount"] = np.log10(df["amount"])
    df["day_of_week"] = df["posting_date"].dt.day_of_week
    df["is_round"] = ((df["amount"] >= 1000) & (df["amount"] % 1000 == 0)).astype(int)
    df["near_limit"] = ((df["amount"] >= 45_000) & (df["amount"] < 50_000)).astype(int)
    df["first_digit"] = (
        (df["amount"] / 10 ** np.floor(df["log_amount"])).astype(int).clip(1, 9)
    )
    df["vendor_txn_count"] = df.groupby("vendor_id")["txn_id"].transform("size")
    vendor_median = df.groupby("vendor_id")["amount"].transform("median")
    df["amount_vs_vendor"] = np.log10(df["amount"] / vendor_median)
    df["same_day_vendor"] = df.groupby(["vendor_id", "posting_date"])["txn_id"].transform("size")
    return df


def main():
    cols = [
        "txn_id", "posting_date", "vendor_id", "amount", "is_fraud", "fraud_type",
        "flag_weekend", "flag_round_amount", "flag_split_invoice",
    ]
    df = build_features(pd.read_parquet(PARQUET_PATH, columns=cols))
    print(f"Loaded {len(df):,} rows")

    model = IsolationForest(n_estimators=200, max_samples=256, random_state=42, n_jobs=-1)
    model.fit(df[FEATURES])

    # score_samples: higher = more normal. We flip it so higher = more suspicious.
    df["iso_score"] = -model.score_samples(df[FEATURES])
    cutoff = df["iso_score"].quantile(1 - REVIEW_RATE)
    df["iso_flag"] = (df["iso_score"] >= cutoff).astype(int)

    df[["txn_id", "iso_score", "iso_flag"]].to_parquet(SCORES_PATH, index=False)

    # ---- Scoreboard (labels used only here, for grading) ----
    flagged = int(df["iso_flag"].sum())
    total_fraud = int(df["is_fraud"].sum())
    caught = int(((df["iso_flag"] == 1) & (df["is_fraud"] == 1)).sum())
    print(f"\n=== ISOLATION FOREST (reviewing top {REVIEW_RATE:.0%} = {flagged:,} rows) ===")
    print(f"Real fraud among flagged: {caught:,} of {flagged:,} (precision {caught / flagged:.1%})")
    print(f"Fraud found: {caught:,} of {total_fraud:,} (recall {caught / total_fraud:.1%})")

    rules_any = (
        df["flag_weekend"] + df["flag_round_amount"] + df["flag_split_invoice"]
    ) > 0
    results = {}
    print("\nRecall by fraud type:")
    print(f"{'fraud_type':20s} {'rows':>7s} {'IForest':>9s} {'Rules':>9s}")
    for ftype, part in df[df["is_fraud"] == 1].groupby("fraud_type"):
        iso = part["iso_flag"].mean()
        rul = rules_any[part.index].mean()
        results[ftype] = {"rows": len(part), "iforest_recall": round(iso, 4), "rules_recall": round(rul, 4)}
        print(f"{ftype:20s} {len(part):7,d} {iso:9.1%} {rul:9.1%}")

    missed_by_rules = (df["is_fraud"] == 1) & ~rules_any
    rescued = int((missed_by_rules & (df["iso_flag"] == 1)).sum())
    print(f"\nFraud missed by the rules: {int(missed_by_rules.sum()):,}")
    print(f"...of which Isolation Forest caught: {rescued:,}")

    results["overall"] = {"flagged": flagged, "caught": caught, "total_fraud": total_fraud}
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {REPORT_PATH} and {SCORES_PATH}")


if __name__ == "__main__":
    main()