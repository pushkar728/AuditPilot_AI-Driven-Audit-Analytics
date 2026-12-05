import json
import math
import os

import numpy as np
import pandas as pd

FLAGGED_PATH = "data/processed/ledger_flagged.parquet"
ISO_PATH = "data/processed/iforest_scores.parquet"
DUP_PATH = "data/processed/dup_vendor_ids.parquet"
OUT_PATH = "data/processed/ledger_scored.parquet"
REPORT_PATH = "reports/final_detection_results.json"

BENFORD_MIN_ROWS = 300
BENFORD_THRESHOLD = 0.05  # chosen from the gap we saw in Step 9 (0.018 vs 0.13)


def benford_flagged_vendors(df):
    """Vendors whose first-digit pattern is far from Benford's Law."""
    digit = (df["amount"] / 10 ** np.floor(np.log10(df["amount"]))).astype(int).clip(1, 9)
    counts = pd.crosstab(df["vendor_id"], digit).reindex(columns=range(1, 10), fill_value=0)
    n_rows = counts.sum(axis=1)
    shares = counts.div(n_rows, axis=0)
    expected = pd.Series({d: math.log10(1 + 1 / d) for d in range(1, 10)})
    mad = (shares - expected).abs().mean(axis=1)
    return set(mad[(n_rows >= BENFORD_MIN_ROWS) & (mad > BENFORD_THRESHOLD)].index)


def summarize(name, flag, fraud):
    flagged = int(flag.sum())
    caught = int((flag & fraud).sum())
    total = int(fraud.sum())
    precision = caught / flagged if flagged else 0.0
    recall = caught / total
    print(f"{name:32s} {flagged:>9,d} {caught:>9,d} {precision:>9.1%} {recall:>8.1%}")
    return {"flagged": flagged, "caught": caught,
            "precision": round(precision, 4), "recall": round(recall, 4)}


def main():
    cols = ["txn_id", "vendor_id", "amount", "is_fraud", "fraud_type",
            "flag_weekend", "flag_round_amount", "flag_split_invoice"]
    df = pd.read_parquet(FLAGGED_PATH, columns=cols)
    df = df.merge(pd.read_parquet(ISO_PATH), on="txn_id", how="left")
    dup_ids = set(pd.read_parquet(DUP_PATH)["vendor_id"])

    df["flag_dup_vendor"] = df["vendor_id"].isin(dup_ids).astype(int)
    df["flag_benford_vendor"] = df["vendor_id"].isin(benford_flagged_vendors(df)).astype(int)
    df["flag_iforest"] = df["iso_flag"]

    test_cols = ["flag_weekend", "flag_round_amount", "flag_split_invoice",
                 "flag_dup_vendor", "flag_benford_vendor"]
    df["risk_score"] = df[test_cols + ["flag_iforest"]].sum(axis=1)

    fraud = df["is_fraud"] == 1
    tests = df[test_cols].sum(axis=1) > 0
    with_ml = tests | (df["flag_iforest"] == 1)

    print(f"\n{'Detector':32s} {'flagged':>9s} {'caught':>9s} {'precision':>9s} {'recall':>8s}")
    results = {}
    for col in test_cols + ["flag_iforest"]:
        results[col] = summarize(col, df[col] == 1, fraud)
    print("-" * 70)
    results["five_tests"] = summarize("ALL 5 TESTS (no ML)", tests, fraud)
    results["five_tests_plus_ml"] = summarize("5 TESTS + ISOLATION FOREST", with_ml, fraud)

    print("\nRecall by fraud type (5 tests):")
    for ftype, part in df[fraud].groupby("fraud_type"):
        print(f"  {ftype:20s} {tests.loc[part.index].mean():.1%}")
    print(f"\nFraud rows still missed by the 5 tests: {int((fraud & ~tests).sum()):,}")

    keep = ["txn_id", "vendor_id", "amount", "is_fraud", "fraud_type"] + test_cols + ["flag_iforest", "risk_score"]
    df[keep].to_parquet(OUT_PATH, index=False)

    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {REPORT_PATH} and {OUT_PATH}")


if __name__ == "__main__":
    main()