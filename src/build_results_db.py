import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/results.db")
FLAGGED_PATH = "data/processed/ledger_flagged.parquet"
SCORED_PATH = "data/processed/ledger_scored.parquet"
FLAG_COLUMNS = [
    "flag_weekend", "flag_round_amount", "flag_split_invoice",
    "flag_dup_vendor", "flag_benford_vendor", "flag_iforest",
]


def load_flagged_rows():
    details = pd.read_parquet(
        FLAGGED_PATH,
        columns=["txn_id", "posting_date", "vendor_id", "vendor_name", "invoice_no",
                 "account_code", "account_name", "posted_by"],
    )
    scored = pd.read_parquet(
        SCORED_PATH,
        columns=["txn_id", "amount", "is_fraud", "fraud_type"] + FLAG_COLUMNS + ["risk_score"],
    )
    # Keep only rows that at least one detector flagged
    scored = scored[scored[FLAG_COLUMNS].sum(axis=1) > 0]
    df = scored.merge(details, on="txn_id")

    df["posting_date"] = pd.to_datetime(df["posting_date"]).dt.strftime("%Y-%m-%d")
    df = df.rename(columns={"is_fraud": "truth_is_fraud", "fraud_type": "truth_fraud_type"})
    first = ["txn_id", "posting_date", "vendor_id", "vendor_name", "invoice_no",
             "account_code", "account_name", "amount", "posted_by", "risk_score"]
    rest = [c for c in df.columns if c not in first]
    return df[first + rest].sort_values(["risk_score", "amount"], ascending=False)


def main():
    df = load_flagged_rows()
    engine = create_engine(DATABASE_URL)
    print(f"Writing {len(df):,} flagged rows to {engine.url.get_backend_name()}...")

    df.to_sql("flagged_transactions", engine, if_exists="replace", index=False, chunksize=5000)

    with engine.begin() as conn:
        conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS idx_ft_txn ON flagged_transactions (txn_id)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ft_risk ON flagged_transactions (risk_score)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ft_vendor ON flagged_transactions (vendor_id)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ft_date ON flagged_transactions (posting_date)"))
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS working_papers ("
            "txn_id BIGINT PRIMARY KEY, body TEXT NOT NULL, created_at TEXT NOT NULL)"
        ))

    with engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM flagged_transactions")).scalar()
        by_risk = conn.execute(text(
            "SELECT risk_score, COUNT(*) FROM flagged_transactions "
            "GROUP BY risk_score ORDER BY risk_score DESC"
        )).all()
        top = conn.execute(text(
            "SELECT txn_id, posting_date, vendor_name, amount, risk_score "
            "FROM flagged_transactions ORDER BY risk_score DESC, amount DESC LIMIT 5"
        )).all()

    print(f"\nRows in database: {total:,}")
    print("Rows by risk score:")
    for score, n in by_risk:
        print(f"  score {score}: {n:,}")
    print("\nTop 5:")
    for row in top:
        print(f"  {row[0]}  {row[1]}  {row[2]:25s} {row[3]:>10,.2f}  risk={row[4]}")


if __name__ == "__main__":
    main()