import json
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ["PATH"]

from pyspark.sql import SparkSession, functions as F

PARQUET_PATH = "data/processed/ledger.parquet"
REPORT_PATH = "reports/data_quality_report.json"


def main():
    spark = (
        SparkSession.builder.appName("auditpilot-dq")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    df = spark.read.parquet(PARQUET_PATH)
    total = df.count()

    # 1. Completeness: count nulls in every column, in one pass
    null_counts = df.select(
        [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]
    ).first().asDict()
    total_nulls = sum(v or 0 for v in null_counts.values())

    # 2. Uniqueness: txn_id must be unique
    duplicate_txn_ids = total - df.select("txn_id").distinct().count()

    # 3. Validity: amounts must be positive, dates inside the expected window
    bad_amounts = df.filter(F.col("amount").isNull() | (F.col("amount") <= 0)).count()
    out_of_range_dates = df.filter(
        ~F.col("posting_date").between("2025-01-01", "2026-01-07")
    ).count()

    # 4. Duplicate payments: same vendor + invoice + amount seen more than once
    duplicate_payments = (
        df.groupBy("vendor_id", "invoice_no", "amount")
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    checks = {
        "total_rows": total,
        "null_values_total": total_nulls,
        "duplicate_txn_ids": duplicate_txn_ids,
        "non_positive_amounts": bad_amounts,
        "dates_out_of_range": out_of_range_dates,
        "duplicate_payments": duplicate_payments,
    }
    status = {
        name: ("PASS" if value == 0 else "FAIL")
        for name, value in checks.items()
        if name != "total_rows"
    }

    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump({"checks": checks, "status": status, "nulls_by_column": null_counts}, f, indent=2)

    print("\n=== DATA QUALITY REPORT ===")
    print(f"Total rows: {total:,}")
    for name, result in status.items():
        print(f"{result}  {name}: {checks[name]:,}")
    print(f"\nSaved report to {REPORT_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()