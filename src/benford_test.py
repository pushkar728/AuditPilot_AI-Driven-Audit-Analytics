import json
import math
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ["PATH"]

from pyspark.sql import SparkSession, functions as F

PARQUET_PATH = "data/processed/ledger.parquet"
REPORT_PATH = "reports/benford_results.json"


def first_digit_table(df):
    """Return [(digit, actual_share, expected_share)] and the row count."""
    d = (
        df.filter(F.col("amount") > 0)
        .withColumn(
            "first_digit",
            F.floor(F.col("amount") / F.pow(F.lit(10.0), F.floor(F.log10("amount")))).cast("int"),
        )
        .filter(F.col("first_digit").between(1, 9))
    )
    counts = {r["first_digit"]: r["count"] for r in d.groupBy("first_digit").count().collect()}
    total = sum(counts.values())

    rows = []
    for digit in range(1, 10):
        actual = counts.get(digit, 0) / total
        expected = math.log10(1 + 1 / digit)
        rows.append((digit, actual, expected))
    return rows, total


def mad(rows):
    return sum(abs(a - e) for _, a, e in rows) / len(rows)


def verdict(value):
    if value < 0.006:
        return "close conformity"
    if value < 0.012:
        return "acceptable"
    if value < 0.015:
        return "marginal"
    return "NON-CONFORMING"


def show(title, rows, total):
    print(f"\n=== {title} ({total:,} rows) ===")
    print("digit  actual   expected  gap")
    for digit, actual, expected in rows:
        print(f"  {digit}    {actual:6.1%}   {expected:6.1%}   {actual - expected:+.1%}")
    value = mad(rows)
    print(f"MAD = {value:.4f} -> {verdict(value)}")
    return value


def main():
    spark = (
        SparkSession.builder.appName("auditpilot-benford")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    df = spark.read.parquet(PARQUET_PATH)

    results = {}
    groups = {
        "All transactions": df,
        "Honest rows only (is_fraud = 0)": df.filter("is_fraud = 0"),
        "Benford-violation rows only": df.filter("fraud_type = 'benford_violation'"),
    }
    for title, part in groups.items():
        rows, total = first_digit_table(part)
        results[title] = {
            "rows": total,
            "mad": show(title, rows, total),
            "digits": [{"digit": d, "actual": a, "expected": e} for d, a, e in rows],
        }

    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {REPORT_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()