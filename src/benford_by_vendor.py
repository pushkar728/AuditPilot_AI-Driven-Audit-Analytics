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
REPORT_PATH = "reports/benford_by_vendor.json"
MIN_ROWS = 300
THRESHOLD = 0.015


def main():
    spark = (
        SparkSession.builder.appName("auditpilot-benford-vendor")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    df = spark.read.parquet(PARQUET_PATH)

    # Table of the 9 digits and what Benford expects for each
    digits = spark.createDataFrame(
        [(d, math.log10(1 + 1 / d)) for d in range(1, 10)],
        ["first_digit", "expected"],
    )

    d = (
        df.filter(F.col("amount") > 0)
        .withColumn(
            "first_digit",
            F.floor(F.col("amount") / F.pow(F.lit(10.0), F.floor(F.log10("amount")))).cast("int"),
        )
        .filter(F.col("first_digit").between(1, 9))
    )

    # One row per vendor: how many transactions, and (for scoring only) how many are planted
    per_vendor = d.groupBy("vendor_id").agg(
        F.count("*").alias("n_rows"),
        F.sum(F.when(F.col("fraud_type") == "benford_violation", 1).otherwise(0)).alias(
            "benford_fraud_rows"
        ),
    ).filter(F.col("n_rows") >= MIN_ROWS)

    # How many rows start with each digit, per vendor
    digit_counts = d.groupBy("vendor_id", "first_digit").count()

    # Every vendor x every digit (so a missing digit counts as 0, not as absent)
    grid = (
        per_vendor.crossJoin(digits)
        .join(digit_counts, ["vendor_id", "first_digit"], "left")
        .fillna({"count": 0})
        .withColumn("gap", F.abs(F.col("count") / F.col("n_rows") - F.col("expected")))
    )

    # MAD per vendor = average of the 9 gaps
    result = (
        grid.groupBy("vendor_id", "n_rows", "benford_fraud_rows")
        .agg(F.avg("gap").alias("mad"))
        .orderBy(F.desc("mad"))
        .cache()
    )

    print("\n=== TOP 15 VENDORS BY BENFORD MAD ===")
    result.show(15, truncate=False)

    # Scoreboard: we peek at the labels only now, after the ranking is done
    n_vendors = result.count()
    flagged = result.filter(F.col("mad") > THRESHOLD)
    n_flagged = flagged.count()
    true_vendors = result.filter("benford_fraud_rows > 0").count()
    caught = flagged.filter("benford_fraud_rows > 0").count()

    print("=== SCOREBOARD ===")
    print(f"Vendors tested (>= {MIN_ROWS} rows): {n_vendors}")
    print(f"Vendors with planted Benford fraud: {true_vendors}")
    print(f"Vendors flagged (MAD > {THRESHOLD}): {n_flagged}")
    print(f"Planted vendors among the flagged: {caught} of {true_vendors}")
    print(f"False alarms: {n_flagged - caught}")

    top = [r.asDict() for r in result.limit(20).collect()]
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(top, f, indent=2)
    print(f"\nSaved {REPORT_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()