import json
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ["PATH"]

from pyspark.sql import SparkSession, Window, functions as F

PARQUET_PATH = "data/processed/ledger.parquet"
OUT_PATH = "data/processed/ledger_flagged.parquet"
REPORT_PATH = "reports/rule_results.json"
APPROVAL_LIMIT = 50_000

# flag column -> the fraud type it is meant to catch
RULES = {
    "flag_weekend": "weekend_posting",
    "flag_round_amount": "round_amount",
    "flag_split_invoice": "split_invoice",
}


def add_flags(df):
    near_limit = (F.col("amount") >= 0.9 * APPROVAL_LIMIT) & (
        F.col("amount") < APPROVAL_LIMIT
    )
    same_group = Window.partitionBy("vendor_id", "posting_date", "account_code", "posted_by")
    near_in_group = F.sum(near_limit.cast("int")).over(same_group)

    return (
        df.withColumn("flag_weekend", (F.col("is_weekend") == 1).cast("int"))
        .withColumn(
            "flag_round_amount",
            ((F.col("amount") >= 1000) & (F.col("amount") % 1000 == 0)).cast("int"),
        )
        .withColumn("flag_split_invoice", (near_limit & (near_in_group >= 2)).cast("int"))
    )


def main():
    spark = (
        SparkSession.builder.appName("auditpilot-rules")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    df = add_flags(spark.read.parquet(PARQUET_PATH)).cache()

    results = {}
    print("\n=== RULE SCOREBOARD ===")
    for flag, target in RULES.items():
        row = df.agg(
            F.sum(flag).alias("flagged"),
            F.sum(F.when(F.col("fraud_type") == target, 1).otherwise(0)).alias("target"),
            F.sum(
                F.when((F.col(flag) == 1) & (F.col("fraud_type") == target), 1).otherwise(0)
            ).alias("caught"),
        ).first()
        flagged, n_target, caught = row["flagged"], row["target"], row["caught"]
        precision = caught / flagged if flagged else 0.0
        recall = caught / n_target if n_target else 0.0
        results[flag] = {
            "target": target,
            "flagged": flagged,
            "real_fraud_of_that_type": n_target,
            "caught": caught,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }
        print(
            f"{flag:20s} flagged={flagged:>6,}  caught={caught:>6,} of {n_target:,}"
            f"  precision={precision:.1%}  recall={recall:.1%}"
        )

    # Overall: how much of ALL fraud do the three rules catch together?
    any_flag = (
        F.col("flag_weekend") + F.col("flag_round_amount") + F.col("flag_split_invoice")
    ) > 0
    total_fraud = df.filter("is_fraud = 1").count()
    caught_any = df.filter((F.col("is_fraud") == 1) & any_flag).count()
    print(f"\nAll fraud rows: {total_fraud:,}")
    print(f"Caught by at least one rule: {caught_any:,} ({caught_any / total_fraud:.1%})")
    print("\nFraud rows by type that NO rule caught:")
    df.filter((F.col("is_fraud") == 1) & ~any_flag).groupBy("fraud_type").count().show()

    results["overall"] = {"fraud_rows": total_fraud, "caught_by_any_rule": caught_any}
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    df.write.mode("overwrite").partitionBy("posting_month").parquet(OUT_PATH)
    print(f"Saved {REPORT_PATH} and {OUT_PATH}")
    spark.stop()


if __name__ == "__main__":
    main()