import json
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ["PATH"]

from pyspark.sql import SparkSession, Window, functions as F

PARQUET_PATH = "data/processed/ledger_flagged.parquet"
IDS_OUT_PATH = "data/processed/dup_vendor_ids.parquet"
REPORT_PATH = "reports/duplicate_vendor_results.json"

LEGAL_WORDS = r"\b(pvt|ltd|plc|llp|llc|inc|co|group|and)\b"
SMALL_SHARE = 0.05  # a suspect has under 5% of the biggest vendor's transactions in its cluster


def normalize(name_col):
    lowered = F.lower(name_col)
    no_punct = F.regexp_replace(lowered, r"[^a-z0-9 ]", " ")
    no_legal = F.regexp_replace(no_punct, LEGAL_WORDS, " ")
    return F.trim(F.regexp_replace(no_legal, r"\s+", " "))


def main():
    spark = (
        SparkSession.builder.appName("auditpilot-dup-vendors")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    df = spark.read.parquet(PARQUET_PATH)

    # The vendor master: one row per vendor, plus its normalized name key
    vendors = (
        df.select("vendor_id", "vendor_name")
        .distinct()
        .withColumn("name_key", normalize(F.col("vendor_name")))
    )

    # A cluster = one key shared by 2+ different vendor IDs
    clusters = (
        vendors.groupBy("name_key")
        .agg(
            F.countDistinct("vendor_id").alias("n_vendors"),
            F.sort_array(F.collect_set("vendor_id")).alias("vendor_ids"),
            F.sort_array(F.collect_set("vendor_name")).alias("names"),
        )
        .filter("n_vendors >= 2")
        .cache()
    )

    # Count each vendor's transactions
    vendor_rows = df.groupBy("vendor_id").count().withColumnRenamed("count", "n_rows")

    # Every vendor that sits inside a cluster, with its size
    members = (
        clusters.select("name_key", F.explode("vendor_ids").alias("vendor_id"))
        .join(vendor_rows, "vendor_id")
    )

    # Size of the biggest vendor in each cluster
    with_max = members.withColumn(
        "cluster_max", F.max("n_rows").over(Window.partitionBy("name_key"))
    )

    # Suspect = far smaller than the biggest vendor in its cluster
    flagged_ids = (
        with_max.filter(F.col("n_rows") < SMALL_SHARE * F.col("cluster_max"))
        .select("vendor_id")
        .distinct()
    )
    flagged_ids.write.mode("overwrite").parquet(IDS_OUT_PATH)

    print("\n=== SAMPLE CLUSTERS ===")
    clusters.select("name_key", "vendor_ids", "names").show(8, truncate=False)

    # ---- Scoreboard (labels are used only here, for grading) ----
    n_clusters = clusters.count()
    true_vendors = (
        df.filter("fraud_type = 'duplicate_vendor'").select("vendor_id").distinct()
    )
    n_true = true_vendors.count()
    caught_vendors = true_vendors.join(flagged_ids, "vendor_id").count()

    real_keys = (
        clusters.select("name_key", F.explode("vendor_ids").alias("vendor_id"))
        .join(true_vendors, "vendor_id")
        .select("name_key")
        .distinct()
    )
    n_real_clusters = real_keys.count()
    false_clusters = clusters.join(real_keys, "name_key", "left_anti")

    flagged_rows = df.join(flagged_ids, "vendor_id")
    n_flagged_rows = flagged_rows.count()
    n_dup_rows = df.filter("fraud_type = 'duplicate_vendor'").count()
    caught_rows = flagged_rows.filter("fraud_type = 'duplicate_vendor'").count()

    print("=== SCOREBOARD ===")
    print(f"Suspected duplicate clusters found: {n_clusters}")
    print(f"Clusters containing a planted fake vendor: {n_real_clusters}"
          f" ({n_real_clusters / n_clusters:.1%} of clusters)")
    print(f"Planted fake vendors: {n_true}, found in a cluster: {caught_vendors}"
          f" ({caught_vendors / n_true:.1%})")
    print(f"Duplicate-vendor payment rows caught: {caught_rows:,} of {n_dup_rows:,}"
          f" ({caught_rows / n_dup_rows:.1%})")
    print(f"Rows to review (suspect twins only): {n_flagged_rows:,}")

    print("\n=== CLUSTERS THAT WERE NOT PLANTED (false alarms) ===")
    false_clusters.select("name_key", "names").show(10, truncate=False)

    out = {
        "clusters": n_clusters,
        "clusters_with_planted_fake": n_real_clusters,
        "planted_fake_vendors": n_true,
        "planted_fake_vendors_found": caught_vendors,
        "duplicate_rows_caught": caught_rows,
        "duplicate_rows_total": n_dup_rows,
        "rows_to_review": n_flagged_rows,
    }
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {REPORT_PATH} and {IDS_OUT_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()