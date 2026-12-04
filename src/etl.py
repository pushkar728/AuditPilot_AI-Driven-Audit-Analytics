import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ["PATH"]

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    DoubleType, IntegerType, LongType, StringType, StructField, StructType,
)

RAW_PATH = "data/raw/ledger_labeled.csv"
OUT_PATH = "data/processed/ledger.parquet"

SCHEMA = StructType([
    StructField("txn_id", LongType()),
    StructField("posting_date", StringType()),
    StructField("vendor_id", StringType()),
    StructField("vendor_name", StringType()),
    StructField("invoice_no", StringType()),
    StructField("account_code", StringType()),
    StructField("account_name", StringType()),
    StructField("amount", DoubleType()),
    StructField("posted_by", StringType()),
    StructField("is_fraud", IntegerType()),
    StructField("fraud_type", StringType()),
])


def main():
    spark = (
        SparkSession.builder.appName("auditpilot-etl")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    # Extract: read the CSV using our schema
    df = spark.read.csv(RAW_PATH, header=True, schema=SCHEMA)

    # Transform: real date type + helper columns
    df = (
        df.withColumn("posting_date", F.to_date("posting_date"))
        .withColumn("posting_month", F.date_format("posting_date", "yyyy-MM"))
        .withColumn("is_weekend", F.dayofweek("posting_date").isin(1, 7).cast("int"))
    )

    # Load: write Parquet, one folder per month
    df.write.mode("overwrite").partitionBy("posting_month").parquet(OUT_PATH)

    # Verify by reading it back
    check = spark.read.parquet(OUT_PATH)
    print(f"Rows in Parquet: {check.count():,}")
    check.printSchema()
    check.groupBy("fraud_type").count().show()

    spark.stop()


if __name__ == "__main__":
    main()