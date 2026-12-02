import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("check").master("local[*]").getOrCreate()

df = spark.createDataFrame(
    [("Vendor A", 1000), ("Vendor B", 2500)],
    ["vendor", "amount"],
)
df.show()
spark.stop()
