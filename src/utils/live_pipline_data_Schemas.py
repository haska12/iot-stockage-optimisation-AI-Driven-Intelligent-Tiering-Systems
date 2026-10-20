from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType
)


WORKLOAD_SCHEMA = StructType([
    StructField("timestamp", StringType(), True),
    StructField("volume_id", StringType(), True),
    StructField("read_IOPS", DoubleType(), True),
    StructField("write_IOPS", DoubleType(), True),
    StructField("disk_usage", DoubleType(), True),
    StructField("read_bytes", DoubleType(), True),
    StructField("write_bytes", DoubleType(), True),
])

FEATURE_COLS = ["frequency_norm", "recency_norm", "size_norm", "age_norm", "current_tier_norm"]