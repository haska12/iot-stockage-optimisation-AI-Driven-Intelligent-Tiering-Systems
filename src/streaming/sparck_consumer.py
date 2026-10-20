import json
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import redis
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.utils.yaml_func import load_yaml
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
)
from pyspark.sql.window import Window

from src.streaming.dlq_producer import get_dlq_producer

# Logging Setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SparkConsumer")

jars_dir = load_yaml(Path("confige/sparck_config.yaml")).get(
    "jars_dir", "d:/big data/pfe/app-v2/jars"
)
jar_files = ",".join(
    [os.path.join(jars_dir, f) for f in os.listdir(jars_dir) if f.endswith(".jar")]
)
os.environ["PYSPARK_SUBMIT_ARGS"] = f'--jars "{jar_files}" pyspark-shell'


def get_Redis_config(file_path: str = "confige/Redis_config.yaml") -> dict:
    data = {}
    try:
        with open(file_path, "r") as file:
            data = yaml.safe_load(file) or {}
    except FileNotFoundError:
        logger.warning(
            f"Configuration file not found at '{file_path}'. Using default values."
        )
    return data


Redis_config = get_Redis_config(file_path="confige/Redis_config.yaml")
REDIS_HOST = Redis_config.get("REDIS_HOST", "localhost")
REDIS_PORT = Redis_config.get("REDIS_PORT", 6379)
REDIS_DB = Redis_config.get("REDIS_DB", 0)
REDIS_TTL = Redis_config.get("REDIS_TTL", 86400)
SEQUENCE_LENGTH = Redis_config.get("SEQUENCE_LENGTH", 12)


def load_scalers(scaler_path: str = "data/scaler/scalers.json") -> dict:
    path = Path(scaler_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Scaler configuration file not found at '{scaler_path}'"
        )
    with open(path, "r") as f:
        scalers = json.load(f)
    logger.info(f"Loaded feature scalers from {scaler_path}: {scalers}")
    return scalers


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder.appName("IoTStorageWorkloadConsumer")
        .master("local[*]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.blockManager.port", "0")
        .config("spark.driver.port", "0")
        .config("spark.jars", jar_files)
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", "true")
        .getOrCreate()
    )


def get_schema() -> StructType:
    return StructType(
        [
            StructField("timestamp", StringType(), True),
            StructField("volume_id", StringType(), True),
            StructField("vol_id", StringType(), True),
            StructField("volume", StringType(), True),
            StructField("read_IOPS", DoubleType(), True),
            StructField("write_IOPS", DoubleType(), True),
            StructField("disk_usage", DoubleType(), True),
            StructField("read_bytes", DoubleType(), True),
            StructField("write_bytes", DoubleType(), True),
        ]
    )


def get_volume_state(vol_id: str) -> Optional[Dict[str, Any]]:
    """Sub-millisecond read API for RL agent fetching state and sequences."""
    r = redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, decode_responses=True
    )
    state = r.hgetall(f"volume:{vol_id}:state")
    if not state:
        return None

    seq_raw = r.lrange(f"volume:{vol_id}:sequence", 0, SEQUENCE_LENGTH - 1)
    state["sequence"] = [json.loads(s) for s in seq_raw] if seq_raw else []
    return state


def _forward_fill_within_batch(batch_df: DataFrame) -> DataFrame:
    """Forward-fill missing IOPS/disk-usage readings within this micro-batch."""
    window_spec = (
        Window.partitionBy("volume_id")
        .orderBy("parsed_timestamp")
        .rowsBetween(Window.unboundedPreceding, 0)
    )
    for col_name in ("read_IOPS", "write_IOPS", "disk_usage"):
        batch_df = batch_df.withColumn(
            col_name, F.last(F.col(col_name), ignorenulls=True).over(window_spec)
        )
    return batch_df


def make_batch_writer(scalers: dict) -> Callable[[DataFrame, int], None]:
    """Build the foreachBatch sink function with scaling, DLQ routing, and Redis persistence."""
    max_freq = float(scalers.get("max_freq", 819070.0))
    max_recency = float(scalers.get("max_recency", 300.0))
    q33 = float(scalers.get("q33", 117313.0))
    q66 = float(scalers.get("q66", 185615.0))
    anchor_time = scalers.get("anchor_time", "2020-06-08T04:00:00")
    max_size_gb = float(scalers.get("max_size_gb", 1000.0))
    age_norm_window = float(scalers.get("age_norm_window", 10080.0))
    anchor_dt = datetime.fromisoformat(anchor_time)

    zero_pad = {
        "timestamp": "1970-01-01T00:00:00",
        "read_iops": 0.0,
        "write_iops": 0.0,
        "disk_usage": 0.0,
        "total_iops": 0.0,
        "frequency_norm": 0.0,
        "recency_norm": 0.0,
        "size_norm": 0.0,
        "age_norm": 0.0,
        "current_tier_norm": 0.0,
        "mean_iops": 0.0,
        "std_iops": 0.0,
        "rate_of_change": 0.0,
    }

    def write_batch_to_redis_and_dlq(batch_df: DataFrame, batch_id: int):
        logger.info(f"Processing micro-batch ID: {batch_id}")
        filled_df = _forward_fill_within_batch(batch_df)

        r = redis.Redis(
            host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, decode_responses=True
        )
        dlq = get_dlq_producer()
        records = filled_df.orderBy("parsed_timestamp").collect()

        pipe = r.pipeline()
        dlq_count = 0
        last_known_cache = {}
        sequence_cache = {}
        window_cache = {}
        active_cache = {}

        if not records:
            return

        for row_index, row in enumerate(records):
            record_dict = row.asDict()

            vol_id = record_dict.get("volume_id")
            parsed_ts_raw = record_dict.get("parsed_timestamp")
            raw_payload = record_dict.get("raw_payload")

            # DLQ Routing for Malformed/Invalid Records
            if not vol_id or parsed_ts_raw is None:
                reason = "missing_volume_id" if not vol_id else "missing_timestamp"

                dlq_envelope = {
                    "reason": reason,
                    "raw_payload": raw_payload,
                    "parsed_fields": {
                        k: (v.isoformat() if isinstance(v, datetime) else v)
                        for k, v in record_dict.items()
                        if k != "raw_payload"
                    },
                }

                dlq.send(dlq_envelope, reason=reason)
                pipe.incr("dlq:count")
                pipe.hincrby("dlq:count:by_reason", reason, 1)
                dlq_count += 1
                continue

            parsed_ts = parsed_ts_raw.isoformat()

            # Cross-batch last-known-value fallback via Redis
            last_known_key = f"volume:{vol_id}:last_known"
            if vol_id not in last_known_cache:
                last_known_cache[vol_id] = r.hgetall(last_known_key)
            cached_last_known = last_known_cache[vol_id]

            def _resolve(field: str, spark_col: str) -> float:
                val = record_dict.get(spark_col)
                if val is not None:
                    return float(val)
                cached_val = cached_last_known.get(field)
                if cached_val is not None:
                    return float(cached_val)
                return 0.0

            read_iops = _resolve("read_iops", "read_IOPS")
            write_iops = _resolve("write_iops", "write_IOPS")
            disk_usage = _resolve("disk_usage", "disk_usage")
            current_total_iops = read_iops + write_iops
            last_known_cache[vol_id] = {
                "read_iops": str(read_iops),
                "write_iops": str(write_iops),
                "disk_usage": str(disk_usage),
            }

            pipe.hset(
                last_known_key,
                mapping={
                    "read_iops": str(read_iops),
                    "write_iops": str(write_iops),
                    "disk_usage": str(disk_usage),
                },
            )
            pipe.expire(last_known_key, REDIS_TTL)

            # Match the training feature builder: 15-minute rolling IOPS and
            # seconds since this volume's last active event.
            window_key = f"volume:{vol_id}:iops_15m"
            event_ts = parsed_ts_raw.timestamp()
            window_start = event_ts - 900.0
            if vol_id not in window_cache:
                r.zremrangebyscore(window_key, "-inf", window_start)
                prior = r.zrangebyscore(window_key, window_start, event_ts, withscores=True)
                window_cache[vol_id] = [
                    (float(item.split("|", 1)[0]), float(score))
                    for item, score in prior
                ]
            window_cache[vol_id] = [
                (value, score) for value, score in window_cache[vol_id]
                if score > window_start
            ]
            rolling_iops = sum(value for value, _ in window_cache[vol_id])
            member = f"{current_total_iops}|{batch_id}|{row_index}"
            pipe.zadd(window_key, {member: event_ts})
            pipe.expire(window_key, REDIS_TTL)
            rolling_iops += current_total_iops
            window_cache[vol_id].append((current_total_iops, event_ts))
            frequency_norm = rolling_iops / max_freq if max_freq else 0.0

            active_key = f"volume:{vol_id}:last_active_timestamp"
            if vol_id not in active_cache:
                active_cache[vol_id] = r.get(active_key)
            last_active_raw = active_cache[vol_id]
            if current_total_iops > 0.0:
                recency_seconds = 0.0
                if not last_active_raw or parsed_ts_raw >= datetime.fromisoformat(last_active_raw):
                    pipe.set(active_key, parsed_ts, ex=REDIS_TTL)
                    active_cache[vol_id] = parsed_ts
            elif last_active_raw:
                recency_seconds = max(0.0, (parsed_ts_raw - datetime.fromisoformat(last_active_raw)).total_seconds())
            else:
                recency_seconds = 300.0
            recency_seconds = min(recency_seconds, 3600.0)
            recency_norm = recency_seconds / max_recency if max_recency else 0.0
            size_norm = (disk_usage / 1024.0) / max_size_gb if max_size_gb else 0.0
            age_minutes = (parsed_ts_raw - anchor_dt).total_seconds() / 60.0
            age_norm = age_minutes / age_norm_window if age_norm_window else 0.0

            if rolling_iops > q66:
                current_tier_norm = 0.0  # HOT
            elif rolling_iops > q33:
                current_tier_norm = 1.0  # WARM
            else:
                current_tier_norm = 2.0  # COLD

            # Rolling Stats & Sequence Windowing
            key_seq = f"volume:{vol_id}:sequence"
            if vol_id not in sequence_cache:
                history_raw = r.lrange(key_seq, 0, SEQUENCE_LENGTH - 1)
                sequence_cache[vol_id] = [json.loads(item) for item in history_raw]
            history = sequence_cache[vol_id]  # newest first; includes this batch's earlier rows

            past_iops_vals = [
                h.get("total_iops", 0.0)
                for h in history
                if h.get("timestamp") != "1970-01-01T00:00:00"
            ]
            all_iops_vals = past_iops_vals + [current_total_iops]

            n = len(all_iops_vals)
            mean_iops = sum(all_iops_vals) / n if n > 0 else 0.0
            variance = (
                sum((x - mean_iops) ** 2 for x in all_iops_vals) / n if n > 0 else 0.0
            )
            std_iops = math.sqrt(variance)

            prev_iops = past_iops_vals[0] if past_iops_vals else 0.0
            rate_of_change = (
                (current_total_iops - prev_iops) / prev_iops
                if prev_iops > 0.0
                else 0.0
            )

            feature_vector = {
                "timestamp": parsed_ts,
                "read_iops": read_iops,
                "write_iops": write_iops,
                "disk_usage": disk_usage,
                "total_iops": current_total_iops,
                "frequency_norm": frequency_norm,
                "recency_norm": recency_norm,
                "size_norm": size_norm,
                "age_norm": age_norm,
                "current_tier_norm": current_tier_norm,
                "mean_iops": mean_iops,
                "std_iops": std_iops,
                "rate_of_change": rate_of_change,
            }

            key_state = f"volume:{vol_id}:state"
            pipe.hset(key_state, mapping={k: str(v) for k, v in feature_vector.items()})
            pipe.expire(key_state, REDIS_TTL)

            if not history:
                for _ in range(SEQUENCE_LENGTH - 1):
                    pipe.rpush(key_seq, json.dumps(zero_pad))

            pipe.lpush(key_seq, json.dumps(feature_vector))
            pipe.ltrim(key_seq, 0, SEQUENCE_LENGTH - 1)
            pipe.expire(key_seq, REDIS_TTL)
            sequence_cache[vol_id] = [feature_vector] + history[: SEQUENCE_LENGTH - 1]

            pipe.hset("health:freshness", vol_id, parsed_ts)

        pipe.execute()

        if dlq_count:
            remaining = dlq.flush()
            logger.warning(
                f"Batch {batch_id}: routed {dlq_count} malformed record(s) to the "
                f"Kafka DLQ topic ('{dlq.topic}'); {remaining} still un-flushed."
            )

    return write_batch_to_redis_and_dlq


def build_streaming_pipeline(
    spark: SparkSession,
    topic: str = "iot-storage-workload",
    bootstrap_servers: str = "localhost:9092",
) -> DataFrame:
    schema = get_schema()

    raw_kafka_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", "5000")
        .option("failOnDataLoss", "false")
        .load()
    )

    clean_df = raw_kafka_df.select(
        F.col("value").cast("string").alias("raw_payload"),
        F.from_json(F.col("value").cast("string"), schema).alias("data"),
    ).select(
        F.col("raw_payload"),
        F.coalesce(
            F.col("data.volume_id"),
            F.col("data.vol_id"),
            F.col("data.volume"),
        ).alias("volume_id"),
        F.to_timestamp(F.col("data.timestamp")).alias("parsed_timestamp"),
        F.col("data.read_IOPS").alias("read_IOPS"),
        F.col("data.write_IOPS").alias("write_IOPS"),
        F.col("data.disk_usage").alias("disk_usage"),
    )

    return clean_df


def run_consumer(
    topic: str = "iot-storage-workload",
    bootstrap_servers: str = "localhost:9092",
    checkpoint_dir: str = "/tmp/spark_checkpoints",
):
    scalers = load_scalers("data/scaler/scalers.json")
    spark = create_spark_session()
    pipeline_df = build_streaming_pipeline(
        spark, topic=topic, bootstrap_servers=bootstrap_servers
    )
    batch_writer = make_batch_writer(scalers)

    query = (
        pipeline_df.writeStream.trigger(processingTime="2 seconds")
        .option("checkpointLocation", checkpoint_dir)
        .foreachBatch(batch_writer)
        .outputMode("append")
        .start()
    )

    query.awaitTermination()
    spark.close()


if __name__ == "__main__":
    run_consumer()
