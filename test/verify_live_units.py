import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

try:
    import redis
except ImportError:
    redis = None

try:
    from kafka import KafkaConsumer
except ImportError:
    KafkaConsumer = None


def load_scaler_config(scaler_path: Path) -> dict:
    if not scaler_path.exists():
        print(f"[WARNING] {scaler_path} not found. Defaulting max_size_gb = 1000.0")
        return {"max_size_gb": 1000.0}

    with open(scaler_path, "r") as f:
        scalers = json.load(f)
    print(f"[INFO] Loaded scalers.json: max_size_gb = {scalers.get('max_size_gb', 1000.0)}")
    return scalers


def load_val_size_norm(val_features_path: Path) -> np.ndarray:
    if not val_features_path.exists():
        raise FileNotFoundError(f"Validation file not found at {val_features_path}")

    tensor_data = torch.load(val_features_path, weights_only=True)
    return tensor_data[:, 2].numpy()


def fetch_redis_volume_states(redis_host="localhost", redis_port=6379, redis_db=0) -> pd.DataFrame:
    if redis is None:
        print("[SKIP] 'redis' package not installed.")
        return pd.DataFrame()

    try:
        r = redis.Redis(host=redis_host, port=redis_port, db=redis_db, decode_responses=True)
        keys = r.keys("volume:*")
        
        if not keys:
            print("[INFO] No 'volume:*' keys found in Redis.")
            return pd.DataFrame()

        records = []
        for k in keys:
            try:
                k_type = r.type(k)
                data = None
                if k_type == "hash":
                    data = r.hgetall(k)
                elif k_type == "string":
                    val = r.get(k)
                    try:
                        data = json.loads(val)
                    except Exception:
                        data = {"raw_value": val}

                if isinstance(data, dict):
                    data["key"] = k
                    records.append(data)
            except Exception:
                continue

        df_redis = pd.DataFrame(records)
        print(f"[INFO] Retrieved {len(df_redis)} volume state records from Redis.")
        return df_redis
    except Exception as e:
        print(f"[WARNING] Could not connect to Redis: {e}")
        return pd.DataFrame()


def sample_kafka_disk_usage(
    topic="iot-storage-workload", bootstrap_servers="localhost:9092", max_messages=100, timeout_ms=3000
) -> list:
    if KafkaConsumer is None:
        print("[SKIP] 'kafka-python' package not installed.")
        return []

    sampled_usage = []
    try:
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            auto_offset_reset="earliest",
            enable_auto_commit=False,
            value_deserializer=lambda x: json.loads(x.decode("utf-8")),
            consumer_timeout_ms=timeout_ms,
        )

        print(f"[INFO] Sampling up to {max_messages} messages from Kafka topic '{topic}'...")
        for msg in consumer:
            val = msg.value
            if isinstance(val, dict) and "disk_usage" in val:
                sampled_usage.append(float(val["disk_usage"]))
            if len(sampled_usage) >= max_messages:
                break
        consumer.close()
        print(f"[INFO] Sampled {len(sampled_usage)} raw disk_usage values from Kafka.")
    except Exception as e:
        print(f"[WARNING] Could not sample Kafka topic '{topic}': {e}")

    return sampled_usage


def compute_stats(series: np.ndarray | pd.Series, name: str) -> dict:
    if len(series) == 0:
        return {"Name": name, "Count": 0}

    s = pd.Series(series)
    return {
        "Name": name,
        "Count": len(s),
        "Mean": s.mean(),
        "Std": s.std(),
        "Min": s.min(),
        "25%": s.quantile(0.25),
        "Median": s.median(),
        "75%": s.quantile(0.75),
        "Max": s.max(),
    }


def analyze_units_and_distributions():
    project_root = Path(".")
    scaler_path = project_root / "data" / "scaler" / "scalers.json"
    val_features_path = project_root / "data" / "process_data" / "val_features.pt"

    print("=================== 1. LOADING CONFIG & TRAINING DATA ===================")
    scalers = load_scaler_config(scaler_path)
    max_size_gb = float(scalers.get("max_size_gb", 1000.0))

    val_size_norm = load_val_size_norm(val_features_path)
    val_disk_usage_mb = val_size_norm * max_size_gb * 1024.0

    print("\n=================== 2. SAMPLING LIVE KAFKA & REDIS ===================")
    df_redis = fetch_redis_volume_states()
    kafka_usage_raw = sample_kafka_disk_usage(topic="iot-storage-workload")

    redis_disk_usage = []
    if not df_redis.empty and "disk_usage" in df_redis.columns:
        redis_disk_usage = pd.to_numeric(df_redis["disk_usage"], errors="coerce").dropna().values

    print("\n=================== 3. DESCRIPTIVE STATISTICAL COMPARISON ===================")
    stats_list = [
        compute_stats(val_disk_usage_mb, "Val Set (Reconstructed MB)"),
        compute_stats(val_size_norm, "Val Set (size_norm)"),
    ]

    if len(redis_disk_usage) > 0:
        stats_list.append(compute_stats(redis_disk_usage, "Redis Raw disk_usage"))
        live_redis_norm = (redis_disk_usage / 1024.0) / max_size_gb
        stats_list.append(compute_stats(live_redis_norm, "Redis Implied size_norm"))

    if len(kafka_usage_raw) > 0:
        kafka_arr = np.array(kafka_usage_raw)
        stats_list.append(compute_stats(kafka_arr, "Kafka Raw disk_usage"))
        live_kafka_norm = (kafka_arr / 1024.0) / max_size_gb
        stats_list.append(compute_stats(live_kafka_norm, "Kafka Implied size_norm"))

    stats_df = pd.DataFrame(stats_list).set_index("Name")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    pd.set_option("display.float_format", lambda x: "%.6f" % x)
    print(stats_df)

    print("\n=================== 4. UNIT & DISTRIBUTION DIAGNOSTIC VERDICT ===================")
    HOT_TO_WARM_THRESHOLD = 0.0073
    check_usage = redis_disk_usage if len(redis_disk_usage) > 0 else np.array(kafka_usage_raw)

    if len(check_usage) > 0:
        median_usage = np.median(check_usage)
        implied_norm = (median_usage / 1024.0) / max_size_gb

        print(f"Median Live Raw disk_usage : {median_usage:.2f}")
        print(f"Calculated size_norm       : {implied_norm:.6f}")
        print(f"Cost/SLO Hot-Rule Threshold  : {HOT_TO_WARM_THRESHOLD:.6f}")

        if median_usage > 500.0:
            print("\n[UNIT DIAGNOSIS] Raw disk_usage is in MB (e.g. >500 MB).")
            print("  -> Formula `(disk_usage / 1024) / max_size_gb` correctly converts MB to GB fraction.")
        else:
            print("\n[UNIT DIAGNOSIS] WARNING: Raw disk_usage appears to be in GB already (<= 500).")

        if implied_norm < HOT_TO_WARM_THRESHOLD:
            print(f"\n[SCALE DIAGNOSIS] size_norm ({implied_norm:.6f}) < Hot threshold ({HOT_TO_WARM_THRESHOLD:.6f}).")
            print("  -> The cost/SLO heuristic rule will label this workload as HOT.")
        else:
            print(f"\n[SCALE DIAGNOSIS] size_norm ({implied_norm:.6f}) >= Hot threshold ({HOT_TO_WARM_THRESHOLD:.6f}).")
    else:
        print("[NOTICE] No active messages read from topic 'iot-storage-workload'.")


if __name__ == "__main__":
    analyze_units_and_distributions()

