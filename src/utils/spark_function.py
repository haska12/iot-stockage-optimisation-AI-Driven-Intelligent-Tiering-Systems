import json
import redis
from pathlib import Path
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from src.utils.live_pipline_data_Schemas import FEATURE_COLS



def get_saved_scalers(scaler_path=Path("./data/process_data/scalers.json"))->dir:
    if scaler_path.exists():
        with open(scaler_path, "r") as f:
            SCALERS = json.load(f)
        return SCALERS
    # Fallback configuration matching derive_features defaults
    SCALERS_default = {
            "max_freq": 10000.0,
            "max_recency": 3600.0,
            "q33": 100.0,
            "q66": 500.0,
            "anchor_time": "2026-01-01T00:00:00",
            "max_size_gb": 1000.0,
            "age_norm_window": 10080.0
    }
    return SCALERS_default
def write_features_to_redis_batch(batch_df, batch_id):
    """
    ForeachBatch sink: Processes micro-batches, updates sliding window histories 
    (T=12), computes features, and writes vectors to Redis.
    """
    if batch_df.isEmpty():
        return

    records = batch_df.collect()
    
    # Redis connection setup
    r = redis.Redis(host="localhost", port=6379, db=0, decode_responses=False)
    pipe = r.pipeline()

    # Aggregate records per volume ID
    volume_updates = {}
    for row in records:
        vol_id = row["volume_id"]
        if vol_id not in volume_updates:
            volume_updates[vol_id] = []
        
        # Build state vector strictly aligned with offline derive_features [frequency_norm, recency_norm, size_norm, age_norm, current_tier_norm]
        feat_vector = [row[c] for c in FEATURE_COLS]
        volume_updates[vol_id].append((row["parsed_timestamp"], feat_vector))

    SEQUENCE_LENGTH = 12
    TTL_SECONDS = 3600  # 1 Hour state retention

    for vol_id, events in volume_updates.items():
        events.sort(key=lambda x: x[0])
        
        history_key = f"buf:vol:{vol_id}"
        state_key = f"feature:vol:{vol_id}"
        meta_key = f"meta:vol:{vol_id}"

        raw_history = r.get(history_key)
        history = json.loads(raw_history.decode("utf-8")) if raw_history else []

        for ts, feat_vec in events:
            history.append(feat_vec)
            if len(history) > SEQUENCE_LENGTH:
                history = history[-SEQUENCE_LENGTH:]

        # Handle Cold-Start Volumes via zero-padding (T=12)
        padded_history = list(history)
        if len(padded_history) < SEQUENCE_LENGTH:
            padding_needed = SEQUENCE_LENGTH - len(padded_history)
            zero_frame = [0.0] * len(FEATURE_COLS)
            padded_history = [zero_frame] * padding_needed + padded_history

        latest_ts = str(events[-1][0])
        payload = {
            "timestamp": latest_ts,
            "sequence_len": len(history),
            "is_warm": len(history) >= SEQUENCE_LENGTH,
            "vector": padded_history  # Matrix Shape: [12, 5]
        }

        # Pipeline execution
        pipe.set(state_key, json.dumps(payload), ex=TTL_SECONDS)
        pipe.set(history_key, json.dumps(history), ex=TTL_SECONDS)
        pipe.set(meta_key, str(datetime.utcnow().timestamp()), ex=TTL_SECONDS)

    pipe.execute()
