import time
import json
import logging
import redis
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FeatureStoreService")

class FeatureStoreClient:
    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        self.pool = redis.ConnectionPool(
            host=host, port=port, db=db, decode_responses=True
        )
        self.redis = redis.Redis(connection_pool=self.pool)

    def get_lstm_sequence(self, volume_id: str, target_len: int = 12) -> List[List[float]]:
        """
        Fetches the sequence vector for DRQN.
        Handles Cold-Start: Zero-pads sequence if steps < target_len (12).
        """
        seq_key = f"volume:{volume_id}:sequence"
        raw_seq = self.redis.lrange(seq_key, 0, target_len - 1)
        
        matrix = []
        # Reverse to ensure chronological order (oldest -> newest)
        for item in reversed(raw_seq):
            data = json.loads(item)
            # Keep serving order identical to FEATURE_COLS and offline tensors.
            features = [
                float(data.get("frequency_norm", 0.0)),
                float(data.get("recency_norm", 0.0)),
                float(data.get("size_norm", 0.0)),
                float(data.get("age_norm", 0.0)),
                float(data.get("current_tier_norm", 0.0)),
            ]
            matrix.append(features)

        # Cold-Start Zero-Padding Phase
        num_features = 5
        if len(matrix) < target_len:
            padding_needed = target_len - len(matrix)
            zero_vector = [0.0] * num_features
            matrix = [zero_vector] * padding_needed + matrix  # Prepend zero vectors

        return matrix  # Guaranteed matrix shape: [12, 5]

    def check_volume_freshness(self, volume_id: str, max_staleness_seconds: int = 300) -> Dict[str, Any]:
        last_ts_str = self.redis.hget("health:freshness", volume_id)

        if not last_ts_str:
            return {
                "status": "CRITICAL",
                "is_fresh": False,
                "staleness_seconds": None,
                "message": "Volume metadata missing."
            }

        cleaned_ts = last_ts_str.replace("Z", "+00:00")
        last_ts = datetime.fromisoformat(cleaned_ts)
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)

        current_time = datetime.now(timezone.utc)
        staleness_seconds = (current_time - last_ts).total_seconds()

        if staleness_seconds > max_staleness_seconds:
            logger.error(f"[STALENESS ALERT] Volume '{volume_id}' is stale! Latency: {staleness_seconds:.2f}s")
            return {
                "status": "STALE",
                "is_fresh": False,
                "staleness_seconds": round(staleness_seconds, 2),
                "message": f"Data delayed by {staleness_seconds:.2f} seconds."
            }

        return {
            "status": "HEALTHY",
            "is_fresh": True,
            "staleness_seconds": round(staleness_seconds, 2),
            "message": "Pipeline feed is active."
        }