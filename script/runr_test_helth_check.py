import sys
import argparse
from pathlib import Path

# Resolve project root dynamically
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.monitoring.check_pipeline_health import FeatureStoreClient


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Health check and observability CLI tool for Feature Store monitoring"
    )
    parser.add_argument(
        "--redis_host",
        type=str,
        default="localhost",
        help="Redis host address",
    )
    parser.add_argument(
        "--redis_port",
        type=int,
        default=6379,
        help="Redis port number",
    )
    parser.add_argument(
        "--volume_ids",
        type=str,
        nargs="+",
        default=["vol-001", "vol-002"],  
        help="List of volume IDs to assess for freshness and state vectors",
    )

    args = parser.parse_args()

    client = FeatureStoreClient(host=args.redis_host, port=args.redis_port, db=0)

    for vol_id in args.volume_ids:
        print(f"\n--- Assessing Volume: {vol_id} ---")

        # 1. Fetch Windowed Sequence Vector (T=12) with Cold-Start Padding
        sequence_state = client.get_lstm_sequence(volume_id=vol_id, target_len=12)
        print(f"Sequence Matrix Shape: [{len(sequence_state)}, {len(sequence_state[0])}]")
        print(f"Latest Feature Snapshot: {sequence_state[-1]}")

        # 2. Pipeline Freshness Check
        health_report = client.check_volume_freshness(volume_id=vol_id, max_staleness_seconds=300)
        print(f"Status: {health_report['status']}")
        print(f"Is Fresh: {health_report['is_fresh']}")
        print(f"Staleness: {health_report['staleness_seconds']} seconds")


if __name__ == "__main__":
    main()