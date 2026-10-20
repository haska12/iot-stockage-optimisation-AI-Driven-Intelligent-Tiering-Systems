import sys
import argparse
from pathlib import Path

# Resolve project root dynamically
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

# Import main execution function from your consumer implementation file
from src.streaming.sparck_consumer import run_consumer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CLI Runner for PySpark Kafka Consumer & Redis Feature Engineering Pipeline"
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="iot-storage-workload",
        help="Kafka topic to consume raw workload events from",
    )
    parser.add_argument(
        "--bootstrap_servers",
        type=str,
        default="localhost:9092",
        help="Kafka broker address(es)",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="/tmp/spark_checkpoints",
        help="Path for Spark streaming checkpointing",
    )

    args = parser.parse_args()

    print(f"Starting Consumer Pipeline listening to topic: '{args.topic}'...")

    run_consumer(
        topic=args.topic,
        bootstrap_servers=args.bootstrap_servers,
        checkpoint_dir=args.checkpoint_dir,
    )


if __name__ == "__main__":
    main()