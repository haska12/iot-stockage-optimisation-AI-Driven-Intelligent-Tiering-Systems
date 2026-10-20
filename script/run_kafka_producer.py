import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.streaming.kafka_producer import TencentDataProducer

def main()->None:
    parser = argparse.ArgumentParser(
        description="Kafka Producer for Parquet Data Replay"
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="iot-storage-workload",
        help="Kafka topic to publish messages to",
    )
    parser.add_argument(
        "--parquet_file_path",
        type=str,
        default="data/process_data/test_online_raw.parquet",
        help="Data source path for the producer",
    )
    parser.add_argument(
        "--playback_speed",
        type=float,
        default=1.0,
        help="Speed of produce/replay (e.g., 1.0 real-time, 10.0 10x, 25.0 25x,100 100x, 500x)",
    )
    parser.add_argument(
        "--time_col",
        type=str,
        default="timestamp",
        help="Name of the timestamp column in the parquet file",
    )
    parser.add_argument(
    "--volume_id_col",
    type=str,
    default="volume_id", 
    help="Name of the volume ID column in the parquet file",
)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=5000,
        help="Number of records to process per batch",
    )
    parser.add_argument(
        "--max_buffer_records",
        type=int,
        default=100000,
        help="Maximum number of records to hold in the buffer",
    )
    parser.add_argument(
        "--kafka_config_file_path",
        type=str,
        default="confige/kafka_config.yaml",
        help="Path to the Kafka YAML configuration file",
    )
    parser.add_argument(
        "--background_delivery_reports_fr",
        type=int,
        default=100,
        help="Frequency of background delivery reports",
    )
    parser.add_argument(
        "--max_records",
        type=int,
        default=1000,
        help="Maximum total records to produce (0 or negative for unlimited)",
    )

    args = parser.parse_args()

    # Pass all parsed CLI arguments directly to the class
    config = vars(args)
    producer = TencentDataProducer(**config)
    producer.run()


if __name__ == "__main__":
    main()