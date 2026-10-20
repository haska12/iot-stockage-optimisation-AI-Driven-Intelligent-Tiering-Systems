import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, Optional
import sys

import orjson
import pandas as pd
import pyarrow.parquet as pq
import yaml
from confluent_kafka import KafkaError, Producer

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("TencentKafkaProducer")


class TencentDataProducer:
    def __init__(
        self,
        topic: str,
        parquet_file_path: str,
        playback_speed: float = 1.0,
        time_col: str = "timestamp",
        volume_id_col: str = "volume_id",
        volume_id_prefix: str = "",
        batch_size: int = 5000,
        max_buffer_records: int = 100000,
        kafka_config_file_path: str = "confige/kafka_config.yaml",
        background_delivery_reports_fr: int = 1000,
        max_records: int = 1000,
    ):
        self.topic = topic
        self.parquet_file_path = parquet_file_path
        self.playback_speed = max(0.1, float(playback_speed))
        self.time_col = time_col
        self.volume_id_col = volume_id_col
        self.volume_id_prefix = str(volume_id_prefix or "")
        self.batch_size = batch_size
        self.max_records = max_records
        self.max_buffer_records = max_buffer_records
        self.kafka_config_file_path = kafka_config_file_path
        self.background_delivery_reports_fr = background_delivery_reports_fr

        self.yaml_to_kafka_mapping = {
            "bootstrap_servers": "bootstrap.servers",
            "acks": "acks",
            "retries": "retries",
            "retry_backoff_ms": "retry.backoff.ms",
            "queue_buffering_max_messages": "queue.buffering.max.messages",
            "linger_ms": "linger.ms",
            "compression_type": "compression.type",
        }

        self.default_producer_config = {
            "bootstrap.servers": "localhost:9092",
            "acks": "all",
            "retries": 5,
            "retry.backoff.ms": 300,
            "queue.buffering.max.messages": max_buffer_records,
            "linger.ms": 10,
            "compression.type": "snappy",
        }

        producer_config = self._get_producer_config(
            file_path=self.kafka_config_file_path,
            max_buffer_records=max_buffer_records,
        )
        self._creatcreate_producer(producer_config)

    def _creatcreate_producer(self, producer_config):
        self.producer = Producer(producer_config)

    def _get_producer_config(
        self, file_path: str = None, max_buffer_records: int = 100
    ) -> dict:
        data = {}
        path_to_open = file_path if file_path else "confige/kafka_config.yaml"

        try:
            with open(path_to_open, "r") as file:
                data = yaml.safe_load(file) or {}
        except FileNotFoundError:
            logger.warning(
                f"Configuration file not found at '{path_to_open}'. Using default values."
            )

        producer_config = {}
        for yaml_key, kafka_key in self.yaml_to_kafka_mapping.items():
            if data.get(yaml_key):
                producer_config[kafka_key] = data[yaml_key]
            else:
                producer_config[
                    kafka_key
                ] = self.default_producer_config[kafka_key]

        return producer_config

    def _delivery_report(self, err: Optional[KafkaError], msg: Any) -> None:
        if err is not None:
            logger.error(f"Failed to deliver message key={msg.key()}: {err}")

    def _read_parquet_chunks(self) -> Generator[list[Dict[str, Any]], None, None]:
        parquet_file = pq.ParquetFile(self.parquet_file_path)
        volume_columns = {self.volume_id_col, "volume_id", "vol_id", "volume"}
        if not volume_columns.intersection(parquet_file.schema.names):
            raise ValueError(
                "Online Parquet has no volume identifier column. Rebuild it from "
                "raw traces with volume_id preserved before starting Kafka."
            )
        total_yielded = 0
        max_limit = getattr(self, "max_records", 0)

        for batch in parquet_file.iter_batches(batch_size=self.batch_size):
            dict_records = batch.to_pylist()
            batch_len = len(dict_records)

            if max_limit > 0:
                remaining_needed = max_limit - total_yielded
                if remaining_needed <= batch_len:
                    yield dict_records[:remaining_needed]
                    break

            total_yielded += batch_len
            yield dict_records

    def _json_default(self, obj):
        if isinstance(obj, (pd.Timestamp, datetime)):
            return obj.isoformat()
        if hasattr(obj, "isoformat"):
            return obj.isoformat()
        if hasattr(obj, "item"):
            return obj.item()
        raise TypeError(f"Type {type(obj)} is not JSON serializable")

    def run(self) -> None:
        logger.info(
            f"Starting ingestion: file={self.parquet_file_path}, speed={self.playback_speed:g}x"
        )

        records_produced = 0
        first_event_time: Optional[float] = None
        start_wall_time = time.time()
        start_shunk_time = time.time()

        try:
            for chunk in self._read_parquet_chunks():
                records = chunk

                for record in records:
                    # Resolve volume ID correctly and inject it directly into record payload
                    vol_val = (
                        record.get(self.volume_id_col)
                        or record.get("vol_id")
                        or record.get("volume")
                        or None
                    )
                    if not vol_val:
                        logger.warning('Skipping record with no volume_id; refusing to merge it into a synthetic volume.')
                        continue

                    source_volume_id = str(vol_val)
                    volume_id = f"{self.volume_id_prefix}{source_volume_id}"
                    record["volume_id"] = volume_id

                    # Pacing logic
                    val_tmp = record[self.time_col]
                    if hasattr(val_tmp, "timestamp"):
                        current_event_time = val_tmp.timestamp()
                    else:
                        current_event_time = float(val_tmp)

                    if first_event_time is None:
                        first_event_time = current_event_time
                        start_wall_time = time.time()

                    dataset_elapsed = current_event_time - first_event_time
                    target_real_elapsed = dataset_elapsed / float(
                        self.playback_speed
                    )
                    actual_real_elapsed = time.time() - start_wall_time

                    time_to_wait = target_real_elapsed - actual_real_elapsed
                    if time_to_wait > 0.001:
                        time.sleep(time_to_wait)

                    # Serialize payload
                    payload = orjson.dumps(
                        record,
                        default=self._json_default,
                        option=orjson.OPT_NAIVE_UTC,
                    )

                    # Backpressure control
                    while len(self.producer) >= self.max_buffer_records:
                        logger.warning(
                            "Buffer full (Backpressure engaged). Pausing ingestion..."
                        )
                        self.producer.poll(0.5)

                    # Publish message
                    while True:
                        try:
                            self.producer.produce(
                                topic=self.topic,
                                key=volume_id.encode("utf-8"),
                                value=payload,
                                callback=self._delivery_report,
                            )
                            break
                        except BufferError:
                            logger.warning(
                                "Local buffer error, executing synchronous poll..."
                            )
                            self.producer.poll(0.1)

                    records_produced += 1

                    if (
                        records_produced % self.background_delivery_reports_fr
                        == 0
                    ):
                        self.producer.poll(0)
                        current_time = time.time()
                        end_shunk_time = current_time
                        elapsed = current_time - start_wall_time
                        elapsed_shunk = end_shunk_time - start_shunk_time
                        if elapsed_shunk <= 0:
                            elapsed_shunk = 1
                        if elapsed <= 0:
                            elapsed = 1
                        avg_speed_from_start = records_produced / elapsed
                        speed_record_per_secnd = (
                            self.background_delivery_reports_fr / elapsed_shunk
                        )
                        logger.info(
                            f"Streamed {records_produced} records..."
                            f" elapsed: {elapsed:.2f}s"
                            f" avg speed: {avg_speed_from_start:.3f} rec/s"
                            f" current speed: {speed_record_per_secnd:.3f} rec/s"
                        )
                        start_shunk_time = end_shunk_time

        except KeyboardInterrupt:
            logger.info("Ingestion interrupted manually by user.")
        except Exception as e:
            logger.critical(
                f"Fatal error during ingestion loop: {e}", exc_info=True
            )
        finally:
            logger.info("Flushing remaining queued events to Kafka...")
            remaining = self.producer.flush(timeout=30)
            elapsed = time.time() - start_wall_time
            speed = records_produced / elapsed if elapsed > 0 else 0
            logger.info(
                f"Completed. Total records: {records_produced}, "
                f"Unflushed remaining: {remaining}, Total elapsed time: {elapsed:.2f}s "
                f"avg speed: {speed:.3f} rec/s"
            )


if __name__ == "__main__":
    CONFIG = {
        "topic": "iot-storage-workload",
        "parquet_file_path": "data/process_data/test_online_raw.parquet",
        "playback_speed": 10,
        "time_col": "timestamp",
        "volume_id_col": "volume_id",
        "background_delivery_reports_fr": 100,
        "max_records": 1000,
    }

    producer = TencentDataProducer(**CONFIG)
    producer.run()
