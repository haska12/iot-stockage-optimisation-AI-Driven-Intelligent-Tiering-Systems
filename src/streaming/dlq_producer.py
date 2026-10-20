

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from confluent_kafka import KafkaError, Producer

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("KafkaDLQProducer")

DEFAULT_DLQ_TOPIC = "iot-storage-workload-dlq"

# Same YAML -> confluent-kafka config key mapping used by TencentDataProducer,
# kept here too so the DLQ producer can be configured independently of (but
# consistently with) the main producer.
_YAML_TO_KAFKA_MAPPING = {
    "bootstrap_servers": "bootstrap.servers",
    "acks": "acks",
    "retries": "retries",
    "retry_backoff_ms": "retry.backoff.ms",
    "linger_ms": "linger.ms",
    "compression_type": "compression.type",
}

_DEFAULT_PRODUCER_CONFIG = {
    "bootstrap.servers": "localhost:9092",
    "acks": "all",
    "retries": 5,
    "retry.backoff.ms": 300,
    "linger.ms": 10,
    "compression.type": "snappy",
}


def _load_producer_config(kafka_config_file_path: str) -> dict:
    data: dict = {}
    try:
        with open(kafka_config_file_path, "r") as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        logger.warning(
            f"Kafka config file not found at '{kafka_config_file_path}'. "
            "Using default DLQ producer values."
        )

    producer_config = {}
    for yaml_key, kafka_key in _YAML_TO_KAFKA_MAPPING.items():
        producer_config[kafka_key] = data.get(yaml_key, _DEFAULT_PRODUCER_CONFIG[kafka_key])
    return producer_config, data


class KafkaDLQProducer:
    """Thin wrapper around a confluent_kafka.Producer dedicated to the DLQ topic.

    Usage inside a Spark ``foreachBatch`` sink::

        dlq = KafkaDLQProducer()
        dlq.send(record_dict, reason="missing volume_id")
        ...
        dlq.flush()
    """

    def __init__(
        self,
        dlq_topic: Optional[str] = None,
        kafka_config_file_path: str = "confige/kafka_config.yaml",
    ):
        producer_config, raw_cfg = _load_producer_config(kafka_config_file_path)
        self.topic = dlq_topic or raw_cfg.get("dlq_topic", DEFAULT_DLQ_TOPIC)
        self.producer = Producer(producer_config)
        self._sent_since_flush = 0

    def _delivery_report(self, err: Optional[KafkaError], msg: Any) -> None:
        if err is not None:
            logger.error(f"Failed to deliver DLQ record key={msg.key()}: {err}")

    def send(self, record: Dict[str, Any], reason: str, key: Optional[str] = None) -> None:
        """Publish a single malformed/invalid record to the DLQ topic."""
        envelope = {
            "reason": reason,
            "dlq_timestamp": time.time(),
            "original_topic": "iot-storage-workload",
            "record": record,
        }
        payload = json.dumps(envelope, default=str).encode("utf-8")
        record_key = (key or record.get("volume_id") or "unknown").encode("utf-8")

        try:
            self.producer.produce(
                topic=self.topic,
                key=record_key,
                value=payload,
                callback=self._delivery_report,
            )
        except BufferError:
            # Local queue full - block briefly and retry once, matching the
            # backpressure handling used by the main producer.
            logger.warning("DLQ producer local buffer full, polling before retry...")
            self.producer.poll(0.5)
            self.producer.produce(
                topic=self.topic,
                key=record_key,
                value=payload,
                callback=self._delivery_report,
            )

        self._sent_since_flush += 1
        # Cheap periodic poll so delivery callbacks (and thus error logging)
        # actually fire without waiting for a full flush().
        if self._sent_since_flush % 100 == 0:
            self.producer.poll(0)

    def flush(self, timeout: float = 10.0) -> int:
        """Flush pending DLQ messages. Returns the number still un-flushed."""
        remaining = self.producer.flush(timeout=timeout)
        self._sent_since_flush = 0
        return remaining


# ------------------------------------------------------------------
# Lazy, per-process singleton so a new Producer (and its TCP connections)
# isn't created on every micro-batch.
# ------------------------------------------------------------------
_dlq_producer_instance: Optional[KafkaDLQProducer] = None


def get_dlq_producer(
    dlq_topic: Optional[str] = None,
    kafka_config_file_path: str = "confige/kafka_config.yaml",
) -> KafkaDLQProducer:
    global _dlq_producer_instance
    if _dlq_producer_instance is None:
        _dlq_producer_instance = KafkaDLQProducer(
            dlq_topic=dlq_topic, kafka_config_file_path=kafka_config_file_path
        )
    return _dlq_producer_instance
