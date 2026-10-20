"""
Consumer lag tracking (1.2 - Kafka Topic & Cluster Configuration).

Two complementary ways to observe consumer lag are provided here:

1. ``ConsumerLagTracker`` - a thin CLI wrapper around Kafka's own
   ``kafka-consumer-groups.sh --describe`` tool. This is the simplest,
   zero-extra-infra way to read lag straight from the brokers and is the
   same command an operator would run by hand.
2. ``PrometheusLagExporter`` - polls ``ConsumerLagTracker`` on an interval
   and republishes the numbers as Prometheus gauges (``kafka_consumer_lag``,
   ``kafka_consumer_lag_total``) via ``prometheus_client``, for anyone who
   wants lag scraped instead of read ad hoc.

Both feed a compact summary into Redis (``health:lag:<group_id>``) so
``check_pipeline_health.py`` / the REST serving layer (1.5) can report lag
alongside freshness without requiring a Prometheus stack to be running.
"""

from __future__ import annotations

import logging
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import redis
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ConsumerLagTracker")


@dataclass
class PartitionLag:
    topic: str
    partition: int
    current_offset: Optional[int]
    log_end_offset: Optional[int]
    lag: Optional[int]
    consumer_id: str = "-"
    host: str = "-"
    client_id: str = "-"


def _load_yaml_config(file_path: str) -> dict:
    data: dict = {}
    try:
        with open(file_path, "r") as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        logger.warning(f"Config file not found at '{file_path}'. Using default values.")
    return data


class ConsumerLagTracker:
    """Wraps ``kafka-consumer-groups.sh --describe`` and parses its table output."""

    def __init__(
        self,
        group_id: str,
        bootstrap_servers: str = "localhost:9092",
        kafka_bin_dir: Optional[str] = None,
        script_name: Optional[str] = None,
    ):
        self.group_id = group_id
        self.bootstrap_servers = bootstrap_servers
        self.kafka_bin_dir = kafka_bin_dir
        self.script_name = script_name or (
            "kafka-consumer-groups.bat" if platform.system() == "Windows" else "kafka-consumer-groups.sh"
        )
        self.script_path = self._resolve_script_path()

    def _resolve_script_path(self) -> str:
        if self.kafka_bin_dir:
            candidate = Path(self.kafka_bin_dir) / self.script_name
            if candidate.exists():
                return str(candidate)
        found = shutil.which(self.script_name)
        if found:
            return found
        # Bare name - subprocess will raise a clear FileNotFoundError if
        # Kafka's bin/ directory isn't on PATH.
        return self.script_name

    def _run_describe(self) -> str:
        cmd = [
            self.script_path,
            "--bootstrap-server", self.bootstrap_servers,
            "--describe",
            "--group", self.group_id,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"'{self.script_path}' not found. Pass `kafka_bin_dir` pointing at Kafka's "
                "bin/ directory, or add it to PATH."
            ) from exc

        if result.returncode != 0 and not result.stdout.strip():
            raise RuntimeError(f"kafka-consumer-groups.sh failed: {result.stderr.strip()}")
        return result.stdout

    @staticmethod
    def _parse_describe_output(output: str) -> List[PartitionLag]:
        rows: List[PartitionLag] = []
        lines = [ln for ln in output.splitlines() if ln.strip()]
        if not lines:
            return rows

        header = lines[0].split()
        required = ("TOPIC", "PARTITION", "CURRENT-OFFSET", "LOG-END-OFFSET", "LAG")
        if not all(name in header for name in required):
            logger.warning("Unrecognized kafka-consumer-groups.sh header, skipping parse.")
            return rows
        idx = {name: header.index(name) for name in required}

        def _to_int(v: str) -> Optional[int]:
            return int(v) if v not in ("-", "", None) else None

        for line in lines[1:]:
            parts = line.split()
            if len(parts) <= max(idx.values()):
                continue
            partition_val = _to_int(parts[idx["PARTITION"]])
            rows.append(
                PartitionLag(
                    topic=parts[idx["TOPIC"]],
                    partition=partition_val if partition_val is not None else -1,
                    current_offset=_to_int(parts[idx["CURRENT-OFFSET"]]),
                    log_end_offset=_to_int(parts[idx["LOG-END-OFFSET"]]),
                    lag=_to_int(parts[idx["LAG"]]),
                    consumer_id=parts[header.index("CONSUMER-ID")] if "CONSUMER-ID" in header and len(parts) > header.index("CONSUMER-ID") else "-",
                    host=parts[header.index("HOST")] if "HOST" in header and len(parts) > header.index("HOST") else "-",
                    client_id=parts[header.index("CLIENT-ID")] if "CLIENT-ID" in header and len(parts) > header.index("CLIENT-ID") else "-",
                )
            )
        return rows

    def get_lag(self) -> List[PartitionLag]:
        return self._parse_describe_output(self._run_describe())

    def get_total_lag(self) -> int:
        return sum(p.lag for p in self.get_lag() if p.lag is not None)

    def push_to_redis(self, r: "redis.Redis", ttl_seconds: int = 300) -> Dict[str, int]:
        """Write a compact per-topic-partition lag snapshot + total to Redis."""
        rows = self.get_lag()
        key = f"health:lag:{self.group_id}"
        pipe = r.pipeline()
        pipe.delete(key)

        summary: Dict[str, int] = {}
        for row in rows:
            field = f"{row.topic}:{row.partition}"
            value = row.lag if row.lag is not None else -1
            summary[field] = value
            pipe.hset(key, field, value)

        total = sum(v for v in summary.values() if v >= 0)
        pipe.hset(key, "_total", total)
        pipe.expire(key, ttl_seconds)
        pipe.execute()
        return summary


class PrometheusLagExporter:
    """Optional Prometheus republishing of ``ConsumerLagTracker`` numbers."""

    def __init__(self, tracker: ConsumerLagTracker, port: int = 9108):
        try:
            from prometheus_client import Gauge, start_http_server
        except ImportError as exc:
            raise RuntimeError("Install `prometheus_client` to use PrometheusLagExporter.") from exc

        self.tracker = tracker
        self.port = port
        self._start_http_server = start_http_server
        self._started = False
        self._gauge = Gauge(
            "kafka_consumer_lag",
            "Per-partition consumer lag",
            ["group", "topic", "partition"],
        )
        self._total_gauge = Gauge(
            "kafka_consumer_lag_total",
            "Total consumer lag across all partitions",
            ["group"],
        )

    def start(self) -> None:
        if not self._started:
            self._start_http_server(self.port)
            self._started = True
            logger.info(f"Prometheus lag exporter listening on :{self.port}/metrics")

    def poll_once(self) -> int:
        rows = self.tracker.get_lag()
        total = 0
        for row in rows:
            lag_value = row.lag if row.lag is not None else 0
            self._gauge.labels(
                group=self.tracker.group_id, topic=row.topic, partition=str(row.partition)
            ).set(lag_value)
            total += lag_value
        self._total_gauge.labels(group=self.tracker.group_id).set(total)
        return total

    def run_forever(self, interval_seconds: int = 15) -> None:
        self.start()
        while True:
            try:
                self.poll_once()
            except Exception:
                logger.exception("Failed to poll consumer lag for Prometheus export")
            time.sleep(interval_seconds)


def check_consumer_lag_health(r: "redis.Redis", group_id: str, max_lag: int = 10000) -> dict:
    """Read the last snapshot written by `push_to_redis` and grade it - mirrors the
    HEALTHY/STALE/CRITICAL shape of `check_pipeline_health.FeatureStoreClient.check_volume_freshness`.
    """
    key = f"health:lag:{group_id}"
    data = r.hgetall(key)
    if not data:
        return {"status": "UNKNOWN", "message": "No lag data recorded yet.", "total_lag": None}

    total = int(data.get("_total", 0))
    per_partition = {k: int(v) for k, v in data.items() if k != "_total"}
    status = "HEALTHY" if total <= max_lag else "LAGGING"
    return {"status": status, "total_lag": total, "per_partition": per_partition}


def main() -> None:
    kafka_cfg = _load_yaml_config("confige/kafka_config.yaml")
    redis_cfg = _load_yaml_config("confige/Redis_config.yaml")

    group_id = kafka_cfg.get("consumer_group_id", "iot-storage-workload-consumer")
    bootstrap_servers = kafka_cfg.get("bootstrap_servers", "localhost:9092")
    kafka_bin_dir = kafka_cfg.get("kafka_bin_dir")
    interval_seconds = int(kafka_cfg.get("lag_poll_interval_seconds", 15))
    prometheus_enabled = bool(kafka_cfg.get("lag_prometheus_enabled", False))
    prometheus_port = int(kafka_cfg.get("lag_prometheus_port", 9108))

    tracker = ConsumerLagTracker(
        group_id=group_id, bootstrap_servers=bootstrap_servers, kafka_bin_dir=kafka_bin_dir
    )
    r = redis.Redis(
        host=redis_cfg.get("REDIS_HOST", "localhost"),
        port=redis_cfg.get("REDIS_PORT", 6379),
        db=redis_cfg.get("REDIS_DB", 0),
        decode_responses=True,
    )

    exporter = PrometheusLagExporter(tracker, port=prometheus_port) if prometheus_enabled else None
    if exporter:
        exporter.start()

    logger.info(f"Tracking consumer lag for group '{group_id}' every {interval_seconds}s")
    while True:
        try:
            summary = tracker.push_to_redis(r)
            total = sum(v for v in summary.values() if v >= 0)
            logger.info(f"[LAG] group={group_id} total_lag={total} partitions={summary}")
            if exporter:
                exporter.poll_once()
        except Exception:
            logger.exception("Failed to poll/publish consumer lag")
        time.sleep(interval_seconds)


if __name__ == "__main__":
    main()
