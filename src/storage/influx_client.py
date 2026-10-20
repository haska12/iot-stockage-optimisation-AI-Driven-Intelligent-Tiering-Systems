from __future__ import annotations

from typing import Any


class InfluxMetricsClient:
    """InfluxDB writer for warm time-series metrics."""

    def __init__(self, config: dict[str, Any]):
        try:
            from influxdb_client import InfluxDBClient
        except Exception as exc:
            raise RuntimeError("Install `influxdb-client` or update the Conda env from environment.yml.") from exc

        self.config = config
        self.bucket = config.get("bucket", "metrics")
        self.org = config.get("org", "drqn")
        self.measurement = config.get("measurement", "storage_tiering_metrics")
        self.client = InfluxDBClient(
            url=config.get("url", "http://localhost:8086"),
            token=config.get("token", "drqn-token"),
            org=self.org,
            timeout=int(config.get("connect_timeout_ms", 1500)),
        )
        self.write_api = self.client.write_api()

    def write_metric(self, kind: str, model: str, fields: dict[str, Any], tags: dict[str, str] | None = None) -> None:
        from influxdb_client import Point, WritePrecision

        point = Point(self.measurement).tag("kind", kind).tag("model", model)
        for key, value in (tags or {}).items():
            point = point.tag(key, str(value))
        for key, value in fields.items():
            if isinstance(value, bool):
                point = point.field(key, int(value))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                point = point.field(key, float(value))
            elif value is not None:
                point = point.tag(key, str(value))
        self.write_api.write(bucket=self.bucket, org=self.org, record=point, write_precision=WritePrecision.NS)
