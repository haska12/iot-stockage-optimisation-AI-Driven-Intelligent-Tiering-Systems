from __future__ import annotations

from pathlib import Path
from shutil import copy2
from typing import Any

from src.storage.hdfs_client import HDFSStorage
from src.storage.influx_client import InfluxMetricsClient


class TieredStorageRouter:
    """Routes artifacts to Hot local storage, Warm InfluxDB, or Cold HDFS."""

    def __init__(
        self,
        tier_config: dict[str, Any],
        influx_config: dict[str, Any] | None = None,
        hdfs_config: dict[str, Any] | None = None,
    ):
        self.tier_config = tier_config
        self.influx_config = influx_config
        self.hdfs_config = hdfs_config

    def place_file(self, local_path: str | Path, tier: int, metadata: dict[str, Any] | None = None) -> str:
        local_file = Path(local_path)
        if tier == int(self.tier_config["hot"]["tier"]):
            return self._place_hot(local_file)
        if tier == int(self.tier_config["warm"]["tier"]):
            return self._place_warm(local_file, metadata or {})
        if tier == int(self.tier_config["cold"]["tier"]):
            return self._place_cold(local_file)
        raise ValueError(f"Unknown storage tier: {tier}")

    def Promote_Storage_Tie(self, local_path: str | Path, tier: int, metadata: dict[str, Any] | None = None) -> str:
        """Move an artifact currently sitting in `tier` up one level (cold -> warm -> hot).

        `tier` is the artifact's CURRENT tier, not the destination.
        """
        local_file = Path(local_path)
        if tier == int(self.tier_config["hot"]["tier"]):
            raise ValueError(f"you'r in the  top  tier storage ' illegal promote': {tier} ")
        if tier == int(self.tier_config["warm"]["tier"]):
            # warm -> hot
            return self._place_hot(local_file)
        if tier == int(self.tier_config["cold"]["tier"]):
            # cold -> warm
            return self._place_warm(local_file, metadata or {})
        raise ValueError(f"Unknown storage tier: {tier}")

    def Demote_Storage_Tie(self, local_path: str | Path, tier: int, metadata: dict[str, Any] | None = None) -> str:
        """Move an artifact currently sitting in `tier` down one level (hot -> warm -> cold).

        `tier` is the artifact's CURRENT tier, not the destination.
        """
        local_file = Path(local_path)
        if tier == int(self.tier_config["hot"]["tier"]):
            # hot -> warm
            return self._place_warm(local_file, metadata or {})
        if tier == int(self.tier_config["warm"]["tier"]):
            # warm -> cold
            return self._place_cold(local_file)
        if tier == int(self.tier_config["cold"]["tier"]):
            raise ValueError(f"you'r in the  lowest  tier storage ' illegal Demote' : {tier} ")
        raise ValueError(f"Unknown storage tier: {tier}")

    def _place_hot(self, local_file: Path) -> str:
        target_dir = Path(self.tier_config["hot"].get("local_dir", "data/hot"))
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / local_file.name
        copy2(local_file, target)
        return str(target)

    def _place_warm(self, local_file: Path, metadata: dict[str, Any]) -> str:
        if self.influx_config is None:
            raise RuntimeError("Warm tier requires InfluxDB config.")
        client = InfluxMetricsClient(self.influx_config)
        fields = {
            "file_size_bytes": float(local_file.stat().st_size),
            **{key: value for key, value in metadata.items() if isinstance(value, (int, float, bool))},
        }
        client.write_metric(
            "warm_storage",
            local_file.stem,
            fields,
            tags={
                "filename": local_file.name,
                "source_path": str(local_file),
                "tier": "Warm",
                "backend": self.tier_config["warm"].get("backend", "InfluxDB time-series store"),
            },
        )
        return f"influxdb://{self.influx_config.get('bucket', 'metrics')}/{local_file.name}"

    def _place_cold(self, local_file: Path) -> str:
        if self.hdfs_config is None:
            raise RuntimeError("Cold tier requires HDFS config.")
        hdfs = HDFSStorage(self.hdfs_config)
        target = f"{self.tier_config['cold'].get('hdfs_dir', '/drqn-storage/cold')}/{local_file.name}"
        hdfs.upload(local_file, target, overwrite=True)
        return target