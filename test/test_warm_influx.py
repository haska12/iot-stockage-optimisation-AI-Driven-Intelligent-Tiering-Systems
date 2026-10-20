# test_warm_influx.py
from pathlib import Path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.storage.influx_client import InfluxMetricsClient
from src.utils.yaml_func import load_yaml



def test_warm_tier():
    influx_config = load_yaml("confige/influxdb_config.yaml")
    tier_config = load_yaml("confige/storage_tiers.yaml")

    client = InfluxMetricsClient(influx_config)
    fields = {"file_size_bytes": 2048.0, "iops_avg": 450.5}
    tags = {
        "filename": "warm_test.bin",
        "tier": tier_config["warm"]["name"],
        "backend": tier_config["warm"]["backend"]
    }
    
    # Write the metric
    client.write_metric(kind="test_run", model="DRQN_Agent", fields=fields, tags=tags)
    
    # Explicitly flush batch queue and close write client before exit
    client.write_api.close()
    client.client.close()

if __name__ == "__main__":
    test_warm_tier()