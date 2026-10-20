import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.storage.tiered_storage import TieredStorageRouter
from src.utils.yaml_func import load_yaml
import argparse


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--tier", type=int, choices=[0, 1, 2], required=True)
    args = parser.parse_args()

    router = TieredStorageRouter(
        load_yaml("confige/storage_tiers.yaml"),
        influx_config=load_yaml("confige/influxdb_config.yaml"),
        hdfs_config=load_yaml("confige/hdfs_config.yaml"),
    )
    target = router.place_file(args.path, args.tier)
    print(f"Placed artifact in tier {args.tier}: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())