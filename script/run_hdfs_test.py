import sys
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.storage.hdfs_client import HDFSStorage
from src.utils.yaml_func import load_yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload-processed", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    config = load_yaml("config/hdfs_config.yaml")
    hdfs = HDFSStorage(config)
    hdfs.ensure_dirs()
    print(f"Initialized HDFS base directory: {config.get('base_dir')}")

    if args.upload_processed:
        dataset_dir = config["paths"]["datasets"]
        for local_file in Path("data/process_data").glob("*.pt"):
            target = f"{dataset_dir}/{local_file.name}"
            hdfs.upload(local_file, target, overwrite=True)
            print(f"Uploaded {local_file} -> {target}")

    if args.list:
        for name, status in hdfs.list(config.get("base_dir")):
            print(f"{name}\t{status.get('type')}\t{status.get('length', 0)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())