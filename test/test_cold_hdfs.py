# test_cold_hdfs.py
from pathlib import Path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.storage.hdfs_client import HDFSStorage
from src.utils.yaml_func import load_yaml

def test_hdfs_tier():
    hdfs_config = load_yaml("confige/hdfs_config.yaml")
    tier_config = load_yaml("confige/storage_tiers.yaml")
    
    hdfs = HDFSStorage(hdfs_config)
    local_test_file = Path("test_hdfs_artifact.txt")
    local_test_file.write_text("Cold storage workload archive sample.")
    
    cold_path = tier_config["cold"]["hdfs_dir"]
    hdfs_target_path = f"{cold_path}/test_hdfs_artifact.txt"

    try:
        hdfs.upload(local_test_file, hdfs_target_path, overwrite=True)
        files = hdfs.list(cold_path)
        deleted = hdfs.client.delete(hdfs_target_path)
        assert deleted, "HDFS deletion failed!"
    finally:
        if local_test_file.exists():
            local_test_file.unlink()

if __name__ == "__main__":
    test_hdfs_tier()