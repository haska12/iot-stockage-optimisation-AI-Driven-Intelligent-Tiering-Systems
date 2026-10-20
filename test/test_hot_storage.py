# test_hot_storage.py
from pathlib import Path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.utils.yaml_func import load_yaml

def test_hot_tier():
    tier_config = load_yaml("confige/storage_tiers.yaml")
    hot_dir = Path(tier_config["hot"]["local_dir"])
    hot_dir.mkdir(parents=True, exist_ok=True)
    
    test_file = Path("test_hot_artifact.tmp")
    test_file.write_text("Hot tier dummy workload data.")

    target_path = hot_dir / test_file.name
    target_path.write_bytes(test_file.read_bytes())
    assert target_path.exists(), "Hot storage upload failed!"

    if target_path.exists():
        target_path.unlink()
    if test_file.exists():
        test_file.unlink()

if __name__ == "__main__":
    test_hot_tier()