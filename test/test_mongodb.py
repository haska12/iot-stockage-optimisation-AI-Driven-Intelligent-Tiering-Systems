# test_mongodb.py
from pathlib import Path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.storage.mongo_client import MongoLogger
from src.utils.yaml_func import load_yaml

def test_mongodb_logger():
    mongo_config = load_yaml("confige/mongo_config.yaml")
    logger = MongoLogger(config=mongo_config, enabled=True)

    logger.insert_metric({"loss": 0.042, "reward": 1.5, "step": 100})
    logger.insert_decision({"vol_id": "vol-101", "action": "DEMOTE", "tier": 1})

    dummy_ckpt = Path("test_ckpt.pt")
    dummy_ckpt.write_bytes(b"dummy_model_weights_bytes")
    try:
        logger.store_checkpoint(dummy_ckpt, metadata={"epoch": 5, "accuracy": 0.98})
    finally:
        if dummy_ckpt.exists():
            dummy_ckpt.unlink()

    latest = logger.latest_metrics(limit=5)

    for coll_key, coll_name in logger.collections.items():
        logger.db[coll_name].delete_many({"metadata.epoch": 5})
        logger.db[coll_name].delete_many({"vol_id": "vol-101"})

if __name__ == "__main__":
    test_mongodb_logger()