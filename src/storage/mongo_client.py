from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class MongoLogger:
    def __init__(self, config: dict[str, Any], enabled: bool = True):
        self.config = config
        self.enabled = enabled
        self.client = None
        self.db = None
        self.collections = config.get("collections", {})
        if enabled:
            self._connect()

    def _connect(self) -> None:
        try:
            from pymongo import MongoClient
            from pymongo.errors import PyMongoError

            self._mongo_error = PyMongoError
            self.client = MongoClient(
                self.config.get("uri", "mongodb://localhost:27017"),
                serverSelectionTimeoutMS=int(self.config.get("connect_timeout_ms", 1500)),
            )
            self.client.admin.command("ping")
            self.db = self.client[self.config.get("database", "drqn_storage")]
        except Exception as exc:
            raise RuntimeError(
                "MongoDB is unavailable. Start it with `docker compose up -d` "
                "or run this script with Mongo logging disabled where supported."
            ) from exc

    def insert_metric(self, document: dict[str, Any]) -> None:
        self._insert("metrics", document)

    def insert_decision(self, document: dict[str, Any]) -> None:
        self._insert("decisions", document)

    def store_checkpoint(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        if self.db is None:
            return
        checkpoint_path = Path(path)
        doc = {
            "created_at": datetime.now(timezone.utc),
            "filename": checkpoint_path.name,
            "metadata": metadata or {},
            "payload": checkpoint_path.read_bytes(),
        }
        self.db[self.collections.get("checkpoints", "checkpoints")].insert_one(doc)

    def latest_metrics(self, limit: int = 500):
        if self.db is None:
            return []
        cursor = self.db[self.collections.get("metrics", "metrics")].find().sort("_id", -1).limit(limit)
        return list(cursor)[::-1]

    def _insert(self, collection_key: str, document: dict[str, Any]) -> None:
        if self.db is None:
            return
        doc = {"created_at": datetime.now(timezone.utc), **document}
        self.db[self.collections.get(collection_key, collection_key)].insert_one(doc)
