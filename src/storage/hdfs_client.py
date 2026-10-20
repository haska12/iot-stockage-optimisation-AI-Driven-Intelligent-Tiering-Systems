from __future__ import annotations

from pathlib import Path
from typing import Any


class HDFSStorage:
    """Small WebHDFS wrapper for optional dataset/checkpoint storage."""

    def __init__(self, config: dict[str, Any]):
        try:
            from hdfs import InsecureClient
        except Exception as exc:
            raise RuntimeError("Install the `hdfs` package or update the Conda env from environment.yml.") from exc

        self.config = config
        self.client = InsecureClient(config.get("webhdfs_url", "http://localhost:9870"), user=config.get("user", "root"))
        self.base_dir = config.get("base_dir", "/drqn-storage")

    def ensure_dirs(self) -> None:
        self.client.makedirs(self.base_dir)
        for path in self.config.get("paths", {}).values():
            self.client.makedirs(path)

    def upload(self, local_path: str | Path, hdfs_path: str, overwrite: bool = True) -> str:
        self.ensure_dirs()
        return self.client.upload(hdfs_path, str(local_path), overwrite=overwrite)

    def download(self, hdfs_path: str, local_path: str | Path, overwrite: bool = True) -> str:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        return self.client.download(hdfs_path, str(local_path), overwrite=overwrite)

    def list(self, hdfs_path: str | None = None):
        return self.client.list(hdfs_path or self.base_dir, status=True)
