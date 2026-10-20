from __future__ import annotations

import os
import socket
import subprocess
import time
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator
from urllib import parse, request

import sys

import torch

# Project root (this file lives in <root>/src/dashboard/)
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.yaml_func import load_yaml


def _wait_for_port(host: str, port: int, timeout: float = 45.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2):
                return True
        except OSError:
            time.sleep(1)
    return False


def _mkdir_webhdfs(path: str, user: str = "root") -> bool:
    encoded_path = parse.quote(path)
    url = f"http://localhost:9870/webhdfs/v1{encoded_path}?op=MKDIRS&user.name={parse.quote(user)}"
    req = request.Request(url, method="PUT")
    with request.urlopen(req, timeout=10) as response:
        return 200 <= response.status < 300


def _initialize_hdfs_dirs() -> list[str]:
    config = load_yaml("confige/hdfs_config.yaml")
    user = str(config.get("user", "root"))
    paths = [str(config.get("base_dir", "/drqn-storage"))]
    paths.extend(str(path) for path in config.get("paths", {}).values())
    status: list[str] = []
    for path in paths:
        try:
            _mkdir_webhdfs(path, user=user)
            status.append(f"HDFS :green[ready]: {path}")
        except Exception as exc:
            status.append(f"HDFS folder skipped :red[not ready] {path}: {exc}")
    return status

def _setup_pytorch_threads() -> str | None:
    """Configure PyTorch threads. Returns an error message on failure, else None."""
    try:
        torch.set_num_threads(min(16, os.cpu_count() or 1))
        return None
    except Exception as exc:
        return f"PyTorch environment error: {exc}"


def initialize_backend_services() -> list[str]:
    os.environ["PYTHONPATH"] = str(ROOT)
    (ROOT / "metrics").mkdir(exist_ok=True)
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)  # Added final models directory
    status: list[str] = []
    try:
        subprocess.run(["docker", "compose", "up", "-d"], cwd=ROOT, check=True, capture_output=True, text=True, timeout=120)
        status.append("Docker services requested: Kafka, MongoDB, HDFS.")
    except Exception as exc:
        status.append(f"Docker services not started: {exc}")

    service_ports = {
        "MongoDB": 27017,
        "InfluxDB": 8086,
        "Kafka": 9092,
        "HDFS Namenode": 9870,
        "HDFS Datanode": 9864,
    }
    for name, port in service_ports.items():
        ready = _wait_for_port("localhost", port)
        status.append(f"{name}: {':green[ready]' if ready else ':red[not ready]'} on localhost:{port}")

    if _wait_for_port("localhost", 9870, timeout=5):
        status.extend(_initialize_hdfs_dirs())
    else:
        status.append("HDFS folder initialization skipped: Namenode is not ready.")
    
    thread_error = _setup_pytorch_threads()
    if thread_error:
        status.append(thread_error)
    else:
        status.append(f"PyTorch threads used: {torch.get_num_threads()}")
    return status


def check_torch_runtime() -> tuple[bool, str]:
    try:
        import torch
        return True, f"PyTorch ready: {torch.__version__}"
    except Exception as exc:
        return (
            False,
            "PyTorch environment error: "
            f"{exc}",
        )