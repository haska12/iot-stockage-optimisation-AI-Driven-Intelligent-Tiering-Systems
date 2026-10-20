from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return data

def load_merged_agent_config(model_name: str) -> dict:
    """
    Performs a 'LEFT JOIN' merge between agent_config and models_config.
    agent_config serves as the base table, and models_config[model_name] overrides it.
    """
    # Base configuration table
    agent_config = load_yaml("confige/agent_config.yaml") or {}
    
    # Priority configuration table
    try:
        models_config = load_yaml("confige/models_config.yaml") or {}
    except Exception:
        models_config = {}

    model_specific_config = models_config.get(model_name, {})

    # Merge configs: agent_config base, overridden by model_specific_config
    merged_config = {**agent_config, **model_specific_config}
    print(f" merged_config {merged_config} ")
    return merged_config




