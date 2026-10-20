from __future__ import annotations

from typing import Any


MODEL_CHOICES = ("drqn", "dqn", "double_dqn","pure_lstm")


def build_agent(model_name: str, agent_config: dict[str, Any], env_config: dict[str, Any]):
    # Extract model-specific block if present, fallback to general config
    model_specific_cfg = agent_config.get(model_name, {})
    merged_config = {**agent_config, **model_specific_cfg}

    if model_name == "pure_lstm":
        from src.agent.pure_lstm_agent import PureLSTMAgent
        return PureLSTMAgent(merged_config, env_config)

    if model_name == "drqn":
        from src.agent.drqn_agent import DRQNAgent
        return DRQNAgent(merged_config, env_config)

    if model_name == "dqn":
        from src.agent.dqn_agent import DQNAgent
        return DQNAgent(merged_config, env_config, double_dqn=False)

    if model_name == "double_dqn":
        from src.agent.dqn_agent import DQNAgent
        return DQNAgent(merged_config, env_config, double_dqn=True)

    raise ValueError(f"Unknown model '{model_name}'. Expected one of: {', '.join(MODEL_CHOICES)}")


def checkpoint_path(agent_config: dict[str, Any], model_name: str):
    from pathlib import Path

    return Path(agent_config.get("checkpoint_dir", "checkpoints")) / f"{model_name}.pt"
