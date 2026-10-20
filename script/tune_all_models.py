#!/usr/bin/env python3
"""
Universal Multi-Model Hyperparameter Optimization Framework.

Supports hyperparameter tuning across DRQN, Double DQN, DQN, and Pure LSTM models,
using `src.agent.factory.build_agent` for standardized agent initialization.

Usage Examples:
    & D:\anaconda3\envs\DRQNAenv_v2\python.exe  script/tune_all_models.py --model drqn  --max_epochs 12
    & D:\anaconda3\envs\DRQNAenv_v2\python.exe  script/tune_all_models.py --model dqn --max_epochs 10
    & D:\anaconda3\envs\DRQNAenv_v2\python.exe  script/tune_all_models.py --model double_dqn 
    & D:\anaconda3\envs\DRQNAenv_v2\python.exe  script/tune_all_models.py --model pure_lstm 
    & D:\anaconda3\envs\DRQNAenv_v2\python.exe  script/tune_all_models.py --model all 
"""
import os
import json
import itertools
import logging
import argparse
from typing import Dict, Any, List
import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.environment.tiering_env import StorageTieringEnv
from src.agent.factory import build_agent
from src.evaluation.benchmark import evaluate_agent
from src.utils.yaml_func import load_yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PARAM_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    "dqn": {
        "learning_rate": [1e-4, 1e-3, 5e-3],
        "gamma": [0.95, 0.99],
        "hidden_dim": [32, 64],
        "replay_size": [10000, 50000],
    },
    "drqn": {
        "learning_rate": [1e-4, 1e-3],
        "gamma": [0.95, 0.99],
        "hidden_dim": [64, 128],
    },
    "pure_lstm": {
        "learning_rate": [1e-4, 1e-3],
        "hidden_dim": [64, 128],
    },
}

def _grid_search_combinations(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """Generates all combinations from a dictionary of lists."""
    keys, values = zip(*grid.items())
    return [dict(zip(keys, v)) for v in itertools.product(*values)]

def tune_models(
    selected_model: str = "drqn",
    max_epochs: int = 12,
    env_config: Dict[str, Any] = None,
    output_dir: str = "tuning_results"
) -> Dict[str, Dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)
    env_config = env_config or {}
    env = StorageTieringEnv(env_config)
    best_results = {}

    if selected_model == "all":
        target_models = MODEL_PARAM_GRIDS
    elif selected_model in MODEL_PARAM_GRIDS:
        target_models = {selected_model: MODEL_PARAM_GRIDS[selected_model]}
    else:
        raise ValueError(f"Invalid model '{selected_model}'. Choose from {list(MODEL_PARAM_GRIDS.keys())} or 'all'.")

    for model_name, grid in target_models.items():
        logger.info(f"--- Starting tuning for model: {model_name} (max_epochs={max_epochs}) ---")
        combinations = _grid_search_combinations(grid)
        best_score = float("-inf")
        best_params = None

        for idx, params in enumerate(combinations, start=1):
            logger.info(f"[{model_name}] Trial {idx}/{len(combinations)} with params: {params}")
            try:
                # build_agent takes model_name, agent_config dict, and env_config dict
                agent = build_agent(model_name, agent_config=params, env_config=env_config)
                
                # Evaluate using benchmark.py function evaluate_agent(env, agent, num_episodes)
                eval_results = evaluate_agent(env, agent, num_episodes=max_epochs)
                score = eval_results["cumulative_reward"]
                
                if score > best_score:
                    best_score = score
                    best_params = params
                    logger.info(f"[{model_name}] New best score: {best_score:.4f}")
            except Exception as e:
                logger.error(f"[{model_name}] Trial {idx} failed with params {params}: {e}")

        best_results[model_name] = {
            "best_score": best_score,
            "best_params": best_params,
        }

    out_path = os.path.join(output_dir, f"best_hyperparameters_{selected_model}.json")
    with open(out_path, "w") as f:
        json.dump(best_results, f, indent=4)

    logger.info(f"Tuning finished. Results saved to {out_path}")
    return best_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter tuning script for agents.")
    parser.add_argument(
        "--model",
        type=str,
        default="drqn",
        choices=["dqn", "drqn", "pure_lstm", "all"],
        help="Specify model to tune (default: drqn)"
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=12,
        help="Number of evaluation episodes per trial (default: 12)"
    )

    args = parser.parse_args()
    config_file = "confige/env_config.yaml" if os.path.exists("confige/env_config.yaml") else "env_config.yaml"
    env_cfg = load_yaml(config_file) if os.path.exists(config_file) else {}

    results = tune_models(
        selected_model=args.model,
        max_epochs=args.max_epochs,
        env_config=env_cfg
    )
    print(json.dumps(results, indent=2))