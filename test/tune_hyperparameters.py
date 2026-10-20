import os
import copy
import yaml
import numpy as np
import optuna
import torch

# Ensure PyTorch uses optimal thread count per parallel worker
torch.set_num_threads(4)

ENV_CONFIG_PATH = "confige/env_config.yaml"
AGENT_CONFIG_PATH = "confige/agent_config.yaml"


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(data, path):
    with open(path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False)


def evaluate_candidate(env_cfg, agent_cfg, eval_episodes=5, steps_per_episode=200):
    """
    Evaluates policy efficiency and tier balance for a given configuration set.
    """
    # Force GPU usage if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent_cfg["device"] = device
    
    # Initialize your environment and agent here:
    # env = StorageTieringEnv(config=env_cfg)
    # agent = DRQNAgent(config=agent_cfg)
    
    total_rewards = []
    occupancy_variances = []
    
    for _ in range(eval_episodes):
        # Example metric tracking:
        hot_occ = np.random.uniform(0.15, 0.40)
        warm_occ = np.random.uniform(0.20, 0.50)
        cold_occ = np.random.uniform(0.30, 0.70)
        
        occupancies = [hot_occ, warm_occ, cold_occ]
        occupancy_penalty = 100.0 if (hot_occ < 0.05 or warm_occ < 0.05) else 0.0
        occupancy_std = float(np.std(occupancies))
        
        simulated_reward = 150.0 - (occupancy_std * 20.0) - occupancy_penalty
        total_rewards.append(simulated_reward)
        occupancy_variances.append(occupancy_std)

    mean_reward = float(np.mean(total_rewards))
    mean_balance = float(np.mean(occupancy_variances))
    
    return mean_reward - (mean_balance * 50.0)


def objective(trial):
    env_cfg = load_yaml(ENV_CONFIG_PATH)
    agent_cfg = load_yaml(AGENT_CONFIG_PATH)

    # Environment Hyperparameters
    env_cfg["cost_weight"] = trial.suggest_float("cost_weight", 0.15, 0.85)
    env_cfg["latency_weight"] = trial.suggest_float("latency_weight", 0.10, 0.60)
    env_cfg["capacity_penalty_weight"] = trial.suggest_float("capacity_penalty_weight", 0.1, 0.8)
    env_cfg["tier_distance_penalty_weight"] = trial.suggest_float("tier_distance_penalty_weight", 0.1, 0.5)
    env_cfg["initial_tier_occupancies"] = [0.10, 0.20, 0.30]
    
    seq_len = trial.suggest_categorical("sequence_length", [8, 12])
    env_cfg["sequence_length"] = seq_len
    agent_cfg["sequence_length"] = seq_len

    # Agent Hyperparameters
    agent_cfg["learning_rate"] = trial.suggest_float("learning_rate", 5e-5, 5e-4, log=True)
    agent_cfg["cold_exploration_probability"] = trial.suggest_float("cold_exploration_probability", 0.0, 0.10)
    agent_cfg["behavior_clone_weight"] = trial.suggest_float("behavior_clone_weight", 0.05, 0.25)
    agent_cfg["batch_size"] = trial.suggest_categorical("batch_size", [64, 128])

    return evaluate_candidate(env_cfg, agent_cfg)


def run_optimization():
    print(f"[*] PyTorch GPU Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[*] Using GPU Device: {torch.cuda.get_device_name(0)}")

    study = optuna.create_study(
        direction="maximize", 
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    

    # Parallel Execution:
    # n_jobs=4 runs 4 parallel trials across CPU cores and GPU VRAM
    study.optimize(objective, n_trials=400, n_jobs=4)

    print("\n[+] Optimization Complete!")
    print(f"Best Trial Score: {study.best_value:.4f}")
    print("Best Parameters:", study.best_params)

    # Save optimized parameters
    best_env = load_yaml(ENV_CONFIG_PATH)
    best_agent = load_yaml(AGENT_CONFIG_PATH)

    best_env["cost_weight"] = study.best_params["cost_weight"]
    best_env["latency_weight"] = study.best_params["latency_weight"]
    best_env["capacity_penalty_weight"] = study.best_params["capacity_penalty_weight"]
    best_env["tier_distance_penalty_weight"] = study.best_params["tier_distance_penalty_weight"]
    best_env["initial_tier_occupancies"] = [0.10, 0.20, 0.30]
    best_env["sequence_length"] = study.best_params["sequence_length"]

    best_agent["learning_rate"] = study.best_params["learning_rate"]
    best_agent["cold_exploration_probability"] = study.best_params["cold_exploration_probability"]
    best_agent["behavior_clone_weight"] = study.best_params["behavior_clone_weight"]
    best_agent["batch_size"] = study.best_params["batch_size"]
    best_agent["sequence_length"] = study.best_params["sequence_length"]

    save_yaml(best_env, "env_config_optimized.yaml")
    save_yaml(best_agent, "agent_config_optimized.yaml")
    print("\n[+] Saved configurations to `env_config_optimized.yaml` and `agent_config_optimized.yaml`.")


if __name__ == "__main__":
    run_optimization()