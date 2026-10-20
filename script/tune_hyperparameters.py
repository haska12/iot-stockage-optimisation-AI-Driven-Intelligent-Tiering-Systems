import os
import copy
import yaml
import numpy as np
import optuna
import torch

# Ensure PyTorch uses optimal thread count per parallel worker
num_threads=18
torch.set_num_threads(num_threads)

ENV_CONFIG_PATH = "confige/env_config.yaml"
AGENT_CONFIG_PATH = "confige/agent_config.yaml"
MODELS_CONFIG_PATH = "confige/models_config.yaml"


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(data, path):
    with open(path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False)


def evaluate_candidate(model_name, env_cfg, agent_cfg, model_cfg, eval_episodes=5):
    """
    Evaluates policy performance for a given model architecture and config set.
    Connect this function to your validation loss / reward evaluation loop.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent_cfg["device"] = device

    total_rewards = []
    occupancy_variances = []

    for _ in range(eval_episodes):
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


def run_optimization():
    print(f"[*] PyTorch GPU Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[*] Using GPU Device: {torch.cuda.get_device_name(0)}")

    env_cfg_base = load_yaml(ENV_CONFIG_PATH)
    agent_cfg_base = load_yaml(AGENT_CONFIG_PATH)
    models_cfg_base = load_yaml(MODELS_CONFIG_PATH)

    optimized_models_cfg = copy.deepcopy(models_cfg_base)

    # ---------------------------------------------------------
    # Phase 1: Optimize Shared Environment & Base Agent Settings
    # ---------------------------------------------------------
    print("\n[+] Phase 1: Tuning Shared Environment & Agent Base Parameters...")

    def env_objective(trial):
        env_cfg = copy.deepcopy(env_cfg_base)
        agent_cfg = copy.deepcopy(agent_cfg_base)

        env_cfg["cost_weight"] = trial.suggest_float("cost_weight", 0.15, 0.85)
        env_cfg["latency_weight"] = trial.suggest_float("latency_weight", 0.10, 0.60)
        env_cfg["capacity_penalty_weight"] = trial.suggest_float("capacity_penalty_weight", 0.1, 0.8)
        env_cfg["tier_distance_penalty_weight"] = trial.suggest_float("tier_distance_penalty_weight", 0.1, 0.5)

        # Boosted lower bound for learning rate to avoid initial plateaus
        agent_cfg["learning_rate"] = trial.suggest_float("learning_rate", 2e-4, 5e-4, log=True)
        agent_cfg["cold_exploration_probability"] = trial.suggest_float("cold_exploration_probability", 0.0, 0.10)
        agent_cfg["behavior_clone_weight"] = trial.suggest_float("behavior_clone_weight", 0.05, 0.25)
        agent_cfg["batch_size"] = trial.suggest_categorical("batch_size", [64, 128])
        
        # ADDED: Extend BC pre-training epochs to allow the model to learn the base distribution 
        agent_cfg["pretrain_epochs"] = trial.suggest_int("pretrain_epochs", 10, 20)

        return evaluate_candidate("drqn", env_cfg, agent_cfg, models_cfg_base["drqn"])

    env_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    env_study.optimize(env_objective, n_trials=30, n_jobs=2)

    best_env_cfg = copy.deepcopy(env_cfg_base)
    for k in ["cost_weight", "latency_weight", "capacity_penalty_weight", "tier_distance_penalty_weight"]:
        best_env_cfg[k] = env_study.best_params[k]

    best_agent_cfg = copy.deepcopy(agent_cfg_base)
    best_agent_cfg["learning_rate"] = env_study.best_params["learning_rate"]
    best_agent_cfg["cold_exploration_probability"] = env_study.best_params["cold_exploration_probability"]
    best_agent_cfg["behavior_clone_weight"] = env_study.best_params["behavior_clone_weight"]
    best_agent_cfg["batch_size"] = env_study.best_params["batch_size"]
    best_agent_cfg["pretrain_epochs"] = env_study.best_params["pretrain_epochs"] # Save best pretrain epochs

    # ---------------------------------------------------------
    # Phase 2: Optimize Per-Model Hyperparameters
    # ---------------------------------------------------------
    print("\n[+] Phase 2: Tuning Model-Specific Configurations...")

    for model_name in models_cfg_base.keys():
        print(f"\n[*] Optimizing Architecture: {model_name.upper()}")

        def model_objective(trial):
            m_cfg = copy.deepcopy(models_cfg_base[model_name])

            if model_name in ["drqn", "pure_lstm"]:
                m_cfg["sequence_length"] = trial.suggest_categorical("sequence_length", [4, 8, 12])
                # Boosted lower bound for learning rate
                m_cfg["learning_rate"] = trial.suggest_float("learning_rate", 2e-4, 5e-4, log=True)
                m_cfg["hidden_dim"] = trial.suggest_categorical("hidden_dim", [256, 512])
            else:
                m_cfg["sequence_length"] = 1
                m_cfg["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 3e-4, log=True)
                m_cfg["hidden_dim"] = trial.suggest_categorical("hidden_dim", [128, 256, 512])

            # MODIFIED: Force smaller batch sizes specifically for DRQN to add gradient noise
            if model_name == "drqn":
                m_cfg["batch_size"] = trial.suggest_categorical("batch_size", [64, 128])
            else:
                m_cfg["batch_size"] = trial.suggest_categorical("batch_size", [64, 128, 256])

            return evaluate_candidate(model_name, best_env_cfg, best_agent_cfg, m_cfg)

        model_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        model_study.optimize(model_objective, n_trials=20, n_jobs=2)

        optimized_models_cfg[model_name].update(model_study.best_params)

    # Save output files
    save_yaml(best_env_cfg, "env_config_optimized.yaml")
    save_yaml(best_agent_cfg, "agent_config_optimized.yaml")
    save_yaml(optimized_models_cfg, "models_config_optimized.yaml")

    print("\n[+] Optimization Complete!")
    print("[+] Saved: `env_config_optimized.yaml`, `agent_config_optimized.yaml`, and `models_config_optimized.yaml`")


if __name__ == "__main__":
    run_optimization()