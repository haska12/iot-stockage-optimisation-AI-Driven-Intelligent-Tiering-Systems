import matplotlib.pyplot as plt
import torch
import numpy as np

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.tensor_dataset import load_tensor
from src.utils.yaml_func import load_yaml


def get_size_feature(states: torch.Tensor) -> torch.Tensor:
    """Extracts size_norm feature (index 2) safely for 2D or 3D tensors."""
    if states.ndim == 3:
        return states[:, -1, 2]
    return states[:, 2]


train_states = load_tensor("data/process_data/train_features.pt", mode="balanced")
val_states = load_tensor("data/process_data/val_features.pt", limit=40_000, mode="normal")
env_config = load_yaml("confige/env_config.yaml")


print("train_states")
# Extract feature index 2 (size_norm) and calculate total volume
train_sizes = get_size_feature(train_states)
dataset_physical_sizetrain = float(train_sizes.sum()) * env_config["size_norm_scale"]
total_capacity_train = sum(env_config["max_tier_capacities"])

print(f"Total Dataset train Volume: {dataset_physical_sizetrain:.2f} units")
print(f"Total Tier Capacity: {total_capacity_train:.2f} units")
print(f"Capacity Pressure Ratio: {dataset_physical_sizetrain / total_capacity_train:.2%}")


print("\nval_states")
val_sizes = get_size_feature(val_states)
dataset_physical_size_val = float(val_sizes.sum()) * env_config["size_norm_scale"]
total_capacity_val = sum(env_config["max_tier_capacities"])

print(f"Total Dataset val Volume: {dataset_physical_size_val:.2f} units")
print(f"Total Tier Capacity: {total_capacity_val:.2f} units")
print(f"Capacity Pressure Ratio: {dataset_physical_size_val / total_capacity_val:.2%}")