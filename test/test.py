from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.tensor_dataset import load_tensor


def analyze_tensor(file_path: str, dataset_name: str, **kwargs):
    """Loads a tensor and prints shape along with unique value statistics."""
    print(f"\n--- {dataset_name} | Args: {kwargs} ---")
    
    states = load_tensor(file_path, **kwargs)
    print(f"{dataset_name} shape: {states.size()}")
    print(f"First 10 values of last column: {states[:10, -1]}")
    
    last_col = states[:, -1]
    values, counts = torch.unique(last_col, return_counts=True)
    
    for v, c in zip(values, counts):
        percentage = c.item() / len(last_col)
        print(f"Value: {v.item()} | Count: {c.item()} | Percentage: {percentage:.2%}")


# --- TRAIN FEATURES ---
analyze_tensor("data/process_data/train_features.pt", "Train tensor", limit=100_000, mode="balanced")
analyze_tensor("data/process_data/train_features.pt", "Train tensor", mode="balanced")

# --- VAL FEATURES (Shuffle) ---
analyze_tensor("data/process_data/val_features.pt", "Val tensor", limit=100_000, mode="shuffle")
analyze_tensor("data/process_data/val_features.pt", "Val tensor", mode="shuffle")

# --- VAL FEATURES (Normal) ---
analyze_tensor("data/process_data/val_features.pt", "Val tensor", limit=100_000, mode="normal")
analyze_tensor("data/process_data/val_features.pt", "Val tensor", mode="normal")