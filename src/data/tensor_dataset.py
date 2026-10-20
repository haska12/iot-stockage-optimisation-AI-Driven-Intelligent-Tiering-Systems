from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


from pathlib import Path
import torch

def load_tensor(
    path: str | Path, 
    limit: int | None = None, 
    mode: str = "shuffle",       # Options: "normal", "shuffle", "balanced"
    target_col: int = -1,        # Column index containing class values (0.0, 0.5, 1.0)
    seed: int = 42
) -> torch.Tensor:
    tensor = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(tensor, dict) and "states" in tensor:
        tensor = tensor["states"]
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor, dtype=torch.float32)
    tensor = tensor.float()

    if tensor.ndim != 2:
        raise ValueError(f"Expected a 2D state tensor, got shape {tuple(tensor.shape)}")

    # Clean non-finite values
    bad = ~torch.isfinite(tensor)
    if bad.any():
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)

    if limit is None or limit >= len(tensor):
        return tensor

    generator = torch.Generator().manual_seed(seed)

    # 1. NORMAL MODE: First sequential N rows
    if mode == "normal":
        return tensor[:limit]

    # 2. SHUFFLE MODE: Uniform random slice across the full dataset
    elif mode == "shuffle":
        indices = torch.randperm(len(tensor), generator=generator)[:limit]
        return tensor[indices]

    # 3. BALANCED MODE: Stratified sampling (equal N / num_classes per tier)
    elif mode == "balanced":
        # Identify target tier column and distinct class values
        targets = tensor[:, target_col]
        unique_classes = torch.unique(targets)
        num_classes = len(unique_classes)
        
        per_class_limit = limit // num_classes
        sampled_indices = []

        for cls in unique_classes:
            # Mask matching rows for current class
            cls_indices = torch.where(targets == cls)[0]
            
            # Shuffle indices within this specific class
            perm = torch.randperm(len(cls_indices), generator=generator)
            selected = cls_indices[perm[:per_class_limit]]
            sampled_indices.append(selected)

        # Combine all class samples
        final_indices = torch.cat(sampled_indices)
        
        # Shuffle final combined indices to avoid contiguous class blocks
        final_perm = torch.randperm(len(final_indices), generator=generator)
        return tensor[final_indices[final_perm]]

    else:
        raise ValueError(f"Unknown mode: {mode}. Choose from ['normal', 'shuffle', 'balanced'].")

class SequenceTensorDataset(Dataset):
    """Sliding-window dataset returning current sequence and next state."""

    def __init__(self, states: torch.Tensor, sequence_length: int):
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        if len(states) <= sequence_length:
            raise ValueError("Not enough rows to build sequence windows")
        self.states = states.float()
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.states) - self.sequence_length

    def __getitem__(self, index: int):
        seq = self.states[index : index + self.sequence_length]
        next_state = self.states[index + self.sequence_length]
        return seq, next_state


def make_dataloader(
    tensor_path: str | Path,
    sequence_length: int,
    batch_size: int,
    shuffle: bool = True,
    limit: int | None = None,
) -> DataLoader:
    dataset = SequenceTensorDataset(load_tensor(tensor_path, limit=limit), sequence_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)