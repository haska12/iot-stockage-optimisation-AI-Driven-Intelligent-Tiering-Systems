import torch

def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolves and returns a PyTorch device based on configuration."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)