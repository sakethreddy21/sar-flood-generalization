"""
Reproducibility Utilities
=========================

Sets random seeds across all sources of randomness so that experiments
produce identical results when re-run with the same configuration.

Sources of randomness in a PyTorch training pipeline:
  1. Python's built-in `random` module (e.g. random.shuffle in data loading)
  2. NumPy's random number generator (e.g. np.random used in augmentation)
  3. PyTorch's CPU random generator (e.g. weight initialization, dropout)
  4. PyTorch's GPU random generator (CUDA or MPS)

Setting all four to the same seed value ensures reproducibility.
"""

import os
import sys
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for Python, NumPy, and PyTorch.

    Args:
        seed: Integer seed value. Default 42.
    """
    # 1. Python built-in random
    random.seed(seed)

    # 2. NumPy
    np.random.seed(seed)

    # 3. PyTorch CPU
    torch.manual_seed(seed)

    # 4. PyTorch GPU (CUDA)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU

    # 5. PyTorch MPS (Apple Silicon)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    print(f"[Seed] All random seeds set to {seed}", flush=True)


def get_device(preference: str = "auto") -> torch.device:
    """
    Select the best available compute device.

    Priority order: CUDA > MPS > CPU

    Args:
        preference: "auto", "cuda", "mps", or "cpu"

    Returns:
        torch.device
    """
    if preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif preference == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    elif preference == "cpu":
        return torch.device("cpu")
    elif preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def print_system_info(seed: int, device: torch.device) -> None:
    """
    Print environment information for experiment reproducibility records.
    """
    print("=" * 60)
    print("  SYSTEM INFORMATION")
    print("=" * 60)
    print(f"  Python version  : {sys.version.split()[0]}")
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  NumPy version   : {np.__version__}")
    print(f"  Device          : {device}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device     : {torch.cuda.get_device_name(0)}")
    print(f"  MPS available   : {torch.backends.mps.is_available()}")
    print(f"  Random seed     : {seed}")
    print("=" * 60, flush=True)


if __name__ == "__main__":
    set_seed(42)
    device = get_device("auto")
    print_system_info(42, device)
