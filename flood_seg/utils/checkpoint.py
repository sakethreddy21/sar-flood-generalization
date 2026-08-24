"""
Checkpoint Utilities
====================

Save and load model checkpoints for training resumption and evaluation.

WHAT IS SAVED:
    - Model state_dict (learned weights)
    - Epoch number
    - Best validation IoU
    - Optimizer state (for resumption)
"""

import os
import torch


def save_checkpoint(model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int,
                    best_val_iou: float,
                    filepath: str) -> None:
    """
    Save a training checkpoint to disk.

    Model weights are moved to CPU before saving for portability
    (the checkpoint can be loaded on any device).

    Args:
        model: Trained model
        optimizer: Optimizer with current state
        epoch: Current epoch number
        best_val_iou: Best validation IoU achieved so far
        filepath: Path to save the checkpoint file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Move state_dict tensors to CPU for device-agnostic checkpoints
    cpu_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}

    checkpoint = {
        'model_state_dict': cpu_state_dict,
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'best_val_iou': best_val_iou,
    }

    torch.save(checkpoint, filepath)
    print(f"  → Checkpoint saved: {filepath} (epoch {epoch}, IoU {best_val_iou:.4f})",
          flush=True)


def load_checkpoint(filepath: str,
                    model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None,
                    device: torch.device = torch.device("cpu")) -> dict:
    """
    Load a training checkpoint from disk.

    Args:
        filepath: Path to the checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to restore state
        device: Device to map tensors to

    Returns:
        dict with 'epoch' and 'best_val_iou'
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    checkpoint = torch.load(filepath, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    best_iou = checkpoint.get('best_val_iou', 0.0)

    print(f"  → Checkpoint loaded: {filepath} (epoch {epoch}, IoU {best_iou:.4f})",
          flush=True)

    return {'epoch': epoch, 'best_val_iou': best_iou}


def load_model_weights(filepath: str,
                       model: torch.nn.Module,
                       device: torch.device = torch.device("cpu")) -> None:
    """
    Load only model weights (no optimizer state). Used for evaluation.

    Supports both full checkpoints (dict with 'model_state_dict')
    and raw state_dicts saved directly.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model weights not found: {filepath}")

    state = torch.load(filepath, map_location=device, weights_only=True)

    # Handle both formats: full checkpoint dict or raw state_dict
    if isinstance(state, dict) and 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        model.load_state_dict(state)

    print(f"  → Model weights loaded: {filepath}", flush=True)
