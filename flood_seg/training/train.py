"""
Training Loop — Built from Scratch
====================================

This is the core training pipeline. For EVERY batch, the flow is:

    images → model → logits → BCEWithLogitsLoss → backward() → optimizer.step()

STEP-BY-STEP:
    1. Forward pass: images go through the U-Net, producing logits
    2. Loss computation: compare logits with ground truth using masked BCE
    3. Backward pass: compute gradients of loss with respect to all weights
    4. Optimizer step: update weights using Adam optimizer
    5. Repeat for all batches in the epoch
    6. After each epoch: evaluate on validation set
    7. Save best checkpoint based on validation IoU
    8. Early stopping: stop if validation IoU hasn't improved for N epochs

WHAT GETS TRACKED:
    - Training loss (per epoch)
    - Validation loss (per epoch)
    - Validation IoU, F1, Precision, Recall (per epoch)
    - Best validation IoU + corresponding epoch
"""

import os
import csv
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# Import from our own modules (relative to flood_seg/)
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models.unet import SmallUNet
from training.losses import MaskedBCEWithLogitsLoss, MaskedDiceBCELoss
from evaluation.metrics import compute_confusion_matrix, aggregate_metrics
from utils.checkpoint import save_checkpoint


def train_one_epoch(model: torch.nn.Module,
                    dataloader: DataLoader,
                    criterion: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    total_epochs: int) -> float:
    """
    Train the model for one complete pass over the training dataset.

    For every batch:
        1. Move images and targets to device (CPU/GPU/MPS)
        2. Zero the gradients from the previous step
        3. Forward pass: model(images) → logits
        4. Compute loss: criterion(logits, targets)
        5. Backward pass: loss.backward() computes gradients
        6. Optimizer step: updates all model weights

    Args:
        model: The U-Net model
        dataloader: Training data loader
        criterion: Loss function (MaskedBCEWithLogitsLoss)
        optimizer: Optimizer (Adam)
        device: Compute device
        epoch: Current epoch number
        total_epochs: Total number of epochs

    Returns:
        Average training loss for this epoch
    """
    model.train()  # Set model to training mode (enables dropout, BatchNorm training)

    running_loss = 0.0
    total_samples = 0
    num_batches = len(dataloader)

    for batch_idx, (images, masks) in enumerate(dataloader, 1):
        # Move data to device
        images = images.to(device)  # (B, C, H, W)
        masks = masks.to(device)    # (B, H, W)

        # 1. Zero gradients (PyTorch accumulates gradients by default)
        optimizer.zero_grad()

        # 2. Forward pass: images → U-Net → logits
        logits = model(images)  # (B, 1, H, W)

        # 3. Compute loss: logits vs ground truth (masked for invalid pixels)
        loss = criterion(logits, masks)

        # 4. Backward pass: compute gradients of loss w.r.t. model parameters
        loss.backward()

        # 5. Optimizer step: update weights using computed gradients
        optimizer.step()

        # Clean up MPS memory
        if device.type == 'mps' and batch_idx % 5 == 0:
            torch.mps.empty_cache()

        # Accumulate loss statistics
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        # Progress logging every 2 batches and at the end
        if batch_idx % 2 == 0 or batch_idx == num_batches:
            print(f"    Epoch [{epoch:02d}/{total_epochs:02d}] | "
                  f"Batch [{batch_idx:02d}/{num_batches:02d}] | "
                  f"Loss: {loss.item():.4f}", flush=True)

    epoch_loss = running_loss / total_samples
    return epoch_loss


@torch.no_grad()  # Disable gradient computation for evaluation (saves memory)
def evaluate(model: torch.nn.Module,
             dataloader: DataLoader,
             criterion: torch.nn.Module,
             device: torch.device,
             threshold: float = 0.5) -> dict:
    """
    Evaluate the model on a validation or test dataset.

    No gradient computation is needed here — we're only measuring performance.

    Accumulates TP/FP/FN across ALL batches, then computes GLOBAL metrics.
    This is the correct approach for segmentation evaluation (not averaging
    per-batch metrics, which would bias towards smaller images).

    Args:
        model: The U-Net model
        dataloader: Validation/test data loader
        criterion: Loss function (for computing validation loss)
        device: Compute device
        threshold: Probability threshold for binary prediction

    Returns:
        dict with: loss, precision, recall, f1, iou, tp, fp, fn
    """
    model.eval()  # Set model to evaluation mode (disables dropout, uses running BatchNorm stats)

    running_loss = 0.0
    total_samples = 0
    tp_total = fp_total = fn_total = tn_total = 0

    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        # Forward pass only (no backward)
        logits = model(images)
        loss = criterion(logits, masks)

        # Accumulate loss
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        # Accumulate confusion matrix counts
        cm = compute_confusion_matrix(logits, masks, threshold=threshold)
        tp_total += cm['tp']
        fp_total += cm['fp']
        fn_total += cm['fn']
        tn_total += cm['tn']

    avg_loss = running_loss / total_samples if total_samples > 0 else 0.0
    metrics = aggregate_metrics(tp_total, fp_total, fn_total, tn_total)

    return {
        'loss': avg_loss,
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1': metrics['f1'],
        'iou': metrics['iou'],
        'tp': tp_total,
        'fp': fp_total,
        'fn': fn_total,
    }


def train(train_loader: DataLoader,
          val_loader: DataLoader,
          in_channels: int = 2,
          epochs: int = 20,
          learning_rate: float = 1e-3,
          patience: int = 5,
          device: torch.device = torch.device("cpu"),
          checkpoint_dir: str = "flood_seg/results/checkpoints",
          experiment_name: str = "baseline",
          loss_type: str = "bce") -> dict:
    """
    Full training procedure with validation monitoring and early stopping.

    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        in_channels: Number of input channels (1 or 2)
        epochs: Maximum number of training epochs
        learning_rate: Adam optimizer learning rate
        patience: Early stopping patience (epochs without improvement)
        device: Compute device
        checkpoint_dir: Directory to save checkpoints
        experiment_name: Name for this experiment (used in filenames)
        loss_type: "bce" for MaskedBCEWithLogitsLoss, "dice_bce" for combined

    Returns:
        dict with: best model path, best IoU, training history
    """
    # --- Initialize model ---
    model = SmallUNet(in_channels=in_channels, out_channels=1).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model: SmallUNet (in_channels={in_channels})")
    print(f"  Trainable parameters: {total_params:,}")

    # --- Initialize loss function ---
    if loss_type == "dice_bce":
        criterion = MaskedDiceBCELoss().to(device)
        print(f"  Loss: MaskedDiceBCELoss (Dice + BCE)")
    else:
        criterion = MaskedBCEWithLogitsLoss().to(device)
        print(f"  Loss: MaskedBCEWithLogitsLoss")

    # --- Initialize optimizer ---
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    print(f"  Optimizer: Adam (lr={learning_rate})")
    print(f"  Device: {device}")
    print(f"  Max epochs: {epochs}, Patience: {patience}")

    # --- Training state ---
    best_val_iou = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = os.path.join(checkpoint_dir, f"{experiment_name}_best.pt")
    history_path = os.path.join(checkpoint_dir, f"{experiment_name}_history.csv")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Training history log
    history = []

    print(f"\n{'='*70}")
    print(f"  TRAINING START: {experiment_name}")
    print(f"{'='*70}", flush=True)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # --- Train for one epoch ---
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, epochs
        )

        # --- Evaluate on validation set ---
        val_results = evaluate(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start

        # Log this epoch
        epoch_record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_results['loss'],
            'val_precision': val_results['precision'],
            'val_recall': val_results['recall'],
            'val_f1': val_results['f1'],
            'val_iou': val_results['iou'],
            'time_sec': epoch_time,
        }
        history.append(epoch_record)

        # Print epoch summary
        print(f"\n  Epoch [{epoch:02d}/{epochs:02d}] Summary ({epoch_time:.1f}s):")
        print(f"    Train Loss : {train_loss:.4f}")
        print(f"    Val Loss   : {val_results['loss']:.4f}")
        print(f"    Val Prec   : {val_results['precision']:.4f}")
        print(f"    Val Recall : {val_results['recall']:.4f}")
        print(f"    Val F1     : {val_results['f1']:.4f}")
        print(f"    Val IoU    : {val_results['iou']:.4f}", flush=True)

        # --- Best checkpoint selection based on validation IoU ---
        if val_results['iou'] > best_val_iou:
            best_val_iou = val_results['iou']
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(model, optimizer, epoch, best_val_iou, checkpoint_path)
        else:
            epochs_without_improvement += 1
            print(f"    (No improvement for {epochs_without_improvement}/{patience} epochs)",
                  flush=True)

        # --- Early stopping ---
        if epochs_without_improvement >= patience:
            print(f"\n  ⚠ Early stopping triggered at epoch {epoch} "
                  f"(no improvement for {patience} epochs)", flush=True)
            break

    total_time = time.time() - start_time

    # --- Save training history to CSV ---
    if history:
        with open(history_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            for record in history:
                writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                                 for k, v in record.items()})
        print(f"\n  Training history saved: {history_path}")

    print(f"\n{'='*70}")
    print(f"  TRAINING COMPLETE: {experiment_name}")
    print(f"  Best Val IoU: {best_val_iou:.4f} (epoch {best_epoch})")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"{'='*70}\n", flush=True)

    return {
        'model': model,
        'checkpoint_path': checkpoint_path,
        'best_val_iou': best_val_iou,
        'best_epoch': best_epoch,
        'history': history,
        'total_time': total_time,
    }
