"""
Utilities for Loss Functions, Segmentation Metrics, and Visualizations
========================================================================

BACKGROUND FOR BEGINNERS:
-------------------------
1. Masked BCE Loss (Handling Invalid -1 Pixels):
   In remote sensing, some pixels are obscured by heavy cloud shadows or fall outside satellite coverage.
   Sen1Floods11 flags these invalid pixels with label `-1`.
   Standard loss functions assume all target labels are valid binary values (0 or 1).
   To prevent invalid pixels from corrupting model training, our `MaskedBCEWithLogitsLoss`
   masks out all pixels where `target < 0` before computing binary cross-entropy.

2. IoU and F1-Score (Dice Score) for Segmentation:
   In flood detection datasets, non-flood land pixels outnumber flood pixels significantly (class imbalance).
   Simple overall accuracy (percentage of correct pixels) is misleading—a dummy model predicting 
   100% land could achieve 90% accuracy while failing to detect any floods!
   
   Instead, we compute metrics specifically for the FLOOD class (Class 1):
   - Intersection over Union (IoU / Jaccard Index):
     IoU = (True Flooded Pixels predicted as Flood) / (All Pixels that were either ground-truth flood OR predicted flood)
   - F1-Score (Dice Coefficient):
     F1 = 2 * (True Flooded Pixels predicted as Flood) / (Total Predicted Flood Pixels + Total Ground Truth Flood Pixels)
"""

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

class MaskedBCEWithLogitsLoss(nn.Module):
    """
    Binary Cross-Entropy Loss with Logits that ignores pixels with negative ground-truth labels (e.g., -1).
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='mean')

    def forward(self, logits, targets):
        """
        Args:
            logits (Tensor): Raw model outputs of shape (Batch, 1, H, W)
            targets (Tensor): Ground truth labels of shape (Batch, H, W) or (Batch, 1, H, W)
        """
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)  # Match shape (Batch, 1, H, W)
            
        # Create boolean mask of valid pixels (where label >= 0)
        valid_mask = (targets >= 0)
        
        if valid_mask.sum() == 0:
            # Avoid division by zero if an entire tile is invalid
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
            
        # Select only valid logits and target values
        valid_logits = logits[valid_mask]
        valid_targets = targets[valid_mask].float()
        
        loss = self.bce(valid_logits, valid_targets)
        return loss


def compute_flood_metrics(logits, targets, threshold=0.5):
    """
    Calculates Intersection over Union (IoU) and F1 Score (Dice Coefficient)
    specifically for the FLOOD class (label = 1), ignoring invalid pixels (label < 0).

    Args:
        logits (Tensor): Model output logits of shape (Batch, 1, H, W)
        targets (Tensor): Ground truth labels of shape (Batch, H, W)
        threshold (float): Probability threshold for predicting flood (default: 0.5)

    Returns:
        dict: {'iou': float, 'f1': float, 'valid_pixels': int}
    """
    with torch.no_grad():
        # Convert raw logits to probabilities via Sigmoid, then threshold to binary predictions (0 or 1)
        probs = torch.sigmoid(logits).squeeze(1)  # Shape: (Batch, H, W)
        preds = (probs > threshold).long()        # Shape: (Batch, H, W)

        # Identify valid pixels (ignore -1 label pixels)
        valid_mask = (targets >= 0)

        # Filter predictions and ground truth targets to valid pixels
        valid_preds = preds[valid_mask]
        valid_targets = targets[valid_mask]

        # Calculate True Positives, False Positives, False Negatives for FLOOD class (label == 1)
        tp = torch.sum((valid_preds == 1) & (valid_targets == 1)).item()
        fp = torch.sum((valid_preds == 1) & (valid_targets == 0)).item()
        fn = torch.sum((valid_preds == 0) & (valid_targets == 1)).item()

        # Compute IoU and F1 (Dice) with small epsilon to prevent division by zero
        eps = 1e-7
        iou = tp / (tp + fp + fn + eps)
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn + eps)

        return {
            'iou': iou,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'valid_pixels': valid_mask.sum().item()
        }


def save_sample_predictions(image_tensor, gt_mask_tensor, pred_logit_tensor, sample_id, save_path="sample_prediction.png", mode="vv_vh"):
    """
    Saves a 3-panel visualization image for visual sanity checking:
    1. Input SAR image (Grayscale for VV/VH single-channel, False-Color RGB for VV+VH)
    2. Ground Truth Mask (Black = Land, Blue = Flood, Gray = Invalid)
    3. Model Prediction Mask (Black = Land, Blue = Flood)
    """
    sar_np = image_tensor.cpu().numpy()  # Shape: (C, 512, 512)

    # 1. Process SAR Image Visualization
    if mode in ['vv', 'vh']:
        sar_vis = sar_np[0]  # (512, 512) grayscale channel
        is_grayscale = True
        sar_title = f"SAR Input ({mode.upper()})\nID: {sample_id}"
    else:
        # VV normalized [0, 1] -> Red, VH normalized [0, 1] -> Green, VV/VH ratio -> Blue
        vv = sar_np[0]
        vh = sar_np[1]
        ratio = np.clip(vv / (vh + 1e-5), 0.0, 1.0)
        sar_vis = np.stack([vv, vh, ratio], axis=-1)  # (512, 512, 3)
        is_grayscale = False
        sar_title = f"SAR Composite (VV/VH)\nID: {sample_id}"

    # 2. Process Ground Truth Mask
    gt_np = gt_mask_tensor.cpu().numpy()  # (512, 512)
    gt_rgb = np.zeros((gt_np.shape[0], gt_np.shape[1], 3), dtype=np.float32)
    gt_rgb[gt_np == 0] = [0.1, 0.1, 0.1]    # Dark Gray / Land
    gt_rgb[gt_np == 1] = [0.0, 0.6, 1.0]    # Bright Blue / Flood
    gt_rgb[gt_np < 0]  = [0.5, 0.5, 0.5]    # Medium Gray / Invalid

    # 3. Process Model Prediction Mask
    prob_np = torch.sigmoid(pred_logit_tensor).squeeze().cpu().numpy()
    pred_binary = (prob_np > 0.5).astype(np.int32)
    pred_rgb = np.zeros((pred_binary.shape[0], pred_binary.shape[1], 3), dtype=np.float32)
    pred_rgb[pred_binary == 0] = [0.1, 0.1, 0.1]  # Dark Gray / Land
    pred_rgb[pred_binary == 1] = [0.0, 0.6, 1.0]  # Bright Blue / Flood

    # Create directory for save_path if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None

    # Create figure plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    if is_grayscale:
        axes[0].imshow(sar_vis, cmap='gray')
    else:
        axes[0].imshow(sar_vis)
    axes[0].set_title(sar_title)
    axes[0].axis('off')

    axes[1].imshow(gt_rgb)
    axes[1].set_title("Ground Truth Mask\n(Blue=Flood, Gray=Invalid)")
    axes[1].axis('off')

    axes[2].imshow(pred_rgb)
    axes[2].set_title("U-Net Prediction Mask\n(Blue=Flood)")
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved prediction visualization to '{save_path}'.")

