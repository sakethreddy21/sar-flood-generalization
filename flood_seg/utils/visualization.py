"""
Visualization Utilities — Qualitative Segmentation Analysis
============================================================

Creates 6-panel visualizations for each test sample:

    Panel 1: VV channel (grayscale)
    Panel 2: VH channel (grayscale)
    Panel 3: Ground truth mask
    Panel 4: Predicted flood probability (continuous heatmap)
    Panel 5: Binary prediction (thresholded)
    Panel 6: Error map (TP / FP / FN color-coded)

The error map is the most informative panel because it shows
WHERE the model fails:
    - Green = True Positive (correctly detected flood)
    - Red = False Positive (incorrectly predicted flood)
    - Blue = False Negative (missed flood)
    - Dark gray = True Negative (correctly predicted land)
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def create_error_map(prediction: np.ndarray,
                     ground_truth: np.ndarray) -> np.ndarray:
    """
    Create an RGB error map showing TP, FP, FN, TN.

    Args:
        prediction: Binary prediction array (0 or 1), shape (H, W)
        ground_truth: Ground truth array (-1, 0, or 1), shape (H, W)

    Returns:
        RGB image array, shape (H, W, 3), float32 in [0, 1]
    """
    H, W = prediction.shape
    error_rgb = np.zeros((H, W, 3), dtype=np.float32)

    valid = ground_truth >= 0

    # True Positive: predicted flood AND actually flood → GREEN
    tp_mask = valid & (prediction == 1) & (ground_truth == 1)
    error_rgb[tp_mask] = [0.2, 0.8, 0.2]

    # False Positive: predicted flood BUT actually land → RED
    fp_mask = valid & (prediction == 1) & (ground_truth == 0)
    error_rgb[fp_mask] = [0.9, 0.2, 0.2]

    # False Negative: predicted land BUT actually flood → BLUE
    fn_mask = valid & (prediction == 0) & (ground_truth == 1)
    error_rgb[fn_mask] = [0.2, 0.4, 0.9]

    # True Negative: predicted land AND actually land → DARK GRAY
    tn_mask = valid & (prediction == 0) & (ground_truth == 0)
    error_rgb[tn_mask] = [0.15, 0.15, 0.15]

    # Invalid pixels → MEDIUM GRAY
    error_rgb[~valid] = [0.5, 0.5, 0.5]

    return error_rgb


def create_gt_visualization(ground_truth: np.ndarray) -> np.ndarray:
    """
    Create an RGB visualization of the ground truth mask.

    Colors:
        Land (0): Dark gray
        Flood (1): Bright blue
        Invalid (-1): Medium gray
    """
    H, W = ground_truth.shape
    gt_rgb = np.zeros((H, W, 3), dtype=np.float32)

    gt_rgb[ground_truth == 0] = [0.15, 0.15, 0.15]     # Land
    gt_rgb[ground_truth == 1] = [0.0, 0.55, 1.0]        # Flood (blue)
    gt_rgb[ground_truth < 0]  = [0.5, 0.5, 0.5]         # Invalid

    return gt_rgb


def create_prediction_visualization(prediction: np.ndarray) -> np.ndarray:
    """
    Create an RGB visualization of binary prediction.

    Colors:
        Predicted land (0): Dark gray
        Predicted flood (1): Bright blue
    """
    H, W = prediction.shape
    pred_rgb = np.zeros((H, W, 3), dtype=np.float32)

    pred_rgb[prediction == 0] = [0.15, 0.15, 0.15]
    pred_rgb[prediction == 1] = [0.0, 0.55, 1.0]

    return pred_rgb


def visualize_sample(image: torch.Tensor,
                     mask: torch.Tensor,
                     logits: torch.Tensor,
                     threshold: float = 0.5,
                     mode: str = "vv_vh",
                     save_path: str | None = None,
                     sample_idx: int = 0) -> None:
    """
    Create a 6-panel visualization for a single test sample.

    Args:
        image: Input SAR tensor, shape (C, H, W), normalized [0, 1]
        mask: Ground truth, shape (H, W), values {-1, 0, 1}
        logits: Model output logits, shape (1, H, W) or (H, W)
        threshold: Decision threshold for binary prediction
        mode: Channel mode ("vv", "vh", "vv_vh")
        save_path: Path to save the figure (None = display)
        sample_idx: Sample index for the title
    """
    image_np = image.cpu().numpy()
    mask_np = mask.cpu().numpy()

    # Logits → probabilities → binary prediction
    if logits.dim() == 3:
        logits = logits.squeeze(0)
    prob_np = torch.sigmoid(logits).cpu().numpy()
    pred_np = (prob_np > threshold).astype(np.int32)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Panel 1: VV channel
    if mode in ("vv", "vv_vh"):
        vv = image_np[0]
        axes[0, 0].imshow(vv, cmap='gray', vmin=0, vmax=1)
        axes[0, 0].set_title("VV Channel", fontsize=13)
    else:
        axes[0, 0].text(0.5, 0.5, "N/A", ha='center', va='center', fontsize=16,
                        transform=axes[0, 0].transAxes)
        axes[0, 0].set_title("VV Channel (not used)", fontsize=13)
    axes[0, 0].axis('off')

    # Panel 2: VH channel
    if mode in ("vh", "vv_vh"):
        vh_idx = 1 if mode == "vv_vh" else 0
        vh = image_np[vh_idx]
        axes[0, 1].imshow(vh, cmap='gray', vmin=0, vmax=1)
        axes[0, 1].set_title("VH Channel", fontsize=13)
    else:
        axes[0, 1].text(0.5, 0.5, "N/A", ha='center', va='center', fontsize=16,
                        transform=axes[0, 1].transAxes)
        axes[0, 1].set_title("VH Channel (not used)", fontsize=13)
    axes[0, 1].axis('off')

    # Panel 3: Ground truth
    gt_rgb = create_gt_visualization(mask_np)
    axes[0, 2].imshow(gt_rgb)
    axes[0, 2].set_title("Ground Truth\n(Blue=Flood, Gray=Invalid)", fontsize=13)
    axes[0, 2].axis('off')

    # Panel 4: Predicted probability
    im = axes[1, 0].imshow(prob_np, cmap='inferno', vmin=0, vmax=1)
    axes[1, 0].set_title("Predicted Flood Probability", fontsize=13)
    axes[1, 0].axis('off')
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)

    # Panel 5: Binary prediction
    pred_rgb = create_prediction_visualization(pred_np)
    axes[1, 1].imshow(pred_rgb)
    axes[1, 1].set_title(f"Binary Prediction (τ={threshold:.2f})", fontsize=13)
    axes[1, 1].axis('off')

    # Panel 6: Error map
    error_rgb = create_error_map(pred_np, mask_np)
    axes[1, 2].imshow(error_rgb)
    axes[1, 2].set_title("Error Map\n[TP:Green, FP:Red, FN:Blue, TN:Dark]", fontsize=13)
    axes[1, 2].axis('off')

    plt.suptitle(f"Sample {sample_idx} | Mode: {mode.upper()} | Threshold: {threshold:.2f}",
                 fontsize=15, fontweight='bold')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    Saved visualization: {save_path}")

    plt.close()


@torch.no_grad()
def visualize_test_samples(model: torch.nn.Module,
                           dataloader,
                           device: torch.device,
                           threshold: float = 0.5,
                           mode: str = "vv_vh",
                           num_samples: int = 5,
                           save_dir: str = "flood_seg/results/visualizations",
                           experiment_name: str = "baseline") -> None:
    """
    Generate 6-panel visualizations for multiple test samples.

    Args:
        model: Trained model
        dataloader: Test data loader
        device: Compute device
        threshold: Decision threshold
        mode: Channel mode
        num_samples: Number of samples to visualize
        save_dir: Directory to save figures
        experiment_name: Name prefix for saved files
    """
    model.eval()
    count = 0

    print(f"\n  Generating {num_samples} test visualizations...", flush=True)

    for images, masks in dataloader:
        images_dev = images.to(device)
        logits = model(images_dev)

        for i in range(images.size(0)):
            if count >= num_samples:
                return

            save_path = os.path.join(save_dir,
                                     f"{experiment_name}_sample_{count+1:02d}.png")
            visualize_sample(
                image=images[i],
                mask=masks[i],
                logits=logits[i],
                threshold=threshold,
                mode=mode,
                save_path=save_path,
                sample_idx=count + 1,
            )
            count += 1

    print(f"  → Generated {count} visualizations in {save_dir}", flush=True)
