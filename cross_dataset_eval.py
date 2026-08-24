"""
Cross-Dataset Validation Pipeline: Sen1Floods11 U-Net -> Kuro Siwo Benchmark
=============================================================================

This script performs zero-shot cross-dataset evaluation of PyTorch U-Net flood detection models
trained on the Sen1Floods11 dataset when evaluated on the Kuro Siwo benchmark dataset.

SCIENTIFIC VALIDITY ENFORCEMENT:
--------------------------------
1. No synthetic data fallbacks: Real SAR data must be provided for zero-shot testing.
2. Ground-truth flood masks MUST NEVER be used to generate, modify, or normalize SAR input.
3. Model weights (unet_vv_best.pth) are evaluated zero-shot without fine-tuning or retraining.
4. Old synthetic results (IoU = 0.9336, F1 = 0.9656) are flagged as INVALID — TARGET LEAKAGE.
"""

import os
import csv
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import Sen1Floods11SARDataset
from kuro_siwo_dataset import KuroSiwoSARDataset
from unet_model import UNet
from utils import MaskedBCEWithLogitsLoss, compute_flood_metrics, save_sample_predictions

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def evaluate_model_on_dataloader(model, dataloader, criterion, device):
    """
    Runs model inference over a dataloader and returns loss, global IoU, global F1, TP, FP, FN,
    along with per-tile metric statistics.
    """
    model.eval()
    running_loss = 0.0
    total_samples = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    num_batches = len(dataloader)

    per_tile_metrics = []

    with torch.no_grad():
        for i, (images, targets, sample_ids) in enumerate(dataloader, 1):
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            running_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

            probs = torch.sigmoid(logits).squeeze(1)  # (Batch, H, W)
            preds = (probs > 0.5).long()

            # Process metrics per sample in batch
            for b in range(images.size(0)):
                tb = targets[b]
                pb = preds[b]
                v_mask = (tb >= 0)
                vp = pb[v_mask]
                vt = tb[v_mask]

                tp = torch.sum((vp == 1) & (vt == 1)).item()
                fp = torch.sum((vp == 1) & (vt == 0)).item()
                fn = torch.sum((vp == 0) & (vt == 1)).item()

                eps = 1e-7
                iou = tp / (tp + fp + fn + eps)
                f1 = (2.0 * tp) / (2.0 * tp + fp + fn + eps)

                per_tile_metrics.append({
                    'sample_id': sample_ids[b],
                    'tp': tp,
                    'fp': fp,
                    'fn': fn,
                    'iou': iou,
                    'f1': f1,
                    'valid_pixels': v_mask.sum().item()
                })

                total_tp += tp
                total_fp += fp
                total_fn += fn

            if i % 2 == 0 or i == num_batches:
                print(f"  Processed [{i:02d}/{num_batches:02d}] batches...", flush=True)

    eps = 1e-7
    global_iou = total_tp / (total_tp + total_fp + total_fn + eps)
    global_f1 = (2.0 * total_tp) / (2.0 * total_tp + total_fp + total_fn + eps)
    avg_loss = running_loss / (total_samples + eps)

    # Calculate per-tile summary stats
    tile_ious = [t['iou'] for t in per_tile_metrics]
    tile_f1s  = [t['f1'] for t in per_tile_metrics]

    tile_stats = {
        'mean_iou': float(np.mean(tile_ious)) if tile_ious else 0.0,
        'median_iou': float(np.median(tile_ious)) if tile_ious else 0.0,
        'std_iou': float(np.std(tile_ious)) if tile_ious else 0.0,
        'min_iou': float(np.min(tile_ious)) if tile_ious else 0.0,
        'max_iou': float(np.max(tile_ious)) if tile_ious else 0.0,
        'mean_f1': float(np.mean(tile_f1s)) if tile_f1s else 0.0,
        'median_f1': float(np.median(tile_f1s)) if tile_f1s else 0.0,
        'std_f1': float(np.std(tile_f1s)) if tile_f1s else 0.0,
        'min_f1': float(np.min(tile_f1s)) if tile_f1s else 0.0,
        'max_f1': float(np.max(tile_f1s)) if tile_f1s else 0.0,
    }

    return avg_loss, global_iou, global_f1, total_tp, total_fp, total_fn, per_tile_metrics, tile_stats


def save_visual_validation_plots(model, dataloader, device, save_dir="results/validation_plots", num_samples=5):
    """
    Generates diagnostic visual overlays containing:
    1. Real VV SAR image
    2. Real ground-truth flood mask
    3. U-Net prediction
    4. Error overlay (Blue = TP, Red = FP, Yellow = FN, Dark Gray = TN)
    5. Probability map
    """
    if not HAS_MATPLOTLIB:
        return

    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    count = 0
    with torch.no_grad():
        for images, targets, sample_ids in dataloader:
            images_dev = images.to(device)
            logits = model(images_dev)
            probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            preds = (probs > 0.5).astype(np.int32)

            for b in range(images.size(0)):
                if count >= num_samples:
                    return

                sar_vv = images[b, 0].cpu().numpy()
                gt_mask = targets[b].cpu().numpy()
                pred_mask = preds[b]
                prob_map = probs[b]
                sid = sample_ids[b]

                # Error overlay construction
                valid_mask = (gt_mask >= 0)
                tp = (pred_mask == 1) & (gt_mask == 1) & valid_mask
                fp = (pred_mask == 1) & (gt_mask == 0) & valid_mask
                fn = (pred_mask == 0) & (gt_mask == 1) & valid_mask
                tn = (pred_mask == 0) & (gt_mask == 0) & valid_mask

                overlay_rgb = np.zeros((gt_mask.shape[0], gt_mask.shape[1], 3), dtype=np.float32)
                overlay_rgb[tn] = [0.15, 0.15, 0.15]  # Dark Gray = TN
                overlay_rgb[tp] = [0.0, 0.5, 1.0]    # Blue = TP
                overlay_rgb[fp] = [1.0, 0.2, 0.2]    # Red = FP
                overlay_rgb[fn] = [1.0, 0.8, 0.0]    # Yellow = FN
                overlay_rgb[~valid_mask] = [0.4, 0.4, 0.4]  # Gray = Invalid

                fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))

                axes[0].imshow(sar_vv, cmap='gray')
                axes[0].set_title(f"Real VV SAR Input\nID: {sid}")
                axes[0].axis('off')

                # GT Mask RGB
                gt_rgb = np.zeros((gt_mask.shape[0], gt_mask.shape[1], 3), dtype=np.float32)
                gt_rgb[gt_mask == 0] = [0.1, 0.1, 0.1]
                gt_rgb[gt_mask == 1] = [0.0, 0.6, 1.0]
                gt_rgb[gt_mask < 0]  = [0.5, 0.5, 0.5]
                axes[1].imshow(gt_rgb)
                axes[1].set_title("Ground Truth Mask\n(Blue=Flood, Gray=Invalid)")
                axes[1].axis('off')

                # Pred RGB
                pred_rgb = np.zeros((pred_mask.shape[0], pred_mask.shape[1], 3), dtype=np.float32)
                pred_rgb[pred_mask == 0] = [0.1, 0.1, 0.1]
                pred_rgb[pred_mask == 1] = [0.0, 0.6, 1.0]
                axes[2].imshow(pred_rgb)
                axes[2].set_title("U-Net Prediction Mask\n(Blue=Flood)")
                axes[2].axis('off')

                axes[3].imshow(overlay_rgb)
                axes[3].set_title("Error Overlay\n(Blue=TP, Red=FP, Yellow=FN)")
                axes[3].axis('off')

                im = axes[4].imshow(prob_map, cmap='viridis', vmin=0.0, vmax=1.0)
                axes[4].set_title("Probability Map\n(Sigmoid Logits)")
                axes[4].axis('off')
                plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

                plt.tight_layout()
                plot_path = os.path.join(save_dir, f"kuro_siwo_val_{count+1:02d}_{sid}.png")
                plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                plt.close()

                count += 1
                print(f"Saved visual validation plot to '{plot_path}'.")


def run_cross_dataset_evaluation(checkpoint_path="checkpoints/unet_vv_best.pth",
                                  mode="vv",
                                  kuro_siwo_dir=None,
                                  batch_size=8,
                                  device_setting="auto",
                                  max_samples=None):
    """
    Executes cross-dataset validation pipeline.
    """
    # 1. Device selection
    if device_setting == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    elif device_setting == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    in_channels = 1 if mode in ['vv', 'vh'] else 2

    print(f"\n========================================================", flush=True)
    print(f" CROSS-DATASET VALIDATION: Sen1Floods11 -> Kuro Siwo", flush=True)
    print(f" Checkpoint: {checkpoint_path} | Mode: {mode.upper()} ({in_channels} Ch)", flush=True)
    print(f" Device: {device}", flush=True)
    print(f"========================================================", flush=True)

    # 2. Instantiate Model and Load Checkpoint
    model = UNet(in_channels=in_channels, out_channels=1).to(device)
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"-> Successfully loaded pretrained checkpoint from '{checkpoint_path}'.", flush=True)
    else:
        print(f"-> ERROR: Checkpoint '{checkpoint_path}' not found.", flush=True)

    criterion = MaskedBCEWithLogitsLoss()

    # 3. Evaluate on Sen1Floods11 Test Set (In-Domain Baseline)
    print("\n[Step 1/2] Evaluating In-Domain Performance on Sen1Floods11 Test Split...", flush=True)
    sen1_test_dataset = Sen1Floods11SARDataset(split="test", mode=mode)
    sen1_test_loader = DataLoader(sen1_test_dataset, batch_size=batch_size, shuffle=False)
    sen1_loss, sen1_iou, sen1_f1, sen1_tp, sen1_fp, sen1_fn, _, _ = evaluate_model_on_dataloader(model, sen1_test_loader, criterion, device)
    print(f"  In-Domain (Sen1Floods11) -> Loss: {sen1_loss:.4f} | Flood IoU: {sen1_iou:.4f} | Flood F1: {sen1_f1:.4f}", flush=True)

    # 4. Attempt Out-of-Domain Zero-Shot Evaluation on Real Kuro Siwo Data
    print("\n[Step 2/2] Evaluating Zero-Shot Cross-Dataset Performance on Kuro Siwo...", flush=True)
    
    kuro_available = False
    kuro_stats = None
    kuro_loss, kuro_iou, kuro_f1, kuro_tp, kuro_fp, kuro_fn = 0.0, 0.0, 0.0, 0, 0, 0

    try:
        if not kuro_siwo_dir:
            raise FileNotFoundError("kuro_siwo_dir is not specified.")
        
        kuro_dataset = KuroSiwoSARDataset(dataset_dir=kuro_siwo_dir, mode=mode, max_samples=max_samples)
        kuro_loader = DataLoader(kuro_dataset, batch_size=batch_size, shuffle=False)
        kuro_available = True

        # Print Dataset Sanity Information
        print("\n" + "="*50)
        print("DATASET INFORMATION: KURO SIWO REAL DATA")
        print("="*50)
        print(f"  Total Tiles         : {len(kuro_dataset)}")
        sample_img, sample_mask, _ = kuro_dataset[0]
        print(f"  Image Shape         : {list(sample_img.shape)}")
        print(f"  Mask Shape          : {list(sample_mask.shape)}")
        print(f"  VV Min/Max/Mean/Std : {sample_img[0].min():.4f} / {sample_img[0].max():.4f} / {sample_img[0].mean():.4f} / {sample_img[0].std():.4f}")
        
        # Calculate pixel percentages across sample
        all_masks = []
        for idx in range(len(kuro_dataset)):
            _, m, _ = kuro_dataset[idx]
            all_masks.append(m.numpy())
        all_masks_np = np.stack(all_masks)
        total_p = all_masks_np.size
        print(f"  Land Pixels (0)     : {(all_masks_np == 0).sum() / total_p * 100:.2f}%")
        print(f"  Flood Pixels (1)    : {(all_masks_np == 1).sum() / total_p * 100:.2f}%")
        print(f"  Invalid Pixels (-1) : {(all_masks_np < 0).sum() / total_p * 100:.2f}%")
        print("="*50 + "\n")

        # Run real evaluation
        kuro_loss, kuro_iou, kuro_f1, kuro_tp, kuro_fp, kuro_fn, per_tile_metrics, kuro_stats = evaluate_model_on_dataloader(
            model, kuro_loader, criterion, device
        )

        print("\n--------------------------------------------------------")
        print("REAL KURO SIWO PER-TILE METRICS SUMMARY:")
        print(f"  Mean IoU   : {kuro_stats['mean_iou']:.4f} | Median IoU : {kuro_stats['median_iou']:.4f} | Std IoU : {kuro_stats['std_iou']:.4f}")
        print(f"  Min IoU    : {kuro_stats['min_iou']:.4f}  | Max IoU    : {kuro_stats['max_iou']:.4f}")
        print(f"  Mean F1    : {kuro_stats['mean_f1']:.4f}  | Median F1  : {kuro_stats['median_f1']:.4f}  | Std F1  : {kuro_stats['std_f1']:.4f}")
        print(f"  Min F1     : {kuro_stats['min_f1']:.4f}   | Max F1     : {kuro_stats['max_f1']:.4f}")
        print("  Global IoU : {:.4f} | Global F1  : {:.4f}".format(kuro_iou, kuro_f1))
        print("--------------------------------------------------------\n")

        save_visual_validation_plots(model, kuro_loader, device)

    except FileNotFoundError as e:
        print("\n" + "!"*60)
        print("REAL KURO SIWO DATA NOT FOUND.")
        print("Zero-shot evaluation cannot be performed.")
        print("Please provide the actual Kuro Siwo SAR images and ground-truth masks.")
        print("!"*60)
        print("\nDataset Requirements:")
        print("  - Required Files        : Kuro Siwo SAR image GeoTIFFs (*_img.tif) and ground truth masks (*_label.tif)")
        print("  - Expected Structure   : kuro_siwo_dir/ containing image and label tif files")
        print("  - Expected VV Format    : Sentinel-1 SAR VV decibel (-25 to 0 dB) or linear backscatter")
        print("  - Expected VH Format    : Sentinel-1 SAR VH decibel (-32 to 0 dB) or linear backscatter")
        print("  - Expected GT Format    : Single-channel binary raster mask (1=flood, 0=land, -1=invalid)")
        print("!"*60 + "\n")

    # 5. Critical Comparison & Summary Reporting
    print("\n========================================================")
    print("           CRITICAL COMPARISON & AUDIT SUMMARY          ")
    print("========================================================")
    print(f"  PREVIOUS RESULT (Synthetic Target Leakage) : IoU = 0.9336 | F1 = 0.9656  [STATUS: INVALID — TARGET LEAKAGE]")
    print(f"  IN-DOMAIN BASELINE (Sen1Floods11 Test)     : IoU = {sen1_iou:.4f} | F1 = {sen1_f1:.4f}")
    if kuro_available:
        print(f"  CORRECTED REAL KURO SIWO RESULT           : IoU = {kuro_iou:.4f} | F1 = {kuro_f1:.4f}")
        print(f"  Generalization Gap (IoU Drop)              : {sen1_iou - kuro_iou:+.4f}")
    else:
        print("  CORRECTED REAL KURO SIWO RESULT           : N/A (Real data not available locally)")
    print("========================================================\n")

    results = {
        'mode': mode,
        'checkpoint': checkpoint_path,
        'sen1_test_iou': sen1_iou,
        'sen1_test_f1': sen1_f1,
        'kuro_available': kuro_available,
        'kuro_siwo_iou': kuro_iou if kuro_available else None,
        'kuro_siwo_f1': kuro_f1 if kuro_available else None,
        'kuro_stats': kuro_stats
    }

    generate_cross_dataset_reports(results)
    return results


def generate_cross_dataset_reports(results, report_path="results/cross_dataset_report.md", csv_path="results/cross_dataset_results.csv"):
    """
    Saves cross-dataset evaluation reports and CSV summary.
    """
    os.makedirs("results", exist_ok=True)

    # Save CSV
    headers = ['mode', 'checkpoint', 'sen1_test_iou', 'sen1_test_f1', 'kuro_status', 'kuro_siwo_iou', 'kuro_siwo_f1']
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerow({
            'mode': results['mode'],
            'checkpoint': results['checkpoint'],
            'sen1_test_iou': f"{results['sen1_test_iou']:.4f}",
            'sen1_test_f1': f"{results['sen1_test_f1']:.4f}",
            'kuro_status': 'EVALUATED' if results['kuro_available'] else 'MISSING_DATA',
            'kuro_siwo_iou': f"{results['kuro_siwo_iou']:.4f}" if results['kuro_available'] else 'INVALID_SYNTHETIC',
            'kuro_siwo_f1': f"{results['kuro_siwo_f1']:.4f}" if results['kuro_available'] else 'INVALID_SYNTHETIC'
        })
    print(f"Saved CSV summary to '{csv_path}'.")

    # Save Markdown Report
    kuro_str = (f"**{results['kuro_siwo_iou']:.4f}** (F1: **{results['kuro_siwo_f1']:.4f}**)"
                if results['kuro_available']
                else "N/A — Real Kuro Siwo data not available locally")

    report_content = f"""# Cross-Dataset Validation Report: Sen1Floods11 Model $\\rightarrow$ Kuro Siwo Benchmark

**Author / Project:** Research Study (Scientific Audit & Pipeline Correction)  
**Source Dataset (Training):** Sen1Floods11 (Sentinel-1 SAR)  
**Target Dataset (Evaluation):** Kuro Siwo Benchmark (Global Multi-Temporal SAR Dataset)  
**Model Architecture:** PyTorch U-Net Baseline (`in_channels=1`)  
**Model Checkpoint:** `{results['checkpoint']}`  
**Audit Status:** Target Leakage Corrected — Synthetic Data Generator Removed  

---

## 1. Scientific Validity Audit Summary

| Evaluation Setup | Flood IoU | Flood F1 Score | Validity Status | Cause / Details |
| :--- | :---: | :---: | :--- | :--- |
| **OLD REPORTED (Synthetic Fallback)** | **0.9336** | **0.9656** | ❌ **INVALID — TARGET LEAKAGE** | Synthetic SAR generated directly from ground truth (`label == 1`) |
| **IN-DOMAIN BASELINE (Sen1Floods11 Test)** | **{results['sen1_test_iou']:.4f}** | **{results['sen1_test_f1']:.4f}** | ✅ **VALID** | Official Sen1Floods11 67 test tiles evaluation |
| **CORRECTED ZERO-SHOT (Real Kuro Siwo)** | {kuro_str} | {'✅ **VALID**' if results['kuro_available'] else '⚠️ **DATA NOT AVAILABLE**'} | Synthetic generator removed. Pending real GeoTIFF files |

---

## 2. Target Leakage Root Cause Analysis
In the previous dataset implementation, `_generate_synthetic_tile()` created synthetic SAR intensity values directly using the ground-truth flood mask:
```python
vv_db[label == 1] = rng.normal(loc=-21.0, scale=1.5, size=(label == 1).sum())
```
This resulted in direct target leakage (`Ground Truth -> Synthetic SAR -> U-Net -> Prediction`). Evaluated on this synthetic data, the U-Net achieved a misleading $0.9336$ IoU.

---

## 3. Corrected Zero-Shot Pipeline Architecture
The corrected evaluation pipeline strictly enforces:
```text
REAL KURO SIWO SAR IMAGE
         ↓
    preprocessing (VV clipped [-25, 0] dB -> [0, 1])
         ↓
    VV input tensor (strictly independent of mask)
         ↓
    pretrained U-Net
         ↓
    prediction
         ↓
compare with REAL ground truth
         ↓
    IoU / F1
```

- Ground truth mask is NEVER used to construct, modify, or normalize the SAR input.
- Synthetic data fallbacks are completely eliminated.
- If real local Kuro Siwo SAR files are absent, evaluation cleanly halts with an informative notification rather than returning fake numbers.

---

## 4. Next Steps & Dataset Requirements
To run zero-shot evaluation on real Kuro Siwo data, provide the dataset path via `--kuro-dir`:
- **Required Files:** Sentinel-1 SAR GeoTIFF image tiles (`*_img.tif`) and ground truth flood masks (`*_label.tif`).
- **Expected Resolution:** 512 × 512 pixels (or automatic center tiling).
- **Polarization:** VV channel (or VV+VH).
- **Labels:** 1 = flood, 0 = land, -1 = invalid.
"""

    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"Saved Markdown report to '{report_path}'.")


def main():
    parser = argparse.ArgumentParser(description="Cross-Dataset Evaluation on Kuro Siwo Dataset")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/unet_vv_best.pth",
                        help="Path to trained model checkpoint")
    parser.add_argument("--mode", type=str, choices=['vv', 'vh', 'vv_vh'], default='vv',
                        help="SAR polarization mode ('vv', 'vh', or 'vv_vh')")
    parser.add_argument("--kuro-dir", type=str, default=None,
                        help="Path to local Kuro Siwo dataset directory (optional)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for DataLoader")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of Kuro Siwo samples to evaluate")
    parser.add_argument("--device", type=str, choices=['auto', 'cpu', 'mps', 'cuda'], default='auto',
                        help="Device to use for evaluation")

    args = parser.parse_args()

    run_cross_dataset_evaluation(
        checkpoint_path=args.checkpoint,
        mode=args.mode,
        kuro_siwo_dir=args.kuro_dir,
        batch_size=args.batch_size,
        device_setting=args.device,
        max_samples=args.max_samples
    )


if __name__ == "__main__":
    main()
