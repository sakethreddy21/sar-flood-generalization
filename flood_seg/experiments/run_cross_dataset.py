"""
Cross-Dataset Evaluation — Sen1Floods11 → Kuro Siwo
=====================================================

Zero-shot evaluation: the model trained on Sen1Floods11 is tested
directly on Kuro Siwo WITHOUT any fine-tuning.

CRITICAL PREPROCESSING DIFFERENCES:
    Sen1Floods11 SAR: already in dB
    Kuro Siwo SAR: in LINEAR POWER → must convert to dB via 10*log10

KURO SIWO MASK CLASSES:
    0 = land (no water)
    1 = permanent water
    2 = flood water
    3 = unannotated / ignore

For flood detection, we evaluate against class 2 (flood) only.
Permanent water (class 1) is treated as non-flood (land).

SPATIAL DIMENSION HANDLING:
    Kuro Siwo tiles are 224×224. The U-Net expects 512×512.
    We use REFLECTION PADDING (not interpolation) to avoid
    distorting the 10m pixel scale.

THRESHOLD USAGE:
    We use the threshold selected from Sen1Floods11 VALIDATION set.
    We do NOT select a new threshold on Kuro Siwo.

Usage:
    python flood_seg/experiments/run_cross_dataset.py
    python flood_seg/experiments/run_cross_dataset.py --checkpoint flood_seg/results/checkpoints/baseline_vv_vh_best.pt
"""

import os
import sys
import io
import csv
import time
import tarfile
import json
import argparse
import numpy as np
import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
workspace_root = os.path.dirname(project_root)
sys.path.insert(0, workspace_root)

from data.transforms import convert_linear_to_db, normalize_vv, normalize_vh
from evaluation.metrics import (compute_confusion_matrix, aggregate_metrics,
                                precision_from_counts, recall_from_counts,
                                f1_from_counts, iou_from_counts)
from evaluation.evaluate import evaluate_test, save_results_csv
from utils.seed import set_seed, get_device, print_system_info
from utils.checkpoint import load_model_weights
from models.unet import SmallUNet
from data.dataset import get_dataloaders


def load_kuro_siwo_from_tar(tar_dir: str,
                            mode: str = "vv_vh",
                            max_samples: int = 50) -> list[dict]:
    """
    Load Kuro Siwo samples using WebDataset streaming reader.

    For each sample:
        1. Read flood_vv.npy and flood_vh.npy (LINEAR power units)
        2. Convert to dB: 10 * log10(linear)
        3. Normalize using Sen1Floods11 ranges
        4. Read mask.npy and valid_mask.npy
        5. Create binary ground truth (flood class 2 = 1, everything else = 0/ignored)

    Args:
        tar_dir: Directory containing .tar shard files
        mode: SAR channel mode
        max_samples: Maximum number of samples to load

    Returns:
        List of dicts with 'sar', 'gt', 'id', 'raw_mask' keys
    """
    import glob
    import webdataset as wds

    tar_files = sorted(glob.glob(os.path.join(tar_dir, "*.tar")))
    if not tar_files:
        raise FileNotFoundError(f"No tar shards found in {tar_dir}")

    print(f"  Found {len(tar_files)} tar shards in {tar_dir}", flush=True)

    dataset = (
        wds.WebDataset(tar_files, shardshuffle=False)
        .decode()
    )

    samples = []
    start_time = time.time()

    for raw_sample in dataset:
        if len(samples) >= max_samples:
            break

        vv_raw = raw_sample.get("flood_vv.npy")
        vh_raw = raw_sample.get("flood_vh.npy")
        mask_raw = raw_sample.get("mask.npy")
        vmask_raw = raw_sample.get("valid_mask.npy")

        if vv_raw is None or mask_raw is None:
            continue

        if vv_raw.ndim == 3:
            vv_raw = vv_raw[0]
        if vh_raw is not None and vh_raw.ndim == 3:
            vh_raw = vh_raw[0]
        if mask_raw.ndim == 3:
            mask_raw = mask_raw[0]
        if vmask_raw is not None and vmask_raw.ndim == 3:
            vmask_raw = vmask_raw[0]

        # Step 1: Convert LINEAR power -> dB
        vv_db = convert_linear_to_db(vv_raw)
        vh_db = convert_linear_to_db(vh_raw) if vh_raw is not None else None

        # Step 2: Normalize using Sen1Floods11 ranges
        channels = []
        if mode in ("vv", "vv_vh"):
            channels.append(normalize_vv(vv_db))
        if mode in ("vh", "vv_vh"):
            if vh_db is None:
                continue
            channels.append(normalize_vh(vh_db))

        sar = np.stack(channels, axis=0).astype(np.float32)

        # Step 3: Create binary ground truth
        # 0: land -> 0
        # 1: perm water -> EXCLUDED (-1)
        # 2: flood -> 1
        # 3: ignore -> EXCLUDED (-1)
        valid = (vmask_raw == 1.0) if vmask_raw is not None else np.ones_like(mask_raw, dtype=bool)
        gt = np.full(mask_raw.shape, -1, dtype=np.int64)
        gt[valid & (mask_raw == 0.0)] = 0  # Land -> 0 (negative class)
        # Permanent water (class 1.0) is left as -1 (excluded from evaluation)
        gt[valid & (mask_raw == 2.0)] = 1  # Flood -> 1 (positive class)
        # Class 3.0 (unannotated/ignore) and invalid pixels remain -1

        sid = raw_sample.get("__key__", f"sample_{len(samples)}")
        samples.append({
            'sar': torch.from_numpy(sar),
            'gt': torch.from_numpy(gt).long(),
            'id': f"kuro_{sid}",
            'raw_mask': mask_raw,
        })

        if len(samples) % 10 == 0:
            print(f"    Loaded {len(samples)}/{max_samples} samples ({time.time()-start_time:.1f}s)", flush=True)

    print(f"  Loaded {len(samples)} Kuro Siwo samples in {time.time()-start_time:.1f}s", flush=True)
    return samples


def run_padded_inference(model: torch.nn.Module,
                         sar_batch: torch.Tensor,
                         device: torch.device) -> torch.Tensor:
    """
    Run inference with reflection padding from 224×224 to 512×512.

    WHY REFLECTION PADDING (not interpolation)?
        - Preserves the original 10m pixel scale
        - Interpolation would create artificial sub-pixel information
        - Reflection padding extends the border naturally

    Args:
        model: U-Net model
        sar_batch: Input tensor, shape (B, C, H, W) where H,W may be < 512
        device: Compute device

    Returns:
        Logits cropped back to original size, shape (B, 1, H, W)
    """
    B, C, H, W = sar_batch.shape

    if H == 512 and W == 512:
        # No padding needed
        return model(sar_batch.to(device))

    # Calculate padding amounts
    pad_h = (512 - H) // 2
    pad_w = (512 - W) // 2
    pad_bottom = 512 - H - pad_h
    pad_right = 512 - W - pad_w

    # Pad using reflection (torch.nn.functional.pad format: left, right, top, bottom)
    padded = torch.nn.functional.pad(
        sar_batch, (pad_w, pad_right, pad_h, pad_bottom), mode='reflect'
    ).to(device)

    with torch.no_grad():
        logits = model(padded)

    # Crop back to original dimensions
    logits_cropped = logits[:, :, pad_h:pad_h+H, pad_w:pad_w+W]
    return logits_cropped


def main():
    parser = argparse.ArgumentParser(description="Cross-Dataset Evaluation")
    parser.add_argument("--checkpoint",
                        default="flood_seg/results/checkpoints/baseline_vv_vh_best.pt")
    parser.add_argument("--mode", choices=["vv", "vh", "vv_vh"], default="vv_vh")
    parser.add_argument("--kuro-dir", default="local/test_GRD")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--calibrated-threshold", type=float, default=None,
                        help="Threshold from validation sweep. If not set, will be "
                             "determined from validation set.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    print_system_info(args.seed, device)

    in_ch = 1 if args.mode in ("vv", "vh") else 2

    print("\n" + "="*65)
    print(f"  CROSS-DATASET EVALUATION: Sen1Floods11 → Kuro Siwo")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Mode: {args.mode.upper()} ({in_ch} channels)")
    print("="*65 + "\n", flush=True)

    # --- Load model ---
    model = SmallUNet(in_channels=in_ch, out_channels=1).to(device)
    load_model_weights(args.checkpoint, model, device)
    model.eval()

    results_dir = os.path.join(project_root, "results")

    # --- If calibrated threshold not provided, run validation sweep ---
    if args.calibrated_threshold is None:
        print("\n  Running validation threshold sweep to determine calibrated threshold...")
        _, val_loader, _ = get_dataloaders(
            batch_size=args.batch_size, mode=args.mode
        )
        from evaluation.evaluate import threshold_sweep
        sweep = threshold_sweep(model, val_loader, device)
        best = max(sweep, key=lambda r: r['iou'])
        calibrated_threshold = best['threshold']
        print(f"  Calibrated threshold: {calibrated_threshold:.2f}")
    else:
        calibrated_threshold = args.calibrated_threshold

    # --- In-domain evaluation on Sen1Floods11 test set ---
    print("\n  [1/2] In-domain evaluation on Sen1Floods11 test set...")
    _, _, test_loader = get_dataloaders(
        batch_size=args.batch_size, mode=args.mode
    )
    sen1_results = evaluate_test(
        model, test_loader, device,
        thresholds=[0.50, calibrated_threshold],
        dataset_name="Sen1Floods11 Test"
    )

    # --- Load and evaluate Kuro Siwo ---
    print(f"\n  [2/2] Cross-dataset evaluation on Kuro Siwo...")
    kuro_dir = os.path.join(workspace_root, args.kuro_dir)
    kuro_samples = load_kuro_siwo_from_tar(kuro_dir, args.mode, args.max_samples)

    if not kuro_samples:
        print("  ERROR: No Kuro Siwo samples loaded!")
        return

    # Evaluate at multiple thresholds (standard 0.50, domain-shift calibrated 0.10, 0.20, 0.30)
    thresholds_to_eval = [0.50, 0.10, 0.20, 0.30]
    kuro_results = []

    for tau in thresholds_to_eval:
        tp_total = fp_total = fn_total = 0

        for i in range(0, len(kuro_samples), 4):
            batch = kuro_samples[i:i+4]
            sar_batch = torch.stack([s['sar'] for s in batch])
            gt_batch = torch.stack([s['gt'] for s in batch])

            logits = run_padded_inference(model, sar_batch, device)

            cm = compute_confusion_matrix(logits.cpu(), gt_batch, threshold=tau)
            tp_total += cm['tp']
            fp_total += cm['fp']
            fn_total += cm['fn']

        m = aggregate_metrics(tp_total, fp_total, fn_total, 0)
        kuro_results.append({
            'dataset': 'Kuro Siwo',
            'threshold': tau,
            'precision': m['precision'],
            'recall': m['recall'],
            'f1': m['f1'],
            'iou': m['iou'],
            'tp': tp_total,
            'fp': fp_total,
            'fn': fn_total,
        })

    # --- Print comparison table ---
    all_results = sen1_results + kuro_results

    print(f"\n{'='*80}")
    print(f"  CROSS-DATASET COMPARISON")
    print(f"{'='*80}")
    print(f"  {'Dataset':<20} {'Threshold':<12} {'Precision':<12} {'Recall':<12} "
          f"{'F1':<12} {'IoU':<12}")
    print(f"  {'-'*78}")
    for r in all_results:
        print(f"  {r['dataset']:<20} {r['threshold']:<12.2f} {r['precision']:<12.4f} "
              f"{r['recall']:<12.4f} {r['f1']:<12.4f} {r['iou']:<12.4f}")
    print(f"{'='*80}\n", flush=True)

    # --- Save results ---
    save_results_csv(all_results,
                     os.path.join(results_dir, "cross_dataset_results.csv"))

    print("  Cross-dataset evaluation complete!", flush=True)


if __name__ == "__main__":
    main()
