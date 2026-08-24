"""
Tile-Level Bootstrap Resampling for Confidence Interval Estimation
===================================================================

Computes 1,000-resample bootstrap confidence intervals (95% CI) for
In-Domain (Sen1Floods11) and Cross-Dataset (Kuro Siwo) segmentation metrics.
"""

import os
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.unet import SmallUNet
from data.dataset import Sen1Floods11Dataset


def run_tile_bootstrap(tiles: list[dict], n_boot: int = 1000, seed: int = 42) -> dict:
    """
    Performs tile-level bootstrap resampling with replacement.

    Args:
        tiles: List of dicts containing 'id', 'tp', 'fp', 'fn'
        n_boot: Number of bootstrap iterations (default: 1000)
        seed: Random seed for reproducibility (default: 42)

    Returns:
        Dict with mean, std, 95% CI bounds for IoU and F1
    """
    rng = np.random.default_rng(seed)
    n = len(tiles)
    tps = np.array([t['tp'] for t in tiles], dtype=np.float64)
    fps = np.array([t['fp'] for t in tiles], dtype=np.float64)
    fns = np.array([t['fn'] for t in tiles], dtype=np.float64)

    boot_ious = []
    boot_f1s = []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        sum_tp = tps[idx].sum()
        sum_fp = fps[idx].sum()
        sum_fn = fns[idx].sum()

        iou = sum_tp / (sum_tp + sum_fp + sum_fn + 1e-7)
        f1 = (2 * sum_tp) / (2 * sum_tp + sum_fp + sum_fn + 1e-7)
        boot_ious.append(iou)
        boot_f1s.append(f1)

    boot_ious = np.array(boot_ious)
    boot_f1s = np.array(boot_f1s)

    return {
        'n_tiles': n,
        'iou_point': tps.sum() / (tps.sum() + fps.sum() + fns.sum() + 1e-7),
        'iou_mean': float(np.mean(boot_ious)),
        'iou_std': float(np.std(boot_ious)),
        'iou_ci_low': float(np.percentile(boot_ious, 2.5)),
        'iou_ci_high': float(np.percentile(boot_ious, 97.5)),
        'f1_point': 2 * tps.sum() / (2 * tps.sum() + fps.sum() + fns.sum() + 1e-7),
        'f1_mean': float(np.mean(boot_f1s)),
        'f1_std': float(np.std(boot_f1s)),
        'f1_ci_low': float(np.percentile(boot_f1s, 2.5)),
        'f1_ci_high': float(np.percentile(boot_f1s, 97.5)),
    }


def main():
    # 1. Load Kuro Siwo 70 test tile metrics
    kuro_csv = "results/kuro_siwo_calibrated_metrics.csv"
    if not os.path.exists(kuro_csv):
        raise FileNotFoundError(f"Missing {kuro_csv}. Run fast_cross_eval.py first.")

    kuro_tiles = []
    with open(kuro_csv) as f:
        for row in csv.DictReader(f):
            kuro_tiles.append({
                'id': row['id'],
                'tp': int(row['tp']),
                'fp': int(row['fp']),
                'fn': int(row['fn']),
            })

    # 2. Load or Compute Sen1Floods11 test tile metrics
    sen1_csv = "results/sen1floods11_test_per_tile_metrics.csv"
    sen1_tiles = []
    if os.path.exists(sen1_csv):
        with open(sen1_csv) as f:
            for row in csv.DictReader(f):
                sen1_tiles.append({
                    'id': row['id'],
                    'tp': int(row['tp']),
                    'fp': int(row['fp']),
                    'fn': int(row['fn']),
                })
    else:
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        model = SmallUNet(in_channels=2, out_channels=1).to(device)
        ckpt = torch.load('flood_seg/results/checkpoints/baseline_vv_vh_best.pt',
                          map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
        model.eval()

        sen1_dataset = Sen1Floods11Dataset(split='test', mode='vv_vh')
        sen1_loader = DataLoader(sen1_dataset, batch_size=1, shuffle=False)

        with torch.no_grad():
            for i, (img, target) in enumerate(sen1_loader):
                img = img.to(device)
                logit = model(img)
                prob = torch.sigmoid(logit).squeeze(1).cpu()
                pred = (prob > 0.50).long()
                v = (target >= 0)
                vp, vt = pred[v], target[v]
                tp = int(((vp == 1) & (vt == 1)).sum())
                fp = int(((vp == 1) & (vt == 0)).sum())
                fn = int(((vp == 0) & (vt == 1)).sum())
                tile_id = getattr(sen1_dataset, 'samples', [f"tile_{i:03d}"])[i]
                sen1_tiles.append({'id': tile_id, 'tp': tp, 'fp': fp, 'fn': fn})

        os.makedirs("results", exist_ok=True)
        with open(sen1_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['id', 'iou', 'f1', 'tp', 'fp', 'fn'])
            w.writeheader()
            for t in sen1_tiles:
                d = t['tp'] + t['fp'] + t['fn'] + 1e-7
                w.writerow({'id': t['id'], 'iou': f"{t['tp']/d:.4f}",
                            'f1': f"{2*t['tp']/(2*t['tp']+t['fp']+t['fn']+1e-7):.4f}",
                            'tp': t['tp'], 'fp': t['fp'], 'fn': t['fn']})

    sen1_boot = run_tile_bootstrap(sen1_tiles, n_boot=1000, seed=42)
    kuro_boot = run_tile_bootstrap(kuro_tiles, n_boot=1000, seed=42)

    print("\n" + "=" * 78)
    print("  BOOTSTRAP RESAMPLING ANALYSIS (B = 1000 Resamples, 95% Confidence Intervals)")
    print("=" * 78)
    print(f"  Sen1Floods11 Test ({sen1_boot['n_tiles']} tiles, tau=0.50):")
    print(f"    IoU = {sen1_boot['iou_point']:.4f}  [95% CI: {sen1_boot['iou_ci_low']:.4f} - {sen1_boot['iou_ci_high']:.4f}]  (std: {sen1_boot['iou_std']:.4f})")
    print(f"    F1  = {sen1_boot['f1_point']:.4f}  [95% CI: {sen1_boot['f1_ci_low']:.4f} - {sen1_boot['f1_ci_high']:.4f}]  (std: {sen1_boot['f1_std']:.4f})")
    print("  " + "-" * 76)
    print(f"  Kuro Siwo Test ({kuro_boot['n_tiles']} disjoint tiles, tau*=0.05):")
    print(f"    IoU = {kuro_boot['iou_point']:.4f}  [95% CI: {kuro_boot['iou_ci_low']:.4f} - {kuro_boot['iou_ci_high']:.4f}]  (std: {kuro_boot['iou_std']:.4f})")
    print(f"    F1  = {kuro_boot['f1_point']:.4f}  [95% CI: {kuro_boot['f1_ci_low']:.4f} - {kuro_boot['f1_ci_high']:.4f}]  (std: {kuro_boot['f1_std']:.4f})")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
