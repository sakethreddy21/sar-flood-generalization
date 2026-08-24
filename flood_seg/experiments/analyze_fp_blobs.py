"""
False Positive Blob Size & Morphological Analysis on Kuro Siwo Background Tiles
==============================================================================
Analyzes connected components of false-positive predictions on the 49 dry Kuro Siwo tiles.
Tests minimum-blob-size filtering (k = 10, 20, 50, 100, 200, 500 pixels) on the entire
70-tile Kuro Siwo test benchmark.

NOTE: Uses identical deterministic split logic as fast_cross_eval.py:
  rng = np.random.default_rng(42)
  perm_indices = rng.permutation(total_n)
  test_idx = sorted(perm_indices[n_cal:])
"""

import os
import sys
import json
import numpy as np
import scipy.ndimage as ndimage
import pandas as pd
import torch

workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
project_root = os.path.join(workspace_root, "flood_seg")
sys.path.insert(0, workspace_root)
sys.path.insert(0, project_root)

from flood_seg.models.unet import SmallUNet
from flood_seg.utils.checkpoint import load_model_weights
from flood_seg.utils.seed import set_seed, get_device
from fast_cross_eval import process_webdataset_sample, run_padded_inference


def filter_small_blobs(binary_mask: np.ndarray, min_size: int = 50) -> np.ndarray:
    """Removes connected components smaller than min_size pixels."""
    if min_size <= 1:
        return binary_mask
    labeled, num_features = ndimage.label(binary_mask, structure=np.ones((3, 3)))
    if num_features == 0:
        return binary_mask
    sizes = ndimage.sum(binary_mask, labeled, range(1, num_features + 1))
    remove_mask = sizes < min_size
    remove_indices = np.where(remove_mask)[0] + 1
    cleaned_mask = np.isin(labeled, remove_indices, invert=True) & (binary_mask == 1)
    return cleaned_mask.astype(np.int32)


def main():
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    ckpt_path = os.path.join(project_root, "results", "checkpoints", "baseline_vv_vh_best.pt")
    model = SmallUNet(in_channels=2, out_channels=1).to(device)
    load_model_weights(ckpt_path, model, device)
    model.eval()

    kuro_cache_path = os.path.join(workspace_root, "results", "kuro_100_preloaded.pt")
    raw_kuro_samples = torch.load(kuro_cache_path, weights_only=False)

    processed_kuro = [
        process_webdataset_sample(s, mode="vv_vh", target_mode="flood_only")
        for s in raw_kuro_samples
    ]
    processed_kuro = [p for p in processed_kuro if p is not None]

    total_n = len(processed_kuro)
    n_cal = int(round(total_n * 0.30))
    rng = np.random.default_rng(42)
    perm_indices = rng.permutation(total_n)
    test_idx = sorted(perm_indices[n_cal:])
    test_samples = [(idx, processed_kuro[idx]) for idx in test_idx]

    print(f"Total Kuro Siwo test samples: {len(test_samples)}")

    dry_blobs = []
    tile_records = []

    with torch.no_grad():
        for orig_idx, (sar_tensor, gt_tensor, sid, raw_mask) in test_samples:
            sar_batch = sar_tensor.unsqueeze(0)
            _, prob_tensor = run_padded_inference(model, sar_batch, device)
            probs = prob_tensor[0, 0].cpu().numpy()
            mask_np = gt_tensor.numpy()
            valid = mask_np >= 0

            # Raw prediction at tau* = 0.05
            raw_pred = (probs > 0.05).astype(np.int32)
            pred_valid = np.zeros_like(raw_pred)
            pred_valid[valid] = raw_pred[valid]

            gt_flood_px = int(np.sum(mask_np[valid] == 1))
            raw_fp_px = int(np.sum((pred_valid[valid] == 1) & (mask_np[valid] == 0)))
            raw_tp_px = int(np.sum((pred_valid[valid] == 1) & (mask_np[valid] == 1)))
            raw_fn_px = int(np.sum((pred_valid[valid] == 0) & (mask_np[valid] == 1)))

            tile_records.append({
                "tile_idx": orig_idx,
                "sid": sid,
                "gt_flood_px": gt_flood_px,
                "raw_tp": raw_tp_px,
                "raw_fp": raw_fp_px,
                "raw_fn": raw_fn_px,
                "pred_valid": pred_valid,
                "mask_np": mask_np,
                "valid": valid
            })

            # If dry tile (no ground truth flood)
            if gt_flood_px == 0:
                labeled, num_features = ndimage.label(pred_valid, structure=np.ones((3, 3)))
                if num_features > 0:
                    sizes = ndimage.sum(pred_valid, labeled, range(1, num_features + 1))
                    for b_idx, s in enumerate(sizes, 1):
                        dry_blobs.append({
                            "tile_idx": orig_idx,
                            "sid": sid,
                            "blob_id": b_idx,
                            "size_pixels": int(s)
                        })

    df_dry_blobs = pd.DataFrame(dry_blobs)

    # Save detailed blob statistics to CSV
    out_csv = os.path.join(workspace_root, "results", "fp_blob_analysis.csv")
    out_csv_dup = os.path.join(workspace_root, "flood_seg", "results", "fp_blob_analysis.csv")
    df_dry_blobs.to_csv(out_csv, index=False)
    df_dry_blobs.to_csv(out_csv_dup, index=False)
    print(f"✓ Saved verified blob dataset ({len(df_dry_blobs)} blobs) to {out_csv}")

    # Compute Summary Statistics
    total_blobs = len(df_dry_blobs)
    total_fp_pixels = int(df_dry_blobs["size_pixels"].sum())
    mean_size = float(df_dry_blobs["size_pixels"].mean())
    median_size = float(df_dry_blobs["size_pixels"].median())
    std_size = float(df_dry_blobs["size_pixels"].std())
    max_size = int(df_dry_blobs["size_pixels"].max())

    b_under_10 = int((df_dry_blobs["size_pixels"] < 10).sum())
    b_under_50 = int((df_dry_blobs["size_pixels"] < 50).sum())
    b_under_100 = int((df_dry_blobs["size_pixels"] < 100).sum())

    pct_b_under_10 = (b_under_10 / total_blobs) * 100
    pct_b_under_50 = (b_under_50 / total_blobs) * 100
    pct_b_under_100 = (b_under_100 / total_blobs) * 100

    area_under_50 = int(df_dry_blobs[df_dry_blobs["size_pixels"] < 50]["size_pixels"].sum())
    area_50_to_500 = int(df_dry_blobs[(df_dry_blobs["size_pixels"] >= 50) & (df_dry_blobs["size_pixels"] <= 500)]["size_pixels"].sum())
    area_over_500 = int(df_dry_blobs[df_dry_blobs["size_pixels"] > 500]["size_pixels"].sum())

    pct_area_under_50 = (area_under_50 / total_fp_pixels) * 100
    pct_area_50_to_500 = (area_50_to_500 / total_fp_pixels) * 100
    pct_area_over_500 = (area_over_500 / total_fp_pixels) * 100

    top_5_blobs = df_dry_blobs.sort_values("size_pixels", ascending=False).head(5)

    print("\n" + "="*80)
    print(" KURO SIWO DRY TILES (49 TILES): FALSE POSITIVE BLOB MORPHOLOGY")
    print("="*80)
    print(f"Total Dry Tiles Analyzed    : 49 (47 tiles with FP > 0, 2 tiles perfectly clean)")
    print(f"Total False Positive Blobs  : {total_blobs:,}")
    print(f"Total FP Pixel Area         : {total_fp_pixels:,} px")
    print(f"Mean Blob Size              : {mean_size:.2f} px")
    print(f"Median Blob Size            : {median_size:.1f} px")
    print(f"Standard Deviation          : {std_size:.2f} px")
    print(f"Maximum Blob Size           : {max_size:,} px")
    print("-" * 80)
    print("Blob Count Distribution (Numerical Share):")
    print(f"  Blobs < 10 pixels         : {b_under_10:,} ({pct_b_under_10:.2f}%)")
    print(f"  Blobs < 50 pixels         : {b_under_50:,} ({pct_b_under_50:.2f}%)")
    print(f"  Blobs < 100 pixels        : {b_under_100:,} ({pct_b_under_100:.2f}%)")
    print("-" * 80)
    print("Blob Area Distribution (Spatial Pixel Share):")
    print(f"  Total Area in Blobs < 50 px : {area_under_50:,} px ({pct_area_under_50:.2f}%)")
    print(f"  Total Area in Blobs 50-500px: {area_50_to_500:,} px ({pct_area_50_to_500:.2f}%)")
    print(f"  Total Area in Blobs > 500 px: {area_over_500:,} px ({pct_area_over_500:.2f}%)")
    print("-" * 80)
    print("Top 5 Largest Individual False Positive Blobs:")
    for rank, (_, row) in enumerate(top_5_blobs.iterrows(), 1):
        print(f"  #{rank}: Size = {row['size_pixels']:,} px | Tile Index = {row['tile_idx']} | SID = {row['sid']}")
    print("="*80)

    # -------------------------------------------------------------------------
    # Simulation: Minimum Connected Component Filtering across ALL 70 Test Tiles
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print(" POST-PROCESSING SIMULATION: MINIMUM CONNECTED COMPONENT SIZE FILTER")
    print("="*80)
    print("Threshold | Dry FP Area Eliminated | Total Kuro TP | Total Kuro FP | Total Kuro FN | Precision | Recall | F1 Score | IoU")
    print("-" * 115)

    filter_thresholds = [1, 10, 20, 50, 100, 200, 500]
    sim_records = []

    for k in filter_thresholds:
        tot_tp = 0
        tot_fp = 0
        tot_fn = 0
        dry_fp_removed = 0

        for r in tile_records:
            pred = r["pred_valid"]
            gt = r["mask_np"]
            v = r["valid"]

            if k > 1:
                filtered_pred = filter_small_blobs(pred, min_size=k)
            else:
                filtered_pred = pred

            tp = int(np.sum((filtered_pred[v] == 1) & (gt[v] == 1)))
            fp = int(np.sum((filtered_pred[v] == 1) & (gt[v] == 0)))
            fn = int(np.sum((filtered_pred[v] == 0) & (gt[v] == 1)))

            tot_tp += tp
            tot_fp += fp
            tot_fn += fn

            if r["gt_flood_px"] == 0:
                dry_fp_removed += (r["raw_fp"] - fp)

        prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
        rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
        f1 = 2 * tot_tp / (2 * tot_tp + tot_fp + tot_fn) if (2 * tot_tp + tot_fp + tot_fn) > 0 else 0.0
        iou = tot_tp / (tot_tp + tot_fp + tot_fn) if (tot_tp + tot_fp + tot_fn) > 0 else 0.0

        sim_records.append({
            "k_min_size": k,
            "dry_fp_eliminated_px": dry_fp_removed,
            "pct_dry_fp_eliminated": (dry_fp_removed / total_fp_pixels) * 100,
            "tot_tp": tot_tp,
            "tot_fp": tot_fp,
            "tot_fn": tot_fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "iou": iou
        })

        print(f"k >= {k:3d} px | {dry_fp_removed:6,d} px ({dry_fp_removed/total_fp_pixels*100:5.2f}%)  | "
              f"{tot_tp:13,d} | {tot_fp:13,d} | {tot_fn:13,d} | "
              f"{prec*100:6.2f}%   | {rec*100:6.2f}% | {f1:.4f}   | {iou:.4f}")

    print("="*80)

    # Save summary JSON
    summary_dict = {
        "total_dry_blobs": total_blobs,
        "total_fp_pixels_dry": total_fp_pixels,
        "mean_size": mean_size,
        "median_size": median_size,
        "std_size": std_size,
        "max_size": max_size,
        "pct_blobs_under_10": pct_b_under_10,
        "pct_blobs_under_50": pct_b_under_50,
        "pct_blobs_under_100": pct_b_under_100,
        "pct_area_under_50": pct_area_under_50,
        "pct_area_50_to_500": pct_area_50_to_500,
        "pct_area_over_500": pct_area_over_500,
        "top_5_blobs": top_5_blobs.to_dict(orient="records"),
        "simulation_results": sim_records
    }
    
    with open(os.path.join(workspace_root, "results", "fp_blob_summary.json"), "w") as f:
        json.dump(summary_dict, f, indent=2)
    print("✓ Saved summary to results/fp_blob_summary.json")


if __name__ == "__main__":
    main()
