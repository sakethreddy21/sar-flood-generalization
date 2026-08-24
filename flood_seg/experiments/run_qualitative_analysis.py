"""
Qualitative Failure-Case Analysis
==================================
Identifies the 5 WORST and 5 BEST flood segmentation test tiles for:
  1. Sen1Floods11 Test Set (in-domain, tau=0.50)
  2. Kuro Siwo Disjoint Test Set (zero-shot, tau*=0.05)

Generates 6-panel visualizations (VV, VH, Ground Truth, Probability Heatmap,
Binary Prediction, Error Map) for all 20 selected cases.
"""

import os
import sys
import json
import shutil
import numpy as np
import torch
import matplotlib.pyplot as plt

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
workspace_root = os.path.dirname(project_root)
sys.path.insert(0, workspace_root)

from data.dataset import Sen1Floods11Dataset
from models.unet import SmallUNet
from utils.checkpoint import load_model_weights
from utils.seed import set_seed, get_device
from utils.visualization import create_error_map, create_gt_visualization, create_prediction_visualization
from fast_cross_eval import process_webdataset_sample, run_padded_inference


def compute_tile_metrics(pred_bin: np.ndarray, target: np.ndarray):
    """Computes TP, FP, FN, TN, IoU, F1 for a single tile, ignoring -1 pixels."""
    valid = target >= 0
    p = pred_bin[valid]
    t = target[valid]

    tp = int(np.sum((p == 1) & (t == 1)))
    fp = int(np.sum((p == 1) & (t == 0)))
    fn = int(np.sum((p == 0) & (t == 1)))
    tn = int(np.sum((p == 0) & (t == 0)))
    gt_flood = int(np.sum(t == 1))
    pred_flood = int(np.sum(p == 1))

    denom_iou = tp + fp + fn
    denom_f1 = 2 * tp + fp + fn
    iou = float(tp / denom_iou) if denom_iou > 0 else 0.0
    f1 = float(2 * tp / denom_f1) if denom_f1 > 0 else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "iou": iou, "f1": f1,
        "gt_flood": gt_flood, "pred_flood": pred_flood
    }


def visualize_tile(image_np: np.ndarray,
                   mask_np: np.ndarray,
                   prob_np: np.ndarray,
                   threshold: float,
                   metrics: dict,
                   dataset_name: str,
                   rank_type: str,
                   rank_idx: int,
                   save_paths: list):
    """
    Creates and saves a publication-grade 6-panel visualization figure.
    """
    pred_np = (prob_np > threshold).astype(np.int32)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=150)

    # Panel 1: VV Channel
    axes[0, 0].imshow(image_np[0], cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title("Panel 1: VV Polarization (SAR Backscatter)", fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    # Panel 2: VH Channel
    axes[0, 1].imshow(image_np[1], cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title("Panel 2: VH Polarization (Cross-Polarized)", fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')

    # Panel 3: Ground Truth
    gt_rgb = create_gt_visualization(mask_np)
    axes[0, 2].imshow(gt_rgb)
    axes[0, 2].set_title("Panel 3: Ground Truth (Blue=Flood, Gray=Masked)", fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')

    # Panel 4: Predicted Probability
    im = axes[1, 0].imshow(prob_np, cmap='inferno', vmin=0, vmax=1)
    axes[1, 0].set_title("Panel 4: Model Probability Heatmap [0, 1]", fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    cbar = plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    # Panel 5: Binary Prediction
    pred_rgb = create_prediction_visualization(pred_np)
    axes[1, 1].imshow(pred_rgb)
    axes[1, 1].set_title(f"Panel 5: Binary Mask (Threshold τ = {threshold:.2f})", fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')

    # Panel 6: Error Map
    error_rgb = create_error_map(pred_np, mask_np)
    axes[1, 2].imshow(error_rgb)
    axes[1, 2].set_title("Panel 6: Error Map [TP:Green, FP:Red, FN:Blue]", fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')

    title_str = (
        f"{dataset_name} — {rank_type.upper()} #{rank_idx} | "
        f"Tile IoU: {metrics['iou']:.4f} | F1: {metrics['f1']:.4f} | "
        f"TP: {metrics['tp']:,} | FP: {metrics['fp']:,} | FN: {metrics['fn']:,} | "
        f"GT Flood: {metrics['gt_flood']:,} px"
    )
    plt.suptitle(title_str, fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    for p in save_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        plt.savefig(p, bbox_inches='tight')
        print(f"  ✓ Saved: {p}")

    plt.close(fig)


def main():
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    # Output directories
    out_ws_dir = os.path.join(workspace_root, "results", "failure_analysis")
    out_art_dir = "/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis"
    os.makedirs(out_ws_dir, exist_ok=True)
    os.makedirs(out_art_dir, exist_ok=True)

    # 1. Load Baseline Model
    ckpt_path = os.path.join(project_root, "results", "checkpoints", "baseline_vv_vh_best.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(workspace_root, "flood_seg", "results", "checkpoints", "baseline_vv_vh_best.pt")
    
    print(f"Loading checkpoint: {ckpt_path}")
    model = SmallUNet(in_channels=2, out_channels=1).to(device)
    load_model_weights(ckpt_path, model, device)
    model.eval()

    # -------------------------------------------------------------------------
    # 2. Evaluate Sen1Floods11 Official Test Set (67 Tiles, tau=0.50)
    # -------------------------------------------------------------------------
    print("\nEvaluating Sen1Floods11 Test Set (67 tiles)...")
    sen1_dataset = Sen1Floods11Dataset(split="test", mode="vv_vh")
    sen1_results = []

    with torch.no_grad():
        for i in range(len(sen1_dataset)):
            img_tensor, mask_tensor = sen1_dataset[i]
            img_batch = img_tensor.unsqueeze(0).to(device)
            logits = model(img_batch).squeeze(0).squeeze(0)
            probs = torch.sigmoid(logits).cpu().numpy()
            img_np = img_tensor.numpy()
            mask_np = mask_tensor.numpy()
            
            pred_bin = (probs > 0.50).astype(np.int32)
            m = compute_tile_metrics(pred_bin, mask_np)
            m.update({
                "idx": i,
                "dataset": "Sen1Floods11",
                "tau": 0.50,
                "img_np": img_np,
                "mask_np": mask_np,
                "prob_np": probs
            })
            sen1_results.append(m)

    # -------------------------------------------------------------------------
    # 3. Evaluate Kuro Siwo Disjoint Test Set (70 Tiles, tau*=0.05)
    # -------------------------------------------------------------------------
    print("\nEvaluating Kuro Siwo Disjoint Test Set (70 tiles, tau*=0.05)...")
    kuro_cache_path = os.path.join(workspace_root, "results", "kuro_100_preloaded.pt")
    raw_kuro_samples = torch.load(kuro_cache_path, weights_only=False)
    
    processed_kuro = [
        process_webdataset_sample(s, mode="vv_vh", target_mode="flood_only")
        for s in raw_kuro_samples
    ]
    processed_kuro = [p for p in processed_kuro if p is not None]
    
    # 30% calibration (30 tiles) / 70% test (70 tiles) split with seed 42
    np.random.seed(42)
    indices = np.random.permutation(len(processed_kuro))
    n_cal = int(round(len(processed_kuro) * 0.30))
    test_indices = indices[n_cal:]
    test_samples = [processed_kuro[idx] for idx in test_indices]

    kuro_results = []
    with torch.no_grad():
        for i, (sar_tensor, gt_tensor, sid, raw_mask) in enumerate(test_samples):
            sar_batch = sar_tensor.unsqueeze(0)
            _, prob_tensor = run_padded_inference(model, sar_batch, device)
            probs = prob_tensor[0, 0].cpu().numpy()
            img_np = sar_tensor.numpy()
            mask_np = gt_tensor.numpy()

            pred_bin = (probs > 0.05).astype(np.int32)
            m = compute_tile_metrics(pred_bin, mask_np)
            m.update({
                "idx": int(test_indices[i]),
                "sid": sid,
                "test_seq": i,
                "dataset": "KuroSiwo",
                "tau": 0.05,
                "img_np": img_np,
                "mask_np": mask_np,
                "prob_np": probs
            })
            kuro_results.append(m)

    # -------------------------------------------------------------------------
    # 4. Selection: 5 Worst & 5 Best per Dataset
    # -------------------------------------------------------------------------
    # For meaningful failure analysis on flood segmentation, filter for tiles with active flood (gt_flood >= 100 px)
    sen1_flooded = [r for r in sen1_results if r["gt_flood"] >= 100]
    sen1_flooded.sort(key=lambda r: r["iou"])
    sen1_worst_5 = sen1_flooded[:5]
    sen1_best_5 = sorted(sen1_flooded, key=lambda r: r["iou"], reverse=True)[:5]

    kuro_flooded = [r for r in kuro_results if r["gt_flood"] >= 100]
    kuro_flooded.sort(key=lambda r: r["iou"])
    kuro_worst_5 = kuro_flooded[:5]
    kuro_best_5 = sorted(kuro_flooded, key=lambda r: r["iou"], reverse=True)[:5]

    print("\n" + "="*80)
    print(" SELECTED TILES FOR QUALITATIVE VISUALIZATION")
    print("="*80)
    
    selected_manifest = []

    def export_group(group, ds_name, rank_type):
        for rank, item in enumerate(group, 1):
            fname = f"{ds_name.lower()}_{rank_type}_{rank}_idx{item['idx']:03d}_iou{item['iou']:.4f}.png"
            ws_path = os.path.join(out_ws_dir, fname)
            art_path = os.path.join(out_art_dir, fname)

            visualize_tile(
                image_np=item["img_np"],
                mask_np=item["mask_np"],
                prob_np=item["prob_np"],
                threshold=item["tau"],
                metrics=item,
                dataset_name=ds_name,
                rank_type=rank_type,
                rank_idx=rank,
                save_paths=[ws_path, art_path]
            )

            manifest_entry = {
                "dataset": ds_name,
                "rank_type": rank_type,
                "rank": rank,
                "tile_idx": item["idx"],
                "iou": item["iou"],
                "f1": item["f1"],
                "tp": item["tp"],
                "fp": item["fp"],
                "fn": item["fn"],
                "tn": item["tn"],
                "gt_flood": item["gt_flood"],
                "pred_flood": item["pred_flood"],
                "filename": fname,
                "workspace_path": ws_path,
                "artifact_path": art_path,
            }
            selected_manifest.append(manifest_entry)

    print("\n--- Sen1Floods11 Worst 5 ---")
    export_group(sen1_worst_5, "Sen1Floods11", "worst")

    print("\n--- Sen1Floods11 Best 5 ---")
    export_group(sen1_best_5, "Sen1Floods11", "best")

    print("\n--- Kuro Siwo Worst 5 ---")
    export_group(kuro_worst_5, "KuroSiwo", "worst")

    print("\n--- Kuro Siwo Best 5 ---")
    export_group(kuro_best_5, "KuroSiwo", "best")

    # Save Manifest JSON
    manifest_json_path = os.path.join(workspace_root, "results", "failure_analysis_manifest.json")
    with open(manifest_json_path, "w") as f:
        # Strip numpy arrays for JSON serialization
        json.dump(selected_manifest, f, indent=2)
    print(f"\n✓ Saved manifest to {manifest_json_path}")


if __name__ == "__main__":
    main()
