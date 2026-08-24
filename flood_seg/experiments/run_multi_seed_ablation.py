"""
Multi-Seed Statistical Validation: MaskedBCE vs MaskedDiceBCE
============================================================
Evaluates 3 random seeds (42, 123, 2024) across 2 loss functions:
  - MaskedBCE
  - MaskedDiceBCE

On:
  1. Sen1Floods11 Official Test Set (67 tiles, tau=0.50)
  2. Kuro Siwo Disjoint Test Set (70 tiles, calibrated tau* per model)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats

workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
project_root = os.path.join(workspace_root, "flood_seg")
sys.path.insert(0, workspace_root)
sys.path.insert(0, project_root)

from flood_seg.data.dataset import Sen1Floods11Dataset
from flood_seg.models.unet import SmallUNet
from flood_seg.training.train import train
from flood_seg.evaluation.evaluate import evaluate_test
from flood_seg.utils.checkpoint import load_model_weights
from flood_seg.utils.seed import set_seed, get_device
from fast_cross_eval import process_webdataset_sample, run_padded_inference


def get_cached_dataloaders(batch_size=4, mode="vv_vh"):
    """Preloads Sen1Floods11 splits into RAM TensorDatasets."""
    splits = {}
    for s in ["train", "val", "test"]:
        ds = Sen1Floods11Dataset(split=s, mode=mode)
        all_imgs = []
        all_masks = []
        for i in range(len(ds)):
            img, mask = ds[i]
            all_imgs.append(img)
            all_masks.append(mask)
        imgs_t = torch.stack(all_imgs)
        masks_t = torch.stack(all_masks)
        splits[s] = (imgs_t, masks_t)
    return splits


def make_dataloaders_from_cache(cached_splits, seed=42, batch_size=4):
    """Creates PyTorch DataLoaders with a specific seed."""
    g = torch.Generator()
    g.manual_seed(seed)
    train_imgs, train_masks = cached_splits["train"]
    val_imgs, val_masks = cached_splits["val"]
    test_imgs, test_masks = cached_splits["test"]

    train_ds = TensorDataset(train_imgs, train_masks)
    val_ds = TensorDataset(val_imgs, val_masks)
    test_ds = TensorDataset(test_imgs, test_masks)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def evaluate_kuro_siwo_calibrated(model, processed_kuro, device, cal_split=0.30, split_seed=42):
    """
    Evaluates a model on Kuro Siwo using 30% calibration set to select tau*,
    then evaluates on the 70% disjoint test set.
    """
    all_probs = []
    all_targets = []

    for i in range(0, len(processed_kuro), 4):
        batch = processed_kuro[i:i+4]
        b_sar = torch.stack([p[0] for p in batch])
        b_gt = torch.stack([p[1] for p in batch])
        
        _, b_probs = run_padded_inference(model, b_sar, device)
        for j in range(b_sar.size(0)):
            all_probs.append(b_probs[j, 0].cpu().numpy())
            all_targets.append(b_gt[j].numpy())

    total_n = len(processed_kuro)
    n_cal = int(round(total_n * cal_split))
    
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(total_n)
    cal_idx = sorted(perm[:n_cal])
    test_idx = sorted(perm[n_cal:])

    thresholds = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    eps = 1e-7

    # 1. Select tau* on Calibration set ONLY
    best_cal_iou = -1.0
    best_tau = 0.50
    for tau in thresholds:
        tp = fp = fn = 0
        for idx in cal_idx:
            pred = (all_probs[idx] > tau).astype(np.int64)
            v = (all_targets[idx] >= 0)
            vp, vt = pred[v], all_targets[idx][v]
            tp += int(np.sum((vp == 1) & (vt == 1)))
            fp += int(np.sum((vp == 1) & (vt == 0)))
            fn += int(np.sum((vp == 0) & (vt == 1)))
        iou = tp / (tp + fp + fn + eps)
        if iou > best_cal_iou:
            best_cal_iou = iou
            best_tau = tau

    # 2. Evaluate on Disjoint Test Set at tau*
    tp = fp = fn = 0
    for idx in test_idx:
        pred = (all_probs[idx] > best_tau).astype(np.int64)
        v = (all_targets[idx] >= 0)
        vp, vt = pred[v], all_targets[idx][v]
        tp += int(np.sum((vp == 1) & (vt == 1)))
        fp += int(np.sum((vp == 1) & (vt == 0)))
        fn += int(np.sum((vp == 0) & (vt == 1)))

    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    f1 = (2 * tp) / (2 * tp + fp + fn + eps)

    return {
        "cal_best_tau": best_tau,
        "cal_best_iou": best_cal_iou,
        "test_tp": tp,
        "test_fp": fp,
        "test_fn": fn,
        "test_precision": p,
        "test_recall": r,
        "test_iou": iou,
        "test_f1": f1
    }


def main():
    device = get_device()
    print(f"=== Multi-Seed Statistical Loss Ablation Suite ===")
    print(f"Device: {device}")

    ckpt_dir = os.path.join(project_root, "results", "checkpoints")
    results_dir = os.path.join(workspace_root, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # 1. Preload Kuro Siwo dataset
    kuro_cache_path = os.path.join(results_dir, "kuro_100_preloaded.pt")
    raw_kuro_samples = torch.load(kuro_cache_path, weights_only=False)
    processed_kuro = [
        process_webdataset_sample(s, mode="vv_vh", target_mode="flood_only")
        for s in raw_kuro_samples
    ]
    processed_kuro = [p for p in processed_kuro if p is not None]
    print(f"✓ Kuro Siwo preloaded ({len(processed_kuro)} tiles)")

    # 2. Pre-cache Sen1Floods11 dataset into RAM
    print("[Preload] Pre-caching Sen1Floods11 VV+VH into RAM...")
    cached_splits = get_cached_dataloaders(batch_size=4, mode="vv_vh")
    print("✓ Sen1Floods11 cached.")

    # Matrix of 6 runs
    runs = [
        {"loss": "bce",      "loss_name": "MaskedBCE",     "seed": 42,   "ckpt": os.path.join(ckpt_dir, "baseline_vv_vh_best.pt")},
        {"loss": "bce",      "loss_name": "MaskedBCE",     "seed": 123,  "ckpt": os.path.join(ckpt_dir, "ablation_vv_vh_bce_seed123_best.pt")},
        {"loss": "bce",      "loss_name": "MaskedBCE",     "seed": 2024, "ckpt": os.path.join(ckpt_dir, "ablation_vv_vh_bce_seed2024_best.pt")},
        {"loss": "dice_bce", "loss_name": "MaskedDiceBCE", "seed": 42,   "ckpt": os.path.join(ckpt_dir, "ablation_vv_vh_dice_bce_best.pt")},
        {"loss": "dice_bce", "loss_name": "MaskedDiceBCE", "seed": 123,  "ckpt": os.path.join(ckpt_dir, "ablation_vv_vh_dice_bce_seed123_best.pt")},
        {"loss": "dice_bce", "loss_name": "MaskedDiceBCE", "seed": 2024, "ckpt": os.path.join(ckpt_dir, "ablation_vv_vh_dice_bce_seed2024_best.pt")},
    ]

    results = []

    for i, r in enumerate(runs, 1):
        loss_type = r["loss"]
        loss_name = r["loss_name"]
        seed = r["seed"]
        ckpt_path = r["ckpt"]
        print("\n" + "="*80)
        print(f"[{i}/6] RUN: {loss_name} | SEED: {seed}")
        print("="*80, flush=True)

        if device.type == 'mps':
            torch.mps.empty_cache()

        set_seed(seed)
        train_loader, val_loader, test_loader = make_dataloaders_from_cache(cached_splits, seed=seed, batch_size=4)

        if os.path.exists(ckpt_path):
            print(f"  → Checkpoint exists: {ckpt_path}. Loading weights directly...", flush=True)
            model = SmallUNet(in_channels=2, out_channels=1).to(device)
            load_model_weights(ckpt_path, model, device)
            model.eval()
        else:
            exp_name = f"ablation_vv_vh_{loss_type}_seed{seed}"
            print(f"  → Training fresh model (3 epochs, patience 3, seed {seed}, exp: {exp_name})...", flush=True)
            t0 = time.time()
            train_res = train(
                train_loader=train_loader,
                val_loader=val_loader,
                in_channels=2,
                epochs=3,
                learning_rate=1e-3,
                patience=3,
                device=device,
                checkpoint_dir=ckpt_dir,
                experiment_name=exp_name,
                loss_type=loss_type
            )
            saved_ckpt = train_res["checkpoint_path"]
            print(f"  ✓ Training completed in {time.time()-t0:.1f}s (Best Val IoU: {train_res['best_val_iou']:.4f})", flush=True)
            model = SmallUNet(in_channels=2, out_channels=1).to(device)
            load_model_weights(saved_ckpt, model, device)
            model.eval()

        # In-Domain Evaluation: Sen1Floods11
        print("  Evaluating Sen1Floods11 in-domain test set (tau=0.50)...", flush=True)
        sen1_metrics_list = evaluate_test(model, test_loader, device=device, thresholds=[0.50])
        sen1_res = sen1_metrics_list[0]
        sen1_iou = sen1_res["iou"]
        sen1_f1 = sen1_res["f1"]
        sen1_prec = sen1_res["precision"]
        sen1_rec = sen1_res["recall"]

        # Out-of-Domain Evaluation: Kuro Siwo
        print("  Evaluating Kuro Siwo zero-shot test set (recalibrating tau*)...", flush=True)
        kuro_res = evaluate_kuro_siwo_calibrated(model, processed_kuro, device=device, cal_split=0.30, split_seed=42)

        res_entry = {
            "loss_function": loss_name,
            "seed": seed,
            "sen1_iou": round(sen1_iou, 4),
            "sen1_f1": round(sen1_f1, 4),
            "sen1_prec": round(sen1_prec, 4),
            "sen1_rec": round(sen1_rec, 4),
            "kuro_cal_tau": round(kuro_res["cal_best_tau"], 2),
            "kuro_test_iou": round(kuro_res["test_iou"], 4),
            "kuro_test_f1": round(kuro_res["test_f1"], 4),
            "kuro_test_prec": round(kuro_res["test_precision"], 4),
            "kuro_test_rec": round(kuro_res["test_recall"], 4),
            "gen_gap_iou": round(sen1_iou - kuro_res["test_iou"], 4)
        }
        results.append(res_entry)

        print(f"  ✓ Summary: Sen1 IoU = {sen1_iou:.4f} | Kuro tau* = {kuro_res['cal_best_tau']:.2f} | Kuro IoU = {kuro_res['test_iou']:.4f} (Gap: {sen1_iou - kuro_res['test_iou']:+.4f})", flush=True)

    df_res = pd.DataFrame(results)
    out_csv = os.path.join(results_dir, "multi_seed_loss_ablation.csv")
    out_csv_dup = os.path.join(project_root, "results", "multi_seed_loss_ablation.csv")
    df_res.to_csv(out_csv, index=False)
    df_res.to_csv(out_csv_dup, index=False)
    print(f"\n✓ Saved 6-run results table to {out_csv}")

    # -------------------------------------------------------------------------
    # Statistical Analysis
    # -------------------------------------------------------------------------
    bce_df = df_res[df_res["loss_function"] == "MaskedBCE"]
    dice_df = df_res[df_res["loss_function"] == "MaskedDiceBCE"]

    bce_sen1_iou = bce_df["sen1_iou"].values
    dice_sen1_iou = dice_df["sen1_iou"].values

    bce_kuro_iou = bce_df["kuro_test_iou"].values
    dice_kuro_iou = dice_df["kuro_test_iou"].values

    # Welch's t-test
    t_sen1, p_sen1 = stats.ttest_ind(bce_sen1_iou, dice_sen1_iou, equal_var=False)
    t_kuro, p_kuro = stats.ttest_ind(bce_kuro_iou, dice_kuro_iou, equal_var=False)

    # Cohen's d
    def cohen_d(x, y):
        nx, ny = len(x), len(y)
        dof = nx + ny - 2
        pool_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / dof)
        return (np.mean(x) - np.mean(y)) / pool_std if pool_std > 0 else 0.0

    d_sen1 = cohen_d(bce_sen1_iou, dice_sen1_iou)
    d_kuro = cohen_d(bce_kuro_iou, dice_kuro_iou)

    print("\n" + "="*80)
    print(" MULTI-SEED STATISTICAL SUMMARY (N=3 SEEDS PER LOSS)")
    print("="*80)
    print(f"Sen1Floods11 (In-Domain, tau=0.50):")
    print(f"  MaskedBCE     : {np.mean(bce_sen1_iou):.4f} ± {np.std(bce_sen1_iou, ddof=1):.4f} (Runs: {bce_sen1_iou})")
    print(f"  MaskedDiceBCE : {np.mean(dice_sen1_iou):.4f} ± {np.std(dice_sen1_iou, ddof=1):.4f} (Runs: {dice_sen1_iou})")
    print(f"  Inter-Loss Gap: {np.mean(bce_sen1_iou) - np.mean(dice_sen1_iou):+.4f} IoU | Cohen's d: {d_sen1:.2f} | Welch t={t_sen1:.2f} (p={p_sen1:.4f})")
    print("-" * 80)
    print(f"Kuro Siwo (Zero-Shot, Calibrated tau*):")
    print(f"  MaskedBCE     : {np.mean(bce_kuro_iou):.4f} ± {np.std(bce_kuro_iou, ddof=1):.4f} (Runs: {bce_kuro_iou})")
    print(f"  MaskedDiceBCE : {np.mean(dice_kuro_iou):.4f} ± {np.std(dice_kuro_iou, ddof=1):.4f} (Runs: {dice_kuro_iou})")
    print(f"  Inter-Loss Gap: {np.mean(bce_kuro_iou) - np.mean(dice_kuro_iou):+.4f} IoU | Cohen's d: {d_kuro:.2f} | Welch t={t_kuro:.2f} (p={p_kuro:.4f})")
    print("="*80)

    stats_summary = {
        "sen1": {
            "bce_mean": float(np.mean(bce_sen1_iou)),
            "bce_std": float(np.std(bce_sen1_iou, ddof=1)),
            "dice_mean": float(np.mean(dice_sen1_iou)),
            "dice_std": float(np.std(dice_sen1_iou, ddof=1)),
            "gap": float(np.mean(bce_sen1_iou) - np.mean(dice_sen1_iou)),
            "cohen_d": float(d_sen1),
            "p_value": float(p_sen1)
        },
        "kuro": {
            "bce_mean": float(np.mean(bce_kuro_iou)),
            "bce_std": float(np.std(bce_kuro_iou, ddof=1)),
            "dice_mean": float(np.mean(dice_kuro_iou)),
            "dice_std": float(np.std(dice_kuro_iou, ddof=1)),
            "gap": float(np.mean(bce_kuro_iou) - np.mean(dice_kuro_iou)),
            "cohen_d": float(d_kuro),
            "p_value": float(p_kuro)
        }
    }
    with open(os.path.join(results_dir, "multi_seed_stats_summary.json"), "w") as f:
        json.dump(stats_summary, f, indent=2)
    print("✓ Saved summary JSON to results/multi_seed_stats_summary.json")


if __name__ == "__main__":
    main()
