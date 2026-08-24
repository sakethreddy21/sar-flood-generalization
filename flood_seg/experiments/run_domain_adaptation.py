"""
Milestone 7: Domain Adaptation & Generalization Gap Closure
============================================================
Lightweight Fine-Tuning of Sen1Floods11 Pre-trained Models
on Kuro Siwo Calibration Split (30 tiles) and Evaluation on
Held-Out Disjoint Test Split (70 tiles).

Protocol:
1. Strict zero data leakage: Fine-tuning and threshold calibration
   occur EXCLUSIVELY on the 30-tile calibration set.
2. The 70-tile Kuro Siwo test set is evaluated ONLY on the frozen models.
3. Multi-seed validation across Seeds 42, 123, 2024.
4. Comprehensive statistical evaluation: Mean ± Std, Cohen's d,
   Welch's t-test, and 1,000-resample tile-level bootstrap CIs.
"""

import os
import sys
import time
import json
import csv
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy import stats

workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
project_root = os.path.join(workspace_root, "flood_seg")
sys.path.insert(0, workspace_root)
sys.path.insert(0, project_root)

from flood_seg.data.dataset import Sen1Floods11Dataset
from flood_seg.models.unet import SmallUNet
from flood_seg.training.losses import MaskedBCEWithLogitsLoss
from flood_seg.evaluation.metrics import compute_confusion_matrix, aggregate_metrics
from flood_seg.utils.checkpoint import load_model_weights
from fast_cross_eval import process_webdataset_sample, run_padded_inference


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pad_to_512(sar_tensor, gt_tensor):
    C, H, W = sar_tensor.shape
    pad_h = (512 - H) // 2
    pad_w = (512 - W) // 2
    pad_bottom = 512 - H - pad_h
    pad_right = 512 - W - pad_w
    padded_sar = torch.nn.functional.pad(sar_tensor.unsqueeze(0), (pad_w, pad_right, pad_h, pad_bottom), mode='reflect').squeeze(0)
    padded_gt = torch.nn.functional.pad(gt_tensor.unsqueeze(0).unsqueeze(0), (pad_w, pad_right, pad_h, pad_bottom), mode='constant', value=-1).squeeze(0).squeeze(0)
    return padded_sar, padded_gt


@torch.no_grad()
def compute_probs_and_eval(model: nn.Module, samples_list: list, device: torch.device, tau: float = 0.50, batch_size: int = 8):
    """
    Batched inference with reflection padding for ultra-fast, leak-free evaluation.
    """
    model.eval()
    eps = 1e-7
    all_probs = []
    
    # 1. Batched forward passes
    for i in range(0, len(samples_list), batch_size):
        batch_items = samples_list[i:i+batch_size]
        b_sar = torch.stack([item["sar"] for item in batch_items]) # (B, 2, H, W)
        _, b_probs = run_padded_inference(model, b_sar, device)
        for j in range(b_sar.size(0)):
            all_probs.append(b_probs[j, 0].cpu().numpy())

    # 2. Compute per-tile and aggregate metrics at threshold tau
    per_tile = []
    total_tp = total_fp = total_fn = total_tn = 0

    for item, probs in zip(samples_list, all_probs):
        mask_np = item["mask"].numpy()
        pred = (probs > tau).astype(np.int64)
        valid = (mask_np >= 0)
        vp = pred[valid]
        vt = mask_np[valid]

        tp = int(np.sum((vp == 1) & (vt == 1)))
        fp = int(np.sum((vp == 1) & (vt == 0)))
        fn = int(np.sum((vp == 0) & (vt == 1)))
        tn = int(np.sum((vp == 0) & (vt == 0)))

        t_iou = tp / (tp + fp + fn + eps)
        t_f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        t_prec = tp / (tp + fp + eps)
        t_rec = tp / (tp + fn + eps)

        per_tile.append({
            "id": item["id"],
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "iou": t_iou, "f1": t_f1, "prec": t_prec, "rec": t_rec
        })

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

    agg_iou = total_tp / (total_tp + total_fp + total_fn + eps)
    agg_f1 = (2 * total_tp) / (2 * total_tp + total_fp + total_fn + eps)
    agg_prec = total_tp / (total_tp + total_fp + eps)
    agg_rec = total_tp / (total_tp + total_fn + eps)

    return {
        "iou": agg_iou,
        "f1": agg_f1,
        "precision": agg_prec,
        "recall": agg_rec,
        "tp": total_tp, "fp": total_fp, "fn": total_fn, "tn": total_tn,
        "per_tile": per_tile,
        "all_probs": all_probs
    }


@torch.no_grad()
def find_optimal_threshold(model: nn.Module, cal_samples: list, device: torch.device, thresholds: list = None, batch_size: int = 8):
    if thresholds is None:
        thresholds = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    model.eval()
    eps = 1e-7
    all_probs = []
    
    for i in range(0, len(cal_samples), batch_size):
        batch_items = cal_samples[i:i+batch_size]
        b_sar = torch.stack([item["sar"] for item in batch_items])
        _, b_probs = run_padded_inference(model, b_sar, device)
        for j in range(b_sar.size(0)):
            all_probs.append(b_probs[j, 0].cpu().numpy())

    all_masks = [item["mask"].numpy() for item in cal_samples]

    best_tau = 0.50
    best_iou = -1.0
    sweep_results = []

    for tau in thresholds:
        tp = fp = fn = 0
        for p, m in zip(all_probs, all_masks):
            pred = (p > tau).astype(np.int64)
            valid = (m >= 0)
            vp, vt = pred[valid], m[valid]
            tp += int(np.sum((vp == 1) & (vt == 1)))
            fp += int(np.sum((vp == 1) & (vt == 0)))
            fn += int(np.sum((vp == 0) & (vt == 1)))
        iou = tp / (tp + fp + fn + eps)
        f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        sweep_results.append({"tau": tau, "iou": iou, "f1": f1, "tp": tp, "fp": fp, "fn": fn})
        if iou > best_iou:
            best_iou = iou
            best_tau = tau

    return best_tau, best_iou, sweep_results


def run_tile_bootstrap(per_tile_metrics: list, n_resamples: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(per_tile_metrics)
    ious = []
    f1s = []
    eps = 1e-7

    tps = np.array([t["tp"] for t in per_tile_metrics], dtype=np.int64)
    fps = np.array([t["fp"] for t in per_tile_metrics], dtype=np.int64)
    fns = np.array([t["fn"] for t in per_tile_metrics], dtype=np.int64)

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        s_tp = np.sum(tps[idx])
        s_fp = np.sum(fps[idx])
        s_fn = np.sum(fns[idx])

        iou = s_tp / (s_tp + s_fp + s_fn + eps)
        f1 = (2 * s_tp) / (2 * s_tp + s_fp + s_fn + eps)
        ious.append(iou)
        f1s.append(f1)

    ci_iou = [float(np.percentile(ious, 2.5)), float(np.percentile(ious, 97.5))]
    ci_f1 = [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]

    return {
        "mean_iou": float(np.mean(ious)),
        "ci_iou": ci_iou,
        "mean_f1": float(np.mean(f1s)),
        "ci_f1": ci_f1,
    }


def main():
    print("=" * 80, flush=True)
    print(" MILESTONE 7: CLOSING THE GENERALIZATION GAP VIA LIGHTWEIGHT ADAPTATION", flush=True)
    print("=" * 80, flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # 1. Load Kuro Siwo Samples
    print("\n[1/5] Preloading Kuro Siwo Dataset...", flush=True)
    kuro_cache_path = os.path.join(os.path.dirname(__file__), "..", "..", "results", "kuro_100_preloaded.pt")
    raw_kuro = torch.load(kuro_cache_path, weights_only=False)
    processed_kuro = []
    for s in raw_kuro:
        p = process_webdataset_sample(s, mode="vv_vh", target_mode="flood_only")
        if p is not None:
            sar_t, gt_t, sid, _ = p
            processed_kuro.append({
                "sar": sar_t,
                "mask": gt_t,
                "id": sid
            })

    total_n = len(processed_kuro)
    print(f"✓ Processed {total_n} Kuro Siwo tiles", flush=True)

    # Deterministic Split
    rng = np.random.default_rng(42)
    perm = rng.permutation(total_n)
    cal_idx = sorted(perm[:30])
    test_idx = sorted(perm[30:])

    cal_samples = [processed_kuro[i] for i in cal_idx]
    test_samples = [processed_kuro[i] for i in test_idx]
    print(f"✓ Calibration Subset: {len(cal_samples)} tiles (Used for Fine-Tuning & tau* selection)", flush=True)
    print(f"✓ Disjoint Test Subset: {len(test_samples)} tiles (Strictly Held Out)", flush=True)

    # 2. Preload Sen1Floods11 Official Test Set
    print("\n[2/5] Preloading Sen1Floods11 Official Test Set (67 tiles)...", flush=True)
    sen1_ds = Sen1Floods11Dataset(split="test", mode="vv_vh")
    sen1_samples = []
    for i in range(len(sen1_ds)):
        img, mask = sen1_ds[i]
        sen1_samples.append({
            "sar": img,
            "mask": mask,
            "id": f"sen1_test_{i:03d}"
        })
    print(f"✓ Preloaded {len(sen1_samples)} Sen1Floods11 test tiles", flush=True)

    # Prepare Calibration TensorDataset for Fine-Tuning
    padded_cal_items = [pad_to_512(s["sar"], s["mask"]) for s in cal_samples]
    cal_imgs = torch.stack([item[0] for item in padded_cal_items])
    cal_masks = torch.stack([item[1] for item in padded_cal_items])
    cal_dataset = TensorDataset(cal_imgs, cal_masks)

    # 3. Multi-Seed Domain Adaptation Matrix
    seeds = [42, 123, 2024]
    ckpt_dir = "flood_seg/results/checkpoints"
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    ckpt_map = {
        42: os.path.join(ckpt_dir, "baseline_vv_vh_best.pt"),
        123: os.path.join(ckpt_dir, "ablation_vv_vh_bce_seed123_best.pt"),
        2024: os.path.join(ckpt_dir, "ablation_vv_vh_bce_seed2024_best.pt"),
    }

    results = []

    print("\n" + "=" * 80, flush=True)
    print(" MULTI-SEED FINE-TUNING AND EVALUATION (N=3 SEEDS)", flush=True)
    print("=" * 80, flush=True)

    for s_idx, seed in enumerate(seeds, 1):
        print(f"\n--- [Seed {seed} ({s_idx}/3)] ---", flush=True)
        set_seed(seed)
        if device.type == "mps":
            torch.mps.empty_cache()

        base_ckpt = ckpt_map[seed]
        print(f"  → Loading Base Pre-Trained Model: {base_ckpt}", flush=True)
        model = SmallUNet(in_channels=2, out_channels=1).to(device)
        load_model_weights(base_ckpt, model, device)

        # A. Baseline Zero-Shot Evaluation (Before Fine-Tuning)
        print("  Evaluating Baseline Zero-Shot (Pre-Adaptation)...", flush=True)
        zs_best_tau, zs_cal_iou, _ = find_optimal_threshold(model, cal_samples, device)
        zs_test_eval_tau05 = compute_probs_and_eval(model, test_samples, device, tau=0.50)
        zs_test_eval_tau_cal = compute_probs_and_eval(model, test_samples, device, tau=zs_best_tau)
        zs_sen1_eval = compute_probs_and_eval(model, sen1_samples, device, tau=0.50)

        print(f"    Zero-Shot Kuro (tau=0.50): IoU = {zs_test_eval_tau05['iou']:.4f}", flush=True)
        print(f"    Zero-Shot Kuro (tau*={zs_best_tau:.2f}): IoU = {zs_test_eval_tau_cal['iou']:.4f} | Prec: {zs_test_eval_tau_cal['precision']:.2%} | Rec: {zs_test_eval_tau_cal['recall']:.2%}", flush=True)
        print(f"    Zero-Shot Sen1 (in-domain): IoU = {zs_sen1_eval['iou']:.4f}", flush=True)

        # B. Lightweight Fine-Tuning on 30 Calibration Tiles
        print(f"  Fine-Tuning on 30 Kuro Siwo Calibration Tiles (10 epochs, lr=1e-4, seed={seed})...", flush=True)
        cal_loader = DataLoader(cal_dataset, batch_size=4, shuffle=True)
        criterion = MaskedBCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

        ft_epochs = 10
        t0 = time.time()
        best_cal_loss = float("inf")
        best_ft_weights = None

        for epoch in range(1, ft_epochs + 1):
            model.train()
            epoch_loss = 0.0
            total_samples = 0
            for batch_sar, batch_mask in cal_loader:
                batch_sar = batch_sar.to(device)
                batch_mask = batch_mask.to(device)

                optimizer.zero_grad()
                logits = model(batch_sar)
                loss = criterion(logits, batch_mask)
                loss.backward()
                optimizer.step()

                if device.type == "mps":
                    torch.mps.empty_cache()

                b_sz = batch_sar.size(0)
                epoch_loss += loss.item() * b_sz
                total_samples += b_sz

            avg_loss = epoch_loss / total_samples
            if avg_loss < best_cal_loss:
                best_cal_loss = avg_loss
                best_ft_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_ft_weights.items()})
        model.eval()
        ft_time = time.time() - t0
        print(f"  ✓ Fine-Tuning completed in {ft_time:.1f}s (Best Cal Loss: {best_cal_loss:.4f})", flush=True)

        # Save Fine-Tuned Checkpoint
        ft_ckpt_path = os.path.join(ckpt_dir, f"domain_adapt_vv_vh_seed{seed}_best.pt")
        torch.save({"model_state_dict": model.state_dict(), "seed": seed, "best_cal_loss": best_cal_loss}, ft_ckpt_path)
        print(f"  ✓ Saved adapted checkpoint to: {ft_ckpt_path}", flush=True)

        # C. Evaluate Fine-Tuned Model
        print("  Evaluating Fine-Tuned Model on Held-Out Test Sets...", flush=True)
        ft_best_tau, ft_cal_iou, _ = find_optimal_threshold(model, cal_samples, device)
        ft_test_eval_tau05 = compute_probs_and_eval(model, test_samples, device, tau=0.50)
        ft_test_eval_tau_cal = compute_probs_and_eval(model, test_samples, device, tau=ft_best_tau)
        ft_sen1_eval = compute_probs_and_eval(model, sen1_samples, device, tau=0.50)

        # Bootstrap CIs on the 70 test tiles
        bs_zs = run_tile_bootstrap(zs_test_eval_tau_cal["per_tile"], n_resamples=1000, seed=seed)
        bs_ft_tau05 = run_tile_bootstrap(ft_test_eval_tau05["per_tile"], n_resamples=1000, seed=seed)
        bs_ft_tau_cal = run_tile_bootstrap(ft_test_eval_tau_cal["per_tile"], n_resamples=1000, seed=seed)

        print(f"    Adapted Kuro (tau=0.50):    IoU = {ft_test_eval_tau05['iou']:.4f} [95% CI: {bs_ft_tau05['ci_iou'][0]:.4f} – {bs_ft_tau05['ci_iou'][1]:.4f}] | Prec: {ft_test_eval_tau05['precision']:.2%} | Rec: {ft_test_eval_tau05['recall']:.2%}", flush=True)
        print(f"    Adapted Kuro (tau*={ft_best_tau:.2f}):   IoU = {ft_test_eval_tau_cal['iou']:.4f} [95% CI: {bs_ft_tau_cal['ci_iou'][0]:.4f} – {bs_ft_tau_cal['ci_iou'][1]:.4f}] | Prec: {ft_test_eval_tau_cal['precision']:.2%} | Rec: {ft_test_eval_tau_cal['recall']:.2%}", flush=True)
        print(f"    Adapted Sen1 (Retention):   IoU = {ft_sen1_eval['iou']:.4f} | Retained: {ft_sen1_eval['iou']/zs_sen1_eval['iou']:.1%}", flush=True)

        results.append({
            "seed": seed,
            # Zero-Shot Baseline
            "zs_sen1_iou": round(zs_sen1_eval["iou"], 4),
            "zs_kuro_tau05_iou": round(zs_test_eval_tau05["iou"], 4),
            "zs_kuro_best_tau": round(zs_best_tau, 2),
            "zs_kuro_tau_cal_iou": round(zs_test_eval_tau_cal["iou"], 4),
            "zs_kuro_tau_cal_f1": round(zs_test_eval_tau_cal["f1"], 4),
            "zs_kuro_tau_cal_prec": round(zs_test_eval_tau_cal["precision"], 4),
            "zs_kuro_tau_cal_rec": round(zs_test_eval_tau_cal["recall"], 4),
            "zs_kuro_ci_iou_low": round(bs_zs["ci_iou"][0], 4),
            "zs_kuro_ci_iou_high": round(bs_zs["ci_iou"][1], 4),
            # Fine-Tuned (Adapted)
            "ft_kuro_tau05_iou": round(ft_test_eval_tau05["iou"], 4),
            "ft_kuro_tau05_f1": round(ft_test_eval_tau05["f1"], 4),
            "ft_kuro_tau05_prec": round(ft_test_eval_tau05["precision"], 4),
            "ft_kuro_tau05_rec": round(ft_test_eval_tau05["recall"], 4),
            "ft_kuro_best_tau": round(ft_best_tau, 2),
            "ft_kuro_tau_cal_iou": round(ft_test_eval_tau_cal["iou"], 4),
            "ft_kuro_tau_cal_f1": round(ft_test_eval_tau_cal["f1"], 4),
            "ft_kuro_tau_cal_prec": round(ft_test_eval_tau_cal["precision"], 4),
            "ft_kuro_tau_cal_rec": round(ft_test_eval_tau_cal["recall"], 4),
            "ft_kuro_ci_iou_low": round(bs_ft_tau_cal["ci_iou"][0], 4),
            "ft_kuro_ci_iou_high": round(bs_ft_tau_cal["ci_iou"][1], 4),
            "ft_sen1_retention_iou": round(ft_sen1_eval["iou"], 4),
            "iou_recovery_vs_zs": round(ft_test_eval_tau_cal["iou"] - zs_test_eval_tau_cal["iou"], 4),
        })

    # Save to CSV
    csv_path = os.path.join(results_dir, "domain_adaptation_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\n✓ Saved multi-seed adaptation metrics to {csv_path}", flush=True)

    # Compute Statistical Summary
    zs_kuro_ious = [r["zs_kuro_tau_cal_iou"] for r in results]
    ft_kuro_tau05_ious = [r["ft_kuro_tau05_iou"] for r in results]
    ft_kuro_tau_cal_ious = [r["ft_kuro_tau_cal_iou"] for r in results]
    ft_sen1_ious = [r["ft_sen1_retention_iou"] for r in results]

    zs_mean, zs_std = float(np.mean(zs_kuro_ious)), float(np.std(zs_kuro_ious, ddof=1))
    ft05_mean, ft05_std = float(np.mean(ft_kuro_tau05_ious)), float(np.std(ft_kuro_tau05_ious, ddof=1))
    ft_cal_mean, ft_cal_std = float(np.mean(ft_kuro_tau_cal_ious)), float(np.std(ft_kuro_tau_cal_ious, ddof=1))
    sen1_ret_mean, sen1_ret_std = float(np.mean(ft_sen1_ious)), float(np.std(ft_sen1_ious, ddof=1))

    # Welch's t-test and paired t-test
    t_stat_welch, p_val_welch = stats.ttest_ind(ft_kuro_tau_cal_ious, zs_kuro_ious, equal_var=False)
    t_stat_paired, p_val_paired = stats.ttest_rel(ft_kuro_tau_cal_ious, zs_kuro_ious)

    # Cohen's d (pooled)
    pooled_std = np.sqrt(((len(ft_kuro_tau_cal_ious)-1)*ft_cal_std**2 + (len(zs_kuro_ious)-1)*zs_std**2) / (len(ft_kuro_tau_cal_ious) + len(zs_kuro_ious) - 2))
    cohen_d = (ft_cal_mean - zs_mean) / (pooled_std + 1e-7)

    gap_reduction = ft_cal_mean - zs_mean

    stats_summary = {
        "kuro_zero_shot": {
            "mean_iou": zs_mean,
            "std_iou": zs_std,
            "runs": zs_kuro_ious
        },
        "kuro_fine_tuned_tau05": {
            "mean_iou": ft05_mean,
            "std_iou": ft05_std,
            "runs": ft_kuro_tau05_ious
        },
        "kuro_fine_tuned_calibrated": {
            "mean_iou": ft_cal_mean,
            "std_iou": ft_cal_std,
            "runs": ft_kuro_tau_cal_ious
        },
        "sen1_in_domain_retention": {
            "mean_iou": sen1_ret_mean,
            "std_iou": sen1_ret_std,
            "runs": ft_sen1_ious
        },
        "recovery_comparison": {
            "gap_reduction_iou": float(gap_reduction),
            "cohen_d": float(cohen_d),
            "welch_t_stat": float(t_stat_welch),
            "welch_p_value": float(p_val_welch),
            "paired_t_stat": float(t_stat_paired),
            "paired_p_value": float(p_val_paired)
        }
    }

    json_path = os.path.join(results_dir, "domain_adaptation_stats.json")
    with open(json_path, "w") as f:
        json.dump(stats_summary, f, indent=2)
    print(f"✓ Saved statistical summary JSON to {json_path}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print(" DOMAIN ADAPTATION STATISTICAL SUMMARY", flush=True)
    print("=" * 80, flush=True)
    print(f"Zero-Shot Baseline (tau*):     {zs_mean:.4f} ± {zs_std:.4f} (Runs: {zs_kuro_ious})", flush=True)
    print(f"Fine-Tuned (tau=0.50):         {ft05_mean:.4f} ± {ft05_std:.4f} (Runs: {ft_kuro_tau05_ious})", flush=True)
    print(f"Fine-Tuned (tau* calibrated):  {ft_cal_mean:.4f} ± {ft_cal_std:.4f} (Runs: {ft_kuro_tau_cal_ious})", flush=True)
    print(f"In-Domain Retention (Sen1):    {sen1_ret_mean:.4f} ± {sen1_ret_std:.4f} (Runs: {ft_sen1_ious})", flush=True)
    print("-" * 80, flush=True)
    print(f"IoU Improvement (Delta):       {gap_reduction:+.4f} IoU", flush=True)
    print(f"Cohen's d:                     {cohen_d:.2f}", flush=True)
    print(f"Welch t-test:                  t={t_stat_welch:.2f}, p={p_val_welch:.4f}", flush=True)
    print(f"Paired t-test:                 t={t_stat_paired:.2f}, p={p_val_paired:.4f}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
