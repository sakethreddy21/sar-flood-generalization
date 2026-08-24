"""
TransUNet (Hybrid CNN-Transformer) Experiment Runner
=====================================================

PURPOSE:
--------
Train and evaluate TransUNet (24.10M params) on Sen1Floods11 and evaluate
zero-shot generalization on Kuro Siwo (70 held-out test tiles), strictly
matching the SmallUNet baseline protocol:
- Dual-polarization VV + VH input
- MaskedBCEWithLogitsLoss
- 20 Epochs, Adam optimizer (lr=1e-4, weight_decay=1e-4)
- Multi-seed execution across Seeds 42, 123, 2024
- 1,000-resample bootstrap 95% Confidence Intervals
- Leakage-free threshold calibration on Kuro Siwo 30 calibration tiles

OUTPUT:
-------
- Model checkpoints: flood_seg/results/checkpoints/transunet_vv_vh_seed{seed}_best.pt
- Comparison CSV: results/transunet_vs_smallunet_metrics.csv
- Statistical summary JSON: results/transunet_stats_summary.json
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
from torch.utils.data import DataLoader
from scipy import stats

workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
project_root = os.path.join(workspace_root, "flood_seg")
sys.path.insert(0, workspace_root)
sys.path.insert(0, project_root)

from flood_seg.data.dataset import Sen1Floods11Dataset
from flood_seg.models.transunet import TransUNet
from flood_seg.training.losses import MaskedBCEWithLogitsLoss
from fast_cross_eval import process_webdataset_sample, run_padded_inference


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def compute_probs_and_eval(model: nn.Module, samples_list: list, device: torch.device, tau: float = 0.50, batch_size: int = 8):
    model.eval()
    eps = 1e-7
    all_probs = []

    for i in range(0, len(samples_list), batch_size):
        batch_items = samples_list[i:i+batch_size]
        b_sar = torch.stack([item["sar"] for item in batch_items])
        _, b_probs = run_padded_inference(model, b_sar, device)
        for j in range(b_sar.size(0)):
            all_probs.append(b_probs[j, 0].cpu().numpy())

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
        "per_tile": per_tile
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
        sweep_results.append({"tau": tau, "iou": iou, "f1": f1})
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


def train_transunet_seed(seed: int, epochs: int = 20, batch_size: int = 4, lr: float = 1e-4, device: torch.device = None):
    print(f"\n=======================================================", flush=True)
    print(f" TRAINING TRANSUNET (SEED {seed}) | Epochs={epochs} | LR={lr}", flush=True)
    print(f"=======================================================", flush=True)
    set_seed(seed)

    train_ds = Sen1Floods11Dataset(split="train", mode="vv_vh")
    val_ds = Sen1Floods11Dataset(split="val", mode="vv_vh")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TransUNet(in_channels=2, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = MaskedBCEWithLogitsLoss()

    best_val_iou = -1.0
    best_weights = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # 1. Training Phase
        model.train()
        train_loss = 0.0
        total_train_samples = 0
        for sar, mask in train_loader:
            sar, mask = sar.to(device), mask.to(device)
            optimizer.zero_grad()
            logits = model(sar)
            loss = criterion(logits, mask)
            loss.backward()
            optimizer.step()

            b_sz = sar.size(0)
            train_loss += loss.item() * b_sz
            total_train_samples += b_sz

        avg_train_loss = train_loss / total_train_samples

        # 2. Validation Phase
        model.eval()
        val_tp = val_fp = val_fn = 0
        eps = 1e-7
        with torch.no_grad():
            for sar, mask in val_loader:
                sar, mask = sar.to(device), mask.to(device)
                logits = model(sar)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.50).long().squeeze(1)

                valid = (mask >= 0)
                vp = preds[valid]
                vt = mask[valid]

                val_tp += int(torch.sum((vp == 1) & (vt == 1)).item())
                val_fp += int(torch.sum((vp == 1) & (vt == 0)).item())
                val_fn += int(torch.sum((vp == 0) & (vt == 1)).item())

        val_iou = val_tp / (val_tp + val_fp + val_fn + eps)
        val_f1 = (2 * val_tp) / (2 * val_tp + val_fp + val_fn + eps)

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            mark = "★ BEST"
        else:
            mark = ""

        if mark:
            print(f"  Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val IoU: {val_iou:.4f} | Val F1: {val_f1:.4f} {mark}", flush=True)
        elif epoch % 2 == 0 or epoch == epochs:
            print(f"  Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val IoU: {val_iou:.4f} | Val F1: {val_f1:.4f}", flush=True)

    total_time = time.time() - t0
    print(f"✓ Training finished in {total_time:.1f}s | Best Val IoU: {best_val_iou:.4f}", flush=True)

    # Save Checkpoint
    ckpt_dir = "flood_seg/results/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"transunet_vv_vh_seed{seed}_best.pt")
    torch.save({"model_state_dict": best_weights, "best_val_iou": best_val_iou, "seed": seed}, ckpt_path)
    print(f"✓ Saved best checkpoint to: {ckpt_path}", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    return model, ckpt_path


def main():
    print("=" * 80, flush=True)
    print(" TRANSUNET HYBRID TRANSFORMER BENCHMARK (PHASE 8 EXTENSION)", flush=True)
    print("=" * 80, flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # 1. Preload Kuro Siwo Samples
    print("\n[1/4] Preloading Kuro Siwo Dataset...", flush=True)
    kuro_cache_path = os.path.join(workspace_root, "results", "kuro_100_preloaded.pt")
    raw_kuro = torch.load(kuro_cache_path, weights_only=False)
    processed_kuro = []
    for s in raw_kuro:
        p = process_webdataset_sample(s, mode="vv_vh", target_mode="flood_only")
        if p is not None:
            sar_t, gt_t, sid, _ = p
            processed_kuro.append({"sar": sar_t, "mask": gt_t, "id": sid})

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(processed_kuro))
    cal_samples = [processed_kuro[i] for i in sorted(perm[:30])]
    test_samples = [processed_kuro[i] for i in sorted(perm[30:])]
    print(f"✓ Kuro Siwo: {len(cal_samples)} calibration / {len(test_samples)} held-out test tiles", flush=True)

    # 2. Preload Sen1Floods11 Test Set
    print("\n[2/4] Preloading Sen1Floods11 Official Test Set...", flush=True)
    sen1_ds = Sen1Floods11Dataset(split="test", mode="vv_vh")
    sen1_samples = []
    for i in range(len(sen1_ds)):
        img, mask = sen1_ds[i]
        sen1_samples.append({"sar": img, "mask": mask, "id": f"sen1_test_{i:03d}"})
    print(f"✓ Sen1Floods11 Test: {len(sen1_samples)} tiles", flush=True)

    # 3. Train & Evaluate TransUNet across Seeds 42, 123, 2024
    seeds = [42, 123, 2024]
    results = []

    for s_idx, seed in enumerate(seeds, 1):
        print(f"\n--- Running TransUNet Seed {seed} ({s_idx}/{len(seeds)}) ---", flush=True)
        model, ckpt_path = train_transunet_seed(seed=seed, epochs=20, batch_size=4, lr=1e-4, device=device)

        # In-Domain Evaluation (Sen1Floods11)
        sen1_eval = compute_probs_and_eval(model, sen1_samples, device, tau=0.50)
        bs_sen1 = run_tile_bootstrap(sen1_eval["per_tile"], n_resamples=1000, seed=seed)

        # Zero-Shot Kuro Siwo Evaluation
        best_tau, cal_iou, _ = find_optimal_threshold(model, cal_samples, device)
        kuro_eval_tau05 = compute_probs_and_eval(model, test_samples, device, tau=0.50)
        kuro_eval_tau_cal = compute_probs_and_eval(model, test_samples, device, tau=best_tau)

        bs_kuro_tau05 = run_tile_bootstrap(kuro_eval_tau05["per_tile"], n_resamples=1000, seed=seed)
        bs_kuro_tau_cal = run_tile_bootstrap(kuro_eval_tau_cal["per_tile"], n_resamples=1000, seed=seed)

        print(f"  → In-Domain Sen1 (tau=0.50):    IoU = {sen1_eval['iou']:.4f} [95% CI: {bs_sen1['ci_iou'][0]:.4f} – {bs_sen1['ci_iou'][1]:.4f}] | F1 = {sen1_eval['f1']:.4f}", flush=True)
        print(f"  → Zero-Shot Kuro (tau=0.50):    IoU = {kuro_eval_tau05['iou']:.4f} [95% CI: {bs_kuro_tau05['ci_iou'][0]:.4f} – {bs_kuro_tau05['ci_iou'][1]:.4f}]", flush=True)
        print(f"  → Zero-Shot Kuro (tau*={best_tau:.2f}):   IoU = {kuro_eval_tau_cal['iou']:.4f} [95% CI: {bs_kuro_tau_cal['ci_iou'][0]:.4f} – {bs_kuro_tau_cal['ci_iou'][1]:.4f}] | Prec: {kuro_eval_tau_cal['precision']:.2%} | Rec: {kuro_eval_tau_cal['recall']:.2%}", flush=True)

        results.append({
            "model": "TransUNet",
            "seed": seed,
            "sen1_test_iou": round(sen1_eval["iou"], 4),
            "sen1_test_f1": round(sen1_eval["f1"], 4),
            "sen1_ci_iou_low": round(bs_sen1["ci_iou"][0], 4),
            "sen1_ci_iou_high": round(bs_sen1["ci_iou"][1], 4),
            "kuro_test_tau05_iou": round(kuro_eval_tau05["iou"], 4),
            "kuro_best_tau": round(best_tau, 2),
            "kuro_test_tau_cal_iou": round(kuro_eval_tau_cal["iou"], 4),
            "kuro_test_tau_cal_f1": round(kuro_eval_tau_cal["f1"], 4),
            "kuro_test_tau_cal_prec": round(kuro_eval_tau_cal["precision"], 4),
            "kuro_test_tau_cal_rec": round(kuro_eval_tau_cal["recall"], 4),
            "kuro_ci_iou_low": round(bs_kuro_tau_cal["ci_iou"][0], 4),
            "kuro_ci_iou_high": round(bs_kuro_tau_cal["ci_iou"][1], 4),
        })

    # Save TransUNet Metrics
    results_dir = os.path.join(workspace_root, "results")
    csv_path = os.path.join(results_dir, "transunet_multi_seed_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\n✓ Saved TransUNet metrics to {csv_path}", flush=True)

    # Statistical Summaries
    sen1_ious = [r["sen1_test_iou"] for r in results]
    kuro_ious = [r["kuro_test_tau_cal_iou"] for r in results]
    kuro_tau05_ious = [r["kuro_test_tau05_iou"] for r in results]

    summary = {
        "transunet": {
            "sen1_mean_iou": float(np.mean(sen1_ious)),
            "sen1_std_iou": float(np.std(sen1_ious, ddof=1)),
            "sen1_runs": sen1_ious,
            "kuro_calibrated_mean_iou": float(np.mean(kuro_ious)),
            "kuro_calibrated_std_iou": float(np.std(kuro_ious, ddof=1)),
            "kuro_calibrated_runs": kuro_ious,
            "kuro_tau05_mean_iou": float(np.mean(kuro_tau05_ious)),
            "kuro_tau05_std_iou": float(np.std(kuro_tau05_ious, ddof=1)),
        },
        "smallunet_baseline_reference": {
            "sen1_mean_iou": 0.6136,
            "sen1_std_iou": 0.0033,
            "sen1_runs": [0.6168, 0.6102, 0.6138],
            "kuro_calibrated_mean_iou": 0.4248,
            "kuro_calibrated_std_iou": 0.0410,
            "kuro_calibrated_runs": [0.4363, 0.3792, 0.4588],
        }
    }

    json_path = os.path.join(results_dir, "transunet_stats_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved TransUNet statistical summary to {json_path}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print(" TRANSUNET vs SMALLUNET SUMMARY", flush=True)
    print("=" * 80, flush=True)
    print(f"SmallUNet (CNN)       | Sen1: 0.6136 ± 0.0033 | Kuro (tau*): 0.4248 ± 0.0410", flush=True)
    print(f"TransUNet (Hybrid)    | Sen1: {np.mean(sen1_ious):.4f} ± {np.std(sen1_ious, ddof=1):.4f} | Kuro (tau*): {np.mean(kuro_ious):.4f} ± {np.std(kuro_ious, ddof=1):.4f}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
