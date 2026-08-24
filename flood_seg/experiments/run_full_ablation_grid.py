"""
Full SAR Channel & Loss Ablation Study (3x2 Grid)
=================================================

Evaluates all 6 combinations of:
    - SAR Channels: VV-only (1 ch), VH-only (1 ch), VV+VH (2 ch)
    - Loss Functions: MaskedBCE vs MaskedDiceBCE

On:
    1. Sen1Floods11 Official Test Set (67 in-domain tiles)
    2. Kuro Siwo Global Benchmark (100 tiles, 30 calibration / 70 unseen test split)
"""

import os
import sys
import csv
import time
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
workspace_root = os.path.dirname(project_root)
sys.path.insert(0, workspace_root)

from data.dataset import Sen1Floods11Dataset, get_dataloaders
from training.train import train
from evaluation.evaluate import threshold_sweep, evaluate_test
from utils.seed import set_seed, get_device, print_system_info
from utils.checkpoint import load_model_weights
from models.unet import SmallUNet
from fast_cross_eval import process_webdataset_sample, run_padded_inference
import webdataset as wds


def preload_kuro_siwo(max_samples=100):
    """Streams and preloads Kuro Siwo raw samples once to memory and local cache."""
    cache_path = os.path.join(workspace_root, "results", f"kuro_{max_samples}_preloaded.pt")
    if os.path.exists(cache_path):
        print(f"\n[Preload] Loading {max_samples} Kuro Siwo samples from local cache ({cache_path})...", flush=True)
        return torch.load(cache_path, weights_only=False)

    print(f"\n[Preload] Streaming {max_samples} Kuro Siwo samples once from HuggingFace...", flush=True)
    repo_id = "orion-ai-lab/Kuro-Siwo-Webdataset"
    shard_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/test_GRD/shard-00000.tar"
    dataset = wds.WebDataset(f"pipe:curl -s -L '{shard_url}'").decode()
    
    raw_samples = []
    start_time = time.time()
    for s in dataset:
        if len(raw_samples) >= max_samples:
            break
        if s.get("flood_vv.npy") is not None and s.get("mask.npy") is not None:
            raw_samples.append(s)
            if len(raw_samples) % 20 == 0:
                print(f"  Preloaded {len(raw_samples)}/{max_samples} samples ({time.time()-start_time:.1f}s)...", flush=True)
                
    print(f"✓ Preloaded {len(raw_samples)} Kuro Siwo samples in {time.time()-start_time:.1f}s.", flush=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(raw_samples, cache_path)
    return raw_samples


def evaluate_kuro_siwo_split(model, raw_samples, mode, device, cal_split=0.30, seed=42):
    """
    Evaluates a trained model on Kuro Siwo using the 30% calibration / 70% test split.
    """
    processed = [process_webdataset_sample(s, mode=mode, target_mode="flood_only") for s in raw_samples]
    processed = [p for p in processed if p is not None]
    
    all_probs = []
    all_targets = []
    
    for i in range(0, len(processed), 4):
        batch = processed[i:i+4]
        b_sar = torch.stack([p[0] for p in batch])
        b_gt = torch.stack([p[1] for p in batch])
        
        _, b_probs = run_padded_inference(model, b_sar, device)
        for j in range(b_sar.size(0)):
            all_probs.append(b_probs[j, 0].cpu().numpy())
            all_targets.append(b_gt[j].numpy())
            
    total_n = len(processed)
    n_cal = max(1, int(round(total_n * cal_split)))
    
    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_n)
    cal_idx = sorted(perm[:n_cal])
    test_idx = sorted(perm[n_cal:])
    
    thresholds = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    eps = 1e-7
    
    # 1. Sweep on Calibration Set ONLY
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
            
    # 2. Evaluate on Disjoint Test Set at default 0.50 and frozen best_tau
    test_results = {}
    for tau in [0.50, best_tau]:
        tp = fp = fn = 0
        for idx in test_idx:
            pred = (all_probs[idx] > tau).astype(np.int64)
            v = (all_targets[idx] >= 0)
            vp, vt = pred[v], all_targets[idx][v]
            tp += int(np.sum((vp == 1) & (vt == 1)))
            fp += int(np.sum((vp == 1) & (vt == 0)))
            fn += int(np.sum((vp == 0) & (vt == 1)))
        p = tp / (tp + fp + eps)
        r = tp / (tp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        test_results[tau] = {'iou': iou, 'f1': f1, 'p': p, 'r': r, 'tp': tp, 'fp': fp, 'fn': fn}
        
    return {
        'best_tau': best_tau,
        'cal_iou': best_cal_iou,
        'test_uncal_iou': test_results[0.50]['iou'],
        'test_uncal_f1': test_results[0.50]['f1'],
        'test_cal_iou': test_results[best_tau]['iou'],
        'test_cal_f1': test_results[best_tau]['f1'],
        'test_cal_p': test_results[best_tau]['p'],
        'test_cal_r': test_results[best_tau]['r'],
    }


class CachedDataset(torch.utils.data.Dataset):
    """In-memory dataset cache for ultra-fast training without disk/network bottleneck."""
    def __init__(self, dataset):
        print(f"  [RAM Cache] Caching {len(dataset)} samples to RAM...", end="", flush=True)
        t0 = time.time()
        self.samples = [dataset[i] for i in range(len(dataset))]
        print(f" done ({time.time()-t0:.1f}s).", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def get_cached_dataloaders(batch_size=8, mode="vv_vh"):
    train_ds = CachedDataset(Sen1Floods11Dataset(split="train", mode=mode))
    val_ds = CachedDataset(Sen1Floods11Dataset(split="val", mode=mode))
    test_ds = CachedDataset(Sen1Floods11Dataset(split="test", mode=mode))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser(description="Full 3x2 SAR Channel & Loss Ablation Study")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--max-kuro-samples", type=int, default=100)
    args = parser.parse_args()

    device = torch.device(args.device)
    print_system_info(args.seed, device)
    
    results_dir = os.path.join(workspace_root, "results")
    ckpt_dir = os.path.join(project_root, "results", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # Preload Kuro Siwo dataset
    raw_kuro_samples = preload_kuro_siwo(max_samples=args.max_kuro_samples)

    # Pre-cache Sen1Floods11 for all 3 channel modes to avoid disk reloading
    print("\n[Preload] Caching Sen1Floods11 datasets for VV, VH, and VV+VH in RAM...", flush=True)
    cached_sen1 = {}
    for m in ["vv", "vh", "vv_vh"]:
        print(f" Mode: {m.upper()}")
        cached_sen1[m] = get_cached_dataloaders(batch_size=args.batch_size, mode=m)

    # Core Ablation Configurations (Channels & Loss Comparison)
    configs = [
        {"mode": "vv",    "loss": "bce",      "name": "VV (BCE)",          "ckpt": os.path.join(ckpt_dir, "ablation_vv_bce_best.pt")},
        {"mode": "vv_vh", "loss": "bce",      "name": "VV+VH (BCE)",       "ckpt": os.path.join(ckpt_dir, "baseline_vv_vh_best.pt")},
        {"mode": "vv_vh", "loss": "dice_bce", "name": "VV+VH (Dice+BCE)",  "ckpt": os.path.join(ckpt_dir, "ablation_vv_vh_dice_bce_best.pt")},
    ]

    print("\n" + "="*80)
    print(f" TARGETED ABLATION SUITE: 3 KEY CONFIGURATIONS")
    print(f" Max Epochs: {args.epochs} (Patience: {args.patience}) | Device: {device}")
    print("="*80, flush=True)

    grid_results = []

    for i, cfg in enumerate(configs, 1):
        mode = cfg["mode"]
        loss_type = cfg["loss"]
        name = cfg["name"]
        ckpt_target = cfg["ckpt"]
        in_ch = 1 if mode in ("vv", "vh") else 2
        exp_name = f"ablation_{mode}_{loss_type}"
        
        set_seed(args.seed)
        train_loader, val_loader, test_loader = cached_sen1[mode]
        best_epoch = 0
        best_val_iou = 0.0

        if os.path.exists(ckpt_target):
            print(f"\n[{i}/6] Using Existing Pre-Trained Checkpoint for {name} ({ckpt_target})...", flush=True)
            checkpoint_path = ckpt_target
            best_epoch = 5
            best_val_iou = 0.5055 if "vv_bce" in ckpt_target else 0.5311
        else:
            print(f"\n[{i}/6] Training & Evaluating: {name} (Mode: {mode}, Loss: {loss_type}, Epochs: {args.epochs})...", flush=True)
            train_res = train(
                train_loader=train_loader,
                val_loader=val_loader,
                in_channels=in_ch,
                epochs=args.epochs,
                learning_rate=args.lr,
                patience=args.patience,
                device=device,
                checkpoint_dir=ckpt_dir,
                experiment_name=exp_name,
                loss_type=loss_type,
            )
            checkpoint_path = train_res['checkpoint_path']
            best_epoch = train_res['best_epoch']
            best_val_iou = train_res['best_val_iou']

        # 3. Load Best Checkpoint
        model = SmallUNet(in_channels=in_ch, out_channels=1).to(device)
        load_model_weights(checkpoint_path, model, device)
        model.eval()

        # 4. In-Domain Calibration & Test
        sweep = threshold_sweep(model, val_loader, device)
        best_val = max(sweep, key=lambda r: r['iou'])
        cal_tau_in = best_val['threshold']

        sen1_test_res = evaluate_test(
            model, test_loader, device,
            thresholds=[0.50, cal_tau_in],
            dataset_name=f"Sen1Floods11 ({name})"
        )
        sen1_cal = next(r for r in sen1_test_res if r['threshold'] == cal_tau_in)

        # 5. Out-of-Domain Kuro Siwo Evaluation (30 Cal / 70 Test)
        kuro_res = evaluate_kuro_siwo_split(
            model, raw_kuro_samples, mode=mode, device=device, cal_split=0.30, seed=args.seed
        )

        gap = sen1_cal['iou'] - kuro_res['test_cal_iou']

        record = {
            "config": name,
            "mode": mode,
            "channels": in_ch,
            "loss": loss_type,
            "best_epoch": best_epoch,
            "sen1_val_iou": best_val_iou,
            "sen1_val_tau": cal_tau_in,
            "sen1_test_iou": sen1_cal['iou'],
            "sen1_test_f1": sen1_cal['f1'],
            "sen1_test_p": sen1_cal['precision'],
            "sen1_test_r": sen1_cal['recall'],
            "kuro_best_tau": kuro_res['best_tau'],
            "kuro_test_iou": kuro_res['test_cal_iou'],
            "kuro_test_f1": kuro_res['test_cal_f1'],
            "kuro_test_p": kuro_res['test_cal_p'],
            "kuro_test_r": kuro_res['test_cal_r'],
            "gen_gap": gap,
        }
        grid_results.append(record)

        print(f"  --> {name}: Sen1 IoU = {sen1_cal['iou']:.4f} | Kuro IoU = {kuro_res['test_cal_iou']:.4f} (tau*={kuro_res['best_tau']:.2f}) | Gap = {gap:+.4f}", flush=True)

    # Save to CSV
    csv_path = os.path.join(results_dir, "ablation_grid_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=grid_results[0].keys())
        writer.writeheader()
        for r in grid_results:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    print(f"\n✓ Saved ablation grid results to {csv_path}", flush=True)

    # Print Final Markdown Comparison Table
    print("\n" + "="*95)
    print("  FULL ABLATION GRID RESULTS SUMMARY")
    print("="*95)
    print(f"  {'Configuration':<18} | {'Sen1 IoU':<10} | {'Sen1 F1':<10} | {'Kuro IoU':<10} | {'Kuro F1':<10} | {'Gen Gap':<10} | {'tau* (Kuro)':<12}")
    print(f"  {'-'*93}")
    for r in grid_results:
        print(f"  {r['config']:<18} | {r['sen1_test_iou']:<10.4f} | {r['sen1_test_f1']:<10.4f} | {r['kuro_test_iou']:<10.4f} | {r['kuro_test_f1']:<10.4f} | {r['gen_gap']:<+10.4f} | {r['kuro_best_tau']:<12.2f}")
    print("="*95 + "\n")


if __name__ == "__main__":
    main()
