"""
Calibrated Cross-Dataset Evaluation: Sen1Floods11 -> Kuro Siwo
=============================================================
Incorporates:
1. Exact decibel (dB) log-conversion for linear power inputs.
2. Proper Kuro Siwo mask alignment (0: land, 1: perm water, 2: flood, 3: ignore).
3. Reflection spatial padding (224x224 -> 512x512) to preserve true 10m pixel scale.
4. Decision threshold calibration sweep (tau in [0.05..0.50]).
5. Dual evaluation targets: 'Flood Only' (class 2) & 'All Water' (classes 1+2).
"""
import os, io, csv, argparse, time
import numpy as np
import torch
import webdataset as wds
import sys
sys.path.insert(0, 'flood_seg')
from models.unet import SmallUNet as UNet
from data.dataset import Sen1Floods11Dataset as Sen1Floods11SARDataset
from torch.utils.data import DataLoader

def compute_flood_metrics(logits, targets, threshold=0.5):
    probs = torch.sigmoid(logits)
    pred = (probs > threshold).long()
    if pred.dim() == 4 and pred.size(1) == 1:
        pred = pred.squeeze(1)
    if targets.dim() == 4 and targets.size(1) == 1:
        targets = targets.squeeze(1)
    v = (targets >= 0)
    vp, vt = pred[v], targets[v]
    tp = int(((vp == 1) & (vt == 1)).sum())
    fp = int(((vp == 1) & (vt == 0)).sum())
    fn = int(((vp == 0) & (vt == 1)).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn}

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def preprocess_sar(vv_raw, vh_raw, mode="vv_vh"):
    """
    Preprocesses SAR raw linear backscatter / power to match Sen1Floods11 normalization.
    """
    channels = []
    if mode in ['vv', 'vv_vh']:
        if vv_raw.ndim == 3:
            vv_raw = vv_raw[0]
        if np.nanmax(vv_raw) > 0 and np.nanmin(vv_raw) >= 0:
            vv_raw = 10.0 * np.log10(np.clip(vv_raw, 1e-5, None))
        vv = np.nan_to_num(vv_raw, nan=-25.0, posinf=0.0, neginf=-25.0)
        vv = (np.clip(vv, -25.0, 0.0) + 25.0) / 25.0
        channels.append(vv)
    if mode in ['vh', 'vv_vh']:
        if vh_raw.ndim == 3:
            vh_raw = vh_raw[0]
        if np.nanmax(vh_raw) > 0 and np.nanmin(vh_raw) >= 0:
            vh_raw = 10.0 * np.log10(np.clip(vh_raw, 1e-5, None))
        vh = np.nan_to_num(vh_raw, nan=-32.0, posinf=0.0, neginf=-32.0)
        vh = (np.clip(vh, -32.0, 0.0) + 32.0) / 32.0
        channels.append(vh)
    return np.stack(channels, axis=0).astype(np.float32)


def process_webdataset_sample(sample, mode="vv_vh", target_mode="flood_only"):
    """
    Extracts SAR tensor and aligned ground-truth target mask.
    
    Kuro Siwo Label Definitions:
      0: No water / Land
      1: Permanent water
      2: Flood water
      3: Unannotated / Out-of-AOI (ignored)
    """
    vv_raw = sample.get("flood_vv.npy")
    vh_raw = sample.get("flood_vh.npy")
    mask_raw = sample.get("mask.npy")
    vmask_raw = sample.get("valid_mask.npy")
    
    if vv_raw is None or mask_raw is None:
        return None
    
    sar = preprocess_sar(vv_raw, vh_raw, mode)
    
    if mask_raw.ndim == 3:
        mask_raw = mask_raw[0]
    if vmask_raw is not None and vmask_raw.ndim == 3:
        vmask_raw = vmask_raw[0]
        
    v = (vmask_raw == 1.0) if vmask_raw is not None else np.ones_like(mask_raw, dtype=bool)
    
    # Construct binary ground truth with proper -1 ignore index
    gt = np.full(mask_raw.shape, -1, dtype=np.int64)
    
    # 0 = Land (valid and mask==0)
    gt[v & (mask_raw == 0.0)] = 0
    
    if target_mode == "flood_only":
        # 1 = Flood water (class 2 only), class 1 (perm water) is EXCLUDED (-1)
        gt[v & (mask_raw == 2.0)] = 1
        # Class 1 (perm water), Class 3 (ignore), and invalid pixels remain -1
    else:  # all_water
        # 1 = Any water (classes 1 and 2)
        gt[v & ((mask_raw == 1.0) | (mask_raw == 2.0))] = 1
        
    sid = sample.get("__key__", "unknown")
    return torch.from_numpy(sar), torch.from_numpy(gt).long(), f"kuro_{sid}", mask_raw


def run_padded_inference(model, sar_batch, device):
    """
    Inference with reflection padding to 512x512 to preserve physical 10m pixel scale.
    """
    B, C, H, W = sar_batch.shape
    pad_h = (512 - H) // 2
    pad_w = (512 - W) // 2
    
    pad_bottom = 512 - H - pad_h
    pad_right = 512 - W - pad_w
    
    padded = torch.nn.functional.pad(sar_batch, (pad_w, pad_right, pad_h, pad_bottom), mode='reflect').to(device)
    
    with torch.no_grad():
        logits = model(padded)
        probs = torch.sigmoid(logits)
        
    # Crop back to original (H, W)
    cropped_probs = probs[:, :, pad_h:pad_h+H, pad_w:pad_w+W]
    cropped_logits = logits[:, :, pad_h:pad_h+H, pad_w:pad_w+W]
    return cropped_logits, cropped_probs


def main():
    parser = argparse.ArgumentParser(description="Calibrated Cross-Dataset Evaluation")
    parser.add_argument("--checkpoint", default="flood_seg/results/checkpoints/baseline_vv_vh_best.pt")
    parser.add_argument("--mode", choices=['vv', 'vh', 'vv_vh'], default='vv_vh')
    parser.add_argument("--target", choices=['flood_only', 'all_water'], default='flood_only')
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--cal-split", type=float, default=0.30, help="Fraction of Kuro Siwo samples for calibration sweep (default: 0.30)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    in_ch = 1 if args.mode in ['vv', 'vh'] else 2

    print("=" * 65)
    print(f" CALIBRATED CROSS-DATASET EVALUATION: Sen1Floods11 -> Kuro Siwo")
    print(f" Checkpoint: {args.checkpoint}")
    print(f" Mode: {args.mode.upper()} ({in_ch} Ch) | Target: {args.target}")
    print(f" Device: {device} | Max Samples: {args.max_samples} | Cal Split: {args.cal_split:.0%}")
    print(f" Random Seed: {args.seed}")
    print("=" * 65, flush=True)

    # 1. Load Pretrained U-Net Model
    model = UNet(in_channels=in_ch, out_channels=1).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state = checkpoint['model_state_dict']
    else:
        state = checkpoint
    model.load_state_dict(state)
    model.eval()
    print(f"-> Pretrained checkpoint loaded successfully.", flush=True)

    # 2. In-Domain Evaluation on Sen1Floods11 Test Set
    print(f"\n[Step 1/3] In-Domain Evaluation on Sen1Floods11 Test Set...", flush=True)
    sen1 = Sen1Floods11SARDataset(split="test", mode=args.mode)
    sen1_loader = DataLoader(sen1, batch_size=4, shuffle=False)
    s_tp = s_fp = s_fn = 0
    eps = 1e-7
    with torch.no_grad():
        for imgs, tgts in sen1_loader:
            m = compute_flood_metrics(model(imgs.to(device)), tgts.to(device))
            s_tp += m['tp']; s_fp += m['fp']; s_fn += m['fn']
    sen1_iou = s_tp / (s_tp + s_fp + s_fn + eps)
    sen1_f1 = (2 * s_tp) / (2 * s_tp + s_fp + s_fn + eps)
    print(f"  Sen1Floods11 Test (In-Domain) -> Flood IoU: {sen1_iou:.4f} | Flood F1: {sen1_f1:.4f}", flush=True)

    # 3. Stream and Process Kuro Siwo Samples
    print(f"\n[Step 2/3] Streaming Kuro Siwo Test Data directly via HTTP...", flush=True)
    repo_id = "orion-ai-lab/Kuro-Siwo-Webdataset"
    shard_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/test_GRD/shard-00000.tar"
    print(f"  Source: {shard_url}", flush=True)

    dataset = wds.WebDataset(f"pipe:curl -s -L '{shard_url}'").decode()
    samples = []
    start_time = time.time()

    for i, sample in enumerate(dataset):
        if len(samples) >= args.max_samples:
            break
        res = process_webdataset_sample(sample, args.mode, args.target)
        if res is not None:
            samples.append(res)
            if len(samples) % 10 == 0:
                print(f"    Loaded {len(samples)}/{args.max_samples} samples ({time.time()-start_time:.1f}s)...", flush=True)

    print(f"  Successfully loaded {len(samples)} Kuro Siwo tiles in {time.time()-start_time:.1f}s", flush=True)
    if not samples:
        print("ERROR: No samples loaded!")
        return

    # 4. Perform Inference with Reflection Padding
    print(f"\n[Step 3/3] Running Padded Inference & Probability Extraction...", flush=True)
    all_probs = []
    all_targets = []
    sample_ids = []
    raw_masks = []
    sar_inputs = []

    for i in range(0, len(samples), 4):
        batch = samples[i:i+4]
        b_sar = torch.stack([s[0] for s in batch])
        b_gt = torch.stack([s[1] for s in batch])
        
        _, b_probs = run_padded_inference(model, b_sar, device)
        
        for j in range(b_sar.size(0)):
            all_probs.append(b_probs[j, 0].cpu().numpy())
            all_targets.append(b_gt[j].numpy())
            sample_ids.append(batch[j][2])
            raw_masks.append(batch[j][3])
            sar_inputs.append(b_sar[j].numpy())

    # 5. Deterministic Non-Overlapping Calibration / Test Split
    total_n = len(samples)
    n_cal = max(1, int(round(total_n * args.cal_split)))
    n_test = total_n - n_cal
    
    rng = np.random.default_rng(args.seed)
    perm_indices = rng.permutation(total_n)
    cal_idx = sorted(perm_indices[:n_cal])
    test_idx = sorted(perm_indices[n_cal:])

    print(f"\n{'=' * 65}")
    print(f" DATASET SPLIT (Zero-Shot Leakage Prevention)")
    print(f" Total Kuro Siwo Samples: {total_n}")
    print(f" Calibration Subset:      {len(cal_idx)} tiles ({len(cal_idx)/total_n:.1%}) -> For tau sweep ONLY")
    print(f" Disjoint Test Subset:    {len(test_idx)} tiles ({len(test_idx)/total_n:.1%}) -> For final grading ONLY")
    print(f"{'=' * 65}")

    thresholds = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    # --- Calibration Sweep (Calibration Set ONLY) ---
    print(f"\n[A] THRESHOLD CALIBRATION SWEEP (Calibration Subset: {len(cal_idx)} tiles)")
    print(f"{'-' * 65}")
    print(f" {'Threshold (tau)':<18} | {'Calib IoU':<12} | {'Calib F1':<12} | {'TP':<8} | {'FP':<8} | {'FN':<8}")
    print(f"-" * 65)

    cal_sweep = []
    best_cal_iou = -1.0
    best_tau = 0.50

    for tau in thresholds:
        tp = fp = fn = 0
        for idx in cal_idx:
            prob, gt = all_probs[idx], all_targets[idx]
            pred = (prob > tau).astype(np.int64)
            v = (gt >= 0)
            vp, vt = pred[v], gt[v]
            tp += int(np.sum((vp == 1) & (vt == 1)))
            fp += int(np.sum((vp == 1) & (vt == 0)))
            fn += int(np.sum((vp == 0) & (vt == 1)))

        iou = tp / (tp + fp + fn + eps)
        f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        cal_sweep.append({'tau': tau, 'iou': iou, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn})
        if iou > best_cal_iou:
            best_cal_iou = iou
            best_tau = tau

        flag = " (Best Cal)" if abs(tau - best_tau) < 1e-4 else ""
        print(f" tau = {tau:<12.2f} | {iou:<12.4f} | {f1:<12.4f} | {tp:<8d} | {fp:<8d} | {fn:<8d}{flag}")

    print(f"-" * 65)
    print(f"  ★ Selected Frozen Calibrated Threshold: tau* = {best_tau:.2f} (Calib IoU: {best_cal_iou:.4f})")
    print(f"{'=' * 65}")

    # --- Final Test Evaluation (Test Set ONLY) ---
    print(f"\n[B] FINAL EVALUATION ON UNSEEN TEST SUBSET ({len(test_idx)} tiles)")
    print(f"{'-' * 65}")
    print(f" {'Threshold (tau)':<18} | {'Test IoU':<12} | {'Test F1':<12} | {'Precision':<10} | {'Recall':<10} | {'TP':<8} | {'FP':<8} | {'FN':<8}")
    print(f"-" * 65)

    test_sweep = []
    for tau in thresholds:
        tp = fp = fn = 0
        for idx in test_idx:
            prob, gt = all_probs[idx], all_targets[idx]
            pred = (prob > tau).astype(np.int64)
            v = (gt >= 0)
            vp, vt = pred[v], gt[v]
            tp += int(np.sum((vp == 1) & (vt == 1)))
            fp += int(np.sum((vp == 1) & (vt == 0)))
            fn += int(np.sum((vp == 0) & (vt == 1)))

        p = tp / (tp + fp + eps)
        r = tp / (tp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        test_sweep.append({'tau': tau, 'precision': p, 'recall': r, 'iou': iou, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn})

        tag = ""
        if abs(tau - 0.50) < 1e-4:
            tag = " (Uncalibrated Default)"
        elif abs(tau - best_tau) < 1e-4:
            tag = " (★ Calibrated Zero-Shot)"

        print(f" tau = {tau:<12.2f} | {iou:<12.4f} | {f1:<12.4f} | {p*100:<9.2f}% | {r*100:<9.2f}% | {tp:<8d} | {fp:<8d} | {fn:<8d}{tag}")

    test_uncal = next(r for r in test_sweep if abs(r['tau'] - 0.50) < 1e-4)
    test_cal = next(r for r in test_sweep if abs(r['tau'] - best_tau) < 1e-4)

    print(f"-" * 65)
    print(f"  Test Uncalibrated (tau=0.50):  IoU = {test_uncal['iou']:.4f} | F1 = {test_uncal['f1']:.4f} | P = {test_uncal['precision']:.2%} | R = {test_uncal['recall']:.2%}")
    print(f"  Test Calibrated   (tau*={best_tau:.2f}): IoU = {test_cal['iou']:.4f} | F1 = {test_cal['f1']:.4f} | P = {test_cal['precision']:.2%} | R = {test_cal['recall']:.2%}")
    print(f"  Generalization Gap: {sen1_iou:.4f} - {test_cal['iou']:.4f} = {sen1_iou - test_cal['iou']:+.4f}")
    print(f"{'=' * 65}")

    # 6. Per-Tile Metrics for Test Subset at Calibrated Threshold
    per_tile_test = []
    for idx in test_idx:
        sid, prob, gt = sample_ids[idx], all_probs[idx], all_targets[idx]
        pred = (prob > best_tau).astype(np.int64)
        v = (gt >= 0)
        vp, vt = pred[v], gt[v]
        tp = int(np.sum((vp == 1) & (vt == 1)))
        fp = int(np.sum((vp == 1) & (vt == 0)))
        fn = int(np.sum((vp == 0) & (vt == 1)))
        tile_iou = tp / (tp + fp + fn + eps)
        tile_f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        per_tile_test.append({'id': sid, 'iou': tile_iou, 'f1': tile_f1, 'tp': tp, 'fp': fp, 'fn': fn})

    t_ious = [t['iou'] for t in per_tile_test]
    t_f1s = [t['f1'] for t in per_tile_test]

    # 7. Save Audit CSVs
    os.makedirs("results", exist_ok=True)
    with open("results/cross_dataset_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "checkpoint", "target", "total_samples", "cal_samples", "test_samples", 
                     "sen1_iou", "sen1_f1", "kuro_uncal_iou_050", "kuro_uncal_f1_050", 
                     "best_tau", "kuro_cal_iou", "kuro_cal_f1", "kuro_cal_precision", "kuro_cal_recall",
                     "kuro_cal_mean_iou", "kuro_cal_std_iou", "generalization_gap"])
        w.writerow([args.mode, args.checkpoint, args.target, total_n, len(cal_idx), len(test_idx),
                     f"{sen1_iou:.4f}", f"{sen1_f1:.4f}",
                     f"{test_uncal['iou']:.4f}", f"{test_uncal['f1']:.4f}",
                     f"{best_tau:.2f}", f"{test_cal['iou']:.4f}", f"{test_cal['f1']:.4f}",
                     f"{test_cal['precision']:.4f}", f"{test_cal['recall']:.4f}",
                     f"{np.mean(t_ious):.4f}", f"{np.std(t_ious):.4f}",
                     f"{sen1_iou - test_cal['iou']:+.4f}"])

    with open("results/kuro_siwo_calibrated_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=['id', 'iou', 'f1', 'tp', 'fp', 'fn'])
        w.writeheader()
        for t in per_tile_test:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in t.items()})

    with open("results/kuro_siwo_threshold_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=['tau', 'precision', 'recall', 'iou', 'f1', 'tp', 'fp', 'fn'])
        w.writeheader()
        for r in test_sweep:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    print(f"\nSaved CSV summaries to 'results/'", flush=True)

    # 8. Generate Clean Visualizations for Test Tiles
    if HAS_MATPLOTLIB:
        os.makedirs("results/cross_dataset_predictions", exist_ok=True)
        # Select top informative test tiles
        test_informative_idx = sorted(test_idx, key=lambda idx: np.sum(all_targets[idx] == 1), reverse=True)[:5]
        
        for rank, idx in enumerate(test_informative_idx):
            sid = sample_ids[idx]
            sar_img = sar_inputs[idx][0]  # VV band
            gt = all_targets[idx]
            raw_m = raw_masks[idx]
            prob = all_probs[idx]
            pred = (prob > best_tau).astype(np.int32)
            
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            
            # 1. SAR VV Grayscale
            axes[0].imshow(sar_img, cmap='gray')
            axes[0].set_title(f"SAR VV (10m)\n{sid} [Test Set]", fontsize=11)
            axes[0].axis('off')
            
            # 2. Multi-class Ground Truth RGB
            gt_rgb = np.zeros((*raw_m.shape, 3), dtype=np.float32)
            gt_rgb[raw_m == 0] = [0.15, 0.15, 0.15]   # Land
            gt_rgb[raw_m == 1] = [0.0, 0.8, 0.8]      # Permanent Water (Teal)
            gt_rgb[raw_m == 2] = [0.0, 0.45, 1.0]     # Flood Water (Bright Blue)
            gt_rgb[(raw_m == 3) | (raw_m < 0)] = [0.4, 0.4, 0.4] # Invalid / Unannotated
            axes[1].imshow(gt_rgb)
            axes[1].set_title("Ground Truth\n(Dark:Land, Teal:PermWater, Blue:Flood)", fontsize=10)
            axes[1].axis('off')
            
            # 3. Calibrated Binary Prediction
            pr_rgb = np.zeros((*pred.shape, 3), dtype=np.float32)
            pr_rgb[pred == 0] = [0.15, 0.15, 0.15]
            pr_rgb[pred == 1] = [0.0, 0.45, 1.0]
            axes[2].imshow(pr_rgb)
            
            # Find per-tile stats for this tile
            tile_match = next((t for t in per_tile_test if t['id'] == sid), {'iou': 0.0})
            axes[2].imshow(pr_rgb)
            axes[2].set_title(f"Calibrated Pred (tau*={best_tau:.2f})\nIoU: {tile_match['iou']:.4f}", fontsize=11)
            axes[2].axis('off')
            
            # 4. Continuous Probability Map
            im = axes[3].imshow(prob, cmap='viridis', vmin=0.0, vmax=0.6)
            axes[3].set_title("Predicted Flood Probability", fontsize=11)
            axes[3].axis('off')
            plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
            
            plt.tight_layout()
            save_path = f"results/cross_dataset_predictions/calibrated_{args.mode}_{rank+1:02d}_{sid}.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Saved test tile visualization: {save_path}", flush=True)

    print(f"\nEvaluation Complete! Test Calibrated Zero-Shot IoU: {test_cal['iou']:.4f} (F1: {test_cal['f1']:.4f})", flush=True)


if __name__ == "__main__":
    main()
