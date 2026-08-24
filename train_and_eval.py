"""
Training and Evaluation Pipeline for PyTorch U-Net Flood Detection (SAR Polarization Ablation)
================================================================================================

This script handles training, validation, test evaluation, checkpointing, and reporting for
SAR polarization ablation experiments on Sen1Floods11:
1. VV only   (1 channel)
2. VH only   (1 channel)
3. VV + VH   (2 channels)

BACKGROUND FOR BEGINNERS & SCIENTIFIC RATIONALE:
------------------------------------------------
1. Why VV and VH are separate:
   - VV (Vertical transmit, Vertical receive) radar backscatter is sensitive to surface roughness.
     Smooth, open water acts like a mirror reflecting radar pulses away from the satellite, appearing very dark.
   - VH (Vertical transmit, Horizontal receive) cross-polarized radar backscatter is sensitive to volume
     scattering from vegetation, trees, and canopy structures.
   - Using VV, VH, and VV+VH in controlled experiments helps determine if multi-polarization provides
     complementary information for flood mapping compared to single-polarization radar.

2. Why U-Net input channel count changes:
   - The convolutional network does not care whether the first layer receives 1 or 2 channels;
     we simply change `in_channels` in the first convolution block (`UNet(in_channels=1)` vs `UNet(in_channels=2)`).

3. Why Flood IoU & F1 vs Overall Accuracy:
   - Floods are rare compared to dry land (class imbalance). A trivial model predicting 100% land gets 90%+ accuracy.
   - IoU (Intersection over Union) measures spatial overlap with true flooded area.
   - F1-score balances precision and recall for flooded pixels.

4. Validation Checkpoint Selection:
   - We select the best model checkpoint using validation set IoU to prevent overfitting and keep the test set
     completely untouched until final evaluation.
"""

import os
import csv
import random
import argparse
from typing import Sized, cast
import numpy as np
import torch
import torch.optim as optim
from dataset import get_dataloaders
from unet_model import UNet
from utils import MaskedBCEWithLogitsLoss, compute_flood_metrics, save_sample_predictions


def set_seed(seed=42):
    """
    Sets random seeds across Python, NumPy, and PyTorch for scientific reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def train_epoch(model, dataloader, criterion, optimizer, device, epoch=1, total_epochs=5):
    """
    Runs one training epoch over the dataset with batch progress logging.
    """
    model.train()
    running_loss = 0.0
    total_samples = 0
    num_batches = len(dataloader)

    for i, (images, targets, _) in enumerate(dataloader, 1):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

        if i % 10 == 0 or i == num_batches:
            batch_loss = loss.item()
            print(f"  Epoch [{epoch:02d}/{total_epochs:02d}] | Batch [{i:02d}/{num_batches:02d}] | Batch Loss: {batch_loss:.4f}", flush=True)

    epoch_loss = running_loss / total_samples
    return epoch_loss


def evaluate(model, dataloader, criterion, device):
    """
    Evaluates the model on validation or test dataset.
    Returns loss, global IoU, global F1 score, and raw TP/FP/FN counts for the flood class.
    """
    model.eval()
    running_loss = 0.0
    total_samples = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0

    with torch.no_grad():
        for images, targets, _ in dataloader:
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            running_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

            metrics = compute_flood_metrics(logits, targets)
            total_tp += metrics['tp']
            total_fp += metrics['fp']
            total_fn += metrics['fn']

    eps = 1e-7
    global_iou = total_tp / (total_tp + total_fp + total_fn + eps)
    global_f1 = (2.0 * total_tp) / (2.0 * total_tp + total_fp + total_fn + eps)
    avg_loss = running_loss / total_samples

    return avg_loss, global_iou, global_f1, total_tp, total_fp, total_fn


def run_experiment(mode="vv_vh", epochs=5, batch_size=8, learning_rate=1e-3, seed=42, device_setting="cpu"):
    """
    Runs a single controlled experiment for the specified SAR polarization mode.
    """
    set_seed(seed)
    
    # 1. Device selection
    if device_setting == "cpu":
        device = torch.device("cpu")
    elif device_setting == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif device_setting == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    in_channels = 1 if mode in ['vv', 'vh'] else 2

    print(f"\n==================================================", flush=True)
    print(f" EXPERIMENT: Mode='{mode.upper()}' ({in_channels} Channel(s))", flush=True)
    print(f" Device: {device} | Epochs: {epochs} | Batch Size: {batch_size} | Seed: {seed}", flush=True)
    print(f"==================================================", flush=True)

    # 2. Data Loaders
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=batch_size, mode=mode)
    num_train_samples = len(cast(Sized, train_loader.dataset))
    num_val_samples   = len(cast(Sized, val_loader.dataset))
    num_test_samples  = len(cast(Sized, test_loader.dataset))

    # 3. Model, Loss, Optimizer
    model = UNet(in_channels=in_channels, out_channels=1).to(device)
    criterion = MaskedBCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_val_iou = -1.0  # Start at -1.0 so epoch 1 saves a baseline checkpoint
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_path = f"checkpoints/unet_{mode}_best.pth"

    # 4. Training Loop
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch=epoch, total_epochs=epochs)
        val_loss, val_iou, val_f1, _, _, _ = evaluate(model, val_loader, criterion, device)

        print(f"-> Epoch [{epoch:02d}/{epochs:02d}] Summary | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f} | Val F1: {val_f1:.4f}", flush=True)

        # Save best model checkpoint based on Validation IoU (move state_dict tensors to CPU before saving)
        if val_iou >= best_val_iou:
            best_val_iou = val_iou
            cpu_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save(cpu_state_dict, checkpoint_path)
            print(f"  -> Saved best checkpoint to '{checkpoint_path}' (Val IoU: {val_iou:.4f})", flush=True)

    # 5. Final Evaluation on Official Test Set
    print(f"\nEvaluating best checkpoint '{checkpoint_path}' on official test set...", flush=True)
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    test_loss, test_iou, test_f1, test_tp, test_fp, test_fn = evaluate(model, test_loader, criterion, device)

    print(f"Mode '{mode.upper()}' Results -> Test Loss: {test_loss:.4f} | Test IoU: {test_iou:.4f} | Test F1: {test_f1:.4f}", flush=True)

    # 6. Save Predictions
    os.makedirs("results/predictions", exist_ok=True)
    model.eval()
    with torch.no_grad():
        test_iter = iter(test_loader)
        images, targets, sample_ids = next(test_iter)
        images_dev = images.to(device)
        logits = model(images_dev)

        for i in range(min(2, images.size(0))):
            save_file = f"results/predictions/{mode}_sample_{i+1}.png"
            save_sample_predictions(
                image_tensor=images[i],
                gt_mask_tensor=targets[i],
                pred_logit_tensor=logits[i],
                sample_id=sample_ids[i],
                save_path=save_file,
                mode=mode
            )

    return {
        'experiment': mode,
        'input_channels': in_channels,
        'best_val_iou': best_val_iou,
        'test_loss': test_loss,
        'test_iou': test_iou,
        'test_f1': test_f1,
        'test_tp': test_tp,
        'test_fp': test_fp,
        'test_fn': test_fn,
        'num_train_samples': num_train_samples,
        'num_val_samples': num_val_samples,
        'num_test_samples': num_test_samples,
        'device': str(device)
    }


def generate_results_csv(results, csv_path="results/ablation_results.csv"):
    """
    Saves metrics for all experiments into a CSV file.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    headers = ['experiment', 'input_channels', 'best_val_iou', 'test_iou', 'test_f1', 'test_tp', 'test_fp', 'test_fn']
    
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for res in results:
            writer.writerow({
                'experiment': res['experiment'],
                'input_channels': res['input_channels'],
                'best_val_iou': f"{res['best_val_iou']:.4f}",
                'test_iou': f"{res['test_iou']:.4f}",
                'test_f1': f"{res['test_f1']:.4f}",
                'test_tp': res['test_tp'],
                'test_fp': res['test_fp'],
                'test_fn': res['test_fn']
            })
    print(f"\nSaved CSV results to '{csv_path}'.", flush=True)


def print_comparison_table(results):
    """
    Prints a formatted summary table of ablation results to standard output.
    """
    print("\n========================================================", flush=True)
    print("           SAR POLARIZATION ABLATION RESULTS            ", flush=True)
    print("========================================================", flush=True)
    print(f"{'Input':<12} {'Input Ch':<10} {'Val IoU':<10} {'Test IoU':<10} {'Test F1':<10}", flush=True)
    print("--------------------------------------------------------", flush=True)
    for res in results:
        mode_label = "VV" if res['experiment'] == 'vv' else ("VH" if res['experiment'] == 'vh' else "VV + VH")
        print(f"{mode_label:<12} {res['input_channels']:<10} {res['best_val_iou']:<10.4f} {res['test_iou']:<10.4f} {res['test_f1']:<10.4f}", flush=True)
    print("========================================================\n", flush=True)


def generate_markdown_report(results, report_path="results/ablation_report.md", epochs=5, batch_size=8, lr=1e-3, seed=42):
    """
    Generates a Markdown experiment report containing objectives, methodology, metrics, and interpretation.
    """
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    vv_res = next((r for r in results if r['experiment'] == 'vv'), None)
    vh_res = next((r for r in results if r['experiment'] == 'vh'), None)
    vv_vh_res = next((r for r in results if r['experiment'] == 'vv_vh'), None)

    best_exp = max(results, key=lambda x: x['test_iou'])
    best_mode_name = "VV + VH" if best_exp['experiment'] == 'vv_vh' else best_exp['experiment'].upper()

    interpretation = f"In this controlled run, **{best_mode_name}** achieved the highest test Flood IoU ({best_exp['test_iou']:.4f}) and F1 score ({best_exp['test_f1']:.4f}). "
    if vv_vh_res and vv_res and vh_res:
        if vv_vh_res['test_iou'] > max(vv_res['test_iou'], vh_res['test_iou']):
            interpretation += "Combining cross-polarized (VH) and co-polarized (VV) channels provided complementary radar backscatter information, improving boundary discrimination over single-polarization baselines."
        else:
            interpretation += f"Single-polarization {best_mode_name} performed competitively compared to dual-polarization input under the current training schedule."

    report_content = f"""# SAR Polarization Ablation Report: Sentinel-1 Flood Detection

**Author / Project:** Research Study inspired by Prof. Antara Dasgupta's SAR Flood Mapping Research  
**Dataset:** Sen1Floods11 (Sentinel-1 SAR)  
**Model Architecture:** PyTorch U-Net Baseline  

---

## 1. Experiment Objective
The goal of this study is to analyze whether using dual Synthetic Aperture Radar (SAR) polarizations (**VV + VH**) provides complementary physical information compared to single-polarization baselines (**VV-only** or **VH-only**) for binary flood segmentation.

---

## 2. Dataset & Preprocessing Setup
- **Dataset:** Sen1Floods11 official train (312 tiles), validation (67 tiles), and test (67 tiles) splits.
- **Tile Dimensions:** 512 × 512 pixels.
- **Preprocessing:** 
  - **VV Channel:** Log-scale decibel clipping to `[-25.0, 0.0] dB`, followed by min-max scaling to `[0.0, 1.0]`.
  - **VH Channel:** Log-scale decibel clipping to `[-32.0, 0.0] dB`, followed by min-max scaling to `[0.0, 1.0]`.
- **Target Labels:** Binary flood masks (`0 = land`, `1 = flood`, `-1 = invalid/cloud/shadow`).

---

## 3. Training & Reproducibility Setup
- **Random Seed:** `{seed}` (applied to PyTorch, NumPy, Python `random`)
- **Optimizer:** Adam (`lr={lr}`)
- **Loss Function:** `MaskedBCEWithLogitsLoss` (ignores `-1` pixels)
- **Batch Size:** `{batch_size}`
- **Epochs:** `{epochs}`
- **Device:** `{results[0]['device']}`
- **Sample Counts:** Train = {results[0]['num_train_samples']}, Val = {results[0]['num_val_samples']}, Test = {results[0]['num_test_samples']}

---

## 4. Quantitative Results

| Experiment Mode | Input Channels | Best Val IoU | Test Loss | Test Flood IoU | Test Flood F1 | True Positives (TP) | False Positives (FP) | False Negatives (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""

    for r in results:
        mode_str = "VV only" if r['experiment'] == 'vv' else ("VH only" if r['experiment'] == 'vh' else "VV + VH")
        report_content += f"| **{mode_str}** | {r['input_channels']} | {r['best_val_iou']:.4f} | {r['test_loss']:.4f} | **{r['test_iou']:.4f}** | **{r['test_f1']:.4f}** | {r['test_tp']} | {r['test_fp']} | {r['test_fn']} |\n"

    report_content += f"""

---

## 5. Scientific Interpretation
{interpretation}

- **VV Polarization (Co-Polarized):** Direct backscatter sensitive to specular reflection off open water.
- **VH Polarization (Cross-Polarized):** Sensitive to volumetric scattering from vegetation and tree canopy over flooded terrain.

---

## 6. Limitations
1. **Limited Epochs:** Results are based on `{epochs}` training epochs without extensive hyperparameter tuning.
2. **Fixed Sensor:** Evaluated exclusively on Sentinel-1 SAR imagery without optical multi-spectral fusion.

---

## 7. Next Experiments
1. **Cross-Dataset Generalization:** Testing trained checkpoints on unseen geographic flood datasets (e.g. S1GFloods).
2. **Foundation / Transformer Models:** Comparing U-Net baselines against vision transformer architectures (SegFormer / Prithvi).
"""

    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"Generated Markdown report at '{report_path}'.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="SAR Polarization Ablation Study on Sen1Floods11")
    parser.add_argument("--input", type=str, choices=['vv', 'vh', 'vv_vh'], default='vv_vh',
                        help="SAR polarization mode to train (vv, vh, or vv_vh)")
    parser.add_argument("--run-all", action="store_true",
                        help="Run all 3 ablation experiments sequentially (VV, VH, VV+VH)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs per experiment")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for DataLoaders")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, choices=['cpu', 'mps', 'cuda'], default='cpu',
                        help="Hardware accelerator device to use (default: cpu)")

    args = parser.parse_args()

    if args.run_all:
        modes = ['vv', 'vh', 'vv_vh']
        all_results = []
        for m in modes:
            res = run_experiment(mode=m, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed, device_setting=args.device)
            all_results.append(res)

        generate_results_csv(all_results)
        print_comparison_table(all_results)
        generate_markdown_report(all_results, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)
    else:
        res = run_experiment(mode=args.input, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed, device_setting=args.device)
        generate_results_csv([res])
        print_comparison_table([res])


if __name__ == "__main__":
    main()
