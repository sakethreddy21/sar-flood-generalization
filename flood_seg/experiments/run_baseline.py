"""
Run Baseline Experiment — VV+VH Flood Segmentation
====================================================

This script runs the complete baseline experiment:
    1. Set reproducibility seeds
    2. Load Sen1Floods11 dataset (VV+VH mode)
    3. Train SmallUNet with BCEWithLogitsLoss
    4. Run validation threshold sweep
    5. Evaluate on test set at default (0.50) and calibrated thresholds
    6. Generate visualizations
    7. Save all results

Usage:
    python flood_seg/experiments/run_baseline.py
    python flood_seg/experiments/run_baseline.py --epochs 10 --device mps
"""

import os
import sys
import argparse
import yaml

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
workspace_root = os.path.dirname(project_root)
sys.path.insert(0, workspace_root)

from data.dataset import get_dataloaders, print_dataset_diagnostics, Sen1Floods11Dataset
from training.train import train
from evaluation.evaluate import threshold_sweep, evaluate_test, save_results_csv
from utils.seed import set_seed, get_device, print_system_info
from utils.checkpoint import load_model_weights
from utils.visualization import visualize_test_samples
from models.unet import SmallUNet


def main():
    parser = argparse.ArgumentParser(description="Baseline VV+VH Flood Segmentation")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    # --- Step 1: Reproducibility ---
    set_seed(args.seed)
    device = get_device(args.device)
    print_system_info(args.seed, device)

    # --- Step 2: Load dataset ---
    print("\n" + "="*60)
    print("  LOADING DATASET")
    print("="*60)
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mode="vv_vh"
    )

    # Print diagnostics for training split
    train_ds = Sen1Floods11Dataset(split="train", mode="vv_vh")
    print_dataset_diagnostics(train_ds, num_samples=20)

    # --- Step 3: Train ---
    results_dir = os.path.join(project_root, "results")
    train_result = train(
        train_loader=train_loader,
        val_loader=val_loader,
        in_channels=2,
        epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        device=device,
        checkpoint_dir=os.path.join(results_dir, "checkpoints"),
        experiment_name="baseline_vv_vh",
        loss_type="bce",
    )

    # --- Step 4: Threshold sweep on VALIDATION set ---
    # Load best checkpoint
    model = SmallUNet(in_channels=2, out_channels=1).to(device)
    load_model_weights(train_result['checkpoint_path'], model, device)

    sweep_results = threshold_sweep(model, val_loader, device)

    # Find best thresholds
    best_f1_result = max(sweep_results, key=lambda r: r['f1'])
    best_iou_result = max(sweep_results, key=lambda r: r['iou'])
    calibrated_threshold = best_iou_result['threshold']

    print(f"  Selected calibrated threshold: {calibrated_threshold:.2f} "
          f"(Val IoU={best_iou_result['iou']:.4f})")

    # Save threshold sweep results
    save_results_csv(sweep_results,
                     os.path.join(results_dir, "threshold_sweep.csv"))

    # --- Step 5: Test evaluation ---
    test_results = evaluate_test(
        model, test_loader, device,
        thresholds=[0.50, calibrated_threshold],
        dataset_name="Sen1Floods11 Test"
    )
    save_results_csv(test_results,
                     os.path.join(results_dir, "test_results.csv"))

    # --- Step 6: Visualizations ---
    visualize_test_samples(
        model, test_loader, device,
        threshold=calibrated_threshold,
        mode="vv_vh",
        num_samples=5,
        save_dir=os.path.join(results_dir, "visualizations"),
        experiment_name="baseline_vv_vh",
    )

    # --- Step 7: Save experiment config ---
    experiment_record = {
        'experiment': 'baseline_vv_vh',
        'model': 'SmallUNet',
        'input_channels': 2,
        'mode': 'vv_vh',
        'loss': 'bce',
        'epochs_trained': train_result['best_epoch'],
        'learning_rate': args.lr,
        'batch_size': args.batch_size,
        'seed': args.seed,
        'device': str(device),
        'best_val_iou': train_result['best_val_iou'],
        'calibrated_threshold': calibrated_threshold,
    }
    # Add test metrics
    for r in test_results:
        tau_label = "default" if r['threshold'] == 0.50 else "calibrated"
        experiment_record[f'test_{tau_label}_precision'] = r['precision']
        experiment_record[f'test_{tau_label}_recall'] = r['recall']
        experiment_record[f'test_{tau_label}_f1'] = r['f1']
        experiment_record[f'test_{tau_label}_iou'] = r['iou']

    save_results_csv([experiment_record],
                     os.path.join(results_dir, "experiments.csv"))

    print("\n" + "="*60)
    print("  BASELINE EXPERIMENT COMPLETE")
    print("="*60)
    print(f"  All results saved to: {results_dir}/")
    print("="*60 + "\n", flush=True)


if __name__ == "__main__":
    main()
