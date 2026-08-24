"""
Run SAR Channel Ablation Study
================================

Controlled experiment comparing three input configurations:
    A) VV only  (1 channel)
    B) VH only  (1 channel)
    C) VV + VH  (2 channels)

Everything else is IDENTICAL across all three experiments:
    - Same dataset split
    - Same epochs
    - Same optimizer (Adam)
    - Same learning rate
    - Same preprocessing
    - Same evaluation protocol
    - Same random seed

This isolates the effect of the input channels on flood detection performance.

Additionally, runs ONE improvement ablation (Dice+BCE loss vs BCE-only)
as a controlled experiment.

Usage:
    python flood_seg/experiments/run_ablation.py
    python flood_seg/experiments/run_ablation.py --epochs 10 --device mps
"""

import os
import sys
import csv
import argparse

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
workspace_root = os.path.dirname(project_root)
sys.path.insert(0, workspace_root)

from data.dataset import get_dataloaders
from training.train import train
from evaluation.evaluate import threshold_sweep, evaluate_test, save_results_csv
from utils.seed import set_seed, get_device, print_system_info
from utils.checkpoint import load_model_weights
from utils.visualization import visualize_test_samples
from models.unet import SmallUNet


def run_single_ablation(mode: str,
                        loss_type: str,
                        args,
                        device,
                        results_dir: str) -> dict:
    """
    Run a single ablation experiment.

    Args:
        mode: SAR channel mode ("vv", "vh", or "vv_vh")
        loss_type: "bce" or "dice_bce"
        args: Command-line arguments
        device: Compute device
        results_dir: Directory for results

    Returns:
        dict with experiment results
    """
    # Reset seed for fair comparison
    set_seed(args.seed)

    in_channels = 1 if mode in ("vv", "vh") else 2
    exp_name = f"ablation_{mode}_{loss_type}"

    print(f"\n{'#'*60}")
    print(f"  ABLATION EXPERIMENT: {mode.upper()} | Loss: {loss_type}")
    print(f"  Input channels: {in_channels}")
    print(f"{'#'*60}\n", flush=True)

    # Load dataset for this mode
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mode=mode
    )

    # Train
    train_result = train(
        train_loader=train_loader,
        val_loader=val_loader,
        in_channels=in_channels,
        epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        device=device,
        checkpoint_dir=os.path.join(results_dir, "checkpoints"),
        experiment_name=exp_name,
        loss_type=loss_type,
    )

    # Load best checkpoint and run threshold sweep
    model = SmallUNet(in_channels=in_channels, out_channels=1).to(device)
    load_model_weights(train_result['checkpoint_path'], model, device)

    sweep_results = threshold_sweep(model, val_loader, device)
    best_iou_result = max(sweep_results, key=lambda r: r['iou'])
    calibrated_threshold = best_iou_result['threshold']

    # Test evaluation
    test_results = evaluate_test(
        model, test_loader, device,
        thresholds=[0.50, calibrated_threshold],
        dataset_name=f"Test ({mode.upper()})"
    )

    # Visualizations
    visualize_test_samples(
        model, test_loader, device,
        threshold=calibrated_threshold,
        mode=mode,
        num_samples=3,
        save_dir=os.path.join(results_dir, "visualizations"),
        experiment_name=exp_name,
    )

    # Build result record
    test_default = next(r for r in test_results if r['threshold'] == 0.50)
    test_cal = next(r for r in test_results if r['threshold'] == calibrated_threshold)

    return {
        'experiment': exp_name,
        'mode': mode,
        'input_channels': in_channels,
        'loss_type': loss_type,
        'epochs_trained': train_result['best_epoch'],
        'best_val_iou': train_result['best_val_iou'],
        'calibrated_threshold': calibrated_threshold,
        'test_precision_050': test_default['precision'],
        'test_recall_050': test_default['recall'],
        'test_f1_050': test_default['f1'],
        'test_iou_050': test_default['iou'],
        'test_precision_cal': test_cal['precision'],
        'test_recall_cal': test_cal['recall'],
        'test_f1_cal': test_cal['f1'],
        'test_iou_cal': test_cal['iou'],
    }


def main():
    parser = argparse.ArgumentParser(description="SAR Channel Ablation Study")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--skip-loss-ablation", action="store_true",
                        help="Skip the Dice+BCE loss ablation")
    args = parser.parse_args()

    device = get_device(args.device)
    print_system_info(args.seed, device)

    results_dir = os.path.join(project_root, "results")
    all_results = []

    # ===============================
    # ABLATION 1: Channel comparison
    # ===============================
    print("\n" + "="*60)
    print("  ABLATION 1: SAR CHANNEL COMPARISON")
    print("  VV-only vs VH-only vs VV+VH")
    print("="*60 + "\n", flush=True)

    for mode in ["vv", "vh", "vv_vh"]:
        result = run_single_ablation(mode, "bce", args, device, results_dir)
        all_results.append(result)

    # ===============================
    # ABLATION 2: Loss function (Dice+BCE vs BCE-only)
    # ===============================
    if not args.skip_loss_ablation:
        print("\n" + "="*60)
        print("  ABLATION 2: LOSS FUNCTION COMPARISON")
        print("  BCE-only vs Dice+BCE (VV+VH mode)")
        print("="*60 + "\n", flush=True)

        result = run_single_ablation("vv_vh", "dice_bce", args, device, results_dir)
        all_results.append(result)

    # ===============================
    # Save combined results
    # ===============================
    save_results_csv(all_results,
                     os.path.join(results_dir, "ablation_results.csv"))

    # Print summary table
    print("\n" + "="*75)
    print("  ABLATION RESULTS SUMMARY")
    print("="*75)
    print(f"  {'Experiment':<25} {'Mode':<8} {'Loss':<10} {'Val IoU':<10} "
          f"{'Test F1':<10} {'Test IoU':<10} {'Threshold':<10}")
    print(f"  {'-'*73}")
    for r in all_results:
        print(f"  {r['experiment']:<25} {r['mode']:<8} {r['loss_type']:<10} "
              f"{r['best_val_iou']:<10.4f} {r['test_f1_cal']:<10.4f} "
              f"{r['test_iou_cal']:<10.4f} {r['calibrated_threshold']:<10.2f}")
    print("="*75 + "\n", flush=True)


if __name__ == "__main__":
    main()
