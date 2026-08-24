"""
Evaluation Runner — Threshold Sweep + Test Evaluation
======================================================

This module handles:
1. Threshold sweep on the VALIDATION set to find optimal threshold
2. Final test evaluation at both default (0.50) and calibrated thresholds
3. Formatted result tables

CRITICAL RULE:
    The threshold is selected using the VALIDATION set ONLY.
    Then it is FROZEN and applied to the test set.
    We NEVER tune the threshold on the test set.
"""

import os
import csv
import torch
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluation.metrics import compute_confusion_matrix, aggregate_metrics


@torch.no_grad()
def threshold_sweep(model: torch.nn.Module,
                    dataloader: DataLoader,
                    device: torch.device,
                    thresholds: list[float] | None = None) -> list[dict]:
    """
    Run a threshold sweep on the validation set.

    For each threshold, compute Precision, Recall, F1, IoU by accumulating
    TP/FP/FN across all batches.

    Args:
        model: Trained model
        dataloader: Validation data loader
        device: Compute device
        thresholds: List of thresholds to evaluate

    Returns:
        List of dicts, each with: threshold, precision, recall, f1, iou, tp, fp, fn
    """
    if thresholds is None:
        thresholds = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50]

    model.eval()

    # Pre-compute all logits once (more efficient than re-running model per threshold)
    all_logits = []
    all_targets = []
    for images, masks in dataloader:
        images = images.to(device)
        logits = model(images)
        all_logits.append(logits.cpu())
        all_targets.append(masks)

    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Sweep thresholds
    results = []
    print(f"\n{'='*75}")
    print(f"  VALIDATION THRESHOLD SWEEP")
    print(f"{'='*75}")
    print(f"  {'Threshold':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'IoU':<12} "
          f"{'TP':<10} {'FP':<10} {'FN':<10}")
    print(f"  {'-'*73}")

    best_f1_tau = 0.50
    best_f1 = -1.0
    best_iou_tau = 0.50
    best_iou = -1.0

    for tau in thresholds:
        cm = compute_confusion_matrix(all_logits, all_targets, threshold=tau)
        m = aggregate_metrics(cm['tp'], cm['fp'], cm['fn'], cm['tn'])

        result = {
            'threshold': tau,
            'precision': m['precision'],
            'recall': m['recall'],
            'f1': m['f1'],
            'iou': m['iou'],
            'tp': cm['tp'],
            'fp': cm['fp'],
            'fn': cm['fn'],
        }
        results.append(result)

        # Track best thresholds
        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_f1_tau = tau
        if m['iou'] > best_iou:
            best_iou = m['iou']
            best_iou_tau = tau

        print(f"  {tau:<12.2f} {m['precision']:<12.4f} {m['recall']:<12.4f} "
              f"{m['f1']:<12.4f} {m['iou']:<12.4f} "
              f"{cm['tp']:<10d} {cm['fp']:<10d} {cm['fn']:<10d}")

    print(f"  {'-'*73}")
    print(f"  Best F1  threshold: {best_f1_tau:.2f} (F1={best_f1:.4f})")
    print(f"  Best IoU threshold: {best_iou_tau:.2f} (IoU={best_iou:.4f})")
    print(f"{'='*75}\n", flush=True)

    return results


@torch.no_grad()
def evaluate_test(model: torch.nn.Module,
                  dataloader: DataLoader,
                  device: torch.device,
                  thresholds: list[float] = None,
                  dataset_name: str = "Sen1Floods11 Test") -> list[dict]:
    """
    Evaluate the model on a test set at specified thresholds.

    Args:
        model: Trained model
        dataloader: Test data loader
        device: Compute device
        thresholds: List of thresholds to evaluate at
        dataset_name: Name for display

    Returns:
        List of result dicts
    """
    if thresholds is None:
        thresholds = [0.50]

    model.eval()

    # Pre-compute logits
    all_logits = []
    all_targets = []
    for images, masks in dataloader:
        images = images.to(device)
        logits = model(images)
        all_logits.append(logits.cpu())
        all_targets.append(masks)

    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    results = []
    print(f"\n{'='*75}")
    print(f"  TEST EVALUATION: {dataset_name}")
    print(f"{'='*75}")
    print(f"  {'Dataset':<20} {'Threshold':<12} {'Precision':<12} {'Recall':<12} "
          f"{'F1':<12} {'IoU':<12}")
    print(f"  {'-'*73}")

    for tau in thresholds:
        cm = compute_confusion_matrix(all_logits, all_targets, threshold=tau)
        m = aggregate_metrics(cm['tp'], cm['fp'], cm['fn'], cm['tn'])

        result = {
            'dataset': dataset_name,
            'threshold': tau,
            'precision': m['precision'],
            'recall': m['recall'],
            'f1': m['f1'],
            'iou': m['iou'],
            'tp': cm['tp'],
            'fp': cm['fp'],
            'fn': cm['fn'],
        }
        results.append(result)

        print(f"  {dataset_name:<20} {tau:<12.2f} {m['precision']:<12.4f} "
              f"{m['recall']:<12.4f} {m['f1']:<12.4f} {m['iou']:<12.4f}")

    print(f"{'='*75}\n", flush=True)
    return results


def save_results_csv(results: list[dict], filepath: str) -> None:
    """Save evaluation results to CSV file."""
    if not results:
        return
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        for r in results:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                            for k, v in r.items()})
    print(f"  Results saved: {filepath}", flush=True)
