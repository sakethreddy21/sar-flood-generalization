"""
Segmentation Metrics — Computed from Scratch
=============================================

All metrics are computed from the four fundamental quantities:

    TP (True Positives):  Pixels correctly predicted as FLOOD
    FP (False Positives): Pixels incorrectly predicted as FLOOD (actually land)
    FN (False Negatives): Pixels incorrectly predicted as LAND (actually flood)
    TN (True Negatives):  Pixels correctly predicted as LAND

From these:
    Precision = TP / (TP + FP)
        "Of all pixels the model said are flood, how many actually are?"
        High precision = few false alarms.

    Recall = TP / (TP + FN)
        "Of all actual flood pixels, how many did the model detect?"
        High recall = few missed floods.

    F1 = 2 * Precision * Recall / (Precision + Recall) = 2*TP / (2*TP + FP + FN)
        Harmonic mean of Precision and Recall.
        Balances both types of errors equally.

    IoU = TP / (TP + FP + FN)
        Intersection over Union (Jaccard Index).
        Measures spatial overlap between predicted flood and true flood.
        Always ≤ F1 for the same prediction.

IMPORTANT:
----------
- We compute metrics ONLY for the FLOOD class (label=1).
- Pixels with label=-1 (invalid) are EXCLUDED from all calculations.
- We distinguish: probability → threshold → binary prediction
- Default threshold is 0.50, but it is CONFIGURABLE.
"""

import torch
import numpy as np


def compute_confusion_matrix(logits: torch.Tensor,
                             targets: torch.Tensor,
                             threshold: float = 0.5) -> dict:
    """
    Compute TP, FP, FN, TN for the FLOOD class from raw model logits.

    The pipeline is:
        logits → sigmoid → probabilities → threshold → binary prediction
                                                          ↓
                                                    compare with ground truth
                                                          ↓
                                                    TP, FP, FN, TN

    Args:
        logits: Raw model output, shape (B, 1, H, W)
        targets: Ground truth mask, shape (B, H, W), values in {-1, 0, 1}
        threshold: Probability threshold for flood prediction (default 0.5)

    Returns:
        dict with keys: 'tp', 'fp', 'fn', 'tn' (all integers)
    """
    with torch.no_grad():
        # Step 1: logits → probabilities via sigmoid
        # sigmoid(x) maps any real number to (0, 1)
        # sigmoid(0) = 0.5, sigmoid(+∞) = 1.0, sigmoid(-∞) = 0.0
        probs = torch.sigmoid(logits).squeeze(1)  # (B, H, W)

        # Step 2: probabilities → binary predictions using threshold
        preds = (probs > threshold).long()  # (B, H, W), values 0 or 1

        # Step 3: Create mask of valid pixels (exclude -1 labels)
        valid_mask = (targets >= 0)

        # Step 4: Extract valid predictions and targets
        valid_preds = preds[valid_mask]
        valid_targets = targets[valid_mask]

        # Step 5: Compute confusion matrix elements for FLOOD class (label=1)
        tp = int(torch.sum((valid_preds == 1) & (valid_targets == 1)).item())
        fp = int(torch.sum((valid_preds == 1) & (valid_targets == 0)).item())
        fn = int(torch.sum((valid_preds == 0) & (valid_targets == 1)).item())
        tn = int(torch.sum((valid_preds == 0) & (valid_targets == 0)).item())

    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}


def precision_from_counts(tp: int, fp: int) -> float:
    """
    Precision = TP / (TP + FP)

    Handles zero denominator safely (returns 0.0 if no positive predictions).
    """
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)


def recall_from_counts(tp: int, fn: int) -> float:
    """
    Recall = TP / (TP + FN)

    Handles zero denominator safely (returns 0.0 if no actual flood pixels).
    """
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    """
    F1 = 2*TP / (2*TP + FP + FN)

    Equivalent to: 2 * Precision * Recall / (Precision + Recall)
    Handles zero denominator safely.
    """
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return (2 * tp) / denom


def iou_from_counts(tp: int, fp: int, fn: int) -> float:
    """
    IoU = TP / (TP + FP + FN)

    Also known as Jaccard Index.
    Handles zero denominator safely.
    """
    denom = tp + fp + fn
    if denom == 0:
        return 0.0
    return tp / denom


def compute_all_metrics(logits: torch.Tensor,
                        targets: torch.Tensor,
                        threshold: float = 0.5) -> dict:
    """
    Compute all segmentation metrics in one call.

    Args:
        logits: Raw model output, shape (B, 1, H, W)
        targets: Ground truth, shape (B, H, W), values {-1, 0, 1}
        threshold: Probability threshold (default 0.5)

    Returns:
        dict with: tp, fp, fn, tn, precision, recall, f1, iou
    """
    cm = compute_confusion_matrix(logits, targets, threshold)
    tp, fp, fn, tn = cm['tp'], cm['fp'], cm['fn'], cm['tn']

    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'precision': precision_from_counts(tp, fp),
        'recall': recall_from_counts(tp, fn),
        'f1': f1_from_counts(tp, fp, fn),
        'iou': iou_from_counts(tp, fp, fn),
    }


def aggregate_metrics(tp_total: int, fp_total: int,
                      fn_total: int, tn_total: int) -> dict:
    """
    Compute metrics from accumulated TP/FP/FN/TN counts across batches.

    This gives GLOBAL metrics (micro-averaged), which is the correct way
    to compute metrics for segmentation — we accumulate pixel counts across
    the entire dataset, then compute metrics once.

    Args:
        tp_total, fp_total, fn_total, tn_total: Accumulated counts

    Returns:
        dict with: precision, recall, f1, iou
    """
    return {
        'precision': precision_from_counts(tp_total, fp_total),
        'recall': recall_from_counts(tp_total, fn_total),
        'f1': f1_from_counts(tp_total, fp_total, fn_total),
        'iou': iou_from_counts(tp_total, fp_total, fn_total),
    }


# ===========================================================================
# Self-test: verify metrics with known values
# ===========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  METRICS MODULE — SELF-TEST")
    print("=" * 60)

    # Test 1: Perfect prediction
    logits = torch.tensor([[[[10.0, 10.0], [-10.0, -10.0]]]])  # (1,1,2,2)
    targets = torch.tensor([[[1, 1], [0, 0]]])  # (1,2,2)
    m = compute_all_metrics(logits, targets, threshold=0.5)
    assert m['tp'] == 2 and m['fp'] == 0 and m['fn'] == 0 and m['tn'] == 2
    assert abs(m['precision'] - 1.0) < 1e-6
    assert abs(m['recall'] - 1.0) < 1e-6
    assert abs(m['f1'] - 1.0) < 1e-6
    assert abs(m['iou'] - 1.0) < 1e-6
    print("  Test 1 (perfect prediction): ✓")

    # Test 2: With invalid pixels (-1)
    targets_with_invalid = torch.tensor([[[1, -1], [0, 0]]])
    m2 = compute_all_metrics(logits, targets_with_invalid, threshold=0.5)
    assert m2['tp'] == 1  # Only one valid flood pixel
    assert m2['tn'] == 2  # Two valid non-flood pixels
    print("  Test 2 (invalid pixel handling): ✓")

    # Test 3: All false positives
    logits_all_pos = torch.tensor([[[[10.0, 10.0], [10.0, 10.0]]]])
    targets_all_neg = torch.tensor([[[0, 0], [0, 0]]])
    m3 = compute_all_metrics(logits_all_pos, targets_all_neg)
    assert m3['tp'] == 0 and m3['fp'] == 4
    assert m3['precision'] == 0.0
    print("  Test 3 (all false positives): ✓")

    # Test 4: Known precision/recall/F1
    # TP=3, FP=1, FN=2 → P=3/4=0.75, R=3/5=0.6, F1=2*3/(2*3+1+2)=6/9≈0.667
    assert abs(precision_from_counts(3, 1) - 0.75) < 1e-6
    assert abs(recall_from_counts(3, 2) - 0.6) < 1e-6
    assert abs(f1_from_counts(3, 1, 2) - 6/9) < 1e-6
    assert abs(iou_from_counts(3, 1, 2) - 3/6) < 1e-6
    print("  Test 4 (known values): ✓")

    # Test 5: Zero denominators
    assert precision_from_counts(0, 0) == 0.0
    assert recall_from_counts(0, 0) == 0.0
    assert f1_from_counts(0, 0, 0) == 0.0
    assert iou_from_counts(0, 0, 0) == 0.0
    print("  Test 5 (zero denominators): ✓")

    print("\n✓ All metrics self-tests passed!")
