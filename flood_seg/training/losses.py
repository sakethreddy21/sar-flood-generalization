"""
Loss Functions for Flood Segmentation
======================================

MASKED BINARY CROSS-ENTROPY WITH LOGITS:
-----------------------------------------
In remote sensing, some pixels have no valid annotation:
    - Cloud shadows obscure the ground
    - Pixels outside the satellite's observation swath
    - Areas where the annotator was uncertain

These are marked with label = -1 in Sen1Floods11.

Standard BCEWithLogitsLoss assumes ALL target values are 0 or 1.
If we pass -1 values, the loss computation becomes meaningless and
corrupts the gradient signal during backpropagation.

Our MaskedBCEWithLogitsLoss:
    1. Identifies valid pixels (target >= 0)
    2. Extracts only those pixels from logits and targets
    3. Computes BCE loss ONLY on valid pixels

This ensures the model is NOT penalized or rewarded for pixels
where we don't know the true label.

WHY BCEWithLogitsLoss (not BCELoss)?
    BCEWithLogitsLoss = sigmoid + BCE in one step, using the log-sum-exp
    trick for numerical stability. This avoids:
    - Overflow from sigmoid on large positive logits
    - Underflow (log(0)) on small probabilities

DICE + BCE COMBINED LOSS:
--------------------------
Dice loss directly optimizes F1/Dice score, which is better for
class-imbalanced segmentation (floods are rare). Combining with
BCE provides stable gradients from BCE plus overlap-focused learning
from Dice.
"""

import torch
import torch.nn as nn


class MaskedBCEWithLogitsLoss(nn.Module):
    """
    Binary Cross-Entropy loss that ignores invalid pixels (label < 0).

    Pipeline:
        logits (B, 1, H, W) + targets (B, H, W)
        → filter to valid pixels only
        → BCEWithLogitsLoss on valid pixels
        → scalar loss for backpropagation
    """

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='mean')

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Raw model output, shape (B, 1, H, W)
            targets: Ground truth, shape (B, H, W) or (B, 1, H, W)
                     Values: -1 (invalid), 0 (land), 1 (flood)

        Returns:
            Scalar loss tensor (differentiable for backprop)
        """
        # Ensure targets have shape (B, 1, H, W) to match logits
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)

        # Create valid mask (where target >= 0) and clamp invalid (-1) targets to 0 for numerical safety
        valid_mask = (targets >= 0).float()
        num_valid = valid_mask.sum()

        if num_valid == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        targets_clamped = torch.clamp(targets.float(), 0.0, 1.0)
        
        # Elementwise unreduced BCE
        bce_unreduced = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets_clamped, reduction='none'
        )

        # Masked mean loss
        loss = (bce_unreduced * valid_mask).sum() / (num_valid + 1e-7)
        return loss


class MaskedDiceBCELoss(nn.Module):
    """
    Combined Dice + BCE loss that ignores invalid pixels (label < 0).

    Total loss = dice_weight * DiceLoss + bce_weight * BCELoss

    Dice loss directly optimizes spatial overlap (related to F1/IoU),
    while BCE provides stable per-pixel gradients.

    This combination is effective for class-imbalanced segmentation tasks.
    """

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0,
                 smooth: float = 1.0):
        """
        Args:
            dice_weight: Weight for dice loss component
            bce_weight: Weight for BCE loss component
            smooth: Smoothing constant to avoid division by zero in dice
        """
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Raw model output, shape (B, 1, H, W)
            targets: Ground truth, shape (B, H, W) or (B, 1, H, W)

        Returns:
            Scalar combined loss
        """
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)

        valid_mask = (targets >= 0).float()
        num_valid = valid_mask.sum()

        if num_valid == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        targets_clamped = torch.clamp(targets.float(), 0.0, 1.0)

        # 1. BCE component (masked)
        bce_unreduced = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets_clamped, reduction='none'
        )
        bce_loss = (bce_unreduced * valid_mask).sum() / (num_valid + 1e-7)

        # 2. Dice component (masked)
        probs = torch.sigmoid(logits) * valid_mask
        targets_masked = targets_clamped * valid_mask

        intersection = (probs * targets_masked).sum()
        union = probs.sum() + targets_masked.sum()
        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice_score

        # Combined loss
        total_loss = self.dice_weight * dice_loss + self.bce_weight * bce_loss
        return total_loss


# ===========================================================================
# Self-test
# ===========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  LOSS FUNCTIONS — SELF-TEST")
    print("=" * 60)

    # Test MaskedBCEWithLogitsLoss
    bce_loss = MaskedBCEWithLogitsLoss()

    # Perfect prediction: high logit for flood, low for non-flood
    logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]], requires_grad=True)
    targets = torch.tensor([[[1, 0], [0, 1]]])
    loss_val = bce_loss(logits, targets)
    print(f"  BCE perfect prediction loss: {loss_val.item():.6f} (should be ~0)")
    assert loss_val.item() < 0.001

    # Test with invalid pixels
    targets_inv = torch.tensor([[[1, -1], [-1, 0]]])
    loss_inv = bce_loss(logits, targets_inv)
    print(f"  BCE with invalid pixels loss: {loss_inv.item():.6f}")

    # Test all invalid
    targets_all_inv = torch.tensor([[[-1, -1], [-1, -1]]])
    loss_all_inv = bce_loss(logits, targets_all_inv)
    print(f"  BCE all invalid loss: {loss_all_inv.item():.6f} (should be 0)")
    assert loss_all_inv.item() == 0.0

    # Test MaskedDiceBCELoss
    dice_bce = MaskedDiceBCELoss()
    logits2 = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]], requires_grad=True)
    loss_dice = dice_bce(logits2, targets)
    print(f"  Dice+BCE perfect prediction loss: {loss_dice.item():.6f}")
    assert loss_dice.requires_grad  # Should be differentiable

    print("\n✓ All loss function self-tests passed!")
