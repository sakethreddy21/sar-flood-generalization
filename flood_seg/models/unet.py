"""
SmallUNet — U-Net Architecture for Binary Flood Segmentation
=============================================================

Built from scratch for understanding every component.

ARCHITECTURE OVERVIEW:
----------------------
U-Net has a symmetric encoder-decoder structure shaped like the letter "U":

                        Input (2, 512, 512)
                            │
                        ┌───▼───┐
                        │ enc1  │ DoubleConv: 2 → 64 channels
                        │512x512│
                        └───┬───┘ ──────── skip connection 1 ──────┐
                            │ MaxPool 2x2                          │
                        ┌───▼───┐                                  │
                        │ enc2  │ DoubleConv: 64 → 128 channels    │
                        │256x256│                                  │
                        └───┬───┘ ──────── skip connection 2 ──┐   │
                            │ MaxPool 2x2                      │   │
                        ┌───▼───┐                              │   │
                        │ enc3  │ DoubleConv: 128 → 256        │   │
                        │128x128│                              │   │
                        └───┬───┘ ─── skip connection 3 ──┐    │   │
                            │ MaxPool 2x2                 │    │   │
                        ┌───▼───┐                         │    │   │
                        │ enc4  │ DoubleConv: 256 → 512   │    │   │
                        │ 64x64 │                         │    │   │
                        └───┬───┘ skip connection 4 ─┐    │    │   │
                            │ MaxPool 2x2            │    │    │   │
                        ┌───▼────┐                   │    │    │   │
                        │ bottle │ 512 → 1024        │    │    │   │
                        │ 32x32  │ (deepest layer)   │    │    │   │
                        └───┬────┘                   │    │    │   │
                            │ Upsample 2x            │    │    │   │
                        ┌───▼───┐                    │    │    │   │
                        │ dec4  │ cat(1024+512)→512   │    │    │   │
                        │ 64x64 │◄───────────────────┘    │    │   │
                        └───┬───┘                         │    │   │
                            │ Upsample 2x                 │    │   │
                        ┌───▼───┐                         │    │   │
                        │ dec3  │ cat(512+256)→256         │    │   │
                        │128x128│◄────────────────────────┘    │   │
                        └───┬───┘                              │   │
                            │ Upsample 2x                      │   │
                        ┌───▼───┐                              │   │
                        │ dec2  │ cat(256+128)→128              │   │
                        │256x256│◄─────────────────────────────┘   │
                        └───┬───┘                                  │
                            │ Upsample 2x                          │
                        ┌───▼───┐                                  │
                        │ dec1  │ cat(128+64)→64                   │
                        │512x512│◄─────────────────────────────────┘
                        └───┬───┘
                            │ 1x1 Conv
                        ┌───▼───┐
                        │output │ 64 → 1 channel (logits)
                        │512x512│
                        └───────┘

KEY DESIGN DECISIONS:
---------------------

1. WHY ONE OUTPUT CHANNEL?
   Binary segmentation: each pixel is either flood (1) or non-flood (0).
   One output channel gives a single logit value per pixel.
   Logit > 0 → model predicts flood, logit < 0 → model predicts non-flood.

2. WHY OUTPUT LOGITS (NOT PROBABILITIES)?
   The model outputs raw logits (unconstrained real numbers).
   BCEWithLogitsLoss internally applies sigmoid + BCE in a numerically stable way.
   Applying sigmoid inside the model AND again in the loss would be DOUBLE sigmoid,
   which squashes gradients and breaks training.
   Sigmoid is applied ONLY at inference time to get probabilities.

3. WHAT DO SKIP CONNECTIONS PRESERVE?
   MaxPool reduces spatial resolution (512→256→128→64→32) to capture WHAT
   objects are in the image, but loses WHERE they are (precise boundaries).
   Skip connections pass high-resolution features directly from the encoder
   to the decoder, restoring precise spatial boundaries.
   Without skip connections, the decoder would produce blurry segmentation maps.

4. WHAT DOES EACH ENCODER BLOCK DO?
   Two 3×3 convolutions with BatchNorm and ReLU:
   - Conv 3×3 (padding=1) extracts local spatial features without changing H, W
   - BatchNorm normalizes activations for stable training
   - ReLU introduces non-linearity (the model can learn non-linear boundaries)
   Then MaxPool 2×2 halves the spatial dimensions to expand the receptive field.

5. WHAT DOES EACH DECODER BLOCK DO?
   - Upsample 2× doubles spatial resolution using bilinear interpolation
   - Concatenate with the corresponding encoder feature map (skip connection)
   - Two 3×3 convolutions refine the combined features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Two consecutive (Conv2d → BatchNorm → ReLU) blocks.

    This is the fundamental building block of U-Net. Each block:
    1. Conv2d with kernel_size=3, padding=1: extracts spatial features
       while maintaining the spatial dimensions (H, W stay the same).
    2. BatchNorm2d: normalizes each feature channel's activations across
       the batch. This stabilizes training and allows higher learning rates.
    3. ReLU: introduces non-linearity. Without it, stacking convolutions
       would be equivalent to a single linear transformation.

    Args:
        in_channels: Number of input feature channels
        out_channels: Number of output feature channels
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            # First convolution
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # Second convolution
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    """
    U-Net Encoder (Contracting Path).

    Takes the input image and progressively:
    1. Extracts deeper features using DoubleConv blocks
    2. Reduces spatial resolution using MaxPool2d (halves H, W)

    Produces a list of feature maps at each resolution for skip connections.
    """

    def __init__(self, in_channels: int):
        super().__init__()

        # Level 1: Input → 64 channels, 512×512
        self.enc1 = DoubleConv(in_channels, 64)

        # Level 2: MaxPool + 64 → 128 channels, 256×256
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc2 = DoubleConv(64, 128)

        # Level 3: MaxPool + 128 → 256 channels, 128×128
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc3 = DoubleConv(128, 256)

        # Level 4: MaxPool + 256 → 512 channels, 64×64
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc4 = DoubleConv(256, 512)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Returns:
            x4: Output of the deepest encoder level (512 channels, 64×64)
            skips: [enc1_out, enc2_out, enc3_out, enc4_out] for skip connections
        """
        # Each encoder level: DoubleConv → save for skip → MaxPool
        e1 = self.enc1(x)      # (B, 64, 512, 512)
        e2 = self.enc2(self.pool1(e1))  # (B, 128, 256, 256)
        e3 = self.enc3(self.pool2(e2))  # (B, 256, 128, 128)
        e4 = self.enc4(self.pool3(e3))  # (B, 512, 64, 64)

        skips = [e1, e2, e3, e4]
        return e4, skips


class Bottleneck(nn.Module):
    """
    U-Net Bottleneck — the deepest layer of the network.

    This is where the spatial resolution is smallest (32×32 for 512×512 input)
    but the number of feature channels is largest (1024).

    The bottleneck captures the most abstract, global context about the image.
    """

    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(512, 1024)  # 512 → 1024 channels, 32×32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))  # (B, 1024, 32, 32)


class DecoderBlock(nn.Module):
    """
    Single U-Net Decoder block (one upsampling step).

    Each decoder block:
    1. Upsamples the input feature map by 2× (bilinear interpolation)
    2. Concatenates with the corresponding encoder skip connection
    3. Applies DoubleConv to blend the upsampled and skip features

    The concatenation is the KEY operation: it combines:
    - Deep semantic features (from upsampled input): "WHAT is here"
    - High-resolution spatial features (from skip): "WHERE exactly"

    Args:
        in_channels: Channels from the deeper level (before concatenation)
        skip_channels: Channels from the corresponding encoder skip connection
        out_channels: Output channels after DoubleConv
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        # Bilinear upsampling doubles spatial dimensions
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # DoubleConv processes concatenated features (in_channels + skip_channels)
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature map from deeper decoder level (lower resolution)
            skip: Feature map from corresponding encoder level (higher resolution)
        """
        # Step 1: Upsample to double the spatial dimensions
        x = self.upsample(x)

        # Step 2: Handle potential size mismatches from odd dimensions
        # (e.g., 63×63 upsampled to 126×126 but skip is 128×128)
        diff_h = skip.size(2) - x.size(2)
        diff_w = skip.size(3) - x.size(3)
        if diff_h > 0 or diff_w > 0:
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                          diff_h // 2, diff_h - diff_h // 2])

        # Step 3: Concatenate along channel dimension
        # e.g., x has 1024 channels + skip has 512 channels → 1536 channels
        x = torch.cat([skip, x], dim=1)

        # Step 4: Refine with DoubleConv
        return self.conv(x)


class Decoder(nn.Module):
    """
    U-Net Decoder (Expanding Path).

    Progressively upsamples and refines features, using skip connections
    from the encoder to restore spatial precision.
    """

    def __init__(self):
        super().__init__()
        # Level 4→3: 1024 + 512(skip) → 512 channels, 64×64
        self.dec4 = DecoderBlock(in_channels=1024, skip_channels=512, out_channels=512)
        # Level 3→2: 512 + 256(skip) → 256 channels, 128×128
        self.dec3 = DecoderBlock(in_channels=512, skip_channels=256, out_channels=256)
        # Level 2→1: 256 + 128(skip) → 128 channels, 256×256
        self.dec2 = DecoderBlock(in_channels=256, skip_channels=128, out_channels=128)
        # Level 1→output: 128 + 64(skip) → 64 channels, 512×512
        self.dec1 = DecoderBlock(in_channels=128, skip_channels=64, out_channels=64)

    def forward(self, x: torch.Tensor,
                skips: list[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: Bottleneck output (B, 1024, 32, 32)
            skips: [enc1, enc2, enc3, enc4] from Encoder
        """
        e1, e2, e3, e4 = skips

        x = self.dec4(x, e4)   # (B, 512, 64, 64)
        x = self.dec3(x, e3)   # (B, 256, 128, 128)
        x = self.dec2(x, e2)   # (B, 128, 256, 256)
        x = self.dec1(x, e1)   # (B, 64, 512, 512)

        return x


class SmallUNet(nn.Module):
    """
    Complete U-Net model for binary flood segmentation.

    Architecture:
        Encoder → Bottleneck → Decoder → 1×1 Conv → Logits

    The model outputs RAW LOGITS, not probabilities.
    - During training: pass logits directly to BCEWithLogitsLoss
    - During inference: apply torch.sigmoid(logits) to get probabilities,
      then threshold (e.g., prob > 0.5) to get binary predictions.

    Args:
        in_channels: Number of input channels (1 for VV/VH-only, 2 for VV+VH)
        out_channels: Number of output channels (1 for binary segmentation)
    """

    def __init__(self, in_channels: int = 2, out_channels: int = 1):
        super().__init__()

        self.encoder = Encoder(in_channels)
        self.bottleneck = Bottleneck()
        self.decoder = Decoder()

        # Final 1×1 convolution: maps 64 feature channels to 1 output logit per pixel.
        # 1×1 conv is like a per-pixel linear classifier on top of the learned features.
        self.output_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the entire U-Net.

        Args:
            x: Input tensor, shape (B, C, H, W)
               B = batch size
               C = number of input channels (1 or 2)
               H, W = spatial dimensions (512, 512)

        Returns:
            logits: Raw model output, shape (B, 1, H, W)
                    Positive logit → model predicts flood
                    Negative logit → model predicts non-flood
                    DO NOT apply sigmoid here — it happens in the loss or at inference.
        """
        # Encoder: extract multi-scale features + save skip connections
        enc_out, skips = self.encoder(x)

        # Bottleneck: deepest feature extraction
        bottleneck_out = self.bottleneck(enc_out)

        # Decoder: upsample with skip connections to restore spatial resolution
        decoded = self.decoder(bottleneck_out, skips)

        # Final 1×1 conv: project 64 features → 1 logit per pixel
        logits = self.output_conv(decoded)

        return logits


# ===========================================================================
# Self-test: verify architecture produces correct output shapes
# ===========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  SmallUNet ARCHITECTURE — SELF-TEST")
    print("=" * 60)

    for in_ch in [1, 2]:
        model = SmallUNet(in_channels=in_ch, out_channels=1)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Test forward pass with dummy input
        dummy = torch.randn(2, in_ch, 512, 512)
        logits = model(dummy)

        print(f"\n  in_channels={in_ch}:")
        print(f"    Input shape  : {dummy.shape}")
        print(f"    Output shape : {logits.shape}")
        print(f"    Total params : {total_params:,}")
        print(f"    Trainable    : {trainable_params:,}")

        # Verify output shape
        assert logits.shape == (2, 1, 512, 512), \
            f"Expected (2, 1, 512, 512), got {logits.shape}"

        # Verify output is logits (unconstrained, can be negative or positive)
        print(f"    Output range : [{logits.min():.4f}, {logits.max():.4f}]")
        print(f"    ✓ Passed")

    # Test with non-512 input (should still work)
    model = SmallUNet(in_channels=2, out_channels=1)
    dummy_224 = torch.randn(1, 2, 224, 224)
    logits_224 = model(dummy_224)
    print(f"\n  Non-standard input (224×224):")
    print(f"    Input shape  : {dummy_224.shape}")
    print(f"    Output shape : {logits_224.shape}")
    assert logits_224.shape == (1, 1, 224, 224)
    print(f"    ✓ Passed")

    print(f"\n✓ All SmallUNet self-tests passed!")
