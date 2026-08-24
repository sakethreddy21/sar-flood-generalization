"""
TransUNet Architecture for SAR Flood Segmentation
===================================================

PURPOSE:
--------
Hybrid CNN-Transformer architecture combining:
1. A convolutional encoder that extracts high-resolution local spatial features
   and suppresses radar speckle noise.
2. A Vision Transformer (ViT) bottleneck that computes global self-attention
   across spatial patch tokens, capturing long-range contextual relationships
   between distant floodplains and topographic features.
3. A Cascaded Upsampler (CUP) decoder with CNN skip connections to reconstruct
   fine-grained water boundary segmentations.

INPUT:
------
SAR imagery with arbitrary channels (default: 2 channels for VV + VH dual-pol).
Shape: (B, 2, 512, 512)

OUTPUT:
-------
Raw binary flood logits of shape (B, 1, 512, 512).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two consecutive [Conv2d -> BatchNorm -> ReLU] layers."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TransformerBottleneck(nn.Module):
    """
    Vision Transformer (ViT) bottleneck computing global multi-head self-attention
    over spatial patch tokens.
    """
    def __init__(self, in_channels: int = 512, d_model: int = 512, nhead: int = 8, num_layers: int = 4, grid_size: int = 32):
        super().__init__()
        self.grid_size = grid_size
        self.num_tokens = grid_size * grid_size  # e.g., 32*32 = 1024 tokens
        self.d_model = d_model

        # Linear projection from CNN feature depth to Transformer embedding dimension
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=1) if in_channels != d_model else nn.Identity()

        # Learnable 1D spatial position embedding for all patch tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer Encoder Layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        # Output projection back to feature map
        self.out_proj = nn.Sequential(
            nn.Conv2d(d_model, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) where H=W=grid_size (e.g. 32x32)
        B, C, H, W = x.shape
        x_proj = self.proj(x)  # (B, d_model, H, W)

        # Flatten spatial dimensions into token sequence: (B, d_model, H*W) -> (B, H*W, d_model)
        tokens = x_proj.flatten(2).transpose(1, 2).contiguous()

        # Add positional embedding
        tokens = tokens + self.pos_embed

        # Pass through Transformer encoder
        tokens = self.transformer(tokens)
        tokens = self.norm(tokens)

        # Reshape tokens back to 2D spatial grid: (B, d_model, H, W)
        x_trans = tokens.transpose(1, 2).contiguous().view(B, self.d_model, H, W)

        # Residual connection + projection
        out = self.out_proj(x_trans) + x
        return out


class DecoderBlock(nn.Module):
    """
    Upsampling block: Bilinear upsampling + Skip feature concatenation + ConvBlock
    """
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        # Upsample by factor of 2
        x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        if skip is not None:
            # Handle potential 1-pixel padding differences
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TransUNet(nn.Module):
    """
    Hybrid CNN-Transformer (TransUNet) for SAR Flood Segmentation.

    Architecture:
    - CNN Encoder: 4 stages with progressive downsampling (512 -> 256 -> 128 -> 64 -> 32)
    - ViT Bottleneck: 4 Transformer layers with 8 attention heads on 32x32 = 1024 tokens
    - Cascaded Decoder: 4 stages fusing skip connections back to 512x512
    - Segmentation Head: 1x1 Conv producing 1-channel binary flood logits
    """
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_channels: int = 64,
        d_model: int = 512,
        nhead: int = 8,
        num_transformer_layers: int = 4
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # --- 1. CNN Encoder ---
        # Stage 1: (B, in_channels, 512, 512) -> (B, 64, 512, 512)
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # -> 256x256

        # Stage 2: (B, 64, 256, 256) -> (B, 128, 256, 256)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # -> 128x128

        # Stage 3: (B, 128, 128, 128) -> (B, 256, 128, 128)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # -> 64x64

        # Stage 4: (B, 256, 64, 64) -> (B, 512, 64, 64)
        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # -> 32x32

        # --- 2. Vision Transformer Bottleneck ---
        # (B, 512, 32, 32) -> ViT global self-attention across 1024 tokens -> (B, 512, 32, 32)
        self.transformer_bottleneck = TransformerBottleneck(
            in_channels=base_channels * 8,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_transformer_layers,
            grid_size=32
        )

        # --- 3. Cascaded Decoder with Skip Connections ---
        # Dec 4: 32x32 -> 64x64 (fuses with enc4: 512 ch) -> 256 ch
        self.dec4 = DecoderBlock(base_channels * 8, base_channels * 8, base_channels * 4)

        # Dec 3: 64x64 -> 128x128 (fuses with enc3: 256 ch) -> 128 ch
        self.dec3 = DecoderBlock(base_channels * 4, base_channels * 4, base_channels * 2)

        # Dec 2: 128x128 -> 256x256 (fuses with enc2: 128 ch) -> 64 ch
        self.dec2 = DecoderBlock(base_channels * 2, base_channels * 2, base_channels)

        # Dec 1: 256x256 -> 512x512 (fuses with enc1: 64 ch) -> 32 ch
        self.dec1 = DecoderBlock(base_channels, base_channels, base_channels // 2)

        # --- 4. Final Output Head ---
        self.head = nn.Conv2d(base_channels // 2, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (B, in_channels, 512, 512)
        # 1. CNN Encoder Pass
        e1 = self.enc1(x)              # (B, 64, 512, 512)
        p1 = self.pool1(e1)            # (B, 64, 256, 256)

        e2 = self.enc2(p1)             # (B, 128, 256, 256)
        p2 = self.pool2(e2)            # (B, 128, 128, 128)

        e3 = self.enc3(p2)             # (B, 256, 128, 128)
        p3 = self.pool3(e3)            # (B, 256, 64, 64)

        e4 = self.enc4(p3)             # (B, 512, 64, 64)
        p4 = self.pool4(e4)            # (B, 512, 32, 32)

        # 2. Transformer Global Attention Bottleneck
        b = self.transformer_bottleneck(p4)  # (B, 512, 32, 32)

        # 3. Cascaded Decoder with Skip Connections
        d4 = self.dec4(b, e4)          # (B, 256, 64, 64)
        d3 = self.dec3(d4, e3)         # (B, 128, 128, 128)
        d2 = self.dec2(d3, e2)         # (B, 64, 256, 256)
        d1 = self.dec1(d2, e1)         # (B, 32, 512, 512)

        # 4. Final Classification Head
        logits = self.head(d1)         # (B, 1, 512, 512)
        return logits
