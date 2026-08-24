"""
Standard PyTorch U-Net Architecture for Binary Image Segmentation
===================================================================

BACKGROUND FOR BEGINNERS:
-------------------------
What is U-Net?
U-Net (Ronneberger et al., 2015) is the classic neural network architecture for pixel-wise image
segmentation. It gets its name from its symmetric U-shape layout:

1. Encoder (Left side / Downsampling):
   Processes the input image through consecutive convolutional layers and Max Pooling (halving resolution).
   This extracts deep "what" features (e.g. pattern, texture, contextual presence of water).

2. Bottleneck (Bottom):
   The deepest layer of the network with the smallest spatial resolution (e.g., 32x32) but the highest
   number of feature channels (e.g., 1024 filters).

3. Decoder (Right side / Upsampling):
   Upsamples the feature maps back to the original image dimensions (512x512) to produce pixel-wise predictions.

4. Skip Connections (Horizontal links across the U):
   Max Pooling loses exact spatial location details ("where" things are).
   Skip connections take high-resolution feature maps directly from the Encoder and CONCATENATE them
   with the corresponding Decoder layer. This restores precise spatial boundary information so the network
   can output clean pixel boundaries for flooded regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """
    (Convolution -> BatchNorm -> ReLU) * 2
    
    A standard building block that applies two 3x3 convolutions in sequence.
    - Conv2d(padding=1) maintains the spatial dimensions (H, W).
    - BatchNorm2d stabilizes training and accelerates convergence.
    - ReLU adds non-linearity to learn complex patterns.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """
    Downsampling block for the Encoder: MaxPool2d -> DoubleConv
    Halves spatial dimensions (H/2, W/2) and increases feature channels.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


# Re-register DoubleConv inside Down block class reference cleanly
class DownBlock(nn.Module):
    """Downsampling: MaxPool -> DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.mpconv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.mpconv(x)


class UpBlock(nn.Module):
    """
    Upsampling block for the Decoder:
    1. Upsample incoming feature map (doubling spatial dimensions H*2, W*2).
    2. Concatenate with high-resolution skip connection feature map from the Encoder.
    3. Apply DoubleConv to blend spatial and semantic features.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Use bilinear upsampling for simplicity and parameter efficiency,
        # or ConvTranspose2d. Bilinear upsampling followed by 1x1 conv is smooth and effective.
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        """
        x1: Feature map from previous (deeper) decoder layer
        x2: Skip connection feature map from corresponding encoder layer
        """
        x1 = self.up(x1)
        
        # Handle potential padding differences if H, W were odd numbers
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        if diffY > 0 or diffX > 0:
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                            diffY // 2, diffY - diffY // 2])
            
        # Concatenate along channel dimension (dim=1)
        # e.g., if x1 has 256 channels and x2 has 256 channels -> concatenated tensor has 512 channels
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    Standard U-Net for binary segmentation.
    
    Args:
        in_channels (int): Number of input image channels (2 for SAR VV and VH).
        out_channels (int): Number of output classes (1 for binary flood logit).
    """
    def __init__(self, in_channels=2, out_channels=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder (Contracting Path)
        self.inc   = DoubleConv(in_channels, 64)       # Input: 2 -> 64 filters, 512x512
        self.down1 = DownBlock(64, 128)                # 64 -> 128 filters, 256x256
        self.down2 = DownBlock(128, 256)               # 128 -> 256 filters, 128x128
        self.down3 = DownBlock(256, 512)               # 256 -> 512 filters, 64x64
        
        # Bottleneck
        self.down4 = DownBlock(512, 1024)              # 512 -> 1024 filters, 32x32

        # Decoder (Expanding Path with Skip Connections)
        self.up1   = UpBlock(1024 + 512, 512)          # Concatenates 1024 (up) + 512 (skip) = 1536 -> 512
        self.up2   = UpBlock(512 + 256, 256)           # Concatenates 512 + 256 = 768 -> 256
        self.up3   = UpBlock(256 + 128, 128)           # Concatenates 256 + 128 = 384 -> 128
        self.up4   = UpBlock(128 + 64, 64)             # Concatenates 128 + 64 = 192 -> 64

        # Final 1x1 Convolution mapping 64 feature maps to 1 output logit per pixel
        self.outc  = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder forward pass with saving skip connection features
        x1 = self.inc(x)         # 512x512
        x2 = self.down1(x1)      # 256x256
        x3 = self.down2(x2)      # 128x128
        x4 = self.down3(x3)      # 64x64
        x5 = self.down4(x4)      # 32x32 (Bottleneck)

        # Decoder forward pass with skip connections
        x = self.up1(x5, x4)     # 64x64
        x = self.up2(x, x3)      # 128x128
        x = self.up3(x, x2)      # 256x256
        x = self.up4(x, x1)      # 512x512

        logits = self.outc(x)    # Shape: (Batch, 1, 512, 512)
        return logits


if __name__ == "__main__":
    # Self-test U-Net model with dummy SAR tensors (1-channel and 2-channel)
    print("Testing U-Net Model Architecture...")
    
    for in_ch in [1, 2]:
        dummy_input = torch.randn(2, in_ch, 512, 512)
        model = UNet(in_channels=in_ch, out_channels=1)
        output_logits = model(dummy_input)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"\nTesting in_channels={in_ch}:")
        print(f"  Input Shape : {dummy_input.shape}")
        print(f"  Output Shape: {output_logits.shape}")
        print(f"  Total Trainable Parameters: {total_params:,}")
        assert output_logits.shape == (2, 1, 512, 512), "Output shape mismatch!"
        
    print("\nU-Net model self-test successful for both 1-channel and 2-channel modes!")

