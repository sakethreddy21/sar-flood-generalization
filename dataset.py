"""
Sen1Floods11 SAR Dataset Loader for PyTorch
===========================================

This module handles loading and preprocessing satellite imagery from the Sen1Floods11 dataset.

BACKGROUND FOR BEGINNERS:
-------------------------
1. What is SAR Data?
   SAR stands for Synthetic Aperture Radar. Unlike optical camera sensors (which rely on sunlight
   and are blocked by clouds or nighttime), SAR sensors send microwave radar pulses down to Earth
   and measure the energy reflected back (backscatter).
   - VV (Vertical transmit, Vertical receive): Sensitive to surface roughness and water.
     Smooth water surfaces reflect radar energy away like a mirror, appearing VERY DARK (low dB).
   - VH (Vertical transmit, Horizontal receive): Cross-polarized radar, sensitive to volume
     scattering like vegetation and tree canopy.

2. Why decibel (dB) clipping and normalization?
   SAR measurements are in decibels (dB), a logarithmic scale. Values range roughly from -50 dB
   (extremely dark, smooth water or calm flat surface) to +10 dB (bright urban structures).
   Neural networks train best when inputs are centered and bounded roughly between [0.0, 1.0].
   We clip VV to [-25.0, 0.0] dB and VH to [-32.0, 0.0] dB, then linearly rescale to [0.0, 1.0].

3. How are ground truth masks formatted?
   The target label image contains pixel values:
     1  = Flood / Water
     0  = Non-flood / Land
    -1  = Invalid / No-Data / Cloud / Shadow (Must be ignored during loss calculation and metrics)
"""

import os
import torch
import rasterio
import numpy as np
from torch.utils.data import Dataset, DataLoader

class Sen1Floods11SARDataset(Dataset):
    """
    PyTorch Dataset for Sen1Floods11 SAR flood detection.
    
    Reads SAR inputs (Sentinel-1 VV, VH, or VV+VH) and matching binary ground truth masks.
    """
    def __init__(self, dataset_dir=None, split="train", mode="vv_vh"):
        """
        Args:
            dataset_dir (str, optional): Root folder of the downloaded Kaggle dataset.
                If None, kagglehub will automatically locate or download the dataset.
            split (str): One of 'train', 'val', or 'test'. Uses the official split files.
            mode (str): Polarization mode - 'vv' (1-channel), 'vh' (1-channel), or 'vv_vh' (2-channel).
        """
        super().__init__()
        self.split = split.lower()
        assert self.split in ['train', 'val', 'test'], f"Invalid split '{split}'. Must be train, val, or test."
        
        self.mode = mode.lower()
        assert self.mode in ['vv', 'vh', 'vv_vh'], f"Invalid mode '{self.mode}'. Must be 'vv', 'vh', or 'vv_vh'."
        
        # 1. Locate dataset directory
        if dataset_dir is None:
            local_cache = os.path.expanduser("~/.cache/kagglehub/datasets/oindrieelmondal/sen1floods11-8-channel-remote-sensing-dataset/versions/1")
            if os.path.exists(local_cache):
                dataset_dir = local_cache
            else:
                import kagglehub
                dataset_dir = kagglehub.dataset_download("oindrieelmondal/sen1floods11-8-channel-remote-sensing-dataset")
        
        # Build path to the Sen1Floods11_8Channel subfolder
        base_folder = os.path.join(dataset_dir, "dataset", "Sen1Floods11_8Channel")
        if not os.path.exists(base_folder):
            # Fallback if directory structure varies
            base_folder = dataset_dir
            
        self.img_dir = os.path.join(base_folder, "image")
        self.label_dir = os.path.join(base_folder, "label")
        self.split_file = os.path.join(base_folder, "split", f"{self.split}.txt")
        
        if not os.path.exists(self.split_file):
            raise FileNotFoundError(f"Split file not found at {self.split_file}")
            
        # 2. Read tile IDs for this split from the official split file
        with open(self.split_file, "r") as f:
            self.sample_ids = [line.strip() for line in f if line.strip()]
            
        print(f"Loaded '{self.split}' split ({self.mode} mode) with {len(self.sample_ids)} tiles.", flush=True)

    def __len__(self):
        return len(self.sample_ids)

    def preprocess_sar(
        self,
        sar_vv: np.ndarray | None = None,
        sar_vh: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Preprocess SAR channels by clipping decibel (dB) ranges and min-max normalizing to [0, 1].

        WHY THIS IS DONE:
        - Outlier dB values (e.g. noise spikes) can distort neural network gradient updates.
        - VV values typical for land/water fall between -25 dB and 0 dB.
        - VH values typical for land/water fall between -32 dB and 0 dB.
        - Min-Max scaling `(x - min) / (max - min)` maps all valid radar intensities into [0.0, 1.0].
        """
        channels = []
        if self.mode in ['vv', 'vv_vh']:
            if sar_vv is None:
                raise ValueError(f"sar_vv must be provided for mode '{self.mode}'")
            sar_vv_clean = np.nan_to_num(sar_vv, nan=-25.0, posinf=0.0, neginf=-25.0)
            vv_clipped = np.clip(sar_vv_clean, -25.0, 0.0)
            vv_norm = (vv_clipped - (-25.0)) / (0.0 - (-25.0))  # (-25 dB -> 0.0,  0 dB -> 1.0)
            channels.append(vv_norm)

        if self.mode in ['vh', 'vv_vh']:
            if sar_vh is None:
                raise ValueError(f"sar_vh must be provided for mode '{self.mode}'")
            sar_vh_clean = np.nan_to_num(sar_vh, nan=-32.0, posinf=0.0, neginf=-32.0)
            vh_clipped = np.clip(sar_vh_clean, -32.0, 0.0)
            vh_norm = (vh_clipped - (-32.0)) / (0.0 - (-32.0))  # (-32 dB -> 0.0,  0 dB -> 1.0)
            channels.append(vh_norm)

        # Stack channels: shape (1, H, W) for 'vv'/'vh', or (2, H, W) for 'vv_vh'
        sar_tensor = np.stack(channels, axis=0).astype(np.float32)
        return sar_tensor

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        
        img_path = os.path.join(self.img_dir, f"{sample_id}_image.tif")
        label_path = os.path.join(self.label_dir, f"{sample_id}_label.tif")
        
        # 1. Read GeoTIFF image using rasterio
        # Band 5 = Sentinel-1 VV (SAR in dB) -> 0-indexed index 4
        # Band 6 = Sentinel-1 VH (SAR in dB) -> 0-indexed index 5
        with rasterio.open(img_path) as src:
            vv_band = src.read(5) if self.mode in ['vv', 'vv_vh'] else None
            vh_band = src.read(6) if self.mode in ['vh', 'vv_vh'] else None
            
        # 2. Preprocess SAR channels to [0, 1] normalized range
        sar_input = self.preprocess_sar(vv_band, vh_band)
        
        # 3. Read single-channel Ground Truth Mask
        with rasterio.open(label_path) as src:
            label_data = src.read(1)  # Shape: (512, 512), values: -1, 0, 1
            
        # Convert numpy arrays to PyTorch Tensors
        image_tensor = torch.from_numpy(sar_input)            # float32, shape (C, 512, 512)
        mask_tensor = torch.from_numpy(label_data).long()     # int64, shape (512, 512)
        
        return image_tensor, mask_tensor, sample_id


def get_dataloaders(dataset_dir=None, batch_size=8, num_workers=0, mode="vv_vh"):
    """
    Utility helper to create PyTorch DataLoaders for train, val, and test splits.
    """
    train_dataset = Sen1Floods11SARDataset(dataset_dir=dataset_dir, split="train", mode=mode)
    val_dataset   = Sen1Floods11SARDataset(dataset_dir=dataset_dir, split="val", mode=mode)
    test_dataset  = Sen1Floods11SARDataset(dataset_dir=dataset_dir, split="test", mode=mode)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Self-test dataset script for all 3 modes
    print("Testing Sen1Floods11 Dataset Loader across all modes...")
    for test_mode in ['vv', 'vh', 'vv_vh']:
        print(f"\nTesting mode='{test_mode}':")
        tr_loader, v_loader, te_loader = get_dataloaders(batch_size=4, mode=test_mode)
        img, mask, sample_id = next(iter(tr_loader))
        print(f"  Sample Batch Image Shape: {img.shape} | Dtype: {img.dtype}")
        print(f"  Sample Batch Mask Shape : {mask.shape} | Dtype: {mask.dtype}")
        print(f"  Image min: {img.min():.4f}, max: {img.max():.4f}")
        print(f"  Mask unique values: {torch.unique(mask).tolist()}")
    print("\nDataset self-test successful for all modes!")

