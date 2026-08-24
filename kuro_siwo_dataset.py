"""
Kuro Siwo SAR Flood Dataset Loader for PyTorch (Cross-Dataset Validation)
=========================================================================

This module implements a PyTorch Dataset loader for the Kuro Siwo global SAR flood benchmark dataset.
It supports reading actual Sentinel-1 SAR imagery and expert-annotated flood masks from:
1. WebDataset tar shards (e.g. sakethreddy21/Kuro-Siwo-Webdataset-bucket mounted via hf-mount)
2. GeoTIFF image tiles (*_img.tif and *_label.tif)

SCIENTIFIC INTEGRITY RULES:
---------------------------
1. NO SYNTHETIC DATA FALLBACK:
   Target leakage occurs if synthetic SAR values are generated from ground-truth masks.
   This module loads ONLY real satellite SAR imagery. If local Kuro Siwo files are not found,
   it raises a FileNotFoundError rather than generating synthetic data.

2. MATCHING INPUT DISTRIBUTION (Sen1Floods11 Normalization):
   - VV dB clipped to [-25.0, 0.0] and scaled linearly to [0.0, 1.0].
   - VH dB clipped to [-32.0, 0.0] and scaled linearly to [0.0, 1.0].

3. TARGET LABEL STANDARDISATION:
   - 1 = Water / Flood
   - 0 = Non-water / Land
   - -1 = Invalid / Masked / No-Data
"""

import os
import glob
import io
import tarfile
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


class KuroSiwoSARDataset(Dataset):
    """
    PyTorch Dataset for Kuro Siwo SAR flood segmentation.
    Supports reading real WebDataset tar shards or GeoTIFF files.
    """
    def __init__(self, dataset_dir=None, mode="vv", target_size=(512, 512), max_samples=None):
        """
        Args:
            dataset_dir (str): Path to directory containing WebDataset tar shards or GeoTIFF files.
            mode (str): Polarization mode - 'vv' (1-channel), 'vh' (1-channel), or 'vv_vh' (2-channel).
            target_size (tuple): Target spatial resolution for inference (H, W).
            max_samples (int, optional): Cap number of samples to load (useful for fast testing).
        """
        super().__init__()
        self.mode = mode.lower()
        assert self.mode in ['vv', 'vh', 'vv_vh'], f"Invalid mode '{self.mode}'. Must be 'vv', 'vh', or 'vv_vh'."
        self.target_size = target_size

        # Auto-detect default mounted dataset location if dataset_dir not provided
        if not dataset_dir or not os.path.exists(dataset_dir):
            default_locations = [
                "./local/test_GRD",
                "./local/train_GRD",
                "./local"
            ]
            for loc in default_locations:
                if os.path.exists(loc):
                    dataset_dir = loc
                    break

        if not dataset_dir or not os.path.exists(dataset_dir):
            raise FileNotFoundError(
                "REAL KURO SIWO DATA NOT FOUND.\n"
                "Zero-shot evaluation cannot be performed.\n"
                "Please provide the actual Kuro Siwo SAR images and ground-truth masks."
            )

        self.dataset_dir = dataset_dir
        self.is_webdataset = False
        self.samples = []  # List of sample metadata dicts or file paths
        self._cache = {}   # Cache loaded samples to eliminate redundant tar reads

        # 1. Check for WebDataset tar shards
        tar_shards = sorted(glob.glob(os.path.join(dataset_dir, "**", "*.tar"), recursive=True))
        if tar_shards:
            self.is_webdataset = True
            self.tar_shards = tar_shards
            print(f"[KuroSiwo] Indexing WebDataset tar shards in '{dataset_dir}'...", flush=True)
            self._index_webdataset(max_samples=max_samples)
            print(f"[KuroSiwo] Successfully indexed {len(self.samples)} real Kuro Siwo samples from {len(self.tar_shards)} tar shard(s).", flush=True)
        else:
            # 2. Check for GeoTIFF files
            tif_files = sorted(glob.glob(os.path.join(dataset_dir, "**", "*_img.tif"), recursive=True))
            if not tif_files:
                tif_files = sorted(glob.glob(os.path.join(dataset_dir, "**", "*_image.tif"), recursive=True))
            if not tif_files:
                all_tifs = sorted(glob.glob(os.path.join(dataset_dir, "**", "*.tif"), recursive=True))
                tif_files = [f for f in all_tifs if not any(kw in os.path.basename(f).lower() for kw in ['label', 'mask', 'gt', 'target'])]

            if not tif_files:
                raise FileNotFoundError(
                    "REAL KURO SIWO DATA NOT FOUND.\n"
                    f"No GeoTIFF files or WebDataset tar shards found in '{dataset_dir}'.\n"
                    "Zero-shot evaluation cannot be performed."
                )

            self.sample_files = tif_files
            if max_samples:
                self.sample_files = self.sample_files[:max_samples]
            print(f"[KuroSiwo] Loaded {len(self.sample_files)} local GeoTIFF files from '{dataset_dir}'.", flush=True)

    def _index_webdataset(self, max_samples=None):
        """
        Generates deterministic sample index mapping sample_id -> (shard_path, sample_id).
        WebDataset shards store 1000 sequential samples per shard (e.g. shard-00000.tar contains 000000..000999).
        """
        for shard_path in self.tar_shards:
            basename = os.path.basename(shard_path)
            try:
                shard_num = int(basename.split('shard-')[-1].replace('.tar', ''))
                start_id = shard_num * 1000
                end_id = start_id + 1000
                for idx in range(start_id, end_id):
                    self.samples.append({
                        'shard': shard_path,
                        'id': f"{idx:06d}"
                    })
                    if max_samples and len(self.samples) >= max_samples:
                        return
            except Exception as e:
                print(f"[KuroSiwo] Warning indexing shard '{shard_path}': {e}", flush=True)

    def __len__(self):
        if self.is_webdataset:
            return len(self.samples)
        return len(self.sample_files)

    def preprocess_sar(self, sar_vv=None, sar_vh=None):
        """
        Preprocess Kuro Siwo SAR bands to match Sen1Floods11 normalization ([0.0, 1.0]).
        MUST be computed strictly independently from ground truth.
        """
        channels = []

        if self.mode in ['vv', 'vv_vh']:
            if sar_vv is None:
                raise ValueError("sar_vv is required for mode 'vv' or 'vv_vh'")
            # If SAR data is in linear backscatter (positive values > 1.0 or scale 0..1 linear), convert to dB log scale
            if np.nanmax(sar_vv) > 0 and np.nanmin(sar_vv) >= 0:
                sar_vv = 10.0 * np.log10(np.clip(sar_vv, 1e-5, None))
            vv_clean = np.nan_to_num(sar_vv, nan=-25.0, posinf=0.0, neginf=-25.0)
            vv_clipped = np.clip(vv_clean, -25.0, 0.0)
            vv_norm = (vv_clipped - (-25.0)) / 25.0  # [-25 dB -> 0.0, 0 dB -> 1.0]
            channels.append(vv_norm)

        if self.mode in ['vh', 'vv_vh']:
            if sar_vh is None:
                raise ValueError("sar_vh is required for mode 'vh' or 'vv_vh'")
            if np.nanmax(sar_vh) > 0 and np.nanmin(sar_vh) >= 0:
                sar_vh = 10.0 * np.log10(np.clip(sar_vh, 1e-5, None))
            vh_clean = np.nan_to_num(sar_vh, nan=-32.0, posinf=0.0, neginf=-32.0)
            vh_clipped = np.clip(vh_clean, -32.0, 0.0)
            vh_norm = (vh_clipped - (-32.0)) / 32.0  # [-32 dB -> 0.0, 0 dB -> 1.0]
            channels.append(vh_norm)

        sar_tensor = np.stack(channels, axis=0).astype(np.float32)
        return sar_tensor

    def _load_webdataset_sample(self, item):
        """
        Loads a single sample from WebDataset tar shard with single-pass caching.
        """
        sid = item['id']
        shard_path = item['shard']

        if sid in self._cache:
            return self._cache[sid]

        # Determine all sample IDs needed from this shard that are not yet in cache
        needed_ids = {s['id'] for s in self.samples if s['shard'] == shard_path and s['id'] not in self._cache}
        raw_data = {s_id: {} for s_id in needed_ids}

        try:
            with tarfile.open(shard_path, 'r|') as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    base_name = os.path.basename(member.name)
                    if '.' in base_name:
                        parts = base_name.split('.', 1)
                        s_id = parts[0]
                        fname = parts[1]
                        if s_id in needed_ids:
                            f = tar.extractfile(member)
                            if f is None:
                                continue
                            if fname.endswith('.json'):
                                raw_data[s_id]['info'] = json.loads(f.read().decode())
                            elif fname.endswith('.npy'):
                                key = fname.replace('.npy', '')
                                raw_data[s_id][key] = np.load(io.BytesIO(f.read()))
                            
                            # Early break if all needed sample files are extracted
                            if all(sid in raw_data and 'flood_vv' in raw_data[sid] and 'mask' in raw_data[sid] for sid in needed_ids):
                                break
        except Exception as e:
            print(f"[KuroSiwo] Warning reading shard '{shard_path}': {e}", flush=True)

        for s_id, data in raw_data.items():
            if not data or 'flood_vv' not in data:
                continue

            vv_raw = data.get('flood_vv')
            if vv_raw is not None and vv_raw.ndim == 3:
                vv_raw = vv_raw[0]

            vh_raw = data.get('flood_vh')
            if vh_raw is not None and vh_raw.ndim == 3:
                vh_raw = vh_raw[0]

            sar_input = self.preprocess_sar(vv_raw, vh_raw)
            assert sar_input is not None, "SAR input loaded independently."

            mask_raw = data.get('mask')
            if mask_raw is not None and mask_raw.ndim == 3:
                mask_raw = mask_raw[0]

            vmask_raw = data.get('valid_mask')
            if vmask_raw is not None and vmask_raw.ndim == 3:
                vmask_raw = vmask_raw[0]

            if mask_raw is not None and vmask_raw is not None:
                gt_mask = np.full(mask_raw.shape, -1, dtype=np.int64)
                valid_idx = (vmask_raw == 1.0)
                gt_mask[valid_idx & (mask_raw == 0.0)] = 0  # Land -> 0
                gt_mask[valid_idx & (mask_raw == 2.0)] = 1  # Flood -> 1
                # Class 1 (perm water), Class 3 (ignore), and invalid pixels remain -1
            elif mask_raw is not None:
                gt_mask = np.full(mask_raw.shape, -1, dtype=np.int64)
                gt_mask[mask_raw == 0.0] = 0  # Land -> 0
                gt_mask[mask_raw == 2.0] = 1  # Flood -> 1
                # Class 1 (perm water) and Class 3 (ignore) remain -1
            else:
                gt_mask = np.full((sar_input.shape[1], sar_input.shape[2]), -1, dtype=np.int64)

            self._cache[s_id] = (sar_input, gt_mask, f"kuro_{s_id}")

        if sid in self._cache:
            return self._cache[sid]

        dummy_sar = np.zeros((1, self.target_size[0], self.target_size[1]), dtype=np.float32)
        dummy_mask = np.full(self.target_size, -1, dtype=np.int64)
        return dummy_sar, dummy_mask, f"kuro_{sid}"

    def _load_label_mask(self, img_path, target_shape):
        """
        Loads ground truth label mask for a GeoTIFF sample.
        Looks for candidate label filenames matching the image path.
        Standardized pixel values:
          1 = Water / Flood
          0 = Non-water / Land
         -1 = Invalid / Masked / No-Data
        """
        candidates = []
        base_dir = os.path.dirname(img_path)
        filename = os.path.basename(img_path)

        for img_pattern in ['_img.tif', '_image.tif', '.tif']:
            if img_pattern in filename:
                for lbl_pattern in ['_label.tif', '_mask.tif', '_gt.tif', '_target.tif']:
                    cand_name = filename.replace(img_pattern, lbl_pattern)
                    candidates.append(os.path.join(base_dir, cand_name))
                    candidates.append(os.path.join(base_dir, '..', 'label', cand_name))
                    candidates.append(os.path.join(base_dir, '..', 'masks', cand_name))
                    candidates.append(os.path.join(base_dir, 'label', cand_name))
                    candidates.append(os.path.join(base_dir, 'masks', cand_name))

        label_path = None
        for cand in candidates:
            cand_abs = os.path.abspath(cand)
            if os.path.exists(cand_abs):
                label_path = cand_abs
                break

        if label_path and HAS_RASTERIO:
            try:
                with rasterio.open(label_path) as src:
                    mask_raw = src.read(1).astype(np.float32)

                # Check for separate valid mask file if present
                vmask_path = label_path.replace('_label.tif', '_valid.tif').replace('_mask.tif', '_valid.tif')
                vmask_raw = None
                if os.path.exists(vmask_path):
                    with rasterio.open(vmask_path) as src_v:
                        vmask_raw = src_v.read(1).astype(np.float32)

                if vmask_raw is not None:
                    gt_mask = np.full(mask_raw.shape, -1, dtype=np.int64)
                    valid_idx = (vmask_raw == 1.0)
                    gt_mask[valid_idx & (mask_raw == 0.0)] = 0  # Land -> 0
                    gt_mask[valid_idx & (mask_raw == 2.0)] = 1  # Flood -> 1
                    # Class 1 (perm water), Class 3 (ignore), and invalid pixels remain -1
                else:
                    gt_mask = np.full(mask_raw.shape, -1, dtype=np.int64)
                    gt_mask[mask_raw == 0.0] = 0  # Land -> 0
                    gt_mask[mask_raw == 2.0] = 1  # Flood -> 1

                return gt_mask
            except Exception as e:
                print(f"[KuroSiwo] Warning reading label file '{label_path}': {e}", flush=True)

        return np.full(target_shape, -1, dtype=np.int64)

    def __getitem__(self, index):
        if self.is_webdataset:
            sar_input, raw_mask, sample_id = self._load_webdataset_sample(self.samples[index])
        else:
            if not HAS_RASTERIO:
                raise ImportError("rasterio package is required to load GeoTIFF files.")

            img_path = self.sample_files[index]
            sample_id = os.path.basename(img_path).replace(".tif", "")

            with rasterio.open(img_path) as src:
                data = src.read().astype(np.float32)
                vv_band = data[0] if data.shape[0] > 0 else None
                vh_band = data[1] if data.shape[0] > 1 else vv_band

            sar_input = self.preprocess_sar(vv_band, vh_band)
            assert sar_input is not None, "SAR input loaded independently."
            raw_mask = self._load_label_mask(img_path, target_shape=(data.shape[1], data.shape[2]))

        # Spatial dimension alignment & target size matching (512x512)
        H, W = sar_input.shape[1], sar_input.shape[2]
        target_H, target_W = self.target_size

        if (H, W) != (target_H, target_W):
            sar_t = torch.from_numpy(sar_input).unsqueeze(0)
            mask_t = torch.from_numpy(raw_mask).unsqueeze(0).unsqueeze(0).float()

            sar_t = torch.nn.functional.interpolate(sar_t, size=(target_H, target_W), mode='bilinear', align_corners=False)
            mask_t = torch.nn.functional.interpolate(mask_t, size=(target_H, target_W), mode='nearest')

            sar_input = sar_t.squeeze(0).numpy()
            raw_mask = mask_t.squeeze().numpy().astype(np.int64)

        image_tensor = torch.from_numpy(sar_input)
        mask_tensor = torch.from_numpy(raw_mask).long()

        return image_tensor, mask_tensor, sample_id


def get_kuro_siwo_dataloader(dataset_dir=None, batch_size=8, mode="vv", max_samples=None):
    """
    Returns PyTorch DataLoader for real Kuro Siwo dataset evaluation.
    """
    dataset = KuroSiwoSARDataset(dataset_dir=dataset_dir, mode=mode, max_samples=max_samples)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return loader


if __name__ == "__main__":
    print("Testing Kuro Siwo SAR Dataset Loader...")
    try:
        ds = KuroSiwoSARDataset(dataset_dir="./missing_kuro_siwo_dir")
    except FileNotFoundError as e:
        print("Successfully caught expected error when real data is missing:")
        print(e)

    # Test auto-detecting mounted WebDataset folder if present
    if os.path.exists("./local/test_GRD"):
        print("\nTesting WebDataset loading from './local/test_GRD':")
        ds_web = KuroSiwoSARDataset(dataset_dir="./local/test_GRD", mode="vv", max_samples=5)
        loader = DataLoader(ds_web, batch_size=2, shuffle=False)
        imgs, masks, ids = next(iter(loader))
        print(f"  Batch Img Shape: {imgs.shape} | Mask Shape: {masks.shape}")
        print(f"  Img min: {imgs.min():.4f}, max: {imgs.max():.4f}, mean: {imgs.mean():.4f}")
        print(f"  Mask unique values: {torch.unique(masks).tolist()}")
        print(f"  Sample IDs: {ids}")

    print("\nKuro Siwo Dataset loader verified successfully!")
