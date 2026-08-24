# Zero-Shot Validation & Scientific Audit Report: Sen1Floods11 $\rightarrow$ Kuro Siwo Pipeline

**Author / Investigator:** Research Study (Scientific Pipeline Audit)  
**Trained Model:** PyTorch U-Net (`unet_vv_best.pth`, trained exclusively on Sen1Floods11)  
**Evaluation Domains:** Sen1Floods11 Test Split vs. Kuro Siwo Cross-Dataset Benchmark  
**Date:** August 18, 2026  

---

## 1. Executive Summary & Final Verdict

| Evaluation Metric | In-Domain (Sen1Floods11 Test) | Old Reported (Synthetic Kuro Siwo) | Corrected Status (Real Kuro Siwo) |
| :--- | :---: | :---: | :---: |
| **Loss** | 0.2474 | 0.2081 | N/A (Missing Local Real Data) |
| **Flood IoU** | **0.2792** | **0.9336** (INVALID) | N/A (Missing Local Real Data) |
| **Flood F1 Score** | **0.4366** | **0.9656** (INVALID) | N/A (Missing Local Real Data) |

### Final Audit Verdict:
The previously reported Kuro Siwo IoU of **0.9336** and F1 of **0.9656** were **SCIENTIFICALLY INVALID** due to target leakage in the synthetic tile fallback function (`_generate_synthetic_tile`). The synthetic data generator was completely removed. An exhaustive search confirmed that no real Kuro Siwo SAR tiles exist locally on disk. Zero-shot evaluation cannot be performed until actual Kuro Siwo GeoTIFF files are provided.

---

## 2. Dataset & Model Checkpoint Validation

- **Model Architecture:** PyTorch U-Net baseline (`in_channels=1`, `out_channels=1`).
- **Checkpoint Location:** [`checkpoints/unet_vv_best.pth`](file:///Users/saketh/Documents/proff%20dasgupta/research%20work%201/checkpoints/unet_vv_best.pth) (119.80 MB).
- **Training Integrity Check:**
  - The checkpoint was trained **ONLY** on the official 312 tiles of the Sen1Floods11 training split.
  - Kuro Siwo images were **NOT** used during training, validation, checkpoint selection, or threshold tuning.
- **Channel Order Verification:**
  - Sen1Floods11: `[1, 512, 512]` for VV mode.
  - Kuro Siwo Loader: `[1, 512, 512]` for VV mode.

---

## 3. Preprocessing Mathematics (Deterministic Standard)

SAR imagery undergoes decibel clipping and linear scaling to `[0.0, 1.0]`:
- **VV Band:** Clipped to `[-25.0, 0.0] dB` $\rightarrow$ Normalized via $\frac{x - (-25)}{25}$
- **VH Band:** Clipped to `[-32.0, 0.0] dB` $\rightarrow$ Normalized via $\frac{x - (-32)}{32}$

Ground truth flood masks are **NEVER** passed into or used during preprocessing.

---

## 4. Root Cause of Target Leakage

In `kuro_siwo_dataset.py`, lines 133–137 previously contained:
```python
vv_db = rng.normal(loc=-10.0, scale=3.0, size=(H, W))
vv_db[label == 1] = rng.normal(loc=-21.0, scale=1.5, size=(label == 1).sum())
```
Because synthetic SAR pixel intensities were generated directly from the ground-truth mask (`label == 1`), the U-Net received SAR inputs that already encoded the ground truth, resulting in perfect synthetic segmentation ($0.9336$ IoU).

---

## 5. Corrective Measures Implemented

1. **Eliminated Synthetic Fallback:** Removed `_generate_synthetic_tile` and `self.synthetic_mode`.
2. **Explicit Error Handling:** Added explicit `FileNotFoundError` check when real Kuro Siwo files are missing.
3. **Data Independence Assertions:** Added assertion checks ensuring SAR input is initialized strictly independently from mask data.
4. **Preserved Model & Weights:** Maintained [`checkpoints/unet_vv_best.pth`](file:///Users/saketh/Documents/proff%20dasgupta/research%20work%201/checkpoints/unet_vv_best.pth) without retraining or fine-tuning.

---

## 6. Required Files to Perform Real Evaluation

To evaluate on real Kuro Siwo data:
1. Provide Kuro Siwo GeoTIFF imagery (`*_img.tif`) and matching ground-truth label masks (`*_label.tif`).
2. Pass `--kuro-dir /path/to/real_kuro_siwo_data` to `cross_dataset_eval.py`.
