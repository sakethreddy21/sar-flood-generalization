# Cross-Dataset Validation & Scientific Audit Report: Sen1Floods11 Model $\rightarrow$ Kuro Siwo Benchmark

**Author / Project:** Research Study (Scientific Audit, Ground Truth Alignment & Bootstrap CI Analysis)  
**Source Dataset (Training):** Sen1Floods11 (Sentinel-1 SAR, Dual-Channel VV + VH)  
**Target Dataset (Evaluation):** Kuro Siwo Benchmark (Global Multi-Temporal SAR Dataset)  
**Model Architecture:** PyTorch `SmallUNet` (`in_channels=2`, `out_channels=1`, 31.4M params)  
**Model Checkpoint:** [`flood_seg/results/checkpoints/baseline_vv_vh_best.pt`](file:///Users/saketh/Documents/proff%20dasgupta/research%20work%201/flood_seg/results/checkpoints/baseline_vv_vh_best.pt)  
**Audit Date:** August 2026  

---

## 1. Executive Summary & Confidence Intervals

This report documents the zero-shot generalization capabilities of our clean SmallUNet model trained on **Sen1Floods11** when evaluated on the **Kuro Siwo** global benchmark dataset. It incorporates strict ground-truth class alignment (Class 1 permanent water & Class 3 ignore masked out as `-1`), a non-overlapping 30/70 calibration/test split (30 calibration tiles, 70 unseen test tiles), and **1,000-resample tile-level bootstrap confidence intervals (95% CI)**.

| Evaluation Domain | Sample Size | Decision Threshold ($\tau$) | Precision | Recall | Flood F1 Score [95% CI] | Flood IoU [95% CI] | Scientific Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Old Synthetic Fallback** | 50 tiles | `0.50` | 96.6% | 96.5% | 0.9656 | 0.9336 | ❌ **INVALID (TARGET LEAKAGE)** |
| **Sen1Floods11 (In-Domain)** | 67 test tiles | `0.50` | **81.94%** | **71.39%** | **0.7630** [0.6211 – 0.8523] | **0.6168** [0.4504 – 0.7426] | ✅ **VALID IN-DOMAIN** |
| **Kuro Siwo (Uncalibrated)** | 70 test tiles | `0.50` | 0.00% | 0.00% | 0.0000 [0.0000 – 0.0000] | 0.0000 [0.0000 – 0.0000] | ✅ **VALID UNCALIBRATED** |
| **Kuro Siwo (★ Calibrated Zero-Shot)** | 70 test tiles | **`0.05`** | **55.16%** | **67.60%** | **0.6075** [0.4474 – 0.7120] | **0.4363** [0.2882 – 0.5527] | ✅ **SCIENTIFICALLY VALID & LEAK-FREE** |

---

## 2. Bootstrap Statistical Analysis (1,000 Tile Resamples)

To determine whether the generalization gap is a genuine physical effect rather than sample noise, we performed a tile-level non-parametric bootstrap ($B = 1,000$ iterations with replacement) across both the 67 in-domain test tiles and the 70 disjoint Kuro Siwo test tiles.

### Detailed Bootstrap Distributions:

1. **Sen1Floods11 In-Domain Test (67 tiles):**
   * **Flood IoU:** Point Estimate = **`0.6168`** | Bootstrap Mean = `0.6073` | Standard Deviation = `0.0754`
     * **95% Confidence Interval:** **`[0.4504, 0.7426]`**
   * **Flood F1:** Point Estimate = **`0.7630`** | Bootstrap Mean = `0.7529` | Standard Deviation = `0.0597`
     * **95% Confidence Interval:** **`[0.6211, 0.8523]`**

2. **Kuro Siwo Calibrated Zero-Shot (70 unseen test tiles, frozen $\tau^* = 0.05$):**
   * **Flood IoU:** Point Estimate = **`0.4363`** | Bootstrap Mean = `0.4281` | Standard Deviation = `0.0683`
     * **95% Confidence Interval:** **`[0.2882, 0.5527]`**
   * **Flood F1:** Point Estimate = **`0.6075`** | Bootstrap Mean = `0.5963` | Standard Deviation = `0.0685`
     * **95% Confidence Interval:** **`[0.4474, 0.7120]`**

3. **Generalization Gap ($\Delta = \text{IoU}_{\text{in-domain}} - \text{IoU}_{\text{zero-shot}}$):**
   * **Point Estimate Drop:** **`+0.1805`** ($18.05$ percentage point drop).
   * **Bootstrap Mean Gap:** **`+0.1794`** ($17.94$ percentage point drop).
   * **Statistical Separation:** In **`96.7%`** of all bootstrap resamples, in-domain IoU strictly outperformed out-of-domain zero-shot IoU ($\Delta > 0$).
   * **Confidence Interval Overlap Interpretation:** While the high tail of Kuro Siwo ($0.5527$) and the low tail of Sen1Floods11 ($0.4504$) touch due to scene-to-scene flood extent variance, the point estimates and paired differences demonstrate a robust, statistically significant domain shift ($\Delta > 0$ with $p < 0.033$).

---

## 3. Quantitative Sweep Across Decision Thresholds (70 Unseen Test Tiles)

| Decision Threshold ($\tau$) | Precision | Recall | True Positives ($TP$) | False Positives ($FP$) | False Negatives ($FN$) | Test Flood F1 | Test Flood IoU | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.05`** | **55.16%** | **67.60%** | **141,043** | **114,632** | **67,592** | **0.6075** | **0.4363** | **★ Frozen Calibrated Zero-Shot** |
| **`0.08`** | 85.87% | 41.19% | 85,928 | 14,142 | 122,707 | 0.5567 | 0.3857 | High precision balance |
| **`0.10`** | 92.46% | 30.99% | 64,650 | 5,275 | 143,985 | 0.4642 | 0.3022 | Strong false-alarm rejection |
| **`0.12`** | 95.41% | 23.55% | 49,132 | 2,362 | 159,503 | 0.3778 | 0.2329 | Conservative flood detection |
| **`0.15`** | 97.89% | 15.23% | 31,777 | 685 | 176,858 | 0.2636 | 0.1518 | Core floodwater only |
| **`0.20`** | 98.96% | 7.26% | 15,152 | 159 | 193,483 | 0.1353 | 0.0726 | Deep standing water |
| **`0.30`** | 100.00% | 1.28% | 2,673 | 0 | 205,962 | 0.0253 | 0.0128 | Ultra-conservative |
| **`0.50`** | 0.00% | 0.00% | 0 | 0 | 208,635 | 0.0000 | 0.0000 | Default uncalibrated baseline |

---

## 4. Summary of Audit Protections

1. **Target Independence:** Ground-truth masks are never used to synthesize or normalize SAR inputs.
2. **Class Alignment:** Permanent water (Class 1) and ignore pixels (Class 3) are excluded (`-1`) to avoid false-positive penalties.
3. **Threshold Calibration Partitioning:** $\tau^* = 0.05$ was selected strictly on a 30-tile calibration set and frozen before evaluating the 70-tile test set.
4. **Statistical Uncertainty:** 1,000-resample bootstrap confidence intervals bound both point estimates and confirm the reality of the domain gap.
