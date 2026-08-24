# Cross-Dataset Validation Report: Rebuilt Dual-Channel Baseline (Sen1Floods11 $\rightarrow$ Kuro Siwo)

**Project:** Phase 7 — Rebuilt Flood Segmentation Pipeline (Bootstrap Confidence Analysis)  
**Source Dataset (Training):** Sen1Floods11 (Sentinel-1 SAR, VV + VH Dual-Channel)  
**Target Dataset (Zero-Shot Transfer):** Kuro Siwo Benchmark (Global Multi-Temporal SAR Dataset, 100 Tiles Split 30/70)  
**Model Architecture:** `SmallUNet` (`in_channels=2`, `out_channels=1`, 31,384,257 trainable params)  
**Model Checkpoint:** [`flood_seg/results/checkpoints/baseline_vv_vh_best.pt`](file:///Users/saketh/Documents/proff%20dasgupta/research%20work%201/flood_seg/results/checkpoints/baseline_vv_vh_best.pt)  

---

## 1. Executive Summary

This report documents the zero-shot generalization capabilities of our clean, rebuilt SmallUNet model trained on **Sen1Floods11** when evaluated on the **Kuro Siwo** global benchmark dataset under strict leakage-free protocols, including 1,000-resample bootstrap confidence intervals (95% CI).

### Primary Results at a Glance:
- **In-Domain (Sen1Floods11 Official 67-Tile Test Split)**:
  - **Flood IoU**: **`0.6168`** [95% CI: **`0.4504 – 0.7426`**]
  - **Flood F1**: **`0.7630`** [95% CI: **`0.6211 – 0.8523`**]
  - **Precision**: **`81.94%`** | **Recall**: **`71.39%`**
- **Out-of-Domain Uncalibrated Zero-Shot (Kuro Siwo 70-Tile Test Set, $\tau = 0.50$)**:
  - **Flood IoU**: **`0.0000`** [95% CI: **`0.0000 – 0.0000`**]
  - **Flood F1**: **`0.0000`** [95% CI: **`0.0000 – 0.0000`**]
- **Out-of-Domain Calibrated Zero-Shot (Kuro Siwo 70-Tile Test Set, $\tau^* = 0.05$)**:
  - **Flood IoU**: **`0.4363`** [95% CI: **`0.2882 – 0.5527`**]
  - **Flood F1**: **`0.6075`** [95% CI: **`0.4474 – 0.7120`**]
  - **Precision**: **`55.16%`** | **Recall**: **`67.60%`**

---

## 2. Bootstrap Statistical Significance

* **Generalization Gap ($\Delta$):** $0.6168 - 0.4363 = \mathbf{0.1805}$ ($18.05$ IoU drop).
* **Paired Bootstrap Gap Mean:** **`+0.1794`** ($17.94$ percentage point drop).
* **Statistical Consistency:** In **`96.7%`** of 1,000 bootstrap resamples, in-domain performance strictly exceeded Kuro Siwo zero-shot performance, confirming that domain shift is a statistically robust effect rather than random sampling noise.
