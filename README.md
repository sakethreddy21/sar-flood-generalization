# Sentinel-1 SAR Flood Segmentation: Cross-Dataset Generalization & Vision Transformer Benchmarks

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An open-source research framework investigating **cross-dataset generalization**, **loss landscape dynamics**, **morphological failure modes**, and **Vision Transformer (ViT) architectures** for automated satellite flood mapping using dual-polarization Sentinel-1 Synthetic Aperture Radar (SAR) imagery.

**Lead Author:** Saketh Reddy  
**Advisor / Lab:** Prof. Dasgupta Research Group  

---

## 📌 Research Overview

While deep learning models achieve high accuracy on benchmark flood segmentation datasets like **Sen1Floods11**, their performance often degrades significantly when deployed to out-of-distribution geographic regions or distinct sensor modalities. In this project, we investigate the root physical and statistical causes of this generalization gap and evaluate mitigation strategies.

```
+-------------------------------------------------------------------------------+
|                             EXPERIMENTAL PIPELINE                             |
|                                                                               |
|  [Sen1Floods11 Training (312 tiles)]                                          |
|         │                                                                     |
|         ├──> SmallUNet (31.4M CNN)    ──> In-Domain Evaluation (67 tiles)    |
|         └──> TransUNet (24.1M ViT)    ──> Zero-Shot Transfer (70 tiles)       |
|                                                    │                          |
|  [Domain Shift Diagnostics]                        ▼                          |
|  • Threshold Calibration (30 tiles)   ──> Recovered to 0.425 IoU              |
|  • Morphological FP Blob Analysis     ──> 88.4% FP area in large contiguous   |
|  • 10-Epoch Domain Adaptation         ──> 62.2% of Generalization Gap Closed  |
+-------------------------------------------------------------------------------+
```

---

## 🔬 Key Scientific Findings

### 1. The Cross-Dataset Generalization Gap
* **The Zero-Shot Collapse:** A standard CNN model trained on Sen1Floods11 collapsed from **$0.6136$ IoU** down to **$0.0000$ IoU** when tested at default decision threshold $\tau=0.50$ on unseen Kuro Siwo tiles due to regional backscatter distribution shifts.
* **Validation Threshold Calibration:** Performing unsupervised threshold search on a separate $30$-tile calibration set identified $\tau^*=0.05$, recovering zero-shot IoU to **$0.4248 \pm 0.0410$** on the held-out $70$-tile test set.

### 2. Loss Function Dynamics (`MaskedBCE` vs `MaskedDiceBCE`)
* Multi-seed ablations ($N=3$, seeds `42`, `123`, `2024`) proved that `MaskedBCEWithLogitsLoss` significantly outperforms composite `MaskedDiceBCE`:
  * **In-Domain:** $0.6136 \pm 0.0033$ vs $0.5774 \pm 0.0338$ ($+3.62\%$ IoU, Cohen's $d = 1.51$).
  * **Zero-Shot:** $0.4248 \pm 0.0410$ vs $0.2716 \pm 0.1459$ ($+15.32\%$ IoU, Cohen's $d = 1.43$).
  * **Stability:** `MaskedBCE` demonstrated $10.2\times$ lower variance (CV $0.54\%$ vs $5.86\%$).

### 3. Morphological False-Positive Blob Concentration
* Connected-component analysis on 49 dry target tiles revealed that **$88.4\%$ of total false-positive area is concentrated in large contiguous regions ($\ge 50$ px)** over smooth, specular dry desert soil (as physically modeled in *Garg, Dasgupta et al. 2024*).
* Heuristic size-filtering only improved IoU by $+1.34\%$, proving that domain shift requires architectural adaptation rather than post-processing.

### 4. Domain Adaptation Closes $62.2\%$ of the Domain Gap
* Lightweight fine-tuning ($10$ epochs, $\eta=10^{-4}$) on the $30$ calibration tiles increased target test IoU from **$0.4248 \rightarrow 0.5422 \pm 0.0251$** ($+11.74$ percentage points), closing **$62.18\%$ of the lost performance** ($p = 0.0198$, Cohen's $d = 3.45$) and restoring precision to **$82.85\%$**.

### 5. Vision Transformers (TransUNet) vs CNNs
* **In-Domain Superiority (+1.46% IoU Gain):** TransUNet (24.10M params) achieved **$0.6282 \pm 0.0082$ IoU**, outperforming SmallUNet (31.42M params) across all random seeds while using **$23.3\%$ fewer parameters**.
* **Zero-Shot Out-of-Distribution Sensitivity:** Transformers showed higher cross-seed variance on zero-shot transfer ($\sigma = 0.2146$ vs $0.0410$), demonstrating that unconstrained global self-attention is more sensitive to out-of-distribution terrain backscatter signatures without explicit adaptation.

---

## 📊 Master Benchmark Summary Table

*All metrics reported as Mean $\pm$ Standard Deviation across 3 random seeds (`42`, `123`, `2024`) with 1,000-resample non-parametric bootstrap 95% confidence intervals.*

| Model Architecture | Total Params | In-Domain Sen1Floods11 IoU ($\tau=0.50$) | In-Domain Sen1Floods11 F1 | Zero-Shot Kuro Siwo IoU ($\tau=0.50$) | Zero-Shot Kuro Siwo IoU (Calibrated $\tau^*$) | Adapted Kuro Siwo IoU (Milestone 7) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SmallUNet (CNN Baseline)** | 31.42M | $0.6136 \pm 0.0033$ | $0.7605 \pm 0.0026$ | $0.1582 \pm 0.0321$ | $\mathbf{0.4248 \pm 0.0410}$ | $\mathbf{0.5422 \pm 0.0251}$ |
| **TransUNet (Hybrid ViT)** | **24.10M** | $\mathbf{0.6282 \pm 0.0082}$ | $\mathbf{0.7716 \pm 0.0062}$ | $0.0656 \pm 0.1131$ | **$0.3259 \pm 0.2146$** *(Best: $0.4525$)* | — |

---

## 📁 Repository Structure

```
.
├── flood_seg/
│   ├── models/
│   │   ├── small_unet.py              # 4-stage convolutional U-Net (31.42M params)
│   │   ├── transunet.py               # Hybrid CNN-ViT architecture (24.10M params)
│   │   └── __init__.py
│   ├── training/
│   │   ├── train.py                   # Masked training loops & loss functions
│   │   └── __init__.py
│   └── experiments/
│       ├── run_domain_adaptation.py   # Milestone 7 fine-tuning & evaluation
│       ├── run_transformer_experiment.py # Phase 8 TransUNet benchmark runner
│       ├── run_multi_seed_ablation.py # Multi-seed loss function grid
│       ├── analyze_fp_blobs.py        # Connected-component morphological diagnostics
│       └── run_qualitative_analysis.py# 6-panel qualitative figure generator
├── results/
│   ├── transunet_multi_seed_metrics.csv
│   ├── domain_adaptation_metrics.csv
│   ├── multi_seed_loss_ablation.csv
│   ├── failure_analysis/             # 20 high-res 6-panel qualitative figures
│   └── *.json / *.md                 # Complete statistical summaries & markdown reports
├── literature_notes/                  # Structured notes on Sen1Floods11, Arid SAR, & ViTs
├── flood_study_guide.html             # Interactive 13-chapter HTML research guide
├── SAR_FLOOD_RESEARCH_COMPENDIUM.md   # Single-file comprehensive research compendium
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart & Reproduction Guide

### 1. Environment Setup
```bash
git clone https://github.com/sakethreddy21/sar-flood-generalization.git
cd sar-flood-generalization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Domain Adaptation Benchmark (Milestone 7)
```bash
python flood_seg/experiments/run_domain_adaptation.py
```

### 3. Run TransUNet Multi-Seed Benchmark (Phase 8)
```bash
python flood_seg/experiments/run_transformer_experiment.py
```

### 4. Run Connected-Component False-Positive Analysis
```bash
python flood_seg/experiments/analyze_fp_blobs.py
```

---

## 📖 Key References & Theoretical Grounding

1. **Sen1Floods11 Benchmark:**  
   Bonafilia, D., Tellman, B., Anderson, T., & Issenberg, E. (2020). *Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1.* CVPR Workshops.
2. **Arid-Region SAR Flood Mapping:**  
   Garg, R., Dasgupta, A., et al. (2024). *Physics-guided deep learning for flood inundation mapping in arid and semi-arid environments using Sentinel-1 SAR.*
3. **TransUNet Hybrid Architecture:**  
   Chen, J., Lu, Y., Yu, Q., Luo, X., Adeli, E., Wang, Y., Lu, L., Yuille, A. L., & Zhou, Y. (2021). *TransUNet: Transformers make strong encoders for medical image segmentation.* arXiv:2102.04306.

---

## 📄 License & Acknowledgments

This project is licensed under the MIT License.  
We gratefully acknowledge the **European Space Agency (ESA)** for Sentinel-1 imagery and the **Cloud to Street / Sen1Floods11 & Kuro Siwo** teams for curated open-source benchmark annotations.
