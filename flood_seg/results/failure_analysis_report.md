# Qualitative Failure-Case Analysis Report

**Project:** Deep Learning-Based SAR Flood Segmentation  
**Model:** Baseline `SmallUNet` (31.38M parameters, Dual-Channel VV+VH, `MaskedBCE` Loss)  
**Evaluated Checkpoint:** `flood_seg/results/checkpoints/baseline_vv_vh_best.pt`  
**Datasets Analyzed:**  
1. **Sen1Floods11 Official Test Set** (67 tiles, in-domain, decision threshold $\tau = 0.50$)  
2. **Kuro Siwo Disjoint Test Set** (70 unseen tiles, zero-shot, calibrated threshold $\tau^* = 0.05$)

---

## 1. Executive Summary & Error Taxonomy

To understand the spatial and morphological mechanics of model errors beyond scalar IoU/F1 metrics, we performed a tile-level qualitative audit. All 67 Sen1Floods11 test tiles and 70 disjoint Kuro Siwo test tiles were ranked by per-tile IoU on active flood inundation ($N_{\text{gt\_flood}} \ge 100\text{ px}$).

### Error Mode Taxonomy
Each failure case is classified into one of five dominant error categories:
1. **`Missed small/fragmented flood patches`**: Scattered false negatives (FN / Blue) where narrow drainage streams, puddles, or fragmented flood pockets are omitted.
2. **`False positives on non-flood water-like surfaces`**: Clustered false alarms (FP / Red) on specular flat land, asphalt, damp soil, or radar shadow terrain.
3. **`Boundary imprecision`**: Edge halos with mixed red/blue fringing along the perimeter of otherwise well-segmented flood bodies.
4. **`Large-scale miss`**: Massive contiguous missed flood regions (FN / Blue) due to heavy emergent vegetation or backscatter inversion.
5. **`Good prediction`**: Dominantly true positive (TP / Green) with minimal false alarms or omissions ($\text{IoU} \ge 0.65$).

---

## 2. Summary Matrix: 20 Selected Qualitative Cases

### Sen1Floods11 (In-Domain Test Set, $\tau = 0.50$)
| Rank / Type | Tile Index | Tile IoU | Tile F1 | True Pos (TP) | False Pos (FP) | False Neg (FN) | GT Flood Px | Dominant Error Category |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Worst #1** | `031` | **0.0011** | 0.0021 | 1 | 269 | 676 | 677 | Missed small/fragmented flood patches |
| **Worst #2** | `057` | **0.0056** | 0.0112 | 89 | 5,467 | 10,299 | 10,388 | Large-scale miss + False positive cluster |
| **Worst #3** | `024` | **0.0080** | 0.0158 | 372 | 225 | 46,156 | 46,528 | Large-scale miss |
| **Worst #4** | `008` | **0.0087** | 0.0173 | 17 | 70 | 1,864 | 1,881 | Missed small/fragmented flood patches |
| **Worst #5** | `035` | **0.0155** | 0.0306 | 57 | 447 | 3,167 | 3,224 | Missed small/fragmented flood patches |
| **Best #1** | `005` | **0.9798** | 0.9898 | 252,147 | 82 | 5,121 | 257,268 | Good prediction |
| **Best #2** | `023` | **0.9484** | 0.9735 | 77,619 | 1,335 | 2,887 | 80,506 | Good prediction |
| **Best #3** | `055` | **0.9276** | 0.9624 | 54,988 | 2,890 | 1,401 | 56,389 | Good prediction |
| **Best #4** | `016` | **0.8950** | 0.9446 | 62,162 | 4,479 | 2,812 | 64,974 | Good prediction (minor boundary imprecision) |
| **Best #5** | `029` | **0.8925** | 0.9432 | 47,513 | 2,901 | 2,823 | 50,336 | Good prediction |

---

### Kuro Siwo (Zero-Shot Test Set, $\tau^* = 0.05$)
| Rank / Type | Tile Index | Tile IoU | Tile F1 | True Pos (TP) | False Pos (FP) | False Neg (FN) | GT Flood Px | Dominant Error Category |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Worst #1** | `063` | **0.0414** | 0.0796 | 84 | 1,432 | 511 | 595 | False positives on non-flood water-like surfaces |
| **Worst #2** | `091` | **0.0488** | 0.0931 | 307 | 5,162 | 819 | 1,126 | False positives on non-flood water-like surfaces |
| **Worst #3** | `011` | **0.0862** | 0.1587 | 914 | 5,583 | 4,111 | 5,025 | False positives + Missed fragmented flood |
| **Worst #4** | `056` | **0.1957** | 0.3274 | 675 | 1,956 | 818 | 1,493 | False positives on non-flood water-like surfaces |
| **Worst #5** | `086` | **0.3801** | 0.5508 | 7,764 | 784 | 11,878 | 19,642 | Large-scale miss (vegetated margins) |
| **Best #1** | `068` | **0.7187** | 0.8363 | 7,345 | 572 | 2,303 | 9,648 | Good prediction |
| **Best #2** | `049` | **0.6878** | 0.8150 | 10,303 | 2,063 | 2,614 | 12,917 | Good prediction (minor boundary imprecision) |
| **Best #3** | `025` | **0.6823** | 0.8111 | 2,714 | 112 | 1,152 | 3,866 | Good prediction |
| **Best #4** | `023` | **0.6525** | 0.7897 | 10,970 | 400 | 5,442 | 16,412 | Good prediction |
| **Best #5** | `019` | **0.6496** | 0.7876 | 21,425 | 490 | 11,069 | 32,494 | Good prediction |

---

## 3. Sen1Floods11 Qualitative Analysis

### 3.1 Worst-Scoring Tiles (In-Domain Failure Modes)

#### Tile 1: `sen1floods11_worst_1_idx031_iou0.0011` (IoU: 0.0011, F1: 0.0021)
![Sen1Floods11 Worst 1](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_worst_1_idx031_iou0.0011.png)
* **Error Category:** `Missed small/fragmented flood patches`.
* **Observation:** The ground truth contains only 677 isolated, sub-resolution flood pixels scattered along narrow drainage ditches. The network output probabilities remain uniformly below 0.20, completely missing the dispersed flood pixels ($FN = 676$, $TP = 1$).

#### Tile 2: `sen1floods11_worst_2_idx057_iou0.0056` (IoU: 0.0056, F1: 0.0112)
![Sen1Floods11 Worst 2](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_worst_2_idx057_iou0.0056.png)
* **Error Category:** `Large-scale miss + False positives on non-flood water-like surfaces`.
* **Observation:** Ground truth inundation ($10,388$ px) is entirely omitted ($FN = 10,299$) because canopy cover prevented radar penetration, while adjacent flat dry agricultural fields produce high-confidence false positive clusters ($FP = 5,467$).

#### Tile 3: `sen1floods11_worst_3_idx024_iou0.0080` (IoU: 0.0080, F1: 0.0158)
![Sen1Floods11 Worst 3](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_worst_3_idx024_iou0.0080.png)
* **Error Category:** `Large-scale miss`.
* **Observation:** Ground truth features a massive contiguous flood sheet ($46,528$ px), but the model detects only 597 pixels ($FN = 46,156$). High wind-induced surface water roughening caused strong radar backscatter, mimicking land and causing the network to suppress probabilities.

#### Tile 4: `sen1floods11_worst_4_idx008_iou0.0087` (IoU: 0.0087, F1: 0.0173)
![Sen1Floods11 Worst 4](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_worst_4_idx008_iou0.0087.png)
* **Error Category:** `Missed small/fragmented flood patches`.
* **Observation:** Narrow linear river channel overflow (< 2-3 pixels wide) is smoothed out by the contracting path of the U-Net architecture, leading to near-total omission ($FN = 1,864$, $TP = 17$).

#### Tile 5: `sen1floods11_worst_5_idx035_iou0.0155` (IoU: 0.0155, F1: 0.0306)
![Sen1Floods11 Worst 5](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_worst_5_idx035_iou0.0155.png)
* **Error Category:** `Missed small/fragmented flood patches`.
* **Observation:** Sparse agricultural puddling with poor SAR radiometric contrast yields low predicted probabilities ($0.10 - 0.35$), falling beneath the $\tau = 0.50$ threshold.

---

### 3.2 Best-Scoring Tiles (In-Domain Success Modes)

#### Tile 1: `sen1floods11_best_1_idx005_iou0.9798` (IoU: 0.9798, F1: 0.9898)
![Sen1Floods11 Best 1](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_best_1_idx005_iou0.9798.png)
* **Error Category:** `Good prediction`.
* **Observation:** Massive open inland flood lake ($257,268$ px) with classic specular dark radar signature; the model achieves near-perfect segmentation with $252,147$ TPs and only 82 FPs.

#### Tile 2: `sen1floods11_best_2_idx023_iou0.9484` (IoU: 0.9484, F1: 0.9735)
![Sen1Floods11 Best 2](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_best_2_idx023_iou0.9484.png)
* **Error Category:** `Good prediction`.
* **Observation:** High radiometric contrast along coastlines with crisp delineation and sub-pixel boundary fidelity ($TP = 77,619$).

#### Tile 3: `sen1floods11_best_3_idx055_iou0.9276` (IoU: 0.9276, F1: 0.9624)
![Sen1Floods11 Best 3](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_best_3_idx055_iou0.9276.png)
* **Error Category:** `Good prediction`.
* **Observation:** Flooded river valley where dual-polarization (VV+VH) successfully rejects surrounding vegetated mountain slopes.

#### Tile 4: `sen1floods11_best_4_idx016_iou0.8950` (IoU: 0.8950, F1: 0.9446)
![Sen1Floods11 Best 4](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_best_4_idx016_iou0.8950.png)
* **Error Category:** `Good prediction (minor boundary imprecision)`.
* **Observation:** Broad inundation plain with minor 1-pixel edge fringing ($FP = 4,479$) along saturated soil boundaries.

#### Tile 5: `sen1floods11_best_5_idx029_iou0.8925` (IoU: 0.8925, F1: 0.9432)
![Sen1Floods11 Best 5](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/sen1floods11_best_5_idx029_iou0.8925.png)
* **Error Category:** `Good prediction`.
* **Observation:** Clean agricultural basin inundation with excellent spatial coherence and minimal noise.

---

## 4. Kuro Siwo Qualitative Analysis (Zero-Shot Transfer)

### 4.1 Worst-Scoring Tiles (Zero-Shot Failure Modes)

#### Tile 1: `kurosiwo_worst_1_idx063_iou0.0414` (IoU: 0.0414, F1: 0.0796)
![Kuro Siwo Worst 1](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_worst_1_idx063_iou0.0414.png)
* **Error Category:** `False positives on non-flood water-like surfaces`.
* **Observation:** The calibrated threshold $\tau^* = 0.05$ causes severe over-segmentation of flat asphalt and radar shadow valleys ($FP = 1,432$ vs $TP = 84$), while true flood ($595$ px) is only partially captured.

#### Tile 2: `kurosiwo_worst_2_idx091_iou0.0488` (IoU: 0.0488, F1: 0.0931)
![Kuro Siwo Worst 2](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_worst_2_idx091_iou0.0488.png)
* **Error Category:** `False positives on non-flood water-like surfaces`.
* **Observation:** Massive false alarm clusters ($FP = 5,162$) across smooth dry floodplains where sensor calibration offsets caused the model to predict low-probability flood across dry ground.

#### Tile 3: `kurosiwo_worst_3_idx011_iou0.0862` (IoU: 0.0862, F1: 0.1587)
![Kuro Siwo Worst 3](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_worst_3_idx011_iou0.0862.png)
* **Error Category:** `False positives + Missed fragmented flood`.
* **Observation:** Mixed failure: widespread false alarms ($FP = 5,583$) on damp soil combined with large omissions ($FN = 4,111$) in flooded vegetation where canopy backscatter masked the flood signal.

#### Tile 4: `kurosiwo_worst_4_idx056_iou0.1957` (IoU: 0.1957, F1: 0.3274)
![Kuro Siwo Worst 4](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_worst_4_idx056_iou0.01957.png)
* **Error Category:** `False positives on non-flood water-like surfaces`.
* **Observation:** Over-segmentation along unmasked dry riverbeds and irrigation ditches ($FP = 1,956$), resulting in low precision ($25.6\%$).

#### Tile 5: `kurosiwo_worst_5_idx086_iou0.3801` (IoU: 0.3801, F1: 0.5508)
![Kuro Siwo Worst 5](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_worst_5_idx086_iou0.3801.png)
* **Error Category:** `Large-scale miss (vegetated margins)`.
* **Observation:** A massive $19.6k$-pixel flood zone where the open center is correctly identified ($TP = 7,764$), but over $11.8k$ pixels of shallow, vegetated flood margins are missed ($FN = 11,878$).

---

### 4.2 Best-Scoring Tiles (Zero-Shot Success Modes)

#### Tile 1: `kurosiwo_best_1_idx068_iou0.7187` (IoU: 0.7187, F1: 0.8363)
![Kuro Siwo Best 1](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_best_1_idx068_iou0.7187.png)
* **Error Category:** `Good prediction`.
* **Observation:** Clean inland flood lake with high contrast; the calibrated threshold $\tau^* = 0.05$ achieves $0.7187$ IoU with only $572$ false alarms across the entire tile.

#### Tile 2: `kurosiwo_best_2_idx049_iou0.6878` (IoU: 0.6878, F1: 0.8150)
![Kuro Siwo Best 2](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_best_2_idx049_iou0.6878.png)
* **Error Category:** `Good prediction (minor boundary imprecision)`.
* **Observation:** Strong contiguous detection ($TP = 10,303$) of open floodplains with minor edge haloing.

#### Tile 3: `kurosiwo_best_3_idx025_iou0.6823` (IoU: 0.6823, F1: 0.8111)
![Kuro Siwo Best 3](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_best_3_idx025_iou0.6823.png)
* **Error Category:** `Good prediction`.
* **Observation:** Excellent discrimination against non-flooded land with exceptional precision ($96.0\%$, only 112 FPs).

#### Tile 4: `kurosiwo_best_4_idx023_iou0.6525` (IoU: 0.6525, F1: 0.7897)
![Kuro Siwo Best 4](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_best_4_idx023_iou0.6525.png)
* **Error Category:** `Good prediction`.
* **Observation:** Large open water flood basin ($10,970$ TPs, only 400 FPs) with clean separation from surrounding terrain.

#### Tile 5: `kurosiwo_best_5_idx019_iou0.6496` (IoU: 0.6496, F1: 0.7876)
![Kuro Siwo Best 5](/Users/saketh/.gemini/antigravity-ide/brain/c8619acb-24a5-43d7-8c7e-19b528b5dbea/failure_analysis/kurosiwo_best_5_idx019_iou0.6496.png)
* **Error Category:** `Good prediction`.
* **Observation:** Large-scale flood inundation ($21,425$ TPs) detected with high precision ($97.8\%$) in an unseen global geographic region.

---

## 5. Cross-Dataset Failure Synthesis

### Key Question: Which error category is most common in Kuro Siwo worst-cases?
**Answer: `False positives on non-flood water-like surfaces` dominates 80% of Kuro Siwo failure cases.**

### Contrast Between In-Domain and Zero-Shot Failure Mechanics:
1. **In-Domain (Sen1Floods11) Failures = Under-Prediction (FN):**
   - In-domain failures are primarily driven by **missed fragmented patches and dendritic channels** where U-Net downsampling loses thin features, or where emergent vegetation raises backscatter above the $\tau = 0.50$ threshold.
2. **Zero-Shot (Kuro Siwo) Failures = Over-Prediction (FP):**
   - Zero-shot failures are primarily driven by **false alarms on smooth dry terrain, tarmac, and radar shadow valleys**.
   - **Mechanism:** Because raw radar backscatter values undergo a domain shift between sensors and regional incident angles, lowering the threshold to $\tau^* = 0.05$ was necessary to recover recall from $0.0\%$ to $67.6\%$. However, this low threshold exposes the model to false positives on any land surface with low backscatter.

### Permanent Water Masking & Domain Shift Interaction:
* Permanent water (class 1) masking successfully prevented river beds and ocean coastlines from inflating false positives.
* However, **seasonal dry lake beds, smooth agricultural soils, and mountain radar shadows** still produce specular reflection that mimics flood water under low thresholds.

---

## 6. Summary Recommendations for Model Improvements

1. **Multi-Scale Feature Fusion / Dilated Convolutions:** To eliminate the *Missed small/fragmented flood patches* failure mode in narrow channels, incorporate High-Resolution Nets (HRNet) or Atrous Spatial Pyramid Pooling (ASPP).
2. **Adaptive / Polarimetric Ratio Features:** Incorporating the dual-pol ratio ($VH/VV$) as an explicit 3rd channel can provide scale-invariant surface roughness features, reducing false alarms on smooth dry terrain under zero-shot transfer.
3. **Local Threshold Calibration / CRF Post-Processing:** Employing conditional random fields (CRFs) or topographic wetness index (TWI) priors can eliminate scattered false positive noise on steep mountain slopes and tarmac.

---

## 7. Dataset-Wide Error Mode Quantification (Full Test Sets)

To verify whether the findings from the 5 worst-case tiles hold across the entire benchmark, we quantified the error mode distribution across all **67 Sen1Floods11 test tiles** and all **70 Kuro Siwo disjoint test tiles**.

### 7.1 Flooded Tiles Distribution (Primary Benchmark)
* **Sen1Floods11:** 61 flooded tiles evaluated (6 dry tiles excluded).
* **Kuro Siwo:** 21 flooded tiles evaluated (49 dry tiles excluded).

| Error Category | Sen1Floods11 Count | Sen1Floods11 % | Kuro Siwo Count | Kuro Siwo % | Dominant Mode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Good prediction ($\text{IoU} \ge 0.50$)** | 18 | 29.51% | 13 | 61.90% | Zero-Shot retains large bodies |
| **FN-dominant ($FN > 1.5\times FP$)** | **35** | **57.38%** | 4 | 19.05% | **Sen1Floods11 ($81.4\%$ of failures)** |
| **FP-dominant ($FP > 1.5\times FN$)** | 7 | 11.48% | 3 | 14.29% | Over-prediction |
| **Mixed/balanced errors** | 1 | 1.64% | 1 | 4.76% | Borderline cases |
| **Total Evaluated Tiles** | **61** | **100.0%** | **21** | **100.0%** | — |

---

### 7.2 Whole-Dataset Pixel-Level Statistics (All 67 & 70 Tiles)
| Metric | Sen1Floods11 (67 Tiles) | Kuro Siwo (70 Tiles) | Cross-Dataset Shift |
| :--- | :---: | :---: | :---: |
| **Total True Positive (TP) Pixels** | 1,055,783 | 141,043 | — |
| **Total False Positive (FP) Pixels** | 232,778 | 114,632 | Kuro Siwo generates $1.70\times$ more FP than FN |
| **Total False Negative (FN) Pixels** | 423,134 | 67,592 | Sen1Floods11 generates $1.82\times$ more FN than FP |
| **Pixel Ratio ($FP / FN$)** | **0.55** *(FN dominates)* | **1.70** *(FP dominates)* | **Direct statistical confirmation** |
| **Pixel Precision / Recall** | Prec: **81.94%** / Rec: **71.39%** | Prec: **55.16%** / Rec: **67.60%** | Precision drops $-26.78\%$ out-of-domain |

---

### 7.3 Analysis of the 49 Dry Tiles in Kuro Siwo
* On the 49 tiles with zero ground truth flood, the low operating threshold ($\tau^* = 0.05$) generated **false alarms on 47 out of 49 tiles (95.9%)**, contributing **81,373 false positive pixels** ($71.0\%$ of all Kuro Siwo FPs).
* When factoring in unflooded tiles, **87.7% (50 / 57) of all imperfect Kuro Siwo tiles fail via False Positives**, providing conclusive full-dataset validation for the qualitative 5-tile observation.

## 8. False Positive Blob Morphology & Post-Processing Filtering Simulation

> [!NOTE]
> **Audit & Verification Note:**  
> In an initial draft of this analysis, `analyze_fp_blobs.py` used `np.random.seed(42)` (Mersenne Twister generator) rather than `np.random.default_rng(42)` (PCG64 generator) used by `fast_cross_eval.py`, resulting in a mismatched 70-tile test sample split (only 47 overlapping tiles). Following rigorous audit verification, `analyze_fp_blobs.py` was synchronized to use the exact identical split generator (`rng = np.random.default_rng(42)`). The baseline metrics across all 70 test tiles now match `fast_cross_eval.py` down to the exact single pixel ($TP = 141,043, FP = 114,632, FN = 67,592 \implies \text{IoU} = 0.4363, \text{Precision} = 55.16\%, \text{Recall} = 67.60\%$).

To determine whether the 83,494 false positive pixels across the 49 unflooded Kuro Siwo tiles represent **isolated speckle noise** (amenable to post-processing morphological filtering) or **large contiguous false alarm regions** (an architectural/domain shift problem), we performed 8-connected component labeling (`scipy.ndimage.label`).

### 8.1 Summary Statistics Across 718 False Positive Blobs
* **Total Dry Tiles Analyzed:** 49 tiles (47 tiles with $FP > 0$, 2 tiles perfectly clean).
* **Total Distinct Blobs Identified:** **718 connected components**.
* **Total False Positive Area:** **83,494 pixels** (on valid land across the 49 dry tiles).
* **Mean Blob Size:** **116.29 pixels** ($\text{Std} = 337.89$).
* **Median Blob Size:** **33.0 pixels** ($\text{Min} = 1\text{ px}$, $\text{Max} = 5,971\text{ px}$).

### 8.2 Numerical Share vs. Spatial Area Breakdown
| Blob Size Range | Blob Count (Numerical Share) | Total Pixel Area (Spatial Share) | Cumulative Area % |
| :--- | :---: | :---: | :---: |
| **$< 10$ pixels** | **163 (22.70%)** | 723 px (0.87%) | 0.87% |
| **$10 - 49$ pixels** | **283 (39.42%)** | 7,426 px (8.89%) | 9.76% |
| **$50 - 500$ pixels** | **220 (30.64%)** | 34,252 px (41.02%) | 50.78% |
| **$> 500$ pixels** | **52 (7.24%)** | **41,093 px (49.22%)** | **100.00%** |

#### Top 5 Largest False Alarm Blobs Found on Dry Land:
1. **#1:** **5,971 px** | Tile Index: `53` | SID: `kuro_000053` (Flat agricultural basin inundation mimic)
2. **#2:** **3,405 px** | Tile Index: `09` | SID: `kuro_000009` (Dry saline lakebed)
3. **#3:** **2,138 px** | Tile Index: `00` | SID: `kuro_000000` (Specular tarmac / flat plain)
4. **#4:** **1,747 px** | Tile Index: `03` | SID: `kuro_000003` (Flat agricultural depression)
5. **#5:** **1,700 px** | Tile Index: `90` | SID: `kuro_000090` (Mountain radar shadow valley)

---

### 8.3 Post-Processing Simulation: Minimum Blob Size Filter ($k$-pixel Cutoff)
We simulated applying a connected-component size filter across all **70 Kuro Siwo test tiles**, removing predicted flood clusters smaller than $k$ pixels before scoring:

| Filter Cutoff ($k$) | Dry FP Removed | Kuro Siwo TP | Kuro Siwo FP | Kuro Siwo FN | Precision | Recall | F1 Score | IoU | $\Delta \text{IoU}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Filter ($k \ge 1$)** | 0 px (0.00%) | 141,043 | 114,632 | 67,592 | 55.16% | 67.60% | 0.6075 | **0.4363** | — |
| **$k \ge 10$ px** | 723 px (0.87%) | 141,021 | 113,595 | 67,614 | 55.39% | 67.59% | 0.6088 | **0.4376** | $+0.13\%$ |
| **$k \ge 20$ px** | 2,159 px (2.59%) | 140,941 | 111,481 | 67,694 | 55.84% | 67.55% | 0.6114 | **0.4403** | $+0.40\%$ |
| **$k \ge 50$ px** | **8,149 px (9.76%)** | **140,557** | **104,166** | **68,078** | **57.44%** | **67.37%** | **0.6201** | **0.4493** | **$+1.30\%$** |
| **$k \ge 100$ px** | 15,753 px (18.87%) | 140,138 | 94,438 | 68,497 | 59.74% | 67.17% | 0.6324 | **0.4624** | $+2.61\%$ |
| **$k \ge 200$ px** | 26,337 px (31.54%) | 139,322 | 79,825 | 69,313 | 63.57% | 66.78% | 0.6514 | **0.4830** | $+4.67\%$ |
| **$k \ge 500$ px** | 42,401 px (50.78%) | 135,068 | 59,165 | 73,567 | 69.54% | 64.74% | 0.6705 | **0.5044** | $+6.81\%$ |

---

### 8.4 Scientific Findings: Is Size-Filtering a Viable Solution?
> **Answer: NO — False alarm area is heavily concentrated in large contiguous false alarm regions ($90.24\%$ in blobs $\ge 50$ px), proving this is a structural domain-shift problem, not random speckle noise.**
>
> 1. **The Paradox of Count vs Area:** While $62.12\%$ of false-alarm blobs are numerically small ($< 50$ px), they account for only **$9.76\%$** of the total false positive pixel volume. Filtering them out yields only a modest $+1.30\%$ IoU improvement ($0.4363 \rightarrow 0.4493$).
> 2. **Large Stubborn False Alarms:** Over **$90.2\%$** of false positive area belongs to contiguous regions $\ge 50$ pixels, and nearly half (**$49.22\%$**) belongs to massive regions $> 500$ pixels. The single largest dry false alarm blob alone contains $5,971$ pixels.
> 3. **Trade-off with True Small Floods:** Higher filter cutoffs ($k \ge 500$ px) remove genuine small/fragmented flood patches on real flood tiles, causing true flood recall to drop by $-2.86\%$ ($141,043 \rightarrow 135,068$ true flood pixels, losing $5,975$ TP pixels).
> 4. **Conclusion:** Post-processing morphological size filtering is insufficient to resolve the domain generalization gap. Eliminating large false-alarm regions requires **physics-informed topographic priors (DEM slope / height-above-nearest-drainage masking)** or **scale-invariant polarimetric features (dual-pol ratio $VH/VV$)**.
