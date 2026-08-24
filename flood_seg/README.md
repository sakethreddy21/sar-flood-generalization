# Flood Segmentation Pipeline — Rebuilt from Scratch

A clean, modular, reproducible pipeline for **binary flood segmentation** using Sentinel-1 SAR imagery and a U-Net architecture.

## What This Project Does

This pipeline takes **Sentinel-1 SAR satellite images** (VV and VH polarization channels) and produces **pixel-level binary flood maps** — classifying each pixel as either flood or non-flood.

The complete flow:

```
SAR Image (VV + VH in dB)
  → Preprocessing (NaN handling → dB clipping → [0,1] normalization)
    → U-Net forward pass
      → Raw logits (1 value per pixel)
        → Sigmoid → probabilities [0, 1]
          → Threshold → binary mask (0 or 1)
            → Compare with ground truth
              → TP / FP / FN
                → Precision / Recall / F1 / IoU
```

## Dataset

**Sen1Floods11** — a globally distributed dataset for flood detection:
- 446 tiles of 512×512 pixels
- 8-band GeoTIFF files (we use bands 5 and 6: Sentinel-1 VV and VH)
- Official splits: 312 train / 67 val / 67 test
- Labels: 0 (land), 1 (flood), -1 (invalid/cloud)

## SAR Input

**Synthetic Aperture Radar (SAR)** works by sending microwave pulses and measuring the reflected signal:

- **VV (Vertical-Vertical)**: Sensitive to surface roughness. Open water acts like a mirror, reflecting radar away → appears very dark (low dB). Rough land scatters radar back → appears brighter.
- **VH (Vertical-Horizontal)**: Cross-polarized signal sensitive to volume scattering from vegetation and canopy.

The data is in **decibel (dB)** units. We clip and normalize:
- VV: clip [-25, 0] dB → scale to [0, 1]
- VH: clip [-32, 0] dB → scale to [0, 1]

**Safety check**: An assertion prevents accidentally applying `10*log10` to data already in dB.

## U-Net Architecture

SmallUNet with ~31.4M trainable parameters:

```
Encoder:  Input → 64 → 128 → 256 → 512 (with MaxPool 2×2)
Bottleneck: 512 → 1024
Decoder:  1024+512 → 512 → 256 → 128 → 64 (with skip connections)
Output:   64 → 1 (logits via 1×1 conv)
```

Key design decisions:
- **One output channel**: binary segmentation (flood or not)
- **Outputs logits** (not probabilities): BCEWithLogitsLoss applies sigmoid internally for numerical stability
- **Skip connections**: restore spatial precision lost during downsampling

## Training Procedure

```
For every batch:
  images → model → logits → BCEWithLogitsLoss(logits, targets) → backward() → optimizer.step()
```

- **Optimizer**: Adam (lr=0.001)
- **Loss**: MaskedBCEWithLogitsLoss (ignores pixels with label=-1)
- **Epochs**: up to 20 with early stopping (patience=5)
- **Checkpoint**: saved when validation IoU improves

## Loss Function

`MaskedBCEWithLogitsLoss`:
1. Filter out invalid pixels (label = -1)
2. Apply BCEWithLogitsLoss only on valid pixels
3. Returns scalar loss for backpropagation

`MaskedDiceBCELoss` (for ablation):
- Combines Dice loss (optimizes spatial overlap) with BCE loss
- Better handles class imbalance (floods are rare)

## Metrics

All metrics computed from the confusion matrix (flood class only):

| Metric | Formula | Meaning |
|--------|---------|---------|
| Precision | TP / (TP + FP) | Of predicted flood, how much is correct? |
| Recall | TP / (TP + FN) | Of actual flood, how much was detected? |
| F1 | 2TP / (2TP + FP + FN) | Harmonic mean of P and R |
| IoU | TP / (TP + FP + FN) | Spatial overlap (Jaccard index) |

Invalid pixels (label=-1) are excluded from all calculations.

## Threshold Calibration

1. Train the model
2. Sweep thresholds [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50] on **validation set only**
3. Select threshold that maximizes validation IoU
4. **Freeze** that threshold
5. Evaluate on test set using the frozen threshold

**CRITICAL**: We NEVER tune the threshold on the test set.

## Ablation Experiments

### Channel Ablation
Compare flood detection performance across three input configurations:
- **VV only** (1 channel)
- **VH only** (1 channel)
- **VV + VH** (2 channels)

Everything else stays identical (same split, epochs, optimizer, seed, preprocessing).

### Loss Ablation
Compare **BCE-only** vs **Dice + BCE** loss on VV+VH input.

## Cross-Dataset Evaluation

**Zero-shot transfer**: model trained on Sen1Floods11, evaluated on **Kuro Siwo** (no fine-tuning).

Key preprocessing differences handled:
- Sen1Floods11 SAR is in **dB** → normalize directly
- Kuro Siwo SAR is in **linear power** → convert to dB via `10*log10` first
- Kuro Siwo tiles are 224×224 → use **reflection padding** to 512×512
- Kuro Siwo mask classes: 0=land, 1=permanent water, 2=flood → only class 2 is flood

Uses the threshold calibrated on Sen1Floods11 validation (not Kuro Siwo).

## How to Reproduce

### Prerequisites
```bash
pip install torch rasterio numpy matplotlib pyyaml
```

### Run baseline experiment
```bash
# Uses MPS on Apple Silicon by default
python flood_seg/experiments/run_baseline.py --epochs 20 --device mps

# Or on CPU
python flood_seg/experiments/run_baseline.py --epochs 20 --device cpu
```

### Run ablation study
```bash
python flood_seg/experiments/run_ablation.py --epochs 20 --device mps
```

### Run cross-dataset evaluation
```bash
python flood_seg/experiments/run_cross_dataset.py \
    --checkpoint flood_seg/results/checkpoints/baseline_vv_vh_best.pt \
    --device mps
```

### Run individual module tests
```bash
python flood_seg/data/transforms.py      # Preprocessing self-test
python flood_seg/data/dataset.py         # Dataset loader self-test
python flood_seg/models/unet.py          # U-Net architecture self-test
python flood_seg/evaluation/metrics.py   # Metrics self-test
python flood_seg/training/losses.py      # Loss functions self-test
```

## Project Structure

```
flood_seg/
├── configs/
│   └── config.yaml               # Central configuration
├── data/
│   ├── dataset.py                 # Sen1Floods11 data loader
│   └── transforms.py             # Explicit SAR preprocessing
├── models/
│   └── unet.py                   # SmallUNet architecture
├── training/
│   ├── train.py                   # Training loop
│   └── losses.py                  # Loss functions (BCE, Dice+BCE)
├── evaluation/
│   ├── metrics.py                 # TP/FP/FN → P/R/F1/IoU
│   └── evaluate.py               # Threshold sweep + test eval
├── experiments/
│   ├── run_baseline.py            # VV+VH baseline
│   ├── run_ablation.py            # Channel + loss ablation
│   └── run_cross_dataset.py       # Kuro Siwo zero-shot
├── utils/
│   ├── visualization.py           # 6-panel visualizations
│   ├── seed.py                    # Reproducibility
│   └── checkpoint.py              # Save/load checkpoints
├── results/                       # All outputs
│   ├── checkpoints/
│   ├── visualizations/
│   └── *.csv
└── README.md
```

## Coding Rules

1. Never silently change preprocessing
2. Never silently resize images
3. Never tune thresholds on the test set
4. Never randomly mix train/test samples
5. Never apply sigmoid twice
6. Never apply log transformation twice
7. Never modify ground truth without documentation
8. Never use test-set performance for modeling decisions
9. Always report Precision, Recall, F1, AND IoU
10. Keep the implementation readable line by line
