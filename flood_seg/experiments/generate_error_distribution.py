"""
Dataset-Wide Error Mode Distribution Analysis
============================================
Quantifies error mode distribution (Good, FN-dominant, FP-dominant, Mixed)
across the FULL test sets of Sen1Floods11 (67 tiles) and Kuro Siwo (70 tiles).
"""

import os
import csv
import pandas as pd
import numpy as np

workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sen1_csv = os.path.join(workspace_root, "results", "sen1floods11_test_per_tile_metrics.csv")
kuro_csv = os.path.join(workspace_root, "results", "kuro_siwo_calibrated_metrics.csv")
out_csv = os.path.join(workspace_root, "results", "error_mode_distribution.csv")
out_csv_dup = os.path.join(workspace_root, "flood_seg", "results", "error_mode_distribution.csv")


def classify_tile(row, ratio_threshold=1.5):
    iou = row['iou']
    fp = row['fp']
    fn = row['fn']
    
    if iou >= 0.50:
        return "Good prediction (IoU >= 0.50)"
    elif fp > ratio_threshold * fn:
        return "FP-dominant (FP > 1.5*FN)"
    elif fn > ratio_threshold * fp:
        return "FN-dominant (FN > 1.5*FP)"
    else:
        return "Mixed/balanced errors"


def main():
    df_sen1 = pd.read_csv(sen1_csv)
    df_kuro = pd.read_csv(kuro_csv)

    # 1. Primary Analysis: Flooded Tiles (TP + FN > 0)
    df_sen1_flooded = df_sen1[(df_sen1['tp'] + df_sen1['fn']) > 0].copy()
    df_kuro_flooded = df_kuro[(df_kuro['tp'] + df_kuro['fn']) > 0].copy()

    df_sen1_flooded['category'] = df_sen1_flooded.apply(classify_tile, axis=1)
    df_kuro_flooded['category'] = df_kuro_flooded.apply(classify_tile, axis=1)

    categories = [
        "Good prediction (IoU >= 0.50)",
        "FN-dominant (FN > 1.5*FP)",
        "FP-dominant (FP > 1.5*FN)",
        "Mixed/balanced errors"
    ]

    records = []
    
    sen1_n = len(df_sen1_flooded)
    kuro_n = len(df_kuro_flooded)
    
    sen1_counts = df_sen1_flooded['category'].value_counts()
    kuro_counts = df_kuro_flooded['category'].value_counts()

    for cat in categories:
        s_cnt = int(sen1_counts.get(cat, 0))
        s_pct = float((s_cnt / sen1_n) * 100) if sen1_n > 0 else 0.0
        
        k_cnt = int(kuro_counts.get(cat, 0))
        k_pct = float((k_cnt / kuro_n) * 100) if kuro_n > 0 else 0.0

        records.append({
            "category": cat,
            "sen1_count": s_cnt,
            "sen1_pct": round(s_pct, 2),
            "kuro_count": k_cnt,
            "kuro_pct": round(k_pct, 2)
        })

    # Save to CSV
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    df_out.to_csv(out_csv_dup, index=False)
    print(f"✓ Saved distribution to {out_csv}")
    print("\n" + "="*80)
    print(" DATASET-WIDE ERROR DISTRIBUTION (FLOODED TILES)")
    print("="*80)
    print(f"Sen1Floods11: Total = {len(df_sen1)}, Excluded (Dry) = {len(df_sen1) - sen1_n}, Evaluated Flooded = {sen1_n}")
    print(f"Kuro Siwo:    Total = {len(df_kuro)}, Excluded (Dry) = {len(df_kuro) - kuro_n}, Evaluated Flooded = {kuro_n}")
    print("-" * 80)
    for r in records:
        print(f"  {r['category']:32s} | Sen1: {r['sen1_count']:2d} ({r['sen1_pct']:5.2f}%) | Kuro: {r['kuro_count']:2d} ({r['kuro_pct']:5.2f}%)")
    print("="*80)


if __name__ == "__main__":
    main()
