"""
prepare.py
Feature engineering for the 3-class water pipeline leak detection model.

Classes (based on loss_percent thresholds):
  0 — No Leakage       : loss_percent  < 10 %
  1 — Possible Leakage : loss_percent 10 – 30 %
  2 — Leakage          : loss_percent >= 30 %

Computes 2-sensor features from flow_in and flow_out only.
Saves ../data/features.csv.

Run from the src/ directory or anywhere — paths are relative to this file.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR  = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / "data" / "water_pipeline_condition_dataset.csv"
OUT_PATH  = BASE_DIR / "data" / "features.csv"

# ---------------------------------------------------------------------------
# 3-class label thresholds (applied to loss_percent)
# ---------------------------------------------------------------------------
# 0 – 10 %  → No Leakage
# 10 – 30 % → Possible Leakage
# 30 – 100% → Leakage
NO_LEAK_THRESHOLD       = 10.0   # loss_percent < this  → No Leakage
POSSIBLE_LEAK_THRESHOLD = 30.0   # loss_percent < this  → Possible Leakage
                                  # loss_percent >= 30   → Leakage

CLASS_NAMES = {0: "No Leakage", 1: "Possible Leakage", 2: "Leakage"}


def assign_3class_label(loss_pct):
    """
    Assign a 3-class integer label from loss_percent.
    Returns NaN for no-flow rows (loss_pct is NaN).

    0 → No Leakage        (0 – <10 %)
    1 → Possible Leakage  (10 – <30 %)
    2 → Leakage           (>= 30 %)
    """
    if pd.isna(loss_pct):
        return np.nan
    if loss_pct < NO_LEAK_THRESHOLD:
        return 0
    elif loss_pct < POSSIBLE_LEAK_THRESHOLD:
        return 1
    else:
        return 2


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def prepare():
    # ------------------------------------------------------------------
    # Load raw dataset
    # ------------------------------------------------------------------
    if not DATA_PATH.exists():
        print(f"ERROR: Dataset not found at {DATA_PATH}")
        sys.exit(1)

    print(f"Loading dataset from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"Full dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ------------------------------------------------------------------
    # Keep all rows that have flow_in and flow_out
    # (we apply our own 3-class labels from loss_percent, so we use
    #  the full dataset — not just the original leakage/normal subset)
    # ------------------------------------------------------------------
    df_clean = df.dropna(subset=["flow_in", "flow_out"]).copy()
    print(f"Rows with valid flow_in and flow_out: {len(df_clean):,}")

    # ------------------------------------------------------------------
    # Feature engineering from flow_in and flow_out ONLY
    #
    # flow_in, flow_out are FLOW RATES in m³/h over a 30-minute window.
    # Volume (litres) = rate (m³/h) × 0.5 h × 1000 L/m³
    # ------------------------------------------------------------------
    df_clean["inlet_volume_L"]  = df_clean["flow_in"]  * 0.5 * 1000.0
    df_clean["outlet_volume_L"] = df_clean["flow_out"] * 0.5 * 1000.0
    df_clean["difference_L"]    = (df_clean["inlet_volume_L"]
                                   - df_clean["outlet_volume_L"])

    # loss_percent: NaN when inlet == 0 (no flow — cannot assess)
    df_clean["loss_percent"] = np.where(
        df_clean["inlet_volume_L"] == 0.0,
        np.nan,
        df_clean["difference_L"] / df_clean["inlet_volume_L"] * 100.0,
    )

    # Flag zero-inlet rows
    df_clean["no_flow"] = df_clean["inlet_volume_L"] == 0.0

    # ------------------------------------------------------------------
    # 3-class label derived from loss_percent thresholds
    # ------------------------------------------------------------------
    df_clean["label_3class"] = df_clean["loss_percent"].apply(assign_3class_label)
    df_clean["label_name"]   = df_clean["label_3class"].map(CLASS_NAMES)

    # Drop no-flow rows from ML training data (they can't be classified)
    df_ml = df_clean[~df_clean["no_flow"]].copy()
    print(f"Rows available for ML training (flow > 0): {len(df_ml):,}")

    # ------------------------------------------------------------------
    # NOTE: Because the 3-class label is derived DIRECTLY from
    # loss_percent (a threshold rule), any ML model trained on these
    # labels will simply re-learn those thresholds. The ML model and
    # the threshold rule will be equivalent. This is disclosed clearly
    # in the reports and README.
    # ------------------------------------------------------------------
    print("\n!! NOTE: 3-class labels are derived directly from loss_percent thresholds.")
    print("   Any ML model trained on these features will learn those thresholds.")
    print("   This is expected and disclosed. The threshold rule is the operative")
    print("   classifier; the ML model provides calibrated probabilities.\n")

    # ------------------------------------------------------------------
    # Select output columns
    # ------------------------------------------------------------------
    keep_cols = [
        "scenario_id",
        "inlet_volume_L",
        "outlet_volume_L",
        "difference_L",
        "loss_percent",
        "no_flow",
        "label_3class",
        "label_name",
        "label",           # original source label for reference
    ]
    keep_cols = [c for c in keep_cols if c in df_ml.columns]
    features = df_ml[keep_cols].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    features.to_csv(OUT_PATH, index=False)
    print(f"Features saved to: {OUT_PATH}")
    print(f"Output shape: {features.shape[0]:,} rows × {features.shape[1]} columns")

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    print("\n--- Feature statistics ---")
    num_cols = ["inlet_volume_L", "outlet_volume_L", "difference_L", "loss_percent"]
    num_cols = [c for c in num_cols if c in features.columns]
    print(features[num_cols].describe().to_string())

    print("\n--- 3-Class label balance ---")
    vc = features["label_3class"].value_counts().sort_index()
    total = len(features)
    for lbl_val, count in vc.items():
        lbl_name = CLASS_NAMES.get(int(lbl_val), "?")
        print(f"  {int(lbl_val)} ({lbl_name:<18}): {count:>7,}  ({count/total*100:.1f}%)")

    print("\n--- Threshold boundaries ---")
    print(f"  No Leakage       : loss_percent  <  {NO_LEAK_THRESHOLD:.0f}%")
    print(f"  Possible Leakage : loss_percent  {NO_LEAK_THRESHOLD:.0f}% – <{POSSIBLE_LEAK_THRESHOLD:.0f}%")
    print(f"  Leakage          : loss_percent >= {POSSIBLE_LEAK_THRESHOLD:.0f}%")

    print(f"\n  no_flow rows excluded from ML set: "
          f"{df_clean['no_flow'].sum():,}  "
          f"({df_clean['no_flow'].mean()*100:.2f}%)")

    print("\nDone.")


if __name__ == "__main__":
    prepare()
