"""
data_audit.py
Comprehensive data audit for the water pipeline condition dataset.

Run from the src/ directory or anywhere — paths are relative to this file.
Saves report to ../reports/data_audit_report.txt
"""

import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = Path(__file__).parent.parent
DATA_PATH   = BASE_DIR / "data" / "water_pipeline_condition_dataset.csv"
REPORT_DIR  = BASE_DIR / "reports"
REPORT_PATH = REPORT_DIR / "data_audit_report.txt"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FLOW_COLS = ["flow_in", "flow_out", "flow_deficit"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def section(title: str) -> str:
    bar = "=" * 70
    return f"\n{bar}\n  {title}\n{bar}\n"


def subsection(title: str) -> str:
    return f"\n--- {title} ---\n"


def pf(*args, **kwargs):
    """Print and also collect lines for the report."""
    line = " ".join(str(a) for a in args)
    print(line, **kwargs)
    return line


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------
def run_audit():
    lines = []

    def emit(text=""):
        print(text)
        lines.append(str(text))

    emit(section("DATA AUDIT REPORT — Water Pipeline Condition Dataset"))
    emit(f"Dataset path : {DATA_PATH}")
    emit(f"Report path  : {REPORT_PATH}")

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    emit(subsection("Loading dataset"))
    if not DATA_PATH.exists():
        emit(f"ERROR: File not found at {DATA_PATH}")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    emit(f"Shape        : {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ------------------------------------------------------------------
    # Columns & dtypes
    # ------------------------------------------------------------------
    emit(subsection("Columns and data types"))
    for col in df.columns:
        emit(f"  {col:<35} {str(df[col].dtype):<12} "
             f"nunique={df[col].nunique():,}  "
             f"nulls={df[col].isna().sum():,}")

    # ------------------------------------------------------------------
    # Units note
    # ------------------------------------------------------------------
    emit(subsection("Units and temporal context"))
    emit("  flow_in, flow_out, flow_deficit are FLOW RATES in m³/h.")
    emit("  Each row represents a 30-minute SCADA window (L-Town simulation).")
    emit("  Volume per window = flow_rate (m³/h) × 0.5 h × 1000 L/m³")
    emit("  These are NOT running totals — they are per-window averages.")

    # ------------------------------------------------------------------
    # Timestamp range
    # ------------------------------------------------------------------
    emit(subsection("Timestamp range"))
    ts_col = None
    for c in df.columns:
        if "time" in c.lower() or "date" in c.lower() or "timestamp" in c.lower():
            ts_col = c
            break
    if ts_col:
        try:
            df[ts_col] = pd.to_datetime(df[ts_col])
            emit(f"  Timestamp column : {ts_col}")
            emit(f"  Range            : {df[ts_col].min()}  →  {df[ts_col].max()}")
        except Exception:
            emit(f"  Timestamp column : {ts_col}  (could not parse as datetime)")
    else:
        emit("  No dedicated timestamp column found.")

    # ------------------------------------------------------------------
    # Data source / SCADA verification
    # ------------------------------------------------------------------
    emit(subsection("Data source verification"))
    if "data_source" in df.columns:
        src_counts = df["data_source"].value_counts()
        emit("  data_source value counts:")
        for src, cnt in src_counts.items():
            emit(f"    {src:<40} {cnt:>7,}")
        scada_present = df["data_source"].astype(str).str.lower().str.contains("scada|ltown|l-town").any()
        emit(f"  Contains SCADA/L-Town source: {scada_present}")
    else:
        emit("  'data_source' column not found in dataset.")

    # ------------------------------------------------------------------
    # Scenario IDs
    # ------------------------------------------------------------------
    emit(subsection("Scenario / session IDs"))
    if "scenario_id" in df.columns:
        n_scenarios = df["scenario_id"].nunique()
        emit(f"  Unique scenario_ids : {n_scenarios:,}")
        emit(f"  Rows per scenario   : min={df.groupby('scenario_id').size().min()}  "
             f"max={df.groupby('scenario_id').size().max()}  "
             f"median={df.groupby('scenario_id').size().median():.0f}")
    else:
        emit("  'scenario_id' column not found.")

    # ------------------------------------------------------------------
    # Class balance — ALL labels
    # ------------------------------------------------------------------
    emit(subsection("Class balance — ALL labels"))
    label_col = "label" if "label" in df.columns else None
    if label_col is None:
        for c in df.columns:
            if "class" in c.lower() or "condition" in c.lower():
                label_col = c
                break
    if label_col:
        vc = df[label_col].value_counts()
        total = len(df)
        for lbl, cnt in vc.items():
            emit(f"  {lbl:<30} {cnt:>7,}  ({cnt/total*100:.1f}%)")
    else:
        emit("  No label column found.")

    # ------------------------------------------------------------------
    # Class balance — binary subset (leakage vs normal)
    # ------------------------------------------------------------------
    emit(subsection("Class balance — BINARY subset (leakage vs normal only)"))
    if label_col:
        binary_df = df[df[label_col].isin(["leakage", "normal"])]
        emit(f"  Rows in binary subset: {len(binary_df):,}")
        for lbl in ["leakage", "normal"]:
            cnt = (binary_df[label_col] == lbl).sum()
            emit(f"  {lbl:<30} {cnt:>7,}  ({cnt/len(binary_df)*100:.1f}%)")
        imbalance = (binary_df[label_col] == "leakage").sum() / \
                    (binary_df[label_col] == "normal").sum()
        emit(f"  Imbalance ratio (leakage:normal) ≈ {imbalance:.1f}:1")

    # ------------------------------------------------------------------
    # Missing values
    # ------------------------------------------------------------------
    emit(subsection("Missing values per column"))
    missing = df.isna().sum()
    has_missing = missing[missing > 0]
    if has_missing.empty:
        emit("  No missing values found in any column.")
    else:
        for col, cnt in has_missing.items():
            emit(f"  {col:<35} {cnt:>7,}  ({cnt/len(df)*100:.2f}%)")

    # ------------------------------------------------------------------
    # Duplicate rows
    # ------------------------------------------------------------------
    emit(subsection("Duplicate rows"))
    n_dup = df.duplicated().sum()
    emit(f"  Duplicate rows: {n_dup:,}  ({n_dup/len(df)*100:.2f}%)")

    # ------------------------------------------------------------------
    # Negative values in flow columns
    # ------------------------------------------------------------------
    emit(subsection("Negative values in flow columns"))
    for col in FLOW_COLS:
        if col in df.columns:
            n_neg = (df[col] < 0).sum()
            emit(f"  {col:<20} negative rows: {n_neg:,}")
        else:
            emit(f"  {col:<20} NOT FOUND in dataset")

    # ------------------------------------------------------------------
    # flow_deficit consistency check
    # ------------------------------------------------------------------
    emit(subsection("flow_deficit consistency check (flow_deficit ≈ flow_in − flow_out)"))
    if all(c in df.columns for c in ["flow_in", "flow_out", "flow_deficit"]):
        computed = df["flow_in"] - df["flow_out"]
        diff = (computed - df["flow_deficit"]).abs()
        tol = 1e-6
        mismatches = (diff > tol).sum()
        pct_mismatch = mismatches / len(df) * 100
        pct_match    = 100 - pct_mismatch
        emit(f"  Tolerance         : {tol}")
        emit(f"  Matching rows     : {len(df)-mismatches:,}  ({pct_match:.1f}%)")
        emit(f"  Mismatching rows  : {mismatches:,}  ({pct_mismatch:.1f}%)")
        if mismatches > 0:
            emit(f"  Max absolute diff : {diff.max():.6f}")
    else:
        emit("  Cannot check — one or more flow columns missing.")

    # ------------------------------------------------------------------
    # flow_deficit vs label
    # ------------------------------------------------------------------
    emit(subsection("flow_deficit distribution by label (leakage/normal subset)"))
    if label_col and "flow_deficit" in df.columns:
        binary_df2 = df[df[label_col].isin(["leakage", "normal"])]
        for lbl in ["normal", "leakage"]:
            sub = binary_df2[binary_df2[label_col] == lbl]["flow_deficit"]
            emit(f"  {lbl}:")
            emit(f"    min={sub.min():.4f}  max={sub.max():.4f}  "
                 f"mean={sub.mean():.4f}  zero_count={(sub == 0).sum():,}")

    # ------------------------------------------------------------------
    # !! CRITICAL WARNING !!
    # ------------------------------------------------------------------
    emit(section("!! CRITICAL WARNING — DATA LEAKAGE / TRIVIAL SEPARABILITY !!"))
    emit(textwrap.dedent("""\
        flow_deficit ALONE perfectly separates leakage from normal:

          ALL normal rows  : flow_deficit == 0.0  (exactly)
          ALL leakage rows : flow_deficit  > 0.0  (exactly)

        This means ANY machine-learning model that sees flow_deficit
        (or derived features that encode the same information, such as
        difference_L = inlet_volume_L − outlet_volume_L) will achieve
        near-100% accuracy by simply learning a threshold.

        HIGH ACCURACY IN THIS DATASET DOES NOT PROVE REAL LEAK DETECTION.

        In production, flow_deficit is computed from the SAME two sensors
        (flow_in and flow_out).  The model is therefore learning a simple
        algebraic rule, not a generalizable pattern.

        Actions required before deployment:
          1. Validate the model on REAL sensor data with known sensor noise.
          2. Treat the threshold baseline as the primary benchmark.
          3. The ML model's value is in handling noisy/uncertain sensor readings,
             NOT in outperforming a perfect algebraic rule on clean data.
    """))

    # ------------------------------------------------------------------
    # Summary statistics for flow columns
    # ------------------------------------------------------------------
    emit(subsection("Descriptive statistics for flow columns"))
    flow_present = [c for c in FLOW_COLS if c in df.columns]
    if flow_present:
        emit(df[flow_present].describe().to_string())

    emit(section("END OF AUDIT REPORT"))

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    report_text = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    run_audit()
