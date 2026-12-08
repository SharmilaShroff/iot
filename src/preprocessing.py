"""
preprocessing.py
Shared preprocessing and feature-extraction module for the Underground Water
Pipeline Leakage and Blockage Detection project.

Supports:
  1. Real-time / recorded 1 Hz ESP32 flow readings (F1, F2 in L/min):
       - Initial 10-second pump warm-up removal
       - Missing-value handling and spike/outlier clipping
       - Optional Sensor 2 calibration factor (only from real calibration data)
       - 3-second and 5-second non-overlapping window feature extraction
  2. Inspection/adaptation of the existing 30-minute SCADA CSV dataset
     (data/water_pipeline_condition_dataset.csv) when 1 Hz ESP32 files are not
     yet present, without fabricating labels or synthetic samples.

Both offline training (src/train_model.py) and live prediction (src/predict.py)
call compute_window_features() so feature definitions never drift apart.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project constants (aligned with ESP32 interval = 1000 ms -> 1 Hz)
# ---------------------------------------------------------------------------
SAMPLE_RATE_HZ     = 1
WARMUP_SECONDS     = 10
DEFAULT_WINDOW_SEC = 3
ALT_WINDOW_SEC     = 5
MIN_FLOW_LMIN      = 0.2       # Below this on both sensors -> NO FLOW pre-check
DIFF_PCT_CLIP      = (-100.0, 300.0)

# Exact 4 required pipeline condition classes (never merge, remove, or rename)
CLASSES = [
    "NORMAL",
    "BLOCKAGE ONLY",
    "LEAKAGE ONLY",
    "LEAKAGE + BLOCKAGE",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}

# Fixed feature order shared between training and live prediction
FEATURE_NAMES = [
    "f1_mean",
    "f2_mean",
    "f1_std",
    "f2_std",
    "f1_min",
    "f2_min",
    "f1_max",
    "f2_max",
    "f1_slope",
    "f2_slope",
    "flow_diff",
    "flow_diff_pct",
]


# ---------------------------------------------------------------------------
# 1 Hz signal cleaning helpers
# ---------------------------------------------------------------------------
def remove_warmup(df: pd.DataFrame,
                  warmup_seconds: int = WARMUP_SECONDS,
                  sample_rate_hz: int = SAMPLE_RATE_HZ) -> pd.DataFrame:
    """Discard the initial pump warm-up samples from a single experiment."""
    n_drop = int(warmup_seconds * sample_rate_hz)
    if len(df) <= n_drop:
        return df.iloc[0:0].copy()
    return df.iloc[n_drop:].reset_index(drop=True)


def clean_flow_series(series: pd.Series,
                      median_window: int = 3,
                      z_thresh: float = 4.0) -> pd.Series:
    """
    Handle missing values and damp isolated spikes in a 1 Hz flow series.
    - Converts non-numeric entries to NaN and clips negative readings to NaN.
    - Applies a small rolling median + MAD-based z-score spike cap.
    - Interpolates short interior gaps (limit=2) and drops remaining NaNs downstream.
    """
    s = pd.to_numeric(series, errors="coerce").copy()
    s[s < 0] = np.nan
    s = s.interpolate(method="linear", limit=2)

    if len(s.dropna()) >= 5:
        med = s.rolling(window=median_window, center=True, min_periods=1).median()
        resid = (s - med).abs()
        mad = resid.median()
        if mad > 1e-6:
            robust_z = 0.6745 * resid / mad
            spike_mask = robust_z > z_thresh
            s[spike_mask] = med[spike_mask]
    return s


def apply_calibration(f1: np.ndarray,
                      f2: np.ndarray,
                      f2_calibration_factor: float = 1.0):
    """
    Apply Sensor 2 calibration factor (mean_F1 / mean_F2 from an actual
    no-leak, no-blockage calibration experiment).
    Defaults to 1.0 when no calibration run is available.
    """
    f1_arr = np.asarray(f1, dtype=float)
    f2_arr = np.asarray(f2, dtype=float) * float(f2_calibration_factor)
    return f1_arr, f2_arr


def _linear_slope(values: np.ndarray) -> float:
    """Compute least-squares slope (L/min per sample) over a window."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(x_centered, values - values.mean()) / denom)


# ---------------------------------------------------------------------------
# Shared feature builder (used by BOTH training and live prediction)
# ---------------------------------------------------------------------------
def compute_window_features(f1_window,
                            f2_window,
                            f2_calibration_factor: float = 1.0) -> dict | None:
    """
    Compute the fixed ordered feature dictionary for one window of F1 and F2
    readings (in L/min).

    Returns None if any reading is missing/non-finite or window is empty.
    """
    f1_arr, f2_arr = apply_calibration(f1_window, f2_window, f2_calibration_factor)
    if len(f1_arr) == 0 or len(f2_arr) == 0 or len(f1_arr) != len(f2_arr):
        return None
    if not (np.all(np.isfinite(f1_arr)) and np.all(np.isfinite(f2_arr))):
        return None
    if np.any(f1_arr < 0) or np.any(f2_arr < 0):
        return None

    f1_mean = float(np.mean(f1_arr))
    f2_mean = float(np.mean(f2_arr))
    f1_std  = float(np.std(f1_arr, ddof=0))
    f2_std  = float(np.std(f2_arr, ddof=0))
    f1_min  = float(np.min(f1_arr))
    f2_min  = float(np.min(f2_arr))
    f1_max  = float(np.max(f1_arr))
    f2_max  = float(np.max(f2_arr))
    f1_slope = _linear_slope(f1_arr)
    f2_slope = _linear_slope(f2_arr)

    flow_diff = f1_mean - f2_mean
    if f1_mean > MIN_FLOW_LMIN:
        raw_pct = (flow_diff / f1_mean) * 100.0
        flow_diff_pct = float(np.clip(raw_pct, DIFF_PCT_CLIP[0], DIFF_PCT_CLIP[1]))
    else:
        flow_diff_pct = 0.0

    return {
        "f1_mean":       f1_mean,
        "f2_mean":       f2_mean,
        "f1_std":        f1_std,
        "f2_std":        f2_std,
        "f1_min":        f1_min,
        "f2_min":        f2_min,
        "f1_max":        f1_max,
        "f2_max":        f2_max,
        "f1_slope":      f1_slope,
        "f2_slope":      f2_slope,
        "flow_diff":     flow_diff,
        "flow_diff_pct": flow_diff_pct,
    }


def features_dict_to_array(feat_dict: dict) -> np.ndarray:
    """Convert a feature dict into a (1, n_features) numpy array in FEATURE_NAMES order."""
    return np.array([[feat_dict[col] for col in FEATURE_NAMES]], dtype=float)


# ---------------------------------------------------------------------------
# 1 Hz experiment windowing (for real ESP32 recordings)
# ---------------------------------------------------------------------------
def extract_windows_from_1hz_experiment(df_exp: pd.DataFrame,
                                        f1_col: str = "F1",
                                        f2_col: str = "F2",
                                        window_sec: int = DEFAULT_WINDOW_SEC,
                                        warmup_sec: int = WARMUP_SECONDS,
                                        sample_rate_hz: int = SAMPLE_RATE_HZ,
                                        f2_calibration_factor: float = 1.0) -> list[dict]:
    """
    Build non-overlapping windows strictly inside a single 1 Hz experiment.
    Removes initial warm-up, cleans spikes/missing values, skips NO FLOW windows.
    """
    df_clean = remove_warmup(df_exp, warmup_seconds=warmup_sec, sample_rate_hz=sample_rate_hz)
    if df_clean.empty:
        return []

    df_clean[f1_col] = clean_flow_series(df_clean[f1_col])
    df_clean[f2_col] = clean_flow_series(df_clean[f2_col])
    df_clean = df_clean.dropna(subset=[f1_col, f2_col]).reset_index(drop=True)

    win_len = int(window_sec * sample_rate_hz)
    windows = []
    for start in range(0, len(df_clean) - win_len + 1, win_len):
        chunk = df_clean.iloc[start:start + win_len]
        f1_vals = chunk[f1_col].to_numpy(dtype=float)
        f2_vals = chunk[f2_col].to_numpy(dtype=float)
        # Skip NO FLOW windows (handled before ML model)
        if np.mean(f1_vals) < MIN_FLOW_LMIN and np.mean(f2_vals) < MIN_FLOW_LMIN:
            continue
        feats = compute_window_features(
            f1_vals, f2_vals, f2_calibration_factor=f2_calibration_factor
        )
        if feats is not None:
            windows.append(feats)
    return windows


# ---------------------------------------------------------------------------
# Adapter for existing 30-min SCADA CSV in data/
# ---------------------------------------------------------------------------
def load_existing_scada_dataset(csv_path: Path,
                                f2_calibration_factor: float = 1.0):
    """
    Inspect and load the existing dataset (data/water_pipeline_condition_dataset.csv),
    mapping only the classes that genuinely exist in the file:
      'normal'   -> 'NORMAL'
      'blockage' -> 'BLOCKAGE ONLY'
      'leakage'  -> 'LEAKAGE ONLY'
    ('LEAKAGE + BLOCKAGE' has 0 samples in the file; 'damage' and
     'atmospheric_corrosion' are excluded without relabelling.)

    Converts flow_in and flow_out from m3/h to L/min (* 1000 / 60).
    Note: These rows are 30-minute averages, NOT 1 Hz ESP32 time-series;
    each row is formatted into FEATURE_NAMES via compute_window_features()
    with single-point windows (std=0, slope=0) so the schema stays unified.
    """
    df = pd.read_csv(csv_path)
    label_mapping = {
        "normal":   "NORMAL",
        "blockage": "BLOCKAGE ONLY",
        "leakage":  "LEAKAGE ONLY",
    }

    raw_counts = df["label"].value_counts().to_dict()
    df_sub = df[df["label"].isin(label_mapping.keys())].copy()
    df_sub["target_class"] = df_sub["label"].map(label_mapping)
    df_sub["target_id"]    = df_sub["target_class"].map(CLASS_TO_ID)

    # Drop missing or negative flows
    df_sub = df_sub.dropna(subset=["flow_in", "flow_out"]).copy()
    df_sub = df_sub[(df_sub["flow_in"] >= 0) & (df_sub["flow_out"] >= 0)].copy()

    # Convert m3/h -> L/min
    df_sub["F1_Lmin"] = df_sub["flow_in"]  * (1000.0 / 60.0)
    df_sub["F2_Lmin"] = df_sub["flow_out"] * (1000.0 / 60.0)

    # Filter out NO FLOW rows
    no_flow_mask = (df_sub["F1_Lmin"] < MIN_FLOW_LMIN) & (df_sub["F2_Lmin"] < MIN_FLOW_LMIN)
    df_sub = df_sub[~no_flow_mask].reset_index(drop=True)

    rows = []
    for idx, r in df_sub.iterrows():
        feats = compute_window_features(
            [r["F1_Lmin"]], [r["F2_Lmin"]],
            f2_calibration_factor=f2_calibration_factor,
        )
        if feats is None:
            continue
        feats["experiment_id"] = str(r["scenario_id"])
        feats["target_class"]  = r["target_class"]
        feats["target_id"]     = int(r["target_id"])
        feats["data_source"]   = str(r.get("data_source", "unknown"))
        rows.append(feats)

    feat_df = pd.DataFrame(rows)
    audit_info = {
        "source_file": str(csv_path),
        "total_raw_rows": int(len(df)),
        "raw_label_counts": {str(k): int(v) for k, v in raw_counts.items()},
        "mapped_rows": int(len(feat_df)),
        "class_row_counts": {
            cls: int((feat_df["target_class"] == cls).sum()) for cls in CLASSES
        },
        "class_experiment_counts": {
            cls: int(feat_df.loc[feat_df["target_class"] == cls, "experiment_id"].nunique())
            for cls in CLASSES
        },
        "is_1hz_data": False,
        "has_calibration_run": False,
        "f2_calibration_factor": float(f2_calibration_factor),
    }
    return feat_df, audit_info
