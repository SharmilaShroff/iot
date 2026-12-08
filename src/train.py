"""
train.py
3-class ML training pipeline for IoT water pipeline leak detection.

Classes:
  0 — No Leakage        : loss_percent <  10%
  1 — Possible Leakage  : loss_percent 10 – <30%
  2 — Leakage           : loss_percent >= 30%

STEPS:
  A — Group-aware data split (by scenario_id)
  B — Baseline threshold rule (3-class)
  C — ML model comparison with GroupKFold CV
  D — Save best model + metadata + reports
  E — Reload model and test with predict.py

IMPORTANT NOTE:
  Because the 3 class labels are derived DIRECTLY from loss_percent
  thresholds, any ML model trained on these features will simply learn
  those thresholds.  The ML model and the threshold rule will perform
  identically on clean data.  The model's value comes when real sensor
  noise blurs the boundaries.  This is stated clearly in all outputs.

Run from the src/ directory or anywhere — paths are relative to this file.
"""

import sys
import json
import datetime
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.neural_network  import MLPClassifier
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics         import (
    precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix, classification_report,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR        = Path(__file__).parent.parent
FEATURES_PATH   = BASE_DIR / "data" / "features.csv"
MODELS_DIR      = BASE_DIR / "models"
REPORTS_DIR     = BASE_DIR / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH      = MODELS_DIR / "leak_detector.pkl"
META_PATH       = MODELS_DIR / "metadata.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
RESULTS_PATH    = REPORTS_DIR / "final_test_results.txt"

FEATURE_COLS    = ["inlet_volume_L", "outlet_volume_L", "difference_L", "loss_percent"]
LABEL_COL       = "label_3class"
GROUP_COL       = "scenario_id"

RANDOM_STATE    = 42
N_SPLITS        = 5

# 3-class label definitions (must match prepare.py and predict.py)
NO_LEAK_THRESHOLD       = 10.0
POSSIBLE_LEAK_THRESHOLD = 30.0
SENSOR_TOLERANCE_PCT    = 2.0
CLASS_NAMES             = {0: "No Leakage", 1: "Possible Leakage", 2: "Leakage"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def banner(text):
    bar = "=" * 70
    print(f"\n{bar}\n  {text}\n{bar}")


def threshold_classify_array(loss_pct_array):
    """Apply 3-class threshold to an array of loss_percent values."""
    pred = np.zeros(len(loss_pct_array), dtype=int)
    pred[loss_pct_array >= NO_LEAK_THRESHOLD]       = 1   # Possible Leakage
    pred[loss_pct_array >= POSSIBLE_LEAK_THRESHOLD] = 2   # Leakage
    return pred


def print_multiclass_metrics(y_true, y_pred, label=""):
    target_names = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]
    print(classification_report(
        y_true, y_pred,
        target_names=target_names,
        zero_division=0,
    ))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    print("  Confusion matrix (rows=actual, cols=predicted):")
    header = "               " + "  ".join(f"{CLASS_NAMES[i]:>18}" for i in range(3))
    print(header)
    for i in range(3):
        row = "  ".join(f"{cm[i, j]:>18}" for j in range(3))
        print(f"  {CLASS_NAMES[i]:<15} {row}")
    # macro F1 and balanced accuracy
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bac = balanced_accuracy_score(y_true, y_pred)
    print(f"\n  Macro F1        : {mf1:.4f}")
    print(f"  Balanced Acc    : {bac:.4f}")
    return mf1, bac, cm


# ===========================================================================
# STEP A — DATA SPLIT
# ===========================================================================
def step_a():
    banner("STEP A — Data split")

    if not FEATURES_PATH.exists():
        print(f"ERROR: features.csv not found at {FEATURES_PATH}")
        print("Run prepare.py first.")
        sys.exit(1)

    df = pd.read_csv(FEATURES_PATH)
    print(f"Loaded {len(df):,} rows from {FEATURES_PATH}")

    # Drop rows with no 3-class label (no-flow rows, if any leaked through)
    df = df.dropna(subset=[LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    print(f"Rows with valid 3-class label: {len(df):,}")

    # Replace NaN in loss_percent (no-flow) with 0
    df["loss_percent"] = df["loss_percent"].fillna(0.0)

    X      = df[FEATURE_COLS].values
    y      = df[LABEL_COL].values
    groups = df[GROUP_COL].values

    # Group-aware split: last 20% of shuffled scenarios → test
    rng         = np.random.default_rng(RANDOM_STATE)
    unique_scen = np.unique(groups)
    rng.shuffle(unique_scen)

    n_test     = max(1, int(len(unique_scen) * 0.20))
    test_scen  = set(unique_scen[-n_test:])
    train_scen = set(unique_scen[:-n_test])

    test_mask  = np.array([g in test_scen  for g in groups])
    train_mask = np.array([g in train_scen for g in groups])

    X_train, y_train = X[train_mask], y[train_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]
    g_train          = groups[train_mask]

    print(f"\nTrain scenarios : {len(train_scen):>4}  |  rows: {len(X_train):>7,}")
    print(f"Test  scenarios : {len(test_scen):>4}  |  rows: {len(X_test):>7,}")
    print("\n  Train class distribution:")
    for c, n in sorted(zip(*np.unique(y_train, return_counts=True))):
        print(f"    {c} ({CLASS_NAMES[c]:<18}): {n:>7,}  ({n/len(y_train)*100:.1f}%)")
    print("  Test class distribution:")
    for c, n in sorted(zip(*np.unique(y_test, return_counts=True))):
        print(f"    {c} ({CLASS_NAMES[c]:<18}): {n:>7,}  ({n/len(y_test)*100:.1f}%)")

    return df, X_train, y_train, g_train, X_test, y_test


# ===========================================================================
# STEP B — BASELINE: 3-CLASS THRESHOLD RULE
# ===========================================================================
def step_b(X_train, y_train, g_train, X_test, y_test):
    banner("STEP B — Baseline threshold rule (3-class)")

    # loss_percent is at index 3 in FEATURE_COLS
    loss_idx = FEATURE_COLS.index("loss_percent")

    print(f"  Rule:")
    print(f"    loss_percent <  {NO_LEAK_THRESHOLD:.0f}%  → No Leakage")
    print(f"    loss_percent {NO_LEAK_THRESHOLD:.0f}–<{POSSIBLE_LEAK_THRESHOLD:.0f}%  → Possible Leakage")
    print(f"    loss_percent >= {POSSIBLE_LEAK_THRESHOLD:.0f}%  → Leakage")
    print()

    # CV evaluation on training folds
    gkf = GroupKFold(n_splits=N_SPLITS)
    cv_macro_f1, cv_bac = [], []
    for tr_idx, val_idx in gkf.split(X_train, y_train, groups=g_train):
        loss_val = X_train[val_idx, loss_idx]
        yp       = threshold_classify_array(loss_val)
        yv       = y_train[val_idx]
        cv_macro_f1.append(f1_score(yv, yp, average="macro", zero_division=0))
        cv_bac.append(balanced_accuracy_score(yv, yp))

    print(f"  CV Macro F1   : {np.mean(cv_macro_f1):.4f} ± {np.std(cv_macro_f1):.4f}")
    print(f"  CV Balanced Acc: {np.mean(cv_bac):.4f} ± {np.std(cv_bac):.4f}")

    # Final test evaluation
    loss_test = X_test[:, loss_idx]
    y_pred_thr = threshold_classify_array(loss_test)
    print("\n  Final test set evaluation (threshold rule):")
    mf1, bac, cm = print_multiclass_metrics(y_test, y_pred_thr, "Threshold")

    return {"macro_f1": mf1, "balanced_accuracy": bac,
            "cv_macro_f1_mean": np.mean(cv_macro_f1)}


# ===========================================================================
# STEP C — ML MODELS
# ===========================================================================
def step_c(X_train, y_train, g_train, X_test, y_test):
    banner("STEP C — ML model comparison (GroupKFold CV, 3-class)")

    # Class weights dict for 3-class
    class_counts = {c: (y_train == c).sum() for c in [0, 1, 2]}
    total        = len(y_train)
    cw           = {c: total / (3 * class_counts[c]) for c in class_counts
                    if class_counts[c] > 0}

    models = [
        ("LogisticRegression",
         LogisticRegression(max_iter=1000, class_weight="balanced",
                            random_state=RANDOM_STATE)),
        ("DecisionTree",
         DecisionTreeClassifier(max_depth=10, class_weight="balanced",
                                random_state=RANDOM_STATE)),
        ("RandomForest",
         RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                random_state=RANDOM_STATE, n_jobs=-1)),
        ("MLP",
         MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                       random_state=RANDOM_STATE)),
    ]

    try:
        from xgboost import XGBClassifier
        models.append(
            ("XGBoost",
             XGBClassifier(n_estimators=200, random_state=RANDOM_STATE,
                           eval_metric="mlogloss", use_label_encoder=False,
                           num_class=3))
        )
        print("  XGBoost found and added to model list.")
    except ImportError:
        print("  XGBoost not installed — skipping. "
              "(pip install xgboost to include it)")

    gkf = GroupKFold(n_splits=N_SPLITS)
    results = []

    for name, clf in models:
        pipe = Pipeline([("scaler", StandardScaler()), ("model", clf)])
        cv_macro_f1, cv_bac, train_macro_f1 = [], [], []

        print(f"\n  {name} ...")
        for tr_idx, val_idx in gkf.split(X_train, y_train, groups=g_train):
            Xtr, ytr   = X_train[tr_idx], y_train[tr_idx]
            Xval, yval = X_train[val_idx], y_train[val_idx]

            pipe.fit(Xtr, ytr)
            yp_val = pipe.predict(Xval)
            yp_tr  = pipe.predict(Xtr)

            cv_macro_f1.append(f1_score(yval, yp_val, average="macro", zero_division=0))
            cv_bac.append(balanced_accuracy_score(yval, yp_val))
            train_macro_f1.append(f1_score(ytr, yp_tr, average="macro", zero_division=0))

        row = {
            "model":           name,
            "cv_macro_f1":     np.mean(cv_macro_f1),
            "cv_macro_f1_std": np.std(cv_macro_f1),
            "cv_bac":          np.mean(cv_bac),
            "cv_bac_std":      np.std(cv_bac),
            "train_macro_f1":  np.mean(train_macro_f1),
            "overfit_gap":     np.mean(train_macro_f1) - np.mean(cv_macro_f1),
        }
        results.append(row)

        print(f"    CV Macro F1  : {row['cv_macro_f1']:.4f} ± {row['cv_macro_f1_std']:.4f}")
        print(f"    CV Bal Acc   : {row['cv_bac']:.4f} ± {row['cv_bac_std']:.4f}")
        print(f"    Train Macro F1: {row['train_macro_f1']:.4f}  "
              f"(overfit gap: {row['overfit_gap']:+.4f})")

    # Sort: highest CV macro F1; ties broken by simplicity
    complexity = {"LogisticRegression": 0, "DecisionTree": 1, "MLP": 2,
                  "RandomForest": 3, "XGBoost": 4}
    results_df = pd.DataFrame(results)
    results_df["complexity"] = results_df["model"].map(lambda m: complexity.get(m, 99))
    results_df = results_df.sort_values(
        ["cv_macro_f1", "complexity"], ascending=[False, True]
    ).reset_index(drop=True)

    print("\n--- Model comparison table ---")
    display_cols = ["model", "cv_macro_f1", "cv_macro_f1_std",
                    "cv_bac", "train_macro_f1", "overfit_gap"]
    print(results_df[display_cols].to_string(index=False, float_format="{:.4f}".format))

    best_name = results_df.iloc[0]["model"]
    print(f"\nBest model by CV Macro F1: {best_name}")

    return results_df, best_name, models


# ===========================================================================
# STEP D — SAVE
# ===========================================================================
def step_d(results_df, best_name, models,
           X_train, y_train, X_test, y_test,
           threshold_metrics):
    banner("STEP D — Fit best model on all training data and evaluate on test")

    best_clf = None
    for name, clf in models:
        if name == best_name:
            best_clf = clf
            break

    if best_clf is None:
        print(f"WARNING: could not find clf for {best_name}; using DecisionTree fallback")
        best_clf = DecisionTreeClassifier(max_depth=10, class_weight="balanced",
                                           random_state=RANDOM_STATE)

    best_pipe = Pipeline([("scaler", StandardScaler()), ("model", best_clf)])
    best_pipe.fit(X_train, y_train)

    # --- Final test evaluation ---
    y_pred = best_pipe.predict(X_test)
    print(f"\nFinal test results for {best_name}:")
    mf1, bac, cm = print_multiclass_metrics(y_test, y_pred, best_name)

    # --- Performance by loss_percent band ---
    loss_idx  = FEATURE_COLS.index("loss_percent")
    loss_test = X_test[:, loss_idx]

    print("\n--- Performance by loss_percent band (test set) ---")
    bands = [
        ("No Leakage       (<10%)",   -np.inf, NO_LEAK_THRESHOLD,       0),
        ("Possible Leakage (10-30%)",  NO_LEAK_THRESHOLD, POSSIBLE_LEAK_THRESHOLD, 1),
        ("Leakage          (>=30%)",   POSSIBLE_LEAK_THRESHOLD, np.inf, 2),
    ]
    for label, lo, hi, true_class in bands:
        mask = (loss_test >= lo) & (loss_test < hi) & (y_test == true_class)
        if mask.sum() == 0:
            print(f"  {label}: no samples in test set")
            continue
        correct = (y_pred[mask] == y_test[mask]).sum()
        total   = mask.sum()
        print(f"  {label}: {correct}/{total} correct  ({correct/total:.2%})")

    # --- Save model ---
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"\nModel saved: {MODEL_PATH}")

    # --- Save metadata ---
    class_distribution = {}
    for split_name, y_arr in [("train", y_train), ("test", y_test)]:
        for c in [0, 1, 2]:
            class_distribution[f"{split_name}_{CLASS_NAMES[c].replace(' ', '_')}"] = \
                int((y_arr == c).sum())

    meta = {
        "features": FEATURE_COLS,
        "window_minutes": 30,
        "units": {
            "inlet_volume_L":  "litres per 30-min window",
            "outlet_volume_L": "litres per 30-min window",
            "difference_L":    "litres per 30-min window",
            "loss_percent":    "percent of inlet volume lost",
        },
        "label_map": {
            "0": "No Leakage",
            "1": "Possible Leakage",
            "2": "Leakage",
        },
        "classification_thresholds": {
            "No Leakage":       f"loss_percent < {NO_LEAK_THRESHOLD}%",
            "Possible Leakage": f"loss_percent {NO_LEAK_THRESHOLD}% – <{POSSIBLE_LEAK_THRESHOLD}%",
            "Leakage":          f"loss_percent >= {POSSIBLE_LEAK_THRESHOLD}%",
        },
        "sensor_tolerance_pct": SENSOR_TOLERANCE_PCT,
        "model_name":  best_name,
        "train_date":  datetime.date.today().isoformat(),
        "class_distribution": class_distribution,
        "data_warning": (
            "Labels are derived DIRECTLY from loss_percent thresholds "
            "(0-10%=No Leakage, 10-30%=Possible Leakage, 30%+=Leakage). "
            "The ML model therefore learns these thresholds and will perform "
            "identically to the threshold rule on clean data. "
            "The model's value emerges when real sensor noise blurs the boundary. "
            "VALIDATE on real sensor readings before deployment."
        ),
        "sensor_note": (
            "2-sensor setup: inlet flow meter + outlet flow meter. "
            "Readings are flow RATES in m3/h over 30-minute windows. "
            "Volume = rate * 0.5 h * 1000 L/m3."
        ),
    }

    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved: {META_PATH}")

    # --- Save comparison CSV ---
    results_df.to_csv(COMPARISON_PATH, index=False)
    print(f"Comparison CSV: {COMPARISON_PATH}")

    # --- Save final test results text ---
    lines = [
        "=" * 70,
        f"FINAL TEST RESULTS — {best_name}  (3-class)",
        "=" * 70,
        "",
        "CLASSIFICATION THRESHOLDS:",
        f"  No Leakage       : loss_percent <  {NO_LEAK_THRESHOLD:.0f}%",
        f"  Possible Leakage : loss_percent {NO_LEAK_THRESHOLD:.0f}% – <{POSSIBLE_LEAK_THRESHOLD:.0f}%",
        f"  Leakage          : loss_percent >= {POSSIBLE_LEAK_THRESHOLD:.0f}%",
        "",
        "IMPORTANT NOTE:",
        "  Labels are derived from loss_percent thresholds. The ML model learns",
        "  these thresholds and matches the rule on clean data. Validate on real",
        "  sensor readings (with noise) before deployment.",
        "",
        f"Model         : {best_name}",
        f"Train date    : {meta['train_date']}",
        f"Test Macro F1 : {mf1:.4f}",
        f"Balanced acc  : {bac:.4f}",
        "",
        "--- Threshold Baseline ---",
        f"CV Macro F1   : {threshold_metrics['cv_macro_f1_mean']:.4f}",
        f"Test Macro F1 : {threshold_metrics['macro_f1']:.4f}",
        f"Balanced Acc  : {threshold_metrics['balanced_accuracy']:.4f}",
        "",
        "Confusion matrix rows=actual, cols=predicted",
        "             No Leakage  Possible Leakage  Leakage",
    ]
    for i in range(3):
        lines.append(
            f"  {CLASS_NAMES[i]:<17}"
            + "  ".join(f"{cm[i, j]:>18}" for j in range(3))
        )

    with open(RESULTS_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"Results saved: {RESULTS_PATH}")

    return best_pipe, mf1, bac


# ===========================================================================
# STEP E — RELOAD AND TEST WITH predict.py
# ===========================================================================
def step_e():
    banner("STEP E — Reload model and run test cases via predict.py")

    src_dir = Path(__file__).parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    try:
        import predict as pred_module
        pred_module._model = None   # force fresh reload
        pred_module._meta  = None
    except ImportError as e:
        print(f"ERROR importing predict.py: {e}")
        return

    test_cases = [
        # (description, inlet_L, outlet_L, expected_result)
        ("1. Normal flow      (0% loss)",       200.0,  200.0,  "No Leakage"),
        ("2. Tiny diff        (3% loss)",        200.0,  194.0,  "No Leakage"),
        ("3. Borderline       (10% loss)",       200.0,  180.0,  "Possible Leakage"),
        ("4. Possible leak    (15% loss)",       200.0,  170.0,  "Possible Leakage"),
        ("5. Edge of boundary (29.9% loss)",     200.0,  140.2,  "Possible Leakage"),
        ("6. Leakage start    (30% loss)",       200.0,  140.0,  "Leakage"),
        ("7. Large leak       (40% loss)",       200.0,  120.0,  "Leakage"),
        ("8. No flow",                           0.0,    0.0,    "No Flow / Cannot Assess"),
        ("9. Missing inlet",                     None,   200.0,  "Invalid Input"),
        ("10. Negative inlet",                  -10.0,  200.0,  "Invalid Input"),
        ("11. Outlet > Inlet  (sensor fault)",   200.0,  250.0,  "Sensor Check Needed"),
    ]

    print("\nRELOAD TEST RESULTS:")
    all_pass = True
    for name, inlet, outlet, expected in test_cases:
        result = pred_module.predict(inlet, outlet)
        actual = result["result"]
        status = "✓" if actual == expected else "✗ UNEXPECTED"
        if actual != expected:
            all_pass = False
        print(f"\n  [{name}]")
        print(f"    inlet_L      : {inlet}")
        print(f"    outlet_L     : {outlet}")
        print(f"    loss_percent : {result['loss_percent']}")
        print(f"    result       : {actual}  {status}")
        print(f"    expected     : {expected}")
        if result.get("probability") is not None:
            print(f"    probability  : {result['probability']}")
        if result.get("note"):
            print(f"    note         : {result['note']}")

    print()
    if all_pass:
        print("  All test cases matched expected results.")
    else:
        print("  !! Some test cases did not match expected results — see above.")


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    banner("IoT Water Pipeline Leak Detection — 3-Class Training Pipeline")

    print("\n!! NOTE: 3-class labels derived from loss_percent thresholds.")
    print("   The ML model will learn these thresholds and perform identically")
    print("   to the threshold rule on clean data. This is expected and disclosed.")
    print("   Validate on real sensor data with noise before deployment.\n")

    df, X_train, y_train, g_train, X_test, y_test = step_a()

    thr_metrics = step_b(X_train, y_train, g_train, X_test, y_test)

    results_df, best_name, models = step_c(X_train, y_train, g_train, X_test, y_test)

    best_pipe, mf1, bac = step_d(
        results_df, best_name, models,
        X_train, y_train, X_test, y_test,
        thr_metrics,
    )

    step_e()

    banner("Training pipeline complete")
    print(f"  Model     : {MODEL_PATH}")
    print(f"  Metadata  : {META_PATH}")
    print(f"  Comparison: {COMPARISON_PATH}")
    print(f"  Results   : {RESULTS_PATH}")


if __name__ == "__main__":
    main()
