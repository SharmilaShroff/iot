"""
train_model.py
Training and experiment-wise evaluation script for the Underground Water
Pipeline Leakage and Blockage Detection project (4-class schema).

Classes (never merged, removed, or renamed):
  0: NORMAL
  1: BLOCKAGE ONLY
  2: LEAKAGE ONLY
  3: LEAKAGE + BLOCKAGE

Workflow:
  1. Check for a 1 Hz ESP32 experimental dataset (data/esp32_experiments.csv).
     If absent, load the existing SCADA dataset
     (data/water_pipeline_condition_dataset.csv) via src/preprocessing.py and
     clearly report all missing-class / sampling-rate limitations.
  2. Split strictly BY experiment/scenario (GroupShuffleSplit) — never random
     row/window splitting.
  3. Compare Random Forest (initial model), Decision Tree, SVM, and XGBoost
     (if installed) using 5-fold GroupKFold CV on training experiments only.
  4. Select best model by CV Macro F1, check overfitting (train vs CV) and
     Leave-One-Group-Out worst-case score on training groups.
  5. Evaluate once on the held-out test scenarios across all 4 classes.
  6. Save:
       - models/pipeline_condition_model.pkl
       - models/scaler.pkl (only if the selected model requires scaling)
       - models/pipeline_condition_meta.json
       - reports/model_evaluation.txt

Run from project root or src/:
  python src/train_model.py
"""

import sys
import json
import datetime
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

warnings.filterwarnings("ignore")

# Ensure local imports work whether run from root or src/
SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import (
    CLASSES,
    CLASS_TO_ID,
    DEFAULT_WINDOW_SEC,
    FEATURE_NAMES,
    ID_TO_CLASS,
    SAMPLE_RATE_HZ,
    WARMUP_SECONDS,
    extract_windows_from_1hz_experiment,
    load_existing_scada_dataset,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR       = BASE_DIR / "data"
ESP32_DATA     = DATA_DIR / "esp32_experiments.csv"
SCADA_DATA     = DATA_DIR / "water_pipeline_condition_dataset.csv"
CALIB_DATA     = DATA_DIR / "calibration_run.csv"

MODELS_DIR     = BASE_DIR / "models"
REPORTS_DIR    = BASE_DIR / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH     = MODELS_DIR / "pipeline_condition_model.pkl"
SCALER_PATH    = MODELS_DIR / "scaler.pkl"
META_PATH      = MODELS_DIR / "pipeline_condition_meta.json"
EVAL_PATH      = REPORTS_DIR / "model_evaluation.txt"

RANDOM_STATE   = 42


# ---------------------------------------------------------------------------
# Wrapper for XGBoost when a class has 0 training samples (e.g. LEAKAGE+BLOCKAGE)
# ---------------------------------------------------------------------------
class LabelMappedXGB(BaseEstimator, ClassifierMixin):
    """Maps non-contiguous present class IDs to 0..K-1 for XGBoost and maps back."""

    def __init__(self, n_estimators=200, max_depth=6, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        from xgboost import XGBClassifier
        self._le = LabelEncoder()
        y_enc = self._le.fit_transform(y)
        self.classes_ = self._le.classes_
        # Compute inverse-frequency sample weights for imbalance handling
        counts = np.bincount(y_enc)
        weights = len(y_enc) / (len(counts) * np.maximum(counts, 1))
        sample_weight = weights[y_enc]

        self._clf = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            eval_metric="mlogloss",
        )
        self._clf.fit(X, y_enc, sample_weight=sample_weight)
        return self

    def predict(self, X):
        preds_enc = self._clf.predict(X)
        return self._le.inverse_transform(preds_enc.astype(int))

    def predict_proba(self, X):
        return self._clf.predict_proba(X)


# ---------------------------------------------------------------------------
# Calibration helper (real data only, never invented)
# ---------------------------------------------------------------------------
def get_calibration_factor():
    """
    Compute Sensor 2 correction factor (mean_F1 / mean_F2) if an actual
    no-leak, no-blockage calibration CSV exists in data/calibration_run.csv.
    Returns (factor, has_calibration_run).
    """
    if CALIB_DATA.exists():
        cdf = pd.read_csv(CALIB_DATA)
        if {"F1", "F2"}.issubset(cdf.columns):
            f1 = pd.to_numeric(cdf["F1"], errors="coerce").dropna()
            f2 = pd.to_numeric(cdf["F2"], errors="coerce").dropna()
            if len(f1) > 0 and len(f2) > 0 and f2.mean() > 0:
                return float(f1.mean() / f2.mean()), True
    return 1.0, False


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------
def load_dataset(f2_cal: float):
    """Load 1 Hz ESP32 experimental CSV if present; otherwise load existing SCADA CSV."""
    if ESP32_DATA.exists():
        raw = pd.read_csv(ESP32_DATA)
        required = {"experiment_id", "F1", "F2", "label"}
        if required.issubset(raw.columns):
            rows = []
            for exp_id, grp in raw.groupby("experiment_id", sort=False):
                lbl = str(grp["label"].iloc[0]).strip().upper()
                if lbl not in CLASS_TO_ID:
                    continue
                wins = extract_windows_from_1hz_experiment(
                    grp,
                    window_sec=DEFAULT_WINDOW_SEC,
                    warmup_sec=WARMUP_SECONDS,
                    sample_rate_hz=SAMPLE_RATE_HZ,
                    f2_calibration_factor=f2_cal,
                )
                for w in wins:
                    w["experiment_id"] = str(exp_id)
                    w["target_class"]  = lbl
                    w["target_id"]     = CLASS_TO_ID[lbl]
                    w["data_source"]   = str(grp.get("label_source", pd.Series(["esp32_1hz"])).iloc[0])
                    rows.append(w)
            feat_df = pd.DataFrame(rows)
            audit_info = {
                "source_file": str(ESP32_DATA),
                "total_raw_rows": int(len(raw)),
                "mapped_rows": int(len(feat_df)),
                "class_row_counts": {
                    cls: int((feat_df["target_class"] == cls).sum()) for cls in CLASSES
                },
                "class_experiment_counts": {
                    cls: int(feat_df.loc[feat_df["target_class"] == cls, "experiment_id"].nunique())
                    for cls in CLASSES
                },
                "is_1hz_data": True,
                "has_calibration_run": f2_cal != 1.0,
                "f2_calibration_factor": float(f2_cal),
            }
            return feat_df, audit_info

    if not SCADA_DATA.exists():
        print(f"ERROR: Neither {ESP32_DATA} nor {SCADA_DATA} was found.")
        sys.exit(1)

    return load_existing_scada_dataset(SCADA_DATA, f2_calibration_factor=f2_cal)


# ---------------------------------------------------------------------------
# Stratified-by-group split check (GroupShuffleSplit)
# ---------------------------------------------------------------------------
def split_by_experiment(feat_df: pd.DataFrame, test_size: float = 0.20):
    """
    Split strictly by experiment_id using GroupShuffleSplit so all rows/windows
    from an experiment remain on one side. Ensures every present class appears
    in both train and test if possible (by trying fixed incremental seeds).
    """
    X = feat_df[FEATURE_NAMES].to_numpy(dtype=float)
    y = feat_df["target_id"].to_numpy(dtype=int)
    groups = feat_df["experiment_id"].to_numpy()
    present_classes = set(np.unique(y))

    chosen = None
    for seed in range(RANDOM_STATE, RANDOM_STATE + 50):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr_idx, te_idx = next(gss.split(X, y, groups=groups))
        if present_classes.issubset(set(y[tr_idx])) and present_classes.issubset(set(y[te_idx])):
            chosen = (tr_idx, te_idx, seed)
            break

    if chosen is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
        tr_idx, te_idx = next(gss.split(X, y, groups=groups))
        chosen = (tr_idx, te_idx, RANDOM_STATE)

    return chosen


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------
def build_candidates():
    """Return list of (name, requires_scaler, estimator)."""
    candidates = [
        (
            "RandomForest",
            False,
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "DecisionTree",
            False,
            DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "SVM_RBF",
            True,
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(
                    kernel="rbf",
                    C=10.0,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )),
            ]),
        ),
    ]

    try:
        import xgboost  # noqa: F401
        candidates.append((
            "XGBoost",
            False,
            LabelMappedXGB(n_estimators=200, max_depth=6, random_state=RANDOM_STATE),
        ))
    except ImportError:
        pass

    return candidates


# ---------------------------------------------------------------------------
# Evaluation formatting
# ---------------------------------------------------------------------------
def evaluate_4class(y_true, y_pred):
    labels = [0, 1, 2, 3]
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    macro_prec = precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=CLASSES,
        zero_division=0,
    )
    per_class_rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "confusion_matrix": cm,
        "classification_report": report,
        "per_class_recall": {CLASSES[i]: float(per_class_rec[i]) for i in labels},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    lines = []

    def emit(msg=""):
        print(msg)
        lines.append(str(msg))

    emit("=" * 72)
    emit("  UNDERGROUND WATER PIPELINE — 4-CLASS ML TRAINING & EVALUATION")
    emit("=" * 72)

    # 1. Calibration & dataset loading
    f2_cal, has_cal = get_calibration_factor()
    feat_df, audit = load_dataset(f2_cal)

    emit("\n1. DATASET INSPECTION & LIMITATIONS")
    emit(f"  Source file            : {audit['source_file']}")
    emit(f"  1 Hz ESP32 time-series : {audit['is_1hz_data']}")
    emit(f"  Calibration run found  : {has_cal} (Sensor 2 factor = {f2_cal:.4f})")
    emit(f"  Mapped usable rows     : {audit['mapped_rows']:,}")
    if "raw_label_counts" in audit:
        emit(f"  Raw dataset labels     : {audit['raw_label_counts']}")

    emit("\n  4-Class Breakdown (no merging, removing, or renaming):")
    missing_classes = []
    for cls in CLASSES:
        rc = audit["class_row_counts"][cls]
        ec = audit["class_experiment_counts"][cls]
        emit(f"    - {cls:<20}: {rc:>6,} rows | {ec:>3} experiments/scenarios")
        if rc == 0:
            missing_classes.append(cls)

    if missing_classes or not audit["is_1hz_data"]:
        emit("\n  !! CRITICAL LIMITATION NOTICE !!")
        if missing_classes:
            emit(f"  - Missing classes with 0 samples: {missing_classes}")
        if not audit["is_1hz_data"]:
            emit("  - Existing CSV contains 30-minute SCADA averages (m3/h), NOT 1 Hz")
            emit("    ESP32 readings (L/min). Warm-up removal (10s), spike filtering, and")
            emit("    3s/5s slope/std features cannot be evaluated on true 1 Hz runs yet.")
        if audit["class_row_counts"]["BLOCKAGE ONLY"] < 100:
            emit("  - BLOCKAGE ONLY has only 45 SCADA rows (1-3 rows/scenario; flow_in")
            emit("    18.04-29.90 m3/h vs normal 40.27-718.75 m3/h), so separation in this")
            emit("    dataset reflects SCADA flow-scale differences, not true pipe blockage.")
        emit("  - Consequently, >85% accuracy across ALL FOUR classes on unseen 1 Hz")
        emit("    experiments CANNOT YET BE VERIFIED from existing data.")

    # 2. Experiment-wise split
    X = feat_df[FEATURE_NAMES].to_numpy(dtype=float)
    y = feat_df["target_id"].to_numpy(dtype=int)
    groups = feat_df["experiment_id"].to_numpy()

    tr_idx, te_idx, split_seed = split_by_experiment(feat_df, test_size=0.20)
    X_train, y_train, g_train = X[tr_idx], y[tr_idx], groups[tr_idx]
    X_test,  y_test,  g_test  = X[te_idx], y[te_idx], groups[te_idx]

    emit("\n2. EXPERIMENT-WISE SPLIT (GroupShuffleSplit)")
    emit(f"  Split seed             : {split_seed}")
    emit(f"  Train groups           : {len(np.unique(g_train))} ({len(X_train):,} rows)")
    emit(f"  Test groups (held out) : {len(np.unique(g_test))} ({len(X_test):,} rows)")
    for split_lbl, y_arr in [("Train", y_train), ("Test", y_test)]:
        counts = {CLASSES[c]: int((y_arr == c).sum()) for c in range(4)}
        emit(f"  {split_lbl:<5} class counts     : {counts}")

    # 3. Model comparison using GroupKFold CV on training groups only
    emit("\n3. EXPERIMENT-WISE CROSS-VALIDATION (5-Fold GroupKFold on train only)")
    gkf = GroupKFold(n_splits=5)
    candidates = build_candidates()
    cv_rows = []

    for name, req_scaler, est in candidates:
        fold_f1, fold_acc, fold_bal, train_f1 = [], [], [], []
        for f_tr, f_val in gkf.split(X_train, y_train, groups=g_train):
            m = clone(est)
            m.fit(X_train[f_tr], y_train[f_tr])
            yp_val = m.predict(X_train[f_val])
            yp_tr  = m.predict(X_train[f_tr])

            present_labels = sorted(np.unique(y_train).tolist())
            fold_f1.append(f1_score(y_train[f_val], yp_val, labels=present_labels, average="macro", zero_division=0))
            fold_acc.append(accuracy_score(y_train[f_val], yp_val))
            fold_bal.append(balanced_accuracy_score(y_train[f_val], yp_val))
            train_f1.append(f1_score(y_train[f_tr], yp_tr, labels=present_labels, average="macro", zero_division=0))

        row = {
            "model": name,
            "requires_scaler": req_scaler,
            "cv_macro_f1": float(np.mean(fold_f1)),
            "cv_macro_f1_std": float(np.std(fold_f1)),
            "cv_accuracy": float(np.mean(fold_acc)),
            "cv_bal_acc": float(np.mean(fold_bal)),
            "train_macro_f1": float(np.mean(train_f1)),
            "overfit_gap": float(np.mean(train_f1) - np.mean(fold_f1)),
        }
        cv_rows.append((row, est))
        emit(
            f"  {name:<14} | CV Macro F1={row['cv_macro_f1']:.4f} ± {row['cv_macro_f1_std']:.4f}"
            f" | CV Acc={row['cv_accuracy']:.4f} | Train F1={row['train_macro_f1']:.4f}"
            f" | Gap={row['overfit_gap']:+.4f}"
        )

    # Sort by highest CV Macro F1, breaking ties in favor of RandomForest (initial model) or simpler tree
    pref_order = {"RandomForest": 0, "DecisionTree": 1, "XGBoost": 2, "SVM_RBF": 3}
    cv_rows.sort(key=lambda item: (-round(item[0]["cv_macro_f1"], 6), pref_order.get(item[0]["model"], 9)))
    best_info, best_est = cv_rows[0]
    best_name = best_info["model"]
    best_needs_scaler = best_info["requires_scaler"]

    emit(f"\n  Selected model: {best_name} (CV Macro F1 = {best_info['cv_macro_f1']:.4f})")

    # 4. Leave-One-Experiment-Out check on training groups (for selected model)
    logo = LeaveOneGroupOut()
    logo_accs = []
    for l_tr, l_val in logo.split(X_train, y_train, groups=g_train):
        m_logo = clone(best_est)
        m_logo.fit(X_train[l_tr], y_train[l_tr])
        yp_logo = m_logo.predict(X_train[l_val])
        logo_accs.append(accuracy_score(y_train[l_val], yp_logo))
    emit(
        f"  Leave-One-Group-Out (on {len(logo_accs)} train scenarios): "
        f"mean acc={np.mean(logo_accs):.4f}, worst-case acc={np.min(logo_accs):.4f}"
    )

    # 5. Fit final selected model on all training experiments and evaluate on test
    final_model = clone(best_est)
    final_model.fit(X_train, y_train)
    y_pred_test = final_model.predict(X_test)
    test_metrics = evaluate_4class(y_test, y_pred_test)

    emit("\n4. HELD-OUT TEST EXPERIMENT RESULTS (ALL 4 CLASSES)")
    emit(f"  Accuracy          : {test_metrics['accuracy']:.4f}")
    emit(f"  Macro Precision   : {test_metrics['macro_precision']:.4f}")
    emit(f"  Macro Recall      : {test_metrics['macro_recall']:.4f}")
    emit(f"  Macro F1          : {test_metrics['macro_f1']:.4f}")
    emit(f"  Balanced Accuracy : {test_metrics['balanced_accuracy']:.4f}")
    emit("\n  Classification Report (4-class schema):")
    emit(test_metrics["classification_report"])
    emit("  4x4 Confusion Matrix (rows=actual, cols=predicted):")
    emit(f"  Labels: {CLASSES}")
    emit(str(test_metrics["confusion_matrix"]))

    # Honest PASS / FAIL check against Section 6 & 3 criteria
    all_4_present = len(missing_classes) == 0
    all_recalls_ok = all(v > 0.80 for v in test_metrics["per_class_recall"].values())
    verdict_ok = (
        all_4_present
        and audit["is_1hz_data"]
        and test_metrics["accuracy"] > 0.85
        and test_metrics["macro_f1"] > 0.85
        and all_recalls_ok
    )
    verdict_str = (
        "PASS"
        if verdict_ok
        else "NOT YET VERIFIED (FAILS 4-CLASS / 1 Hz DATA REQUIREMENT)"
    )
    emit(f"\n  TARGET VERIFICATION (>85% across all 4 classes): {verdict_str}")
    if not verdict_ok:
        emit("  Reason: Missing LEAKAGE + BLOCKAGE samples (0 rows) and lack of")
        emit("          1 Hz ESP32 experimental runs prevent verifying 4-class >85% accuracy.")

    # 6. Save model, optional scaler, metadata, and report
    joblib.dump(final_model, MODEL_PATH)
    emit(f"\n5. SAVED ARTIFACTS")
    emit(f"  Model saved    : {MODEL_PATH}")

    if best_needs_scaler and hasattr(final_model, "named_steps") and "scaler" in final_model.named_steps:
        joblib.dump(final_model.named_steps["scaler"], SCALER_PATH)
        emit(f"  Scaler saved   : {SCALER_PATH}")
    else:
        if SCALER_PATH.exists():
            SCALER_PATH.unlink()
        emit("  Scaler saved   : Not required for tree-based model")

    meta = {
        "model_name": best_name,
        "requires_scaler": best_needs_scaler,
        "classes": CLASSES,
        "class_to_id": CLASS_TO_ID,
        "id_to_class": {str(k): v for k, v in ID_TO_CLASS.items()},
        "features": FEATURE_NAMES,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_seconds": DEFAULT_WINDOW_SEC,
        "warmup_seconds": WARMUP_SECONDS,
        "f2_calibration_factor": f2_cal,
        "has_calibration_run": has_cal,
        "train_date": datetime.date.today().isoformat(),
        "audit": audit,
        "cv_summary": best_info,
        "logo_mean_accuracy": float(np.mean(logo_accs)),
        "logo_worst_accuracy": float(np.min(logo_accs)),
        "test_metrics": {
            "accuracy": test_metrics["accuracy"],
            "macro_precision": test_metrics["macro_precision"],
            "macro_recall": test_metrics["macro_recall"],
            "macro_f1": test_metrics["macro_f1"],
            "balanced_accuracy": test_metrics["balanced_accuracy"],
            "per_class_recall": test_metrics["per_class_recall"],
            "confusion_matrix": test_metrics["confusion_matrix"].tolist(),
        },
        "target_85_verified": verdict_ok,
        "missing_classes": missing_classes,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    emit(f"  Metadata saved : {META_PATH}")

    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    emit(f"  Report saved   : {EVAL_PATH}")


if __name__ == "__main__":
    main()
