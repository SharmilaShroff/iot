"""
predict.py
Prediction module for the Underground Water Pipeline Leakage and Blockage
Detection project (plus backward-compatible 30-min volume helper).

Primary 4-class ESP32 live / window prediction interface:
  - Uses models/pipeline_condition_model.pkl (and models/scaler.pkl if present)
  - Uses shared feature extraction from src/preprocessing.py
  - Accepts F1 (inlet L/min) and F2 (outlet L/min) at 1 Hz
  - Supports 3-second (default) or 5-second window buffering without retraining
  - Returns one of the 4 required classes:
      NORMAL | BLOCKAGE ONLY | LEAKAGE ONLY | LEAKAGE + BLOCKAGE
    (or pre-check status: NO FLOW / INVALID INPUT)
  - Ready for ESP32 serial communication (115200 baud)
"""

from collections import deque
import datetime
import json
import math
from pathlib import Path
import re
import sys

import joblib
import numpy as np

SRC_DIR  = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import (
    CLASSES,
    DEFAULT_WINDOW_SEC,
    MIN_FLOW_LMIN,
    SAMPLE_RATE_HZ,
    compute_window_features,
    features_dict_to_array,
)

# ---------------------------------------------------------------------------
# Paths — 4-class pipeline condition model
# ---------------------------------------------------------------------------
PIPELINE_MODEL_PATH   = BASE_DIR / "models" / "pipeline_condition_model.pkl"
SCALER_PATH           = BASE_DIR / "models" / "scaler.pkl"
PIPELINE_META_PATH    = BASE_DIR / "models" / "pipeline_condition_meta.json"
RIG_CALIBRATION_PATH  = BASE_DIR / "models" / "rig_calibration.json"

# Bench ESP32 flow threshold below which 30-min municipal SCADA trees do not apply
SCADA_MIN_FLOW_LMIN    = 200.0
BENCH_SMOOTH_SAMPLES   = 6
BENCH_BASELINE_SAMPLES = 20
BENCH_SPIKE_CAP_LMIN   = 250.0
BENCH_CHOKED_F1_LMIN   = 14.0
BENCH_CHOKED_F2_LMIN   = 18.0

# ---------------------------------------------------------------------------
# Paths — legacy 30-min volume model (preserved for backward compatibility)
# ---------------------------------------------------------------------------
MODEL_PATH = BASE_DIR / "models" / "leak_detector.pkl"
META_PATH  = BASE_DIR / "models" / "metadata.json"
SENSOR_TOLERANCE_PCT = 2.0

_legacy_model = None
_legacy_meta  = None


def _is_valid_number(v) -> bool:
    if v is None or isinstance(v, bool):
        return False
    try:
        f = float(v)
        return math.isfinite(f)
    except (TypeError, ValueError):
        return False


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_rig_calibration(cal_path: Path = RIG_CALIBRATION_PATH) -> dict | None:
    """Load saved normal baseline flow and Sensor 2 factor if available."""
    if not cal_path.exists():
        return None
    try:
        with open(cal_path, encoding="utf-8") as f:
            data = json.load(f)
        if _is_valid_number(data.get("baseline_f1_lmin")) and _is_valid_number(data.get("f2_calibration_factor")):
            return data
    except Exception:
        return None
    return None


def calibrate_and_save_rig(
    f1_samples,
    f2_samples,
    cal_path: Path = RIG_CALIBRATION_PATH,
) -> dict:
    """
    Calibrate normal running baseline from steady active (F1, F2) samples
    and persist to models/rig_calibration.json.
    """
    pairs = [
        (float(a), float(b))
        for a, b in zip(f1_samples, f2_samples)
        if _is_valid_number(a) and _is_valid_number(b) and float(a) >= 5.0 and float(b) >= 5.0
    ]
    if len(pairs) < 3:
        raise ValueError("Need at least 3 active motor-ON readings (>= 5 L/min) to calibrate.")

    f1_arr = np.array([p[0] for p in pairs], dtype=float)
    f2_arr = np.array([p[1] for p in pairs], dtype=float)
    base_f1 = float(np.median(f1_arr))
    base_f2 = float(np.median(f2_arr))
    # Bound correction factor conservatively so non-linear zero-offsets don't invert at higher RPM
    raw_ratio = base_f1 / max(base_f2, 1e-6)
    f2_cal = float(np.clip(raw_ratio, 0.85, 1.25))

    cal_data = {
        "baseline_f1_lmin": round(base_f1, 4),
        "baseline_f2_lmin": round(base_f2, 4),
        "f2_calibration_factor": round(f2_cal, 4),
        "sample_count": len(pairs),
        "calibrated_at": _now_iso(),
    }
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(cal_data, f, indent=2)
    return cal_data


# ---------------------------------------------------------------------------
# 4-Class ESP32 Live & Window Predictor (Section 7 & 9)
# ---------------------------------------------------------------------------
class PipelineConditionPredictor:
    """
    Reusable predictor that loads the saved ML model once and predicts pipeline
    condition from 1 Hz ESP32 flow readings (F1, F2 in L/min).
    """

    def __init__(self,
                 model_path: Path = PIPELINE_MODEL_PATH,
                 scaler_path: Path = SCALER_PATH,
                 meta_path: Path = PIPELINE_META_PATH,
                 window_seconds: int = DEFAULT_WINDOW_SEC,
                 sample_rate_hz: int = SAMPLE_RATE_HZ,
                 warmup_seconds: int = 0):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run src/train_model.py first."
            )

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path) if scaler_path.exists() else None
        self.meta = {}
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                self.meta = json.load(f)

        self.window_seconds = int(window_seconds)
        self.sample_rate_hz = int(sample_rate_hz)
        self.window_size = max(1, self.window_seconds * self.sample_rate_hz)
        self.warmup_samples = max(0, int(warmup_seconds * self.sample_rate_hz))
        self.cal_path = Path(meta_path).parent / "rig_calibration.json"
        self.rig_calibration = load_rig_calibration(self.cal_path)
        self.f2_calibration_factor = float(self.meta.get("f2_calibration_factor", 1.0))

        self._sample_counter = 0
        self._f1_buf = deque(maxlen=self.window_size)
        self._f2_buf = deque(maxlen=self.window_size)
        self._active_f1 = deque(maxlen=BENCH_SMOOTH_SAMPLES)
        self._active_f2 = deque(maxlen=BENCH_SMOOTH_SAMPLES)
        self._init_f1: list[float] = []
        self._init_f2: list[float] = []
        self._base_f1: float | None = None
        self._base_f2: float | None = None
        self._no_flow_streak = 0
        self._f1_zero_streak = 0
        self._prev_state = "NORMAL"

    def reload_calibration(self):
        self.rig_calibration = load_rig_calibration(self.cal_path)

    def reset_buffer(self):
        self._sample_counter = 0
        self._f1_buf.clear()
        self._f2_buf.clear()
        self._active_f1.clear()
        self._active_f2.clear()
        self._init_f1.clear()
        self._init_f2.clear()
        self._base_f1 = None
        self._base_f2 = None
        self._no_flow_streak = 0
        self._f1_zero_streak = 0
        self._prev_state = "NORMAL"

    def _use_bench_mode(self, f1_arr: np.ndarray, f2_arr: np.ndarray, force_bench: bool = False) -> bool:
        if force_bench:
            return True
        is_1hz_ml = bool(self.meta.get("audit", {}).get("is_1hz_data", False))
        if is_1hz_ml:
            return False
        return max(float(np.mean(f1_arr)), float(np.mean(f2_arr))) < SCADA_MIN_FLOW_LMIN

    @staticmethod
    def _bench_probabilities(cond: str, loss_s: float, flow_ratio: float) -> tuple[float, dict]:
        """Compute normalized confidence & class probabilities aligned with hydraulic severity."""
        leak_sig = float(np.clip((loss_s - 5.0) / 35.0, 0.02, 0.96))
        block_sig = float(np.clip((0.82 - flow_ratio) / 0.45, 0.02, 0.96))
        raw = {
            "NORMAL": (1.0 - leak_sig) * (1.0 - block_sig),
            "BLOCKAGE ONLY": (1.0 - leak_sig) * block_sig,
            "LEAKAGE ONLY": leak_sig * (1.0 - block_sig),
            "LEAKAGE + BLOCKAGE": leak_sig * block_sig,
        }
        if cond in raw and raw[cond] <= max(v for k, v in raw.items() if k != cond):
            raw[cond] = max(raw.values()) + 0.25
        total = sum(raw.values()) or 1.0
        probs = {c: round(float(raw[c] / total), 4) for c in CLASSES}
        return (probs[cond] if cond in probs else 0.75), probs

    def _predict_bench_step(
        self,
        g1: np.ndarray,
        g2: np.ndarray,
        bench_state: dict,
        ts: str,
    ) -> dict:
        """
        Predict 1 window for the 1 Hz ESP32 bench rig:
          - Collects baseline (base_f1, base_f2) from initial 20 active non-leaking seconds
          - Smooths over 6 active samples (filtering >250 L/min air/electrical glitches)
          - When F1 and F2 are close (loss < 18%), compares against 20s baseline to detect BLOCKAGE
          - When F1 >> F2, detects LEAKAGE (with hysteresis so post-leak recovery doesn't bounce)
        """
        active_f1: list[float] = bench_state["active_f1"]
        active_f2: list[float] = bench_state["active_f2"]
        init_f1: list[float] = bench_state["init_f1"]
        init_f2: list[float] = bench_state["init_f2"]
        base_f1: float | None = bench_state.get("base_f1")
        base_f2: float | None = bench_state.get("base_f2")
        prev_state: str = bench_state.get("prev_state", "NORMAL")

        m1_raw = float(np.mean(g1))
        m2_raw = float(np.mean(g2))

        # True NO FLOW: both sensors have <3 L/min average (<1 pulse over 3s)
        if m1_raw < MIN_FLOW_LMIN and m2_raw < 3.0:
            bench_state["no_flow_streak"] = bench_state.get("no_flow_streak", 0) + 1
            bench_state["f1_zero_streak"] = 0
            active_f1.clear()
            active_f2.clear()
            # Reset 20s baseline only after sustained >=12s pump-off
            if bench_state["no_flow_streak"] >= 4:
                init_f1.clear()
                init_f2.clear()
                bench_state["base_f1"] = None
                bench_state["base_f2"] = None
            bench_state["prev_state"] = "NO FLOW"
            return {
                "condition": "NO FLOW",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {
                    "F1_Lmin": round(float(g1[-1]), 2),
                    "F2_Lmin": round(float(g2[-1]), 2),
                    "f1_mean": round(m1_raw, 2),
                    "f2_mean": round(m2_raw, 2),
                    "flow_diff_Lmin": round(m1_raw - m2_raw, 2),
                    "flow_diff_pct": None,
                    "baseline_f1": round(bench_state["base_f1"], 2) if bench_state["base_f1"] else None,
                    "baseline_f2": round(bench_state["base_f2"], 2) if bench_state["base_f2"] else None,
                    "baseline_samples": len(init_f1),
                    "baseline_target": BENCH_BASELINE_SAMPLES,
                    "baseline_locked": bench_state["base_f1"] is not None,
                },
                "timestamp": ts,
                "ready": True,
                "note": f"Pump off / idle flow (F1={m1_raw:.1f}, F2={m2_raw:.1f} L/min).",
            }

        bench_state["no_flow_streak"] = 0

        # Filter out impossible single-second bench spikes (>250 L/min) per-channel
        clean_pairs = [
            (min(float(a), BENCH_SPIKE_CAP_LMIN), min(float(b), BENCH_SPIKE_CAP_LMIN))
            for a, b in zip(g1, g2)
            if float(a) <= BENCH_SPIKE_CAP_LMIN and float(b) <= BENCH_SPIKE_CAP_LMIN
        ]
        if not clean_pairs:
            clean_pairs = [
                (min(float(g1[-1]), BENCH_SPIKE_CAP_LMIN), min(float(g2[-1]), BENCH_SPIKE_CAP_LMIN))
            ]

        cg1 = [p[0] for p in clean_pairs]
        cg2 = [p[1] for p in clean_pairs]
        m1_3 = float(np.mean(cg1))
        m2_3 = float(np.mean(cg2))

        active_f1.extend(cg1)
        active_f2.extend(cg2)
        if len(active_f1) > BENCH_SMOOTH_SAMPLES:
            del active_f1[:-BENCH_SMOOTH_SAMPLES]
            del active_f2[:-BENCH_SMOOTH_SAMPLES]

        f1_s = float(np.mean(active_f1))
        f2_s = float(np.mean(active_f2))

        # Guard if Inlet F1 is dead/disconnected (0 or near-0 blips) while Outlet F2 actively flows
        if f2_s >= 30.0 and f1_s < 0.25 * f2_s and m1_raw < 10.0:
            bench_state["f1_zero_streak"] = bench_state.get("f1_zero_streak", 0) + 1
            is_sensor_fault = bench_state["f1_zero_streak"] >= 2
            cond = "SENSOR CHECK" if is_sensor_fault else "NORMAL"
            bench_state["prev_state"] = cond
            return {
                "condition": cond,
                "confidence": 0.9 if is_sensor_fault else 0.7,
                "probabilities": {
                    "NORMAL": 0.1 if is_sensor_fault else 0.7,
                    "BLOCKAGE ONLY": 0.1,
                    "LEAKAGE ONLY": 0.05,
                    "LEAKAGE + BLOCKAGE": 0.05,
                },
                "readings": {
                    "F1_Lmin": round(float(g1[-1]), 2),
                    "F2_Lmin": round(float(g2[-1]), 2),
                    "f1_mean": round(f1_s, 2),
                    "f2_mean": round(f2_s, 2),
                    "flow_diff_Lmin": round(f1_s - f2_s, 2),
                    "flow_diff_pct": 0.0,
                    "baseline_f1": round(base_f1, 2) if base_f1 else None,
                    "baseline_f2": round(base_f2, 2) if base_f2 else None,
                    "baseline_samples": len(init_f1),
                    "baseline_target": BENCH_BASELINE_SAMPLES,
                    "baseline_locked": base_f1 is not None,
                },
                "timestamp": ts,
                "ready": True,
                "note": (
                    "Check Inlet Sensor F1 (GPIO 27): F1 near 0 while Outlet F2 actively flowing."
                    if is_sensor_fault
                    else "Inlet sensor priming while outlet flowing."
                ),
            }

        bench_state["f1_zero_streak"] = 0

        # Initial 20-second baseline lock from steady, non-leaking, both-sensors-healthy flow
        if base_f1 is None or base_f2 is None:
            for a, b in clean_pairs:
                if a >= 15.0 and b >= 15.0 and b <= 2.5 * a and ((a - b) / max(a, 1e-6)) < 0.25:
                    init_f1.append(a)
                    init_f2.append(b)
            if len(init_f1) >= BENCH_BASELINE_SAMPLES:
                base_f1 = float(np.mean(init_f1[:BENCH_BASELINE_SAMPLES]))
                base_f2 = float(np.mean(init_f2[:BENCH_BASELINE_SAMPLES]))
                bench_state["base_f1"] = base_f1
                bench_state["base_f2"] = base_f2

        # Never shrink F2 below F1 when F2 >= F1 at baseline; only lift if F2 normally under-reads F1
        f2_scale = (
            float(np.clip(base_f1 / max(base_f2, 1e-6), 1.0, 1.28))
            if (base_f1 and base_f2 and base_f2 < base_f1)
            else 1.0
        )
        f2_cal = f2_s * f2_scale
        f2_3_cal = m2_3 * f2_scale

        loss_s = ((f1_s - f2_cal) / f1_s * 100.0) if f1_s > MIN_FLOW_LMIN else 0.0
        loss_3 = ((m1_3 - f2_3_cal) / m1_3 * 100.0) if m1_3 > MIN_FLOW_LMIN else 0.0

        # Leakage hysteresis (inlet notably > outlet)
        leak_enter = (loss_s >= 18.0 and (f1_s - f2_cal) >= 6.0) or (
            loss_3 >= 35.0 and (m1_3 - f2_3_cal) >= 12.0
        )
        leak_recovered = (loss_3 < 12.0 and f2_3_cal >= 0.75 * m1_3)
        leak_stay = ((loss_s >= 12.0 and loss_3 >= 14.0) or (loss_3 >= 25.0)) and not leak_recovered
        is_leak = leak_stay if "LEAKAGE" in prev_state else leak_enter

        # Blockage comparison against initial 20s baseline when F1 and F2 are closely matched / diff <= 0
        if base_f1 is not None and base_f2 is not None:
            base_tot = base_f1 + base_f2
            ratio_f1 = f1_s / max(base_f1, 1.0)
            ratio_f2 = f2_s / max(base_f2, 1.0)
            ratio_tot = (f1_s + f2_s) / max(base_tot, 1.0)
            ratio_3 = (m1_3 + m2_3) / max(base_tot, 1.0)
            ratio_s = min(ratio_f1, ratio_tot)

            # Sensors close (difference small, zero, or negative)
            sensors_close = (not is_leak) and (
                abs(f1_s - f2_cal) <= max(14.0, 0.25 * max(f1_s, f2_cal))
                or f2_cal >= 0.80 * f1_s
            )
            block_enter = (
                (sensors_close and (ratio_tot < 0.76 or (ratio_f1 < 0.76 and ratio_f2 < 0.80) or ratio_f2 < 0.70))
                or (is_leak and (ratio_f1 < 0.65 or (m1_3 / max(base_f1, 1.0)) < 0.55))
                or (sensors_close and ratio_3 < 0.68)
                or (f1_s < BENCH_CHOKED_F1_LMIN and f2_s < BENCH_CHOKED_F2_LMIN)
            )
            block_recovered = (ratio_3 >= 0.82 and m1_3 >= 0.78 * base_f1)
            block_stay = (
                (ratio_tot < 0.83 or (ratio_f1 < 0.80 and ratio_f2 < 0.85))
                and not block_recovered
            )
        else:
            ratio_s = 1.0
            block_enter = f1_s < BENCH_CHOKED_F1_LMIN and f2_s < BENCH_CHOKED_F2_LMIN
            block_recovered = m1_3 >= 22.0 and f2_3_cal >= 22.0
            block_stay = (f1_s < 18.0 and f2_s < 22.0) and not block_recovered

        is_block = block_stay if "BLOCKAGE" in prev_state else block_enter

        if is_leak and is_block:
            cond = "LEAKAGE + BLOCKAGE"
        elif is_leak:
            cond = "LEAKAGE ONLY"
        elif is_block:
            cond = "BLOCKAGE ONLY"
        else:
            cond = "NORMAL"

        bench_state["prev_state"] = cond
        conf, probs = self._bench_probabilities(cond, loss_s, ratio_s)
        base_note = (
            f"20s baseline F1={base_f1:.1f}, F2={base_f2:.1f} L/min"
            if (base_f1 and base_f2)
            else f"learning 20s baseline ({len(init_f1)}/{BENCH_BASELINE_SAMPLES}s)"
        )
        return {
            "condition": cond,
            "confidence": conf,
            "probabilities": probs,
            "readings": {
                "F1_Lmin": round(float(g1[-1]), 2),
                "F2_Lmin": round(float(g2[-1]), 2),
                "f1_mean": round(f1_s, 2),
                "f2_mean": round(f2_s, 2),
                "flow_diff_Lmin": round(f1_s - f2_cal, 2),
                "flow_diff_pct": round(loss_s, 2),
                "baseline_f1": round(base_f1, 2) if base_f1 else None,
                "baseline_f2": round(base_f2, 2) if base_f2 else None,
                "baseline_samples": min(len(init_f1), BENCH_BASELINE_SAMPLES),
                "baseline_target": BENCH_BASELINE_SAMPLES,
                "baseline_locked": base_f1 is not None,
            },
            "timestamp": ts,
            "ready": True,
            "note": f"1 Hz ESP32 rig predictor ({base_note}).",
        }

    def predict_batch_groups(
        self,
        f1_all: list[float],
        f2_all: list[float],
        start_group: int,
        end_group: int,
        group_size: int = 3,
        force_bench: bool = False,
    ) -> list[dict]:
        """
        Deterministically evaluate windows [0 .. end_group) so each requested group
        uses the session's initial 20s active baseline, 6-sample smoothing, and hysteresis.
        """
        results = []
        bench_state = {
            "active_f1": [],
            "active_f2": [],
            "init_f1": [],
            "init_f2": [],
            "base_f1": None,
            "base_f2": None,
            "no_flow_streak": 0,
            "f1_zero_streak": 0,
            "prev_state": "NORMAL",
        }

        for g_idx in range(end_group):
            r0 = g_idx * group_size
            r1 = r0 + group_size
            g1 = np.asarray(f1_all[r0:r1], dtype=float)
            g2 = np.asarray(f2_all[r0:r1], dtype=float)

            if self._use_bench_mode(g1, g2, force_bench=force_bench):
                res = self._predict_bench_step(g1, g2, bench_state, ts=_now_iso())
            else:
                res = self.predict_window(g1, g2)
                bench_state["prev_state"] = res["condition"]

            if g_idx >= start_group:
                results.append(res)
        return results

    def push_reading(self, f1_lmin, f2_lmin, timestamp: str | None = None) -> dict:
        """
        Accept one 1 Hz reading (F1, F2 in L/min).
        Returns either a buffering/warm-up/pre-check dict or a full ML prediction
        once the 3-second (or configured) window has enough samples.
        """
        ts = timestamp or _now_iso()

        if not (_is_valid_number(f1_lmin) and _is_valid_number(f2_lmin)):
            return {
                "condition": "INVALID INPUT",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {"F1_Lmin": f1_lmin, "F2_Lmin": f2_lmin},
                "timestamp": ts,
                "ready": False,
                "note": "Missing, NaN, infinite, or non-numeric F1/F2 reading.",
            }

        f1 = float(f1_lmin)
        f2 = float(f2_lmin)
        if f1 < 0.0 or f2 < 0.0:
            return {
                "condition": "INVALID INPUT",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {"F1_Lmin": f1, "F2_Lmin": f2},
                "timestamp": ts,
                "ready": False,
                "note": "Negative flow rate is physically impossible.",
            }

        self._sample_counter += 1
        if self._sample_counter <= self.warmup_samples:
            return {
                "condition": "WARMUP",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {"F1_Lmin": f1, "F2_Lmin": f2},
                "timestamp": ts,
                "ready": False,
                "note": f"Discarding pump warm-up ({self._sample_counter}/{self.warmup_samples}s).",
            }

        self._f1_buf.append(f1)
        self._f2_buf.append(f2)

        if len(self._f1_buf) < self.window_size:
            return {
                "condition": "BUFFERING",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {"F1_Lmin": f1, "F2_Lmin": f2},
                "timestamp": ts,
                "ready": False,
                "note": f"Collecting {self.window_seconds}s window ({len(self._f1_buf)}/{self.window_size}).",
            }

        res = self.predict_window(
            list(self._f1_buf), list(self._f2_buf), timestamp=ts, use_stream_state=True
        )
        # Non-overlapping window step: clear buffer after predicting a full window
        self._f1_buf.clear()
        self._f2_buf.clear()
        return res

    def predict_window(
        self,
        f1_series,
        f2_series,
        timestamp: str | None = None,
        use_stream_state: bool = False,
    ) -> dict:
        """Predict pipeline condition directly from a window (list/array) of F1 and F2."""
        ts = timestamp or _now_iso()

        if len(f1_series) == 0 or len(f1_series) != len(f2_series):
            return {
                "condition": "INVALID INPUT",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {"F1_Lmin": None, "F2_Lmin": None},
                "timestamp": ts,
                "ready": False,
                "note": "F1 and F2 sequences must be non-empty and equal length.",
            }

        if not (all(_is_valid_number(v) for v in f1_series) and all(_is_valid_number(v) for v in f2_series)):
            return {
                "condition": "INVALID INPUT",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {"F1_Lmin": None, "F2_Lmin": None},
                "timestamp": ts,
                "ready": False,
                "note": "Window contains missing or invalid sensor values.",
            }

        f1_arr = np.asarray(f1_series, dtype=float)
        f2_arr = np.asarray(f2_series, dtype=float)
        if np.any(f1_arr < 0) or np.any(f2_arr < 0):
            return {
                "condition": "INVALID INPUT",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {"F1_Lmin": float(f1_arr[-1]), "F2_Lmin": float(f2_arr[-1])},
                "timestamp": ts,
                "ready": False,
                "note": "Negative flow rate in window.",
            }

        # Pre-check: NO FLOW handled before the ML model
        if float(np.mean(f1_arr)) < MIN_FLOW_LMIN and float(np.mean(f2_arr)) < MIN_FLOW_LMIN:
            return {
                "condition": "NO FLOW",
                "confidence": None,
                "probabilities": {c: None for c in CLASSES},
                "readings": {
                    "F1_Lmin": round(float(f1_arr[-1]), 4),
                    "F2_Lmin": round(float(f2_arr[-1]), 4),
                    "f1_mean": round(float(np.mean(f1_arr)), 4),
                    "f2_mean": round(float(np.mean(f2_arr)), 4),
                    "flow_diff_Lmin": round(float(np.mean(f1_arr) - np.mean(f2_arr)), 4),
                    "flow_diff_pct": None,
                },
                "timestamp": ts,
                "ready": True,
                "note": f"Both F1 and F2 below {MIN_FLOW_LMIN} L/min; NO FLOW handled before ML.",
            }

        if self._use_bench_mode(f1_arr, f2_arr):
            if use_stream_state:
                bench_state = {
                    "active_f1": list(self._active_f1),
                    "active_f2": list(self._active_f2),
                    "init_f1": self._init_f1,
                    "init_f2": self._init_f2,
                    "base_f1": self._base_f1,
                    "base_f2": self._base_f2,
                    "no_flow_streak": self._no_flow_streak,
                    "f1_zero_streak": self._f1_zero_streak,
                    "prev_state": self._prev_state,
                }
                res = self._predict_bench_step(f1_arr, f2_arr, bench_state, ts=ts)
                self._active_f1 = deque(bench_state["active_f1"], maxlen=BENCH_SMOOTH_SAMPLES)
                self._active_f2 = deque(bench_state["active_f2"], maxlen=BENCH_SMOOTH_SAMPLES)
                self._base_f1 = bench_state["base_f1"]
                self._base_f2 = bench_state["base_f2"]
                self._no_flow_streak = bench_state["no_flow_streak"]
                self._f1_zero_streak = bench_state["f1_zero_streak"]
                self._prev_state = bench_state["prev_state"]
                return res
            fresh_state = {
                "active_f1": [],
                "active_f2": [],
                "init_f1": [],
                "init_f2": [],
                "base_f1": None,
                "base_f2": None,
                "no_flow_streak": 0,
                "f1_zero_streak": 0,
                "prev_state": "NORMAL",
            }
            return self._predict_bench_step(f1_arr, f2_arr, fresh_state, ts=ts)

        feats = compute_window_features(
            f1_arr, f2_arr, f2_calibration_factor=self.f2_calibration_factor
        )
        X = features_dict_to_array(feats)

        # Apply separate scaler only if saved separately and model is not already a Pipeline
        if self.scaler is not None and not hasattr(self.model, "named_steps"):
            X_in = self.scaler.transform(X)
        else:
            X_in = X

        pred_id = int(self.model.predict(X_in)[0])
        pred_label = CLASSES[pred_id]

        probs_dict = {c: 0.0 for c in CLASSES}
        confidence = None
        if hasattr(self.model, "predict_proba"):
            raw_probs = self.model.predict_proba(X_in)[0]
            model_classes = list(getattr(self.model, "classes_", []))
            for idx, cls_id in enumerate(model_classes):
                if 0 <= int(cls_id) < len(CLASSES):
                    probs_dict[CLASSES[int(cls_id)]] = round(float(raw_probs[idx]), 4)
            confidence = probs_dict.get(pred_label, round(float(np.max(raw_probs)), 4))

        missing_cls = self.meta.get("missing_classes", [])
        note = "Prediction from saved ML model."
        if missing_cls:
            note += f" Note: trained without samples for {missing_cls}."

        return {
            "condition": pred_label,
            "confidence": confidence,
            "probabilities": probs_dict,
            "readings": {
                "F1_Lmin": round(float(f1_arr[-1]), 4),
                "F2_Lmin": round(float(f2_arr[-1]), 4),
                "f1_mean": round(feats["f1_mean"], 4),
                "f2_mean": round(feats["f2_mean"], 4),
                "flow_diff_Lmin": round(feats["flow_diff"], 4),
                "flow_diff_pct": round(feats["flow_diff_pct"], 4),
            },
            "timestamp": ts,
            "ready": True,
            "note": note,
        }


def predict_condition(f1_lmin, f2_lmin, predictor: PipelineConditionPredictor | None = None) -> dict:
    """
    Convenience single-step prediction from one (F1, F2) pair in L/min.
    For multi-second 1 Hz streams, prefer instantiating PipelineConditionPredictor
    and calling push_reading(f1, f2) each second.
    """
    pred = predictor or PipelineConditionPredictor(window_seconds=1)
    return pred.predict_window([f1_lmin], [f2_lmin])


def stream_from_serial(port: str, baudrate: int = 115200, window_seconds: int = 3):
    """
    Ready-to-use ESP32 serial reader compatible with the user's Arduino sketch.
    Parses either:
      - 'Inlet Flow Rate: X L/min' / 'Outlet Flow Rate: Y L/min'
      - or 'F1,F2' comma-separated lines
    Requires `pyserial` (`pip install pyserial`) when connected to hardware.
    """
    import serial  # optional runtime dependency for hardware connection

    predictor = PipelineConditionPredictor(
        window_seconds=window_seconds,
        sample_rate_hz=SAMPLE_RATE_HZ,
        warmup_seconds=10,
    )
    inlet_re  = re.compile(r"Inlet Flow Rate:\s*([0-9.\-]+)")
    outlet_re = re.compile(r"Outlet Flow Rate:\s*([0-9.\-]+)")

    pending_f1 = None
    with serial.Serial(port, baudrate=baudrate, timeout=2) as ser:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            m1 = inlet_re.search(line)
            if m1:
                pending_f1 = float(m1.group(1))
                continue
            m2 = outlet_re.search(line)
            if m2 and pending_f1 is not None:
                f2 = float(m2.group(1))
                res = predictor.push_reading(pending_f1, f2)
                pending_f1 = None
                if res["ready"]:
                    print(json.dumps(res))
                continue
            if "," in line:
                parts = line.split(",")
                if len(parts) == 2 and _is_valid_number(parts[0]) and _is_valid_number(parts[1]):
                    res = predictor.push_reading(float(parts[0]), float(parts[1]))
                    if res["ready"]:
                        print(json.dumps(res))


# ---------------------------------------------------------------------------
# Backward-compatible 30-min volume predictor (used by src/train.py)
# ---------------------------------------------------------------------------
def _load_legacy():
    global _legacy_model, _legacy_meta
    if _legacy_model is None:
        _legacy_model = joblib.load(MODEL_PATH)
        with open(META_PATH, encoding="utf-8") as f:
            _legacy_meta = json.load(f)
    return _legacy_model, _legacy_meta


def predict(inlet_volume_L, outlet_volume_L, model=None, meta=None):
    """Legacy 30-min window volume predictor preserved for src/train.py compatibility."""
    out = {
        "inlet_volume_L":  None,
        "outlet_volume_L": None,
        "difference_L":    None,
        "loss_percent":    None,
        "result":          None,
        "probability":     None,
        "note":            "",
    }
    if not (_is_valid_number(inlet_volume_L) and _is_valid_number(outlet_volume_L)):
        out["result"] = "Invalid Input"
        out["note"]   = "One or both values are missing, None, non-finite, or non-numeric."
        return out

    inlet  = float(inlet_volume_L)
    outlet = float(outlet_volume_L)
    out["inlet_volume_L"]  = inlet
    out["outlet_volume_L"] = outlet

    if inlet < 0 or outlet < 0:
        out["result"] = "Invalid Input"
        out["note"]   = "Negative volume readings are physically impossible."
        return out

    if inlet == 0.0:
        out["result"] = "No Flow / Cannot Assess"
        out["note"]   = "Inlet is zero. Cannot calculate loss percentage or run the model."
        return out

    diff = inlet - outlet
    loss = (diff / inlet) * 100.0
    out["difference_L"] = round(diff, 4)
    out["loss_percent"] = round(loss, 4)

    tolerance = inlet * (SENSOR_TOLERANCE_PCT / 100.0)
    if outlet > inlet + tolerance:
        out["result"] = "Sensor Check Needed"
        out["note"]   = (
            f"Outlet ({outlet:.2f} L) exceeds inlet ({inlet:.2f} L) "
            f"by more than {SENSOR_TOLERANCE_PCT}% tolerance."
        )
        return out

    if model is None or meta is None:
        model, meta = _load_legacy()

    X = np.array([[inlet, outlet, diff, loss]], dtype=float)
    pred_int = int(model.predict(X)[0])
    label_map = meta.get("label_map", {"0": "No Leakage", "1": "Possible Leakage", "2": "Leakage"})
    out["result"] = label_map[str(pred_int)]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        classes = list(getattr(model, "classes_", [0, 1, 2]))
        if pred_int in classes:
            out["probability"] = round(float(proba[classes.index(pred_int)]), 4)
        out["note"] = "probability = model confidence for the predicted class (NOT volume leaked)."
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="ESP32 Water Pipeline Condition Predictor (F1, F2 in L/min)"
    )
    parser.add_argument("--f1", type=float, help="Inlet flow rate F1 (L/min)")
    parser.add_argument("--f2", type=float, help="Outlet flow rate F2 (L/min)")
    parser.add_argument("--serial", type=str, help="ESP32 serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate (default: 115200)")
    parser.add_argument("--window", type=int, default=3, help="Window seconds for serial mode (default: 3)")
    parser.add_argument("--interactive", action="store_true", help="Enter F1 and F2 interactively")
    args = parser.parse_args()

    if args.serial:
        print(f"Listening to ESP32 on {args.serial} @ {args.baud} baud ({args.window}s windows)...")
        stream_from_serial(args.serial, baudrate=args.baud, window_seconds=args.window)
    elif args.f1 is not None or args.f2 is not None:
        res = predict_condition(args.f1, args.f2)
        print(json.dumps(res, indent=2))
    elif args.interactive:
        print("Enter ESP32 readings as: F1 F2 (L/min). Type 'q' to quit.")
        pred = PipelineConditionPredictor(window_seconds=1)
        while True:
            raw = input("F1 F2 > ").strip()
            if raw.lower() in {"q", "quit", "exit"}:
                break
            parts = raw.replace(",", " ").split()
            if len(parts) != 2:
                print("Please enter two numbers, e.g. 12.5 10.2")
                continue
            print(json.dumps(pred.predict_window([parts[0]], [parts[1]]), indent=2))
    else:
        print("=" * 70)
        print("  PREDICT.PY — 4-CLASS PIPELINE CONDITION DEMO (F1, F2 in L/min)")
        print("=" * 70)

        predictor = PipelineConditionPredictor(window_seconds=3, warmup_seconds=0)

        print("\n[Demo A: 3-second 1 Hz stream -> Normal flow (~1200 L/min)]")
        for s, (f1, f2) in enumerate([(1200.0, 1200.0), (1198.0, 1198.0), (1202.0, 1202.0)], start=1):
            r = predictor.push_reading(f1, f2)
            print(f"  sec {s}: condition={r['condition']} ready={r['ready']}")
            if r["ready"]:
                print("  output:", json.dumps(r, indent=2))

        samples = [
            ("Normal SCADA scale",     1200.0, 1200.0),
            ("Blockage SCADA scale",    350.0,  350.0),
            ("Leakage SCADA scale",    1200.0,  900.0),
            ("No flow (<0.2 L/min)",      0.05,   0.05),
            ("Missing value",            None,  100.0),
            ("Negative value",          -5.0,   100.0),
        ]
        print("\n[Demo B: Single-pair test cases via predict_condition(F1, F2)]")
        for name, f1, f2 in samples:
            res = predict_condition(f1, f2)
            print(f"\n  [{name}] F1={f1}, F2={f2}")
            print(f"    condition    : {res['condition']}")
            print(f"    confidence   : {res['confidence']}")
            print(f"    probabilities: {res['probabilities']}")
            print(f"    readings     : {res['readings']}")
            print(f"    timestamp    : {res['timestamp']}")
            print(f"    note         : {res['note']}")
