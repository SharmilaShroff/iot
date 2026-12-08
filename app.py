"""
app.py
FastAPI backend + live web monitor for the Water Pipeline Condition ML model.

Real-time current-window behavior:
  - When the user clicks TURN ON (/monitor), /api/session/start records the
    activation time and floors it to the current 3-second boundary:
      e.g. 10:30:01 -> window_start = 10:30:00
    so any live ESP32 readings from 10:30:00, 10:30:01, 10:30:02 are grouped
    together and predicted, while earlier historical readings (e.g. 10:29:xx)
    are ignored.
  - If no live ESP32 log exists yet and only a static historical dataset is
    present, /api/session/start jumps to the latest group at the end of the
    stored file rather than replaying from row 0.
  - Calls PipelineConditionPredictor.predict_window() from src/predict.py
    (uses the saved ML model in models/pipeline_condition_model.pkl).

Run:
  uvicorn app:app --host 127.0.0.1 --port 8000
"""

import csv
import datetime
import math
import sys
import threading
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR   = Path(__file__).resolve().parent
SRC_DIR    = BASE_DIR / "src"
DATA_DIR   = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import PipelineConditionPredictor  # noqa: E402
from preprocessing import CLASSES               # noqa: E402

ESP32_LIVE_CSV = DATA_DIR / "esp32_live_log.csv"
ESP32_EXP_CSV  = DATA_DIR / "esp32_experiments.csv"
SCADA_CSV      = DATA_DIR / "water_pipeline_condition_dataset.csv"

app = FastAPI(title="Water Pipeline Condition Monitor")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_predictor: Optional[PipelineConditionPredictor] = None
_esp32_lock = threading.Lock()
_esp32_logging_enabled = False
_esp32_state = {
    "last_ingest_ts": None,
    "last_f1": None,
    "last_f2": None,
    "live_count": 0,
}

LIVE_CSV_HEADER = ["date", "time", "timestamp", "F1", "F2"]


def _reset_live_csv_unlocked() -> None:
    """Reset esp32_live_log.csv to a fresh header-only sheet."""
    with open(ESP32_LIVE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LIVE_CSV_HEADER)
    _esp32_state["last_ingest_ts"] = None
    _esp32_state["last_f1"] = None
    _esp32_state["last_f2"] = None
    _esp32_state["live_count"] = 0


def get_predictor() -> PipelineConditionPredictor:
    global _predictor
    if _predictor is None:
        _predictor = PipelineConditionPredictor(window_seconds=3, warmup_seconds=0)
    return _predictor


class Esp32ReadingIn(BaseModel):
    F1: float
    F2: float
    timestamp: Optional[str] = None


def floor_to_3s(dt: datetime.datetime) -> datetime.datetime:
    """Floor a datetime to its 3-second boundary (e.g. 10:30:01 -> 10:30:00)."""
    return dt.replace(second=(dt.second // 3) * 3, microsecond=0)


def _parse_utc_timestamp(ts_str: str) -> datetime.datetime:
    """Parse an ISO timestamp string to timezone-aware UTC datetime."""
    dt = pd.to_datetime(ts_str, utc=False)
    if dt.tzinfo is None:
        local_tz = datetime.datetime.now().astimezone().tzinfo
        dt = dt.to_pydatetime().replace(tzinfo=local_tz).astimezone(datetime.timezone.utc)
    else:
        dt = dt.to_pydatetime().astimezone(datetime.timezone.utc)
    return dt


def _available_sources() -> list[dict]:
    sources = []
    if ESP32_LIVE_CSV.exists():
        sources.append({
            "id": "esp32_live_log",
            "label": "ESP32 Stored Live Log (data/esp32_live_log.csv)",
            "path": str(ESP32_LIVE_CSV),
        })
    if ESP32_EXP_CSV.exists():
        sources.append({
            "id": "esp32_experiments",
            "label": "ESP32 Experiments (data/esp32_experiments.csv)",
            "path": str(ESP32_EXP_CSV),
        })
    if SCADA_CSV.exists():
        sources.append({
            "id": "scada_dataset",
            "label": "Stored Dataset (data/water_pipeline_condition_dataset.csv)",
            "path": str(SCADA_CSV),
        })
    return sources


def _load_source_readings(
    source_id: str,
    since: Optional[str] = None,
) -> tuple[list[float], list[float], dict]:
    """
    Load F1 and F2 series (in L/min) for the chosen source.
    When `since` is supplied on timestamped live ESP32 logs, only rows with
    timestamp >= since are returned so old/past readings are skipped.
    """
    if source_id == "esp32_live_log":
        if not ESP32_LIVE_CSV.exists():
            return [], [], {
                "source_id": source_id,
                "unit_note": "Direct ESP32 L/min readings (waiting for data)",
                "total_rows": 0,
            }
        df = pd.read_csv(ESP32_LIVE_CSV)
        if df.empty:
            return [], [], {
                "source_id": source_id,
                "unit_note": "Direct ESP32 L/min readings",
                "total_rows": 0,
            }
        df["F1"] = pd.to_numeric(df["F1"], errors="coerce")
        df["F2"] = pd.to_numeric(df["F2"], errors="coerce")
        df = df.dropna(subset=["F1", "F2"]).copy()

        if since and "timestamp" in df.columns:
            since_dt = _parse_utc_timestamp(since)
            try:
                ts_series = pd.to_datetime(
                    df["timestamp"], format="ISO8601", errors="coerce", utc=True
                )
            except TypeError:
                ts_series = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
            # If timestamps were naive local times, parse them as local -> UTC
            if ts_series.isna().any():
                parsed = df["timestamp"].apply(
                    lambda s: _parse_utc_timestamp(str(s)) if pd.notna(s) else None
                )
                df = df[parsed.apply(lambda t: t is not None and t >= since_dt)]
            else:
                df = df[ts_series >= since_dt]

        f1 = df["F1"].astype(float).tolist()
        f2 = df["F2"].astype(float).tolist()
        return f1, f2, {
            "source_id": source_id,
            "unit_note": "Direct ESP32 L/min readings",
            "total_rows": len(f1),
        }

    if source_id == "esp32_experiments":
        if not ESP32_EXP_CSV.exists():
            raise HTTPException(status_code=404, detail="data/esp32_experiments.csv not found.")
        df = pd.read_csv(ESP32_EXP_CSV)
        df["F1"] = pd.to_numeric(df["F1"], errors="coerce")
        df["F2"] = pd.to_numeric(df["F2"], errors="coerce")
        df = df.dropna(subset=["F1", "F2"])
        return df["F1"].astype(float).tolist(), df["F2"].astype(float).tolist(), {
            "source_id": source_id,
            "unit_note": "1 Hz ESP32 experimental L/min readings",
            "total_rows": len(df),
        }

    if source_id == "scada_dataset":
        if not SCADA_CSV.exists():
            raise HTTPException(status_code=404, detail="data/water_pipeline_condition_dataset.csv not found.")
        df = pd.read_csv(SCADA_CSV, usecols=["flow_in", "flow_out"]).dropna()
        f1 = (df["flow_in"].astype(float) * (1000.0 / 60.0)).tolist()
        f2 = (df["flow_out"].astype(float) * (1000.0 / 60.0)).tolist()
        return f1, f2, {
            "source_id": source_id,
            "unit_note": "Stored SCADA dataset converted from m3/h to L/min",
            "total_rows": len(f1),
        }

    raise HTTPException(status_code=400, detail=f"Unknown source_id: {source_id}")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/monitor")
def monitor_page():
    return FileResponse(str(STATIC_DIR / "monitor.html"))


@app.get("/api/sources")
def api_sources():
    sources = _available_sources()
    default_id = sources[0]["id"] if sources else None
    return {
        "sources": sources,
        "default_source": default_id,
        "classes": CLASSES,
    }


@app.get("/api/session/start")
def api_session_start(
    at: Optional[str] = Query(None),
    mode: Optional[str] = Query(None),
    fresh: bool = Query(False),
):
    """
    Called when the user clicks TURN ON (fresh=True -> starts a brand-new CSV sheet
    and enables storing readings) or when connecting/resetting baseline mid-session.
    """
    global _esp32_logging_enabled
    now_utc = _parse_utc_timestamp(at) if at else datetime.datetime.now(datetime.timezone.utc)
    window_start = floor_to_3s(now_utc).isoformat()

    with _esp32_lock:
        _esp32_logging_enabled = True
        if fresh:
            try:
                _reset_live_csv_unlocked()
            except PermissionError:
                pass
            if _predictor is not None:
                _predictor.reset_buffer()

    if mode == "live" or ESP32_LIVE_CSV.exists():
        return {
            "source": "esp32_live_log",
            "since": window_start,
            "start_group": 0,
            "is_live": True,
            "fresh": fresh,
        }

    sources = _available_sources()
    source_id = sources[0]["id"] if sources else None
    if not source_id:
        return {"source": None, "since": window_start, "start_group": 0, "is_live": False, "fresh": fresh}

    f1_all, _, _ = _load_source_readings(source_id)
    total_groups = len(f1_all) // 3
    latest_group = max(0, total_groups - 1)
    return {
        "source": source_id,
        "since": None,
        "start_group": latest_group,
        "is_live": False,
        "fresh": fresh,
    }


@app.post("/api/session/stop")
def api_session_stop():
    """Called when the user clicks TURN OFF: immediately stops CSV storing."""
    global _esp32_logging_enabled
    with _esp32_lock:
        _esp32_logging_enabled = False
        _esp32_state["last_ingest_ts"] = None
        _esp32_state["last_f1"] = None
        _esp32_state["last_f2"] = None
    return {"status": "stopped", "logging_enabled": False}


@app.get("/api/esp32/status")
def api_esp32_status():
    """Report whether live ESP32 readings are arriving and the latest F1/F2 values."""
    with _esp32_lock:
        enabled = _esp32_logging_enabled
        state = dict(_esp32_state)

    is_streaming = False
    if enabled and state["last_ingest_ts"]:
        try:
            last_dt = _parse_utc_timestamp(state["last_ingest_ts"])
            age_s = (datetime.datetime.now(datetime.timezone.utc) - last_dt).total_seconds()
            is_streaming = age_s <= 10.0
        except Exception:
            is_streaming = False

    return {
        "csv_exists": ESP32_LIVE_CSV.exists(),
        "logging_enabled": enabled,
        "is_streaming": is_streaming,
        "last_ingest_ts": state["last_ingest_ts"],
        "last_f1": state["last_f1"],
        "last_f2": state["last_f2"],
        "live_count": state["live_count"],
    }


@app.get("/api/esp32/calibration")
def api_get_calibration():
    from predict import load_rig_calibration
    cal = load_rig_calibration()
    return {"calibrated": cal is not None, "calibration": cal}


@app.post("/api/esp32/calibrate")
def api_calibrate_baseline(window_rows: int = Query(12, ge=3, le=60)):
    """
    Learn and save normal healthy pump flow baseline & Sensor 2 correction
    from the most recent active ESP32 readings in esp32_live_log.csv.
    """
    from predict import calibrate_and_save_rig

    if not ESP32_LIVE_CSV.exists():
        raise HTTPException(status_code=400, detail="No live ESP32 log found yet. Turn on the motor first.")

    df = pd.read_csv(ESP32_LIVE_CSV)
    if not {"F1", "F2"}.issubset(df.columns):
        raise HTTPException(status_code=400, detail="Live log missing F1/F2 columns.")

    df["F1"] = pd.to_numeric(df["F1"], errors="coerce")
    df["F2"] = pd.to_numeric(df["F2"], errors="coerce")
    active = df[(df["F1"] >= 5.0) & (df["F2"] >= 5.0)].tail(window_rows)
    if len(active) < 3:
        raise HTTPException(
            status_code=400,
            detail="Need at least 3 active readings (F1, F2 >= 5 L/min) with the motor running normally.",
        )

    cal = calibrate_and_save_rig(active["F1"].tolist(), active["F2"].tolist())
    get_predictor().reload_calibration()
    return {"status": "calibrated", "calibration": cal}


@app.get("/api/esp32/export-csv")
def api_export_csv():
    """Download a snapshot copy of esp32_live_log.csv so Excel never locks the live file."""
    if not ESP32_LIVE_CSV.exists():
        raise HTTPException(status_code=404, detail="No esp32_live_log.csv found yet.")
    return FileResponse(
        str(ESP32_LIVE_CSV),
        media_type="text/csv",
        filename="esp32_live_log_snapshot.csv",
    )


@app.post("/api/esp32/ingest")
def api_esp32_ingest(reading: Esp32ReadingIn):
    """
    Endpoint where an ESP32 (over Wi-Fi HTTP POST), Web Serial frontend,
    or serial_bridge.py stores incoming F1 and F2 readings into data/esp32_live_log.csv.
    """
    if not (math.isfinite(reading.F1) and math.isfinite(reading.F2)):
        raise HTTPException(status_code=400, detail="F1 and F2 must be finite numbers.")
    if reading.F1 < 0.0 or reading.F2 < 0.0:
        raise HTTPException(status_code=400, detail="F1 and F2 cannot be negative.")

    f1_val = round(float(reading.F1), 2)
    f2_val = round(float(reading.F2), 2)
    utc_dt = (
        _parse_utc_timestamp(reading.timestamp)
        if reading.timestamp
        else datetime.datetime.now(datetime.timezone.utc)
    )
    local_dt = utc_dt.astimezone()
    date_str = local_dt.strftime("%Y-%m-%d")
    time_str = local_dt.strftime("%H:%M:%S")
    ts = utc_dt.isoformat()

    with _esp32_lock:
        if not _esp32_logging_enabled:
            return {
                "status": "stopped",
                "stored": False,
                "date": date_str,
                "time": time_str,
                "timestamp": ts,
                "F1": f1_val,
                "F2": f2_val,
            }
        try:
            is_new = not ESP32_LIVE_CSV.exists() or ESP32_LIVE_CSV.stat().st_size == 0
            with open(ESP32_LIVE_CSV, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if is_new:
                    writer.writerow(LIVE_CSV_HEADER)
                writer.writerow([date_str, time_str, ts, f1_val, f2_val])
        except PermissionError:
            raise HTTPException(
                status_code=423,
                detail="esp32_live_log.csv is open/locked in Excel. Close Excel to resume saving.",
            )
        _esp32_state["last_ingest_ts"] = ts
        _esp32_state["last_f1"] = f1_val
        _esp32_state["last_f2"] = f2_val
        _esp32_state["live_count"] += 1

    return {
        "status": "stored",
        "stored": True,
        "date": date_str,
        "time": time_str,
        "timestamp": ts,
        "F1": f1_val,
        "F2": f2_val,
    }


@app.get("/api/predict-batch")
def api_predict_batch(
    source: str = Query("scada_dataset"),
    start_group: int = Query(0, ge=0),
    count: int = Query(1, ge=1, le=500),
    since: Optional[str] = Query(None),
):
    """
    Group readings >= `since` (when provided) in non-overlapping groups of 3:
      Group 0 -> [0, 1, 2]
      Group 1 -> [3, 4, 5]
      ...
    """
    f1_all, f2_all, info = _load_source_readings(source, since=since)
    total_rows = len(f1_all)
    total_groups = total_rows // 3
    remainder = total_rows % 3

    predictor = get_predictor()
    end_group = min(start_group + count, total_groups)
    waiting = start_group >= total_groups

    batch_preds = predictor.predict_batch_groups(
        f1_all,
        f2_all,
        start_group,
        end_group,
        group_size=3,
        force_bench=(source != "scada_dataset"),
    )
    predictions = []
    for offset, res in enumerate(batch_preds):
        g_idx = start_group + offset
        r0 = g_idx * 3
        r1 = r0 + 3
        f1_grp = [round(v, 3) for v in f1_all[r0:r1]]
        f2_grp = [round(v, 3) for v in f2_all[r0:r1]]
        predictions.append({
            "group_index": g_idx + 1,
            "row_start": r0 + 1,
            "row_end": r1,
            "raw_f1": f1_grp,
            "raw_f2": f2_grp,
            "condition": res["condition"],
            "confidence": res["confidence"],
            "probabilities": res["probabilities"],
            "readings": res["readings"],
            "timestamp": res["timestamp"],
            "note": res["note"],
        })

    is_live_stream = source == "esp32_live_log"
    return {
        "source": info,
        "total_rows": total_rows,
        "total_groups": total_groups,
        "remainder_rows": remainder,
        "start_group": start_group,
        "next_group": end_group,
        "waiting": waiting,
        "done": (not is_live_stream) and (end_group >= total_groups),
        "predictions": predictions,
    }
