"""Service ML Inference: integrasi FoodPricePredictor, fallback OHLC terakhir, dan logging."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.state import AppState
from app.schemas.prediction import (
    InputUsedOHLC,
    PredictRequest,
    PredictResponse,
    RISK_UI_LABEL_MAP,
    RecentHistoryPoint,
    SingleModelPrediction,
)
from app.services.data_service import resolve_country_name
from app.services.history_service import create_prediction_log
from inference import FoodPricePredictor

MODEL_LABELS: Dict[str, str] = {
    "lr": "Linear Regression",
    "rf": "Random Forest",
    "mlp": "MLP Regressor",
}

RECENT_HISTORY_MONTHS = 12


def load_predictor(state: AppState, settings: Settings) -> None:
    """Memuat artefak ML (.pkl, scaler, winsorize_bounds) & cache historis sekali saat startup."""
    predictor = FoodPricePredictor(
        artifacts_dir=settings.artifacts_dir,
        history_csv=settings.country_csv,
    )
    # Warmup cache historis internal predictor agar request pertama langsung cepat
    predictor._get_default_history()
    state.predictor = predictor


def _format_single_prediction(raw: Dict[str, Any]) -> SingleModelPrediction:
    m_key = str(raw["model"])
    risk_cat = str(raw["risk_category"])
    return SingleModelPrediction(
        model=m_key,  # type: ignore[arg-type]
        model_label=MODEL_LABELS.get(m_key, m_key.upper()),
        pred_log_return=round(float(raw["pred_log_return"]), 6),
        pred_pct_change=round(float(raw["pred_pct_change"]), 4),
        close_current=round(float(raw["close_current"]), 6),
        close_next_pred=round(float(raw["close_next_pred"]), 6),
        spike_threshold=round(float(raw["spike_threshold"]), 6),
        risk_category=risk_cat,  # type: ignore[arg-type]
        risk_label_ui=RISK_UI_LABEL_MAP.get(risk_cat, "Normal"),  # type: ignore[arg-type]
        is_spike_predicted=bool(raw["is_spike_predicted"]),
        risk_description=str(raw["risk_description"]),
    )


def _build_recent_history(
    state: AppState,
    country: str,
    input_date_str: str,
    input_close: float,
    months: int = RECENT_HISTORY_MONTHS,
) -> List[RecentHistoryPoint]:
    """Mengambil 12 bulan terakhir hingga input_date, dengan titik terakhir diselaraskan ke input_close."""
    df = state.history_by_country.get(country)
    if df is None or df.empty:
        return [RecentHistoryPoint(date=input_date_str, close=round(input_close, 6))]

    input_ts = pd.Timestamp(input_date_str)
    hist_slice = df[df["date"] <= input_ts][["date", "close"]].copy()

    # Pastikan titik terakhir sesuai dengan nilai simulasi terbaru (overwrite jika tanggal sama)
    sim_row = pd.DataFrame([{"date": input_ts, "close": float(input_close)}])
    combined = (
        pd.concat([hist_slice, sim_row], ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .tail(months)
    )

    return [
        RecentHistoryPoint(
            date=pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            close=round(float(row["close"]), 6),
        )
        for _, row in combined.iterrows()
    ]


def execute_prediction(
    state: AppState,
    request: PredictRequest,
    db: Optional[Session] = None,
) -> PredictResponse:
    """Menjalankan inference 1 bulan ke depan (Quick Predict atau What-If Simulation)."""
    if state.predictor is None:
        raise RuntimeError("FoodPricePredictor belum terinisialisasi.")

    canonical_country = resolve_country_name(state, request.country)
    meta = state.countries_catalog_map[canonical_country]
    latest_cached = meta["latest_ohlc"]

    if request.latest_data is None:
        input_mode = "default_latest"
        latest_dict = {
            "date": latest_cached["date"],
            "open": float(latest_cached["open"]),
            "high": float(latest_cached["high"]),
            "low": float(latest_cached["low"]),
            "close": float(latest_cached["close"]),
        }
    else:
        input_mode = "what_if"
        chosen_date = (
            request.latest_data.date.strftime("%Y-%m-%d")
            if request.latest_data.date is not None
            else latest_cached["date"]
        )
        latest_dict = {
            "date": chosen_date,
            "open": float(request.latest_data.open),
            "high": float(request.latest_data.high),
            "low": float(request.latest_data.low),
            "close": float(request.latest_data.close),
        }

    t0 = time.perf_counter()
    raw_result = state.predictor.predict(
        country=canonical_country,
        latest_data=latest_dict,
        model_name=request.model_name,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    all_models_map: Optional[Dict[str, SingleModelPrediction]] = None
    if request.model_name == "all":
        all_models_map = {
            m_key: _format_single_prediction(m_res)
            for m_key, m_res in raw_result["predictions"].items()
        }
        # Model utama untuk ringkasan adalah Linear Regression (MAPE Test terbaik 1.943%)
        primary_model_key = "lr"
        primary_pred = all_models_map[primary_model_key]
    else:
        primary_model_key = request.model_name
        primary_pred = _format_single_prediction(raw_result)

    recent_history = (
        _build_recent_history(
            state=state,
            country=canonical_country,
            input_date_str=raw_result["latest_date"],
            input_close=float(raw_result["close_current"]),
        )
        if request.include_recent_history
        else None
    )

    engineered_features = (
        {k: round(float(v), 6) for k, v in raw_result["engineered_features"].items()}
        if request.include_features
        else None
    )

    response = PredictResponse(
        prediction_id=None,
        country=canonical_country,
        currency=meta.get("currency"),
        input_mode=input_mode,  # type: ignore[arg-type]
        input_used=InputUsedOHLC(**latest_dict),
        latest_date=str(raw_result["latest_date"]),
        target_date=str(raw_result["target_date"]),
        model_requested=request.model_name,  # type: ignore[arg-type]
        primary_model=primary_model_key,  # type: ignore[arg-type]
        close_current=round(float(raw_result["close_current"]), 6),
        spike_threshold=round(float(raw_result["spike_threshold"]), 6),
        prediction=primary_pred,
        all_models=all_models_map,
        recent_history=recent_history,
        engineered_features=engineered_features,
        latency_ms=latency_ms,
    )

    if request.save_history and db is not None:
        log_record = create_prediction_log(db=db, response=response, scenario_note=request.scenario_note)
        response.prediction_id = log_record.id

    return response
