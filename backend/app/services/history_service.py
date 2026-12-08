"""Service Riwayat Prediksi (CRUD SQLite via SQLAlchemy 2.0)."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.models.prediction_log import PredictionLog
from app.schemas.common import PaginationMeta
from app.schemas.prediction import (
    PredictResponse,
    PredictionHistoryDetail,
    PredictionHistoryItem,
    PredictionHistoryListResponse,
    RISK_UI_LABEL_MAP,
)


def _to_history_item(row: PredictionLog) -> PredictionHistoryItem:
    return PredictionHistoryItem(
        id=row.id,
        created_at=row.created_at,
        country=row.country,
        model_requested=row.model_requested,
        primary_model=row.primary_model,
        input_mode=row.input_mode,
        input_date=row.input_date,
        input_close=row.input_close,
        target_date=row.target_date,
        pred_log_return=row.pred_log_return,
        pred_pct_change=row.pred_pct_change,
        close_next_pred=row.close_next_pred,
        spike_threshold=row.spike_threshold,
        risk_category=row.risk_category,
        risk_label_ui=RISK_UI_LABEL_MAP.get(row.risk_category, row.risk_category),
        is_spike_predicted=row.is_spike_predicted,
        scenario_note=row.scenario_note,
        latency_ms=row.latency_ms,
    )


def create_prediction_log(
    db: Session,
    response: PredictResponse,
    scenario_note: Optional[str] = None,
) -> PredictionLog:
    """Menyimpan 1 entri riwayat prediksi/simulasi ke SQLite."""
    primary = response.prediction
    payload_snapshot = response.model_dump(mode="json")

    record = PredictionLog(
        country=response.country,
        model_requested=response.model_requested,
        primary_model=response.primary_model,
        input_mode=response.input_mode,
        input_date=response.input_used.date,
        input_open=response.input_used.open,
        input_high=response.input_used.high,
        input_low=response.input_used.low,
        input_close=response.input_used.close,
        target_date=response.target_date,
        pred_log_return=primary.pred_log_return,
        pred_pct_change=primary.pred_pct_change,
        close_next_pred=primary.close_next_pred,
        spike_threshold=response.spike_threshold,
        risk_category=primary.risk_category,
        is_spike_predicted=primary.is_spike_predicted,
        scenario_note=scenario_note,
        full_response_json=payload_snapshot,
        latency_ms=response.latency_ms,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    # Sinkronkan prediction_id ke snapshot JSON yang tersimpan
    payload_snapshot["prediction_id"] = record.id
    record.full_response_json = payload_snapshot
    db.commit()
    db.refresh(record)
    return record


def list_prediction_logs(
    db: Session,
    country: Optional[str] = None,
    risk_category: Optional[str] = None,
    model_requested: Optional[str] = None,
    limit: int = 20,
    offset: int = 0,
) -> PredictionHistoryListResponse:
    """Mengambil daftar riwayat prediksi terbaru dengan filter & pagination."""
    filters = []
    if country:
        filters.append(PredictionLog.country == country)
    if risk_category:
        filters.append(PredictionLog.risk_category == risk_category)
    if model_requested:
        filters.append(PredictionLog.model_requested == model_requested)

    count_stmt = select(func.count()).select_from(PredictionLog)
    if filters:
        count_stmt = count_stmt.where(*filters)
    total = int(db.execute(count_stmt).scalar_one())

    items_stmt = (
        select(PredictionLog)
        .where(*filters)
        .order_by(desc(PredictionLog.created_at))
        .limit(limit)
        .offset(offset)
    )
    rows = db.execute(items_stmt).scalars().all()

    return PredictionHistoryListResponse(
        pagination=PaginationMeta(
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(rows)) < total,
        ),
        items=[_to_history_item(row) for row in rows],
    )


def get_prediction_log_by_id(db: Session, log_id: str) -> Optional[PredictionHistoryDetail]:
    """Mengambil detail lengkap 1 riwayat prediksi berdasarkan UUID."""
    row = db.get(PredictionLog, log_id)
    if row is None:
        return None
    base = _to_history_item(row)
    return PredictionHistoryDetail(
        **base.model_dump(),
        input_open=row.input_open,
        input_high=row.input_high,
        input_low=row.input_low,
        full_response=row.full_response_json,
    )


def delete_prediction_log(db: Session, log_id: str) -> bool:
    """Menghapus 1 entri riwayat prediksi berdasarkan UUID."""
    row = db.get(PredictionLog, log_id)
    if row is None:
        return False
    db.delete(row)
    db.commit()
    return True
