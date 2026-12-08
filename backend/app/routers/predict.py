"""Router Prediksi (Core Early Warning System) dan Riwayat Simulasi SQLite."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.state import app_state
from app.schemas.common import DeleteResponse, ErrorResponse
from app.schemas.prediction import (
    PredictRequest,
    PredictResponse,
    PredictionHistoryDetail,
    PredictionHistoryListResponse,
)
from app.services import data_service, history_service, ml_service

router = APIRouter(tags=["Prediction & History"])


@router.post(
    "/predict",
    response_model=PredictResponse,
    responses={422: {"model": ErrorResponse}},
    summary="Prediksi log-return, indeks Close bulan depan, dan status risiko lonjakan",
    description=(
        "Mendukung dua mode: **Quick Predict** (kosongkan `latest_data` untuk otomatis memakai OHLC bulan terakhir negara) "
        "dan **What-If Simulation** (kirim `latest_data` yang dimodifikasi). "
        "Set `model_name='all'` untuk membandingkan hasil Linear Regression, Random Forest, dan MLP sekaligus."
    ),
)
def predict_next_month(
    payload: PredictRequest,
    db: Session = Depends(get_db),
) -> PredictResponse:
    try:
        return ml_service.execute_prediction(state=app_state, request=payload, db=db)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.get(
    "/predictions/history",
    response_model=PredictionHistoryListResponse,
    summary="Daftar riwayat simulasi & prediksi tersimpan di SQLite",
)
def list_prediction_history(
    country: Optional[str] = Query(default=None, description="Filter berdasarkan nama negara (case-insensitive)"),
    risk_category: Optional[Literal["Rendah", "Sedang", "Tinggi"]] = Query(
        default=None,
        description="Filter berdasarkan kategori risiko ('Rendah', 'Sedang', 'Tinggi').",
    ),
    model_requested: Optional[Literal["lr", "rf", "mlp", "all"]] = Query(
        default=None,
        description="Filter berdasarkan model yang diminta.",
    ),
    limit: int = Query(default=20, ge=1, le=100, description="Jumlah item per halaman (1–100)"),
    offset: int = Query(default=0, ge=0, description="Offset pagination"),
    db: Session = Depends(get_db),
) -> PredictionHistoryListResponse:
    canonical_country: Optional[str] = None
    if country:
        try:
            canonical_country = data_service.resolve_country_name(app_state, country)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return history_service.list_prediction_logs(
        db=db,
        country=canonical_country,
        risk_category=risk_category,
        model_requested=model_requested,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/predictions/history/{prediction_id}",
    response_model=PredictionHistoryDetail,
    responses={404: {"model": ErrorResponse}},
    summary="Detail lengkap 1 riwayat prediksi berdasarkan UUID",
)
def get_prediction_history_detail(
    prediction_id: str = Path(..., description="UUID riwayat prediksi"),
    db: Session = Depends(get_db),
) -> PredictionHistoryDetail:
    detail = history_service.get_prediction_log_by_id(db=db, log_id=prediction_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Riwayat prediksi dengan ID '{prediction_id}' tidak ditemukan.",
        )
    return detail


@router.delete(
    "/predictions/history/{prediction_id}",
    response_model=DeleteResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Hapus 1 entri riwayat prediksi berdasarkan UUID",
)
def delete_prediction_history(
    prediction_id: str = Path(..., description="UUID riwayat prediksi"),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    deleted = history_service.delete_prediction_log(db=db, log_id=prediction_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Riwayat prediksi dengan ID '{prediction_id}' tidak ditemukan.",
        )
    return DeleteResponse(
        deleted=True,
        id=prediction_id,
        message="Riwayat prediksi berhasil dihapus.",
    )
