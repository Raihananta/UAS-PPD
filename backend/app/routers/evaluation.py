"""Router Evaluasi Model: tabel metrik, Actual vs Predicted, residual, dan feature importance."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, status

from app.core.state import app_state
from app.schemas.common import ErrorResponse
from app.schemas.evaluation import (
    EvaluationFeaturesResponse,
    EvaluationMetricsResponse,
    EvaluationPredictionsResponse,
)
from app.services import eval_service

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


@router.get(
    "/metrics",
    response_model=EvaluationMetricsResponse,
    summary="Tabel metrik perbandingan model (MAE, RMSE, R², MAPE) vs Naive Baseline",
)
def get_evaluation_metrics(
    split: Literal["all", "Val", "Test"] = Query(
        default="all",
        description="Filter split evaluasi: 'all', 'Val', atau 'Test'.",
    ),
) -> EvaluationMetricsResponse:
    return eval_service.get_metrics(app_state, split=split)


@router.get(
    "/predictions",
    response_model=EvaluationPredictionsResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Data Actual vs Predicted dan statistik distribusi residual (Test/Val set)",
)
def get_evaluation_predictions(
    split: Literal["test", "val"] = Query(
        default="test",
        description="Pilih dataset evaluasi: 'test' (525 baris) atau 'val' (575 baris).",
    ),
    country: Optional[str] = Query(
        default=None,
        description="Opsional: filter evaluasi hanya untuk 1 negara tertentu.",
    ),
    model: Literal["all", "lr", "rf", "mlp"] = Query(
        default="all",
        description="Pilih kolom prediksi model yang ingin dikembalikan.",
    ),
) -> EvaluationPredictionsResponse:
    try:
        return eval_service.get_predictions(app_state, split=split, country=country, model=model)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/features",
    response_model=EvaluationFeaturesResponse,
    summary="Ranking fitur paling berpengaruh (koefisien Linear Regression & importance Random Forest)",
)
def get_feature_importance(
    top_n: int = Query(
        default=15,
        ge=1,
        le=43,
        description="Jumlah fitur teratas yang ditampilkan (default 15, maksimal 43).",
    ),
    sort_by: Literal["lr", "rf"] = Query(
        default="lr",
        description="Urutkan berdasarkan 'lr' (|koefisien Linear Regression|) atau 'rf' (feature importance Random Forest).",
    ),
) -> EvaluationFeaturesResponse:
    return eval_service.get_feature_importance(app_state, top_n=top_n, sort_by=sort_by)
