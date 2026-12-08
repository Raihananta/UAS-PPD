"""Schema Pydantic untuk halaman Evaluasi & Perbandingan Model (tanpa retraining)."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class MetricRecord(BaseModel):
    split: str = Field(..., examples=["Test"])
    model: str = Field(..., examples=["Linear Regression"])
    mae_return: float = Field(..., description="MAE pada log-return")
    rmse_return: float = Field(..., description="RMSE pada log-return")
    r2: float = Field(..., description="Koefisien determinasi R²")
    mape_price_pct: float = Field(..., description="MAPE harga bulan depan (%)")


class EvaluationMetricsResponse(BaseModel):
    split_filter: str
    recommended_model: str = "Linear Regression"
    splits: Dict[str, List[MetricRecord]]
    records: List[MetricRecord]


class EvaluationPredictionRow(BaseModel):
    country: str
    date: str
    close_raw: float
    close_next: float
    ret_next: float
    spike: int
    spike_thr: float
    pred_lr: Optional[float] = None
    pred_rf: Optional[float] = None
    pred_mlp: Optional[float] = None
    close_pred_lr: Optional[float] = None
    close_pred_rf: Optional[float] = None
    close_pred_mlp: Optional[float] = None
    residual_lr: Optional[float] = None
    residual_rf: Optional[float] = None
    residual_mlp: Optional[float] = None


class ResidualStats(BaseModel):
    mean: float
    std: float
    min: float
    max: float
    mae: float


class EvaluationPredictionsResponse(BaseModel):
    split: str
    country_filter: Optional[str] = None
    model_filter: str
    total_rows: int
    residual_summary: Dict[str, ResidualStats]
    records: List[EvaluationPredictionRow]


class FeatureImportanceItem(BaseModel):
    rank: int
    feature: str
    lr_coefficient: float
    abs_lr_coefficient: float
    rf_importance: float


class EvaluationFeaturesResponse(BaseModel):
    intercept_lr: float
    sort_by: str
    top_n: int
    total_features: int
    features: List[FeatureImportanceItem]
