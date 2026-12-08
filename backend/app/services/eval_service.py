"""Service Evaluasi Model: menyajikan data statis dari folder `evaluation/` tanpa retraining."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.state import AppState
from app.schemas.evaluation import (
    EvaluationFeaturesResponse,
    EvaluationMetricsResponse,
    EvaluationPredictionRow,
    EvaluationPredictionsResponse,
    FeatureImportanceItem,
    MetricRecord,
    ResidualStats,
)
from app.services.data_service import resolve_country_name


def load_evaluation_cache(state: AppState, settings: Settings) -> None:
    """Memuat seluruh ringkasan evaluasi CSV/JSON ke memori sekali saat startup."""
    eval_dir = settings.eval_dir

    metrics_path = eval_dir / "metrics_summary.json"
    if metrics_path.exists():
        state.eval_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    test_pred_path = eval_dir / "test_predictions.json"
    if test_pred_path.exists():
        state.eval_test_predictions = json.loads(test_pred_path.read_text(encoding="utf-8"))

    val_pred_path = eval_dir / "val_predictions.csv"
    if val_pred_path.exists():
        val_df = pd.read_csv(val_pred_path)
        state.eval_val_predictions = val_df.to_dict(orient="records")

    coef_path = eval_dir / "feature_coefficients.json"
    if coef_path.exists():
        state.eval_feature_coefficients = json.loads(coef_path.read_text(encoding="utf-8"))


def _to_metric_record(split: str, raw: Dict[str, Any]) -> MetricRecord:
    return MetricRecord(
        split=split,
        model=str(raw["Model"]),
        mae_return=float(raw["MAE (return)"]),
        rmse_return=float(raw["RMSE (return)"]),
        r2=float(raw["R2"]),
        mape_price_pct=float(raw["MAPE harga %"]),
    )


def get_metrics(state: AppState, split: str = "all") -> EvaluationMetricsResponse:
    """Mengembalikan tabel metrik evaluasi Val & Test (Naive, LR, RF, MLP)."""
    raw_splits: Dict[str, List[Dict[str, Any]]] = state.eval_metrics.get("splits", {})
    splits_out: Dict[str, List[MetricRecord]] = {}
    records_out: List[MetricRecord] = []

    target_splits = ["Val", "Test"] if split == "all" else [split]
    for sp in target_splits:
        rows = raw_splits.get(sp, [])
        converted = [_to_metric_record(sp, row) for row in rows]
        splits_out[sp] = converted
        records_out.extend(converted)

    return EvaluationMetricsResponse(
        split_filter=split,
        recommended_model="Linear Regression",
        splits=splits_out,
        records=records_out,
    )


def _compute_residual_stats(values: List[float]) -> ResidualStats:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return ResidualStats(mean=0.0, std=0.0, min=0.0, max=0.0, mae=0.0)
    return ResidualStats(
        mean=round(float(np.mean(arr)), 6),
        std=round(float(np.std(arr)), 6),
        min=round(float(np.min(arr)), 6),
        max=round(float(np.max(arr)), 6),
        mae=round(float(np.mean(np.abs(arr))), 6),
    )


def get_predictions(
    state: AppState,
    split: str = "test",
    country: Optional[str] = None,
    model: str = "all",
) -> EvaluationPredictionsResponse:
    """Mengembalikan data scatter Actual vs Predicted dan statistik distribusi residual."""
    source = state.eval_test_predictions if split == "test" else state.eval_val_predictions

    canonical_country: Optional[str] = None
    if country:
        canonical_country = resolve_country_name(state, country)
        filtered = [row for row in source if row.get("country") == canonical_country]
    else:
        filtered = source

    selected_models = ["lr", "rf", "mlp"] if model == "all" else [model]

    records: List[EvaluationPredictionRow] = []
    residuals_bucket: Dict[str, List[float]] = {m: [] for m in selected_models}

    for row in filtered:
        item_data: Dict[str, Any] = {
            "country": str(row["country"]),
            "date": str(row["date"]),
            "close_raw": float(row["close_raw"]),
            "close_next": float(row["close_next"]),
            "ret_next": float(row["ret_next"]),
            "spike": int(row["spike"]),
            "spike_thr": float(row["spike_thr"]),
        }
        for m in selected_models:
            pred_val = float(row[f"pred_{m}"])
            close_pred_val = float(row[f"close_pred_{m}"])
            res_val = float(row[f"residual_{m}"])
            item_data[f"pred_{m}"] = pred_val
            item_data[f"close_pred_{m}"] = close_pred_val
            item_data[f"residual_{m}"] = res_val
            if math.isfinite(res_val):
                residuals_bucket[m].append(res_val)

        records.append(EvaluationPredictionRow(**item_data))

    residual_summary = {m: _compute_residual_stats(vals) for m, vals in residuals_bucket.items()}

    return EvaluationPredictionsResponse(
        split=split,
        country_filter=canonical_country,
        model_filter=model,
        total_rows=len(records),
        residual_summary=residual_summary,
        records=records,
    )


def get_feature_importance(
    state: AppState,
    top_n: int = 15,
    sort_by: str = "lr",
) -> EvaluationFeaturesResponse:
    """Mengembalikan ranking top-N fitur paling berpengaruh (koefisien LR atau importance RF)."""
    raw_features: List[Dict[str, Any]] = list(state.eval_feature_coefficients.get("features", []))
    intercept_lr = float(state.eval_feature_coefficients.get("intercept_lr", 0.0))

    key_name = "rf_importance" if sort_by == "rf" else "abs_lr_coefficient"
    ordered = sorted(raw_features, key=lambda x: float(x[key_name]), reverse=True)
    top_items = [
        FeatureImportanceItem(
            rank=idx,
            feature=str(item["feature"]),
            lr_coefficient=float(item["lr_coefficient"]),
            abs_lr_coefficient=float(item["abs_lr_coefficient"]),
            rf_importance=float(item["rf_importance"]),
        )
        for idx, item in enumerate(ordered[:top_n], start=1)
    ]

    return EvaluationFeaturesResponse(
        intercept_lr=intercept_lr,
        sort_by=sort_by,
        top_n=len(top_items),
        total_features=len(raw_features),
        features=top_items,
    )
