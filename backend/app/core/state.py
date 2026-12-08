"""Singleton in-memory state untuk menyimpan artefak ML, dataset EDA, dan hasil evaluasi."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

# Pastikan sys.path ke root repo sudah aktif sebelum import FoodPricePredictor
from app.core.config import Settings, get_settings  # noqa: F401
from inference import FoodPricePredictor


@dataclass
class AppState:
    """Cache aplikasi yang di-warmup sekali saat FastAPI lifespan startup."""

    predictor: Optional[FoodPricePredictor] = None
    history_df: Optional[pd.DataFrame] = None
    history_by_country: Dict[str, pd.DataFrame] = field(default_factory=dict)
    country_lookup: Dict[str, str] = field(default_factory=dict)
    countries_catalog: List[Dict[str, Any]] = field(default_factory=list)
    countries_catalog_map: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    eda_summary: Dict[str, Any] = field(default_factory=dict)
    eval_metrics: Dict[str, Any] = field(default_factory=dict)
    eval_test_predictions: List[Dict[str, Any]] = field(default_factory=list)
    eval_val_predictions: List[Dict[str, Any]] = field(default_factory=list)
    eval_feature_coefficients: Dict[str, Any] = field(default_factory=dict)
    loaded_at: Optional[datetime] = None

    @property
    def is_ready(self) -> bool:
        return (
            self.predictor is not None
            and self.history_df is not None
            and len(self.countries_catalog) > 0
            and len(self.eval_metrics) > 0
        )

    def mark_loaded(self) -> None:
        self.loaded_at = datetime.now(timezone.utc)


app_state = AppState()
