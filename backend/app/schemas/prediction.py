"""Schema Pydantic untuk Prediksi & Simulasi What-If serta Riwayat Prediksi."""

from __future__ import annotations

import math
from datetime import date as date_type
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import get_settings  # noqa: F401
from app.schemas.common import PaginationMeta
from config import MIN_CLOSE

MODEL_ALIASES: Dict[str, str] = {
    "lr": "lr",
    "linear": "lr",
    "linear regression": "lr",
    "rf": "rf",
    "random forest": "rf",
    "mlp": "mlp",
    "neural network": "mlp",
    "all": "all",
}

RISK_UI_LABEL_MAP: Dict[str, str] = {
    "Rendah": "Normal",
    "Sedang": "Waspada",
    "Tinggi": "Risiko Tinggi",
}


class OHLCInput(BaseModel):
    """Data OHLC bulan terakhir untuk simulasi What-If."""

    date: Optional[date_type] = Field(
        None,
        description="Tanggal bulan observasi (YYYY-MM-DD). Jika kosong, otomatis memakai tanggal bulan terakhir negara.",
        examples=["2023-10-01"],
    )
    open: float = Field(..., description=f"Harga indeks Open (minimal {MIN_CLOSE})", examples=[94.0])
    high: float = Field(..., description=f"Harga indeks High (minimal {MIN_CLOSE})", examples=[102.0])
    low: float = Field(..., description=f"Harga indeks Low (minimal {MIN_CLOSE})", examples=[93.2])
    close: float = Field(..., description=f"Harga indeks Close (minimal {MIN_CLOSE})", examples=[100.5])

    @field_validator("open", "high", "low", "close")
    @classmethod
    def validate_positive_finite_price(cls, value: float, info) -> float:
        if not math.isfinite(value):
            raise ValueError(f"{info.field_name} harus berupa angka finite (bukan NaN atau Infinity).")
        if value < MIN_CLOSE:
            raise ValueError(
                f"{info.field_name} ({value}) harus >= {MIN_CLOSE} sesuai batas minimal preprocessing UTS."
            )
        return float(value)

    @model_validator(mode="after")
    def validate_ohlc_bounds(self) -> "OHLCInput":
        if self.low > self.high:
            raise ValueError(f"low ({self.low}) tidak boleh lebih besar dari high ({self.high}).")
        if not (self.low <= self.close <= self.high):
            raise ValueError(
                f"Input OHLC tidak valid: pastikan low ({self.low}) <= close ({self.close}) <= high ({self.high})."
            )
        if not (self.low <= self.open <= self.high):
            raise ValueError(
                f"Input OHLC tidak valid: pastikan low ({self.low}) <= open ({self.open}) <= high ({self.high})."
            )
        return self


class PredictRequest(BaseModel):
    """Payload permintaan prediksi 1 bulan ke depan (Quick Predict atau What-If)."""

    country: str = Field(..., min_length=2, max_length=100, description="Nama negara (dari 25 negara valid)", examples=["Sudan"])
    model_name: str = Field(
        default="lr",
        description="Algoritma prediksi: 'lr' (default), 'rf', 'mlp', atau 'all' untuk membandingkan ketiganya.",
        examples=["lr"],
    )
    latest_data: Optional[OHLCInput] = Field(
        default=None,
        description="Opsional. Jika dikosongkan, sistem otomatis memakai data OHLC bulan terakhir negara dari dataset historis.",
    )
    scenario_note: Optional[str] = Field(
        default=None,
        max_length=300,
        description="Catatan opsional untuk menandai skenario simulasi pada riwayat.",
        examples=["Simulasi kenaikan harga bulan berjalan +6%"],
    )
    include_recent_history: bool = Field(
        default=True,
        description="Sertakan 12 bulan terakhir harga Close agar frontend dapat langsung menyambungkan grafik ke titik prediksi.",
    )
    include_features: bool = Field(
        default=False,
        description="Sertakan 18 fitur numerik & temporal mentah hasil feature engineering.",
    )
    save_history: bool = Field(
        default=True,
        description="Simpan hasil prediksi ini ke database riwayat SQLite.",
    )

    @field_validator("country")
    @classmethod
    def strip_country(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("country tidak boleh kosong.")
        return cleaned

    @field_validator("model_name")
    @classmethod
    def normalize_model_name(cls, value: str) -> str:
        key = MODEL_ALIASES.get(value.strip().lower())
        if key is None:
            raise ValueError("model_name tidak valid. Pilihan: 'lr', 'rf', 'mlp', atau 'all'.")
        return key

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "country": "Sudan",
                    "model_name": "lr",
                },
                {
                    "country": "Sudan",
                    "model_name": "all",
                    "latest_data": {
                        "date": "2023-10-01",
                        "open": 94.0,
                        "high": 102.0,
                        "low": 93.2,
                        "close": 100.5,
                    },
                    "scenario_note": "Simulasi kenaikan mendadak di Sudan",
                    "include_recent_history": True,
                    "include_features": False,
                    "save_history": True,
                },
            ]
        }
    )


class SingleModelPrediction(BaseModel):
    model: Literal["lr", "rf", "mlp"]
    model_label: str = Field(..., examples=["Linear Regression"])
    pred_log_return: float
    pred_pct_change: float
    close_current: float
    close_next_pred: float
    spike_threshold: float
    risk_category: Literal["Rendah", "Sedang", "Tinggi"]
    risk_label_ui: Literal["Normal", "Waspada", "Risiko Tinggi"]
    is_spike_predicted: bool
    risk_description: str


class InputUsedOHLC(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float


class RecentHistoryPoint(BaseModel):
    date: str
    close: float


class PredictResponse(BaseModel):
    prediction_id: Optional[str] = Field(
        None, description="UUID riwayat di SQLite (null jika save_history=false)"
    )
    country: str
    currency: Optional[str] = None
    input_mode: Literal["default_latest", "what_if"]
    input_used: InputUsedOHLC
    latest_date: str
    target_date: str
    model_requested: Literal["lr", "rf", "mlp", "all"]
    primary_model: Literal["lr", "rf", "mlp"]
    close_current: float
    spike_threshold: float
    prediction: SingleModelPrediction
    all_models: Optional[Dict[str, SingleModelPrediction]] = Field(
        None,
        description="Berisi hasil lengkap ke-3 model ('lr', 'rf', 'mlp') saat model_name='all'.",
    )
    recent_history: Optional[List[RecentHistoryPoint]] = None
    engineered_features: Optional[Dict[str, float]] = None
    latency_ms: float


class PredictionHistoryItem(BaseModel):
    id: str
    created_at: datetime
    country: str
    model_requested: str
    primary_model: str
    input_mode: str
    input_date: str
    input_close: float
    target_date: str
    pred_log_return: float
    pred_pct_change: float
    close_next_pred: float
    spike_threshold: float
    risk_category: str
    risk_label_ui: str
    is_spike_predicted: bool
    scenario_note: Optional[str] = None
    latency_ms: float


class PredictionHistoryDetail(PredictionHistoryItem):
    input_open: float
    input_high: float
    input_low: float
    full_response: Dict[str, Any]


class PredictionHistoryListResponse(BaseModel):
    pagination: PaginationMeta
    items: List[PredictionHistoryItem]
