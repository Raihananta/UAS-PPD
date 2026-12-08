"""ORM model tabel `prediction_logs` untuk menyimpan riwayat simulasi & prediksi."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import Boolean, DateTime, Float, Index, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class PredictionLog(Base):
    """Riwayat setiap eksekusi prediksi/simulasi yang diminta dengan `save_history=True`."""

    __tablename__ = "prediction_logs"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    country: Mapped[str] = mapped_column(String(100), nullable=False)
    model_requested: Mapped[str] = mapped_column(String(20), nullable=False)
    primary_model: Mapped[str] = mapped_column(String(20), nullable=False)
    input_mode: Mapped[str] = mapped_column(String(20), nullable=False)  # default_latest | what_if

    input_date: Mapped[str] = mapped_column(String(10), nullable=False)
    input_open: Mapped[float] = mapped_column(Float, nullable=False)
    input_high: Mapped[float] = mapped_column(Float, nullable=False)
    input_low: Mapped[float] = mapped_column(Float, nullable=False)
    input_close: Mapped[float] = mapped_column(Float, nullable=False)

    target_date: Mapped[str] = mapped_column(String(10), nullable=False)
    pred_log_return: Mapped[float] = mapped_column(Float, nullable=False)
    pred_pct_change: Mapped[float] = mapped_column(Float, nullable=False)
    close_next_pred: Mapped[float] = mapped_column(Float, nullable=False)
    spike_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(20), nullable=False)  # Rendah | Sedang | Tinggi
    is_spike_predicted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    scenario_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    full_response_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    __table_args__ = (
        Index("idx_prediction_logs_created_at", created_at.desc()),
        Index("idx_prediction_logs_country_created", country, created_at.desc()),
        Index("idx_prediction_logs_risk", risk_category),
    )
