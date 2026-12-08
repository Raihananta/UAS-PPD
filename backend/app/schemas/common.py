"""Schema umum: error envelope, health status, dan metadata pagination."""

from __future__ import annotations

from datetime import datetime
from typing import Any, List, Optional

from pydantic import BaseModel, Field


class ErrorDetailItem(BaseModel):
    field: str = Field(..., description="Nama field atau lokasi kesalahan")
    reason: str = Field(..., description="Penjelasan ringkas penyebab kesalahan")


class ErrorPayload(BaseModel):
    code: str = Field(..., examples=["VALIDATION_ERROR"])
    message: str = Field(..., examples=["Input tidak valid."])
    details: List[ErrorDetailItem] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorPayload


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    app_name: str
    version: str
    models_loaded: List[str] = Field(..., examples=[["lr", "rf", "mlp"]])
    countries_count: int = Field(..., examples=[25])
    historical_rows: int = Field(..., examples=[4734])
    database_connected: bool = True
    loaded_at: Optional[datetime] = None


class DeleteResponse(BaseModel):
    deleted: bool = True
    id: str
    message: str


class PaginationMeta(BaseModel):
    total: int
    limit: int
    offset: int
    has_more: bool
