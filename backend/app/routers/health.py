"""Router System & Health Check."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import check_db_health, get_db
from app.core.state import app_state
from app.schemas.common import HealthResponse

router = APIRouter(tags=["System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Cek kesehatan server, model ML, cache dataset, dan database",
)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    db_ok = False
    try:
        db_ok = check_db_health(db)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Koneksi database gagal: {exc}",
        ) from exc

    if not app_state.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model ML atau cache data belum selesai dimuat.",
        )

    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        models_loaded=list(app_state.predictor.models.keys()) if app_state.predictor else [],
        countries_count=len(app_state.countries_catalog),
        historical_rows=int(len(app_state.history_df)) if app_state.history_df is not None else 0,
        database_connected=db_ok,
        loaded_at=app_state.loaded_at,
    )
