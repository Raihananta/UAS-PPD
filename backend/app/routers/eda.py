"""Router EDA: statistik agregat 25 negara & perbandingan volatilitas/tren lintas negara."""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, status

from app.core.state import app_state
from app.schemas.common import ErrorResponse
from app.schemas.country import EDACompareResponse, EDASummaryResponse
from app.services import data_service

router = APIRouter(prefix="/eda", tags=["EDA"])


@router.get(
    "/summary",
    response_model=EDASummaryResponse,
    summary="Ringkasan statistik EDA 25 negara & highlight negara berinflasi ekstrem",
)
def get_eda_summary(
    top_volatile: int = Query(
        default=5,
        ge=1,
        le=25,
        description="Jumlah negara teratas berdasarkan volatilitas pangan tahunan.",
    ),
) -> EDASummaryResponse:
    return data_service.get_eda_summary(app_state, top_volatile=top_volatile)


@router.get(
    "/compare",
    response_model=EDACompareResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Perbandingan tren harga/return antar beberapa negara (maks 6 negara)",
)
def compare_countries(
    countries: str = Query(
        ...,
        description="Daftar nama negara dipisahkan koma, maks 6 negara (contoh: 'Sudan,Lebanon,Cameroon').",
        examples=["Sudan,Lebanon,Cameroon"],
    ),
    metric: Literal["close", "normalized_100", "mom_pct"] = Query(
        default="normalized_100",
        description="Metrik perbandingan: 'normalized_100' (rekomendasi lintas mata uang), 'mom_pct' (% bulanan), atau 'close'.",
    ),
    start_date: Optional[date] = Query(default=None, description="Filter tanggal awal (YYYY-MM-DD)"),
    end_date: Optional[date] = Query(default=None, description="Filter tanggal akhir (YYYY-MM-DD)"),
) -> EDACompareResponse:
    country_list = [c.strip() for c in countries.split(",") if c.strip()]
    if not country_list:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Parameter 'countries' harus berisi minimal 1 nama negara.",
        )
    if len(country_list) > 6:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Maksimal 6 negara dapat dibandingkan sekaligus.",
        )
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="start_date tidak boleh lebih besar dari end_date.",
        )

    try:
        return data_service.compare_countries(
            app_state,
            countries=country_list,
            metric=metric,
            start_date=start_date.strftime("%Y-%m-%d") if start_date else None,
            end_date=end_date.strftime("%Y-%m-%d") if end_date else None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
