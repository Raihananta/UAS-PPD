"""Router Countries: daftar 25 negara, profil, OHLC terakhir, dan deret waktu historis."""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Path, Query, status

from app.core.state import app_state
from app.schemas.common import ErrorResponse
from app.schemas.country import CountryHistoryResponse, CountryListResponse
from app.services import data_service

router = APIRouter(prefix="/countries", tags=["Countries"])


@router.get(
    "",
    response_model=CountryListResponse,
    summary="Daftar 25 negara valid beserta metadata, profil risiko, dan OHLC bulan terakhir",
)
def get_countries(
    sort_by: Literal["name", "inflation", "volatility", "spike_threshold"] = Query(
        default="name",
        description="Urutkan daftar negara berdasarkan nama, inflasi, volatilitas, atau ambang lonjakan.",
    ),
    order: Literal["asc", "desc"] = Query(
        default="asc",
        description="Arah pengurutan: asc atau desc.",
    ),
) -> CountryListResponse:
    return data_service.list_countries(app_state, sort_by=sort_by, order=order)


@router.get(
    "/{country}/history",
    response_model=CountryHistoryResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Riwayat OHLC bulanan (2007–2023) untuk satu negara",
)
def get_country_history(
    country: str = Path(..., description="Nama negara (case-insensitive, mis. 'Sudan' atau 'Afghanistan')"),
    start_date: Optional[date] = Query(default=None, description="Filter tanggal awal (YYYY-MM-DD)"),
    end_date: Optional[date] = Query(default=None, description="Filter tanggal akhir (YYYY-MM-DD)"),
    last_n_months: Optional[int] = Query(
        default=None,
        ge=1,
        le=300,
        description="Ambil N bulan terakhir saja (mis. 12, 36, atau 60).",
    ),
) -> CountryHistoryResponse:
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="start_date tidak boleh lebih besar dari end_date.",
        )
    try:
        return data_service.get_country_history(
            app_state,
            country=country,
            start_date=start_date.strftime("%Y-%m-%d") if start_date else None,
            end_date=end_date.strftime("%Y-%m-%d") if end_date else None,
            last_n_months=last_n_months,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
