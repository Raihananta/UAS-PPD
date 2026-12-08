"""Schema Pydantic untuk modul Countries & Eksplorasi Data (EDA)."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class OHLCBar(BaseModel):
    date: str = Field(..., description="Tanggal observasi bulanan (YYYY-MM-DD)", examples=["2023-10-01"])
    open: float = Field(..., examples=[94.0])
    high: float = Field(..., examples=[98.5])
    low: float = Field(..., examples=[93.2])
    close: float = Field(..., examples=[96.0])
    inflation: Optional[float] = Field(None, description="Inflasi YoY (%) dari dataset jika tersedia")


class CountrySummary(BaseModel):
    country: str = Field(..., examples=["Sudan"])
    iso3: Optional[str] = Field(None, examples=["SDN"])
    currency: Optional[str] = Field(None, examples=["SDG"])
    components: Optional[str] = Field(None, description="Daftar komoditas pangan penyusun indeks negara")
    number_of_markets: Optional[int] = None
    number_of_food_items: Optional[int] = None
    index_confidence_score: Optional[float] = None
    average_annualized_food_inflation: Optional[float] = Field(
        None, description="Rata-rata inflasi pangan tahunan (%)"
    )
    average_annualized_food_volatility: Optional[float] = Field(
        None, description="Rata-rata volatilitas pangan tahunan (%)"
    )
    spike_threshold: float = Field(..., description="Ambang batas log-return lonjakan (kuantil 80% data train)")
    spike_threshold_pct: float = Field(..., description="Ambang lonjakan dalam persen (%)")
    is_extreme_inflation: bool = Field(
        ..., description="True jika rata-rata inflasi tahunan >= 20% (mis. Sudan, Lebanon, South Sudan, Syria)"
    )
    observations_count: int
    start_date: str
    end_date: str
    min_close: float
    max_close: float
    mean_close: float
    avg_monthly_return_pct: Optional[float] = None
    latest_ohlc: OHLCBar


class CountryListResponse(BaseModel):
    total: int
    sort_by: str
    order: str
    countries: List[CountrySummary]


class CountryHistoryResponse(BaseModel):
    country: str
    iso3: Optional[str] = None
    currency: Optional[str] = None
    spike_threshold: float
    total_points: int
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    latest_ohlc: OHLCBar
    history: List[OHLCBar]


class EDAGlobalStats(BaseModel):
    total_countries: int
    total_observations: int
    date_min: str
    date_max: str
    extreme_inflation_countries: List[str]
    highest_inflation_country: str
    highest_volatility_country: str
    most_stable_country: str


class EDASummaryResponse(BaseModel):
    global_stats: EDAGlobalStats
    top_volatile_countries: List[CountrySummary]
    extreme_inflation_profiles: List[CountrySummary]
    all_countries_profile: List[CountrySummary]


class ComparePoint(BaseModel):
    date: str
    value: Optional[float] = None
    close: float


class CountryCompareSeries(BaseModel):
    country: str
    currency: Optional[str] = None
    points: List[ComparePoint]


class EDACompareResponse(BaseModel):
    metric: str = Field(..., description="close | normalized_100 | mom_pct")
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    series: List[CountryCompareSeries]
    note: str
