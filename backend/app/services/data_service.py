"""Service Data & EDA: memuat dataset historis, metadata 25 negara, dan agregasi perbandingan."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.state import AppState
from app.schemas.country import (
    ComparePoint,
    CountryCompareSeries,
    CountryHistoryResponse,
    CountryListResponse,
    CountrySummary,
    EDACompareResponse,
    EDAGlobalStats,
    EDASummaryResponse,
    OHLCBar,
)

EXTREME_INFLATION_THRESHOLD_PCT = 20.0


def _to_clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, str):
        val = val.replace("%", "").strip()
        if not val:
            return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(num) else num


def _to_clean_int(val: Any) -> Optional[int]:
    num = _to_clean_float(val)
    return None if num is None else int(round(num))


def load_eda_data(state: AppState, settings: Settings) -> None:
    """Memuat dan men-cache dataset historis 25 negara + metadata untuk akses O(1)."""
    raw_df = pd.read_csv(settings.country_csv, parse_dates=["date"])
    raw_df = raw_df.rename(columns=str.lower)
    raw_df = raw_df.dropna(subset=["close"]).copy()
    raw_df = raw_df.sort_values(["country", "date"]).reset_index(drop=True)

    # Metadata negara dari WLD_RTP_details
    details_map: Dict[str, Dict[str, Any]] = {}
    if settings.details_csv.exists():
        df_det = pd.read_csv(settings.details_csv)
        for _, row in df_det.iterrows():
            c_name = str(row["country"]).strip()
            details_map[c_name] = {
                "iso3": str(row["iso3"]).strip() if pd.notna(row.get("iso3")) else None,
                "currency": str(row["currency"]).strip() if pd.notna(row.get("currency")) else None,
                "components": str(row["components"]).strip() if pd.notna(row.get("components")) else None,
                "number_of_markets": _to_clean_int(row.get("number_of_markets_covered")),
                "number_of_food_items": _to_clean_int(row.get("number_of_food_items")),
                "index_confidence_score": _to_clean_float(row.get("index_confidence_score")),
                "average_annualized_food_inflation": _to_clean_float(
                    row.get("average_annualized_food_inflation")
                ),
                "average_annualized_food_volatility": _to_clean_float(
                    row.get("average_annualized_food_volatility")
                ),
            }

    # Profil negara tambahan dari evaluation/country_profile.csv
    profile_map: Dict[str, Dict[str, Any]] = {}
    profile_csv = settings.eval_dir / "country_profile.csv"
    if profile_csv.exists():
        df_prof = pd.read_csv(profile_csv)
        for _, row in df_prof.iterrows():
            c_name = str(row["country"]).strip()
            profile_map[c_name] = {
                "rata_chg_1m": _to_clean_float(row.get("rata_chg_1m")),
                "vol_rata2": _to_clean_float(row.get("vol_rata2")),
            }

    spike_thresholds = state.predictor.spike_thresholds if state.predictor is not None else {}
    valid_countries = (
        list(state.predictor.countries)
        if state.predictor is not None
        else sorted(raw_df["country"].unique().tolist())
    )

    history_by_country: Dict[str, pd.DataFrame] = {}
    country_lookup: Dict[str, str] = {}
    catalog: List[Dict[str, Any]] = []
    catalog_map: Dict[str, Dict[str, Any]] = {}

    for country in valid_countries:
        cdf = raw_df[raw_df["country"] == country].sort_values("date").reset_index(drop=True).copy()
        if cdf.empty:
            continue

        history_by_country[country] = cdf
        country_lookup[country.lower()] = country

        last_row = cdf.iloc[-1]
        det = details_map.get(country, {})
        prof = profile_map.get(country, {})

        spike_thr = float(spike_thresholds.get(country, 0.0))
        spike_thr_pct = round((math.exp(spike_thr) - 1.0) * 100.0, 4)

        avg_inf = det.get("average_annualized_food_inflation")
        avg_vol = det.get("average_annualized_food_volatility")
        iso3_val = det.get("iso3") or (
            str(last_row["iso3"]).strip() if "iso3" in cdf.columns and pd.notna(last_row.get("iso3")) else None
        )

        # Hitung rata-rata return bulanan (%)
        mom_pct_series = cdf["close"].pct_change().dropna() * 100.0
        avg_mom_pct = (
            round(float(mom_pct_series.mean()), 4)
            if not mom_pct_series.empty
            else (round(prof["rata_chg_1m"] * 100.0, 4) if prof.get("rata_chg_1m") is not None else None)
        )

        latest_ohlc = {
            "date": pd.Timestamp(last_row["date"]).strftime("%Y-%m-%d"),
            "open": round(float(last_row["open"]), 6),
            "high": round(float(last_row["high"]), 6),
            "low": round(float(last_row["low"]), 6),
            "close": round(float(last_row["close"]), 6),
            "inflation": _to_clean_float(last_row.get("inflation")),
        }

        summary = {
            "country": country,
            "iso3": iso3_val,
            "currency": det.get("currency"),
            "components": det.get("components"),
            "number_of_markets": det.get("number_of_markets"),
            "number_of_food_items": det.get("number_of_food_items"),
            "index_confidence_score": det.get("index_confidence_score"),
            "average_annualized_food_inflation": avg_inf,
            "average_annualized_food_volatility": avg_vol,
            "spike_threshold": round(spike_thr, 6),
            "spike_threshold_pct": spike_thr_pct,
            "is_extreme_inflation": bool(avg_inf is not None and avg_inf >= EXTREME_INFLATION_THRESHOLD_PCT),
            "observations_count": int(len(cdf)),
            "start_date": pd.Timestamp(cdf["date"].iloc[0]).strftime("%Y-%m-%d"),
            "end_date": pd.Timestamp(cdf["date"].iloc[-1]).strftime("%Y-%m-%d"),
            "min_close": round(float(cdf["close"].min()), 4),
            "max_close": round(float(cdf["close"].max()), 4),
            "mean_close": round(float(cdf["close"].mean()), 4),
            "avg_monthly_return_pct": avg_mom_pct,
            "latest_ohlc": latest_ohlc,
        }

        catalog.append(summary)
        catalog_map[country] = summary

    # Pre-compute statistik global EDA
    by_inflation = sorted(
        catalog,
        key=lambda c: c["average_annualized_food_inflation"]
        if c["average_annualized_food_inflation"] is not None
        else -1.0,
        reverse=True,
    )
    by_volatility = sorted(
        catalog,
        key=lambda c: c["average_annualized_food_volatility"]
        if c["average_annualized_food_volatility"] is not None
        else -1.0,
        reverse=True,
    )
    by_stability = sorted(
        [c for c in catalog if c["average_annualized_food_volatility"] is not None],
        key=lambda c: c["average_annualized_food_volatility"],
    )

    extreme_profiles = [c for c in by_inflation if c["is_extreme_inflation"]]

    state.history_df = raw_df
    state.history_by_country = history_by_country
    state.country_lookup = country_lookup
    state.countries_catalog = catalog
    state.countries_catalog_map = catalog_map
    state.eda_summary = {
        "global_stats": {
            "total_countries": len(catalog),
            "total_observations": int(len(raw_df)),
            "date_min": pd.Timestamp(raw_df["date"].min()).strftime("%Y-%m-%d"),
            "date_max": pd.Timestamp(raw_df["date"].max()).strftime("%Y-%m-%d"),
            "extreme_inflation_countries": [c["country"] for c in extreme_profiles],
            "highest_inflation_country": by_inflation[0]["country"] if by_inflation else "",
            "highest_volatility_country": by_volatility[0]["country"] if by_volatility else "",
            "most_stable_country": by_stability[0]["country"] if by_stability else "",
        },
        "by_volatility": by_volatility,
        "extreme_inflation_profiles": extreme_profiles,
    }


def resolve_country_name(state: AppState, raw_name: str) -> str:
    """Mencocokkan nama negara secara case-insensitive terhadap daftar 25 negara valid."""
    key = raw_name.strip().lower()
    canonical = state.country_lookup.get(key)
    if canonical is None:
        valid = ", ".join(sorted(state.countries_catalog_map.keys()))
        raise KeyError(
            f"Negara '{raw_name}' tidak ditemukan. Pilihan valid ({len(state.countries_catalog_map)} negara): {valid}"
        )
    return canonical


def list_countries(
    state: AppState,
    sort_by: str = "name",
    order: str = "asc",
) -> CountryListResponse:
    """Mengembalikan daftar 25 negara terurut sesuai parameter query."""
    reverse = order == "desc"

    def _sort_key(item: Dict[str, Any]):
        if sort_by == "inflation":
            return item["average_annualized_food_inflation"] if item["average_annualized_food_inflation"] is not None else -1e9
        if sort_by == "volatility":
            return item["average_annualized_food_volatility"] if item["average_annualized_food_volatility"] is not None else -1e9
        if sort_by == "spike_threshold":
            return item["spike_threshold"]
        return item["country"].lower()

    sorted_items = sorted(state.countries_catalog, key=_sort_key, reverse=reverse)
    return CountryListResponse(
        total=len(sorted_items),
        sort_by=sort_by,
        order=order,
        countries=[CountrySummary(**item) for item in sorted_items],
    )


def get_country_history(
    state: AppState,
    country: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    last_n_months: Optional[int] = None,
) -> CountryHistoryResponse:
    """Mengambil deret waktu OHLC historis untuk satu negara."""
    canonical = resolve_country_name(state, country)
    df = state.history_by_country[canonical]
    meta = state.countries_catalog_map[canonical]

    filtered = df
    if start_date:
        start_ts = pd.Timestamp(start_date)
        filtered = filtered[filtered["date"] >= start_ts]
    if end_date:
        end_ts = pd.Timestamp(end_date)
        filtered = filtered[filtered["date"] <= end_ts]
    if last_n_months is not None:
        filtered = filtered.tail(last_n_months)

    bars = [
        OHLCBar(
            date=pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            open=round(float(row["open"]), 6),
            high=round(float(row["high"]), 6),
            low=round(float(row["low"]), 6),
            close=round(float(row["close"]), 6),
            inflation=_to_clean_float(row.get("inflation")),
        )
        for _, row in filtered.iterrows()
    ]

    return CountryHistoryResponse(
        country=canonical,
        iso3=meta["iso3"],
        currency=meta["currency"],
        spike_threshold=meta["spike_threshold"],
        total_points=len(bars),
        start_date=bars[0].date if bars else None,
        end_date=bars[-1].date if bars else None,
        latest_ohlc=OHLCBar(**meta["latest_ohlc"]),
        history=bars,
    )


def get_eda_summary(state: AppState, top_volatile: int = 5) -> EDASummaryResponse:
    """Ringkasan statistik global 25 negara, highlight volatilitas & negara inflasi ekstrem."""
    eda = state.eda_summary
    return EDASummaryResponse(
        global_stats=EDAGlobalStats(**eda["global_stats"]),
        top_volatile_countries=[CountrySummary(**c) for c in eda["by_volatility"][:top_volatile]],
        extreme_inflation_profiles=[CountrySummary(**c) for c in eda["extreme_inflation_profiles"]],
        all_countries_profile=[CountrySummary(**c) for c in state.countries_catalog],
    )


def compare_countries(
    state: AppState,
    countries: List[str],
    metric: str = "normalized_100",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> EDACompareResponse:
    """Membandingkan tren harga atau return bulanan untuk 1 hingga 6 negara."""
    canonical_list: List[str] = []
    for raw in countries:
        c = resolve_country_name(state, raw)
        if c not in canonical_list:
            canonical_list.append(c)

    series_out: List[CountryCompareSeries] = []
    for canonical in canonical_list:
        df = state.history_by_country[canonical].copy()
        if start_date:
            df = df[df["date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["date"] <= pd.Timestamp(end_date)]

        meta = state.countries_catalog_map[canonical]
        points: List[ComparePoint] = []

        if not df.empty:
            if metric == "normalized_100":
                base_close = float(df["close"].iloc[0])
                values = (df["close"] / base_close * 100.0) if base_close > 0 else pd.Series([np.nan] * len(df))
            elif metric == "mom_pct":
                values = df["close"].pct_change() * 100.0
            else:
                values = df["close"]

            for (_, row), val in zip(df.iterrows(), values.tolist()):
                clean_val = _to_clean_float(val)
                points.append(
                    ComparePoint(
                        date=pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                        value=round(clean_val, 4) if clean_val is not None else None,
                        close=round(float(row["close"]), 6),
                    )
                )

        series_out.append(
            CountryCompareSeries(
                country=canonical,
                currency=meta["currency"],
                points=points,
            )
        )

    note = (
        "Nilai indeks Close berada dalam mata uang lokal masing-masing negara. "
        "Gunakan metric='normalized_100' atau 'mom_pct' untuk perbandingan lintas negara yang adil."
    )
    return EDACompareResponse(
        metric=metric,
        start_date=start_date,
        end_date=end_date,
        series=series_out,
        note=note,
    )
