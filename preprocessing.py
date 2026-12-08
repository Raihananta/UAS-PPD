"""Modul preprocessing dan feature engineering yang reusable untuk training & inference."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import (
    CLIP_QUANTILES,
    COUNTRIES_FILTER,
    COUNTRY_CSV,
    DETAILS_CSV,
    HORIZON_MONTHS,
    MIN_CLOSE,
    NUM_FEATURES,
    SPIKE_QUANTILE,
    TEMPORAL_FEATURES,
    TRAIN_END,
    VAL_END,
)


def load_raw_data(
    country_csv: Path | str = COUNTRY_CSV,
    countries: Optional[List[str]] = COUNTRIES_FILTER,
) -> pd.DataFrame:
    """Membaca dataset utama, membersihkan missing close di awal deret, dan validasi OHLC."""
    df = pd.read_csv(country_csv, parse_dates=["date"])
    df = df.rename(columns=str.lower)
    if "iso3" in df.columns:
        df = df.drop(columns=["iso3"])

    # Buang baris dengan close kosong (hanya di awal deret Cameroon & Lao PDR)
    df = df.dropna(subset=["close"]).copy()

    # Validasi konsistensi OHLC
    if not ((df["low"] <= df["close"]).all() and (df["close"] <= df["high"]).all()):
        raise ValueError("Data OHLC tidak konsisten: ditemukan baris yang melanggar Low <= Close <= High.")

    if countries is not None:
        df = df[df["country"].isin(countries)].copy()

    df = df.sort_values(["country", "date"]).reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Membentuk 16 fitur numerik (lag, rolling, OHLC) dan 2 fitur temporal siklik per negara.

    Fungsi ini sengaja tidak menyentuh target atau statistik global agar aman dipakai
    baik saat training maupun saat inference.
    """
    out = df.sort_values(["country", "date"]).reset_index(drop=True).copy()
    if "inflation" in out.columns:
        out = out.drop(columns=["inflation"])

    g_close = out.groupby("country")["close"]

    # Perubahan harga dibanding k bulan lalu (momentum)
    for k in [1, 2, 3, 6, 12]:
        out[f"chg_{k}m"] = out["close"] / g_close.shift(k) - 1

    # Lag perubahan bulanan (ret_lag1..3)
    g_mom = out.groupby("country")["chg_1m"]
    out["ret_lag1"] = g_mom.shift(1)
    out["ret_lag2"] = g_mom.shift(2)
    out["ret_lag3"] = g_mom.shift(3)

    # Rolling moving-average gap & volatilitas
    for w in [3, 6, 12]:
        out[f"ma_gap_{w}"] = out["close"] / g_close.transform(lambda s: s.rolling(w).mean()) - 1
        out[f"vol_{w}"] = g_mom.transform(lambda s: s.rolling(w).std())

    # Pergerakan intra-bulan dari OHLC
    out["range_pct"] = (out["high"] - out["low"]) / out["close"]
    out["intra_ret"] = out["close"] / out["open"] - 1

    # Fitur temporal siklik
    month = pd.to_datetime(out["date"]).dt.month
    out["month"] = month
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)

    return out


def add_targets(df: pd.DataFrame, horizon: int = HORIZON_MONTHS) -> pd.DataFrame:
    """Menambahkan kolom target close_raw, close_next, dan ret_next = ln(close_next / close)."""
    out = df.copy()
    g_close = out.groupby("country")["close"]
    out["close_raw"] = out["close"]
    out["close_next"] = g_close.shift(-horizon)
    out["ret_next"] = np.log(out["close_next"] / out["close"])
    return out


def filter_valid_rows(df: pd.DataFrame, min_close: float = MIN_CLOSE) -> pd.DataFrame:
    """Membuang baris yang belum lengkap (lag/rolling NaN, target NaN, atau harga < min_close)."""
    na_feat = df[NUM_FEATURES].isna().any(axis=1)
    na_tgt = df["ret_next"].isna()
    tiny = (df["close"] < min_close) | (df["close_next"] < min_close)
    return df[~(na_feat | na_tgt | tiny)].reset_index(drop=True)


def split_chronological(
    df: pd.DataFrame,
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
    horizon: int = HORIZON_MONTHS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Memisahkan data secara kronologis (Train / Val / Test) dengan gap sebesar horizon bulan."""
    gap = pd.DateOffset(months=horizon)
    t_end = pd.Timestamp(train_end)
    v_end = pd.Timestamp(val_end)

    train = df[df["date"] <= t_end - gap].copy()
    val = df[(df["date"] > t_end) & (df["date"] <= v_end - gap)].copy()
    test = df[df["date"] > v_end].copy()
    return train, val, test


def add_onehot_countries(df: pd.DataFrame, countries: List[str]) -> pd.DataFrame:
    """Menambahkan kolom one-hot encoding negara dengan urutan baku."""
    onehot_cols = [f"c_{c}" for c in countries]
    oh = (
        pd.get_dummies(df["country"], prefix="c")
        .reindex(columns=onehot_cols, fill_value=0)
        .astype(int)
    )
    return pd.concat([df.reset_index(drop=True), oh.reset_index(drop=True)], axis=1)


def build_country_profile(
    raw_train: pd.DataFrame,
    train_labeled: pd.DataFrame,
    details_csv: Path | str = DETAILS_CSV,
) -> pd.DataFrame:
    """Membuat profil 25 negara berbasis data train + metadata details (untuk clustering/analisis)."""
    df_det = pd.read_csv(details_csv)
    for col in ["average_annualized_food_inflation", "average_annualized_food_volatility"]:
        df_det[col] = pd.to_numeric(
            df_det[col].astype(str).str.replace("%", "", regex=False),
            errors="coerce",
        )

    profile = raw_train.groupby("country").agg(
        rata_chg_1m=("chg_1m", "mean"),
        vol_rata2=("vol_12", "mean"),
        chg_1m_maks=("chg_1m", "max"),
        persen_bulan_naik=("chg_1m", lambda s: (s > 0).mean()),
    )
    profile["rasio_spike_train"] = train_labeled.groupby("country")["spike"].mean()
    profile = profile.join(
        df_det.set_index("country")[
            [
                "average_annualized_food_inflation",
                "average_annualized_food_volatility",
                "index_confidence_score",
            ]
        ]
    )
    return profile.round(4)


def prepare_datasets(
    country_csv: Path | str = COUNTRY_CSV,
    details_csv: Path | str = DETAILS_CSV,
) -> Dict[str, object]:
    """Menjalankan seluruh pipeline preprocessing secara leak-free (fit hanya pada data train)."""
    df = load_raw_data(country_csv)
    df = engineer_features(df)
    df = add_targets(df, horizon=HORIZON_MONTHS)
    df = filter_valid_rows(df, min_close=MIN_CLOSE)

    countries = sorted(df["country"].unique().tolist())
    train, val, test = split_chronological(df, TRAIN_END, VAL_END, HORIZON_MONTHS)

    # Simpan salinan train sebelum scaling untuk profil negara
    raw_train = train.copy()

    # Label spike: ambang kuantil 80% per negara, dihitung HANYA dari train
    spike_thr = train.groupby("country")["ret_next"].quantile(SPIKE_QUANTILE).rename("spike_thr")
    for d in (train, val, test):
        d["spike_thr"] = d["country"].map(spike_thr)
        d["spike"] = ((d["ret_next"] >= d["spike_thr"]) & (d["ret_next"] > 0)).astype(int)

    # One-hot negara dengan urutan baku (25 kolom)
    train = add_onehot_countries(train, countries)
    val = add_onehot_countries(val, countries)
    test = add_onehot_countries(test, countries)

    # 1) Winsorize fitur numerik memakai persentil 1%-99% dari TRAIN
    lo = train[NUM_FEATURES].quantile(CLIP_QUANTILES[0])
    hi = train[NUM_FEATURES].quantile(CLIP_QUANTILES[1])
    for d in (train, val, test):
        d[NUM_FEATURES] = d[NUM_FEATURES].clip(lower=lo, upper=hi, axis=1)

    # 2) Target regresi versi di-clip (batas 1%-99% dari TRAIN). ret_next asli tetap utuh untuk evaluasi.
    t_lo = float(train["ret_next"].quantile(CLIP_QUANTILES[0]))
    t_hi = float(train["ret_next"].quantile(CLIP_QUANTILES[1]))
    for d in (train, val, test):
        d["ret_next_clip"] = d["ret_next"].clip(t_lo, t_hi)

    # 3) StandardScaler: fit HANYA di train
    scaler = StandardScaler().fit(train[NUM_FEATURES])
    for d in (train, val, test):
        d[NUM_FEATURES] = scaler.transform(d[NUM_FEATURES])

    features = NUM_FEATURES + TEMPORAL_FEATURES + [f"c_{c}" for c in countries]

    # Sanity checks (anti-leakage & integritas)
    assert len(features) == 43, f"Expected 43 features, got {len(features)}"
    for d in (train, val, test):
        assert d[features].isna().sum().sum() == 0, "Ditemukan NaN pada fitur!"
    assert train["date"].max() < val["date"].min() and val["date"].max() < test["date"].min()
    assert abs(train[NUM_FEATURES].mean().mean()) < 1e-8
    assert train["close_raw"].min() >= MIN_CLOSE
    assert not ({"ret_next", "ret_next_clip", "close_next", "close_raw", "spike"} & set(features))

    country_profile = None
    if Path(details_csv).exists():
        country_profile = build_country_profile(raw_train, train, details_csv)

    return {
        "train": train,
        "val": val,
        "test": test,
        "scaler": scaler,
        "winsorize_bounds": {
            "lo": lo.to_dict(),
            "hi": hi.to_dict(),
            "clip_quantiles": list(CLIP_QUANTILES),
            "num_features": list(NUM_FEATURES),
            "temporal_features": list(TEMPORAL_FEATURES),
            "countries": countries,
            "features": features,
            "spike_thresholds": spike_thr.to_dict(),
            "target_clip_bounds": {"lo": t_lo, "hi": t_hi},
            "horizon_months": HORIZON_MONTHS,
            "min_close": MIN_CLOSE,
            "train_end": TRAIN_END,
            "val_end": VAL_END,
        },
        "features": features,
        "countries": countries,
        "country_profile": country_profile,
    }
