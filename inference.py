"""Modul inference siap pakai untuk prediksi harga pangan bulan depan (World Bank RTFP).

Mendukung dua pola input:
1. Input 1 bulan terbaru (dict dengan key: date, open, high, low, close) + otomatis mengambil
   riwayat historis negara tersebut dari dataset referensi untuk membentuk fitur lag 12 bulan.
2. Input riwayat lengkap (>= 13 bulan terakhir) dalam bentuk DataFrame atau list of dict.

Seluruh clipping (winsorize 1%-99%), scaling (StandardScaler), urutan 43 fitur, dan ambang
risiko lonjakan (kuantil 80% per negara) diambil dari artefak hasil fit data TRAIN sehingga
bebas data leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd

from config import ARTIFACTS_DIR, COUNTRY_CSV, MODEL_SPECS
from preprocessing import add_onehot_countries, engineer_features, load_raw_data

# Minimal jumlah baris bulanan untuk menghitung vol_12 (rolling 12 std dari chg_1m yang butuh lag 1)
MIN_HISTORY_ROWS = 13

_MODEL_ALIASES = {
    "lr": "lr",
    "linear": "lr",
    "linear regression": "lr",
    "rf": "rf",
    "random forest": "rf",
    "mlp": "mlp",
    "neural network": "mlp",
    "all": "all",
}


def classify_spike_risk(pred_log_return: float, spike_threshold: float) -> Dict[str, Any]:
    """Mengelompokkan risiko lonjakan harga berdasarkan ambang kuantil 80% data train negara."""
    is_spike = bool(pred_log_return >= spike_threshold and pred_log_return > 0)
    if is_spike:
        return {
            "risk_category": "Tinggi",
            "is_spike_predicted": True,
            "risk_description": (
                f"Potensi lonjakan harga (prediksi return {pred_log_return:.4f} "
                f">= ambang lonjakan negara {spike_threshold:.4f})."
            ),
        }
    if pred_log_return > 0 and pred_log_return >= 0.5 * spike_threshold:
        return {
            "risk_category": "Sedang",
            "is_spike_predicted": False,
            "risk_description": (
                f"Waspada kenaikan moderat (prediksi return {pred_log_return:.4f}, "
                f"di atas 50% ambang lonjakan {spike_threshold:.4f})."
            ),
        }
    return {
        "risk_category": "Rendah",
        "is_spike_predicted": False,
        "risk_description": (
            f"Relatif stabil atau menurun (prediksi return {pred_log_return:.4f}, "
            f"jauh di bawah ambang lonjakan {spike_threshold:.4f})."
        ),
    }


class FoodPricePredictor:
    """Wrapper inference yang memuat artefak .pkl sekali dan siap dipanggil berulang kali."""

    def __init__(
        self,
        artifacts_dir: Path | str = ARTIFACTS_DIR,
        history_csv: Optional[Path | str] = COUNTRY_CSV,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.history_csv = Path(history_csv) if history_csv is not None else None

        self.models: Dict[str, Any] = {
            spec["key"]: joblib.load(self.artifacts_dir / spec["filename"])
            for spec in MODEL_SPECS.values()
        }
        self.scaler = joblib.load(self.artifacts_dir / "scaler.pkl")
        self.bounds: Dict[str, Any] = joblib.load(self.artifacts_dir / "winsorize_bounds.pkl")

        self.num_features: List[str] = list(self.bounds["num_features"])
        self.features: List[str] = list(self.bounds["features"])
        self.countries: List[str] = list(self.bounds["countries"])
        self.spike_thresholds: Dict[str, float] = dict(self.bounds["spike_thresholds"])
        self.lo = pd.Series(self.bounds["lo"])[self.num_features]
        self.hi = pd.Series(self.bounds["hi"])[self.num_features]

        self._history_cache: Optional[pd.DataFrame] = None

    def _get_default_history(self) -> pd.DataFrame:
        if self._history_cache is None:
            if self.history_csv is None or not self.history_csv.exists():
                raise FileNotFoundError(
                    "File riwayat historis tidak ditemukan. Berikan minimal 13 bulan data "
                    "atau pastikan `history_csv` valid."
                )
            self._history_cache = load_raw_data(self.history_csv)
        return self._history_cache

    def _normalize_input_df(
        self,
        country: str,
        latest_data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
        history_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Menggabungkan input terbaru dengan riwayat historis bila diperlukan."""
        if country not in self.countries:
            raise ValueError(
                f"Negara '{country}' tidak dikenali. Pilihan valid ({len(self.countries)} negara): "
                f"{', '.join(self.countries)}"
            )

        if isinstance(latest_data, dict):
            in_df = pd.DataFrame([latest_data])
        elif isinstance(latest_data, list):
            in_df = pd.DataFrame(latest_data)
        elif isinstance(latest_data, pd.DataFrame):
            in_df = latest_data.copy()
        else:
            raise TypeError("`latest_data` harus berupa dict, list of dict, atau pandas DataFrame.")

        in_df = in_df.rename(columns=str.lower)
        required_cols = {"date", "open", "high", "low", "close"}
        missing = required_cols - set(in_df.columns)
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan pada input: {sorted(missing)}")

        in_df["country"] = country
        in_df["date"] = pd.to_datetime(in_df["date"])
        for col in ["open", "high", "low", "close"]:
            in_df[col] = pd.to_numeric(in_df[col], errors="raise")

        if not ((in_df["low"] <= in_df["close"]).all() and (in_df["close"] <= in_df["high"]).all()):
            raise ValueError("Input OHLC tidak valid: pastikan low <= close <= high.")

        in_df = in_df[["country", "date", "open", "high", "low", "close"]].sort_values("date")

        if len(in_df) < MIN_HISTORY_ROWS:
            base_hist = history_df.copy() if history_df is not None else self._get_default_history()
            base_hist = base_hist.rename(columns=str.lower)
            base_hist["date"] = pd.to_datetime(base_hist["date"])
            country_hist = base_hist[base_hist["country"] == country][
                ["country", "date", "open", "high", "low", "close"]
            ].copy()

            # Ambil hanya riwayat sebelum/hingga tanggal terbaru input agar tidak bocor ke masa depan
            max_input_date = in_df["date"].max()
            country_hist = country_hist[country_hist["date"] <= max_input_date]

            combined = (
                pd.concat([country_hist, in_df], ignore_index=True)
                .drop_duplicates(subset=["country", "date"], keep="last")
                .sort_values("date")
                .reset_index(drop=True)
            )
        else:
            combined = (
                in_df.drop_duplicates(subset=["country", "date"], keep="last")
                .sort_values("date")
                .reset_index(drop=True)
            )

        if len(combined) < MIN_HISTORY_ROWS:
            raise ValueError(
                f"Riwayat untuk '{country}' hanya {len(combined)} bulan. "
                f"Minimal dibutuhkan {MIN_HISTORY_ROWS} bulan berurutan untuk menghitung fitur lag 12 bulan."
            )

        return combined

    def build_feature_vector(
        self,
        country: str,
        latest_data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
        history_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Membentuk 1 baris vektor 43 fitur ter-clip dan ter-scale untuk bulan terbaru."""
        combined = self._normalize_input_df(country, latest_data, history_df=history_df)
        feat_df = engineer_features(combined)

        # Ambil baris paling akhir (bulan terbaru yang ingin diprediksi bulan depannya)
        latest_row = feat_df.iloc[[-1]].copy()
        if latest_row[self.num_features].isna().any().any():
            nan_cols = latest_row[self.num_features].columns[latest_row[self.num_features].isna().iloc[0]].tolist()
            raise ValueError(f"Fitur lag masih mengandung NaN pada kolom: {nan_cols}")

        raw_features_dict = {col: float(latest_row[col].iloc[0]) for col in self.num_features + ["month_sin", "month_cos"]}

        # One-hot 25 negara sesuai urutan baku
        latest_row = add_onehot_countries(latest_row, self.countries)

        # Clipping (winsorize persentil 1%-99% dari train) & StandardScaler (dari train)
        latest_row[self.num_features] = latest_row[self.num_features].clip(
            lower=self.lo, upper=self.hi, axis=1
        )
        latest_row[self.num_features] = self.scaler.transform(latest_row[self.num_features])

        X_latest = latest_row[self.features]
        return {
            "X": X_latest,
            "latest_date": pd.Timestamp(combined["date"].iloc[-1]),
            "close_current": float(combined["close"].iloc[-1]),
            "raw_features": raw_features_dict,
        }

    def predict(
        self,
        country: str,
        latest_data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
        model_name: str = "rf",
        history_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Memprediksi log-return, harga bulan depan, dan kategori risiko lonjakan."""
        key = _MODEL_ALIASES.get(model_name.strip().lower())
        if key is None:
            raise ValueError(f"Model '{model_name}' tidak valid. Gunakan: 'lr', 'rf', 'mlp', atau 'all'.")

        prepared = self.build_feature_vector(country, latest_data, history_df=history_df)
        X_latest = prepared["X"]
        close_current = prepared["close_current"]
        latest_date = prepared["latest_date"]
        next_month_date = latest_date + pd.DateOffset(months=int(self.bounds["horizon_months"]))
        spike_thr = float(self.spike_thresholds[country])

        def _predict_single(m_key: str) -> Dict[str, Any]:
            pred_ret = float(self.models[m_key].predict(X_latest)[0])
            pred_price = float(close_current * np.exp(pred_ret))
            pct_change = float((np.exp(pred_ret) - 1.0) * 100.0)
            risk_info = classify_spike_risk(pred_ret, spike_thr)
            return {
                "model": m_key,
                "pred_log_return": pred_ret,
                "pred_pct_change": pct_change,
                "close_current": close_current,
                "close_next_pred": pred_price,
                "spike_threshold": spike_thr,
                **risk_info,
            }

        if key == "all":
            return {
                "country": country,
                "latest_date": latest_date.strftime("%Y-%m-%d"),
                "target_date": next_month_date.strftime("%Y-%m-%d"),
                "close_current": close_current,
                "spike_threshold": spike_thr,
                "predictions": {m_key: _predict_single(m_key) for m_key in ["lr", "rf", "mlp"]},
                "engineered_features": prepared["raw_features"],
            }

        result = _predict_single(key)
        return {
            "country": country,
            "latest_date": latest_date.strftime("%Y-%m-%d"),
            "target_date": next_month_date.strftime("%Y-%m-%d"),
            **result,
            "engineered_features": prepared["raw_features"],
        }


_DEFAULT_PREDICTOR: Optional[FoodPricePredictor] = None


def predict_next_month(
    country: str,
    latest_data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
    model_name: str = "rf",
    history_df: Optional[pd.DataFrame] = None,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Fungsi siap pakai untuk prediksi 1 bulan ke depan tanpa perlu inisialisasi class manual."""
    global _DEFAULT_PREDICTOR
    if _DEFAULT_PREDICTOR is None or Path(artifacts_dir) != _DEFAULT_PREDICTOR.artifacts_dir:
        _DEFAULT_PREDICTOR = FoodPricePredictor(artifacts_dir=artifacts_dir)
    return _DEFAULT_PREDICTOR.predict(
        country=country,
        latest_data=latest_data,
        model_name=model_name,
        history_df=history_df,
    )


if __name__ == "__main__":
    import json

    sample_input = {
        "date": "2023-10-01",
        "open": 1.15,
        "high": 1.20,
        "low": 1.12,
        "close": 1.18,
    }
    output = predict_next_month(country="Afghanistan", latest_data=sample_input, model_name="all")
    print(json.dumps(output, indent=2))
