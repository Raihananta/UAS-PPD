"""Pengujian validasi input ketat pada POST /api/v1/predict serta edge case negara ekstrem."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    "payload",
    [
        # Negara tidak valid
        {"country": "Wakanda", "model_name": "lr", "save_history": False},
        # Model tidak valid
        {"country": "Sudan", "model_name": "xgboost", "save_history": False},
        # Harga di bawah batas minimum 0.05
        {
            "country": "Sudan",
            "model_name": "lr",
            "latest_data": {"date": "2023-10-01", "open": 0.04, "high": 0.06, "low": 0.04, "close": 0.05},
            "save_history": False,
        },
        # Harga negatif
        {
            "country": "Sudan",
            "model_name": "lr",
            "latest_data": {"date": "2023-10-01", "open": -1.0, "high": 2.0, "low": -2.0, "close": 1.0},
            "save_history": False,
        },
        # Melanggar low <= close <= high
        {
            "country": "Sudan",
            "model_name": "lr",
            "latest_data": {"date": "2023-10-01", "open": 95.0, "high": 98.0, "low": 94.0, "close": 105.0},
            "save_history": False,
        },
        # Melanggar low <= open <= high
        {
            "country": "Sudan",
            "model_name": "lr",
            "latest_data": {"date": "2023-10-01", "open": 101.0, "high": 98.0, "low": 94.0, "close": 96.0},
            "save_history": False,
        },
        # Tanggal terlalu awal (riwayat < 13 bulan)
        {
            "country": "Afghanistan",
            "model_name": "lr",
            "latest_data": {"date": "2007-03-01", "open": 0.54, "high": 0.55, "low": 0.53, "close": 0.54},
            "save_history": False,
        },
    ],
)
def test_predict_rejects_invalid_inputs(client: TestClient, payload: dict) -> None:
    res = client.post("/api/v1/predict", json=payload)
    assert res.status_code == 422
    body = res.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.parametrize(
    "country",
    ["Sudan", "South Sudan", "Lebanon", "Syrian Arab Republic", "Iraq"],
)
def test_predict_handles_extreme_and_edge_case_countries(client: TestClient, country: str) -> None:
    res = client.post(
        "/api/v1/predict",
        json={"country": country, "model_name": "all", "save_history": False},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["country"] == country
    assert data["input_mode"] == "default_latest"
    assert data["primary_model"] == "lr"
    assert set(data["all_models"].keys()) == {"lr", "rf", "mlp"}
    assert len(data["recent_history"]) == 12
    assert data["prediction"]["risk_label_ui"] in {"Normal", "Waspada", "Risiko Tinggi"}
