"""Verifikasi konsistensi angka prediksi backend terhadap angka acuan notebook UTS (README.md)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.state import app_state


@pytest.mark.parametrize(
    ("country", "expected_lr", "expected_rf", "expected_risk"),
    [
        ("Afghanistan", -0.00611, -0.00126, "Rendah"),
        ("Sudan", 0.04534, 0.04262, "Sedang"),
        ("Cameroon", -0.00732, -0.00091, "Rendah"),
    ],
)
def test_predict_matches_uts_reference_samples_2023_09_01(
    client: TestClient,
    country: str,
    expected_lr: float,
    expected_rf: float,
    expected_risk: str,
) -> None:
    df = app_state.history_by_country[country]
    row = df[df["date"] == "2023-09-01"].iloc[0]

    payload = {
        "country": country,
        "model_name": "all",
        "latest_data": {
            "date": "2023-09-01",
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        },
        "include_features": True,
        "save_history": False,
    }
    res = client.post("/api/v1/predict", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["target_date"] == "2023-10-01"
    assert data["input_mode"] == "what_if"
    assert data["engineered_features"] is not None
    assert len(data["engineered_features"]) == 18

    lr_pred = data["all_models"]["lr"]
    rf_pred = data["all_models"]["rf"]
    assert lr_pred["pred_log_return"] == pytest.approx(expected_lr, abs=1e-4)
    assert rf_pred["pred_log_return"] == pytest.approx(expected_rf, abs=1e-4)
    assert lr_pred["risk_category"] == expected_risk
    assert rf_pred["risk_category"] == expected_risk
