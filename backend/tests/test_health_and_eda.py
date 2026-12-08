"""Pengujian endpoint System, Countries, EDA, dan Evaluation."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_root_and_docs_endpoints(client: TestClient) -> None:
    root = client.get("/")
    assert root.status_code == 200
    body = root.json()
    assert body["docs"]["swagger_ui"] == "/docs"
    assert body["docs"]["redoc"] == "/redoc"
    assert body["docs"]["openapi_json"] == "/openapi.json"

    # Pastikan dokumentasi Swagger & OpenAPI bawaan FastAPI aktif
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "/api/v1/predict" in openapi.json()["paths"]


def test_health_check(client: TestClient) -> None:
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert set(data["models_loaded"]) == {"lr", "rf", "mlp"}
    assert data["countries_count"] == 25
    assert data["historical_rows"] == 4734
    assert data["database_connected"] is True
    assert "X-Request-ID" in res.headers
    assert "X-Process-Time-Ms" in res.headers


def test_countries_list_and_sorting(client: TestClient) -> None:
    res = client.get("/api/v1/countries?sort_by=inflation&order=desc")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 25
    assert data["countries"][0]["country"] == "Sudan"
    assert data["countries"][0]["latest_ohlc"]["date"] == "2023-10-01"


def test_country_history_and_filters(client: TestClient) -> None:
    res = client.get("/api/v1/countries/sudan/history?last_n_months=12")
    assert res.status_code == 200
    data = res.json()
    assert data["country"] == "Sudan"
    assert data["total_points"] == 12
    assert data["history"][-1]["date"] == "2023-10-01"

    not_found = client.get("/api/v1/countries/Atlantis/history")
    assert not_found.status_code == 404
    assert not_found.json()["error"]["code"] == "NOT_FOUND"


def test_eda_summary_and_compare(client: TestClient) -> None:
    summary = client.get("/api/v1/eda/summary?top_volatile=5")
    assert summary.status_code == 200
    s_data = summary.json()
    assert s_data["global_stats"]["total_countries"] == 25
    assert "Sudan" in s_data["global_stats"]["extreme_inflation_countries"]
    assert len(s_data["top_volatile_countries"]) == 5

    compare = client.get("/api/v1/eda/compare?countries=Sudan,Lebanon,Cameroon&metric=normalized_100&start_date=2022-01-01")
    assert compare.status_code == 200
    c_data = compare.json()
    assert len(c_data["series"]) == 3
    assert c_data["series"][0]["points"][0]["value"] == 100.0

    too_many = client.get("/api/v1/eda/compare?countries=Sudan,Lebanon,Cameroon,Iraq,Mali,Chad,Haiti")
    assert too_many.status_code == 422


def test_evaluation_endpoints_match_uts_metrics(client: TestClient) -> None:
    metrics = client.get("/api/v1/evaluation/metrics?split=Test")
    assert metrics.status_code == 200
    m_data = metrics.json()
    test_rows = {r["model"]: r for r in m_data["splits"]["Test"]}
    assert round(test_rows["Linear Regression"]["mape_price_pct"], 3) == 1.943
    assert round(test_rows["Random Forest"]["mape_price_pct"], 3) == 1.973
    assert round(test_rows["Naive Baseline"]["mape_price_pct"], 3) == 2.516

    preds = client.get("/api/v1/evaluation/predictions?split=test&country=Sudan&model=lr")
    assert preds.status_code == 200
    p_data = preds.json()
    assert p_data["country_filter"] == "Sudan"
    assert p_data["total_rows"] > 0
    assert "lr" in p_data["residual_summary"]

    feats = client.get("/api/v1/evaluation/features?top_n=15&sort_by=lr")
    assert feats.status_code == 200
    f_data = feats.json()
    assert len(f_data["features"]) == 15
    assert f_data["total_features"] == 43
