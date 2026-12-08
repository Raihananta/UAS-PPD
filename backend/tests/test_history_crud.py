"""Pengujian penyimpanan, filter, detail, dan penghapusan riwayat prediksi di SQLite."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_prediction_history_crud_lifecycle(client: TestClient) -> None:
    # 1. Buat prediksi dengan save_history=True
    create_res = client.post(
        "/api/v1/predict",
        json={
            "country": "Sudan",
            "model_name": "all",
            "scenario_note": "Skenario uji riwayat Sudan",
            "save_history": True,
        },
    )
    assert create_res.status_code == 200
    created = create_res.json()
    pred_id = created["prediction_id"]
    assert pred_id is not None

    # 2. Pastikan muncul di list riwayat dengan filter negara
    list_res = client.get("/api/v1/predictions/history?country=sudan&limit=10&offset=0")
    assert list_res.status_code == 200
    list_data = list_res.json()
    assert list_data["pagination"]["total"] >= 1
    ids = [item["id"] for item in list_data["items"]]
    assert pred_id in ids

    # 3. Ambil detail lengkap berdasarkan UUID (harus memuat semua 3 model di full_response)
    detail_res = client.get(f"/api/v1/predictions/history/{pred_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["id"] == pred_id
    assert detail["scenario_note"] == "Skenario uji riwayat Sudan"
    assert set(detail["full_response"]["all_models"].keys()) == {"lr", "rf", "mlp"}

    # 4. Hapus entri riwayat
    del_res = client.delete(f"/api/v1/predictions/history/{pred_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    # 5. Pastikan sudah tidak ditemukan
    missing_res = client.get(f"/api/v1/predictions/history/{pred_id}")
    assert missing_res.status_code == 404
