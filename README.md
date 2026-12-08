# ML Pipeline & Model Packaging — Prediksi Harga Pangan (World Bank RTFP)

Repositori ini berisi pipeline Machine Learning modular, artefak model terlatih (`.pkl`), modul inference siap pakai, serta ringkasan hasil evaluasi (CSV/JSON) untuk aplikasi web prediksi indeks harga pangan bulanan pada 25 negara (World Bank Real-Time Food Prices).

## Struktur Folder

```text
.
├── config.py                  # Konfigurasi path, parameter split, fitur, dan hyperparameter model
├── preprocessing.py           # Cleaning, feature engineering (reusable), split kronologis, anti-leakage
├── train.py                   # Script training end-to-end & ekspor artefak + evaluasi
├── inference.py               # Modul inference siap pakai untuk di-import oleh Backend (Anggota 2)
├── requirements.txt           # Dependensi Python
├── data/
│   ├── WLD_RTFP_country_2023-10-02.csv   # Dataset historis bulanan 25 negara (2007–2023)
│   └── WLD_RTP_details_2023-10-02.csv    # Metadata tiap negara
├── artifacts/
│   ├── model_lr.pkl           # Linear Regression
│   ├── model_rf.pkl           # Random Forest (n_estimators=150, max_depth=15)
│   ├── model_mlp.pkl          # MLP Regressor (layers=(64,32), alpha=0.01, lr=0.001)
│   ├── scaler.pkl             # StandardScaler (fit hanya di data train)
│   ├── winsorize_bounds.pkl   # Batas winsorize 1%–99% train, urutan baku 43 fitur, ambang spike 25 negara
│   └── features.json          # Metadata fitur & daftar 25 negara valid (format JSON)
└── evaluation/
    ├── metrics_summary.csv / .json       # Tabel metrik Val & Test (Naive, LR, RF, MLP)
    ├── test_predictions.csv / .json      # Prediksi & residual test set (525 baris)
    ├── val_predictions.csv               # Prediksi validation set (575 baris)
    ├── feature_coefficients.csv / .json  # Koefisien LR & feature importance RF (43 fitur)
    └── country_profile.csv               # Profil 25 negara berbasis train + metadata
```

## Instalasi & Training Ulang

```bash
pip install -r requirements.txt
python train.py
```

> **Catatan kompatibilitas `.pkl`:** Jika versi `scikit-learn` pada lingkungan backend/server berbeda dari `requirements.txt`, cukup jalankan `python train.py` (~10–15 detik) untuk menghasilkan ulang seluruh artefak `.pkl` dengan hasil identik dan reproducible (`random_state=42`).

## Panduan Integrasi untuk Backend (Anggota 2)

### 1. Inisialisasi Predictor (sekali saat server start)

```python
from inference import FoodPricePredictor

predictor = FoodPricePredictor()  # memuat 3 model .pkl, scaler, winsorize_bounds, dan cache historis
valid_countries = predictor.countries  # daftar 25 negara valid untuk dropdown & validasi
```

### 2. Memanggil Prediksi (Input 1 Bulan Terbaru)

`inference.py` otomatis menggabungkan input 1 bulan terbaru dengan riwayat historis negara tersebut dari `data/WLD_RTFP_country_2023-10-02.csv`, membentuk 43 fitur baku (`chg_1m..12m`, `ret_lag1..3`, `ma_gap_3..12`, `vol_3..12`, `range_pct`, `intra_ret`, `month_sin/cos`, dan one-hot 25 negara), lalu melakukan clipping & scaling bebas leakage.

```python
hasil = predictor.predict(
    country="Sudan",
    latest_data={
        "date": "2023-10-01",
        "open": 94.0,
        "high": 98.5,
        "low": 93.2,
        "close": 96.0,
    },
    model_name="rf",  # pilihan: "lr", "rf", "mlp", atau "all"
)
```

> Jika backend ingin mengirim riwayat sendiri (≥ 13 bulan terakhir), `latest_data` juga dapat berupa `list[dict]` atau `pandas.DataFrame` dengan kolom `date, open, high, low, close`.

### 3. Contoh Format Output JSON (`model_name="rf"`)

```json
{
  "country": "Sudan",
  "latest_date": "2023-10-01",
  "target_date": "2023-11-01",
  "model": "rf",
  "pred_log_return": 0.0426,
  "pred_pct_change": 4.35,
  "close_current": 96.0,
  "close_next_pred": 100.18,
  "spike_threshold": 0.0569,
  "risk_category": "Sedang",
  "is_spike_predicted": false,
  "risk_description": "Waspada kenaikan moderat (...)",
  "engineered_features": { "...": 0.0 }
}
```

Kriteria **Kategori Risiko Lonjakan** berbasis ambang kuantil 80% (`spike_threshold`) per negara dari data train:
- **Tinggi** (`is_spike_predicted = True`): `pred_log_return >= spike_threshold` dan `> 0`
- **Sedang**: `0.5 * spike_threshold <= pred_log_return < spike_threshold` dan `> 0`
- **Rendah**: `pred_log_return < 0.5 * spike_threshold` atau `<= 0`

### 4. Data Halaman Evaluasi (Tanpa Retraining)

Backend cukup membaca file statis di folder `evaluation/`:
- `evaluation/metrics_summary.json` — tabel perbandingan MAE, RMSE, R², dan MAPE (Val & Test)
- `evaluation/test_predictions.json` — scatter *Actual vs Predicted*, distribusi residual, dan tren per negara
- `evaluation/feature_coefficients.json` — bar chart pengaruh fitur (koefisien LR & importance RF)
- `evaluation/country_profile.csv` — ringkasan profil 25 negara

## Ringkasan Evaluasi Model (Test Set: 2022-01 s/d 2023-09)

| Model | MAE (return) | RMSE (return) | R² | MAPE harga % |
|---|---:|---:|---:|---:|
| Naive Baseline | 0.02578 | 0.04032 | -0.1836 | 2.516 |
| Linear Regression | **0.01964** | **0.03143** | **0.2811** | **1.943** |
| Random Forest | 0.01999 | 0.03226 | 0.2424 | 1.973 |
| MLP | 0.02359 | 0.03573 | 0.0708 | 2.339 |
