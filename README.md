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

## Panduan Handoff per Anggota Tim

### Untuk Anggota 2 — Backend, Data Service & Validasi

#### 1. Inisialisasi Predictor (sekali saat server start)

```python
from inference import FoodPricePredictor

predictor = FoodPricePredictor()  # memuat 3 model .pkl, scaler, winsorize_bounds, dan cache historis
valid_countries = predictor.countries  # daftar 25 negara valid untuk dropdown & validasi
```

#### 2. Memanggil Prediksi (Input 1 Bulan Terbaru)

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

#### 3. Aturan Validasi Input yang Perlu Diterapkan di Backend
- `country`: wajib ada di `predictor.countries` (atau `artifacts/features.json["countries"]`).
- `open`, `high`, `low`, `close`: numerik `> 0`, dan wajib memenuhi `low <= close <= high` (serta `low <= open <= high`).
- `date`: format tanggal valid (`YYYY-MM-DD`).
- `model_name`: salah satu dari `"lr"`, `"rf"`, `"mlp"`, atau `"all"`.

#### 4. Data Halaman Evaluasi (Tanpa Retraining)

Backend cukup membaca file statis di folder `evaluation/` (bisa di-cache di memori):
- `evaluation/metrics_summary.json` — tabel perbandingan MAE, RMSE, R², dan MAPE (Val & Test).
- `evaluation/test_predictions.json` — data scatter *Actual vs Predicted*, distribusi residual, dan tren per negara.
- `evaluation/feature_coefficients.json` — koefisien Linear Regression & feature importance Random Forest (43 fitur).
- `evaluation/country_profile.csv` — ringkasan profil 25 negara.

---

### Untuk Anggota 3 — Frontend, UI/UX & Visualisasi

#### 1. Struktur Output JSON Prediksi (`model_name="rf"`)

Field yang diterima frontend dari endpoint prediksi:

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

> Jika form memakai `model_name="all"`, hasil ketiga model tersedia di dalam key `predictions["lr"]`, `predictions["rf"]`, dan `predictions["mlp"]` untuk dibandingkan berdampingan.

#### 2. Panduan Komponen UI & Visualisasi
- **Form Simulasi Prediksi:** dropdown 25 negara (`artifacts/features.json["countries"]`), pilihan model (`Linear Regression`, `Random Forest`, `MLP`, atau `Semua Model`), serta input tanggal dan harga `Open`, `High`, `Low`, `Close`.
- **Indikator Risiko Lonjakan (`risk_category`):**
  - **Tinggi** (merah, `is_spike_predicted = true`): `pred_log_return >= spike_threshold` dan `> 0`
  - **Sedang** (kuning/oranye): `0.5 * spike_threshold <= pred_log_return < spike_threshold` dan `> 0`
  - **Rendah** (hijau): `pred_log_return < 0.5 * spike_threshold` atau `<= 0`
- **Halaman Evaluasi (dari folder `evaluation/`):**
  - Tabel metrik & bar chart MAE/MAPE → `metrics_summary.json`
  - Scatter *Actual vs Predicted* & histogram residual → `test_predictions.json` (kolom `ret_next`, `pred_lr/rf/mlp`, `residual_lr/rf/mlp`, `close_next`, `close_pred_lr/rf/mlp`)
  - Bar chart 15 fitur paling berpengaruh → `feature_coefficients.json` (urutkan berdasarkan `abs_lr_coefficient` atau `rf_importance`)
- **Catatan satuan harga:** nilai `Close` adalah indeks harga pangan dalam mata uang masing-masing negara (bukan USD), sehingga grafik perbandingan antar negara sebaiknya memakai persentase perubahan (`pred_pct_change` / `ret_next`) atau skala log.

---

### Untuk Anggota 4 — QA, Deployment, Dokumentasi & Demo

#### 1. Checklist Pengujian Akurasi (QA Web vs Notebook UTS)
- Jalankan `python inference.py` untuk memastikan modul inference berjalan tanpa error.
- Cocokkan tabel metrik di halaman Evaluasi web dengan angka acuan berikut (identik dengan notebook UTS, `Train=3.175`, `Val=575`, `Test=525`, `43` fitur):

| Split | Model | MAE (return) | RMSE (return) | R² | MAPE harga % |
|---|---|---:|---:|---:|---:|
| Val | Naive Baseline | 0.02950 | 0.04664 | -0.2128 | 2.866 |
| Val | Linear Regression | 0.02331 | 0.03656 | 0.2550 | 2.294 |
| Val | Random Forest | 0.02277 | 0.03574 | 0.2879 | 2.239 |
| Val | MLP | 0.02667 | 0.03981 | 0.1164 | 2.636 |
| Test | Naive Baseline | 0.02578 | 0.04032 | -0.1836 | 2.516 |
| Test | Linear Regression | **0.01964** | **0.03143** | **0.2811** | **1.943** |
| Test | Random Forest | 0.01999 | 0.03226 | 0.2424 | 1.973 |
| Test | MLP | 0.02359 | 0.03573 | 0.0708 | 2.339 |

- **Kasus uji konsistensi (sampel `2023-09-01` di test set):**
  - `Afghanistan` (`close=1.42`) → LR `-0.00611`, RF `-0.00126`, Risiko `Rendah`
  - `Sudan` (`close=94.22`) → LR `+0.04534`, RF `+0.04262`, Risiko `Sedang`
  - `Cameroon` (`close=1.27`) → LR `-0.00732`, RF `-0.00091`, Risiko `Rendah`

#### 2. Catatan Deployment Online
- Ukuran artefak aman untuk GitHub tanpa Git LFS (file terbesar `artifacts/model_rf.pkl` ~11,6 MB).
- Pastikan folder `artifacts/`, `evaluation/`, dan `data/` ikut ter-deploy bersama kode backend.
- Jika platform deployment (Render/Railway/Streamlit Cloud/Vercel) memakai versi `scikit-learn` yang berbeda dengan `requirements.txt` sehingga muncul error/warning saat load `.pkl`, tambahkan perintah `python train.py` pada tahap *build command* agar seluruh `.pkl` di-generate ulang sesuai versi server.
