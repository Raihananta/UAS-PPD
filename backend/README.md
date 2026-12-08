# Backend FastAPI — Deteksi Risiko Lonjakan Harga Pangan (World Bank RTFP)

Backend REST API untuk **Early Warning System Risiko Lonjakan Harga Pangan Bulanan** pada 25 negara (2007–2023), terintegrasi langsung dengan modul ML Anggota 1 (`inference.py`, `artifacts/`, `data/`, `evaluation/`).

---

## Dokumentasi API Otomatis (Bawaan FastAPI)

FastAPI secara otomatis menyediakan dokumentasi interaktif dari kode & schema Pydantic tanpa perlu alat tambahan:

| Dokumentasi | URL Lokal | Kegunaan |
| --- | --- | --- |
| **Swagger UI** | `http://localhost:8000/docs` | Coba langsung semua endpoint (*Try it out*) dari browser lengkap dengan contoh payload |
| **ReDoc** | `http://localhost:8000/redoc` | Tampilan dokumentasi kontrak API rapi untuk referensi Anggota 3 (Frontend) |
| **OpenAPI JSON** | `http://localhost:8000/openapi.json` | Spesifikasi mesin OpenAPI 3.1 (bisa di-import ke Postman / Insomnia / TypeScript codegen) |

---

## Setup & Menjalankan Secara Lokal (Python 3.12)

Jalankan dari **root repositori** (`UAS/`):

```bash
# 1. Buat & aktifkan virtual environment Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependensi ML + Backend
pip install -r requirements.txt -r backend/requirements-backend.txt

# 3. (Opsional) Salin konfigurasi environment
cp backend/.env.example backend/.env

# 4. Jalankan server FastAPI (auto-reload untuk development)
uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
```

> **Catatan kompatibilitas `.pkl`:** Jika Anda memakai versi `scikit-learn` berbeda dari `requirements.txt`, jalankan `python train.py` sekali (~10–15 detik) agar seluruh artefak `.pkl` di `artifacts/` dibuat ulang secara identik (`random_state=42`).

---

## Menjalankan Pengujian (QA & Verifikasi Akurasi UTS)

```bash
PYTHONPATH=backend pytest backend/tests -v
```

Suite pengujian mencakup:
- Kesehatan sistem & warmup cache (25 negara, 3 model, 4.734 baris historis)
- Verifikasi akurasi terhadap angka acuan notebook UTS (`Afghanistan`, `Sudan`, `Cameroon` pada `2023-09-01`)
- Validasi ketat input OHLC (`>= 0.05`, `low <= open <= high`, `low <= close <= high`, negara invalid, negara volatilitas ekstrem & `Iraq`)
- Endpoint EDA, Evaluasi statis (`MAPE LR Test = 1.943%`), serta CRUD riwayat SQLite.

---

## Daftar Ringkas Endpoint (`/api/v1`)

| Method | Endpoint | Deskripsi |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Status server, model ML, cache, dan database |
| `GET` | `/api/v1/countries` | Daftar 25 negara + metadata + OHLC bulan terakhir |
| `GET` | `/api/v1/countries/{country}/history` | Deret waktu OHLC historis 1 negara |
| `GET` | `/api/v1/eda/summary` | Statistik agregat 25 negara & highlight inflasi ekstrem |
| `GET` | `/api/v1/eda/compare` | Perbandingan tren harga/return maks 6 negara |
| `POST` | `/api/v1/predict` | Prediksi 1 bulan ke depan (Quick Predict atau simulasi What-If, 1 model atau `all`) |
| `GET` | `/api/v1/predictions/history` | Daftar riwayat prediksi dari SQLite (filter + pagination) |
| `GET` | `/api/v1/predictions/history/{id}` | Detail 1 riwayat prediksi (termasuk semua 3 model jika `all`) |
| `DELETE` | `/api/v1/predictions/history/{id}` | Hapus 1 entri riwayat prediksi |
| `GET` | `/api/v1/evaluation/metrics` | Tabel MAE, RMSE, R², MAPE (Val & Test) vs Naive Baseline |
| `GET` | `/api/v1/evaluation/predictions` | Data *Actual vs Predicted* & statistik residual |
| `GET` | `/api/v1/evaluation/features` | Top-N fitur paling berpengaruh (LR coef / RF importance) |

---

## Menjalankan via Docker (Siap Deployment)

```bash
# Build image dari root repositori
docker build -f backend/Dockerfile -t food-price-backend .

# Jalankan container dengan persistent volume untuk SQLite
docker run -p 8000:8000 \
  -v "$(pwd)/backend/storage:/app/backend/storage" \
  food-price-backend
```

Untuk deployment cloud permanen (mis. Render Free / Hugging Face Spaces) agar riwayat tidak ter-reset saat container sleep, cukup set environment variable `DATABASE_URL` ke PostgreSQL (mis. Supabase / Neon).
