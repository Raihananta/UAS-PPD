"""Entrypoint aplikasi FastAPI — Deteksi Risiko Lonjakan Harga Pangan (World Bank RTFP)."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.database import init_db
from app.core.state import app_state
from app.routers import countries, eda, evaluation, health, predict
from app.services import data_service, eval_service, ml_service

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("food_price_api")

OPENAPI_TAGS = [
    {
        "name": "System",
        "description": "Status kesehatan server, artefak model ML, cache dataset, dan koneksi database.",
    },
    {
        "name": "Countries",
        "description": "Daftar 25 negara World Bank RTFP beserta profil, OHLC terakhir, dan riwayat bulanan (2007–2023).",
    },
    {
        "name": "EDA",
        "description": "Eksplorasi data agregat, highlight negara berinflasi ekstrem, dan perbandingan lintas negara.",
    },
    {
        "name": "Prediction & History",
        "description": "Prediksi 1 bulan ke depan (Quick Predict & What-If Simulation) serta riwayat simulasi tersimpan di SQLite.",
    },
    {
        "name": "Evaluation",
        "description": "Evaluasi model statis (tabel metrik Val/Test, Actual vs Predicted, distribusi residual, top fitur) tanpa retraining.",
    },
]

API_DESCRIPTION = """
Backend REST API untuk **Early Warning System Risiko Lonjakan Harga Pangan Bulanan** berbasis dataset **World Bank Real-Time Food Prices (RTFP)** (25 negara, 2007–2023).

### Fitur Utama API
- **Eksplorasi Data (EDA):** Tren historis indeks harga pangan `Close` & OHLC untuk 25 negara serta perbandingan negara berinflasi ekstrem (`Sudan`, `South Sudan`, `Lebanon`, `Syrian Arab Republic`).
- **Prediksi & Simulasi *What-If* (1 Bulan ke Depan):** Mendukung *Quick Predict* (otomatis memakai OHLC bulan terakhir negara) maupun modifikasi OHLC bulan berjalan dengan 3 model (`lr`, `rf`, `mlp`, atau `all`).
- **Riwayat Prediksi (SQLite):** Menyimpan log simulasi untuk penelusuran ulang selama sesi analisis/demo.
- **Evaluasi Model:** Menyajikan metrik perbandingan vs *Naive Baseline*, data *Actual vs Predicted*, residual, serta 15 fitur paling berpengaruh langsung dari cache evaluasi tanpa retraining.

### Dokumentasi Interaktif Bawaan FastAPI
- **Swagger UI:** `/docs`
- **ReDoc:** `/redoc`
- **OpenAPI JSON Schema:** `/openapi.json`
"""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warmup artefak ML, dataset EDA, evaluasi statis, dan inisialisasi database saat server start."""
    t0 = time.perf_counter()
    logger.info("Memulai inisialisasi backend %s v%s...", settings.APP_NAME, settings.APP_VERSION)

    init_db()
    ml_service.load_predictor(app_state, settings)
    data_service.load_eda_data(app_state, settings)
    eval_service.load_evaluation_cache(app_state, settings)
    app_state.mark_loaded()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "Warmup selesai dalam %.1f ms (negara=%d, baris historis=%d, model=%s).",
        elapsed_ms,
        len(app_state.countries_catalog),
        len(app_state.history_df) if app_state.history_df is not None else 0,
        list(app_state.predictor.models.keys()) if app_state.predictor else [],
    )
    yield
    logger.info("Server backend berhenti dengan bersih.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    summary="REST API Early Warning System Risiko Lonjakan Harga Pangan Bulanan (World Bank RTFP)",
    description=API_DESCRIPTION,
    openapi_tags=OPENAPI_TAGS,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# CORS untuk integrasi dengan Frontend terpisah (React / Next.js / HTML)
allow_origins = settings.cors_origins_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=("*" not in allow_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """Menambahkan X-Request-ID dan X-Process-Time-Ms pada setiap response."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


def _error_json(
    status_code: int,
    code: str,
    message: str,
    details: List[Dict[str, Any]] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or [],
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        loc_parts = [str(p) for p in err.get("loc", []) if p != "body"]
        field_name = ".".join(loc_parts) if loc_parts else "request"
        details.append({"field": field_name, "reason": str(err.get("msg", "Input tidak valid"))})
    first_reason = details[0]["reason"] if details else "Input tidak valid."
    return _error_json(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        code="VALIDATION_ERROR",
        message=first_reason,
        details=details,
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    code_map = {
        400: "BAD_REQUEST",
        404: "NOT_FOUND",
        422: "VALIDATION_ERROR",
        503: "SERVICE_UNAVAILABLE",
    }
    return _error_json(
        status_code=exc.status_code,
        code=code_map.get(exc.status_code, f"HTTP_{exc.status_code}"),
        message=str(exc.detail),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled server error: %s", exc)
    return _error_json(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="INTERNAL_SERVER_ERROR",
        message="Terjadi kesalahan internal pada server.",
    )


# Root & shortcut health endpoint
@app.get("/", tags=["System"], summary="Informasi ringkas API & tautan dokumentasi")
def root_info() -> Dict[str, Any]:
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "docs": {
            "swagger_ui": "/docs",
            "redoc": "/redoc",
            "openapi_json": "/openapi.json",
        },
        "health": "/api/v1/health",
    }


# Registrasi seluruh router versi v1
API_V1_PREFIX = "/api/v1"
app.include_router(health.router, prefix=API_V1_PREFIX)
app.include_router(countries.router, prefix=API_V1_PREFIX)
app.include_router(eda.router, prefix=API_V1_PREFIX)
app.include_router(predict.router, prefix=API_V1_PREFIX)
app.include_router(evaluation.router, prefix=API_V1_PREFIX)
