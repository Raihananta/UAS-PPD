"""Konfigurasi terpusat backend FastAPI dan resolusi path ke root repositori ML."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

# Path absolut ke root repositori (tempat inference.py, artifacts/, data/, evaluation/ berada)
REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
DEFAULT_STORAGE_DIR = BACKEND_DIR / "storage"

# Pastikan modul Anggota 1 (config.py, preprocessing.py, inference.py) selalu dapat di-import
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class Settings(BaseSettings):
    """Konfigurasi aplikasi yang dapat di-override lewat environment variables atau .env."""

    APP_NAME: str = "Food Price Spike Early Warning API"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = f"sqlite:///{(DEFAULT_STORAGE_DIR / 'app.db').as_posix()}"
    CORS_ORIGINS: str = (
        "http://localhost:3000,http://localhost:5173,"
        "http://127.0.0.1:3000,http://127.0.0.1:5173,http://127.0.0.1:5500"
    )
    DEFAULT_MODEL: str = "lr"

    model_config = SettingsConfigDict(
        env_file=(str(BACKEND_DIR / ".env"), str(REPO_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> List[str]:
        raw = self.CORS_ORIGINS.strip()
        if raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def resolved_database_url(self) -> str:
        """Resolve relative SQLite path terhadap REPO_ROOT agar konsisten dari direktori mana pun."""
        url = self.DATABASE_URL.strip()
        if url.startswith("sqlite:///./"):
            rel_path = url.removeprefix("sqlite:///./")
            abs_path = (REPO_ROOT / rel_path).resolve()
            return f"sqlite:///{abs_path.as_posix()}"
        return url

    @property
    def artifacts_dir(self) -> Path:
        return REPO_ROOT / "artifacts"

    @property
    def data_dir(self) -> Path:
        return REPO_ROOT / "data"

    @property
    def eval_dir(self) -> Path:
        return REPO_ROOT / "evaluation"

    @property
    def country_csv(self) -> Path:
        return self.data_dir / "WLD_RTFP_country_2023-10-02.csv"

    @property
    def details_csv(self) -> Path:
        return self.data_dir / "WLD_RTP_details_2023-10-02.csv"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
