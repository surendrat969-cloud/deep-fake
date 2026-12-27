"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


def _load_dotenv_file(env_path: Path) -> None:
    """Minimal .env loader used when python-dotenv is not installed."""
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


# Load backend/.env if present
_BACKEND_DIR = Path(__file__).resolve().parents[2]
_load_dotenv_file(_BACKEND_DIR / ".env")


class Settings(BaseModel):
    """Typed application settings."""

    app_name: str = Field(
        default_factory=lambda: os.getenv("APP_NAME", "Explainable Deepfake Detection System")
    )
    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    debug: bool = Field(default_factory=lambda: _parse_bool(os.getenv("DEBUG"), default=True))
    secret_key: str = Field(
        default_factory=lambda: os.getenv(
            "SECRET_KEY", "dev-only-insecure-secret-key-replace-in-production"
        )
    )
    api_v1_prefix: str = Field(default_factory=lambda: os.getenv("API_V1_PREFIX", "/api/v1"))
    cors_origins: list[str] = Field(
        default_factory=lambda: _parse_csv(
            os.getenv("CORS_ORIGINS"),
            [
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:3000",
                "https://deep-fa.vercel.app",
            ],
        )
    )

    # Database
    database_url: str = Field(
        default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./deepfake_dev.db")
    )

    # Redis & Celery
    redis_url: str = Field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    celery_broker_url: str = Field(
        default_factory=lambda: os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
    )
    celery_result_backend: str = Field(
        default_factory=lambda: os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
    )

    # JWT
    jwt_algorithm: str = Field(default_factory=lambda: os.getenv("JWT_ALGORITHM", "HS256"))
    access_token_expire_minutes: int = Field(
        default_factory=lambda: int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
    )
    refresh_token_expire_days: int = Field(
        default_factory=lambda: int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))
    )

    # Storage & Limits
    storage_dir: str = Field(
        default_factory=lambda: os.getenv("STORAGE_DIR", str(_BACKEND_DIR.parent / "storage"))
    )
    max_image_size_mb: int = Field(default_factory=lambda: int(os.getenv("MAX_IMAGE_SIZE_MB", "15")))
    max_video_size_mb: int = Field(default_factory=lambda: int(os.getenv("MAX_VIDEO_SIZE_MB", "100")))
    max_audio_size_mb: int = Field(default_factory=lambda: int(os.getenv("MAX_AUDIO_SIZE_MB", "25")))
    max_audio_duration_seconds: float = Field(
        default_factory=lambda: float(os.getenv("MAX_AUDIO_DURATION_SECONDS", "300"))
    )

    # ML Configuration
    ml_weights_dir: str = Field(
        default_factory=lambda: os.getenv("ML_WEIGHTS_DIR", str(_BACKEND_DIR.parent / "ml" / "weights"))
    )
    active_image_model: str = Field(
        default_factory=lambda: os.getenv("ACTIVE_IMAGE_MODEL", "vit_deepfake_dima806")
    )
    active_video_frame_model: str = Field(
        default_factory=lambda: os.getenv("ACTIVE_VIDEO_FRAME_MODEL", "vit_deepfake_dima806")
    )
    active_audio_model: str = Field(
        default_factory=lambda: os.getenv("ACTIVE_AUDIO_MODEL", "wav2vec2_asvspoof")
    )
    allow_gpu: bool = Field(default_factory=lambda: _parse_bool(os.getenv("ALLOW_GPU"), default=True))

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @property
    def storage_path(self) -> Path:
        return Path(self.storage_dir).resolve()

    @property
    def ml_weights_path(self) -> Path:
        return Path(self.ml_weights_dir).resolve()

    @property
    def database_backend(self) -> str:
        if self.database_url.startswith(("postgresql", "postgres://")):
            return "postgresql"
        if self.database_url.startswith("sqlite"):
            return "sqlite"
        return "other"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
