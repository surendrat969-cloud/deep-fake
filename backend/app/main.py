"""FastAPI application entrypoint with DB initialization, security headers, and rate limiting."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from sqlalchemy import inspect, text

import app.models  # noqa: F401
from app import __version__
from app.api.v1.health import health_check, readiness_check
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.limiter import SLOWAPI_AVAILABLE, limiter
from app.core.logging import configure_logging
from app.core.security import validate_secret_key
from app.db.base import Base
from app.db.seed import seed_database
from app.db.session import get_engine, get_session_factory

logger = logging.getLogger(__name__)


def _ensure_storage_directories() -> None:
    settings = get_settings()
    for rel in (
        "uploads/images",
        "uploads/videos",
        "uploads/audio",
        "frames",
        "heatmaps",
        "spectrograms",
        "reports",
    ):
        (settings.storage_path / rel).mkdir(parents=True, exist_ok=True)
    settings.ml_weights_path.mkdir(parents=True, exist_ok=True)


def _ensure_legacy_columns(engine) -> None:
    """Add new nullable columns to existing dev tables without destroying data."""
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    if "uploaded_images" in tables:
        existing_cols = {col["name"] for col in inspector.get_columns("uploaded_images")}
        col_type = "JSON" if engine.dialect.name == "sqlite" else "JSONB"
        with engine.begin() as conn:
            if "exif_metadata_json" not in existing_cols:
                conn.execute(
                    text(f"ALTER TABLE uploaded_images ADD COLUMN exif_metadata_json {col_type}")
                )
            if "forensic_metrics_json" not in existing_cols:
                conn.execute(
                    text(f"ALTER TABLE uploaded_images ADD COLUMN forensic_metrics_json {col_type}")
                )
    if "users" in tables:
        user_cols = {col["name"] for col in inspector.get_columns("users")}
        if "retention_days" not in user_cols:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE users ADD COLUMN retention_days INTEGER"))
    if "detection_results" in tables:
        det_cols = {col["name"] for col in inspector.get_columns("detection_results")}
        col_type = "JSON" if engine.dialect.name == "sqlite" else "JSONB"
        with engine.begin() as conn:
            if "audio_id" not in det_cols:
                conn.execute(text("ALTER TABLE detection_results ADD COLUMN audio_id INTEGER"))
            if "segment_results_json" not in det_cols:
                conn.execute(
                    text(f"ALTER TABLE detection_results ADD COLUMN segment_results_json {col_type}")
                )


def init_database() -> None:
    """Create tables if missing, apply safe additive columns, and seed roles & model registry."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    _ensure_legacy_columns(engine)
    session_local = get_session_factory()
    db = session_local()
    try:
        seed_database(db)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(debug=settings.debug)
    validate_secret_key(settings.secret_key, settings.is_production)
    _ensure_storage_directories()
    init_database()
    logger.info("Starting %s v%s (%s)", settings.app_name, __version__, settings.app_env)
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Full-stack API for detecting AI-generated and manipulated images and videos with "
            "Explainable AI (Grad-CAM, SHAP, Vision Transformer attention)."
        ),
        openapi_url=f"{settings.api_v1_prefix}/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    if SLOWAPI_AVAILABLE and limiter is not None:
        from slowapi import _rate_limit_exceeded_handler
        from slowapi.errors import RateLimitExceeded

        application.state.limiter = limiter
        application.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=r"^https://(deep-fa|deep-fake)[a-z0-9-]*\.vercel\.app$|^https://[a-z0-9-]+-surendrat969[a-z0-9-]*\.vercel\.app$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred."},
        )

    application.add_api_route("/health", health_check, methods=["GET"], tags=["Health"])
    application.add_api_route("/health/ready", readiness_check, methods=["GET"], tags=["Health"])
    application.include_router(api_router, prefix=settings.api_v1_prefix)

    return application


app = create_app()
