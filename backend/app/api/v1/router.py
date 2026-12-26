"""Aggregate all API v1 routers."""

from fastapi import APIRouter

from app.api.v1 import (
    admin,
    audio,
    auth,
    benchmarks,
    bulk,
    cases,
    dashboard,
    detections,
    health,
    images,
    multimodal,
    provenance,
    robustness,
    videos,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(images.router)
api_router.include_router(videos.router)
api_router.include_router(audio.router)
api_router.include_router(multimodal.router)
api_router.include_router(provenance.router)
api_router.include_router(benchmarks.router)
api_router.include_router(robustness.router)
api_router.include_router(cases.router)
api_router.include_router(bulk.router)
api_router.include_router(detections.router)
api_router.include_router(dashboard.router)
api_router.include_router(admin.router)
