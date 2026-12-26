"""User dashboard and public landing page statistics endpoints (100% DB-backed)."""

from __future__ import annotations

from collections import defaultdict

from fastapi import APIRouter, Depends
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.entities import (
    DetectionResult,
    ModelInfo,
    Notification,
    Report,
    UploadedAudio,
    UploadedImage,
    UploadedVideo,
    User,
)
from app.schemas.admin import ModelInfoResponse
from app.schemas.dashboard import (
    MonthlyTrendPoint,
    PublicStatsResponse,
    RecentActivityItem,
    UserDashboardStats,
)
from app.services.serializers import serialize_model

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/public-stats", response_model=PublicStatsResponse)
def get_public_stats(db: Session = Depends(get_db)) -> PublicStatsResponse:
    """Real database counts shown on the landing page (no fabricated statistics)."""
    return PublicStatsResponse(
        total_registered_users=int(db.scalar(select(func.count(User.id))) or 0),
        total_analyses_completed=int(
            db.scalar(
                select(func.count(DetectionResult.id)).where(DetectionResult.status == "completed")
            )
            or 0
        ),
        total_images_uploaded=int(db.scalar(select(func.count(UploadedImage.id))) or 0),
        total_videos_uploaded=int(db.scalar(select(func.count(UploadedVideo.id))) or 0),
        total_audio_uploaded=int(db.scalar(select(func.count(UploadedAudio.id))) or 0),
        models_registered=int(db.scalar(select(func.count(ModelInfo.id))) or 0),
        models_trained=int(
            db.scalar(
                select(func.count(ModelInfo.id)).where(ModelInfo.training_status == "trained")
            )
            or 0
        ),
    )


@router.get("/models", response_model=list[ModelInfoResponse])
def list_available_models(db: Session = Depends(get_db)) -> list[ModelInfoResponse]:
    """List registered models and their honest training status."""
    models = db.scalars(select(ModelInfo).order_by(ModelInfo.is_active.desc(), ModelInfo.name)).all()
    return [serialize_model(m) for m in models]


@router.get("/user-stats", response_model=UserDashboardStats)
def get_user_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserDashboardStats:
    detections = (
        db.scalars(
            select(DetectionResult)
            .options(
                joinedload(DetectionResult.image),
                joinedload(DetectionResult.video),
                joinedload(DetectionResult.audio),
            )
            .where(DetectionResult.owner_id == current_user.id)
            .order_by(desc(DetectionResult.created_at))
        )
        .unique()
        .all()
    )

    image_count = sum(1 for d in detections if d.media_type == "image")
    video_count = sum(1 for d in detections if d.media_type == "video")
    audio_count = sum(1 for d in detections if d.media_type == "audio")
    authentic = sum(1 for d in detections if d.prediction_label == "real")
    manipulated = sum(1 for d in detections if d.prediction_label == "fake")
    other = len(detections) - authentic - manipulated
    total_reports = int(
        db.scalar(select(func.count(Report.id)).where(Report.owner_id == current_user.id)) or 0
    )

    buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "authentic": 0, "manipulated": 0, "other": 0}
    )
    for d in detections:
        month_key = d.created_at.strftime("%Y-%m") if d.created_at else "unknown"
        buckets[month_key]["total"] += 1
        if d.prediction_label == "real":
            buckets[month_key]["authentic"] += 1
        elif d.prediction_label == "fake":
            buckets[month_key]["manipulated"] += 1
        else:
            buckets[month_key]["other"] += 1

    trends = [
        MonthlyTrendPoint(month=m, **counts)
        for m, counts in sorted(buckets.items())
    ]

    recent = [
        RecentActivityItem(
            id=d.id,
            media_type=d.media_type,
            original_filename=(
                d.image.original_filename
                if d.image
                else (
                    d.video.original_filename
                    if d.video
                    else (d.audio.original_filename if d.audio else "unknown")
                )
            ),
            status=d.status,
            prediction_label=d.prediction_label,
            verdict_text=d.verdict_text,
            confidence_score=d.confidence_score,
            created_at=d.created_at,
        )
        for d in detections[:8]
    ]

    return UserDashboardStats(
        total_analyses=len(detections),
        image_analyses=image_count,
        video_analyses=video_count,
        audio_analyses=audio_count,
        authentic_predictions=authentic,
        manipulated_predictions=manipulated,
        pending_or_untrained=other,
        total_reports=total_reports,
        monthly_trends=trends,
        recent_activity=recent,
    )


@router.get("/notifications")
def list_notifications(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    items = db.scalars(
        select(Notification)
        .where(Notification.user_id == current_user.id)
        .order_by(desc(Notification.created_at))
        .limit(20)
    ).all()
    return [
        {
            "id": n.id,
            "title": n.title,
            "message": n.message,
            "category": n.category,
            "is_read": n.is_read,
            "created_at": n.created_at.isoformat(),
        }
        for n in items
    ]
