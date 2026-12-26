"""Pydantic schemas for user dashboard and public statistics."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class MonthlyTrendPoint(BaseModel):
    month: str
    total: int
    authentic: int
    manipulated: int
    other: int


class RecentActivityItem(BaseModel):
    id: int
    media_type: str
    original_filename: str
    status: str
    prediction_label: str | None = None
    verdict_text: str | None = None
    confidence_score: float | None = None
    created_at: datetime


class UserDashboardStats(BaseModel):
    total_analyses: int
    image_analyses: int
    video_analyses: int
    audio_analyses: int = 0
    authentic_predictions: int
    manipulated_predictions: int
    pending_or_untrained: int
    total_reports: int
    monthly_trends: list[MonthlyTrendPoint]
    recent_activity: list[RecentActivityItem]


class PublicStatsResponse(BaseModel):
    total_registered_users: int
    total_analyses_completed: int
    total_images_uploaded: int
    total_videos_uploaded: int
    total_audio_uploaded: int = 0
    models_registered: int
    models_trained: int
