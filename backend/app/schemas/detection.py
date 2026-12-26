"""Pydantic schemas for image/video uploads, detections, frames, XAI, and reports."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ImageUploadResponse(BaseModel):
    id: int
    original_filename: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    width: int | None = None
    height: int | None = None
    faces_detected: int
    exif_metadata: dict[str, Any] | None = None
    forensic_metrics: dict[str, Any] | None = None
    created_at: datetime


class ImageForensicsResponse(BaseModel):
    image_id: int
    original_filename: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    width: int | None = None
    height: int | None = None
    faces_detected: int
    exif_metadata: dict[str, Any]
    forensic_metrics: dict[str, Any]
    ela_url: str | None = None
    face_boxes_url: str | None = None


class VideoUploadResponse(BaseModel):
    id: int
    original_filename: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    duration_seconds: float | None = None
    fps: float | None = None
    total_frames: int | None = None
    width: int | None = None
    height: int | None = None
    created_at: datetime


class AudioUploadResponse(BaseModel):
    id: int
    original_filename: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    duration_seconds: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    waveform_url: str | None = None
    spectrogram_url: str | None = None
    audio_features: dict[str, Any] | None = None
    created_at: datetime


class AnalyzeAudioRequest(BaseModel):
    model_name: str | None = Field(default=None, max_length=80)
    window_seconds: float = Field(default=4.0, ge=1.0, le=15.0)
    max_windows: int = Field(default=8, ge=1, le=20)


class AnalyzeImageRequest(BaseModel):
    model_name: str | None = Field(default=None, max_length=80)
    generate_gradcam: bool = True
    generate_shap: bool = False


class AnalyzeVideoRequest(BaseModel):
    model_name: str | None = Field(default=None, max_length=80)
    sample_interval_seconds: float = Field(default=1.0, ge=0.25, le=10.0)
    max_frames: int = Field(default=30, ge=1, le=120)


class GradCamExplanationResponse(BaseModel):
    id: int
    method: str
    target_layer: str
    heatmap_url: str
    overlay_url: str
    caveat_note: str
    created_at: datetime


class ShapExplanationResponse(BaseModel):
    id: int
    method: str
    plot_url: str | None = None
    feature_contributions: list[dict[str, Any]] | dict[str, Any] | None = None
    base_value: float | None = None
    caveat_note: str
    created_at: datetime


class FrameAnalysisResponse(BaseModel):
    id: int
    frame_index: int
    timestamp_ms: float
    frame_url: str
    faces_detected: int
    prediction_label: str | None = None
    confidence_score: float | None = None
    fake_probability: float | None = None
    is_suspicious: bool
    gradcam_url: str | None = None


class ReportResponse(BaseModel):
    id: int
    detection_id: int
    report_filename: str
    file_size_bytes: int
    download_url: str
    generated_at: datetime


class DetectionResultResponse(BaseModel):
    id: int
    media_type: str
    image_id: int | None = None
    video_id: int | None = None
    audio_id: int | None = None
    original_filename: str | None = None
    media_url: str | None = None
    model_name: str
    model_version: str
    status: str
    progress_percent: int
    prediction_label: str | None = None
    verdict_text: str | None = None
    confidence_score: float | None = None
    fake_probability: float | None = None
    real_probability: float | None = None
    faces_detected: int | None = None
    frames_extracted: int
    frames_analyzed: int
    suspicious_frames_count: int
    sample_interval_seconds: float | None = None
    summary: str | None = None
    limitations_note: str | None = None
    error_message: str | None = None
    inference_device: str | None = None
    inference_time_ms: float | None = None
    analyzed_at: datetime | None = None
    created_at: datetime
    gradcam_explanations: list[GradCamExplanationResponse] = []
    shap_explanations: list[ShapExplanationResponse] = []
    frames: list[FrameAnalysisResponse] = []
    reports: list[ReportResponse] = []
    exif_metadata: dict[str, Any] | None = None
    forensic_metrics: dict[str, Any] | None = None
    ela_url: str | None = None
    face_boxes_url: str | None = None
    audio_features: dict[str, Any] | None = None
    waveform_url: str | None = None
    spectrogram_url: str | None = None
    duration_seconds: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    segment_results: list[dict[str, Any]] | None = None


class DetectionListResponse(BaseModel):
    items: list[DetectionResultResponse]
    total: int
    page: int
    page_size: int
