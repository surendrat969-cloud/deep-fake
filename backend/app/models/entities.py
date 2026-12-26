"""Complete 13-table SQLAlchemy 2.0 relational schema for the platform."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Role(Base):
    __tablename__ = "roles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    users: Mapped[list[User]] = relationship("User", back_populates="role")


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    organization: Mapped[str | None] = mapped_column(String(120), nullable=True)
    bio: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    retention_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    role_id: Mapped[int] = mapped_column(ForeignKey("roles.id"), nullable=False, index=True)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    role: Mapped[Role] = relationship("Role", back_populates="users")
    images: Mapped[list[UploadedImage]] = relationship(
        "UploadedImage", back_populates="owner", cascade="all, delete-orphan"
    )
    videos: Mapped[list[UploadedVideo]] = relationship(
        "UploadedVideo", back_populates="owner", cascade="all, delete-orphan"
    )
    audios: Mapped[list[UploadedAudio]] = relationship(
        "UploadedAudio", back_populates="owner", cascade="all, delete-orphan"
    )
    detections: Mapped[list[DetectionResult]] = relationship(
        "DetectionResult", back_populates="owner", cascade="all, delete-orphan"
    )
    reports: Mapped[list[Report]] = relationship(
        "Report", back_populates="owner", cascade="all, delete-orphan"
    )
    notifications: Mapped[list[Notification]] = relationship(
        "Notification", back_populates="user", cascade="all, delete-orphan"
    )


class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelInfo(Base):
    __tablename__ = "model_registry"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_name_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    architecture: Mapped[str] = mapped_column(String(80), nullable=False)
    version: Mapped[str] = mapped_column(String(40), nullable=False, default="1.0.0")
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    weights_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    dataset_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    training_status: Mapped[str] = mapped_column(
        String(40), nullable=False, default="not_trained"
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    supports_gradcam: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    supports_shap: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    supports_attention: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    metrics_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    trained_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    detections: Mapped[list[DetectionResult]] = relationship(
        "DetectionResult", back_populates="model"
    )


class UploadedImage(Base):
    __tablename__ = "uploaded_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_filename: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    faces_detected: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    exif_metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    forensic_metrics_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    owner: Mapped[User] = relationship("User", back_populates="images")
    detections: Mapped[list[DetectionResult]] = relationship(
        "DetectionResult", back_populates="image", cascade="all, delete-orphan"
    )


class UploadedVideo(Base):
    __tablename__ = "uploaded_videos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_filename: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    owner: Mapped[User] = relationship("User", back_populates="videos")
    detections: Mapped[list[DetectionResult]] = relationship(
        "DetectionResult", back_populates="video", cascade="all, delete-orphan"
    )


class UploadedAudio(Base):
    __tablename__ = "uploaded_audio"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_filename: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    waveform_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    spectrogram_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    audio_features_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    owner: Mapped[User] = relationship("User", back_populates="audios")
    detections: Mapped[list[DetectionResult]] = relationship(
        "DetectionResult", back_populates="audio", cascade="all, delete-orphan"
    )


class DetectionResult(Base):
    __tablename__ = "detection_results"
    __table_args__ = (
        Index("ix_detection_owner_created", "owner_id", "created_at"),
        Index("ix_detection_media_status", "media_type", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    media_type: Mapped[str] = mapped_column(String(16), nullable=False)
    image_id: Mapped[int | None] = mapped_column(
        ForeignKey("uploaded_images.id", ondelete="CASCADE"), nullable=True, index=True
    )
    video_id: Mapped[int | None] = mapped_column(
        ForeignKey("uploaded_videos.id", ondelete="CASCADE"), nullable=True, index=True
    )
    audio_id: Mapped[int | None] = mapped_column(
        ForeignKey("uploaded_audio.id", ondelete="CASCADE"), nullable=True, index=True
    )
    model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_registry.id", ondelete="SET NULL"), nullable=True, index=True
    )
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    model_version: Mapped[str] = mapped_column(String(40), nullable=False, default="1.0.0")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    celery_task_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    progress_percent: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    prediction_label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    verdict_text: Mapped[str | None] = mapped_column(String(120), nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    fake_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    real_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    frames_extracted: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    frames_analyzed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    suspicious_frames_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    sample_interval_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    segment_results_json: Mapped[list | dict | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    limitations_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    inference_device: Mapped[str | None] = mapped_column(String(40), nullable=True)
    inference_time_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    analyzed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    owner: Mapped[User] = relationship("User", back_populates="detections")
    image: Mapped[UploadedImage | None] = relationship("UploadedImage", back_populates="detections")
    video: Mapped[UploadedVideo | None] = relationship("UploadedVideo", back_populates="detections")
    audio: Mapped[UploadedAudio | None] = relationship("UploadedAudio", back_populates="detections")
    model: Mapped[ModelInfo | None] = relationship("ModelInfo", back_populates="detections")
    frames: Mapped[list[FrameAnalysis]] = relationship(
        "FrameAnalysis", back_populates="detection", cascade="all, delete-orphan"
    )
    gradcam_explanations: Mapped[list[GradCamExplanation]] = relationship(
        "GradCamExplanation", back_populates="detection", cascade="all, delete-orphan"
    )
    shap_explanations: Mapped[list[ShapExplanation]] = relationship(
        "ShapExplanation", back_populates="detection", cascade="all, delete-orphan"
    )
    reports: Mapped[list[Report]] = relationship(
        "Report", back_populates="detection", cascade="all, delete-orphan"
    )


class FrameAnalysis(Base):
    __tablename__ = "frame_analyses"
    __table_args__ = (Index("ix_frame_detection_idx", "detection_id", "frame_index"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    detection_id: Mapped[int] = mapped_column(
        ForeignKey("detection_results.id", ondelete="CASCADE"), nullable=False, index=True
    )
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_ms: Mapped[float] = mapped_column(Float, nullable=False)
    frame_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    faces_detected: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    prediction_label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    fake_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_suspicious: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    gradcam_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    detection: Mapped[DetectionResult] = relationship("DetectionResult", back_populates="frames")


class GradCamExplanation(Base):
    __tablename__ = "gradcam_explanations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    detection_id: Mapped[int] = mapped_column(
        ForeignKey("detection_results.id", ondelete="CASCADE"), nullable=False, index=True
    )
    frame_analysis_id: Mapped[int | None] = mapped_column(
        ForeignKey("frame_analyses.id", ondelete="CASCADE"), nullable=True
    )
    method: Mapped[str] = mapped_column(String(40), nullable=False, default="gradcam")
    target_layer: Mapped[str] = mapped_column(String(120), nullable=False)
    heatmap_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    overlay_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    caveat_note: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    detection: Mapped[DetectionResult] = relationship(
        "DetectionResult", back_populates="gradcam_explanations"
    )


class ShapExplanation(Base):
    __tablename__ = "shap_explanations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    detection_id: Mapped[int] = mapped_column(
        ForeignKey("detection_results.id", ondelete="CASCADE"), nullable=False, index=True
    )
    method: Mapped[str] = mapped_column(String(64), nullable=False, default="shap_partition")
    plot_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    feature_contributions_json: Mapped[list | dict | None] = mapped_column(JSON, nullable=True)
    base_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    caveat_note: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    detection: Mapped[DetectionResult] = relationship(
        "DetectionResult", back_populates="shap_explanations"
    )


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    detection_id: Mapped[int] = mapped_column(
        ForeignKey("detection_results.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    report_filename: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    detection: Mapped[DetectionResult] = relationship("DetectionResult", back_populates="reports")
    owner: Mapped[User] = relationship("User", back_populates="reports")


class Notification(Base):
    __tablename__ = "notifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(120), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="info", nullable=False)
    is_read: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship("User", back_populates="notifications")


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_action_created", "action", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    actor_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    actor_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    action: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    resource_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="success", nullable=False)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Phase 20: Multimodal Deepfake Detection ---
class MultimodalAnalysis(Base):
    __tablename__ = "multimodal_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)  # video_with_audio | image_plus_audio | single
    video_id: Mapped[int | None] = mapped_column(ForeignKey("uploaded_videos.id", ondelete="SET NULL"), nullable=True)
    image_id: Mapped[int | None] = mapped_column(ForeignKey("uploaded_images.id", ondelete="SET NULL"), nullable=True)
    audio_id: Mapped[int | None] = mapped_column(ForeignKey("uploaded_audio.id", ondelete="SET NULL"), nullable=True)
    visual_detection_id: Mapped[int | None] = mapped_column(ForeignKey("detection_results.id", ondelete="SET NULL"), nullable=True)
    audio_detection_id: Mapped[int | None] = mapped_column(ForeignKey("detection_results.id", ondelete="SET NULL"), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    fusion_method: Mapped[str] = mapped_column(String(80), default="weighted_probability_fusion", nullable=False)
    visual_weight: Mapped[float] = mapped_column(Float, default=0.6, nullable=False)
    audio_weight: Mapped[float] = mapped_column(Float, default=0.4, nullable=False)
    combined_fake_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    combined_real_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    prediction_label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    verdict_text: Mapped[str | None] = mapped_column(String(140), nullable=True)
    av_consistency: Mapped[str | None] = mapped_column(String(40), nullable=True)  # consistent | inconsistent | single_modality
    details_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    limitations_note: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Phase 21: Media Authenticity & Provenance Verification ---
class ProvenanceCheck(Base):
    __tablename__ = "provenance_checks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    media_format: Mapped[str] = mapped_column(String(32), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    credential_status: Mapped[str] = mapped_column(String(32), nullable=False)  # valid | invalid | unavailable | unsupported
    c2pa_detected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    signature_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    details_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Phase 22: Advanced Model Benchmark Testing ---
class BenchmarkExperiment(Base):
    __tablename__ = "benchmark_experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(140), nullable=False)
    experiment_type: Mapped[str] = mapped_column(String(40), nullable=False)  # dataset_eval | latency_probe
    dataset_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    results_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Phase 23: Model Robustness Testing ---
class RobustnessTest(Base):
    __tablename__ = "robustness_tests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    media_type: Mapped[str] = mapped_column(String(16), nullable=False)  # image | audio
    image_id: Mapped[int | None] = mapped_column(ForeignKey("uploaded_images.id", ondelete="SET NULL"), nullable=True)
    audio_id: Mapped[int | None] = mapped_column(ForeignKey("uploaded_audio.id", ondelete="SET NULL"), nullable=True)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    original_prediction: Mapped[str | None] = mapped_column(String(32), nullable=True)
    original_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    flip_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    max_confidence_drop: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    results_json: Mapped[list | dict | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Phase 24: Digital Forensic Case Management ---
class ForensicCase(Base):
    __tablename__ = "forensic_cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    case_code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(180), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="open", nullable=False, index=True)  # open | in_progress | closed
    priority: Mapped[str] = mapped_column(String(24), default="medium", nullable=False)  # low | medium | high | critical
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    evidence_items: Mapped[list[CaseEvidence]] = relationship(
        "CaseEvidence", back_populates="case", cascade="all, delete-orphan"
    )
    notes: Mapped[list[CaseNote]] = relationship(
        "CaseNote", back_populates="case", cascade="all, delete-orphan"
    )


class CaseEvidence(Base):
    __tablename__ = "case_evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    case_id: Mapped[int] = mapped_column(
        ForeignKey("forensic_cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    detection_id: Mapped[int | None] = mapped_column(
        ForeignKey("detection_results.id", ondelete="SET NULL"), nullable=True
    )
    label: Mapped[str] = mapped_column(String(180), nullable=False)
    media_type: Mapped[str] = mapped_column(String(24), nullable=False, default="detection")
    added_by_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    case: Mapped[ForensicCase] = relationship("ForensicCase", back_populates="evidence_items")


class CaseNote(Base):
    __tablename__ = "case_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    case_id: Mapped[int] = mapped_column(
        ForeignKey("forensic_cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    author_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    author_email: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    case: Mapped[ForensicCase] = relationship("ForensicCase", back_populates="notes")


# --- Phase 25: Bulk Media Detection ---
class BulkBatch(Base):
    __tablename__ = "bulk_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    batch_code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)  # pending | processing | completed | partial_failure
    total_files: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completed_files: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_files: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    items: Mapped[list[BulkBatchItem]] = relationship(
        "BulkBatchItem", back_populates="batch", cascade="all, delete-orphan"
    )


class BulkBatchItem(Base):
    __tablename__ = "bulk_batch_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    batch_id: Mapped[int] = mapped_column(
        ForeignKey("bulk_batches.id", ondelete="CASCADE"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_id: Mapped[int | None] = mapped_column(ForeignKey("uploaded_images.id", ondelete="SET NULL"), nullable=True)
    detection_id: Mapped[int | None] = mapped_column(ForeignKey("detection_results.id", ondelete="SET NULL"), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)  # pending | processing | completed | failed | model_not_trained
    prediction_label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    batch: Mapped[BulkBatch] = relationship("BulkBatch", back_populates="items")
