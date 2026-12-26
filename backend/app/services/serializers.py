"""Shared ORM-to-Pydantic serialization helpers."""

from __future__ import annotations

from app.models.entities import DetectionResult, ModelInfo, User
from app.schemas.admin import ModelInfoResponse
from app.schemas.auth import UserResponse
from app.schemas.detection import (
    DetectionResultResponse,
    FrameAnalysisResponse,
    GradCamExplanationResponse,
    ReportResponse,
    ShapExplanationResponse,
)


def serialize_user(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        full_name=user.full_name,
        email=user.email,
        organization=user.organization,
        bio=user.bio,
        role=user.role.name if user.role else "user",
        is_active=user.is_active,
        is_verified=user.is_verified,
        retention_days=user.retention_days,
        last_login_at=user.last_login_at,
        created_at=user.created_at,
    )


def serialize_model(model: ModelInfo) -> ModelInfoResponse:
    return ModelInfoResponse(
        id=model.id,
        name=model.name,
        architecture=model.architecture,
        version=model.version,
        description=model.description,
        weights_path=model.weights_path,
        dataset_name=model.dataset_name,
        training_status=model.training_status,
        is_active=model.is_active,
        supports_gradcam=model.supports_gradcam,
        supports_shap=model.supports_shap,
        supports_attention=model.supports_attention,
        metrics_json=model.metrics_json,
        trained_at=model.trained_at,
        created_at=model.created_at,
    )


def serialize_detection(det: DetectionResult) -> DetectionResultResponse:
    original_filename = None
    media_url = None
    faces_detected = None
    exif_metadata = None
    forensic_metrics = None
    ela_url = None
    face_boxes_url = None
    audio_features = None
    waveform_url = None
    spectrogram_url = None
    duration_seconds = None
    sample_rate = None
    channels = None

    if det.media_type == "image" and det.image:
        original_filename = det.image.original_filename
        media_url = f"/api/v1/images/{det.image.id}/file"
        faces_detected = det.image.faces_detected
        exif_metadata = det.image.exif_metadata_json
        forensic_metrics = det.image.forensic_metrics_json
        if isinstance(forensic_metrics, dict):
            ela_name = (forensic_metrics.get("ela") or {}).get("ela_filename")
            if ela_name:
                ela_url = f"/api/v1/images/forensics/file/{ela_name}"
            boxes_name = forensic_metrics.get("face_boxes_filename")
            if boxes_name:
                face_boxes_url = f"/api/v1/images/forensics/file/{boxes_name}"
    elif det.media_type == "video" and det.video:
        original_filename = det.video.original_filename
        media_url = f"/api/v1/videos/{det.video.id}/file"
        duration_seconds = det.video.duration_seconds
    elif det.media_type == "audio" and det.audio:
        original_filename = det.audio.original_filename
        media_url = f"/api/v1/audio/{det.audio.id}/file"
        audio_features = det.audio.audio_features_json
        duration_seconds = det.audio.duration_seconds
        sample_rate = det.audio.sample_rate
        channels = det.audio.channels
        if det.audio.waveform_filename:
            waveform_url = f"/api/v1/audio/visuals/file/{det.audio.waveform_filename}"
        if det.audio.spectrogram_filename:
            spectrogram_url = f"/api/v1/audio/visuals/file/{det.audio.spectrogram_filename}"

    gradcam_list = [
        GradCamExplanationResponse(
            id=g.id,
            method=g.method,
            target_layer=g.target_layer,
            heatmap_url=f"/api/v1/images/explanations/file/{g.heatmap_filename}",
            overlay_url=f"/api/v1/images/explanations/file/{g.overlay_filename}",
            caveat_note=g.caveat_note,
            created_at=g.created_at,
        )
        for g in det.gradcam_explanations
    ]

    shap_list = [
        ShapExplanationResponse(
            id=s.id,
            method=s.method,
            plot_url=(
                f"/api/v1/images/explanations/file/{s.plot_filename}"
                if s.plot_filename
                else None
            ),
            feature_contributions=s.feature_contributions_json,
            base_value=s.base_value,
            caveat_note=s.caveat_note,
            created_at=s.created_at,
        )
        for s in det.shap_explanations
    ]

    frame_list = [
        FrameAnalysisResponse(
            id=f.id,
            frame_index=f.frame_index,
            timestamp_ms=f.timestamp_ms,
            frame_url=f"/api/v1/videos/frames/file/{f.frame_filename}",
            faces_detected=f.faces_detected,
            prediction_label=f.prediction_label,
            confidence_score=f.confidence_score,
            fake_probability=f.fake_probability,
            is_suspicious=f.is_suspicious,
            gradcam_url=(
                f"/api/v1/images/explanations/file/{f.gradcam_filename}"
                if f.gradcam_filename
                else None
            ),
        )
        for f in sorted(det.frames, key=lambda item: item.frame_index)
    ]

    report_list = [
        ReportResponse(
            id=r.id,
            detection_id=r.detection_id,
            report_filename=r.report_filename,
            file_size_bytes=r.file_size_bytes,
            download_url=f"/api/v1/detections/reports/{r.id}/download",
            generated_at=r.generated_at,
        )
        for r in det.reports
    ]

    return DetectionResultResponse(
        id=det.id,
        media_type=det.media_type,
        image_id=det.image_id,
        video_id=det.video_id,
        audio_id=det.audio_id,
        original_filename=original_filename,
        media_url=media_url,
        model_name=det.model_name,
        model_version=det.model_version,
        status=det.status,
        progress_percent=det.progress_percent,
        prediction_label=det.prediction_label,
        verdict_text=det.verdict_text,
        confidence_score=det.confidence_score,
        fake_probability=det.fake_probability,
        real_probability=det.real_probability,
        faces_detected=faces_detected,
        frames_extracted=det.frames_extracted,
        frames_analyzed=det.frames_analyzed,
        suspicious_frames_count=det.suspicious_frames_count,
        sample_interval_seconds=det.sample_interval_seconds,
        summary=det.summary,
        limitations_note=det.limitations_note,
        error_message=det.error_message,
        inference_device=det.inference_device,
        inference_time_ms=det.inference_time_ms,
        analyzed_at=det.analyzed_at,
        created_at=det.created_at,
        gradcam_explanations=gradcam_list,
        shap_explanations=shap_list,
        frames=frame_list,
        reports=report_list,
        exif_metadata=exif_metadata,
        forensic_metrics=forensic_metrics,
        ela_url=ela_url,
        face_boxes_url=face_boxes_url,
        audio_features=audio_features,
        waveform_url=waveform_url,
        spectrogram_url=spectrogram_url,
        duration_seconds=duration_seconds,
        sample_rate=sample_rate,
        channels=channels,
        segment_results=(
            det.segment_results_json if isinstance(det.segment_results_json, list) else None
        ),
    )
