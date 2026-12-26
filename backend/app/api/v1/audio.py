"""Audio upload, spectrogram/feature extraction, and deepfake detection APIs (Phase 19)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_user, get_current_user_or_query_token
from app.core.config import get_settings
from app.core.validation import (
    generate_storage_filename,
    sanitize_filename,
    sha256_bytes,
    verify_audio_signature,
)
from app.db.session import get_db
from app.models.entities import DetectionResult, ModelInfo, UploadedAudio, User
from app.schemas.detection import (
    AnalyzeAudioRequest,
    AudioUploadResponse,
    DetectionResultResponse,
)
from app.services.audio_inference import AUDIO_LIMITATIONS_NOTE, run_audio_inference
from app.services.audio_processor import extract_audio_features_and_plots
from app.services.audit import create_notification, log_audit_event
from app.services.inference import ModelNotTrainedError
from app.services.serializers import serialize_detection

router = APIRouter(prefix="/audio", tags=["Audio Detection"])


@router.post("/upload", response_model=AudioUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_audio(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AudioUploadResponse:
    settings = get_settings()
    raw_bytes = await file.read()
    max_bytes = settings.max_audio_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio exceeds maximum size of {settings.max_audio_size_mb} MB.",
        )

    safe_name = sanitize_filename(file.filename or "audio.wav")
    valid, mime_or_err = verify_audio_signature(raw_bytes, safe_name)
    if not valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=mime_or_err)

    storage_name = generate_storage_filename(safe_name, ".wav")
    dest_dir = settings.storage_path / "uploads" / "audio"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / storage_name
    dest_path.write_bytes(raw_bytes)

    visuals_dir = settings.storage_path / "spectrograms"
    try:
        decoded, features, wave_file, spec_file = extract_audio_features_and_plots(
            dest_path, visuals_dir
        )
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file could not be decoded as valid WAV/MP3 audio.",
        )

    if decoded.duration_seconds < 0.1:
        dest_path.unlink(missing_ok=True)
        (visuals_dir / wave_file).unlink(missing_ok=True)
        (visuals_dir / spec_file).unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio clip is too short (< 0.1 seconds).",
        )
    if decoded.duration_seconds > settings.max_audio_duration_seconds:
        dest_path.unlink(missing_ok=True)
        (visuals_dir / wave_file).unlink(missing_ok=True)
        (visuals_dir / spec_file).unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Audio duration ({decoded.duration_seconds:.1f}s) exceeds maximum "
                f"limit of {settings.max_audio_duration_seconds:.0f}s."
            ),
        )

    record = UploadedAudio(
        owner_id=current_user.id,
        original_filename=safe_name,
        storage_filename=storage_name,
        mime_type=mime_or_err,
        file_size_bytes=len(raw_bytes),
        sha256_hash=sha256_bytes(raw_bytes),
        duration_seconds=decoded.duration_seconds,
        sample_rate=decoded.original_sample_rate,
        channels=decoded.channels,
        waveform_filename=wave_file,
        spectrogram_filename=spec_file,
        audio_features_json=features,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    log_audit_event(
        db,
        "audio.upload",
        actor=current_user,
        resource_type="audio",
        resource_id=record.id,
        request=request,
        details={"size": len(raw_bytes), "duration_s": decoded.duration_seconds},
    )
    return AudioUploadResponse(
        id=record.id,
        original_filename=record.original_filename,
        mime_type=record.mime_type,
        file_size_bytes=record.file_size_bytes,
        sha256_hash=record.sha256_hash,
        duration_seconds=record.duration_seconds,
        sample_rate=record.sample_rate,
        channels=record.channels,
        waveform_url=f"/api/v1/audio/visuals/file/{wave_file}",
        spectrogram_url=f"/api/v1/audio/visuals/file/{spec_file}",
        audio_features=features,
        created_at=record.created_at,
    )


@router.post("/{audio_id}/analyze", response_model=DetectionResultResponse)
def analyze_audio(
    audio_id: int,
    payload: AnalyzeAudioRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DetectionResultResponse:
    settings = get_settings()
    audio = db.get(UploadedAudio, audio_id)
    if not audio or (audio.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file not found.")

    model_name = payload.model_name or settings.active_audio_model
    model_row = db.scalar(select(ModelInfo).where(ModelInfo.name == model_name))
    model_version = model_row.version if model_row else "1.0.0"

    detection = DetectionResult(
        owner_id=audio.owner_id,
        media_type="audio",
        audio_id=audio.id,
        model_id=model_row.id if model_row else None,
        model_name=model_name,
        model_version=model_version,
        status="processing",
        progress_percent=25,
        limitations_note=AUDIO_LIMITATIONS_NOTE,
    )
    db.add(detection)
    db.commit()
    db.refresh(detection)

    audio_path = settings.storage_path / "uploads" / "audio" / audio.storage_filename
    try:
        out = run_audio_inference(
            audio_path=audio_path,
            model_name=model_name,
            model_version=model_version,
            audio_features=audio.audio_features_json,
            window_seconds=payload.window_seconds,
            max_windows=payload.max_windows,
        )
        detection.status = "completed"
        detection.progress_percent = 100
        detection.prediction_label = out.prediction_label
        detection.verdict_text = out.verdict_text
        detection.confidence_score = out.confidence_score
        detection.fake_probability = out.fake_probability
        detection.real_probability = out.real_probability
        detection.inference_device = out.inference_device
        detection.inference_time_ms = out.inference_time_ms
        detection.segment_results_json = out.segment_results
        detection.summary = out.explanation_summary
        detection.analyzed_at = datetime.now(timezone.utc)
        db.commit()

        create_notification(
            db,
            current_user.id,
            "Audio Analysis Complete",
            out.explanation_summary[:240],
            category="warning" if out.prediction_label == "fake" else "success",
        )
    except ModelNotTrainedError as exc:
        detection.status = "model_not_trained"
        detection.progress_percent = 100
        detection.error_message = str(exc)
        detection.summary = str(exc)
        db.commit()
    except Exception as exc:
        detection.status = "failed"
        detection.progress_percent = 100
        detection.error_message = f"Audio inference error: {type(exc).__name__}"
        db.commit()

    log_audit_event(
        db,
        "audio.analyze",
        actor=current_user,
        resource_type="detection",
        resource_id=detection.id,
        status="success" if detection.status == "completed" else detection.status,
        request=request,
    )
    loaded = db.scalar(
        select(DetectionResult)
        .options(joinedload(DetectionResult.audio), joinedload(DetectionResult.reports))
        .where(DetectionResult.id == detection.id)
    )
    return serialize_detection(loaded)


@router.get("/{audio_id}", response_model=AudioUploadResponse)
def get_audio_metadata(
    audio_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AudioUploadResponse:
    audio = db.get(UploadedAudio, audio_id)
    if not audio or (audio.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file not found.")
    return AudioUploadResponse(
        id=audio.id,
        original_filename=audio.original_filename,
        mime_type=audio.mime_type,
        file_size_bytes=audio.file_size_bytes,
        sha256_hash=audio.sha256_hash,
        duration_seconds=audio.duration_seconds,
        sample_rate=audio.sample_rate,
        channels=audio.channels,
        waveform_url=(
            f"/api/v1/audio/visuals/file/{audio.waveform_filename}"
            if audio.waveform_filename
            else None
        ),
        spectrogram_url=(
            f"/api/v1/audio/visuals/file/{audio.spectrogram_filename}"
            if audio.spectrogram_filename
            else None
        ),
        audio_features=audio.audio_features_json,
        created_at=audio.created_at,
    )


@router.get("/{audio_id}/file")
def get_audio_file(
    audio_id: int,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    audio = db.get(UploadedAudio, audio_id)
    if not audio or (audio.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file not found.")
    path = get_settings().storage_path / "uploads" / "audio" / audio.storage_filename
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored audio missing.")
    return FileResponse(path, media_type=audio.mime_type)


@router.get("/visuals/file/{filename}")
def get_audio_visual_file(
    filename: str,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    safe = Path(filename).name
    if not (safe.startswith("waveform_") or safe.startswith("spectrogram_")) or not safe.endswith(".png"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid visual file name.")
    audio = db.scalar(
        select(UploadedAudio).where(
            (UploadedAudio.waveform_filename == safe)
            | (UploadedAudio.spectrogram_filename == safe)
        )
    )
    if not audio or (audio.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    path = get_settings().storage_path / "spectrograms" / safe
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Visual file missing.")
    return FileResponse(path, media_type="image/png")
