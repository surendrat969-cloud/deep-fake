"""Phase 20: Multimodal Deepfake Detection API (video+audio or image+audio fusion)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.core.validation import (
    generate_storage_filename,
    sanitize_filename,
    sha256_bytes,
    verify_audio_signature,
    verify_image_signature,
    verify_video_signature,
)
from app.db.session import get_db
from app.models.entities import (
    DetectionResult,
    MultimodalAnalysis,
    UploadedAudio,
    UploadedImage,
    UploadedVideo,
    User,
)
from app.services.audio_inference import run_audio_inference
from app.services.audio_processor import extract_audio_features_and_plots
from app.services.audit import log_audit_event
from app.services.inference import ModelNotTrainedError, run_image_inference
from app.services.media import extract_sampled_frames, inspect_image_file, inspect_video_file
from app.services.multimodal import (
    MULTIMODAL_LIMITATIONS_NOTE,
    extract_audio_from_video_to_wav,
    fuse_modalities,
)

router = APIRouter(prefix="/multimodal", tags=["Multimodal Detection"])


def _serialize_mm(row: MultimodalAnalysis) -> dict:
    return {
        "id": row.id,
        "source_type": row.source_type,
        "video_id": row.video_id,
        "image_id": row.image_id,
        "audio_id": row.audio_id,
        "visual_detection_id": row.visual_detection_id,
        "audio_detection_id": row.audio_detection_id,
        "status": row.status,
        "fusion_method": row.fusion_method,
        "visual_weight": row.visual_weight,
        "audio_weight": row.audio_weight,
        "combined_fake_probability": row.combined_fake_probability,
        "combined_real_probability": row.combined_real_probability,
        "prediction_label": row.prediction_label,
        "verdict_text": row.verdict_text,
        "av_consistency": row.av_consistency,
        "details": row.details_json,
        "limitations_note": row.limitations_note,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.get("")
def list_multimodal(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    rows = db.scalars(
        select(MultimodalAnalysis)
        .where(MultimodalAnalysis.owner_id == current_user.id)
        .order_by(desc(MultimodalAnalysis.created_at))
        .limit(30)
    ).all()
    return [_serialize_mm(r) for r in rows]


@router.post("/analyze")
async def analyze_multimodal(
    request: Request,
    image_file: UploadFile | None = File(default=None),
    video_file: UploadFile | None = File(default=None),
    audio_file: UploadFile | None = File(default=None),
    visual_weight: float = Form(default=0.6),
    audio_weight: float = Form(default=0.4),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Combine image/video + audio detection with documented weighted probability fusion."""
    if not image_file and not video_file and not audio_file:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Upload at least an image, video, or audio file.",
        )

    settings = get_settings()
    visual_weight = max(0.05, min(visual_weight, 1.0))
    audio_weight = max(0.05, min(audio_weight, 1.0))

    image_row: UploadedImage | None = None
    video_row: UploadedVideo | None = None
    audio_row: UploadedAudio | None = None
    visual_det: DetectionResult | None = None
    audio_det: DetectionResult | None = None
    visual_fake_prob: float | None = None
    audio_fake_prob: float | None = None
    details: dict = {"visual": None, "audio": None, "extracted_video_audio": False}

    # 1. Visual input (image OR video)
    if image_file is not None:
        raw = await image_file.read()
        safe = sanitize_filename(image_file.filename or "image.png")
        ok, mime = verify_image_signature(raw, safe)
        if not ok:
            raise HTTPException(status_code=400, detail=mime)
        s_name = generate_storage_filename(safe, ".png")
        dest = settings.storage_path / "uploads" / "images" / s_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        meta = inspect_image_file(dest)
        image_row = UploadedImage(
            owner_id=current_user.id,
            original_filename=safe,
            storage_filename=s_name,
            mime_type=mime,
            file_size_bytes=len(raw),
            sha256_hash=sha256_bytes(raw),
            width=meta.width,
            height=meta.height,
            faces_detected=meta.faces_detected,
        )
        db.add(image_row)
        db.flush()
        try:
            v_out = run_image_inference(
                dest, settings.active_image_model, generate_gradcam=True, generate_shap=False
            )
            visual_fake_prob = v_out.fake_probability
            visual_det = DetectionResult(
                owner_id=current_user.id,
                media_type="image",
                image_id=image_row.id,
                model_name=v_out.model_name,
                model_version=v_out.model_version,
                status="completed",
                progress_percent=100,
                prediction_label=v_out.prediction_label,
                verdict_text=v_out.verdict_text,
                confidence_score=v_out.confidence_score,
                fake_probability=v_out.fake_probability,
                real_probability=v_out.real_probability,
                inference_device=v_out.inference_device,
                inference_time_ms=v_out.inference_time_ms,
                analyzed_at=datetime.now(timezone.utc),
            )
            db.add(visual_det)
            db.flush()
            details["visual"] = {
                "type": "image",
                "model": v_out.model_name,
                "verdict": v_out.verdict_text,
                "fake_probability": v_out.fake_probability,
                "real_probability": v_out.real_probability,
                "latency_ms": v_out.inference_time_ms,
            }
        except ModelNotTrainedError as exc:
            details["visual"] = {"type": "image", "status": "model_not_trained", "message": str(exc)}

    elif video_file is not None:
        raw = await video_file.read()
        safe = sanitize_filename(video_file.filename or "video.mp4")
        ok, mime = verify_video_signature(raw, safe)
        if not ok:
            raise HTTPException(status_code=400, detail=mime)
        s_name = generate_storage_filename(safe, ".mp4")
        vdest = settings.storage_path / "uploads" / "videos" / s_name
        vdest.parent.mkdir(parents=True, exist_ok=True)
        vdest.write_bytes(raw)
        vmeta = inspect_video_file(vdest)
        video_row = UploadedVideo(
            owner_id=current_user.id,
            original_filename=safe,
            storage_filename=s_name,
            mime_type=mime,
            file_size_bytes=len(raw),
            sha256_hash=sha256_bytes(raw),
            duration_seconds=vmeta.duration_seconds,
            fps=vmeta.fps,
            total_frames=vmeta.total_frames,
            width=vmeta.width,
            height=vmeta.height,
        )
        db.add(video_row)
        db.flush()
        frames_dir = settings.storage_path / "frames"
        extracted = extract_sampled_frames(
            vdest, frames_dir, prefix=f"mm{video_row.id}_{uuid.uuid4().hex[:4]}", sample_interval_seconds=1.0, max_frames=5
        )
        f_probs: list[float] = []
        for item in extracted:
            try:
                f_out = run_image_inference(
                    frames_dir / item["frame_filename"],
                    settings.active_video_frame_model,
                    generate_gradcam=False,
                    generate_shap=False,
                )
                f_probs.append(f_out.fake_probability)
            except ModelNotTrainedError:
                break
        if f_probs:
            visual_fake_prob = sum(f_probs) / len(f_probs)
            details["visual"] = {
                "type": "video_frames",
                "frames_analyzed": len(f_probs),
                "model": settings.active_video_frame_model,
                "fake_probability": round(visual_fake_prob, 4),
                "real_probability": round(1.0 - visual_fake_prob, 4),
            }
        else:
            details["visual"] = {"type": "video_frames", "frames_extracted": len(extracted), "status": "model_not_trained"}

        # Attempt extracting embedded audio track from video if no standalone audio uploaded
        if audio_file is None:
            ext_wav_name = f"mm_ext_{uuid.uuid4().hex}.wav"
            ext_wav_path = settings.storage_path / "uploads" / "audio" / ext_wav_name
            if extract_audio_from_video_to_wav(vdest, ext_wav_path):
                decoded, feats, wf_png, sp_png = extract_audio_features_and_plots(
                    ext_wav_path, settings.storage_path / "spectrograms"
                )
                raw_wav = ext_wav_path.read_bytes()
                audio_row = UploadedAudio(
                    owner_id=current_user.id,
                    original_filename=f"{safe}_track.wav",
                    storage_filename=ext_wav_name,
                    mime_type="audio/wav",
                    file_size_bytes=len(raw_wav),
                    sha256_hash=sha256_bytes(raw_wav),
                    duration_seconds=decoded.duration_seconds,
                    sample_rate=decoded.original_sample_rate,
                    channels=decoded.channels,
                    waveform_filename=wf_png,
                    spectrogram_filename=sp_png,
                    audio_features_json=feats,
                )
                db.add(audio_row)
                db.flush()
                details["extracted_video_audio"] = True

    # 2. Standalone audio upload
    if audio_file is not None:
        raw = await audio_file.read()
        safe = sanitize_filename(audio_file.filename or "audio.wav")
        ok, mime = verify_audio_signature(raw, safe)
        if not ok:
            raise HTTPException(status_code=400, detail=mime)
        s_name = generate_storage_filename(safe, ".wav")
        adest = settings.storage_path / "uploads" / "audio" / s_name
        adest.parent.mkdir(parents=True, exist_ok=True)
        adest.write_bytes(raw)
        decoded, feats, wf_png, sp_png = extract_audio_features_and_plots(
            adest, settings.storage_path / "spectrograms"
        )
        audio_row = UploadedAudio(
            owner_id=current_user.id,
            original_filename=safe,
            storage_filename=s_name,
            mime_type=mime,
            file_size_bytes=len(raw),
            sha256_hash=sha256_bytes(raw),
            duration_seconds=decoded.duration_seconds,
            sample_rate=decoded.original_sample_rate,
            channels=decoded.channels,
            waveform_filename=wf_png,
            spectrogram_filename=sp_png,
            audio_features_json=feats,
        )
        db.add(audio_row)
        db.flush()

    if audio_row is not None:
        a_path = settings.storage_path / "uploads" / "audio" / audio_row.storage_filename
        try:
            a_out = run_audio_inference(
                a_path,
                settings.active_audio_model,
                audio_features=audio_row.audio_features_json,
                max_windows=4,
            )
            audio_fake_prob = a_out.fake_probability
            audio_det = DetectionResult(
                owner_id=current_user.id,
                media_type="audio",
                audio_id=audio_row.id,
                model_name=a_out.model_name,
                model_version=a_out.model_version,
                status="completed",
                progress_percent=100,
                prediction_label=a_out.prediction_label,
                verdict_text=a_out.verdict_text,
                confidence_score=a_out.confidence_score,
                fake_probability=a_out.fake_probability,
                real_probability=a_out.real_probability,
                inference_device=a_out.inference_device,
                inference_time_ms=a_out.inference_time_ms,
                segment_results_json=a_out.segment_results,
                summary=a_out.explanation_summary,
                analyzed_at=datetime.now(timezone.utc),
            )
            db.add(audio_det)
            db.flush()
            details["audio"] = {
                "model": a_out.model_name,
                "verdict": a_out.verdict_text,
                "fake_probability": a_out.fake_probability,
                "real_probability": a_out.real_probability,
                "latency_ms": a_out.inference_time_ms,
            }
        except ModelNotTrainedError as exc:
            details["audio"] = {"status": "model_not_trained", "message": str(exc)}

    fusion = fuse_modalities(
        visual_fake_prob, audio_fake_prob, visual_weight=visual_weight, audio_weight=audio_weight
    )
    details["fusion"] = fusion

    src_type = (
        "video_with_audio" if (video_row and audio_row)
        else ("image_plus_audio" if (image_row and audio_row) else "single_modality")
    )
    mm = MultimodalAnalysis(
        owner_id=current_user.id,
        source_type=src_type,
        video_id=video_row.id if video_row else None,
        image_id=image_row.id if image_row else None,
        audio_id=audio_row.id if audio_row else None,
        visual_detection_id=visual_det.id if visual_det else None,
        audio_detection_id=audio_det.id if audio_det else None,
        status="completed" if fusion["prediction_label"] else "model_not_trained",
        fusion_method=fusion["fusion_method"],
        visual_weight=visual_weight,
        audio_weight=audio_weight,
        combined_fake_probability=fusion["combined_fake_probability"],
        combined_real_probability=fusion["combined_real_probability"],
        prediction_label=fusion["prediction_label"],
        verdict_text=fusion["verdict_text"],
        av_consistency=fusion["av_consistency"],
        details_json=details,
        limitations_note=MULTIMODAL_LIMITATIONS_NOTE,
    )
    db.add(mm)
    db.commit()
    db.refresh(mm)
    log_audit_event(db, "multimodal.analyze", actor=current_user, resource_type="multimodal", resource_id=mm.id, request=request)
    return _serialize_mm(mm)
