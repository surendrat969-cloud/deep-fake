"""Image upload, deepfake detection, and Explainable AI endpoints."""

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
    verify_image_signature,
)
from app.db.session import get_db
from app.models.entities import (
    DetectionResult,
    GradCamExplanation,
    ModelInfo,
    ShapExplanation,
    UploadedImage,
    User,
)
from app.schemas.detection import (
    AnalyzeImageRequest,
    DetectionResultResponse,
    ImageForensicsResponse,
    ImageUploadResponse,
)
from app.services.audit import create_notification, log_audit_event
from app.services.forensics import compute_image_forensics, extract_exif_metadata
from app.services.inference import ModelNotTrainedError, run_image_inference
from app.services.media import inspect_image_file
from app.services.serializers import serialize_detection

router = APIRouter(prefix="/images", tags=["Image Detection"])


@router.post("/upload", response_model=ImageUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_image(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ImageUploadResponse:
    settings = get_settings()
    raw_bytes = await file.read()
    max_bytes = settings.max_image_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum size of {settings.max_image_size_mb} MB.",
        )

    safe_name = sanitize_filename(file.filename or "image.png")
    valid, mime_or_err = verify_image_signature(raw_bytes, safe_name)
    if not valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=mime_or_err)

    storage_name = generate_storage_filename(safe_name, ".png")
    dest_dir = settings.storage_path / "uploads" / "images"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / storage_name
    dest_path.write_bytes(raw_bytes)

    try:
        meta = inspect_image_file(dest_path)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file could not be decoded as a valid image.",
        )

    heatmaps_dir = settings.storage_path / "heatmaps"
    exif_data = extract_exif_metadata(dest_path, file_size_bytes=len(raw_bytes))
    forensic_data = compute_image_forensics(dest_path, heatmaps_dir)

    record = UploadedImage(
        owner_id=current_user.id,
        original_filename=safe_name,
        storage_filename=storage_name,
        mime_type=mime_or_err,
        file_size_bytes=len(raw_bytes),
        sha256_hash=sha256_bytes(raw_bytes),
        width=meta.width,
        height=meta.height,
        faces_detected=meta.faces_detected,
        exif_metadata_json=exif_data,
        forensic_metrics_json=forensic_data,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    log_audit_event(
        db,
        "image.upload",
        actor=current_user,
        resource_type="image",
        resource_id=record.id,
        request=request,
        details={"size": len(raw_bytes), "faces": meta.faces_detected},
    )
    return ImageUploadResponse(
        id=record.id,
        original_filename=record.original_filename,
        mime_type=record.mime_type,
        file_size_bytes=record.file_size_bytes,
        sha256_hash=record.sha256_hash,
        width=record.width,
        height=record.height,
        faces_detected=record.faces_detected,
        exif_metadata=record.exif_metadata_json,
        forensic_metrics=record.forensic_metrics_json,
        created_at=record.created_at,
    )


@router.get("/{image_id}/forensics", response_model=ImageForensicsResponse)
def get_image_forensics(
    image_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ImageForensicsResponse:
    """Return EXIF metadata and real OpenCV/ELA forensic signals (computing lazily for older uploads)."""
    settings = get_settings()
    image = db.get(UploadedImage, image_id)
    if not image or (image.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")

    image_path = settings.storage_path / "uploads" / "images" / image.storage_filename
    changed = False
    if image.exif_metadata_json is None:
        if not image_path.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored image missing.")
        image.exif_metadata_json = extract_exif_metadata(
            image_path, file_size_bytes=image.file_size_bytes
        )
        changed = True
    if image.forensic_metrics_json is None:
        if not image_path.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored image missing.")
        image.forensic_metrics_json = compute_image_forensics(
            image_path, settings.storage_path / "heatmaps"
        )
        changed = True
    if changed:
        db.commit()
        db.refresh(image)

    fm = image.forensic_metrics_json or {}
    ela_name = (fm.get("ela") or {}).get("ela_filename")
    boxes_name = fm.get("face_boxes_filename")
    return ImageForensicsResponse(
        image_id=image.id,
        original_filename=image.original_filename,
        mime_type=image.mime_type,
        file_size_bytes=image.file_size_bytes,
        sha256_hash=image.sha256_hash,
        width=image.width,
        height=image.height,
        faces_detected=image.faces_detected,
        exif_metadata=image.exif_metadata_json or {},
        forensic_metrics=fm,
        ela_url=f"/api/v1/images/forensics/file/{ela_name}" if ela_name else None,
        face_boxes_url=f"/api/v1/images/forensics/file/{boxes_name}" if boxes_name else None,
    )


@router.get("/forensics/file/{filename}")
def get_forensics_file(
    filename: str,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve ELA heatmap or face-bounding-box PNG after verifying strict record ownership."""
    safe = Path(filename).name
    if not (safe.startswith("ela_") or safe.startswith("face_boxes_")) or not safe.endswith(".png"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid forensics file name.")

    settings = get_settings()
    path = settings.storage_path / "heatmaps" / safe
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Forensics file not found.")

    # Verify owner across UploadedImage records
    query = select(UploadedImage)
    if current_user.role.name != "admin":
        query = query.where(UploadedImage.owner_id == current_user.id)
    owned_images = db.scalars(query).all()
    matched = False
    for img in owned_images:
        fm = img.forensic_metrics_json or {}
        if not isinstance(fm, dict):
            continue
        if fm.get("face_boxes_filename") == safe:
            matched = True
            break
        if (fm.get("ela") or {}).get("ela_filename") == safe:
            matched = True
            break

    if not matched:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    return FileResponse(path, media_type="image/png")


@router.post("/{image_id}/compare")
def compare_models_on_image(
    image_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Run all registered models on the same uploaded image honestly (no fabricated scores)."""
    settings = get_settings()
    image = db.get(UploadedImage, image_id)
    if not image or (image.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")

    image_path = settings.storage_path / "uploads" / "images" / image.storage_filename
    if not image_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored image missing.")

    models = [
        m
        for m in db.scalars(select(ModelInfo).order_by(ModelInfo.is_active.desc(), ModelInfo.name)).all()
        if m.name not in {"wav2vec2_asvspoof", "audio_cnn_baseline"}
    ]
    results: list[dict] = []
    for m in models:
        try:
            out = run_image_inference(
                image_path=image_path,
                model_name=m.name,
                model_version=m.version,
                generate_gradcam=False,
                generate_shap=False,
            )
            results.append(
                {
                    "model_name": m.name,
                    "architecture": m.architecture,
                    "version": m.version,
                    "status": "completed",
                    "prediction_label": out.prediction_label,
                    "verdict_text": out.verdict_text,
                    "confidence_score": out.confidence_score,
                    "real_probability": out.real_probability,
                    "fake_probability": out.fake_probability,
                    "inference_time_ms": out.inference_time_ms,
                    "inference_device": out.inference_device,
                }
            )
        except ModelNotTrainedError:
            results.append(
                {
                    "model_name": m.name,
                    "architecture": m.architecture,
                    "version": m.version,
                    "status": "model_not_trained",
                    "prediction_label": None,
                    "verdict_text": "No trained checkpoint on disk",
                    "confidence_score": None,
                    "real_probability": None,
                    "fake_probability": None,
                    "inference_time_ms": None,
                    "inference_device": None,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "model_name": m.name,
                    "architecture": m.architecture,
                    "version": m.version,
                    "status": "failed",
                    "prediction_label": None,
                    "verdict_text": f"Error: {type(exc).__name__}",
                    "confidence_score": None,
                    "real_probability": None,
                    "fake_probability": None,
                    "inference_time_ms": None,
                    "inference_device": None,
                }
            )

    completed = [r for r in results if r["status"] == "completed"]
    verdicts = {r["prediction_label"] for r in completed}
    agreement = (
        "unanimous" if len(completed) >= 2 and len(verdicts) == 1
        else ("disagreement" if len(verdicts) > 1 else "single_or_none")
    )

    log_audit_event(
        db,
        "image.compare_models",
        actor=current_user,
        resource_type="image",
        resource_id=image_id,
        request=request,
        details={"models_evaluated": len(completed), "agreement": agreement},
    )
    return {
        "image_id": image_id,
        "original_filename": image.original_filename,
        "models_completed": len(completed),
        "agreement": agreement,
        "results": results,
    }


@router.post("/{image_id}/analyze", response_model=DetectionResultResponse)
def analyze_image(
    image_id: int,
    payload: AnalyzeImageRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DetectionResultResponse:
    settings = get_settings()
    image = db.get(UploadedImage, image_id)
    if not image or (image.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")

    model_name = payload.model_name or settings.active_image_model
    model_row = db.scalar(select(ModelInfo).where(ModelInfo.name == model_name))
    model_version = model_row.version if model_row else "1.0.0"

    detection = DetectionResult(
        owner_id=image.owner_id,
        media_type="image",
        image_id=image.id,
        model_id=model_row.id if model_row else None,
        model_name=model_name,
        model_version=model_version,
        status="processing",
        progress_percent=20,
        limitations_note=(
            "Deepfake predictions are probabilistic and not guaranteed to detect every manipulation "
            "method. Explainability maps show model attention/contribution, not definitive proof."
        ),
    )
    db.add(detection)
    db.commit()
    db.refresh(detection)

    image_path = settings.storage_path / "uploads" / "images" / image.storage_filename
    try:
        output = run_image_inference(
            image_path=image_path,
            model_name=model_name,
            model_version=model_version,
            generate_gradcam=payload.generate_gradcam,
            generate_shap=payload.generate_shap,
        )
        detection.status = "completed"
        detection.progress_percent = 100
        detection.prediction_label = output.prediction_label
        detection.verdict_text = output.verdict_text
        detection.confidence_score = output.confidence_score
        detection.fake_probability = output.fake_probability
        detection.real_probability = output.real_probability
        detection.inference_device = output.inference_device
        detection.inference_time_ms = output.inference_time_ms
        detection.analyzed_at = datetime.now(timezone.utc)
        detection.summary = (
            f"{output.verdict_text} with {output.confidence_score * 100:.2f}% model confidence "
            f"using {model_name} (v{model_version}) on {output.inference_device}."
        )

        if output.gradcam_data:
            db.add(
                GradCamExplanation(
                    detection_id=detection.id,
                    method=output.gradcam_data["method"],
                    target_layer=output.gradcam_data["target_layer"],
                    heatmap_filename=output.gradcam_data["heatmap_filename"],
                    overlay_filename=output.gradcam_data["overlay_filename"],
                    caveat_note=output.gradcam_data["caveat_note"],
                )
            )
        if output.shap_data:
            db.add(
                ShapExplanation(
                    detection_id=detection.id,
                    method=output.shap_data["method"],
                    plot_filename=output.shap_data["plot_filename"],
                    feature_contributions_json=output.shap_data["feature_contributions_json"],
                    base_value=output.shap_data["base_value"],
                    caveat_note=output.shap_data["caveat_note"],
                )
            )
        db.commit()
        create_notification(
            db,
            current_user.id,
            "Image Analysis Complete",
            detection.summary,
            category="warning" if output.prediction_label == "fake" else "success",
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
        detection.error_message = f"Inference error: {type(exc).__name__}"
        db.commit()

    log_audit_event(
        db,
        "image.analyze",
        actor=current_user,
        resource_type="detection",
        resource_id=detection.id,
        status="success" if detection.status == "completed" else detection.status,
        request=request,
    )
    loaded = db.scalar(
        select(DetectionResult)
        .options(
            joinedload(DetectionResult.image),
            joinedload(DetectionResult.gradcam_explanations),
            joinedload(DetectionResult.shap_explanations),
            joinedload(DetectionResult.reports),
        )
        .where(DetectionResult.id == detection.id)
    )
    return serialize_detection(loaded)


@router.get("/{image_id}/file")
def get_image_file(
    image_id: int,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    settings = get_settings()
    image = db.get(UploadedImage, image_id)
    if not image or (image.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")

    path = settings.storage_path / "uploads" / "images" / image.storage_filename
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored image missing.")
    return FileResponse(path, media_type=image.mime_type)


@router.get("/explanations/file/{filename}")
def get_explanation_file(
    filename: str,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve Grad-CAM / Attention / SHAP image after verifying ownership."""
    safe = Path(filename).name
    settings = get_settings()
    path = settings.storage_path / "heatmaps" / safe
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Explanation file not found.")

    # Ownership check via GradCamExplanation or ShapExplanation
    g = db.scalar(
        select(GradCamExplanation)
        .options(joinedload(GradCamExplanation.detection))
        .where(
            (GradCamExplanation.heatmap_filename == safe)
            | (GradCamExplanation.overlay_filename == safe)
        )
    )
    s = db.scalar(
        select(ShapExplanation)
        .options(joinedload(ShapExplanation.detection))
        .where(ShapExplanation.plot_filename == safe)
    )
    owner_id = g.detection.owner_id if g else (s.detection.owner_id if s else None)
    if owner_id is None or (owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    return FileResponse(path, media_type="image/png")
