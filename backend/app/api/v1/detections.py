"""Detection history, detail retrieval, deletion, and PDF report endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_user, get_current_user_or_query_token
from app.core.config import get_settings
from app.db.session import get_db
from app.models.entities import (
    DetectionResult,
    Report,
    UploadedAudio,
    UploadedImage,
    UploadedVideo,
    User,
)
from app.schemas.auth import MessageResponse
from app.schemas.detection import DetectionListResponse, DetectionResultResponse, ReportResponse
from app.services.assistant import answer_detection_question
from app.services.audit import log_audit_event
from app.services.pdf_report import generate_pdf_report
from app.services.serializers import serialize_detection

router = APIRouter(prefix="/detections", tags=["Detections & Reports"])


class AssistantQuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)


def _load_detection(db: Session, detection_id: int) -> DetectionResult | None:
    return db.scalar(
        select(DetectionResult)
        .options(
            joinedload(DetectionResult.image),
            joinedload(DetectionResult.video),
            joinedload(DetectionResult.audio),
            joinedload(DetectionResult.gradcam_explanations),
            joinedload(DetectionResult.shap_explanations),
            joinedload(DetectionResult.frames),
            joinedload(DetectionResult.reports),
        )
        .where(DetectionResult.id == detection_id)
    )


@router.get("", response_model=DetectionListResponse)
def list_detections(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=12, ge=1, le=100),
    media_type: str | None = Query(default=None, pattern="^(image|video|audio)$"),
    prediction_label: str | None = Query(default=None, pattern="^(real|fake)$"),
    status_filter: str | None = Query(default=None, alias="status"),
    search: str | None = Query(default=None, max_length=120),
    date_from: str | None = Query(default=None, description="ISO date YYYY-MM-DD"),
    date_to: str | None = Query(default=None, description="ISO date YYYY-MM-DD"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DetectionListResponse:
    query = select(DetectionResult).where(DetectionResult.owner_id == current_user.id)
    if media_type:
        query = query.where(DetectionResult.media_type == media_type)
    if prediction_label:
        query = query.where(DetectionResult.prediction_label == prediction_label)
    if status_filter:
        query = query.where(DetectionResult.status == status_filter)
    if date_from:
        try:
            dt_from = datetime.strptime(date_from, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            query = query.where(DetectionResult.created_at >= dt_from)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date_from format; use YYYY-MM-DD.")
    if date_to:
        try:
            dt_to = (
                datetime.strptime(date_to, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                + timedelta(days=1)
            )
            query = query.where(DetectionResult.created_at < dt_to)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date_to format; use YYYY-MM-DD.")

    if search:
        pattern = f"%{search.strip()}%"
        img_ids = select(UploadedImage.id).where(UploadedImage.original_filename.ilike(pattern))
        vid_ids = select(UploadedVideo.id).where(UploadedVideo.original_filename.ilike(pattern))
        aud_ids = select(UploadedAudio.id).where(UploadedAudio.original_filename.ilike(pattern))
        query = query.where(
            DetectionResult.image_id.in_(img_ids)
            | DetectionResult.video_id.in_(vid_ids)
            | DetectionResult.audio_id.in_(aud_ids)
            | DetectionResult.model_name.ilike(pattern)
        )

    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = (
        db.scalars(
            query.options(
                joinedload(DetectionResult.image),
                joinedload(DetectionResult.video),
                joinedload(DetectionResult.audio),
                joinedload(DetectionResult.gradcam_explanations),
                joinedload(DetectionResult.shap_explanations),
                joinedload(DetectionResult.frames),
                joinedload(DetectionResult.reports),
            )
            .order_by(desc(DetectionResult.created_at))
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        .unique()
        .all()
    )

    return DetectionListResponse(
        items=[serialize_detection(r) for r in rows],
        total=int(total),
        page=page,
        page_size=page_size,
    )


@router.get("/reports/all", response_model=list[ReportResponse])
def list_user_reports(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ReportResponse]:
    reports = db.scalars(
        select(Report)
        .where(Report.owner_id == current_user.id)
        .order_by(desc(Report.generated_at))
    ).all()
    return [
        ReportResponse(
            id=r.id,
            detection_id=r.detection_id,
            report_filename=r.report_filename,
            file_size_bytes=r.file_size_bytes,
            download_url=f"/api/v1/detections/reports/{r.id}/download",
            generated_at=r.generated_at,
        )
        for r in reports
    ]


@router.get("/reports/{report_id}/download")
def download_report(
    report_id: int,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    report = db.get(Report, report_id)
    if not report or (report.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")

    settings = get_settings()
    pdf_path = settings.storage_path / "reports" / report.report_filename
    if not pdf_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report file missing.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=report.report_filename,
    )


@router.get("/{detection_id}", response_model=DetectionResultResponse)
def get_detection(
    detection_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DetectionResultResponse:
    det = _load_detection(db, detection_id)
    if not det or (det.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection not found.")
    return serialize_detection(det)


@router.post("/{detection_id}/report", response_model=ReportResponse, status_code=status.HTTP_201_CREATED)
def create_report(
    detection_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ReportResponse:
    det = _load_detection(db, detection_id)
    if not det or (det.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection not found.")

    report = generate_pdf_report(db, det)
    log_audit_event(
        db,
        "report.generate",
        actor=current_user,
        resource_type="report",
        resource_id=report.id,
        request=request,
    )
    return ReportResponse(
        id=report.id,
        detection_id=report.detection_id,
        report_filename=report.report_filename,
        file_size_bytes=report.file_size_bytes,
        download_url=f"/api/v1/detections/reports/{report.id}/download",
        generated_at=report.generated_at,
    )


@router.post("/{detection_id}/assistant")
def ask_explanation_assistant(
    detection_id: int,
    payload: AssistantQuestionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Grounded AI Explanation Assistant answering strictly from stored analysis data."""
    det = _load_detection(db, detection_id)
    if not det or (det.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection not found.")
    return answer_detection_question(det, payload.question)


@router.delete("/{detection_id}", response_model=MessageResponse)
def delete_detection(
    detection_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MessageResponse:
    det = _load_detection(db, detection_id)
    if not det or (det.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection not found.")

    settings = get_settings()
    for r in det.reports:
        (settings.storage_path / "reports" / r.report_filename).unlink(missing_ok=True)
    for g in det.gradcam_explanations:
        (settings.storage_path / "heatmaps" / g.heatmap_filename).unlink(missing_ok=True)
        (settings.storage_path / "heatmaps" / g.overlay_filename).unlink(missing_ok=True)
    for s in det.shap_explanations:
        if s.plot_filename:
            (settings.storage_path / "heatmaps" / s.plot_filename).unlink(missing_ok=True)
    for f in det.frames:
        (settings.storage_path / "frames" / f.frame_filename).unlink(missing_ok=True)

    image_id = det.image_id
    video_id = det.video_id
    audio_id = det.audio_id
    db.delete(det)
    db.commit()

    # Delete original uploaded media & forensics files when no other detection references them
    if image_id:
        remaining_img = db.scalar(
            select(func.count(DetectionResult.id)).where(DetectionResult.image_id == image_id)
        ) or 0
        if remaining_img == 0:
            img = db.get(UploadedImage, image_id)
            if img:
                (settings.storage_path / "uploads" / "images" / img.storage_filename).unlink(
                    missing_ok=True
                )
                fm = img.forensic_metrics_json or {}
                if isinstance(fm, dict):
                    ela_name = (fm.get("ela") or {}).get("ela_filename")
                    if ela_name:
                        (settings.storage_path / "heatmaps" / ela_name).unlink(missing_ok=True)
                    boxes_name = fm.get("face_boxes_filename")
                    if boxes_name:
                        (settings.storage_path / "heatmaps" / boxes_name).unlink(missing_ok=True)
                db.delete(img)
                db.commit()

    if video_id:
        remaining_vid = db.scalar(
            select(func.count(DetectionResult.id)).where(DetectionResult.video_id == video_id)
        ) or 0
        if remaining_vid == 0:
            vid = db.get(UploadedVideo, video_id)
            if vid:
                (settings.storage_path / "uploads" / "videos" / vid.storage_filename).unlink(
                    missing_ok=True
                )
                db.delete(vid)
                db.commit()

    if audio_id:
        remaining_aud = db.scalar(
            select(func.count(DetectionResult.id)).where(DetectionResult.audio_id == audio_id)
        ) or 0
        if remaining_aud == 0:
            aud = db.get(UploadedAudio, audio_id)
            if aud:
                (settings.storage_path / "uploads" / "audio" / aud.storage_filename).unlink(
                    missing_ok=True
                )
                if aud.waveform_filename:
                    (settings.storage_path / "spectrograms" / aud.waveform_filename).unlink(
                        missing_ok=True
                    )
                if aud.spectrogram_filename:
                    (settings.storage_path / "spectrograms" / aud.spectrogram_filename).unlink(
                        missing_ok=True
                    )
                db.delete(aud)
                db.commit()

    log_audit_event(
        db,
        "detection.delete",
        actor=current_user,
        resource_type="detection",
        resource_id=detection_id,
        request=request,
    )
    return MessageResponse(message="Detection record and unreferenced media files deleted.")
