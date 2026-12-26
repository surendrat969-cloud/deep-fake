"""Phase 25: Bulk Media Detection API (multi-image upload, background processing, retry, CSV/PDF export)."""

from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_user, get_current_user_or_query_token
from app.core.config import get_settings
from app.core.validation import (
    generate_storage_filename,
    sanitize_filename,
    sha256_bytes,
    verify_image_signature,
)
from app.db.session import get_db, get_session_factory
from app.models.entities import BulkBatch, BulkBatchItem, DetectionResult, UploadedImage, User
from app.services.audit import log_audit_event
from app.services.case_report import build_bulk_pdf
from app.services.inference import ModelNotTrainedError, run_image_inference
from app.services.media import inspect_image_file

router = APIRouter(prefix="/bulk", tags=["Bulk Detection"])
MAX_BULK_FILES = 20


def _process_bulk_batch(batch_id: int) -> None:
    settings = get_settings()
    db = get_session_factory()()
    try:
        batch = db.scalar(
            select(BulkBatch).options(joinedload(BulkBatch.items)).where(BulkBatch.id == batch_id)
        )
        if not batch:
            return
        batch.status = "processing"
        db.commit()

        done = 0
        failed = 0
        for item in batch.items:
            if item.status == "completed":
                done += 1
                continue
            if not item.image_id:
                item.status = "failed"
                failed += 1
                batch.completed_files = done
                batch.failed_files = failed
                db.commit()
                continue
            img = db.get(UploadedImage, item.image_id)
            if not img:
                item.status = "failed"
                item.error_message = "Image record missing."
                failed += 1
                batch.completed_files = done
                batch.failed_files = failed
                db.commit()
                continue

            item.status = "processing"
            db.commit()
            path = settings.storage_path / "uploads" / "images" / img.storage_filename
            try:
                out = run_image_inference(path, batch.model_name, generate_gradcam=False, generate_shap=False)
                det = DetectionResult(
                    owner_id=batch.owner_id,
                    media_type="image",
                    image_id=img.id,
                    model_name=out.model_name,
                    model_version=out.model_version,
                    status="completed",
                    progress_percent=100,
                    prediction_label=out.prediction_label,
                    verdict_text=out.verdict_text,
                    confidence_score=out.confidence_score,
                    fake_probability=out.fake_probability,
                    real_probability=out.real_probability,
                    inference_device=out.inference_device,
                    inference_time_ms=out.inference_time_ms,
                    analyzed_at=datetime.now(timezone.utc),
                    summary=f"Bulk batch {batch.batch_code}: {out.verdict_text} ({out.confidence_score * 100:.1f}%).",
                )
                db.add(det)
                db.flush()
                item.detection_id = det.id
                item.status = "completed"
                item.prediction_label = out.prediction_label
                item.confidence_score = out.confidence_score
                item.error_message = None
                done += 1
            except ModelNotTrainedError as exc:
                item.status = "model_not_trained"
                item.error_message = str(exc)
                failed += 1
            except Exception as exc:
                item.status = "failed"
                item.error_message = f"Error: {type(exc).__name__}"
                failed += 1

            batch.completed_files = done
            batch.failed_files = failed
            db.commit()

        batch.completed_files = done
        batch.failed_files = failed
        batch.status = "completed" if failed == 0 else "partial_failure"
        db.commit()
    finally:
        db.close()


def _serialize(b: BulkBatch) -> dict:
    total = max(b.total_files, 1)
    pct = int(((b.completed_files + b.failed_files) / total) * 100)
    return {
        "id": b.id,
        "batch_code": b.batch_code,
        "model_name": b.model_name,
        "status": b.status,
        "total_files": b.total_files,
        "completed_files": b.completed_files,
        "failed_files": b.failed_files,
        "progress_percent": min(pct, 100),
        "csv_url": f"/api/v1/bulk/{b.id}/export/csv",
        "pdf_url": f"/api/v1/bulk/{b.id}/export/pdf",
        "created_at": b.created_at.isoformat() if b.created_at else None,
        "items": [
            {
                "id": it.id,
                "original_filename": it.original_filename,
                "image_id": it.image_id,
                "detection_id": it.detection_id,
                "status": it.status,
                "prediction_label": it.prediction_label,
                "confidence_score": it.confidence_score,
                "error_message": it.error_message,
            }
            for it in b.items
        ],
    }


@router.get("")
def list_batches(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    rows = (
        db.scalars(
            select(BulkBatch)
            .options(joinedload(BulkBatch.items))
            .where(BulkBatch.owner_id == current_user.id)
            .order_by(desc(BulkBatch.created_at))
            .limit(20)
        )
        .unique()
        .all()
    )
    return [_serialize(r) for r in rows]


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def create_bulk_batch(
    background_tasks: BackgroundTasks,
    request: Request,
    files: list[UploadFile] = File(...),
    model_name: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one image.")
    if len(files) > MAX_BULK_FILES:
        raise HTTPException(status_code=400, detail=f"Maximum {MAX_BULK_FILES} images per batch.")

    settings = get_settings()
    chosen_model = model_name or settings.active_image_model
    batch = BulkBatch(
        batch_code=f"BULK-{uuid.uuid4().hex[:8].upper()}",
        owner_id=current_user.id,
        model_name=chosen_model,
        status="pending",
        total_files=len(files),
    )
    db.add(batch)
    db.flush()

    max_bytes = settings.max_image_size_mb * 1024 * 1024
    for f in files:
        raw = await f.read()
        safe = sanitize_filename(f.filename or "image.png")
        if len(raw) > max_bytes:
            db.add(
                BulkBatchItem(
                    batch_id=batch.id,
                    original_filename=safe,
                    status="failed",
                    error_message=f"Exceeds {settings.max_image_size_mb} MB limit.",
                )
            )
            continue
        ok, mime = verify_image_signature(raw, safe)
        if not ok:
            db.add(BulkBatchItem(batch_id=batch.id, original_filename=safe, status="failed", error_message=mime))
            continue

        s_name = generate_storage_filename(safe, ".png")
        dest = settings.storage_path / "uploads" / "images" / s_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        meta = inspect_image_file(dest)
        img = UploadedImage(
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
        db.add(img)
        db.flush()
        db.add(
            BulkBatchItem(
                batch_id=batch.id,
                original_filename=safe,
                image_id=img.id,
                status="pending",
            )
        )

    db.commit()
    background_tasks.add_task(_process_bulk_batch, batch.id)
    log_audit_event(db, "bulk.create", actor=current_user, resource_type="bulk", resource_id=batch.id, request=request)
    loaded = db.scalar(select(BulkBatch).options(joinedload(BulkBatch.items)).where(BulkBatch.id == batch.id))
    return _serialize(loaded)


@router.get("/{batch_id}")
def get_batch(batch_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    b = db.scalar(select(BulkBatch).options(joinedload(BulkBatch.items)).where(BulkBatch.id == batch_id))
    if not b or (b.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=404, detail="Batch not found.")
    return _serialize(b)


@router.post("/{batch_id}/retry-failed")
def retry_failed(
    batch_id: int,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    b = db.scalar(select(BulkBatch).options(joinedload(BulkBatch.items)).where(BulkBatch.id == batch_id))
    if not b or (b.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=404, detail="Batch not found.")
    for item in b.items:
        if item.status in {"failed", "model_not_trained"} and item.image_id:
            item.status = "pending"
            item.error_message = None
    b.status = "pending"
    db.commit()
    background_tasks.add_task(_process_bulk_batch, b.id)
    return _serialize(b)


@router.get("/{batch_id}/export/csv")
def export_csv(
    batch_id: int,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    b = db.scalar(select(BulkBatch).options(joinedload(BulkBatch.items)).where(BulkBatch.id == batch_id))
    if not b or (b.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=404, detail="Batch not found.")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["filename", "status", "prediction_label", "confidence_score", "detection_id", "error"])
    for it in b.items:
        writer.writerow([it.original_filename, it.status, it.prediction_label or "", it.confidence_score or "", it.detection_id or "", it.error_message or ""])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{b.batch_code}.csv"'},
    )


@router.get("/{batch_id}/export/pdf")
def export_pdf(
    batch_id: int,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    b = db.scalar(select(BulkBatch).options(joinedload(BulkBatch.items)).where(BulkBatch.id == batch_id))
    if not b or (b.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=404, detail="Batch not found.")
    pdf = build_bulk_pdf(b)
    return FileResponse(pdf, media_type="application/pdf", filename=pdf.name)
