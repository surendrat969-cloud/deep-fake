"""Phase 23: Model Robustness Testing API."""

from __future__ import annotations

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
)
from app.db.session import get_db
from app.models.entities import RobustnessTest, UploadedAudio, UploadedImage, User
from app.services.audit import log_audit_event
from app.services.inference import ModelNotTrainedError
from app.services.media import inspect_image_file
from app.services.robustness import run_audio_robustness_suite, run_image_robustness_suite

router = APIRouter(prefix="/robustness", tags=["Model Robustness"])


def _serialize(row: RobustnessTest) -> dict:
    return {
        "id": row.id,
        "media_type": row.media_type,
        "model_name": row.model_name,
        "original_prediction": row.original_prediction,
        "original_confidence": row.original_confidence,
        "flip_rate": row.flip_rate,
        "max_confidence_drop": row.max_confidence_drop,
        "results": row.results_json,
        "summary": row.summary,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.get("")
def list_robustness_tests(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    rows = db.scalars(
        select(RobustnessTest)
        .where(RobustnessTest.owner_id == current_user.id)
        .order_by(desc(RobustnessTest.created_at))
        .limit(30)
    ).all()
    return [_serialize(r) for r in rows]


@router.post("/test-image", status_code=status.HTTP_201_CREATED)
async def test_image_robustness(
    request: Request,
    file: UploadFile = File(...),
    model_name: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    raw = await file.read()
    safe = sanitize_filename(file.filename or "robust.png")
    ok, mime = verify_image_signature(raw, safe)
    if not ok:
        raise HTTPException(status_code=400, detail=mime)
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

    m_name = model_name or settings.active_image_model
    try:
        res = run_image_robustness_suite(dest, m_name)
    except ModelNotTrainedError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    row = RobustnessTest(
        owner_id=current_user.id,
        media_type="image",
        image_id=img.id,
        model_name=m_name,
        original_prediction=res["original_prediction"],
        original_confidence=res["original_confidence"],
        flip_rate=res["flip_rate"],
        max_confidence_drop=res["max_confidence_drop"],
        results_json=res,
        summary=res["summary"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    log_audit_event(db, "robustness.image", actor=current_user, resource_type="robustness", resource_id=row.id, request=request)
    return _serialize(row)


@router.post("/test-audio", status_code=status.HTTP_201_CREATED)
async def test_audio_robustness(
    request: Request,
    file: UploadFile = File(...),
    model_name: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    raw = await file.read()
    safe = sanitize_filename(file.filename or "robust.wav")
    ok, mime = verify_audio_signature(raw, safe)
    if not ok:
        raise HTTPException(status_code=400, detail=mime)
    s_name = generate_storage_filename(safe, ".wav")
    dest = settings.storage_path / "uploads" / "audio" / s_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    aud = UploadedAudio(
        owner_id=current_user.id,
        original_filename=safe,
        storage_filename=s_name,
        mime_type=mime,
        file_size_bytes=len(raw),
        sha256_hash=sha256_bytes(raw),
    )
    db.add(aud)
    db.flush()

    m_name = model_name or settings.active_audio_model
    try:
        res = run_audio_robustness_suite(dest, m_name)
    except ModelNotTrainedError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    row = RobustnessTest(
        owner_id=current_user.id,
        media_type="audio",
        audio_id=aud.id,
        model_name=m_name,
        original_prediction=res["original_prediction"],
        original_confidence=res["original_confidence"],
        flip_rate=res["flip_rate"],
        max_confidence_drop=res["max_confidence_drop"],
        results_json=res,
        summary=res["summary"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    log_audit_event(db, "robustness.audio", actor=current_user, resource_type="robustness", resource_id=row.id, request=request)
    return _serialize(row)
