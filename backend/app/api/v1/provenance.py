"""Phase 21: Media Authenticity & Provenance Verification (C2PA / XMP) API."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.validation import sanitize_filename
from app.db.session import get_db
from app.models.entities import ProvenanceCheck, User
from app.services.audit import log_audit_event
from app.services.provenance import verify_media_provenance

router = APIRouter(prefix="/provenance", tags=["Media Provenance"])


def _serialize(row: ProvenanceCheck) -> dict:
    return {
        "id": row.id,
        "original_filename": row.original_filename,
        "media_format": row.media_format,
        "file_size_bytes": row.file_size_bytes,
        "sha256_hash": row.sha256_hash,
        "credential_status": row.credential_status,
        "c2pa_detected": row.c2pa_detected,
        "signature_verified": row.signature_verified,
        "summary": row.summary,
        "details": row.details_json,
        "disclaimer": row.disclaimer,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.post("/verify", status_code=status.HTTP_201_CREATED)
async def verify_provenance(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    raw = await file.read()
    if len(raw) == 0 or len(raw) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File must be non-empty and under 50 MB.")
    safe = sanitize_filename(file.filename or "media.bin")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / safe
        tmp_path.write_bytes(raw)
        result = verify_media_provenance(raw, safe, tmp_path)

    row = ProvenanceCheck(
        owner_id=current_user.id,
        original_filename=result["original_filename"],
        media_format=result["media_format"],
        file_size_bytes=result["file_size_bytes"],
        sha256_hash=result["sha256_hash"],
        credential_status=result["credential_status"],
        c2pa_detected=result["c2pa_detected"],
        signature_verified=result["signature_verified"],
        summary=result["summary"],
        details_json=result["details"],
        disclaimer=result["disclaimer"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    log_audit_event(
        db, "provenance.verify", actor=current_user, resource_type="provenance", resource_id=row.id, request=request
    )
    return _serialize(row)


@router.get("")
def list_provenance_checks(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    rows = db.scalars(
        select(ProvenanceCheck)
        .where(ProvenanceCheck.owner_id == current_user.id)
        .order_by(desc(ProvenanceCheck.created_at))
        .limit(30)
    ).all()
    return [_serialize(r) for r in rows]
