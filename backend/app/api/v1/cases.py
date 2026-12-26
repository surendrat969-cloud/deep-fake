"""Phase 24: Digital Forensic Case Management API (strict owner/admin RBAC + Case PDF)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_user, get_current_user_or_query_token
from app.db.session import get_db
from app.models.entities import CaseEvidence, CaseNote, DetectionResult, ForensicCase, User
from app.services.audit import log_audit_event
from app.services.case_report import build_case_pdf

router = APIRouter(prefix="/cases", tags=["Forensic Cases"])


class CreateCaseRequest(BaseModel):
    title: str = Field(min_length=3, max_length=180)
    description: str | None = Field(default=None, max_length=2000)
    priority: str = Field(default="medium", pattern="^(low|medium|high|critical)$")


class UpdateCaseRequest(BaseModel):
    title: str | None = Field(default=None, min_length=3, max_length=180)
    description: str | None = None
    status: str | None = Field(default=None, pattern="^(open|in_progress|closed)$")
    priority: str | None = Field(default=None, pattern="^(low|medium|high|critical)$")


class AddEvidenceRequest(BaseModel):
    detection_id: int
    label: str | None = Field(default=None, max_length=180)


class AddNoteRequest(BaseModel):
    content: str = Field(min_length=2, max_length=2000)


def _serialize(c: ForensicCase) -> dict:
    return {
        "id": c.id,
        "case_code": c.case_code,
        "title": c.title,
        "description": c.description,
        "status": c.status,
        "priority": c.priority,
        "closed_at": c.closed_at.isoformat() if c.closed_at else None,
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "updated_at": c.updated_at.isoformat() if c.updated_at else None,
        "report_url": f"/api/v1/cases/{c.id}/report",
        "evidence": [
            {
                "id": e.id,
                "detection_id": e.detection_id,
                "label": e.label,
                "media_type": e.media_type,
                "added_by_email": e.added_by_email,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in c.evidence_items
        ],
        "notes": [
            {
                "id": n.id,
                "author_email": n.author_email,
                "content": n.content,
                "created_at": n.created_at.isoformat() if n.created_at else None,
            }
            for n in c.notes
        ],
    }


def _load_case(db: Session, case_id: int, user: User) -> ForensicCase:
    c = db.scalar(
        select(ForensicCase)
        .options(joinedload(ForensicCase.evidence_items), joinedload(ForensicCase.notes))
        .where(ForensicCase.id == case_id)
    )
    if not c or (c.owner_id != user.id and user.role.name != "admin"):
        raise HTTPException(status_code=404, detail="Case not found.")
    return c


@router.get("")
def list_cases(
    search: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    query = select(ForensicCase).options(
        joinedload(ForensicCase.evidence_items), joinedload(ForensicCase.notes)
    )
    if current_user.role.name != "admin":
        query = query.where(ForensicCase.owner_id == current_user.id)
    if status_filter:
        query = query.where(ForensicCase.status == status_filter)
    if search:
        pat = f"%{search.strip()}%"
        query = query.where(ForensicCase.title.ilike(pat) | ForensicCase.case_code.ilike(pat))
    rows = db.scalars(query.order_by(desc(ForensicCase.updated_at))).unique().all()
    return [_serialize(r) for r in rows]


@router.post("", status_code=status.HTTP_201_CREATED)
def create_case(
    payload: CreateCaseRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    year = datetime.now(timezone.utc).year
    code = f"CASE-{year}-{uuid.uuid4().hex[:6].upper()}"
    c = ForensicCase(
        case_code=code,
        owner_id=current_user.id,
        title=payload.title.strip(),
        description=payload.description.strip() if payload.description else None,
        priority=payload.priority,
        status="open",
    )
    db.add(c)
    db.commit()
    db.refresh(c)
    log_audit_event(db, "case.create", actor=current_user, resource_type="case", resource_id=c.id, request=request)
    return _serialize(_load_case(db, c.id, current_user))


@router.get("/{case_id}")
def get_case(case_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    return _serialize(_load_case(db, case_id, current_user))


@router.patch("/{case_id}")
def update_case(
    case_id: int,
    payload: UpdateCaseRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    c = _load_case(db, case_id, current_user)
    if payload.title is not None:
        c.title = payload.title.strip()
    if payload.description is not None:
        c.description = payload.description.strip() or None
    if payload.priority is not None:
        c.priority = payload.priority
    if payload.status is not None:
        c.status = payload.status
        c.closed_at = datetime.now(timezone.utc) if payload.status == "closed" else None
    db.commit()
    log_audit_event(db, "case.update", actor=current_user, resource_type="case", resource_id=c.id, request=request)
    return _serialize(_load_case(db, c.id, current_user))


@router.post("/{case_id}/evidence", status_code=status.HTTP_201_CREATED)
def add_case_evidence(
    case_id: int,
    payload: AddEvidenceRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    c = _load_case(db, case_id, current_user)
    det = db.get(DetectionResult, payload.detection_id)
    if not det or (det.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=404, detail="Detection record not found or unauthorized.")
    label = payload.label or f"Detection #{det.id} ({det.media_type})"
    db.add(
        CaseEvidence(
            case_id=c.id,
            detection_id=det.id,
            label=label,
            media_type=det.media_type,
            added_by_email=current_user.email,
        )
    )
    db.commit()
    log_audit_event(db, "case.add_evidence", actor=current_user, resource_type="case", resource_id=c.id, request=request)
    return _serialize(_load_case(db, c.id, current_user))


@router.post("/{case_id}/notes", status_code=status.HTTP_201_CREATED)
def add_case_note(
    case_id: int,
    payload: AddNoteRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    c = _load_case(db, case_id, current_user)
    db.add(
        CaseNote(
            case_id=c.id,
            author_user_id=current_user.id,
            author_email=current_user.email,
            content=payload.content.strip(),
        )
    )
    db.commit()
    log_audit_event(db, "case.add_note", actor=current_user, resource_type="case", resource_id=c.id, request=request)
    return _serialize(_load_case(db, c.id, current_user))


@router.get("/{case_id}/report")
def download_case_report(
    case_id: int,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    c = _load_case(db, case_id, current_user)
    pdf = build_case_pdf(c)
    return FileResponse(pdf, media_type="application/pdf", filename=pdf.name)
