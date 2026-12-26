"""Authentication and user profile REST API endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    generate_reset_token,
    hash_password,
    hash_reset_token,
    verify_password,
)
from app.db.session import get_db
from app.models.entities import (
    DetectionResult,
    PasswordResetToken,
    Role,
    UploadedAudio,
    UploadedImage,
    UploadedVideo,
    User,
)
from app.schemas.auth import (
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    MessageResponse,
    RefreshTokenRequest,
    RegisterRequest,
    ResetPasswordRequest,
    TokenResponse,
    UpdatePrivacyRequest,
    UpdateProfileRequest,
    UserResponse,
)
from app.services.audit import log_audit_event
from app.services.serializers import serialize_user

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)) -> TokenResponse:
    settings = get_settings()
    email = payload.email.strip().lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    role = db.scalar(select(Role).where(Role.name == "user"))
    if not role:
        role = Role(name="user", description="Standard user role")
        db.add(role)
        db.flush()

    user = User(
        full_name=payload.full_name.strip(),
        email=email,
        hashed_password=hash_password(payload.password),
        organization=payload.organization.strip() if payload.organization else None,
        role_id=role.id,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    user = db.scalar(select(User).options(joinedload(User.role)).where(User.id == user.id))

    log_audit_event(
        db, "auth.register", actor=user, resource_type="user", resource_id=user.id, request=request
    )
    return TokenResponse(
        access_token=create_access_token(user.id, user.email, user.role.name),
        refresh_token=create_refresh_token(user.id),
        expires_in_minutes=settings.access_token_expire_minutes,
        user=serialize_user(user),
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)) -> TokenResponse:
    settings = get_settings()
    email = payload.email.strip().lower()
    user = db.scalar(select(User).options(joinedload(User.role)).where(User.email == email))
    if not user or not verify_password(payload.password, user.hashed_password):
        log_audit_event(
            db, "auth.login_failed", actor_email=email, status="failed", request=request
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been deactivated. Contact an administrator.",
        )

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    log_audit_event(
        db, "auth.login", actor=user, resource_type="user", resource_id=user.id, request=request
    )
    return TokenResponse(
        access_token=create_access_token(user.id, user.email, user.role.name),
        refresh_token=create_refresh_token(user.id),
        expires_in_minutes=settings.access_token_expire_minutes,
        user=serialize_user(user),
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh_token(payload: RefreshTokenRequest, db: Session = Depends(get_db)) -> TokenResponse:
    settings = get_settings()
    try:
        decoded = decode_token(payload.refresh_token, expected_type="refresh")
        user_id = int(decoded["sub"])
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token.",
        )

    user = db.scalar(select(User).options(joinedload(User.role)).where(User.id == user_id))
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account not found or inactive.",
        )
    return TokenResponse(
        access_token=create_access_token(user.id, user.email, user.role.name),
        refresh_token=create_refresh_token(user.id),
        expires_in_minutes=settings.access_token_expire_minutes,
        user=serialize_user(user),
    )


@router.post("/logout", response_model=MessageResponse)
def logout(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MessageResponse:
    log_audit_event(
        db,
        "auth.logout",
        actor=current_user,
        resource_type="user",
        resource_id=current_user.id,
        request=request,
    )
    return MessageResponse(message="Logged out successfully.")


@router.post("/forgot-password", response_model=MessageResponse)
def forgot_password(
    payload: ForgotPasswordRequest, request: Request, db: Session = Depends(get_db)
) -> MessageResponse:
    settings = get_settings()
    email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    dev_token = None
    if user:
        raw, token_hash = generate_reset_token()
        db.add(
            PasswordResetToken(
                user_id=user.id,
                token_hash=token_hash,
                expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
            )
        )
        db.commit()
        log_audit_event(
            db, "auth.forgot_password", actor=user, resource_type="user", resource_id=user.id, request=request
        )
        if not settings.is_production:
            dev_token = raw

    return MessageResponse(
        message="If an account matches that email, a password reset link/token has been generated.",
        dev_reset_token=dev_token,
    )


@router.post("/reset-password", response_model=MessageResponse)
def reset_password(
    payload: ResetPasswordRequest, request: Request, db: Session = Depends(get_db)
) -> MessageResponse:
    token_hash = hash_reset_token(payload.token)
    reset_row = db.scalar(
        select(PasswordResetToken).where(PasswordResetToken.token_hash == token_hash)
    )
    now = datetime.now(timezone.utc)
    if not reset_row or reset_row.used_at is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or already-used reset token.",
        )
    expires = reset_row.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires < now:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset token has expired.",
        )

    user = db.get(User, reset_row.user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Account not found.")

    user.hashed_password = hash_password(payload.new_password)
    reset_row.used_at = now
    db.commit()
    log_audit_event(
        db, "auth.reset_password", actor=user, resource_type="user", resource_id=user.id, request=request
    )
    return MessageResponse(message="Password has been reset. You can now log in.")


@router.get("/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    return serialize_user(current_user)


@router.put("/me", response_model=UserResponse)
def update_me(
    payload: UpdateProfileRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserResponse:
    if payload.full_name is not None:
        current_user.full_name = payload.full_name.strip()
    if payload.organization is not None:
        current_user.organization = payload.organization.strip() or None
    if payload.bio is not None:
        current_user.bio = payload.bio.strip() or None
    db.commit()
    db.refresh(current_user)
    log_audit_event(
        db, "auth.profile_update", actor=current_user, resource_type="user", resource_id=current_user.id, request=request
    )
    return serialize_user(current_user)


@router.post("/change-password", response_model=MessageResponse)
def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MessageResponse:
    if not verify_password(payload.current_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )
    current_user.hashed_password = hash_password(payload.new_password)
    db.commit()
    log_audit_event(
        db, "auth.change_password", actor=current_user, resource_type="user", resource_id=current_user.id, request=request
    )
    return MessageResponse(message="Password updated successfully.")


@router.patch("/me/privacy", response_model=UserResponse)
def update_privacy_settings(
    payload: UpdatePrivacyRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserResponse:
    """Update user-controlled retention / automatic file deletion preference."""
    current_user.retention_days = payload.retention_days
    db.commit()
    db.refresh(current_user)
    log_audit_event(
        db,
        "privacy.update_retention",
        actor=current_user,
        resource_type="user",
        resource_id=current_user.id,
        request=request,
        details={"retention_days": payload.retention_days},
    )
    return serialize_user(current_user)


@router.delete("/me/data", response_model=MessageResponse)
def delete_all_my_data(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Permanently delete all uploaded media, detections, heatmaps, frames, and PDF reports owned by the user."""
    settings = get_settings()
    dets = (
        db.scalars(
            select(DetectionResult)
            .options(
                joinedload(DetectionResult.gradcam_explanations),
                joinedload(DetectionResult.shap_explanations),
                joinedload(DetectionResult.frames),
                joinedload(DetectionResult.reports),
            )
            .where(DetectionResult.owner_id == current_user.id)
        )
        .unique()
        .all()
    )
    for det in dets:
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
        db.delete(det)

    imgs = db.scalars(select(UploadedImage).where(UploadedImage.owner_id == current_user.id)).all()
    for img in imgs:
        (settings.storage_path / "uploads" / "images" / img.storage_filename).unlink(missing_ok=True)
        fm = img.forensic_metrics_json or {}
        if isinstance(fm, dict):
            ela_name = (fm.get("ela") or {}).get("ela_filename")
            if ela_name:
                (settings.storage_path / "heatmaps" / ela_name).unlink(missing_ok=True)
            boxes_name = fm.get("face_boxes_filename")
            if boxes_name:
                (settings.storage_path / "heatmaps" / boxes_name).unlink(missing_ok=True)
        db.delete(img)

    vids = db.scalars(select(UploadedVideo).where(UploadedVideo.owner_id == current_user.id)).all()
    for vid in vids:
        (settings.storage_path / "uploads" / "videos" / vid.storage_filename).unlink(missing_ok=True)
        db.delete(vid)

    auds = db.scalars(select(UploadedAudio).where(UploadedAudio.owner_id == current_user.id)).all()
    for aud in auds:
        (settings.storage_path / "uploads" / "audio" / aud.storage_filename).unlink(missing_ok=True)
        if aud.waveform_filename:
            (settings.storage_path / "spectrograms" / aud.waveform_filename).unlink(missing_ok=True)
        if aud.spectrogram_filename:
            (settings.storage_path / "spectrograms" / aud.spectrogram_filename).unlink(missing_ok=True)
        db.delete(aud)

    db.commit()
    log_audit_event(
        db,
        "privacy.delete_all_data",
        actor=current_user,
        resource_type="user",
        resource_id=current_user.id,
        request=request,
        details={
            "images_deleted": len(imgs),
            "videos_deleted": len(vids),
            "audio_deleted": len(auds),
            "detections_deleted": len(dets),
        },
    )
    return MessageResponse(
        message=(
            f"Deleted {len(dets)} detections, {len(imgs)} images, "
            f"{len(vids)} videos, and {len(auds)} audio files permanently."
        )
    )
