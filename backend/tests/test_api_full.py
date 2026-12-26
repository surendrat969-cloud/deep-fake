"""Comprehensive backend API, ML/Grad-CAM, Video, PDF, and RBAC tests."""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select


@pytest.fixture
def temp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate database, storage, and weights directory for tests."""
    db_file = tmp_path / "test_edds.db"
    storage_dir = tmp_path / "storage"
    weights_dir = tmp_path / "weights"
    storage_dir.mkdir()
    weights_dir.mkdir()

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("ML_WEIGHTS_DIR", str(weights_dir))
    monkeypatch.setenv("SECRET_KEY", "test-secret-key-at-least-32-chars-long-99999")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@example.com")
    monkeypatch.setenv("ADMIN_PASSWORD", "AdminPass123!")

    from app.core.config import get_settings
    from app.db.session import get_engine
    from app.services.inference import clear_model_cache

    get_settings.cache_clear()
    get_engine.cache_clear()
    clear_model_cache()

    from app.main import create_app

    app = create_app()
    with TestClient(app) as client:
        yield client, storage_dir, weights_dir

    get_settings.cache_clear()
    get_engine.cache_clear()
    clear_model_cache()


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_avi_bytes(tmp_path: Path) -> bytes:
    video_path = tmp_path / "sample.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (128, 128))
    for i in range(15):
        frame = np.full((128, 128, 3), i * 15 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path.read_bytes()


def _register_and_header(client: TestClient, email: str, password: str = "StrongPass123!"):
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Test User", "email": email, "password": password},
    )
    assert res.status_code == 201, res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}, res.json()


def test_full_auth_lifecycle_and_security_headers(temp_env) -> None:
    client, _, _ = temp_env
    # Register
    headers, reg = _register_and_header(client, "alice@example.com")
    assert reg["user"]["role"] == "user"
    assert "x-content-type-options" in client.get("/health").headers

    # Duplicate email rejected
    dup = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Alice 2", "email": "alice@example.com", "password": "Password123!"},
    )
    assert dup.status_code == 409

    # Wrong password rejected
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    # Refresh token
    ref = client.post("/api/v1/auth/refresh", json={"refresh_token": reg["refresh_token"]})
    assert ref.status_code == 200
    assert "access_token" in ref.json()

    # Profile update
    upd = client.put("/api/v1/auth/me", headers=headers, json={"organization": "AI Research Lab"})
    assert upd.status_code == 200
    assert upd.json()["organization"] == "AI Research Lab"

    # Forgot + reset password
    forgot = client.post("/api/v1/auth/forgot-password", json={"email": "alice@example.com"})
    assert forgot.status_code == 200
    reset_tok = forgot.json()["dev_reset_token"]
    assert reset_tok

    reset = client.post(
        "/api/v1/auth/reset-password",
        json={"token": reset_tok, "new_password": "NewStrongPassword9!"},
    )
    assert reset.status_code == 200

    # Reuse reset token rejected
    reset_again = client.post(
        "/api/v1/auth/reset-password",
        json={"token": reset_tok, "new_password": "AnotherPassword9!"},
    )
    assert reset_again.status_code == 400

    # Login with new password works
    new_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "NewStrongPassword9!"},
    )
    assert new_login.status_code == 200


def test_image_validation_and_honest_untrained_status(temp_env) -> None:
    client, _, _ = temp_env
    headers, _ = _register_and_header(client, "bob@example.com")

    # Spoofed extension / magic bytes rejected
    spoof = client.post(
        "/api/v1/images/upload",
        headers=headers,
        files={"file": ("fake.png", b"not-a-real-png-file-content", "image/png")},
    )
    assert spoof.status_code == 400

    # Valid PNG upload
    png_bytes = _make_png_bytes()
    up = client.post(
        "/api/v1/images/upload",
        headers=headers,
        files={"file": ("portrait.png", png_bytes, "image/png")},
    )
    assert up.status_code == 201, up.text
    image_id = up.json()["id"]

    # Analyze with NO weights -> MUST honestly report model_not_trained (never fabricate!)
    an = client.post(
        f"/api/v1/images/{image_id}/analyze",
        headers=headers,
        json={"model_name": "cnn_baseline", "generate_gradcam": True},
    )
    assert an.status_code == 200
    det = an.json()
    assert det["status"] == "model_not_trained"
    assert det["prediction_label"] is None
    assert det["confidence_score"] is None

    # Generate PDF report even for untrained record
    rep = client.post(f"/api/v1/detections/{det['id']}/report", headers=headers)
    assert rep.status_code == 201, rep.text
    dl = client.get(rep.json()["download_url"], headers=headers)
    assert dl.status_code == 200
    assert dl.content.startswith(b"%PDF")


def test_real_pytorch_inference_and_gradcam_with_checkpoint(temp_env) -> None:
    """Verify full PyTorch inference + Grad-CAM + PDF pipeline using a real checkpoint."""
    import sys
    import torch

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from ml.models.architectures import build_model

    client, _, weights_dir = temp_env
    model = build_model("cnn_baseline", num_classes=2, pretrained=False)
    torch.save(
        {
            "architecture": "cnn_baseline",
            "state_dict": model.state_dict(),
            "class_to_idx": {"real": 0, "fake": 1},
            "image_size": 224,
        },
        weights_dir / "cnn_baseline_deepfake.pt",
    )

    headers, _ = _register_and_header(client, "carol@example.com")
    up = client.post(
        "/api/v1/images/upload",
        headers=headers,
        files={"file": ("check.png", _make_png_bytes(160, 160), "image/png")},
    )
    assert up.status_code == 201
    an = client.post(
        f"/api/v1/images/{up.json()['id']}/analyze",
        headers=headers,
        json={"model_name": "cnn_baseline", "generate_gradcam": True, "generate_shap": False},
    )
    assert an.status_code == 200, an.text
    det = an.json()
    assert det["status"] == "completed"
    assert det["prediction_label"] in {"real", "fake"}
    assert 0.0 <= det["confidence_score"] <= 1.0
    assert len(det["gradcam_explanations"]) == 1

    # Heatmap endpoint serves valid PNG to owner
    overlay_url = det["gradcam_explanations"][0]["overlay_url"]
    img_res = client.get(overlay_url, headers=headers)
    assert img_res.status_code == 200
    assert img_res.content.startswith(b"\x89PNG")

    # Cross-user isolation: another user CANNOT view Carol's detection or heatmap
    other_headers, _ = _register_and_header(client, "mallory@example.com")
    assert client.get(f"/api/v1/detections/{det['id']}", headers=other_headers).status_code == 404
    assert client.get(overlay_url, headers=other_headers).status_code == 403

    # PDF with embedded Grad-CAM succeeds
    rep = client.post(f"/api/v1/detections/{det['id']}/report", headers=headers)
    assert rep.status_code == 201
    assert client.get(rep.json()["download_url"], headers=headers).content.startswith(b"%PDF")


def test_video_upload_and_frame_extraction(temp_env, tmp_path: Path) -> None:
    client, _, _ = temp_env
    headers, _ = _register_and_header(client, "dave@example.com")
    avi_bytes = _make_avi_bytes(tmp_path)

    up = client.post(
        "/api/v1/videos/upload",
        headers=headers,
        files={"file": ("clip.avi", avi_bytes, "video/x-msvideo")},
    )
    assert up.status_code == 201, up.text
    vid_id = up.json()["id"]

    an = client.post(
        f"/api/v1/videos/{vid_id}/analyze",
        headers=headers,
        json={"model_name": "efficientnet_b0", "sample_interval_seconds": 0.5, "max_frames": 10},
    )
    assert an.status_code == 200, an.text
    det_id = an.json()["id"]

    # BackgroundTasks runs synchronously inside TestClient before returning
    res = client.get(f"/api/v1/detections/{det_id}", headers=headers)
    assert res.status_code == 200
    det = res.json()
    assert det["frames_extracted"] >= 1
    assert len(det["frames"]) == det["frames_extracted"]
    assert det["status"] == "model_not_trained"


def test_user_and_admin_rbac_and_analytics(temp_env) -> None:
    client, _, _ = temp_env
    user_headers, _ = _register_and_header(client, "eve@example.com")

    # Regular user blocked from admin routes
    assert client.get("/api/v1/admin/analytics", headers=user_headers).status_code == 403
    assert client.get("/api/v1/admin/users", headers=user_headers).status_code == 403
    assert client.get("/api/v1/admin/audit-logs", headers=user_headers).status_code == 403

    # User dashboard works and has real DB stats
    dash = client.get("/api/v1/dashboard/user-stats", headers=user_headers)
    assert dash.status_code == 200
    assert dash.json()["total_analyses"] == 0

    # Admin login
    adm_login = client.post(
        "/api/v1/auth/login",
        json={"email": "admin@example.com", "password": "AdminPass123!"},
    )
    assert adm_login.status_code == 200, adm_login.text
    admin_headers = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}

    analytics = client.get("/api/v1/admin/analytics", headers=admin_headers)
    assert analytics.status_code == 200
    assert analytics.json()["total_users"] >= 2

    models = client.get("/api/v1/admin/models", headers=admin_headers)
    assert models.status_code == 200
    assert len(models.json()) == 7

    logs = client.get("/api/v1/admin/audit-logs", headers=admin_headers)
    assert logs.status_code == 200
    assert len(logs.json()) >= 1


def test_phase2_exif_metadata_and_forensics_pipeline(temp_env) -> None:
    """Verify EXIF extraction (including editing software tag), ELA heatmap, and ownership checks."""
    client, _, _ = temp_env
    headers, _ = _register_and_header(client, "forensics_owner@example.com")

    # 1. Stripped PNG -> honestly reports unavailable_or_stripped
    png_up = client.post(
        "/api/v1/images/upload",
        headers=headers,
        files={"file": ("stripped.png", _make_png_bytes(120, 120), "image/png")},
    )
    assert png_up.status_code == 201, png_up.text
    png_data = png_up.json()
    assert png_data["exif_metadata"]["status"] == "unavailable_or_stripped"
    assert "NOT proof" in png_data["exif_metadata"]["disclaimer"]
    assert "ela" in png_data["forensic_metrics"]
    assert png_data["forensic_metrics"]["sharpness_laplacian_var"] >= 0

    # 2. JPEG with real EXIF Make, Model, Software (Adobe Photoshop), and DateTimeOriginal
    arr = np.random.randint(0, 255, (140, 140, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[271] = "Canon"  # Make
    exif[272] = "EOS R6"  # Model
    exif[305] = "Adobe Photoshop 25.0"  # Software
    exif[306] = "2026:12:20 14:30:00"  # DateTime
    exif[36867] = "2026:12:20 14:10:00"  # DateTimeOriginal
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif, quality=92)
    jpg_up = client.post(
        "/api/v1/images/upload",
        headers=headers,
        files={"file": ("edited.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert jpg_up.status_code == 201, jpg_up.text
    jpg_id = jpg_up.json()["id"]

    f_res = client.get(f"/api/v1/images/{jpg_id}/forensics", headers=headers)
    assert f_res.status_code == 200, f_res.text
    f_payload = f_res.json()
    assert f_payload["exif_metadata"]["status"] == "available"
    assert f_payload["exif_metadata"]["camera_make"] == "Canon"
    assert f_payload["exif_metadata"]["camera_model"] == "EOS R6"
    assert f_payload["exif_metadata"]["editing_software_detected"] is True
    assert f_payload["exif_metadata"]["editing_software_match"] == "photoshop"
    assert f_payload["exif_metadata"]["datetime_original"] == "2026:12:20 14:10:00"
    assert f_payload["ela_url"]

    # Serve ELA PNG to owner
    ela_res = client.get(f_payload["ela_url"], headers=headers)
    assert ela_res.status_code == 200
    assert ela_res.content.startswith(b"\x89PNG")

    # Cross-user isolation on forensics JSON & ELA PNG
    other_headers, _ = _register_and_header(client, "intruder@example.com")
    assert client.get(f"/api/v1/images/{jpg_id}/forensics", headers=other_headers).status_code == 404
    assert client.get(f_payload["ela_url"], headers=other_headers).status_code == 403


def test_phases4_to_8_compare_assistant_pdf_history_admin_privacy(temp_env) -> None:
    """Verify multi-model compare, grounded assistant, upgraded PDF, date filters, admin daily monitoring, and privacy deletion."""
    client, storage_dir, _ = temp_env
    headers, _ = _register_and_header(client, "addon_user@example.com")

    # Upload & analyze image (no checkpoints in temp_env -> honest model_not_trained)
    up = client.post(
        "/api/v1/images/upload",
        headers=headers,
        files={"file": ("addon_test.png", _make_png_bytes(120, 120), "image/png")},
    )
    assert up.status_code == 201
    img_id = up.json()["id"]

    # Phase 4: Compare all models honestly
    cmp_res = client.post(f"/api/v1/images/{img_id}/compare", headers=headers)
    assert cmp_res.status_code == 200, cmp_res.text
    cmp_data = cmp_res.json()
    assert len(cmp_data["results"]) == 5
    assert all(r["status"] == "model_not_trained" for r in cmp_data["results"])

    # Analyze once to create detection record
    an = client.post(
        f"/api/v1/images/{img_id}/analyze",
        headers=headers,
        json={"model_name": "cnn_baseline", "generate_gradcam": True},
    )
    assert an.status_code == 200
    det_id = an.json()["id"]

    # Phase 5: Grounded AI Explanation Assistant
    asst = client.post(
        f"/api/v1/detections/{det_id}/assistant",
        headers=headers,
        json={"question": "Why did the model give this result?"},
    )
    assert asst.status_code == 200, asst.text
    assert "not currently have a trained checkpoint" in asst.json()["answer"]
    assert "model_findings" in asst.json()
    assert "NOT represent independent" in asst.json()["disclaimer"]

    # Phase 5: Upgraded PDF report with EXIF, forensics & ELA
    rep = client.post(f"/api/v1/detections/{det_id}/report", headers=headers)
    assert rep.status_code == 201, rep.text
    pdf_dl = client.get(rep.json()["download_url"], headers=headers)
    assert pdf_dl.status_code == 200
    assert pdf_dl.content.startswith(b"%PDF")

    # Phase 6: History date-range filtering
    h_today = client.get("/api/v1/detections?date_from=2020-01-01&date_to=2030-12-31", headers=headers)
    assert h_today.status_code == 200
    assert h_today.json()["total"] == 1
    h_empty = client.get("/api/v1/detections?date_from=2019-01-01&date_to=2019-12-31", headers=headers)
    assert h_empty.status_code == 200
    assert h_empty.json()["total"] == 0
    h_bad = client.get("/api/v1/detections?date_from=invalid-date", headers=headers)
    assert h_bad.status_code == 400

    # Phase 6: Admin daily_trends & recent_analyses
    adm_login = client.post(
        "/api/v1/auth/login",
        json={"email": "admin@example.com", "password": "AdminPass123!"},
    )
    adm_headers = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}
    adm_an = client.get("/api/v1/admin/analytics", headers=adm_headers)
    assert adm_an.status_code == 200
    assert len(adm_an.json()["daily_trends"]) >= 1
    assert len(adm_an.json()["recent_analyses"]) >= 1

    # Phase 8: Privacy retention setting & Delete All My Data
    priv = client.patch("/api/v1/auth/me/privacy", headers=headers, json={"retention_days": 7})
    assert priv.status_code == 200
    assert priv.json()["retention_days"] == 7

    # Confirm original image file exists before delete-all
    img_files_before = list((storage_dir / "uploads" / "images").glob("*"))
    assert len(img_files_before) == 1

    del_all = client.delete("/api/v1/auth/me/data", headers=headers)
    assert del_all.status_code == 200
    assert "Deleted 1 detections, 1 images" in del_all.json()["message"]

    # Confirm original image file & history record are gone from disk and DB
    img_files_after = [p for p in (storage_dir / "uploads" / "images").glob("*") if p.name != ".gitkeep"]
    assert len(img_files_after) == 0
    assert client.get("/api/v1/detections", headers=headers).json()["total"] == 0

