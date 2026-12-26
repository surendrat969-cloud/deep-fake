"""Phases 20–25 tests: Multimodal fusion, C2PA Provenance, Benchmarks, Robustness, Cases & Bulk detection."""

from __future__ import annotations

import io
import struct
import sys
import wave
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def suite_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_phases_20_25.db"
    storage_dir = tmp_path / "storage"
    weights_dir = tmp_path / "weights"
    storage_dir.mkdir()
    weights_dir.mkdir()

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("ML_WEIGHTS_DIR", str(weights_dir))
    monkeypatch.setenv("SECRET_KEY", "test-phases-20-25-secret-key-at-least-32-chars")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@example.com")
    monkeypatch.setenv("ADMIN_PASSWORD", "AdminPass123!")

    from app.core.config import get_settings
    from app.db.session import get_engine
    from app.services.audio_inference import clear_audio_model_cache
    from app.services.inference import clear_model_cache

    get_settings.cache_clear()
    get_engine.cache_clear()
    clear_model_cache()
    clear_audio_model_cache()

    from app.main import create_app

    with TestClient(create_app()) as client:
        yield client, storage_dir, weights_dir

    get_settings.cache_clear()
    get_engine.cache_clear()
    clear_model_cache()
    clear_audio_model_cache()


def _make_png_bytes(width: int = 128, height: int = 128, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_png_with_cabx_chunk() -> bytes:
    """Inject a synthetic PNG 'caBX' chunk to test honest C2PA marker detection."""
    base = _make_png_bytes(64, 64)
    # Insert right after 8-byte PNG signature + IHDR chunk
    ihdr_len = int.from_bytes(base[8:12], "big")
    insert_at = 8 + 12 + ihdr_len
    payload = b"jumb c2pa synthetic test marker"
    chunk_type = b"caBX"
    crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
    cabx = struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)
    return base[:insert_at] + cabx + base[insert_at:]


def _make_wav_bytes(duration_s: float = 1.5, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    sig = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    pcm = np.int16(np.clip(sig, -1.0, 1.0) * 32767)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _save_cnn_checkpoint(weights_dir: Path) -> None:
    import torch

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from ml.models.architectures import build_model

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


def _auth_header(client: TestClient, email: str) -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Forensic Tester", "email": email, "password": "StrongPassword123!"},
    )
    assert res.status_code == 201, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_phase20_multimodal_fusion_math_and_api(suite_env) -> None:
    """Verify weighted fusion math (consistent/inconsistent/single) and real API upload handling."""
    from app.services.multimodal import fuse_modalities

    # Consistent fake
    f1 = fuse_modalities(0.8, 0.6, visual_weight=0.6, audio_weight=0.4)
    assert f1["av_consistency"] == "consistent"
    assert f1["combined_fake_probability"] == pytest.approx(0.72, abs=1e-4)
    assert f1["prediction_label"] == "fake"

    # Inconsistent visual real vs audio fake
    f2 = fuse_modalities(0.2, 0.9, visual_weight=0.6, audio_weight=0.4)
    assert f2["av_consistency"] == "inconsistent"
    assert f2["combined_fake_probability"] == pytest.approx(0.48, abs=1e-4)
    assert f2["prediction_label"] == "real"

    # Single modality fallback
    f3 = fuse_modalities(0.75, None)
    assert f3["av_consistency"] == "single_modality"
    assert f3["modalities_used"] == ["visual"]

    # API test without weights -> honest model_not_trained
    client, _, _ = suite_env
    headers = _auth_header(client, "mm_user@example.com")
    empty = client.post("/api/v1/multimodal/analyze", headers=headers)
    assert empty.status_code == 400

    res = client.post(
        "/api/v1/multimodal/analyze",
        headers=headers,
        files=[
            ("image_file", ("frame.png", _make_png_bytes(96, 96), "image/png")),
            ("audio_file", ("voice.wav", _make_wav_bytes(1.2), "audio/wav")),
        ],
        data={"visual_weight": "0.7", "audio_weight": "0.3"},
    )
    assert res.status_code == 200, res.text
    mm = res.json()
    assert mm["source_type"] == "image_plus_audio"
    assert mm["status"] == "model_not_trained"
    assert mm["prediction_label"] is None
    assert mm["av_consistency"] == "unavailable"

    listed = client.get("/api/v1/multimodal", headers=headers)
    assert listed.status_code == 200
    assert len(listed.json()) == 1


def test_phase21_provenance_c2pa_honesty(suite_env) -> None:
    """Stripped PNG -> unavailable; PNG with caBX chunk -> unsupported (never falsely 'valid')."""
    client, _, _ = suite_env
    headers = _auth_header(client, "prov_user@example.com")

    clean = client.post(
        "/api/v1/provenance/verify",
        headers=headers,
        files={"file": ("plain.png", _make_png_bytes(64, 64), "image/png")},
    )
    assert clean.status_code == 201, clean.text
    c_data = clean.json()
    assert c_data["credential_status"] == "unavailable"
    assert c_data["c2pa_detected"] is False
    assert c_data["signature_verified"] is False
    assert len(c_data["sha256_hash"]) == 64

    marked = client.post(
        "/api/v1/provenance/verify",
        headers=headers,
        files={"file": ("marked.png", _make_png_with_cabx_chunk(), "image/png")},
    )
    assert marked.status_code == 201, marked.text
    m_data = marked.json()
    assert m_data["c2pa_detected"] is True
    assert m_data["credential_status"] == "unsupported"
    assert m_data["signature_verified"] is False
    assert m_data["details"]["png_cabx_chunk"] is True

    # Cross-user list isolation
    other = _auth_header(client, "prov_other@example.com")
    assert client.get("/api/v1/provenance", headers=other).json() == []


def test_phase22_benchmarks_latency_pdf_and_path_guard(suite_env) -> None:
    """Verify real latency probe with CNN checkpoint, PDF export, and ml/data path restriction."""
    client, _, weights_dir = suite_env
    _save_cnn_checkpoint(weights_dir)
    headers = _auth_header(client, "bench_user@example.com")

    lat = client.post(
        "/api/v1/benchmarks/latency",
        headers=headers,
        json={"name": "CNN Latency Test", "model_names": ["cnn_baseline", "efficientnet_b0"], "runs_per_model": 2},
    )
    assert lat.status_code == 201, lat.text
    data = lat.json()
    models_by_name = {m["model_name"]: m for m in data["results"]["models"]}
    assert models_by_name["cnn_baseline"]["status"] == "measured"
    assert models_by_name["cnn_baseline"]["mean_ms"] > 0
    assert models_by_name["efficientnet_b0"]["status"] == "model_not_trained"

    # Benchmark PDF download
    pdf_res = client.get(data["report_url"], headers=headers)
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF")

    # Security guard: dataset path outside ml/data/ must be rejected with 400
    bad_path = client.post(
        "/api/v1/benchmarks/dataset",
        headers=headers,
        json={"name": "Path Escape Attempt", "dataset_path": "../../Windows/System32"},
    )
    assert bad_path.status_code == 400
    assert "ml/data/" in bad_path.json()["detail"]


def test_phase23_robustness_image_perturbations(suite_env) -> None:
    """Verify 9 controlled image perturbations execute against a real PyTorch checkpoint."""
    client, _, weights_dir = suite_env
    _save_cnn_checkpoint(weights_dir)
    headers = _auth_header(client, "robust_user@example.com")

    res = client.post(
        "/api/v1/robustness/test-image",
        headers=headers,
        files={"file": ("subject.png", _make_png_bytes(160, 160), "image/png")},
        data={"model_name": "cnn_baseline"},
    )
    assert res.status_code == 201, res.text
    payload = res.json()
    assert payload["media_type"] == "image"
    assert payload["model_name"] == "cnn_baseline"
    assert payload["original_prediction"] in {"real", "fake"}
    assert 0.0 <= payload["flip_rate"] <= 1.0
    assert len(payload["results"]["tests"]) == 9


def test_phase24_forensic_case_lifecycle_rbac_and_pdf(suite_env) -> None:
    """Verify case creation, evidence linking, notes, close status, RBAC isolation, and PDF summary."""
    client, _, _ = suite_env
    owner = _auth_header(client, "investigator@example.com")
    intruder = _auth_header(client, "intruder_case@example.com")

    # Create a detection record owned by investigator
    up = client.post(
        "/api/v1/images/upload",
        headers=owner,
        files={"file": ("exhibit_a.png", _make_png_bytes(96, 96), "image/png")},
    )
    an = client.post(
        f"/api/v1/images/{up.json()['id']}/analyze",
        headers=owner,
        json={"model_name": "cnn_baseline"},
    )
    det_id = an.json()["id"]

    # Create case
    created = client.post(
        "/api/v1/cases",
        headers=owner,
        json={"title": "Deepfake Impersonation Incident", "description": "Initial triage", "priority": "high"},
    )
    assert created.status_code == 201, created.text
    case = created.json()
    assert case["case_code"].startswith("CASE-")
    cid = case["id"]

    # Link evidence
    ev = client.post(
        f"/api/v1/cases/{cid}/evidence",
        headers=owner,
        json={"detection_id": det_id, "label": "Exhibit A - Profile Photo"},
    )
    assert ev.status_code == 201, ev.text
    assert len(ev.json()["evidence"]) == 1

    # Add note
    nt = client.post(
        f"/api/v1/cases/{cid}/notes",
        headers=owner,
        json={"content": "Submitted for secondary human verification."},
    )
    assert nt.status_code == 201, nt.text
    assert len(nt.json()["notes"]) == 1

    # Close case
    upd = client.patch(f"/api/v1/cases/{cid}", headers=owner, json={"status": "closed"})
    assert upd.status_code == 200
    assert upd.json()["status"] == "closed"
    assert upd.json()["closed_at"] is not None

    # Cross-user isolation
    assert client.get(f"/api/v1/cases/{cid}", headers=intruder).status_code == 404
    assert client.get(f"/api/v1/cases/{cid}/report", headers=intruder).status_code == 404

    # Case summary PDF
    pdf_res = client.get(f"/api/v1/cases/{cid}/report", headers=owner)
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF")


def test_phase25_bulk_upload_retry_history_and_exports(suite_env) -> None:
    """Verify multi-image batch (including bad file), history storage, retry-failed, CSV & PDF exports."""
    client, _, weights_dir = suite_env
    _save_cnn_checkpoint(weights_dir)
    headers = _auth_header(client, "bulk_user@example.com")

    res = client.post(
        "/api/v1/bulk/upload",
        headers=headers,
        files=[
            ("files", ("good1.png", _make_png_bytes(96, 96, seed=1), "image/png")),
            ("files", ("good2.png", _make_png_bytes(96, 96, seed=2), "image/png")),
            ("files", ("bad.png", b"not-a-valid-png", "image/png")),
        ],
        data={"model_name": "cnn_baseline"},
    )
    assert res.status_code == 201, res.text
    batch_id = res.json()["id"]

    # BackgroundTasks executes synchronously in TestClient
    fetched = client.get(f"/api/v1/bulk/{batch_id}", headers=headers)
    assert fetched.status_code == 200
    b = fetched.json()
    assert b["total_files"] == 3
    assert b["completed_files"] == 2
    assert b["failed_files"] == 1
    assert b["status"] == "partial_failure"
    assert b["progress_percent"] == 100

    # Completed items saved into detection history
    hist = client.get("/api/v1/detections?media_type=image", headers=headers)
    assert hist.status_code == 200
    assert hist.json()["total"] == 2

    # Retry failed keeps completed items intact
    retried = client.post(f"/api/v1/bulk/{batch_id}/retry-failed", headers=headers)
    assert retried.status_code == 200
    after = client.get(f"/api/v1/bulk/{batch_id}", headers=headers).json()
    assert after["completed_files"] == 2
    assert after["failed_files"] == 1

    # Exports
    csv_res = client.get(b["csv_url"], headers=headers)
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    assert "good1.png" in csv_res.text
    assert "bad.png" in csv_res.text

    pdf_res = client.get(b["pdf_url"], headers=headers)
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF")
