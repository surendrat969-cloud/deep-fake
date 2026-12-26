"""Phase 19 tests: Audio upload validation, feature extraction, spectrograms, real inference, PDF, isolation & cleanup."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def audio_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_audio.db"
    storage_dir = tmp_path / "storage"
    weights_dir = tmp_path / "weights"
    storage_dir.mkdir()
    weights_dir.mkdir()

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("ML_WEIGHTS_DIR", str(weights_dir))
    monkeypatch.setenv("SECRET_KEY", "test-audio-secret-key-at-least-32-chars-12345")

    from app.core.config import get_settings
    from app.db.session import get_engine
    from app.services.audio_inference import clear_audio_model_cache

    get_settings.cache_clear()
    get_engine.cache_clear()
    clear_audio_model_cache()

    from app.main import create_app

    with TestClient(create_app()) as client:
        yield client, storage_dir, weights_dir

    get_settings.cache_clear()
    get_engine.cache_clear()
    clear_audio_model_cache()


def _make_wav_bytes(duration_s: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    sig = 0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.1 * np.sin(2 * np.pi * 880.0 * t)
    pcm = np.int16(np.clip(sig, -1.0, 1.0) * 32767)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _auth_header(client: TestClient, email: str) -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Audio Tester", "email": email, "password": "StrongPassword123!"},
    )
    assert res.status_code == 201, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_audio_upload_validation_features_spectrogram_untrained_pdf_and_cleanup(audio_env) -> None:
    client, storage_dir, _ = audio_env
    headers = _auth_header(client, "audio_owner@example.com")

    # 1. Reject spoofed audio extension / bad magic bytes
    bad = client.post(
        "/api/v1/audio/upload",
        headers=headers,
        files={"file": ("spoof.wav", b"not-a-valid-wav-file-header", "audio/wav")},
    )
    assert bad.status_code == 400

    # 2. Reject unsupported extension
    bad_ext = client.post(
        "/api/v1/audio/upload",
        headers=headers,
        files={"file": ("clip.ogg", b"OggS1234567890", "audio/ogg")},
    )
    assert bad_ext.status_code == 400

    # 3. Valid WAV upload -> extracts acoustic features + renders waveform & spectrogram PNGs
    wav = _make_wav_bytes(duration_s=2.0)
    up = client.post(
        "/api/v1/audio/upload",
        headers=headers,
        files={"file": ("speech_sample.wav", wav, "audio/wav")},
    )
    assert up.status_code == 201, up.text
    audio = up.json()
    assert audio["duration_seconds"] == pytest.approx(2.0, abs=0.05)
    assert audio["sample_rate"] == 16000
    assert len(audio["audio_features"]["mfcc_means"]) == 13
    assert audio["waveform_url"] and audio["spectrogram_url"]

    # Serve PNGs to owner
    assert client.get(audio["waveform_url"], headers=headers).content.startswith(b"\x89PNG")
    assert client.get(audio["spectrogram_url"], headers=headers).content.startswith(b"\x89PNG")

    # Cross-user isolation
    other = _auth_header(client, "audio_intruder@example.com")
    assert client.get(f"/api/v1/audio/{audio['id']}", headers=other).status_code == 404
    assert client.get(audio["waveform_url"], headers=other).status_code == 403

    # 4. Analyze without weights -> honest model_not_trained (never fabricates!)
    an = client.post(
        f"/api/v1/audio/{audio['id']}/analyze",
        headers=headers,
        json={"model_name": "wav2vec2_asvspoof"},
    )
    assert an.status_code == 200, an.text
    det = an.json()
    assert det["media_type"] == "audio"
    assert det["status"] == "model_not_trained"
    assert det["prediction_label"] is None

    # 5. History filter by media_type=audio
    hist = client.get("/api/v1/detections?media_type=audio", headers=headers)
    assert hist.status_code == 200
    assert hist.json()["total"] == 1

    # 6. Grounded Assistant answers audio question
    asst = client.post(
        f"/api/v1/detections/{det['id']}/assistant",
        headers=headers,
        json={"question": "Explain this audio analysis"},
    )
    assert asst.status_code == 200
    assert "not currently have a trained checkpoint" in asst.json()["answer"]

    # 7. PDF report generation includes audio section & PNGs
    rep = client.post(f"/api/v1/detections/{det['id']}/report", headers=headers)
    assert rep.status_code == 201, rep.text
    assert client.get(rep.json()["download_url"], headers=headers).content.startswith(b"%PDF")

    # 8. Delete detection removes unreferenced audio file & spectrogram PNGs
    d_res = client.delete(f"/api/v1/detections/{det['id']}", headers=headers)
    assert d_res.status_code == 200
    assert [p for p in (storage_dir / "uploads" / "audio").glob("*") if p.name != ".gitkeep"] == []
    assert [p for p in (storage_dir / "spectrograms").glob("*") if p.name != ".gitkeep"] == []


def test_real_wav2vec2_asvspoof_inference_with_offline_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify end-to-end real Wav2Vec2 inference using the actual offline checkpoint in ml/weights/."""
    real_weights = Path(__file__).resolve().parents[2] / "ml" / "weights"
    if not (real_weights / "hf_wav2vec2_asvspoof" / "config.json").is_file():
        pytest.skip("Offline Wav2Vec2 ASVspoof model not present.")

    db_file = tmp_path / "test_audio_real.db"
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("ML_WEIGHTS_DIR", str(real_weights))
    monkeypatch.setenv("SECRET_KEY", "test-audio-real-secret-key-at-least-32-chars-999")

    from app.core.config import get_settings
    from app.db.session import get_engine
    from app.services.audio_inference import clear_audio_model_cache

    get_settings.cache_clear()
    get_engine.cache_clear()
    clear_audio_model_cache()

    from app.main import create_app

    try:
        with TestClient(create_app()) as client:
            headers = _auth_header(client, "real_audio@example.com")
            up = client.post(
                "/api/v1/audio/upload",
                headers=headers,
                files={"file": ("tone.wav", _make_wav_bytes(duration_s=5.0), "audio/wav")},
            )
            assert up.status_code == 201, up.text
            an = client.post(
                f"/api/v1/audio/{up.json()['id']}/analyze",
                headers=headers,
                json={"model_name": "wav2vec2_asvspoof", "window_seconds": 3.0, "max_windows": 4},
            )
            assert an.status_code == 200, an.text
            det = an.json()
            assert det["status"] == "completed"
            assert det["prediction_label"] in {"real", "fake"}
            assert 0.0 <= det["confidence_score"] <= 1.0
            assert det["real_probability"] + det["fake_probability"] == pytest.approx(1.0, abs=0.01)
            assert len(det["segment_results"]) >= 2
            assert det["inference_time_ms"] is not None
    finally:
        get_settings.cache_clear()
        get_engine.cache_clear()
        clear_audio_model_cache()
