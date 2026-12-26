"""Phase 23: Controlled model robustness perturbation testing (image & audio)."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from app.services.audio_inference import run_audio_inference
from app.services.audio_processor import decode_audio_file
from app.services.inference import run_image_inference
from app.services.media import load_image_rgb

ROBUSTNESS_LIMITATIONS = (
    "Controlled single-image or single-audio perturbation tests measure local sensitivity "
    "to compression, resizing, noise, blur, and lighting shifts on ONE sample. They do NOT "
    "replace dataset-scale robustness benchmarks across thousands of samples."
)


def _apply_image_transforms(rgb: np.ndarray) -> list[tuple[str, str, np.ndarray, bytes]]:
    """Return list of (id, label, transformed_rgb, png_or_jpg_bytes)."""
    pil_orig = Image.fromarray(rgb, mode="RGB")
    h, w = rgb.shape[:2]
    transforms_out: list[tuple[str, str, np.ndarray, bytes]] = []

    def _to_jpg(img: Image.Image, quality: int) -> tuple[np.ndarray, bytes]:
        b = io.BytesIO()
        img.save(b, format="JPEG", quality=quality)
        raw = b.getvalue()
        reloaded = np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
        return reloaded, raw

    def _to_png(img: Image.Image) -> tuple[np.ndarray, bytes]:
        b = io.BytesIO()
        img.save(b, format="PNG")
        return np.array(img.convert("RGB"), dtype=np.uint8), b.getvalue()

    # 1. JPEG Compression
    for q in (90, 60, 30):
        arr, raw = _to_jpg(pil_orig, q)
        transforms_out.append((f"jpeg_q{q}", f"JPEG Compression (Q{q})", arr, raw))

    # 2. Resizing (downscale + restore)
    for pct in (0.75, 0.50):
        small = pil_orig.resize((max(w * pct, 32).__int__(), max(h * pct, 32).__int__()), Image.BILINEAR)
        restored = small.resize((w, h), Image.BILINEAR)
        arr, raw = _to_png(restored)
        transforms_out.append((f"resize_{int(pct * 100)}", f"Resize ({int(pct * 100)}% → 100%)", arr, raw))

    # 3. Gaussian Noise (seeded for reproducibility)
    rng = np.random.default_rng(42)
    noisy = np.clip(rgb.astype(np.float32) + rng.normal(0.0, 12.0, rgb.shape), 0, 255).astype(np.uint8)
    arr, raw = _to_png(Image.fromarray(noisy, mode="RGB"))
    transforms_out.append(("gaussian_noise", "Gaussian Noise (σ=12)", arr, raw))

    # 4. Gaussian Blur
    blurred = cv2.GaussianBlur(rgb, (5, 5), 1.5)
    arr, raw = _to_png(Image.fromarray(blurred, mode="RGB"))
    transforms_out.append(("gaussian_blur", "Gaussian Blur (k=5, σ=1.5)", arr, raw))

    # 5. Brightness & Contrast shifts
    bright = ImageEnhance.Brightness(pil_orig).enhance(1.25)
    arr, raw = _to_png(bright)
    transforms_out.append(("brightness_plus25", "Brightness (+25%)", arr, raw))

    contrast = ImageEnhance.Contrast(pil_orig).enhance(0.75)
    arr, raw = _to_png(contrast)
    transforms_out.append(("contrast_minus25", "Contrast (−25%)", arr, raw))

    return transforms_out


def run_image_robustness_suite(image_path: Path, model_name: str, model_version: str = "1.0.0") -> dict[str, Any]:
    """Run real model inference on original image and every controlled transformation."""
    baseline = run_image_inference(
        image_path, model_name, model_version, generate_gradcam=False, generate_shap=False
    )
    rgb = load_image_rgb(image_path)
    items = _apply_image_transforms(rgb)

    rows: list[dict[str, Any]] = []
    flips = 0
    max_drop = 0.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for tid, label, _arr, raw_bytes in items:
            ext = ".jpg" if tid.startswith("jpeg_") else ".png"
            tpath = tmp_dir / f"{tid}{ext}"
            tpath.write_bytes(raw_bytes)
            pred = run_image_inference(
                tpath, model_name, model_version, generate_gradcam=False, generate_shap=False
            )
            flipped = pred.prediction_label != baseline.prediction_label
            if flipped:
                flips += 1
            conf_delta = round(pred.confidence_score - baseline.confidence_score, 4)
            fake_delta = round(pred.fake_probability - baseline.fake_probability, 4)
            if baseline.prediction_label == "fake":
                drop = max(0.0, baseline.fake_probability - pred.fake_probability)
            else:
                drop = max(0.0, baseline.real_probability - pred.real_probability)
            max_drop = max(max_drop, drop)

            rows.append(
                {
                    "transform_id": tid,
                    "label": label,
                    "prediction_label": pred.prediction_label,
                    "confidence_score": pred.confidence_score,
                    "fake_probability": pred.fake_probability,
                    "real_probability": pred.real_probability,
                    "flipped": flipped,
                    "confidence_delta": conf_delta,
                    "fake_prob_delta": fake_delta,
                    "inference_time_ms": pred.inference_time_ms,
                }
            )

    flip_rate = round(flips / max(len(rows), 1), 4)
    return {
        "media_type": "image",
        "model_name": model_name,
        "original_prediction": baseline.prediction_label,
        "original_confidence": baseline.confidence_score,
        "original_fake_probability": baseline.fake_probability,
        "flip_rate": flip_rate,
        "max_confidence_drop": round(max_drop, 4),
        "tests": rows,
        "summary": (
            f"Evaluated {len(rows)} controlled image perturbations on '{model_name}'. "
            f"{flips}/{len(rows)} transform(s) flipped the original verdict "
            f"(flip rate = {flip_rate * 100:.1f}%, max target-class drop = {max_drop * 100:.1f}%)."
        ),
        "limitations": ROBUSTNESS_LIMITATIONS,
    }


def run_audio_robustness_suite(audio_path: Path, model_name: str, model_version: str = "1.0.0") -> dict[str, Any]:
    """Run real audio model inference under controlled noise, gain, and band-limit tests."""
    import soundfile as sf
    from scipy import signal

    baseline = run_audio_inference(audio_path, model_name, model_version, max_windows=2)
    decoded = decode_audio_file(audio_path, target_sr=16000)
    y = decoded.waveform
    sr = decoded.sample_rate
    rng = np.random.default_rng(42)

    sos = signal.butter(4, 3400.0, btype="lowpass", fs=sr, output="sos")
    variants = [
        ("noise_light", "Additive Noise (σ=0.01)", np.clip(y + rng.normal(0, 0.01, y.size), -1.0, 1.0)),
        ("noise_heavy", "Additive Noise (σ=0.03)", np.clip(y + rng.normal(0, 0.03, y.size), -1.0, 1.0)),
        ("telephony_lp", "Low-Pass Filter (3.4 kHz)", np.clip(signal.sosfilt(sos, y), -1.0, 1.0)),
        ("volume_half", "Volume Scaling (50%)", y * 0.5),
    ]

    rows: list[dict[str, Any]] = []
    flips = 0
    max_drop = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for tid, label, wav_arr in variants:
            tpath = tmp_dir / f"{tid}.wav"
            sf.write(str(tpath), wav_arr.astype(np.float32), sr, subtype="PCM_16")
            pred = run_audio_inference(tpath, model_name, model_version, max_windows=2)
            flipped = pred.prediction_label != baseline.prediction_label
            if flipped:
                flips += 1
            drop = (
                max(0.0, baseline.fake_probability - pred.fake_probability)
                if baseline.prediction_label == "fake"
                else max(0.0, baseline.real_probability - pred.real_probability)
            )
            max_drop = max(max_drop, drop)
            rows.append(
                {
                    "transform_id": tid,
                    "label": label,
                    "prediction_label": pred.prediction_label,
                    "confidence_score": pred.confidence_score,
                    "fake_probability": pred.fake_probability,
                    "real_probability": pred.real_probability,
                    "flipped": flipped,
                    "confidence_delta": round(pred.confidence_score - baseline.confidence_score, 4),
                    "fake_prob_delta": round(pred.fake_probability - baseline.fake_probability, 4),
                    "inference_time_ms": pred.inference_time_ms,
                }
            )

    flip_rate = round(flips / max(len(rows), 1), 4)
    return {
        "media_type": "audio",
        "model_name": model_name,
        "original_prediction": baseline.prediction_label,
        "original_confidence": baseline.confidence_score,
        "original_fake_probability": baseline.fake_probability,
        "flip_rate": flip_rate,
        "max_confidence_drop": round(max_drop, 4),
        "tests": rows,
        "summary": (
            f"Evaluated {len(rows)} controlled audio perturbations on '{model_name}'. "
            f"{flips}/{len(rows)} flipped verdict (flip rate = {flip_rate * 100:.1f}%)."
        ),
        "limitations": ROBUSTNESS_LIMITATIONS,
    }
