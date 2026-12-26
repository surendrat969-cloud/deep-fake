"""Real audio deepfake inference service (Wav2Vec2 ASVspoof + custom spectrogram CNN).

Never fabricates predictions or confidence scores.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.services.audio_processor import compute_log_mel_spectrogram, decode_audio_file
from app.services.inference import ModelNotTrainedError

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

AUDIO_HF_DIRS = {
    "wav2vec2_asvspoof": "hf_wav2vec2_asvspoof",
}

AUDIO_PT_FILES = {
    "audio_cnn_baseline": "audio_cnn_baseline.pt",
}

AUDIO_LIMITATIONS_NOTE = (
    "Audio deepfake predictions are probabilistic outputs from models trained primarily on "
    "benchmark datasets such as ASVspoof 2019 LA. Modern voice-cloning engines, background "
    "music, room reverberation, telephone/MP3 compression, or non-speech audio can cause "
    "false positives or false negatives. Predictions are NOT independently verified proof."
)


@dataclass
class AudioPredictionOutput:
    model_name: str
    model_version: str
    prediction_label: str  # "real" | "fake"
    verdict_text: str
    confidence_score: float
    fake_probability: float
    real_probability: float
    inference_device: str
    inference_time_ms: float
    segment_results: list[dict[str, Any]]
    explanation_summary: str


_AUDIO_CACHE: dict[str, tuple[Any, ...]] = {}


def resolve_audio_model_path(model_name: str) -> Path:
    settings = get_settings()
    if model_name in AUDIO_HF_DIRS:
        return settings.ml_weights_path / AUDIO_HF_DIRS[model_name]
    fname = AUDIO_PT_FILES.get(model_name, f"{model_name}.pt")
    return settings.ml_weights_path / fname


def is_audio_model_trained(model_name: str) -> bool:
    p = resolve_audio_model_path(model_name)
    if model_name in AUDIO_HF_DIRS:
        return p.is_dir() and (p / "config.json").is_file()
    return p.is_file()


def clear_audio_model_cache() -> None:
    _AUDIO_CACHE.clear()


def _infer_audio_label_indices(id2label: dict[Any, str]) -> tuple[int, int]:
    """Map model id2label safely (e.g., Bisher/wav2vec2 uses {0: 'fake', 1: 'real'})."""
    real_idx, fake_idx = None, None
    for raw_k, raw_v in id2label.items():
        k = int(raw_k)
        label = str(raw_v).lower()
        if any(t in label for t in ("fake", "spoof", "deepfake", "synth", "clone", "ai")):
            fake_idx = k
        elif any(t in label for t in ("real", "bonafide", "authentic", "human", "genuine")):
            real_idx = k
    if real_idx is None or fake_idx is None:
        return 1, 0  # safe fallback for ASVspoof (0=spoof, 1=bonafide)
    return real_idx, fake_idx


def _load_hf_audio_model(model_name: str):
    model_dir = resolve_audio_model_path(model_name)
    if not (model_dir.is_dir() and (model_dir / "config.json").is_file()):
        raise ModelNotTrainedError(
            f"Audio model '{model_name}' weights not found at '{model_dir}'. "
            "No predictions were fabricated."
        )

    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    key = f"hf_audio::{model_name}"
    if key in _AUDIO_CACHE:
        return _AUDIO_CACHE[key]

    settings = get_settings()
    device_str = "cuda:0" if (settings.allow_gpu and torch.cuda.is_available()) else "cpu"
    device = torch.device(device_str)

    fe = AutoFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForAudioClassification.from_pretrained(str(model_dir), local_files_only=True)
    model.to(device)
    model.eval()
    real_idx, fake_idx = _infer_audio_label_indices(model.config.id2label)
    sr = int(getattr(fe, "sampling_rate", 16000))

    _AUDIO_CACHE[key] = (fe, model, real_idx, fake_idx, sr, device_str)
    return _AUDIO_CACHE[key]


def _load_custom_audio_cnn(model_name: str):
    ckpt_path = resolve_audio_model_path(model_name)
    if not ckpt_path.is_file():
        raise ModelNotTrainedError(
            f"Audio model '{model_name}' has not been trained yet (missing '{ckpt_path.name}' "
            "in ml/weights/). Train it with `python ml/training/train_audio.py` using an ASVspoof-"
            "style dataset. This system never fabricates predictions."
        )

    import torch
    from ml.models.audio_cnn import AudioSpectrogramCNN

    key = f"pt_audio::{model_name}"
    if key in _AUDIO_CACHE:
        return _AUDIO_CACHE[key]

    settings = get_settings()
    device_str = "cuda:0" if (settings.allow_gpu and torch.cuda.is_available()) else "cpu"
    device = torch.device(device_str)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = AudioSpectrogramCNN(num_classes=2)
    model.load_state_dict(ckpt.get("state_dict", ckpt))
    model.to(device)
    model.eval()
    sr = int(ckpt.get("sample_rate", 16000))
    n_mels = int(ckpt.get("n_mels", 64))
    _AUDIO_CACHE[key] = (model, sr, n_mels, device_str)
    return _AUDIO_CACHE[key]


def _build_explanation(
    model_name: str,
    verdict: str,
    confidence: float,
    real_prob: float,
    fake_prob: float,
    segments: list[dict[str, Any]],
    audio_features: dict[str, Any] | None,
) -> str:
    suspicious_segs = [s for s in segments if s["is_suspicious"]]
    parts = [
        f"Audio model '{model_name}' produced verdict '{verdict}' with "
        f"{confidence * 100:.2f}% confidence "
        f"(P(Real/Bonafide) = {real_prob * 100:.2f}%, P(Fake/Spoof) = {fake_prob * 100:.2f}%)."
    ]
    if len(segments) > 1:
        parts.append(
            f"The clip was analyzed across {len(segments)} time window(s); "
            f"{len(suspicious_segs)} window(s) scored >= 50% spoof probability."
        )
        if suspicious_segs:
            times = ", ".join(
                f"{s['start_seconds']:.1f}s–{s['end_seconds']:.1f}s" for s in suspicious_segs[:4]
            )
            parts.append(f"Highest-risk window(s): {times}.")
    if audio_features:
        parts.append(
            f"Measured acoustics: duration {audio_features.get('duration_seconds')}s, "
            f"spectral centroid {audio_features.get('spectral_centroid_hz_mean')} Hz, "
            f"silence ratio {(audio_features.get('silence_ratio', 0) * 100):.1f}%."
        )
    parts.append(
        "Remember: model probability reflects similarity to training speech artifacts, "
        "not independently verified proof of manipulation."
    )
    return " ".join(parts)


def run_audio_inference(
    audio_path: Path,
    model_name: str,
    model_version: str = "1.0.0",
    *,
    audio_features: dict[str, Any] | None = None,
    window_seconds: float = 4.0,
    max_windows: int = 8,
) -> AudioPredictionOutput:
    """Execute genuine audio deepfake detection over full clip or sliding time windows."""
    import torch

    if model_name in AUDIO_HF_DIRS:
        fe, model, real_idx, fake_idx, sr, device_str = _load_hf_audio_model(model_name)
        decoded = decode_audio_file(audio_path, target_sr=sr)
        wave = decoded.waveform
        device = torch.device(device_str)
        win_len = int(window_seconds * sr)

        # Build time windows
        windows: list[tuple[float, float, np.ndarray]] = []
        if wave.size <= win_len:
            windows.append((0.0, decoded.duration_seconds, wave))
        else:
            stride_count = max(max_windows - 1, 1)
            step = max((wave.size - win_len) // stride_count, max(int(0.5 * sr), 1))
            starts = list(range(0, wave.size - win_len + 1, step))[:max_windows]
            if starts[-1] < wave.size - win_len and len(starts) < max_windows:
                starts.append(wave.size - win_len)
            elif starts[-1] < wave.size - win_len:
                starts[-1] = wave.size - win_len
            for st in starts:
                chunk = wave[st : st + win_len]
                windows.append((round(st / sr, 2), round((st + chunk.size) / sr, 2), chunk))

        start_t = time.perf_counter()
        segments: list[dict[str, Any]] = []
        with torch.no_grad():
            for idx, (s_sec, e_sec, chunk) in enumerate(windows):
                inputs = fe(chunk, sampling_rate=sr, return_tensors="pt", padding=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
                p_fake = float(probs[fake_idx])
                p_real = float(probs[real_idx])
                segments.append(
                    {
                        "segment_index": idx + 1,
                        "start_seconds": s_sec,
                        "end_seconds": e_sec,
                        "fake_probability": round(p_fake, 4),
                        "real_probability": round(p_real, 4),
                        "prediction_label": "fake" if p_fake >= p_real else "real",
                        "is_suspicious": p_fake >= 0.5,
                    }
                )
        elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)

    elif model_name in AUDIO_PT_FILES:
        model, sr, n_mels, device_str = _load_custom_audio_cnn(model_name)
        decoded = decode_audio_file(audio_path, target_sr=sr)
        wave = decoded.waveform
        device = torch.device(device_str)
        target_len = int(4.0 * sr)

        windows = []
        if wave.size <= target_len:
            padded = np.pad(wave, (0, target_len - wave.size))
            windows.append((0.0, decoded.duration_seconds, padded))
        else:
            stride_count = max(max_windows - 1, 1)
            step = max((wave.size - target_len) // stride_count, max(int(0.5 * sr), 1))
            starts = list(range(0, wave.size - target_len + 1, step))[:max_windows]
            if starts[-1] < wave.size - target_len and len(starts) < max_windows:
                starts.append(wave.size - target_len)
            elif starts[-1] < wave.size - target_len:
                starts[-1] = wave.size - target_len
            for st in starts:
                chunk = wave[st : st + target_len]
                windows.append((round(st / sr, 2), round((st + chunk.size) / sr, 2), chunk))

        start_t = time.perf_counter()
        segments = []
        with torch.no_grad():
            for idx, (s_sec, e_sec, chunk) in enumerate(windows):
                _, log_mel, _ = compute_log_mel_spectrogram(chunk, sr, n_mels=n_mels)
                std = float(log_mel.std()) or 1.0
                norm = (log_mel - float(log_mel.mean())) / std
                tensor = torch.tensor(norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                probs = torch.softmax(model(tensor), dim=-1)[0].detach().cpu().numpy()
                p_real = float(probs[0])
                p_fake = float(probs[1])
                segments.append(
                    {
                        "segment_index": idx + 1,
                        "start_seconds": s_sec,
                        "end_seconds": e_sec,
                        "fake_probability": round(p_fake, 4),
                        "real_probability": round(p_real, 4),
                        "prediction_label": "fake" if p_fake >= p_real else "real",
                        "is_suspicious": p_fake >= 0.5,
                    }
                )
        elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
    else:
        raise ModelNotTrainedError(f"Unknown audio model '{model_name}'.")

    avg_fake = float(np.mean([s["fake_probability"] for s in segments]))
    avg_real = 1.0 - avg_fake
    if avg_fake >= avg_real:
        label = "fake"
        verdict = "POTENTIALLY AI-GENERATED / MANIPULATED AUDIO"
        confidence = round(avg_fake, 4)
    else:
        label = "real"
        verdict = "AUTHENTIC AUDIO (BONAFIDE)"
        confidence = round(avg_real, 4)

    explanation = _build_explanation(
        model_name, verdict, confidence, avg_real, avg_fake, segments, audio_features
    )
    return AudioPredictionOutput(
        model_name=model_name,
        model_version=model_version,
        prediction_label=label,
        verdict_text=verdict,
        confidence_score=confidence,
        fake_probability=round(avg_fake, 4),
        real_probability=round(avg_real, 4),
        inference_device=device_str,
        inference_time_ms=elapsed_ms,
        segment_results=segments,
        explanation_summary=explanation,
    )
