"""Phase 20: Multimodal Deepfake Detection (combining visual + audio models honestly).

Supports:
1. Video files with optional embedded audio tracks (extracts frames via OpenCV + audio via PyAV).
2. Combined Image + Audio uploads.

Fusion method: Documented weighted probability fusion:
    P_fused(fake) = (w_v * P_visual(fake) + w_a * P_audio(fake)) / (w_v + w_a)
Defaults: w_v = 0.60, w_a = 0.40 (when both modalities are available and trained).
Falls back honestly to single-modality scoring if only one modality is present/trained.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MULTIMODAL_LIMITATIONS_NOTE = (
    "Multimodal fusion combines independent visual (sampled frame/image) and audio "
    "(sliding-window Wav2Vec2/CNN) probabilities via weighted averaging. It does NOT "
    "perform neural lip-sync alignment, phonetic coherence analysis, or full temporal "
    "video modeling. Disagreement between modalities signals uncertainty and warrants "
    "human forensic review."
)


def extract_audio_from_video_to_wav(video_path: Path, output_wav_path: Path, target_sr: int = 16000) -> bool:
    """Extract embedded audio track from a video container using PyAV (no system ffmpeg needed).

    Returns True if an audio stream was found and written to WAV, False otherwise.
    """
    import av
    import soundfile as sf

    try:
        with av.open(str(video_path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return False
            stream = audio_streams[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
            chunks: list[np.ndarray] = []
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
            if not chunks:
                return False
            wave = np.concatenate(chunks)
            if wave.size < int(0.1 * target_sr):
                return False
            output_wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output_wav_path), wave, target_sr, subtype="PCM_16")
            return True
    except Exception as exc:
        logger.warning("Audio track extraction skipped for %s: %s", video_path.name, type(exc).__name__)
        return False


def fuse_modalities(
    visual_fake_prob: float | None,
    audio_fake_prob: float | None,
    *,
    visual_weight: float = 0.6,
    audio_weight: float = 0.4,
) -> dict[str, Any]:
    """Perform documented weighted probability fusion & check audio-visual consistency."""
    if visual_fake_prob is not None and audio_fake_prob is not None:
        w_sum = max(visual_weight + audio_weight, 1e-6)
        fused_fake = (visual_weight * visual_fake_prob + audio_weight * audio_fake_prob) / w_sum
        fused_real = 1.0 - fused_fake
        v_label = "fake" if visual_fake_prob >= 0.5 else "real"
        a_label = "fake" if audio_fake_prob >= 0.5 else "real"
        diff = abs(visual_fake_prob - audio_fake_prob)
        consistency = "consistent" if v_label == a_label else "inconsistent"
        return {
            "fusion_method": f"weighted_probability_fusion (w_visual={visual_weight:.2f}, w_audio={audio_weight:.2f})",
            "combined_fake_probability": round(fused_fake, 4),
            "combined_real_probability": round(fused_real, 4),
            "prediction_label": "fake" if fused_fake >= 0.5 else "real",
            "verdict_text": (
                "POTENTIALLY MANIPULATED (MULTIMODAL)"
                if fused_fake >= 0.5
                else "AUTHENTIC (MULTIMODAL SAMPLED CHECK)"
            ),
            "av_consistency": consistency,
            "av_probability_gap": round(diff, 4),
            "modalities_used": ["visual", "audio"],
        }

    if visual_fake_prob is not None:
        return {
            "fusion_method": "single_modality_visual_only",
            "combined_fake_probability": round(visual_fake_prob, 4),
            "combined_real_probability": round(1.0 - visual_fake_prob, 4),
            "prediction_label": "fake" if visual_fake_prob >= 0.5 else "real",
            "verdict_text": (
                "POTENTIALLY MANIPULATED (VISUAL ONLY)"
                if visual_fake_prob >= 0.5
                else "AUTHENTIC (VISUAL ONLY)"
            ),
            "av_consistency": "single_modality",
            "av_probability_gap": None,
            "modalities_used": ["visual"],
        }

    if audio_fake_prob is not None:
        return {
            "fusion_method": "single_modality_audio_only",
            "combined_fake_probability": round(audio_fake_prob, 4),
            "combined_real_probability": round(1.0 - audio_fake_prob, 4),
            "prediction_label": "fake" if audio_fake_prob >= 0.5 else "real",
            "verdict_text": (
                "POTENTIALLY MANIPULATED (AUDIO ONLY)"
                if audio_fake_prob >= 0.5
                else "AUTHENTIC (AUDIO ONLY)"
            ),
            "av_consistency": "single_modality",
            "av_probability_gap": None,
            "modalities_used": ["audio"],
        }

    return {
        "fusion_method": "unavailable",
        "combined_fake_probability": None,
        "combined_real_probability": None,
        "prediction_label": None,
        "verdict_text": "No trained modality models produced predictions",
        "av_consistency": "unavailable",
        "av_probability_gap": None,
        "modalities_used": [],
    }
