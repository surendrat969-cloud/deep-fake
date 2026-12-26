"""Audio decoding, validation, acoustic feature extraction, and spectrogram rendering.

Uses soundfile/PyAV for WAV+MP3 decoding (no system ffmpeg required) and pure NumPy/SciPy
for fast, deterministic STFT, Mel-Spectrogram, MFCC, and spectral feature computation
(zero Numba JIT overhead or lock stalls).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import fftpack, signal

AUDIO_FEATURE_DISCLAIMER = (
    "Acoustic feature statistics (MFCCs, spectral centroid, rolloff, flatness, zero-crossing "
    "rate, RMS energy, and silence ratio) describe physical signal properties and do NOT "
    "independently prove that an audio recording is authentic or AI-generated."
)


@dataclass
class DecodedAudio:
    waveform: np.ndarray  # float32 mono normalized to [-1, 1]
    sample_rate: int
    original_sample_rate: int
    channels: int
    duration_seconds: float


def _resample_wave(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Fast polyphase resampling using SciPy (no Numba dependency)."""
    if orig_sr == target_sr or wave.size == 0:
        return wave.astype(np.float32)
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    return signal.resample_poly(wave, up, down).astype(np.float32)


def decode_audio_file(audio_path: Path, target_sr: int = 16000) -> DecodedAudio:
    """Decode WAV or MP3 into mono float32 waveform resampled to target_sr."""
    import soundfile as sf

    ext = audio_path.suffix.lower()
    raw_wave: np.ndarray | None = None
    orig_sr = 0
    channels = 1

    # Fast path for WAV via soundfile
    if ext == ".wav":
        try:
            data, orig_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            channels = int(data.shape[1])
            raw_wave = data.mean(axis=1)
        except Exception:
            raw_wave = None

    # PyAV fallback (handles MP3 and unusual WAV encodings without external ffmpeg)
    if raw_wave is None:
        import av

        with av.open(str(audio_path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("No audio stream found in the uploaded file.")
            stream = audio_streams[0]
            orig_sr = int(stream.rate or target_sr)
            channels = int(stream.channels or 1)
            chunks: list[np.ndarray] = []
            resampler = av.AudioResampler(format="flt", layout="mono", rate=orig_sr)
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.float32))
            if not chunks:
                raise ValueError("Decoded audio stream is empty.")
            raw_wave = np.concatenate(chunks)

    raw_wave = np.nan_to_num(raw_wave, nan=0.0, posinf=0.0, neginf=0.0)
    if raw_wave.size == 0:
        raise ValueError("Audio file contains no decodable samples.")

    duration = float(raw_wave.size / max(orig_sr, 1))
    wave = _resample_wave(raw_wave, orig_sr, target_sr)

    peak = float(np.max(np.abs(wave)))
    if peak > 1.0:
        wave = wave / peak

    return DecodedAudio(
        waveform=wave,
        sample_rate=target_sr,
        original_sample_rate=orig_sr,
        channels=channels,
        duration_seconds=round(duration, 3),
    )


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(sr: int, n_fft: int, n_mels: int = 64) -> np.ndarray:
    """Create a triangular Slaney-style Mel filterbank matrix of shape (n_mels, n_fft//2 + 1)."""
    n_bins = n_fft // 2 + 1
    mel_points = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2.0), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    bins = np.clip(bins, 0, n_bins - 1)

    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / float(center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / float(right - center)
    return fb


def compute_log_mel_spectrogram(
    y: np.ndarray,
    sr: int,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute magnitude STFT, power Mel-spectrogram (dB), and STFT frequencies."""
    if y.size < n_fft:
        y = np.pad(y, (0, n_fft - y.size))
    n_overlap = n_fft - hop_length
    freqs, times, zxx = signal.stft(
        y, fs=sr, window="hann", nperseg=n_fft, noverlap=n_overlap, boundary="zeros"
    )
    mag = np.abs(zxx).astype(np.float32)
    power = mag**2
    fb = _build_mel_filterbank(sr, n_fft, n_mels=n_mels)
    mel_spec = np.maximum(fb @ power, 1e-10)
    ref = float(np.max(mel_spec)) or 1.0
    mel_db = (10.0 * np.log10(mel_spec / ref)).astype(np.float32)
    return mag, mel_db, freqs.astype(np.float32)


def extract_audio_features_and_plots(
    audio_path: Path,
    visuals_dir: Path,
    *,
    target_sr: int = 16000,
) -> tuple[DecodedAudio, dict[str, Any], str, str]:
    """Extract real acoustic features and render Waveform + Mel-Spectrogram PNGs."""
    decoded = decode_audio_file(audio_path, target_sr=target_sr)
    y = decoded.waveform
    sr = decoded.sample_rate

    n_fft = min(1024, max(256, int(2 ** np.floor(np.log2(max(y.size, 256))))))
    hop_length = max(n_fft // 4, 64)

    # Frame signal for RMS & ZCR
    padded = np.pad(y, (0, max(n_fft - y.size, 0)))
    step = hop_length
    n_frames = max(1, 1 + (padded.size - n_fft) // step)
    frames = np.stack([padded[i * step : i * step + n_fft] for i in range(n_frames)], axis=0)

    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames).astype(np.float32), axis=1)), axis=1)

    # STFT + Mel + MFCC
    mag, mel_db, freqs = compute_log_mel_spectrogram(y, sr, n_fft=n_fft, hop_length=hop_length, n_mels=64)
    mag_sum = np.sum(mag, axis=0) + 1e-10

    centroid = np.sum(freqs[:, None] * mag, axis=0) / mag_sum
    bandwidth = np.sqrt(np.sum(((freqs[:, None] - centroid[None, :]) ** 2) * mag, axis=0) / mag_sum)

    cum_power = np.cumsum(mag**2, axis=0)
    total_power = np.maximum(cum_power[-1:, :], 1e-12)
    rolloff_idx = np.argmax(cum_power >= 0.85 * total_power, axis=0)
    rolloff = freqs[rolloff_idx]

    geo_mean = np.exp(np.mean(np.log(np.maximum(mag, 1e-10)), axis=0))
    arith_mean = np.mean(mag, axis=0) + 1e-10
    flatness = geo_mean / arith_mean

    # 13 MFCCs via Type-II DCT over log-mel spectrum
    mfccs = fftpack.dct(mel_db, type=2, axis=0, norm="ortho")[:13, :]

    peak_amp = float(np.max(np.abs(y))) if y.size else 0.0
    rms_mean = float(np.mean(rms)) if rms.size else 0.0
    silence_thresh = max(rms_mean * 0.15, 0.005)
    silence_ratio = float(np.mean(rms < silence_thresh)) if rms.size else 0.0

    rms_pos = np.maximum(rms, 1e-7)
    dyn_range_db = float(
        20.0 * np.log10(np.percentile(rms_pos, 95) / max(np.percentile(rms_pos, 10), 1e-7))
    )

    visuals_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex
    waveform_file = f"waveform_{uid}.png"
    spectrogram_file = f"spectrogram_{uid}.png"

    # 1. Render Waveform PNG (dark cybersecurity theme)
    fig_w, ax_w = plt.subplots(figsize=(9, 2.8), facecolor="#0b1124")
    ax_w.set_facecolor("#070b1a")
    # Downsample for fast rendering on long clips
    plot_step = max(y.size // 4000, 1)
    y_plot = y[::plot_step]
    times = np.linspace(0, decoded.duration_seconds, num=y_plot.size)
    ax_w.plot(times, y_plot, color="#38bdf8", linewidth=0.7)
    ax_w.fill_between(times, y_plot, color="#6366f1", alpha=0.18)
    ax_w.set_title("Audio Waveform (Normalized Mono)", color="#e2e8f0", fontsize=10, pad=8)
    ax_w.set_xlabel("Time (seconds)", color="#94a3b8", fontsize=8.5)
    ax_w.set_ylabel("Amplitude", color="#94a3b8", fontsize=8.5)
    ax_w.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax_w.spines.values():
        spine.set_color("#1a274d")
    fig_w.tight_layout()
    fig_w.savefig(visuals_dir / waveform_file, dpi=120, facecolor="#0b1124")
    plt.close(fig_w)

    # 2. Render Mel-Spectrogram PNG
    fig_s, ax_s = plt.subplots(figsize=(9, 3.2), facecolor="#0b1124")
    ax_s.set_facecolor("#070b1a")
    im = ax_s.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0.0, max(decoded.duration_seconds, 0.1), 0.0, sr / 2.0],
        vmin=-80.0,
        vmax=0.0,
    )
    ax_s.set_title("Log-Mel Spectrogram (dB)", color="#e2e8f0", fontsize=10, pad=8)
    ax_s.set_xlabel("Time (seconds)", color="#94a3b8", fontsize=8.5)
    ax_s.set_ylabel("Frequency (Hz)", color="#94a3b8", fontsize=8.5)
    ax_s.tick_params(colors="#94a3b8", labelsize=8)
    cbar = fig_s.colorbar(im, ax=ax_s, format="%+2.0f dB")
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)
    fig_s.tight_layout()
    fig_s.savefig(visuals_dir / spectrogram_file, dpi=120, facecolor="#0b1124")
    plt.close(fig_s)

    observations: list[str] = []
    if decoded.duration_seconds < 1.5:
        observations.append(
            f"Short clip ({decoded.duration_seconds:.2f}s): very brief speech clips carry less "
            "temporal context and can increase uncertainty in anti-spoofing models."
        )
    if silence_ratio > 0.65:
        observations.append(
            f"High silence ratio ({silence_ratio * 100:.1f}%): a large portion of the file has "
            "low acoustic energy."
        )
    if float(np.mean(flatness)) > 0.25:
        observations.append(
            f"Elevated spectral flatness ({float(np.mean(flatness)):.3f}): signal exhibits "
            "noise-like or heavily compressed energy distribution."
        )
    if rms_mean < 0.01:
        observations.append(
            "Very low overall volume (RMS < 0.01): quiet or near-silent recordings reduce "
            "classification reliability."
        )
    if not observations:
        observations.append(
            "Signal energy, spectral spread, and dynamic range fall within typical speech/audio bounds. "
            "Acoustic statistics complement—but do not replace—model inference."
        )

    features: dict[str, Any] = {
        "duration_seconds": decoded.duration_seconds,
        "original_sample_rate": decoded.original_sample_rate,
        "analysis_sample_rate": sr,
        "channels": decoded.channels,
        "peak_amplitude": round(peak_amp, 4),
        "rms_energy_mean": round(rms_mean, 5),
        "dynamic_range_db": round(dyn_range_db, 2),
        "silence_ratio": round(silence_ratio, 4),
        "zero_crossing_rate_mean": round(float(np.mean(zcr)), 5),
        "spectral_centroid_hz_mean": round(float(np.mean(centroid)), 1),
        "spectral_rolloff_hz_mean": round(float(np.mean(rolloff)), 1),
        "spectral_bandwidth_hz_mean": round(float(np.mean(bandwidth)), 1),
        "spectral_flatness_mean": round(float(np.mean(flatness)), 5),
        "mfcc_means": [round(float(v), 3) for v in np.mean(mfccs, axis=1)],
        "mfcc_stds": [round(float(v), 3) for v in np.std(mfccs, axis=1)],
        "observations": observations,
        "disclaimer": AUDIO_FEATURE_DISCLAIMER,
    }
    return decoded, features, waveform_file, spectrogram_file
