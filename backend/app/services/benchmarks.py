"""Phase 22: Reproducible model benchmark service (latency probes + real dataset evaluation).

Never invents accuracy, precision, recall, F1, or ROC-AUC values.
"""

from __future__ import annotations

import statistics
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from app.services.audio_inference import AUDIO_HF_DIRS, AUDIO_PT_FILES, is_audio_model_trained, run_audio_inference
from app.services.inference import is_model_trained, run_image_inference


def run_latency_benchmark(model_names: list[str], runs: int = 3) -> dict[str, Any]:
    """Measure real cold/warm CPU/GPU inference latency across available trained models."""
    import soundfile as sf

    runs = max(1, min(runs, 10))
    model_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        rng = np.random.default_rng(42)
        test_img = tmp_dir / "bench.png"
        Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(test_img)

        test_wav = tmp_dir / "bench.wav"
        t = np.linspace(0, 2.0, 32000, endpoint=False)
        sf.write(str(test_wav), (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), 16000)

        for name in model_names:
            is_audio = (name in AUDIO_HF_DIRS) or (name in AUDIO_PT_FILES)
            trained = is_audio_model_trained(name) if is_audio else is_model_trained(name)
            if not trained:
                model_results.append(
                    {
                        "model_name": name,
                        "modality": "audio" if is_audio else "image",
                        "status": "model_not_trained",
                        "runs": 0,
                        "mean_ms": None,
                        "median_ms": None,
                        "p95_ms": None,
                        "min_ms": None,
                        "max_ms": None,
                        "device": None,
                    }
                )
                continue

            latencies: list[float] = []
            device = None
            for _ in range(runs):
                if is_audio:
                    out = run_audio_inference(test_wav, name, max_windows=1)
                else:
                    out = run_image_inference(test_img, name, generate_gradcam=False, generate_shap=False)
                latencies.append(out.inference_time_ms)
                device = out.inference_device

            model_results.append(
                {
                    "model_name": name,
                    "modality": "audio" if is_audio else "image",
                    "status": "measured",
                    "runs": len(latencies),
                    "mean_ms": round(statistics.mean(latencies), 2),
                    "median_ms": round(statistics.median(latencies), 2),
                    "p95_ms": round(float(np.percentile(latencies, 95)), 2),
                    "min_ms": round(min(latencies), 2),
                    "max_ms": round(max(latencies), 2),
                    "device": device,
                }
            )

    return {
        "experiment_type": "latency_probe",
        "runs_per_model": runs,
        "models": model_results,
        "note": (
            "Synthetic random noise/tone inputs were used strictly for inference-time profiling. "
            "No classification accuracy is reported from latency probes."
        ),
    }


def run_image_dataset_benchmark(dataset_dir: Path, model_names: list[str], max_per_class: int = 100) -> dict[str, Any]:
    """Evaluate trained image models on an identical held-out folder {real,fake}/*."""
    real_dir = dataset_dir / "real"
    fake_dir = dataset_dir / "fake"
    if not real_dir.is_dir() or not fake_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder '{dataset_dir}' must contain 'real/' and 'fake/' subdirectories. "
            "No metrics were fabricated."
        )

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    real_files = [p for p in sorted(real_dir.rglob("*")) if p.is_file() and p.suffix.lower() in exts][:max_per_class]
    fake_files = [p for p in sorted(fake_dir.rglob("*")) if p.is_file() and p.suffix.lower() in exts][:max_per_class]
    samples = [(p, 0) for p in real_files] + [(p, 1) for p in fake_files]
    if not samples:
        raise ValueError("No valid image files found under real/ and fake/ directories.")

    model_results: list[dict[str, Any]] = []
    for name in model_names:
        if not is_model_trained(name):
            model_results.append({"model_name": name, "status": "model_not_trained"})
            continue
        y_true, y_pred, y_prob, lats = [], [], [], []
        for path, label in samples:
            out = run_image_inference(path, name, generate_gradcam=False, generate_shap=False)
            y_true.append(label)
            y_pred.append(1 if out.prediction_label == "fake" else 0)
            y_prob.append(out.fake_probability)
            lats.append(out.inference_time_ms)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        try:
            auc = round(float(roc_auc_score(y_true, y_prob)), 4)
            fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
            roc_points = [
                {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
                for f, t in zip(fpr_arr, tpr_arr)
            ][:40]
        except ValueError:
            auc = None
            roc_points = []

        model_results.append(
            {
                "model_name": name,
                "status": "evaluated",
                "samples_evaluated": len(samples),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "roc_auc": auc,
                "confusion_matrix": cm.tolist(),
                "roc_curve": roc_points,
                "mean_latency_ms": round(statistics.mean(lats), 2),
            }
        )

    return {
        "experiment_type": "dataset_eval",
        "dataset_path": str(dataset_dir),
        "total_samples": len(samples),
        "real_count": len(real_files),
        "fake_count": len(fake_files),
        "models": model_results,
    }
