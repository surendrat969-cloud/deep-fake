"""Idempotent database seed for roles, model registry, and optional admin bootstrap."""

from __future__ import annotations

import json
import logging
import os

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import hash_password
from app.models.entities import ModelInfo, Role, User

logger = logging.getLogger(__name__)

DEFAULT_ROLES = (
    ("user", "Standard user able to analyze media and manage personal detections/reports."),
    ("admin", "Administrator with access to user management, model registry, and audit logs."),
)

DEFAULT_MODELS = (
    {
        "name": "vit_deepfake_dima806",
        "architecture": "ViT Deepfake vs Real (dima806 / Apache-2.0)",
        "version": "1.0.0",
        "description": (
            "Pretrained open-source Vision Transformer (dima806/deepfake_vs_real_image_detection, "
            "Apache-2.0) fine-tuned for real vs. fake image classification. Supports Attention "
            "Rollout heatmaps and SHAP region attribution."
        ),
        "weights_dir": "hf_vit_dima806",
        "dataset_name": "Public pretrained weights (dima806 / Hugging Face, Apache-2.0)",
        "is_active": True,
        "supports_gradcam": False,
        "supports_shap": True,
        "supports_attention": True,
    },
    {
        "name": "vit_deepfake_v2_prithiv",
        "architecture": "ViT Deepfake Detector v2 (prithivMLmods / Apache-2.0)",
        "version": "2.0.0",
        "description": (
            "Pretrained open-source Vision Transformer (prithivMLmods/Deep-Fake-Detector-v2-Model, "
            "Apache-2.0) for comparative Realism vs. Deepfake detection. Supports Attention "
            "Rollout heatmaps and SHAP attribution."
        ),
        "weights_dir": "hf_deepfake_detector",
        "dataset_name": "Public pretrained weights (prithivMLmods / Hugging Face, Apache-2.0)",
        "is_active": False,
        "supports_gradcam": False,
        "supports_shap": True,
        "supports_attention": True,
    },
    {
        "name": "efficientnet_b0",
        "architecture": "EfficientNet-B0 (Custom Trainable)",
        "version": "1.0.0",
        "description": (
            "Transfer-learning CNN classifier tuned for 4 GB VRAM GPUs. "
            "Train on FaceForensics++ / DFDC via ml/training/train.py. Supports Grad-CAM & SHAP."
        ),
        "weights_filename": "efficientnet_b0_deepfake.pt",
        "meta_filename": "efficientnet_b0_deepfake.meta.json",
        "dataset_name": "FaceForensics++ / DFDC (requires user-provided dataset)",
        "is_active": False,
        "supports_gradcam": True,
        "supports_shap": True,
        "supports_attention": False,
    },
    {
        "name": "cnn_baseline",
        "architecture": "Custom Baseline CNN (Trainable)",
        "version": "1.0.0",
        "description": (
            "Lightweight 4-block convolutional neural network baseline for comparative benchmarks."
        ),
        "weights_filename": "cnn_baseline_deepfake.pt",
        "meta_filename": "cnn_baseline_deepfake.meta.json",
        "dataset_name": "FaceForensics++ / DFDC (requires user-provided dataset)",
        "is_active": False,
        "supports_gradcam": True,
        "supports_shap": True,
        "supports_attention": False,
    },
    {
        "name": "vit_experiment",
        "architecture": "Vision Transformer (timm vit_small_patch16_224)",
        "version": "1.0.0",
        "description": (
            "Custom comparative Vision Transformer training pipeline supporting attention rollout."
        ),
        "weights_filename": "vit_experiment_deepfake.pt",
        "meta_filename": "vit_experiment_deepfake.meta.json",
        "dataset_name": "FaceForensics++ / DFDC (requires user-provided dataset)",
        "is_active": False,
        "supports_gradcam": False,
        "supports_shap": True,
        "supports_attention": True,
    },
    {
        "name": "wav2vec2_asvspoof",
        "architecture": "Wav2Vec2 Audio Deepfake Detector (Bisher / ASVspoof 2019 LA, Apache-2.0)",
        "version": "1.0.0",
        "description": (
            "Pretrained open-source Wav2Vec 2.0 audio classifier fine-tuned on ASVspoof 2019 LA "
            "for bonafide vs. spoof speech detection (sliding-window analysis + mel-spectrogram)."
        ),
        "weights_dir": "hf_wav2vec2_asvspoof",
        "dataset_name": "ASVspoof 2019 LA (public pretrained weights, Apache-2.0)",
        "is_active": False,
        "supports_gradcam": False,
        "supports_shap": False,
        "supports_attention": False,
    },
    {
        "name": "audio_cnn_baseline",
        "architecture": "Audio Spectrogram CNN (Custom Trainable)",
        "version": "1.0.0",
        "description": (
            "Lightweight 4-block 2D CNN operating on log-mel spectrograms. "
            "Train on ASVspoof-style datasets via ml/training/train_audio.py."
        ),
        "weights_filename": "audio_cnn_baseline.pt",
        "meta_filename": "audio_cnn_baseline.meta.json",
        "dataset_name": "ASVspoof 2019 / 2021 (requires licensed dataset)",
        "is_active": False,
        "supports_gradcam": False,
        "supports_shap": False,
        "supports_attention": False,
    },
)


def seed_database(db: Session) -> None:
    """Seed required roles, model registry records (honestly synced with disk), and optional admin."""
    settings = get_settings()

    role_map: dict[str, Role] = {}
    for role_name, desc in DEFAULT_ROLES:
        role = db.scalar(select(Role).where(Role.name == role_name))
        if not role:
            role = Role(name=role_name, description=desc)
            db.add(role)
            db.flush()
        role_map[role_name] = role

    weights_dir = settings.ml_weights_path
    hf_primary_present = (weights_dir / "hf_vit_dima806" / "config.json").is_file()

    for item in DEFAULT_MODELS:
        metrics = None
        if "weights_dir" in item:
            model_dir = weights_dir / item["weights_dir"]
            has_weights = (model_dir / "config.json").is_file()
            weights_label = str(model_dir.name) if has_weights else None
        else:
            weights_file = weights_dir / item["weights_filename"]
            meta_file = weights_dir / item["meta_filename"]
            has_weights = weights_file.is_file()
            weights_label = str(weights_file.name) if has_weights else None
            if meta_file.is_file():
                try:
                    metrics = json.loads(meta_file.read_text(encoding="utf-8")).get("metrics")
                except Exception:
                    metrics = None

        model = db.scalar(
            select(ModelInfo).where(
                ModelInfo.name == item["name"], ModelInfo.version == item["version"]
            )
        )
        if not model:
            model = ModelInfo(
                name=item["name"],
                architecture=item["architecture"],
                version=item["version"],
                description=item["description"],
                weights_path=weights_label,
                dataset_name=item["dataset_name"],
                training_status="trained" if has_weights else "not_trained",
                is_active=item["is_active"],
                supports_gradcam=item["supports_gradcam"],
                supports_shap=item["supports_shap"],
                supports_attention=item["supports_attention"],
                metrics_json=metrics,
            )
            db.add(model)
        else:
            model.weights_path = weights_label
            model.training_status = "trained" if has_weights else "not_trained"
            if metrics is not None:
                model.metrics_json = metrics
            # Ensure the newly added pretrained model becomes default if old default had no weights
            if hf_primary_present and item["name"] == "vit_deepfake_dima806":
                model.is_active = True
            elif hf_primary_present and item["name"] == "efficientnet_b0" and not has_weights:
                model.is_active = False

    admin_email = os.getenv("ADMIN_EMAIL", "").strip().lower()
    admin_password = os.getenv("ADMIN_PASSWORD", "")
    if admin_email and admin_password:
        existing_admin = db.scalar(select(User).where(User.email == admin_email))
        if not existing_admin:
            admin = User(
                full_name=os.getenv("ADMIN_FULL_NAME", "System Administrator"),
                email=admin_email,
                hashed_password=hash_password(admin_password),
                role_id=role_map["admin"].id,
                is_active=True,
                is_verified=True,
            )
            db.add(admin)
            logger.info("Bootstrapped admin account from ADMIN_EMAIL.")

    db.commit()
