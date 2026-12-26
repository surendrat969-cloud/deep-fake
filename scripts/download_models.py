"""Idempotent downloader for Apache-2.0 pretrained image (ViT) and audio (Wav2Vec2) models."""

from __future__ import annotations

import os
from pathlib import Path

IMAGE_MODELS = (
    ("dima806/deepfake_vs_real_image_detection", "hf_vit_dima806"),
    ("prithivMLmods/Deep-Fake-Detector-v2-Model", "hf_deepfake_detector"),
)

AUDIO_MODELS = (
    ("Bisher/wav2vec2_ASV_deepfake_audio_detection", "hf_wav2vec2_asvspoof"),
)


def main() -> None:
    weights_root = Path(os.getenv("ML_WEIGHTS_DIR", "ml/weights")).resolve()
    weights_root.mkdir(parents=True, exist_ok=True)

    missing_img = [
        (repo_id, weights_root / folder)
        for repo_id, folder in IMAGE_MODELS
        if not (weights_root / folder / "config.json").is_file()
    ]
    missing_audio = [
        (repo_id, weights_root / folder)
        for repo_id, folder in AUDIO_MODELS
        if not (weights_root / folder / "config.json").is_file()
    ]

    if not missing_img and not missing_audio:
        print("All pretrained image and audio models are already present in", weights_root)
        return

    if missing_img:
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        for repo_id, dest in missing_img:
            print(f"Downloading image model {repo_id} -> {dest} ...")
            dest.mkdir(parents=True, exist_ok=True)
            processor = AutoImageProcessor.from_pretrained(repo_id)
            model = AutoModelForImageClassification.from_pretrained(
                repo_id, attn_implementation="eager"
            )
            processor.save_pretrained(str(dest))
            model.save_pretrained(str(dest))
            print(f"Saved {dest}")

    if missing_audio:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        for repo_id, dest in missing_audio:
            print(f"Downloading audio model {repo_id} -> {dest} ...")
            dest.mkdir(parents=True, exist_ok=True)
            feature_extractor = AutoFeatureExtractor.from_pretrained(repo_id)
            model = AutoModelForAudioClassification.from_pretrained(repo_id)
            feature_extractor.save_pretrained(str(dest))
            model.save_pretrained(str(dest))
            print(f"Saved {dest}")


if __name__ == "__main__":
    main()
