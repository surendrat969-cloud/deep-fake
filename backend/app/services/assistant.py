"""Grounded AI Explanation Assistant driven strictly by stored analysis data.

Never invents forensic evidence, never claims absolute certainty, and clearly
distinguishes recorded model findings from natural-language explanation.
"""

from __future__ import annotations

from typing import Any

from app.models.entities import DetectionResult

ASSISTANT_DISCLAIMER = (
    "Assistant Explanation — generated strictly from stored model outputs, metadata, "
    "and forensic heuristics for this record. It does NOT represent independent forensic "
    "verification or absolute certainty."
)


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "unavailable"


def answer_detection_question(det: DetectionResult, question: str) -> dict[str, Any]:
    """Produce a structured, evidence-grounded answer referencing only persisted facts."""
    q = (question or "").strip().lower()
    image = det.image
    exif = (image.exif_metadata_json or {}) if image else {}
    forensics = (image.forensic_metrics_json or {}) if image else {}

    # 1. Build verified fact bullet list from DB row
    model_findings: dict[str, Any] = {
        "detection_id": det.id,
        "media_type": det.media_type,
        "status": det.status,
        "model_name": det.model_name,
        "model_version": det.model_version,
        "prediction_label": det.prediction_label,
        "verdict_text": det.verdict_text,
        "confidence_score": det.confidence_score,
        "real_probability": det.real_probability,
        "fake_probability": det.fake_probability,
        "has_gradcam_or_attention": len(det.gradcam_explanations) > 0,
        "has_shap": len(det.shap_explanations) > 0,
        "faces_detected": image.faces_detected if image else None,
        "exif_status": exif.get("status") if exif else None,
        "editing_software_detected": exif.get("editing_software_detected") if exif else None,
    }

    lines: list[str] = []

    if det.status == "model_not_trained":
        lines.append(
            f"Model '{det.model_name}' (v{det.model_version}) does not currently have a trained "
            "checkpoint on disk, so no prediction or confidence score was produced. "
            "This platform never fabricates outputs."
        )
        return {
            "question": question,
            "answer": " ".join(lines),
            "answer_type": "grounded_rule_based_assistant",
            "model_findings": model_findings,
            "disclaimer": ASSISTANT_DISCLAIMER,
        }

    # Intent matching over grounded data
    if any(k in q for k in ("grad-cam", "gradcam", "heatmap", "attention", "highlight", "red", "region")):
        if det.gradcam_explanations:
            exp = det.gradcam_explanations[0]
            method_label = (
                "ViT Attention Rollout" if exp.method == "vit_attention" else "Grad-CAM"
            )
            lines.append(
                f"The visualization uses {method_label} targeting '{exp.target_layer}'. "
                "Warm/bright regions (red/yellow) received stronger weight from the neural network "
                "when computing its prediction; cool regions (blue) had less influence."
            )
            lines.append(
                "Crucially, a highlighted face or background area only reflects where the model "
                "looked—it is not independently verified proof that pixels were altered there."
            )
        else:
            lines.append(
                "No Grad-CAM or Attention Rollout heatmap is stored for this detection record yet. "
                "Re-run analysis with heatmap generation enabled to inspect model focus."
            )

    elif any(k in q for k in ("confidence", "percent", "probab", "score", "sure", "certain")):
        lines.append(
            f"Model '{det.model_name}' (v{det.model_version}) assigned "
            f"P(Real) = {_fmt_pct(det.real_probability)} and "
            f"P(Fake) = {_fmt_pct(det.fake_probability)}. "
            f"Because the higher class probability determines the verdict, the record is labeled "
            f"'{det.verdict_text or det.prediction_label}' with confidence {_fmt_pct(det.confidence_score)}."
        )
        lines.append(
            "Note that neural-network confidence is a softmax probability, not a guarantee of truth. "
            "Compression, lighting, occlusion, or unfamiliar generators can produce overconfident errors."
        )

    elif any(k in q for k in ("shap", "feature", "contribution", "bar")):
        if det.shap_explanations:
            s = det.shap_explanations[0]
            contribs = s.feature_contributions_json if isinstance(s.feature_contributions_json, list) else []
            top_pos = [c for c in contribs if c.get("contribution", 0) > 0][:3]
            top_neg = [c for c in contribs if c.get("contribution", 0) < 0][:3]
            lines.append(
                f"SHAP ({s.method}) estimated how blurring different grid patches changed the model's "
                "Fake probability relative to the baseline."
            )
            if top_pos:
                pos_str = ", ".join(f"{c['region']} ({c['contribution']:+.5f})" for c in top_pos)
                lines.append(f"Top regions pushing toward FAKE: {pos_str}.")
            if top_neg:
                neg_str = ", ".join(f"{c['region']} ({c['contribution']:+.5f})" for c in top_neg)
                lines.append(f"Top regions pushing toward REAL: {neg_str}.")
        else:
            lines.append(
                "No SHAP explanation is attached to this analysis. You can enable 'Compute SHAP "
                "Region Attributions' during image analysis to generate one."
            )

    elif any(k in q for k in ("exif", "metadata", "camera", "software", "photoshop", "date", "time")):
        if not exif:
            lines.append("EXIF metadata has not been extracted for this record.")
        elif exif.get("status") == "unavailable_or_stripped":
            lines.append(
                f"Format is {exif.get('format')} ({exif.get('width')}x{exif.get('height')} px), "
                "but embedded EXIF tags are unavailable or stripped. Stripped EXIF is extremely "
                "common on social-media downloads and screenshots, so it is NOT proof of manipulation."
            )
        else:
            lines.append(
                f"EXIF metadata is present for this {exif.get('format')} image "
                f"({exif.get('width')}x{exif.get('height')} px). "
                f"Camera: {exif.get('camera_make') or 'N/A'} {exif.get('camera_model') or ''}. "
                f"Original capture date: {exif.get('datetime_original') or 'Unavailable'}."
            )
            if exif.get("editing_software_detected"):
                lines.append(
                    f"Software tag indicates '{exif.get('software')}' "
                    f"(matched keyword: {exif.get('editing_software_match')}). "
                    "Note that benign cropping or resizing can also record editing software."
                )

    elif any(k in q for k in ("ela", "noise", "blur", "sharp", "forensic", "artifact", "face")):
        if forensics:
            lines.append(
                f"Stored pixel forensics show Laplacian sharpness = {forensics.get('sharpness_laplacian_var')}, "
                f"noise residual (MAD) = {forensics.get('noise_residual_mad')}, "
                f"Canny edge density = {(forensics.get('edge_density', 0) * 100):.2f}%, "
                f"and {forensics.get('faces_detected', 0)} frontal face(s) detected by OpenCV."
            )
            ela = forensics.get("ela") or {}
            if ela:
                lines.append(
                    f"ELA (JPEG Q{ela.get('jpeg_quality_reference', 90)}) measured mean={ela.get('ela_mean')}, "
                    f"std={ela.get('ela_std')}, max={ela.get('ela_max')}."
                )
            obs = forensics.get("observations") or []
            if obs:
                lines.append("Key observation: " + obs[0])
        else:
            lines.append("Image forensic signal metrics are not recorded for this item.")

    elif any(k in q for k in ("audio", "voice", "spectrogram", "mfcc", "wav", "mp3", "spoof", "sound")):
        if det.media_type == "audio" and det.audio:
            af = det.audio.audio_features_json or {}
            lines.append(
                f"This audio analysis used '{det.model_name}' (v{det.model_version}) on a "
                f"{det.audio.duration_seconds}s clip ({det.audio.sample_rate} Hz). "
                f"Verdict: '{det.verdict_text}' with P(Real/Bonafide)={_fmt_pct(det.real_probability)} "
                f"and P(Fake/Spoof)={_fmt_pct(det.fake_probability)}."
            )
            if af:
                lines.append(
                    f"Extracted acoustic stats: spectral centroid={af.get('spectral_centroid_hz_mean')} Hz, "
                    f"flatness={af.get('spectral_flatness_mean')}, "
                    f"silence ratio={(af.get('silence_ratio', 0) * 100):.1f}%."
                )
            lines.append(
                "Note: Wav2Vec2 ASVspoof probabilities reflect similarity to synthetic speech patterns "
                "and are not independently verified proof of voice cloning."
            )
        else:
            lines.append("This record is not an audio analysis.")

    elif any(k in q for k in ("video", "frame", "timestamp", "suspicious")):
        if det.media_type == "video":
            lines.append(
                f"This video analysis extracted {det.frames_extracted} sampled frame(s), "
                f"analyzed {det.frames_analyzed}, and flagged {det.suspicious_frames_count} "
                "frame(s) as suspicious."
            )
            lines.append(
                "Important limitation: frame-level classification does not inspect audio tracks, "
                "temporal lip-sync consistency, or skipped intermediate frames."
            )
        else:
            lines.append("This record is a static image analysis, not a video.")

    else:
        # Default comprehensive grounded overview ("Why did the model give this result?")
        if det.media_type == "video":
            lines.append(
                f"Using model '{det.model_name}' (v{det.model_version}), {det.frames_analyzed} of "
                f"{det.frames_extracted} sampled video frames were analyzed and "
                f"{det.suspicious_frames_count} were flagged suspicious, resulting in "
                f"'{det.verdict_text or det.status}'."
            )
        else:
            lines.append(
                f"Model '{det.model_name}' (v{det.model_version}) classified this image as "
                f"'{det.verdict_text}' with confidence {_fmt_pct(det.confidence_score)} "
                f"(P(Real)={_fmt_pct(det.real_probability)}, P(Fake)={_fmt_pct(det.fake_probability)})."
            )
        if det.gradcam_explanations:
            lines.append(
                "An attention/Grad-CAM map is attached to show which regions most strongly influenced "
                "the model; inspect whether focus falls on facial features or background noise."
            )
        if exif and exif.get("editing_software_detected"):
            lines.append(
                f"Additionally, EXIF metadata records software '{exif.get('software')}'."
            )
        lines.append(
            "Because single-model scores can be affected by compression, lighting, or domain shift, "
            "consider comparing multiple models in the comparison panel before drawing conclusions."
        )

    return {
        "question": question,
        "answer": " ".join(lines),
        "answer_type": "grounded_rule_based_assistant",
        "model_findings": model_findings,
        "disclaimer": ASSISTANT_DISCLAIMER,
    }
