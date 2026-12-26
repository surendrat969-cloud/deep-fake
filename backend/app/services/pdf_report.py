"""Upgraded ReportLab A4 PDF forensic authenticity report generator (Phase 5).

Includes: unique analysis ID, file hashes & metadata, EXIF table, pixel forensic signals,
ELA & face-box visuals, Grad-CAM/Attention & SHAP figures, model evaluation info (when
really present in DB), video frame table, and scientific limitations disclaimer.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import DetectionResult, ModelInfo, Report


def _styled_table(rows: list[list[str]], col_widths: list[float], header_hex: str = "#1e1b4b") -> Table:
    tbl = Table(rows, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_hex)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_pdf_report(db: Session, detection: DetectionResult) -> Report:
    """Create a comprehensive downloadable PDF forensic report and persist metadata."""
    settings = get_settings()
    reports_dir = settings.storage_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    analysis_uid = f"EDDS-{detection.id:05d}-{uuid.uuid4().hex[:6].upper()}"
    filename = f"report_det{detection.id}_{uuid.uuid4().hex[:8]}.pdf"
    pdf_path = reports_dir / filename

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "Sub",
        parent=styles["BodyText"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#3730a3"),
        spaceBefore=11,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=8.8,
        textColor=colors.HexColor("#334155"),
        leading=12.5,
    )

    elements = [
        Paragraph("Explainable Deepfake Detection System", title_style),
        Paragraph(
            f"Forensic Media Authenticity & Explainable AI Report &nbsp;|&nbsp; "
            f"<b>Report ID:</b> {analysis_uid}",
            subtitle_style,
        ),
    ]

    media_obj = detection.image or detection.video or detection.audio
    media_name = media_obj.original_filename if media_obj else "N/A"
    sha_hash = media_obj.sha256_hash if media_obj else "N/A"
    file_size = f"{media_obj.file_size_bytes / 1024:.1f} KB" if media_obj else "N/A"
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    meta_rows = [
        ["Field", "Recorded Value"],
        ["Unique Analysis ID", analysis_uid],
        ["Detection Record", f"#{detection.id} ({detection.media_type.upper()})"],
        ["Original Filename", media_name],
        ["File Size / SHA-256", f"{file_size} / {sha_hash[:24]}..."],
        ["Status", detection.status.replace("_", " ").upper()],
        ["Verdict", detection.verdict_text or "Pending / Model Not Trained"],
        [
            "Confidence (Real / Fake)",
            (
                f"{detection.confidence_score * 100:.2f}% "
                f"(Real: {detection.real_probability * 100:.2f}%, Fake: {detection.fake_probability * 100:.2f}%)"
                if (
                    detection.confidence_score is not None
                    and detection.real_probability is not None
                    and detection.fake_probability is not None
                )
                else "N/A"
            ),
        ],
        ["Model & Version", f"{detection.model_name} (v{detection.model_version})"],
        ["Inference Device / Latency", f"{detection.inference_device or 'N/A'} / {detection.inference_time_ms or 'N/A'} ms"],
        ["Generated At", generated_at],
    ]
    elements.append(_styled_table(meta_rows, [2.1 * inch, 5.0 * inch]))

    elements.append(Paragraph("1. Analysis Summary", heading_style))
    elements.append(
        Paragraph(
            detection.summary or "No prediction summary is available for this record yet.",
            body_style,
        )
    )

    # Model evaluation metadata (ONLY if real metrics_json exists in registry)
    model_row = (
        db.get(ModelInfo, detection.model_id) if detection.model_id else None
    )
    if model_row and isinstance(model_row.metrics_json, dict):
        elements.append(Paragraph("2. Recorded Model Evaluation Metrics", heading_style))
        m_rows = [["Metric", "Measured Value"]]
        for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            if k in model_row.metrics_json:
                m_rows.append([k.replace("_", " ").title(), str(model_row.metrics_json[k])])
        if len(m_rows) > 1:
            elements.append(_styled_table(m_rows, [2.5 * inch, 4.6 * inch], header_hex="#334155"))

    # EXIF metadata & forensics (images only)
    if detection.media_type == "image" and detection.image:
        exif = detection.image.exif_metadata_json
        if isinstance(exif, dict):
            elements.append(Paragraph("3. Image Metadata (EXIF) Inspection", heading_style))
            e_rows = [
                ["EXIF Field", "Value"],
                ["Metadata Status", str(exif.get("status", "unknown")).replace("_", " ").upper()],
                ["Format / Color / Size", f"{exif.get('format')} / {exif.get('color_mode')} / {exif.get('width')}x{exif.get('height')} px"],
                ["Camera Make / Model", f"{exif.get('camera_make') or 'Unavailable'} / {exif.get('camera_model') or 'Unavailable'}"],
                ["Software Tag", str(exif.get("software") or "Unavailable")],
                ["Date Original / Modified", f"{exif.get('datetime_original') or 'Unavailable'} / {exif.get('datetime_modified') or 'Unavailable'}"],
                ["Editing Tag Match", str(exif.get("editing_software_match") or "None detected")],
            ]
            elements.append(_styled_table(e_rows, [2.1 * inch, 5.0 * inch], header_hex="#312e81"))
            elements.append(Spacer(1, 3))
            elements.append(Paragraph(f"<i>{exif.get('disclaimer', '')}</i>", body_style))

        fm = detection.image.forensic_metrics_json
        if isinstance(fm, dict):
            elements.append(Paragraph("4. Image Forensic Signal Metrics", heading_style))
            ela = fm.get("ela") or {}
            f_rows = [
                ["Signal", "Measured Value"],
                ["Laplacian Sharpness Variance", str(fm.get("sharpness_laplacian_var", "N/A"))],
                ["Noise Residual (MAD)", str(fm.get("noise_residual_mad", "N/A"))],
                ["Canny Edge Density", f"{float(fm.get('edge_density', 0)) * 100:.2f}%"],
                ["Faces Detected (OpenCV Haar)", str(fm.get("faces_detected", 0))],
                ["Face / Background Sharpness Ratio", str(fm.get("face_bg_sharpness_ratio") or "N/A")],
                ["ELA (mean / std / max)", f"{ela.get('ela_mean', 'N/A')} / {ela.get('ela_std', 'N/A')} / {ela.get('ela_max', 'N/A')}"],
            ]
            elements.append(_styled_table(f_rows, [2.6 * inch, 4.5 * inch], header_hex="#0f766e"))
            obs = fm.get("observations") or []
            if obs:
                elements.append(Spacer(1, 3))
                elements.append(Paragraph("<b>Heuristic Observations:</b> " + " ".join(obs), body_style))

            # Embed ELA and face boxes side by side when available
            img_cells = []
            ela_name = ela.get("ela_filename")
            boxes_name = fm.get("face_boxes_filename")
            if ela_name:
                ela_p = settings.storage_path / "heatmaps" / ela_name
                if ela_p.is_file():
                    img_cells.append(RLImage(str(ela_p), width=3.1 * inch, height=2.2 * inch))
            if boxes_name:
                box_p = settings.storage_path / "heatmaps" / boxes_name
                if box_p.is_file():
                    img_cells.append(RLImage(str(box_p), width=3.1 * inch, height=2.2 * inch))
            if img_cells:
                elements.append(Spacer(1, 6))
                grid = Table([img_cells], colWidths=[3.4 * inch] * len(img_cells))
                elements.append(grid)

    # Grad-CAM / Attention embedded visuals
    if detection.gradcam_explanations:
        elements.append(Paragraph("5. Explainable AI — Grad-CAM / Attention Visualization", heading_style))
        for exp in detection.gradcam_explanations[:2]:
            overlay_path = settings.storage_path / "heatmaps" / exp.overlay_filename
            if overlay_path.is_file():
                elements.append(RLImage(str(overlay_path), width=3.5 * inch, height=2.6 * inch))
                elements.append(Spacer(1, 4))
            elements.append(
                Paragraph(
                    f"<b>Method:</b> {exp.method} | <b>Layer:</b> {exp.target_layer}<br/>"
                    f"<i>{exp.caveat_note}</i>",
                    body_style,
                )
            )
            elements.append(Spacer(1, 5))

    # SHAP embedded visual
    if detection.shap_explanations:
        elements.append(Paragraph("6. Explainable AI — SHAP Feature Attribution", heading_style))
        for exp in detection.shap_explanations[:1]:
            if exp.plot_filename:
                plot_path = settings.storage_path / "heatmaps" / exp.plot_filename
                if plot_path.is_file():
                    elements.append(RLImage(str(plot_path), width=5.8 * inch, height=2.5 * inch))
                    elements.append(Spacer(1, 4))
            elements.append(Paragraph(f"<i>{exp.caveat_note}</i>", body_style))

    # Audio analysis section (Phase 19)
    if detection.media_type == "audio" and detection.audio:
        audio = detection.audio
        elements.append(Paragraph("Audio Signal & Acoustic Feature Analysis", heading_style))
        af = audio.audio_features_json or {}
        a_rows = [
            ["Audio Metric", "Measured Value"],
            ["Duration / Channels", f"{audio.duration_seconds or 'N/A'} s / {audio.channels or 'N/A'} ch"],
            ["Original / Analysis Sample Rate", f"{audio.sample_rate or 'N/A'} Hz / {af.get('analysis_sample_rate', 16000)} Hz"],
            ["Peak Amplitude / RMS Energy", f"{af.get('peak_amplitude', 'N/A')} / {af.get('rms_energy_mean', 'N/A')}"],
            ["Dynamic Range / Silence Ratio", f"{af.get('dynamic_range_db', 'N/A')} dB / {float(af.get('silence_ratio', 0)) * 100:.1f}%"],
            ["Zero-Crossing Rate (mean)", str(af.get("zero_crossing_rate_mean", "N/A"))],
            ["Spectral Centroid / Rolloff", f"{af.get('spectral_centroid_hz_mean', 'N/A')} Hz / {af.get('spectral_rolloff_hz_mean', 'N/A')} Hz"],
            ["Spectral Bandwidth / Flatness", f"{af.get('spectral_bandwidth_hz_mean', 'N/A')} Hz / {af.get('spectral_flatness_mean', 'N/A')}"],
        ]
        elements.append(_styled_table(a_rows, [2.7 * inch, 4.4 * inch], header_hex="#0f766e"))
        if audio.waveform_filename:
            wf_p = settings.storage_path / "spectrograms" / audio.waveform_filename
            if wf_p.is_file():
                elements.append(Spacer(1, 6))
                elements.append(RLImage(str(wf_p), width=6.6 * inch, height=2.0 * inch))
        if audio.spectrogram_filename:
            sp_p = settings.storage_path / "spectrograms" / audio.spectrogram_filename
            if sp_p.is_file():
                elements.append(Spacer(1, 6))
                elements.append(RLImage(str(sp_p), width=6.6 * inch, height=2.3 * inch))
        segs = detection.segment_results_json
        if isinstance(segs, list) and segs:
            elements.append(Paragraph("Audio Time-Window Predictions", heading_style))
            s_rows = [["Window #", "Start (s)", "End (s)", "P(Real)", "P(Fake)", "Flag"]]
            for s in segs[:20]:
                s_rows.append(
                    [
                        str(s.get("segment_index")),
                        f"{s.get('start_seconds', 0):.2f}",
                        f"{s.get('end_seconds', 0):.2f}",
                        f"{float(s.get('real_probability', 0)) * 100:.1f}%",
                        f"{float(s.get('fake_probability', 0)) * 100:.1f}%",
                        "SUSPICIOUS" if s.get("is_suspicious") else "OK",
                    ]
                )
            elements.append(
                _styled_table(
                    s_rows,
                    [0.9 * inch, 1.0 * inch, 1.0 * inch, 1.2 * inch, 1.2 * inch, 1.4 * inch],
                    header_hex="#312e81",
                )
            )

    # Video frame summary table
    if detection.media_type == "video" and detection.frames:
        elements.append(Paragraph("Video Frame-Level Analysis", heading_style))
        elements.append(
            Paragraph(
                f"Extracted: {detection.frames_extracted} | "
                f"Analyzed: {detection.frames_analyzed} | "
                f"Suspicious: {detection.suspicious_frames_count}",
                body_style,
            )
        )
        elements.append(Spacer(1, 5))
        frame_rows = [["Frame #", "Timestamp (s)", "Faces", "Prediction", "Confidence", "Flag"]]
        for frame in detection.frames[:30]:
            frame_rows.append(
                [
                    str(frame.frame_index),
                    f"{frame.timestamp_ms / 1000.0:.2f}",
                    str(frame.faces_detected),
                    (frame.prediction_label or "unclassified").upper(),
                    f"{frame.confidence_score * 100:.1f}%"
                    if frame.confidence_score is not None
                    else "N/A",
                    "SUSPICIOUS" if frame.is_suspicious else "OK",
                ]
            )
        elements.append(
            _styled_table(
                frame_rows,
                [0.85 * inch, 1.15 * inch, 0.75 * inch, 1.55 * inch, 1.15 * inch, 1.25 * inch],
                header_hex="#312e81",
            )
        )

    elements.append(Paragraph("Limitations & Scientific Disclaimer", heading_style))
    disclaimer = detection.limitations_note or (
        "Automated deepfake detection models are probabilistic and subject to false positives "
        "and false negatives. Explainability visualizations highlight model attention or feature "
        "contribution rather than definitive proof of tampering."
    )
    elements.append(Paragraph(disclaimer, body_style))

    doc.build(elements)
    file_size_out = Path(pdf_path).stat().st_size if pdf_path.is_file() else 0

    report = Report(
        detection_id=detection.id,
        owner_id=detection.owner_id,
        report_filename=filename,
        file_size_bytes=file_size_out,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report
