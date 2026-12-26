"""PDF report generators for Forensic Cases (Phase 24), Bulk Batches (Phase 25), and Benchmarks (Phase 22)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.config import get_settings
from app.models.entities import BenchmarkExperiment, BulkBatch, ForensicCase


def _tbl(rows: list[list[str]], widths: list[float], color_hex: str = "#1e1b4b") -> Table:
    t = Table(rows, colWidths=widths)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(color_hex)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def build_case_pdf(case: ForensicCase) -> Path:
    reports_dir = get_settings().storage_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"case_{case.case_code}_{uuid.uuid4().hex[:6]}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=0.55 * inch, rightMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    body = ParagraphStyle("B", parent=styles["BodyText"], fontSize=9, leading=13, textColor=colors.HexColor("#334155"))
    hdr = ParagraphStyle("H", parent=styles["Heading2"], fontSize=11, textColor=colors.HexColor("#3730a3"), spaceBefore=10)

    elems = [
        Paragraph(f"Digital Forensic Case Summary: {case.case_code}", styles["Heading1"]),
        Paragraph(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}", body),
        Spacer(1, 8),
        _tbl(
            [
                ["Field", "Value"],
                ["Case ID", case.case_code],
                ["Title", case.title],
                ["Status / Priority", f"{case.status.upper()} / {case.priority.upper()}"],
                ["Description", case.description or "None provided"],
                ["Evidence Items", str(len(case.evidence_items))],
                ["Investigator Notes", str(len(case.notes))],
            ],
            [1.8 * inch, 5.3 * inch],
        ),
    ]

    if case.evidence_items:
        elems.append(Paragraph("Attached Evidence", hdr))
        erows = [["Label", "Type", "Linked Detection", "Added By"]]
        for ev in case.evidence_items:
            erows.append([ev.label, ev.media_type, f"#{ev.detection_id}" if ev.detection_id else "—", ev.added_by_email or "—"])
        elems.append(_tbl(erows, [2.7 * inch, 1.1 * inch, 1.3 * inch, 2.0 * inch], "#312e81"))

    if case.notes:
        elems.append(Paragraph("Investigator Notes", hdr))
        for n in case.notes:
            elems.append(Paragraph(f"<b>{n.author_email}</b> ({n.created_at.strftime('%Y-%m-%d %H:%M')}): {n.content}", body))
            elems.append(Spacer(1, 4))

    elems.append(Paragraph("Disclaimer", hdr))
    elems.append(Paragraph("Linked AI predictions are probabilistic signals assisting investigation, not standalone legal proof.", body))
    doc.build(elems)
    return path


def build_bulk_pdf(batch: BulkBatch) -> Path:
    reports_dir = get_settings().storage_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"bulk_{batch.batch_code}_{uuid.uuid4().hex[:6]}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=0.55 * inch, rightMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    elems = [
        Paragraph(f"Bulk Media Detection Summary: {batch.batch_code}", styles["Heading1"]),
        Paragraph(
            f"Model: {batch.model_name} | Total: {batch.total_files} | "
            f"Completed: {batch.completed_files} | Failed: {batch.failed_files}",
            styles["BodyText"],
        ),
        Spacer(1, 10),
    ]
    rows = [["File", "Status", "Prediction", "Confidence", "Det #"]]
    for item in batch.items:
        rows.append(
            [
                item.original_filename[:32],
                item.status,
                (item.prediction_label or "—").upper(),
                f"{item.confidence_score * 100:.1f}%" if item.confidence_score is not None else "—",
                f"#{item.detection_id}" if item.detection_id else "—",
            ]
        )
    elems.append(_tbl(rows, [2.4 * inch, 1.3 * inch, 1.1 * inch, 1.1 * inch, 1.0 * inch], "#0f766e"))
    doc.build(elems)
    return path


def build_benchmark_pdf(exp: BenchmarkExperiment) -> Path:
    reports_dir = get_settings().storage_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"benchmark_{exp.id}_{uuid.uuid4().hex[:6]}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=0.55 * inch, rightMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    elems = [
        Paragraph(f"Model Benchmark Report: {exp.name}", styles["Heading1"]),
        Paragraph(f"Type: {exp.experiment_type} | Summary: {exp.summary or ''}", styles["BodyText"]),
        Spacer(1, 10),
    ]
    models = (exp.results_json or {}).get("models", [])
    if exp.experiment_type == "latency_probe":
        rows = [["Model", "Modality", "Status", "Mean (ms)", "Median (ms)", "P95 (ms)"]]
        for m in models:
            rows.append([m.get("model_name", ""), m.get("modality", ""), m.get("status", ""), str(m.get("mean_ms", "—")), str(m.get("median_ms", "—")), str(m.get("p95_ms", "—"))])
        elems.append(_tbl(rows, [1.8 * inch, 0.9 * inch, 1.2 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch]))
    else:
        rows = [["Model", "Status", "Acc", "Prec", "Rec", "F1", "AUC"]]
        for m in models:
            rows.append([m.get("model_name", ""), m.get("status", ""), str(m.get("accuracy", "—")), str(m.get("precision", "—")), str(m.get("recall", "—")), str(m.get("f1_score", "—")), str(m.get("roc_auc", "—"))])
        elems.append(_tbl(rows, [1.7 * inch, 1.1 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.9 * inch]))
    doc.build(elems)
    return path
