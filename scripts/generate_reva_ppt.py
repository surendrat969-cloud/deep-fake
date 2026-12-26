"""Populate the official REVA University Major Project Phase-1 SEE PPTX template.

Preserves all original backgrounds, NAAC A+ and REVA University logos, colors, and slide badges,
and embeds real project architecture, Flowchart/DFD, UI screenshots, XAI Attention Rollout,
SHAP attribution, and model comparison visuals.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = Path(
    r"C:\Users\T.Surendra\.gemini\antigravity\brain\97bd43a3-acdd-4606-8722-7c73099373e1\.user_uploaded\media_1798238722178_2f48dc1f.pptx"
)
OUTPUT_PATH = REPO_ROOT / "docs" / "Explainable_Deepfake_Detection_System_REVA_PPT.pptx"

FIG_DIR = REPO_ROOT / "docs" / "figures"
UPLOAD_DIR = Path(
    r"C:\Users\T.Surendra\.gemini\antigravity\brain\97bd43a3-acdd-4606-8722-7c73099373e1\.user_uploaded"
)

DARK = RGBColor(0x18, 0x18, 0x28)
MUTED = RGBColor(0x3F, 0x3F, 0x52)
ORANGE = RGBColor(0xD9, 0x5B, 0x16)


def set_bullets(
    shape,
    items: list[tuple[str, str]],
    *,
    font_size: float = 16.5,
    space_after: float = 10,
    left: float | None = None,
    top: float | None = None,
    width: float | None = None,
    height: float | None = None,
):
    if left is not None:
        shape.left = Inches(left)
    if top is not None:
        shape.top = Inches(top)
    if width is not None:
        shape.width = Inches(width)
    if height is not None:
        shape.height = Inches(height)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.clear()

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18

        r_dot = p.add_run()
        r_dot.text = "▪  "
        r_dot.font.size = Pt(font_size - 1)
        r_dot.font.bold = True
        r_dot.font.color.rgb = ORANGE

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = DARK

        r_body = p.add_run()
        r_body.text = body
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = MUTED


def add_caption(slide, text: str, left: float, top: float, width: float):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.32))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.size = Pt(10.5)
    r.font.italic = True
    r.font.color.rgb = MUTED


def add_pic_fit(slide, path: Path, left: float, top: float, max_w: float, max_h: float):
    """Insert image scaled proportionally inside (max_w, max_h) box."""
    if not path.is_file():
        return
    from PIL import Image

    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def get_body_shape(slide):
    """Return the main body placeholder textbox (Text 2 at top ~1.67 in)."""
    candidates = [sh for sh in slide.shapes if sh.has_text_frame and sh.top.inches > 1.2 and sh.height.inches > 2.0]
    return candidates[0] if candidates else None


def main() -> None:
    prs = Presentation(str(TEMPLATE_PATH))

    # --- SLIDE 1: COVER PAGE ---
    s1 = prs.slides[0]
    for sh in s1.shapes:
        if sh.has_table:
            tbl = sh.table
            values = [
                "Explainable Deepfake Detection System\n(Image, Video, Grad-CAM, SHAP & Attention Rollout)",
                "T. Surendra  |  B.Tech CSE (AI & ML)",
                "[Supervisor / Guide Name]",
                "[Your SRN]",
                "December 2026",
            ]
            for r_idx, val in enumerate(values):
                cell = tbl.cell(r_idx, 1)
                cell.text = ""
                p = cell.text_frame.paragraphs[0]
                r = p.add_run()
                r.text = val
                r.font.size = Pt(15 if r_idx == 0 else 14)
                r.font.bold = r_idx == 0
                r.font.color.rgb = DARK

    # --- SLIDE 2: INTRODUCTION ---
    s2 = prs.slides[1]
    set_bullets(
        get_body_shape(s2),
        [
            ("Rising Deepfake Threat:", "Generative AI creates realistic forged images and videos, increasing fraud, impersonation, and misinformation risks."),
            ("Black-Box Limitation:", "Most detectors output only a single Real/Fake probability without explaining which regions triggered the decision."),
            ("Our Solution:", "A full-stack Explainable Deepfake Detection platform combining deep learning inference with visual & textual explanations."),
            ("Explainable AI (XAI):", "Integrates ViT Attention Rollout, Grad-CAM hooks (CNN), and SHAP Partition region attributions."),
            ("End-to-End Platform:", "Includes 20 React pages, FastAPI REST APIs, EXIF/ELA forensics, video frame analysis, RBAC dashboards, and PDF reports."),
        ],
        font_size=18.5,
        space_after=14,
        left=0.75, top=1.55, width=11.8, height=4.8,
    )

    # --- SLIDE 3: LITERATURE GAPS AND REQUIREMENTS ---
    s3 = prs.slides[2]
    set_bullets(
        get_body_shape(s3),
        [
            ("Key Literature Reviewed:", "FaceForensics++ [1], DFDC [2], Celeb-DF [3], EfficientNet [4], Vision Transformer [6], Grad-CAM [9], SHAP [10], and Attention Rollout [11]."),
            ("Limitations Identified:", "Research models lack web integration, hide model uncertainty, omit metadata/forensic context, or show no visual explanations."),
            ("Gap Addressed:", "Unifies real ViT/CNN inference, multi-method XAI, zero-fabrication status reporting, and auditable PDF forensic reports in one web app."),
            ("Functional Requirements:", "Auth/RBAC, JPG/PNG/WEBP & MP4/MOV/AVI validation, EXIF/ELA forensics, XAI viewer, model comparison, video frame jobs, history & PDF export."),
            ("Non-Functional Requirements:", "Argon2 + JWT security, owner isolation, rate limiting, responsive dark UI, sub-200 ms CPU inference, honest uncertainty caveats."),
        ],
        font_size=16.5,
        space_after=12,
        left=0.75, top=1.50, width=11.8, height=4.9,
    )

    # --- SLIDE 4: PROBLEM AND OBJECTIVES ---
    s4 = prs.slides[3]
    set_bullets(
        get_body_shape(s4),
        [
            ("Problem Statement:", "Build a secure, transparent web system that detects manipulated images and videos while visually explaining model decisions without fabricating evidence or certainty."),
            ("Objective 1 (Detection):", "Integrate real pretrained Vision Transformers (Apache-2.0) and trainable CNN/EfficientNet-B0/ViT pipelines with honest checkpoint checks."),
            ("Objective 2 (Explainability):", "Provide interactive Grad-CAM, Attention Rollout, and SHAP explanations with opacity/wipe sliders and composite PNG export."),
            ("Objective 3 (Forensics & Video):", "Extract EXIF metadata, Error Level Analysis (ELA) heatmaps, face regions, and OpenCV sampled video frames asynchronously."),
            ("Objective 4 (Security & Reports):", "Enforce JWT + Argon2 RBAC, cross-user isolation, privacy deletion controls, live DB dashboards, and ReportLab A4 PDF reports."),
        ],
        font_size=16.5,
        space_after=12,
        left=0.75, top=1.50, width=11.8, height=4.9,
    )

    # --- SLIDE 5: SYSTEM DESIGN ---
    s5 = prs.slides[4]
    set_bullets(
        get_body_shape(s5),
        [
            ("5-Layer Modular Design:", "Clean separation of Presentation, API & Security, ML/OpenCV, Async Queue, and DB/Reports."),
            ("Frontend (React 19 + TS):", "Vite, Tailwind CSS, Axios JWT interceptor, Recharts analytics, 20 responsive pages."),
            ("Backend (FastAPI + ORM):", "SQLAlchemy 2.0 (13 tables), PostgreSQL (SQLite dev fallback), Argon2, PyJWT, SlowAPI."),
            ("AI / XAI & Media:", "PyTorch 2.16, HuggingFace ViT (×2 offline), timm, OpenCV 5.1, SHAP 0.54, ReportLab PDF."),
            ("Async & Deploy:", "Celery + Redis (BackgroundTasks fallback), Docker Compose, CI workflow, Vercel + HF Spaces."),
        ],
        font_size=14.0,
        space_after=9,
        left=0.62, top=1.48, width=5.15, height=4.8,
    )
    add_pic_fit(s5, FIG_DIR / "fig1_architecture.png", 5.90, 1.55, 6.85, 4.10)
    add_caption(s5, "Fig. 1. Five-layer system architecture of the Explainable Deepfake Detection System.", 5.90, 5.75, 6.85)

    # --- SLIDE 6: DETAILED DESIGN ---
    s6 = prs.slides[5]
    body6 = get_body_shape(s6)
    set_bullets(
        body6,
        [
            ("Flowchart & DFD Consistency:", "Every upload passes Auth → Magic-Byte Validation → EXIF/ELA/OpenCV → ML Weights Check → XAI/PDF → 13-table SQLAlchemy DB + Audit Log."),
        ],
        font_size=13.5,
        space_after=4,
        left=0.65, top=1.22, width=12.0, height=0.72,
    )
    add_pic_fit(s6, FIG_DIR / "fig5_flowchart_dfd.png", 0.55, 1.98, 12.2, 4.55)
    add_caption(s6, "Fig. 2. (A) Detection & XAI Processing Flowchart and (B) Level-1 Data Flow Diagram (DFD).", 0.55, 6.55, 12.2)

    # --- SLIDE 7: IMPLEMENTATION PROGRESS ---
    s7 = prs.slides[6]
    set_bullets(
        get_body_shape(s7),
        [
            ("~30% (Core Foundation):", "Monorepo, FastAPI health APIs, 13-table SQLAlchemy schema, Argon2 + JWT RBAC auth."),
            ("~55% (ML & XAI Engine):", "2 offline Apache-2.0 ViT detectors, Attention Rollout, Grad-CAM, SHAP, EXIF & ELA forensics."),
            ("~70% (Frontend + API Integration):", "All 20 React/TS pages connected live, history filters, PDF reports, AI explanation assistant."),
            ("Current Status (All Code Complete):", "Full-stack app live, 12/12 Pytest passing, pushed to GitHub (`main` @ 41cbcc3)."),
        ],
        font_size=14.2,
        space_after=10,
        left=0.60, top=1.50, width=5.65, height=4.7,
    )
    add_pic_fit(s7, UPLOAD_DIR / "media_1798238132671_86996d18.jpg", 6.40, 1.60, 6.35, 3.85)
    add_caption(s7, "Live Screenshot: Explainable AI dashboard showing Side-by-Side Original vs. Attention Overlay.", 6.40, 5.55, 6.35)

    # --- SLIDE 8: TESTING AND BUG FIXES ---
    s8 = prs.slides[7]
    set_bullets(
        get_body_shape(s8),
        [
            ("Backend Functional & Security Tests:", "Pytest 9.1.1 — 12 / 12 passed (16.81 s): auth lifecycle, duplicate email 409, reset token reuse 400, spoofed PNG 400, cross-user isolation 403/404, Grad-CAM PNG, AVI frames, PDF %PDF header, admin RBAC, privacy delete-all."),
            ("Frontend Verification:", "tsc --noEmit (0 errors), Vitest (1 / 1 passed), Vite 6.4.6 production build succeeded (2,116 modules transformed)."),
            ("Bug Fix 1 — Untrained Default Model:", "Root cause: custom EfficientNet-B0 had no bundled weights. Fix: integrated 2 offline Apache-2.0 ViT detectors while keeping un-trained models honestly marked."),
            ("Bug Fix 2 — Test Email Validation 422:", "Root cause: pydantic email-validator rejected reserved `.test` domain. Fix: switched test fixture to `@example.com`."),
            ("Bug Fix 3 — Warning-Style UI Banners:", "Root cause: amber disclaimer boxes and PNG EXIF tags looked like errors. Fix: switched to indigo/cyan info panels & accurate `Basic Header Only` badge."),
        ],
        font_size=14.5,
        space_after=10,
        left=0.72, top=1.45, width=11.9, height=5.0,
    )

    # --- SLIDE 9: RESULTS / DEMO ---
    s9 = prs.slides[8]
    body9 = get_body_shape(s9)
    set_bullets(
        body9,
        [
            ("Live Results:", "dima806 ViT ran in 179–180 ms/image (CPU): Sample A = AUTHENTIC (96.6%), Sample B = MANIPULATED (93.7%). All XAI/EXIF/ELA/PDF modules verified."),
            ("Key Limitation:", "Pretrained detectors disagreed on outdoor occluded Sample A — proving why multi-model comparison & human review matter."),
        ],
        font_size=12.8,
        space_after=4,
        left=0.60, top=1.18, width=12.1, height=1.05,
    )
    add_pic_fit(s9, FIG_DIR / "fig2_attention_rollout.png", 0.48, 2.30, 5.25, 3.65)
    add_caption(s9, "ViT Attention Rollout (Original | Heatmap | Overlay)", 0.48, 6.02, 5.25)

    add_pic_fit(s9, FIG_DIR / "fig3_model_comparison.png", 5.88, 2.25, 3.45, 2.15)
    add_caption(s9, "Model Probability Comparison", 5.88, 4.43, 3.45)

    add_pic_fit(s9, FIG_DIR / "fig4_shap_attribution.png", 9.42, 2.25, 3.45, 2.15)
    add_caption(s9, "SHAP Region Attribution (Sample B)", 9.42, 4.43, 3.45)

    add_pic_fit(s9, UPLOAD_DIR / "media_1798238102429_1536ca90.jpg", 6.05, 4.78, 6.65, 1.50)
    add_caption(s9, "Live App Forensics, Face Box & EXIF Inspection (/results/6)", 6.05, 6.32, 6.65)

    # --- SLIDE 10: PHASE-1 STATUS AND PHASE-2 PLAN ---
    s10 = prs.slides[9]
    set_bullets(
        get_body_shape(s10),
        [
            ("Completed (Full-Stack App + Add-Ons):", "20 React pages, FastAPI + 13 DB tables, 2 offline ViT detectors, Attention Rollout, Grad-CAM, SHAP, EXIF/ELA forensics, AI assistant, PDF reports, privacy controls, Docker & CI."),
            ("Publication Status:", "IEEE two-column paper draft generated with 4 real output figures (`docs/Explainable_Deepfake_Detection_System_IEEE_Paper.docx`)."),
            ("Pending (Phase-2 / Academic Eval):", "Train custom CNN, EfficientNet-B0 & ViT on licensed FaceForensics++/DFDC/Celeb-DF datasets; measure Accuracy, F1, ROC-AUC & confusion matrices."),
            ("Deployment & Timeline:", "Week 1–2: dataset prep & CUDA GPU training; Week 3: benchmark comparison & paper finalization; Week 4: cloud deploy (Vercel + HF Spaces + Neon Postgres + SMTP)."),
            ("Risks & Mitigation:", "Dataset access delay → Apache-2.0 ViT already works; Domain shift → multi-model comparison + explicit uncertainty disclaimers."),
        ],
        font_size=15.0,
        space_after=10,
        left=0.72, top=1.45, width=11.9, height=5.0,
    )

    # --- SLIDE 11: CONCLUSION ---
    s11 = prs.slides[10]
    set_bullets(
        get_body_shape(s11),
        [
            ("Achieved in Phase-1:", "Delivered a complete, working, secure, and tested Explainable Deepfake Detection System with real ViT inference, multi-method XAI, forensics, dashboards, and PDF exports."),
            ("Key Learnings:", "Combining deep learning with Grad-CAM/Attention/SHAP, EXIF/ELA context, honest error reporting, and strong web security (Argon2/JWT/RBAC) builds trustworthy AI systems."),
            ("Next Steps in Phase-2:", "Train & benchmark custom EfficientNet-B0, CNN, and ViT checkpoints on FaceForensics++/DFDC using RTX 2050 CUDA, finalize IEEE paper submission, and deploy live on cloud."),
        ],
        font_size=17.5,
        space_after=16,
        left=0.75, top=1.65, width=11.8, height=4.6,
    )

    # --- SLIDE 12: THANK YOU ---
    s12 = prs.slides[11]
    for sh in s12.shapes:
        if sh.has_text_frame and "Contact:" in sh.text_frame.text:
            sh.width = Inches(12.2)
            sh.height = Inches(0.85)
            sh.top = Inches(5.05)
            sh.left = Inches(0.55)
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = (
                "GitHub: github.com/surendrat969-cloud/Explainable-Deepfake-Detection-System\n"
                "Email: surendrat969@gmail.com  •  REVA University, Bengaluru"
            )
            r.font.size = Pt(16)
            r.font.color.rgb = DARK

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PATH))
    print("Saved filled REVA PPTX:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
