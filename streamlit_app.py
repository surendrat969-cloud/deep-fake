"""DeepTrust XAI — Streamlit Community Cloud Edition (Free, 24/7, Single-Model RAM-Safe).

Reuses the real PyTorch/HuggingFace inference, ViT attention rollout, EXIF/ELA forensics,
pure NumPy/SciPy audio spectrograms, OpenCV video frame analysis, C2PA provenance scanner,
and ReportLab PDF generator from this repository.

Your full React + FastAPI Phases 1–25 application remains untouched in frontend/ & backend/.
"""

from __future__ import annotations

import gc
import io
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image, ImageEnhance
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# Wire repository root and backend/ into sys.path to reuse real services directly
REPO_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "hf_cache"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

from app.services.audio_processor import decode_audio_file, extract_audio_features_and_plots
from app.services.forensics import compute_image_forensics, extract_exif_metadata
from app.services.media import extract_sampled_frames, inspect_video_file
from app.services.provenance import verify_media_provenance

IMAGE_REPO = "dima806/deepfake_vs_real_image_detection"
IMAGE_LOCAL_DIR = REPO_ROOT / "ml" / "weights" / "hf_vit_dima806"

AUDIO_REPO = "Bisher/wav2vec2_ASV_deepfake_audio_detection"
AUDIO_LOCAL_DIR = REPO_ROOT / "ml" / "weights" / "hf_wav2vec2_asvspoof"

EXPLANATION_CAVEAT = (
    "Highlighted regions represent model attention or local feature contribution toward the "
    "model's prediction. They are NOT independently verified forensic proof of manipulation."
)

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DeepTrust XAI — Explainable Deepfake Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #060a16 0%, #0b1224 100%); }
      .hero-title {
        font-size: 2.1rem; font-weight: 800; margin-bottom: 0.2rem;
        background: linear-gradient(90deg, #60a5fa, #818cf8, #c084fc);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      }
      .verdict-real {
        padding: 1rem 1.25rem; border-radius: 14px;
        border: 1px solid rgba(16,185,129,0.4); background: rgba(16,185,129,0.12);
        color: #6ee7b7; font-weight: 700; font-size: 1.15rem;
      }
      .verdict-fake {
        padding: 1rem 1.25rem; border-radius: 14px;
        border: 1px solid rgba(244,63,94,0.45); background: rgba(244,63,94,0.12);
        color: #fda4af; font-weight: 700; font-size: 1.15rem;
      }
      .caveat-box {
        padding: 0.85rem 1rem; border-radius: 12px; font-size: 0.88rem;
        border: 1px solid rgba(245,158,11,0.35); background: rgba(245,158,11,0.08);
        color: #fde68a;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Single-Active-Model RAM-Safe Loader (keeps peak memory well under 2.7 GB)
# ---------------------------------------------------------------------------
def _infer_indices(id2label: dict[Any, str], is_audio: bool = False) -> tuple[int, int]:
    real_idx, fake_idx = None, None
    for raw_k, raw_v in id2label.items():
        k = int(raw_k)
        lbl = str(raw_v).lower()
        if any(t in lbl for t in ("fake", "deepfake", "spoof", "synth", "clone", "manip", "ai")):
            fake_idx = k
        elif any(t in lbl for t in ("real", "realism", "bonafide", "authentic", "human", "genuine")):
            real_idx = k
    if real_idx is None or fake_idx is None:
        return (1, 0) if is_audio else (0, 1)
    return real_idx, fake_idx


def _release_other_modality(keep: str) -> None:
    """Keep only ONE Transformer model loaded in memory at a time."""
    if st.session_state.get("_loaded_kind") != keep:
        for k in ("_active_bundle",):
            st.session_state.pop(k, None)
        gc.collect()
        st.session_state["_loaded_kind"] = keep


def get_image_model():
    _release_other_modality("image")
    if "_active_bundle" in st.session_state:
        return st.session_state["_active_bundle"]

    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    src = str(IMAGE_LOCAL_DIR) if (IMAGE_LOCAL_DIR / "config.json").is_file() else IMAGE_REPO
    local_only = (IMAGE_LOCAL_DIR / "config.json").is_file()
    processor = AutoImageProcessor.from_pretrained(src, local_files_only=local_only)
    model = AutoModelForImageClassification.from_pretrained(
        src, attn_implementation="eager", local_files_only=local_only
    )
    model.eval()
    real_idx, fake_idx = _infer_indices(model.config.id2label, is_audio=False)
    bundle = (processor, model, real_idx, fake_idx, src)
    st.session_state["_active_bundle"] = bundle
    return bundle


def get_audio_model():
    _release_other_modality("audio")
    if "_active_bundle" in st.session_state:
        return st.session_state["_active_bundle"]

    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    src = str(AUDIO_LOCAL_DIR) if (AUDIO_LOCAL_DIR / "config.json").is_file() else AUDIO_REPO
    local_only = (AUDIO_LOCAL_DIR / "config.json").is_file()
    fe = AutoFeatureExtractor.from_pretrained(src, local_files_only=local_only)
    model = AutoModelForAudioClassification.from_pretrained(src, local_files_only=local_only)
    model.eval()
    real_idx, fake_idx = _infer_indices(model.config.id2label, is_audio=True)
    sr = int(getattr(fe, "sampling_rate", 16000))
    bundle = (fe, model, real_idx, fake_idx, sr, src)
    st.session_state["_active_bundle"] = bundle
    return bundle


def predict_image_rgb(rgb: np.ndarray, with_heatmap: bool = True) -> dict[str, Any]:
    import torch

    processor, model, real_idx, fake_idx, _ = get_image_model()
    inputs = processor(images=rgb, return_tensors="pt")
    pixel_values = inputs["pixel_values"]

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(pixel_values=pixel_values).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    p_fake = float(probs[fake_idx])
    p_real = float(probs[real_idx])
    label = "fake" if p_fake >= p_real else "real"
    verdict = "POTENTIALLY MANIPULATED IMAGE" if label == "fake" else "AUTHENTIC IMAGE"
    conf = round(max(p_fake, p_real), 4)

    heat_rgb = None
    overlay_rgb = None
    if with_heatmap:
        try:
            from ml.explainability.hf_explainer import generate_hf_vit_attention_map

            heat_rgb, overlay_rgb = generate_hf_vit_attention_map(model, pixel_values, rgb)
        except Exception:
            heat_rgb, overlay_rgb = None, None

    return {
        "label": label,
        "verdict": verdict,
        "confidence": conf,
        "real_prob": round(p_real, 4),
        "fake_prob": round(p_fake, 4),
        "latency_ms": latency_ms,
        "heat_rgb": heat_rgb,
        "overlay_rgb": overlay_rgb,
    }


def predict_audio_path(audio_path: Path, window_seconds: float = 3.5, max_windows: int = 5) -> dict[str, Any]:
    import torch

    fe, model, real_idx, fake_idx, sr, _ = get_audio_model()
    decoded = decode_audio_file(audio_path, target_sr=sr)
    wave = decoded.waveform
    win_len = int(window_seconds * sr)

    if wave.size <= win_len:
        windows = [(0.0, decoded.duration_seconds, wave)]
    else:
        step = max((wave.size - win_len) // max(max_windows - 1, 1), max(int(0.5 * sr), 1))
        starts = list(range(0, wave.size - win_len + 1, step))[:max_windows]
        if starts[-1] < wave.size - win_len:
            starts[-1] = wave.size - win_len
        windows = [(round(s / sr, 2), round((s + win_len) / sr, 2), wave[s : s + win_len]) for s in starts]

    t0 = time.perf_counter()
    segments: list[dict[str, Any]] = []
    with torch.no_grad():
        for i, (st_s, en_s, chunk) in enumerate(windows):
            inputs = fe(chunk, sampling_rate=sr, return_tensors="pt", padding=True)
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            pf, pr = float(probs[fake_idx]), float(probs[real_idx])
            segments.append(
                {
                    "Window": f"#{i + 1} ({st_s:.1f}s–{en_s:.1f}s)",
                    "Fake Prob": round(pf, 4),
                    "Real Prob": round(pr, 4),
                    "Verdict": "Fake/Spoof" if pf >= pr else "Real/Bonafide",
                }
            )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    avg_fake = float(np.mean([s["Fake Prob"] for s in segments]))
    avg_real = 1.0 - avg_fake
    label = "fake" if avg_fake >= avg_real else "real"
    verdict = "POTENTIALLY AI-GENERATED / MANIPULATED AUDIO" if label == "fake" else "AUTHENTIC AUDIO (BONAFIDE)"
    return {
        "label": label,
        "verdict": verdict,
        "confidence": round(max(avg_fake, avg_real), 4),
        "fake_prob": round(avg_fake, 4),
        "real_prob": round(avg_real, 4),
        "latency_ms": elapsed_ms,
        "segments": segments,
        "duration": round(decoded.duration_seconds, 2),
        "sample_rate": decoded.original_sample_rate,
    }


def build_image_pdf_bytes(
    filename: str,
    res: dict[str, Any],
    exif: dict[str, Any],
    forensics: dict[str, Any],
    orig_rgb: np.ndarray,
    overlay_rgb: np.ndarray | None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="DeepTrust XAI Forensic Report")
    styles = getSampleStyleSheet()
    story: list[Any] = [
        Paragraph("Explainable Deepfake Detection System — Forensic Report", styles["Title"]),
        Spacer(1, 0.15 * inch),
        Paragraph(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", styles["Normal"]),
        Paragraph(f"File: {filename}", styles["Normal"]),
        Spacer(1, 0.18 * inch),
    ]

    summary_table = Table(
        [
            ["Field", "Value"],
            ["Model", "vit_deepfake_dima806 (Apache-2.0)"],
            ["Verdict", res["verdict"]],
            ["Confidence", f"{res['confidence'] * 100:.2f}%"],
            ["P(Real) / P(Fake)", f"{res['real_prob'] * 100:.2f}% / {res['fake_prob'] * 100:.2f}%"],
            ["Inference Time", f"{res['latency_ms']} ms (CPU)"],
            ["Faces Detected", str(forensics.get("faces_detected", 0))],
            ["EXIF Status", str(exif.get("status", "unavailable"))],
            ["Sharpness (Laplacian Var)", str(forensics.get("sharpness_laplacian_var", "N/A"))],
            ["ELA Std", str(forensics.get("ela", {}).get("ela_std", "N/A"))],
        ],
        colWidths=[2.3 * inch, 3.8 * inch],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([summary_table, Spacer(1, 0.2 * inch)])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        p_orig = tmp_path / "orig.png"
        Image.fromarray(orig_rgb).save(p_orig)
        row_imgs = [RLImage(str(p_orig), width=2.7 * inch, height=2.7 * inch)]
        if overlay_rgb is not None:
            p_ov = tmp_path / "overlay.png"
            Image.fromarray(overlay_rgb).save(p_ov)
            row_imgs.append(RLImage(str(p_ov), width=2.7 * inch, height=2.7 * inch))
        img_tbl = Table([row_imgs])
        story.extend([Paragraph("Original vs. Attention Explanation", styles["Heading2"]), img_tbl])
        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph(f"<b>Observations:</b> {' '.join(forensics.get('observations', []))}", styles["Normal"]))
        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph(f"<b>Limitations:</b> {EXPLANATION_CAVEAT}", styles["Italic"]))
        doc.build(story)

    return buf.getvalue()


def _rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, format="PNG")
    return b.getvalue()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ DeepTrust XAI")
    st.caption("Explainable Deepfake Detection System")
    st.divider()
    st.markdown(
        "**Active Cloud Stack**\n"
        "- Image ViT: `dima806/deepfake_vs_real_image_detection`\n"
        "- Audio Wav2Vec2: `Bisher/wav2vec2_ASV_deepfake_audio_detection`\n"
        "- Video: OpenCV sampled frames\n"
        "- Forensics: EXIF, ELA, Face Check\n"
        "- Provenance: C2PA / XMP scanner\n"
        "- Reports: ReportLab PDF\n"
    )
    st.divider()
    st.info(
        "RAM-safe mode: only one Transformer model stays in memory at a time "
        "to run reliably on free Streamlit Community Cloud (2.7 GB RAM)."
    )

# ---------------------------------------------------------------------------
# Header & Tabs
# ---------------------------------------------------------------------------
st.markdown('<div class="hero-title">Detect Deepfakes. Understand the Truth.</div>', unsafe_allow_html=True)
st.caption(
    "Real PyTorch inference, Explainable AI attention maps, image forensics, audio spoof detection, "
    "video frame analysis, C2PA provenance verification, and PDF forensic reports."
)

tab_img, tab_vid, tab_aud, tab_prov, tab_rob, tab_about = st.tabs(
    [
        "🖼️ Image & XAI",
        "🎬 Video Frames",
        "🎙️ Audio Detection",
        "📜 Provenance (C2PA)",
        "🧪 Robustness",
        "ℹ️ About",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Image Deepfake Detection + XAI + Forensics + EXIF + PDF
# ---------------------------------------------------------------------------
with tab_img:
    col_up, col_opt = st.columns([2, 1])
    with col_up:
        img_file = st.file_uploader(
            "Upload an image (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="img_uploader",
        )
    with col_opt:
        show_heatmap = st.checkbox("Generate ViT Attention Heatmap", value=True)
        overlay_alpha = st.slider("Heatmap Overlay Opacity", 0.0, 1.0, 0.55, 0.05)

    if img_file is not None:
        raw_bytes = img_file.getvalue()
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)

        if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
            with st.spinner("Running real ViT inference, attention rollout, EXIF & ELA forensics..."):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_dir = Path(tmp)
                    ext = Path(img_file.name).suffix.lower() or ".png"
                    in_path = tmp_dir / f"upload{ext}"
                    in_path.write_bytes(raw_bytes)
                    pred = predict_image_rgb(rgb, with_heatmap=show_heatmap)
                    exif = extract_exif_metadata(in_path, file_size_bytes=len(raw_bytes))
                    forensics = compute_image_forensics(in_path, tmp_dir)

                    ela_bytes = None
                    if forensics.get("ela", {}).get("ela_filename"):
                        p = tmp_dir / forensics["ela"]["ela_filename"]
                        if p.is_file():
                            ela_bytes = p.read_bytes()
                    face_bytes = None
                    if forensics.get("face_boxes_filename"):
                        p = tmp_dir / forensics["face_boxes_filename"]
                        if p.is_file():
                            face_bytes = p.read_bytes()

                    pdf_bytes = build_image_pdf_bytes(
                        img_file.name, pred, exif, forensics, rgb, pred.get("overlay_rgb")
                    )

            st.session_state["last_img"] = {
                "name": img_file.name,
                "rgb": rgb,
                "pred": pred,
                "exif": exif,
                "forensics": forensics,
                "ela_bytes": ela_bytes,
                "face_bytes": face_bytes,
                "pdf_bytes": pdf_bytes,
            }

        saved = st.session_state.get("last_img")
        if saved and saved["name"] == img_file.name:
            pred = saved["pred"]
            css_cls = "verdict-fake" if pred["label"] == "fake" else "verdict-real"
            st.markdown(f'<div class="{css_cls}">{pred["verdict"]}</div>', unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Confidence", f"{pred['confidence'] * 100:.2f}%")
            m2.metric("P(Real)", f"{pred['real_prob'] * 100:.2f}%")
            m3.metric("P(Fake)", f"{pred['fake_prob'] * 100:.2f}%")
            m4.metric("Latency", f"{pred['latency_ms']} ms")

            st.subheader("Original vs. Explainable AI Attention Overlay")
            c1, c2 = st.columns(2)
            c1.image(saved["rgb"], caption="Original Uploaded Image", use_container_width=True)
            if pred.get("heat_rgb") is not None:
                orig_f = saved["rgb"].astype(np.float32)
                heat_f = pred["heat_rgb"].astype(np.float32)
                blended = np.clip(orig_f * (1.0 - overlay_alpha) + heat_f * overlay_alpha, 0, 255).astype(np.uint8)
                c2.image(blended, caption=f"Attention Overlay (opacity={overlay_alpha:.2f})", use_container_width=True)
                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "⬇️ Download Attention Heatmap PNG",
                    data=_rgb_to_png_bytes(blended),
                    file_name=f"xai_overlay_{Path(saved['name']).stem}.png",
                    mime="image/png",
                    use_container_width=True,
                )
                dl2.download_button(
                    "📄 Download PDF Forensic Report",
                    data=saved["pdf_bytes"],
                    file_name=f"forensic_report_{Path(saved['name']).stem}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                c2.info("Enable 'Generate ViT Attention Heatmap' to inspect attention regions.")
                st.download_button(
                    "📄 Download PDF Forensic Report",
                    data=saved["pdf_bytes"],
                    file_name=f"forensic_report_{Path(saved['name']).stem}.pdf",
                    mime="application/pdf",
                )

            st.markdown(f'<div class="caveat-box">⚠️ {EXPLANATION_CAVEAT}</div>', unsafe_allow_html=True)

            st.subheader("Image Forensics & EXIF Metadata")
            fc1, fc2 = st.columns(2)
            if saved["ela_bytes"]:
                fc1.image(saved["ela_bytes"], caption="Error Level Analysis (JPEG Q90 diff)", use_container_width=True)
            if saved["face_bytes"]:
                fc2.image(saved["face_bytes"], caption=f"Detected Faces ({saved['forensics']['faces_detected']})", use_container_width=True)
            else:
                fc2.info("No frontal faces detected by Haar cascade; full image was evaluated.")

            with st.expander("View EXIF Metadata & Heuristic Observations", expanded=True):
                exif = saved["exif"]
                st.json(
                    {
                        "exif_status": exif.get("status"),
                        "format": exif.get("format"),
                        "dimensions": f"{exif.get('width')} x {exif.get('height')}",
                        "camera_make": exif.get("camera_make") or "Unavailable",
                        "camera_model": exif.get("camera_model") or "Unavailable",
                        "software_tool": exif.get("software") or "Unavailable",
                        "datetime_original": exif.get("datetime_original") or "Unavailable",
                        "editing_software_detected": exif.get("editing_software_detected"),
                    }
                )
                for obs in saved["forensics"].get("observations", []):
                    st.write(f"• {obs}")

# ---------------------------------------------------------------------------
# Tab 2: Video Frame Analysis
# ---------------------------------------------------------------------------
with tab_vid:
    vid_file = st.file_uploader("Upload a video (MP4, MOV, AVI)", type=["mp4", "mov", "avi"], key="vid_up")
    vc1, vc2 = st.columns(2)
    sample_sec = vc1.slider("Sample interval (seconds)", 0.5, 5.0, 1.5, 0.5)
    max_frames = vc2.slider("Max sampled frames", 2, 12, 6, 1)

    if vid_file is not None:
        st.video(vid_file)
        if st.button("🎬 Analyze Sampled Video Frames", type="primary", use_container_width=True):
            with st.spinner("Extracting frames with OpenCV & scoring each frame..."):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_dir = Path(tmp)
                    vpath = tmp_dir / f"video{Path(vid_file.name).suffix.lower() or '.mp4'}"
                    vpath.write_bytes(vid_file.getvalue())
                    meta = inspect_video_file(vpath)
                    frames_dir = tmp_dir / "frames"
                    extracted = extract_sampled_frames(
                        vpath, frames_dir, prefix="stf", sample_interval_seconds=sample_sec, max_frames=max_frames
                    )
                    rows = []
                    previews = []
                    for item in extracted:
                        fpath = frames_dir / item["frame_filename"]
                        ts_sec = float(item["timestamp_ms"]) / 1000.0
                        frgb = np.asarray(Image.open(fpath).convert("RGB"), dtype=np.uint8)
                        out = predict_image_rgb(frgb, with_heatmap=False)
                        rows.append(
                            {
                                "Time (s)": round(ts_sec, 2),
                                "Verdict": out["label"].upper(),
                                "Fake Prob": out["fake_prob"],
                                "Real Prob": out["real_prob"],
                            }
                        )
                        previews.append((frgb, f"{ts_sec:.1f}s — {out['label'].upper()} ({out['fake_prob']*100:.1f}% fake)"))

            if rows:
                avg_fake = float(np.mean([r["Fake Prob"] for r in rows]))
                suspicious = sum(1 for r in rows if r["Fake Prob"] >= 0.5)
                verdict = "POTENTIALLY MANIPULATED VIDEO (SAMPLED)" if avg_fake >= 0.5 else "AUTHENTIC VIDEO (SAMPLED FRAMES)"
                css_cls = "verdict-fake" if avg_fake >= 0.5 else "verdict-real"
                st.markdown(f'<div class="{css_cls}">{verdict}</div>', unsafe_allow_html=True)

                m1, m2, m3 = st.columns(3)
                m1.metric("Frames Analyzed", len(rows))
                m2.metric("Suspicious Frames", f"{suspicious}/{len(rows)}")
                m3.metric("Duration", f"{meta.duration_seconds:.1f} s")

                st.dataframe(rows, use_container_width=True)
                fig, ax = plt.subplots(figsize=(8, 2.8))
                fig.patch.set_facecolor("#0f172a")
                ax.set_facecolor("#0f172a")
                ax.plot([r["Time (s)"] for r in rows], [r["Fake Prob"] * 100 for r in rows], marker="o", color="#f43f5e", linewidth=2)
                ax.axhline(50, color="#64748b", linestyle="--", linewidth=1)
                ax.set_ylim(0, 100)
                ax.set_ylabel("Fake Probability (%)", color="#cbd5e1")
                ax.set_xlabel("Timestamp (s)", color="#cbd5e1")
                ax.tick_params(colors="#94a3b8")
                st.pyplot(fig)
                plt.close(fig)

                st.subheader("Sampled Frame Previews")
                pcols = st.columns(3)
                for idx, (im, cap) in enumerate(previews):
                    pcols[idx % 3].image(im, caption=cap, use_container_width=True)

                st.markdown(
                    '<div class="caveat-box">⚠️ Frame-level analysis evaluates sampled frames independently and does NOT replace a full temporal video deepfake detector.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.error("Could not extract frames from this video file.")

# ---------------------------------------------------------------------------
# Tab 3: Audio Deepfake Detection (Wav2Vec2 ASVspoof)
# ---------------------------------------------------------------------------
with tab_aud:
    aud_file = st.file_uploader("Upload an audio clip (WAV, MP3)", type=["wav", "mp3"], key="aud_up")
    if aud_file is not None:
        st.audio(aud_file)
        if st.button("🎙️ Analyze Audio", type="primary", use_container_width=True):
            with st.spinner("Extracting spectrogram & running Wav2Vec2 ASVspoof inference..."):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_dir = Path(tmp)
                    apath = tmp_dir / f"audio{Path(aud_file.name).suffix.lower() or '.wav'}"
                    apath.write_bytes(aud_file.getvalue())
                    _, feats, wf_name, sp_name = extract_audio_features_and_plots(apath, tmp_dir)
                    res = predict_audio_path(apath)
                    wf_bytes = (tmp_dir / wf_name).read_bytes()
                    sp_bytes = (tmp_dir / sp_name).read_bytes()

            css_cls = "verdict-fake" if res["label"] == "fake" else "verdict-real"
            st.markdown(f'<div class="{css_cls}">{res["verdict"]}</div>', unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Confidence", f"{res['confidence'] * 100:.2f}%")
            m2.metric("P(Real)", f"{res['real_prob'] * 100:.2f}%")
            m3.metric("P(Fake)", f"{res['fake_prob'] * 100:.2f}%")
            m4.metric("Duration", f"{res['duration']} s")

            ac1, ac2 = st.columns(2)
            ac1.image(wf_bytes, caption="Audio Waveform", use_container_width=True)
            ac2.image(sp_bytes, caption="Log-Mel Spectrogram", use_container_width=True)

            st.subheader("Sliding-Window Segment Results")
            st.dataframe(res["segments"], use_container_width=True)
            with st.expander("Measured Acoustic Features"):
                st.json(feats)

# ---------------------------------------------------------------------------
# Tab 4: Media Provenance Verification (C2PA / XMP)
# ---------------------------------------------------------------------------
with tab_prov:
    prov_file = st.file_uploader(
        "Upload any media file (Image, Video, or Audio) to check provenance",
        key="prov_up",
    )
    if prov_file is not None and st.button("📜 Verify Provenance", type="primary"):
        raw = prov_file.getvalue()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / prov_file.name
            p.write_bytes(raw)
            report = verify_media_provenance(raw, prov_file.name, p)
        st.metric("Credential Status", report["credential_status"].upper())
        st.write(report["summary"])
        st.code(f"SHA-256: {report['sha256_hash']}", language="text")
        st.markdown(f'<div class="caveat-box">ℹ️ {report["disclaimer"]}</div>', unsafe_allow_html=True)
        with st.expander("Raw Container Inspection Details"):
            st.json(report["details"])

# ---------------------------------------------------------------------------
# Tab 5: Image Robustness Testing
# ---------------------------------------------------------------------------
with tab_rob:
    rob_file = st.file_uploader(
        "Upload an image to stress-test prediction stability across perturbations",
        type=["jpg", "jpeg", "png", "webp"],
        key="rob_up",
    )
    if rob_file is not None and st.button("🧪 Run Robustness Suite (7 Perturbations)", type="primary"):
        pil_orig = Image.open(io.BytesIO(rob_file.getvalue())).convert("RGB")
        orig_rgb = np.asarray(pil_orig, dtype=np.uint8)
        w, h = pil_orig.size
        rng = np.random.default_rng(42)

        def _jpg(img: Image.Image, q: int) -> np.ndarray:
            b = io.BytesIO()
            img.save(b, format="JPEG", quality=q)
            return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"), dtype=np.uint8)

        variants = [
            ("Original", orig_rgb),
            ("JPEG Q60", _jpg(pil_orig, 60)),
            ("JPEG Q30", _jpg(pil_orig, 30)),
            ("Resize 50%", np.asarray(pil_orig.resize((max(w // 2, 32), max(h // 2, 32))).resize((w, h)), dtype=np.uint8)),
            ("Noise (σ=12)", np.clip(orig_rgb.astype(np.float32) + rng.normal(0, 12, orig_rgb.shape), 0, 255).astype(np.uint8)),
            ("Gaussian Blur", cv2.GaussianBlur(orig_rgb, (5, 5), 1.5)),
            ("Brightness +25%", np.asarray(ImageEnhance.Brightness(pil_orig).enhance(1.25), dtype=np.uint8)),
            ("Contrast −25%", np.asarray(ImageEnhance.Contrast(pil_orig).enhance(0.75), dtype=np.uint8)),
        ]
        results = []
        base_label = None
        flips = 0
        with st.spinner("Testing original + 7 controlled transformations..."):
            for name, arr in variants:
                out = predict_image_rgb(arr, with_heatmap=False)
                if base_label is None:
                    base_label = out["label"]
                flipped = (out["label"] != base_label) and name != "Original"
                if flipped:
                    flips += 1
                results.append(
                    {
                        "Transform": name,
                        "Verdict": out["label"].upper(),
                        "Fake Prob (%)": round(out["fake_prob"] * 100, 2),
                        "Flipped": "YES" if flipped else "No",
                    }
                )
        st.metric("Verdict Flip Rate", f"{(flips / 7) * 100:.1f}% ({flips}/7 flipped)")
        st.dataframe(results, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 6: About
# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("Explainable Deepfake Detection System")
    st.markdown(
        """
        This live cloud edition deploys the core real AI/ML & forensic pipelines on **Streamlit Community Cloud**
        (free, CPU-only PyTorch, single-model RAM-safe mode).

        **Key Principles**
        - **Honest Inference:** Real model probabilities only — never fabricated predictions or fake heatmaps.
        - **Explainability:** Vision Transformer attention rollout maps highlight regions driving model focus.
        - **Forensic Transparency:** Missing EXIF or C2PA credentials are never treated as proof of manipulation.
        - **Full-Stack Source:** The complete 25-phase **React + TypeScript + FastAPI + SQLAlchemy + JWT + Admin + Bulk**
          application lives in `frontend/` and `backend/` of this repository.
        """
    )
