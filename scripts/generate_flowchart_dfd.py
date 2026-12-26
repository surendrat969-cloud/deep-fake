"""Generate clean Flowchart & Data Flow Diagram (DFD Level 0/1) for Slide 6."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "fig5_flowchart_dfd.png"
OUT.parent.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, color, title, sub="", text_color="white"):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=color, edgecolor="#1e293b", linewidth=1.0,
    )
    ax.add_patch(rect)
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", color=text_color, fontsize=7.6, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", color="#e2e8f0" if text_color == "white" else "#334155", fontsize=6.0)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", color=text_color, fontsize=7.4, fontweight="bold")


def arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.2))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="center", fontsize=5.6, color="#334155")


def main() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=220)
    fig.patch.set_facecolor("white")

    # Left: Processing Flowchart
    ax1.set_xlim(0, 5.2)
    ax1.set_ylim(0, 5.6)
    ax1.axis("off")
    ax1.text(2.6, 5.3, "A. Detection & XAI Flowchart", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")

    draw_box(ax1, 1.1, 4.45, 3.0, 0.58, "#1e3a8a", "1. Upload Media + JWT Auth", "JPG/PNG/WEBP or MP4/MOV/AVI")
    draw_box(ax1, 1.1, 3.55, 3.0, 0.58, "#312e81", "2. Magic-Byte & Size Validation", "SHA-256 + UUID Storage")
    draw_box(ax1, 1.1, 2.65, 3.0, 0.58, "#4c1d95", "3. OpenCV Preprocess & EXIF", "Faces / Sampled Frames / ELA")
    draw_box(ax1, 1.1, 1.75, 3.0, 0.58, "#0f766e", "4. PyTorch / ViT Inference", "Weights Check → Probabilities")
    draw_box(ax1, 0.2, 0.72, 2.25, 0.65, "#0369a1", "5a. XAI Visualizations", "Attention / Grad-CAM / SHAP")
    draw_box(ax1, 2.75, 0.72, 2.25, 0.65, "#c2410c", "5b. Report & Assistant", "ReportLab PDF + DB Q&A")
    draw_box(ax1, 1.1, 0.05, 3.0, 0.42, "#334155", "Persist to SQLAlchemy DB + Audit Log")

    arrow(ax1, 2.6, 4.45, 2.6, 4.15)
    arrow(ax1, 2.6, 3.55, 2.6, 3.25)
    arrow(ax1, 2.6, 2.65, 2.6, 2.35)
    arrow(ax1, 2.0, 1.75, 1.32, 1.39)
    arrow(ax1, 3.2, 1.75, 3.87, 1.39)
    arrow(ax1, 1.32, 0.72, 2.0, 0.49)
    arrow(ax1, 3.87, 0.72, 3.2, 0.49)

    # Right: DFD Level 1
    ax2.set_xlim(0, 5.6)
    ax2.set_ylim(0, 5.6)
    ax2.axis("off")
    ax2.text(2.8, 5.3, "B. Level-1 Data Flow Diagram (DFD)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")

    draw_box(ax2, 0.2, 3.7, 1.45, 0.85, "#e2e8f0", "User / Admin", "Browser Client", text_color="#0f172a")
    draw_box(ax2, 2.15, 3.7, 1.55, 0.85, "#1e3a8a", "P1: Auth & API", "FastAPI + RBAC")
    draw_box(ax2, 4.05, 3.7, 1.35, 0.85, "#0f766e", "P2: Forensics", "EXIF + ELA + CV")
    draw_box(ax2, 2.15, 2.05, 1.55, 0.85, "#4c1d95", "P3: ML & XAI", "ViT / CNN / SHAP")
    draw_box(ax2, 4.05, 2.05, 1.35, 0.85, "#c2410c", "P4: Video Job", "Celery / BG Task")
    draw_box(ax2, 0.2, 0.55, 2.35, 0.85, "#334155", "D1: SQL Database", "13 Tables (PG / SQLite)")
    draw_box(ax2, 3.05, 0.55, 2.35, 0.85, "#0369a1", "D2: File Storage", "Media, Heatmaps, PDFs")

    arrow(ax2, 1.67, 4.15, 2.13, 4.15)
    ax2.text(1.90, 4.42, "JWT", ha="center", va="center", fontsize=5.8, color="#334155")
    arrow(ax2, 3.72, 4.15, 4.03, 4.15)
    ax2.text(3.875, 4.42, "Img", ha="center", va="center", fontsize=5.8, color="#334155")
    arrow(ax2, 2.92, 3.70, 2.92, 2.92, "Input")
    arrow(ax2, 3.55, 3.70, 4.55, 2.92, "Video")
    arrow(ax2, 2.15, 2.40, 1.35, 1.42, "Results")
    arrow(ax2, 3.70, 2.35, 4.15, 1.42, "Maps")
    arrow(ax2, 2.40, 3.70, 1.05, 1.42, "Logs")
    arrow(ax2, 4.72, 2.05, 4.72, 1.42, "Frames")

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT, dpi=220, facecolor="white")
    plt.close(fig)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
