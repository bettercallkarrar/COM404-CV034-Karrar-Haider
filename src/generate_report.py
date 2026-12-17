"""Generate the strict two-page A4 (11 pt) academic report dynamically from saved results."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    PROJECT_CODE,
    PROJECT_TITLE,
    REPORT_DIR,
    RESULTS_DIR,
    STUDENT_NAME_EN,
)

GITHUB_URL = "https://github.com/bettercallkarrar/COM404-CV034-Karrar-Haider"

NAVY = colors.HexColor("#163A5F")
TEAL = colors.HexColor("#0F6270")
AMBER = colors.HexColor("#B45309")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#475569")
ROW_ALT = colors.HexColor("#F1F5F9")
HIGHLIGHT_BG = colors.HexColor("#E6F4F6")
BORDER = colors.HexColor("#CBD5E1")


def _build_pipeline_diagram(width_pt: float, config: dict) -> Drawing:
    """Create a compact vector flow schematic of the dual LBP+SVM vs SmallCNN pipeline."""
    h = 54.0
    d = Drawing(width_pt, h)

    def box(x: float, y: float, w: float, bh: float, fill: colors.Color, line1: str, line2: str) -> None:
        d.add(Rect(x, y, w, bh, rx=4, ry=4, fillColor=fill, strokeColor=NAVY, strokeWidth=0.7))
        d.add(String(x + w / 2, y + bh - 11.5, line1, textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.5, fillColor=colors.white if fill in (NAVY, TEAL, AMBER) else NAVY))
        d.add(String(x + w / 2, y + 4.5, line2, textAnchor="middle", fontName="Helvetica", fontSize=6.8, fillColor=colors.white if fill in (NAVY, TEAL, AMBER) else SLATE))

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        d.add(Line(x1, y1, x2 - 4, y2, strokeColor=SLATE, strokeWidth=0.9))
        d.add(Polygon([x2 - 4, y2 + 2.5, x2, y2, x2 - 4, y2 - 2.5], fillColor=SLATE, strokeColor=SLATE))

    # Left: Input split
    box(0, 14, 92, 26, NAVY, "BreastMNIST 128x128", "546 Tr / 78 Val / 156 Te")

    # Branch top (Main LBP+SVM)
    arrow(92, 31, 114, 40)
    rows, cols = config["grid"]
    scales = "+".join(f"({p},{r})" for p, r in config["scales"])
    box(114, 29, 128, 23, TEAL, f"3-radius LBP riu2 ({rows}x{cols})", f"{scales} -> {config['feature_dim']}-D")
    arrow(242, 40.5, 262, 40.5)
    box(262, 29, 108, 23, TEAL, f"Balanced {config['kernel'].upper()} SVM", f"C={config['C']:g}, Platt calibration")

    # Branch bottom (SmallCNN)
    arrow(92, 23, 114, 13)
    box(114, 2, 128, 23, AMBER, "Train-Norm + Augment", "Flip, +/-10 deg, Jitter")
    arrow(242, 13.5, 262, 13.5)
    box(262, 2, 108, 23, AMBER, "Small CNN (4 Blocks)", "60,706 Params, Weighted CE")

    # Right: Validation threshold + Single-pass test evaluation
    arrow(370, 40.5, 392, 30)
    arrow(370, 13.5, 392, 24)
    box(392, 14, width_pt - 392, 26, colors.HexColor("#EFF6FF"), "Val Youden-J* Threshold", "Single-Pass Test ROC/CM")
    return d


def generate_report() -> Path:
    """Build the two-page A4 report and save it to report/report.pdf."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = REPORT_DIR / "report.pdf"

    ds = json.loads((RESULTS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    ms = json.loads((RESULTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    arch_df = pd.read_csv(RESULTS_DIR / "cnn_architecture.csv")
    try:
        fail_df = pd.read_csv(RESULTS_DIR / "failure_cases.csv")
    except pd.errors.EmptyDataError:
        fail_df = pd.DataFrame(columns=["lbp_svm_err"])

    models_by_key: Dict[str, Dict[str, Any]] = {m["key"]: m for m in ms["models"]}
    m_single = models_by_key["baseline_single_lbp"]
    m_knn = models_by_key["baseline_chi2_knn"]
    m_global = models_by_key.get("global_3radius_lbp")
    m_main = models_by_key["main_lbp_svm"]
    m_cnn = models_by_key["small_cnn"]

    cnn_params = int(arch_df["params"].sum())
    tr = ds["splits"]["train"]
    va = ds["splits"]["val"]
    te = ds["splits"]["test"]
    dups = ds["cross_split_exact_duplicates"]

    # Pick concrete FN and FP failure examples where available
    fn_rows = fail_df[fail_df["lbp_svm_err"] == "FN"]
    fp_rows = fail_df[fail_df["lbp_svm_err"] == "FP"]
    failure_notes = []
    for errors, kind in [(fn_rows, "missed malignant"), (fp_rows, "incorrectly flagged benign/normal")]:
        if not errors.empty:
            example = errors.iloc[0]
            failure_notes.append(
                f"The SVM {kind} scan #{int(example['test_index'])} (score {example['lbp_svm_prob']:.3f})."
            )
    examples = " ".join(failure_notes)

    comparison = (
        f"The global three-radius model reached {m_global['test_auc']:.4f} and the spatial model reached {m_main['test_auc']:.4f}. "
        if m_global is not None else f"The selected three-radius model reached {m_main['test_auc']:.4f}. "
    )
    if m_global is not None and m_global["scales"] != m_main["scales"]:
        comparison += "The radii also changed, so the grid alone cannot explain the difference. "

    margin_x = 14.0 * mm
    margin_y = 13.5 * mm
    page_w, _ = A4
    content_w = page_w - 2 * margin_x

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        pageCompression=0,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_y,
        bottomMargin=margin_y,
        title=f"{PROJECT_CODE} - {PROJECT_TITLE}",
        author=STUDENT_NAME_EN,
    )

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "TitleLine",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18.5,
        textColor=NAVY,
        spaceAfter=3,
    )
    style_sub = ParagraphStyle(
        "SubLine",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=11.5,
        textColor=SLATE,
        spaceAfter=3,
    )
    style_link = ParagraphStyle(
        "LinkLine",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=11,
        textColor=TEAL,
        spaceAfter=4,
    )
    style_h = ParagraphStyle(
        "SecHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=13.5,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    style_body = ParagraphStyle(
        "Body11",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14.8,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=3,
    )
    style_step = ParagraphStyle(
        "Step11",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14.6,
        leftIndent=10,
        firstLineIndent=-10,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=5,
    )
    style_caption = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.8,
        leading=10.5,
        textColor=MUTED,
        alignment=1,
        spaceBefore=2,
        spaceAfter=3,
    )
    style_footer = ParagraphStyle(
        "Footer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=10.0,
        textColor=MUTED,
        spaceBefore=3,
    )

    story: List[Any] = []

    # Header (3 lines)
    story.append(Paragraph(f"{PROJECT_CODE} · {PROJECT_TITLE}", style_title))
    story.append(Paragraph(f"{STUDENT_NAME_EN} · Morning Study · COM404 Computer Vision", style_sub))
    story.append(Paragraph(f'GitHub: <link href="{GITHUB_URL}">{GITHUB_URL}</link>', style_link))
    story.append(HRFlowable(width="100%", thickness=1.0, color=NAVY, spaceAfter=4))

    # 1 · Problem
    story.append(Paragraph("1 · Problem", style_h))
    story.append(
        Paragraph(
            "Can local texture distinguish malignant breast ultrasound images from benign or normal images? "
            "We compare a texture-based classifier with a small convolutional network on BreastMNIST. "
            "ROC-AUC measures how well the models rank images. Sensitivity and specificity describe the trade-off "
            "between missing malignant cases and flagging benign or normal cases.",
            style_body,
        )
    )

    # 2 · Data
    story.append(Paragraph("2 · Data", style_h))
    story.append(
        Paragraph(
            f"We use the official 128×128 BreastMNIST split (MedMNIST v2+, https://medmnist.com/, from BUSI; MD5 verified): "
            f"{ds['total_images']} grayscale scans split into {tr['n_images']} train ({tr['n_malignant']} malignant, "
            f"{tr['n_benign_normal']} benign/normal), {va['n_images']} validation ({va['n_malignant']}/{va['n_benign_normal']}), "
            f"and {te['n_images']} test ({te['n_malignant']}/{te['n_benign_normal']}). Raw labels (0=malignant, 1=normal/benign) "
            f"are remapped to y=1 for malignant and y=0 for benign/normal. We estimate scaling parameters and apply augmentation using "
            f"training images only (audit noted {dups['train_test']} exact duplicate between official train and test; kept unchanged).",
            style_body,
        )
    )

    # 3 · Method
    story.append(Paragraph("3 · Method", style_h))
    story.append(_build_pipeline_diagram(content_w, ms["main_lbp_config"]))
    story.append(Spacer(1, 3))

    main_cfg = ms["main_lbp_config"]
    scales_str = "+".join(f"({s[0]},{s[1]})" for s in main_cfg["scales"])
    grid_str = f"{main_cfg['grid'][0]}×{main_cfg['grid'][1]}"

    steps = [
        f"<b>1. Multi-scale LBP (L7):</b> Compute circular bilinear-interpolated LBP riu2 (P, R) maps "
        f"at {scales_str} on interior pixels. For each scale, normalise each cell histogram to unit sum. "
        f"The three histograms contribute 10 + 18 + 26 = 54 bins per cell. Concatenate all cells in a {grid_str} grid "
        f"({main_cfg['feature_dim']}-D; compared against global 54-D and single-scale 10-D).",
        f"<b>2. SVM Classifier (L11):</b> Apply train-only StandardScaler and a class-balanced {main_cfg['kernel'].upper()} "
        f"SVM (C={main_cfg['C']}, γ={main_cfg['gamma']}, tuned by 5-fold stratified train CV) with 5-fold sigmoid Platt "
        f"calibration for probability output. We select the LBP representation by averaging training CV and validation AUC. "
        f"A χ² k-NN classifier provides a second baseline.",
        f"<b>3. Small CNN Comparison (L13):</b> Train a 4-block CNN (16→32→64→64 3×3 Conv+BN+ReLU, three 2×2 pools, global "
        f"average pooling, Dropout 0.3, Linear head; {cnn_params:,} params) from scratch using class-weighted cross-entropy, "
        f"Adam (lr=1e-3, wd=1e-4), train-only flips/±10° rotations/jitter, and val-AUC early stopping (best epoch {m_cnn['best_epoch']}).",
        f"<b>4. Threshold Selection (L10):</b> Choose τ* on validation only by maximising Youden's J = Sens + Spec − 1 "
        f"(τ*={m_main['tau_youden']:.4f} for 3-Radius Grid LBP+SVM; τ*={m_cnn['tau_youden']:.4f} for Small CNN).",
        "<b>5. Held-out Evaluation:</b> Run a single-pass test evaluation (n=156) reporting ROC-AUC (1,000-resample stratified "
        "bootstrap 95% CI), confusion matrices, Sensitivity, Specificity, Balanced Accuracy, and F1.",
    ]
    for st in steps:
        story.append(Paragraph(st, style_step))

    # 4 · Results
    story.append(PageBreak())
    story.append(Paragraph("4 · Results", style_h))

    table_data = [
        ["Model", "Val AUC", "Test AUC (95% CI)", "Cutoff", "Sens.", "Spec.", "Bal. Acc.", "F1"]
    ]
    ordered_models = [m_single, m_knn]
    if m_global is not None:
        ordered_models.append(m_global)
    ordered_models.extend([m_main, m_cnn])

    for m in ordered_models:
        tm = m["test_metrics_youden"]
        ci = m["test_auc_ci"]
        table_data.append(
            [
                m["short_label"],
                f"{m['val_auc']:.4f}",
                f"{m['test_auc']:.4f} [{ci[0]:.3f}, {ci[1]:.3f}]",
                f"{m['tau_youden']:.4f}",
                f"{tm['sensitivity']:.4f}",
                f"{tm['specificity']:.4f}",
                f"{tm['balanced_accuracy']:.4f}",
                f"{tm['f1']:.4f}",
            ]
        )

    col_widths = [
        content_w * 0.30,
        content_w * 0.085,
        content_w * 0.215,
        content_w * 0.075,
        content_w * 0.08,
        content_w * 0.08,
        content_w * 0.09,
        content_w * 0.075,
    ]
    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    tbl_style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.4),
        ("LEADING", (0, 0), (-1, -1), 13.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
    ]
    for r_i in range(1, len(table_data)):
        bg = HIGHLIGHT_BG if r_i == len(table_data) - 2 else (ROW_ALT if r_i % 2 == 0 else colors.white)
        tbl_style.append(("BACKGROUND", (0, r_i), (-1, r_i), bg))
        if r_i == len(table_data) - 2:
            tbl_style.append(("FONTNAME", (0, r_i), (-1, r_i), "Helvetica-Bold"))
    tbl.setStyle(TableStyle(tbl_style))
    story.append(tbl)
    story.append(Spacer(1, 5))

    # Main 3-panel figure (12.6 x 3.85 aspect ratio -> full content_w)
    fig_path = RESULTS_DIR / "report_main_figure.png"
    fig_h = content_w * (3.85 / 12.6)
    story.append(RLImage(str(fig_path), width=content_w, height=fig_h))
    story.append(
        Paragraph(
            f"Figure 1: Held-out BreastMNIST test (n=156) ROC curves with validation-selected operating points (a), "
            f"and confusion matrices for 3-Radius Grid LBP+SVM (b) and Small CNN (c).",
            style_caption,
        )
    )

    # 5 · Analysis
    story.append(Paragraph("5 · Analysis", style_h))
    tm_main = m_main["test_metrics_youden"]
    tm_cnn = m_cnn["test_metrics_youden"]
    story.append(
        Paragraph(
            f"The single-radius SVM reached a test AUC of {m_single['test_auc']:.4f}. {comparison}"
            f"At the validation-selected thresholds the main SVM missed {tm_main['fn']} of {te['n_malignant']} malignant scans, "
            f"compared with {tm_cnn['fn']} for the CNN. The SVM flagged {tm_main['fp']} benign/normal scans in error, "
            f"compared with {tm_cnn['fp']} for the CNN.",
            style_body,
        )
    )
    story.append(
        Paragraph(
            f"{examples} Faint boundaries can weaken texture contrast, while measurement marks can add artificial edges. "
            "Testing the same scans with and without these marks could help isolate their effect.",
            style_body,
        )
    )

    # 6 · Limits & next step
    story.append(Paragraph("6 · Limits & next step", style_h))
    story.append(
        Paragraph(
            f"Only {te['n_malignant']} test scans are malignant. The two main AUC confidence intervals overlap, and the official "
            f"split shares {dups['train_test']} identical image across training and testing. A follow-up should test patient-separated "
            "splits and compare texture features before and after masking annotations.",
            style_body,
        )
    )

    story.append(
        Paragraph(
            "<b>Sources & Disclosure:</b> Data from MedMNIST v2 BreastMNIST (Yang et al., 2023) / BUSI (Al-Dhabyani et al., 2020); "
            "built with NumPy, scikit-learn and PyTorch. Gemini and ChatGPT assisted with code, testing, documentation and "
            "report preparation.",
            style_footer,
        )
    )

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(BORDER)
        canvas.line(margin_x, 34, page_w-margin_x, 34)
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(margin_x, 21, "COM404   /   CV-034     ·     Al-Farabi University")
        canvas.drawRightString(page_w-margin_x, 21, f"{canvas.getPageNumber()}  /  2")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out_pdf


if __name__ == "__main__":
    pdf_path = generate_report()
    print(f"Generated report: {pdf_path}")
