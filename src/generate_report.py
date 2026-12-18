"""Build the two-page COM404 report from the tracked results, without training."""

from __future__ import annotations

import csv
import json
import sys
from io import BytesIO
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import registerFont, registerFontFamily, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.config import (COURSE_NAME, PROJECT_CODE, PROJECT_TITLE, REPORT_DIR,
                        RESULTS_DIR, SEED, STUDENT_NAME_EN, STUDY_MODE, UNIVERSITY_NAME)

REPO = "https://github.com/bettercallkarrar/COM404-CV034-Karrar-Haider"
SOURCE = "https://zenodo.org/records/10519652"
W, H = A4
LEFT = 41
WIDTH = W - 2 * LEFT
NAVY, RED, INK, MUTED, BLUE = "#163959", "#99352F", "#1D2B38", "#455C70", "#105F98"


def fonts():
    """Use embedded fonts shipped with the ReportLab wheel on every platform."""
    folder = Path(reportlab.__file__).resolve().parent / "fonts"
    for name, suffix in (("Body", ""), ("Strong", "Bd"), ("Note", "It"), ("BI", "BI")):
        registerFont(TTFont(name, str(folder / f"Vera{suffix}.ttf")))
    registerFontFamily("Body", normal="Body", bold="Strong", italic="Note", boldItalic="BI")


def link(url, label):
    return f'<link color="{BLUE}" href="{url}"><u>{label}</u></link>'


def label(c, x, y, value, size=10, face="Body", color=INK, *, center=False, limit=None):
    width = stringWidth(value, face, size)
    if limit is not None and width > limit:
        raise ValueError(f"Text exceeds its column: {value!r} ({width:.1f} > {limit:.1f})")
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    c.drawString(x - width / 2 if center else x, y, value)


def paragraph(c, y, value, *, size=11, leading=14.1, indent=0, color=INK, center=False):
    """Place a wrapped paragraph and return the top of the next block."""
    s = ParagraphStyle("p", fontName="Body", fontSize=size, leading=leading,
                       alignment=1 if center else 0, textColor=HexColor(color))
    p = Paragraph(value, s)
    _, h = p.wrap(WIDTH - indent, H)
    if y - h < 58:
        raise ValueError(f"Paragraph would overlap footer (bottom {y-h:.1f}): {value[:65]}")
    p.drawOn(c, LEFT + indent, y - h)
    return y - h


def section(c, y, heading):
    label(c, LEFT, y - 12, heading, 13, "Strong", NAVY)
    return y - 19


def frame(c, page):
    c.setStrokeColor(HexColor(RED))
    for inset, weight in [(22, .75), (24.3, .32)]:
        c.setLineWidth(weight)
        c.rect(inset, inset, W - inset*2, H - inset*2)
    c.setLineWidth(.5)
    c.setStrokeColor(HexColor("#C4D1DA"))
    c.line(LEFT, 51, W - LEFT, 51)
    label(c, LEFT, 35.5, f"{UNIVERSITY_NAME}   |   {COURSE_NAME}", 8.8, "Body", MUTED)
    label(c, W - LEFT - 34, 35.5, f"{PROJECT_CODE}  |  {page}", 9, "Strong", NAVY, center=True)


def masthead(c):
    c.drawImage(ImageReader(str(REPORT_DIR / "assets" / "al-farabi.png")), LEFT-2, H-99,
                width=64, height=66, preserveAspectRatio=True)
    x = W / 2 + 33
    title = PROJECT_TITLE.replace("ultrasound texture analysis", "Ultrasound Texture Analysis")
    label(c, x, H-51, title, 16.6, "Strong", NAVY, center=True, limit=WIDTH-65)
    byline = f"{STUDENT_NAME_EN}  |  COM404  |  {PROJECT_CODE}  |  {STUDY_MODE.split(' (')[0]}"
    label(c, x, H-70.5, byline, 10.2, center=True, limit=WIDTH-65)
    prefix = "GitHub:  "
    w1, w2 = stringWidth(prefix, "Body", 9.8), stringWidth(REPO, "Body", 9.8)
    start = x - (w1 + w2) / 2
    label(c, start, H-88.5, prefix, 9.8, "Body", MUTED)
    label(c, start+w1, H-88.5, REPO, 9.8, "Body", BLUE)
    c.setStrokeColor(HexColor(BLUE))
    c.setLineWidth(.45)
    c.line(start+w1, H-90, start+w1+w2, H-90)
    c.linkURL(REPO, (start+w1, H-92, start+w1+w2, H-78), thickness=0)
    c.setStrokeColor(HexColor(RED))
    c.setLineWidth(.85)
    c.line(LEFT, H-106, W-LEFT, H-106)


def pipeline(c, top, cfg, svm, cnn, split):
    """Two parallel branches use the same split and separate validation cutoffs."""
    def box(x, offset, width, title, desc, fill, stroke, dark=False):
        x, y = LEFT + x, top-offset-35
        c.setLineWidth(.75)
        c.setStrokeColor(HexColor(stroke))
        c.setFillColor(HexColor(fill))
        c.roundRect(x, y, width, 35, 4, fill=1, stroke=1)
        label(c, x+width/2, y+20, title, 10.1, "Strong", "#FFFFFF" if dark else NAVY,
              center=True, limit=width-9)
        label(c, x+width/2, y+7, desc, 9.1, "Body", "#F2F6FD" if dark else INK,
              center=True, limit=width-9)

    def arrow(x, a, b):
        x = LEFT + x
        c.setStrokeColor(HexColor(MUTED))
        c.setFillColor(HexColor(MUTED))
        c.setLineWidth(.9)
        c.line(x, top-a, x, top-b+4)
        p = c.beginPath()
        p.moveTo(x-3, top-b+5)
        p.lineTo(x+3, top-b+5)
        p.lineTo(x, top-b)
        p.close()
        c.drawPath(p, stroke=0, fill=1)

    n = [split[s]["n_images"] for s in ("train", "val", "test")]
    side = (WIDTH-26)/2
    box(48, 0, WIDTH-96, "BreastMNIST ultrasound images",
        f"{n[0]} training   /   {n[1]} validation   /   {n[2]} test", "#E3EFF8", "#7297B4")
    for x in [side/2, WIDTH-side/2]:
        for a in [35, 84, 133]:
            arrow(x, a, a+14)
    grid = " × ".join(map(str, cfg["grid"]))
    box(0, 49, side, "Three-radius LBP riu2",
        f"{grid} grid, {cfg['feature_dim']} texture features", "#E3F4F0", "#438376")
    box(WIDTH-side, 49, side, "Image preprocessing",
        "Training-set mean and standard deviation", "#FFF1DD", "#BF8832")
    box(0, 98, side, f"Calibrated {cfg['kernel'].upper()} SVM",
        f"Validation cutoff: {svm['tau_youden']:.4f}", "#E3F4F0", "#438376")
    box(WIDTH-side, 98, side, "Four-block CNN",
        f"Validation cutoff: {cnn['tau_youden']:.4f}", "#FFF1DD", "#BF8832")
    box(48, 147, WIDTH-96, "Compare predictions on the same test images",
        "ROC curves and AUC, confusion matrices, sensitivity and specificity", NAVY, NAVY, True)
    return top-182


def methods_page(c, data, cfg, svm, cnn):
    frame(c, 1)
    masthead(c)
    splits = data["splits"]
    train, val, test = (splits[k] for k in ("train", "val", "test"))
    y = section(c, H-116, "1. Problem")
    y = paragraph(c, y, "Can local texture distinguish malignant breast ultrasound images from "
                  "benign or normal images? I compared a texture classifier with a small neural network. "
                  "ROC-AUC measures how well each model ranks the images. Sensitivity and specificity "
                  "show which errors it makes at the chosen cutoff.")
    y = section(c, y-9, "2. Data")
    y = paragraph(c, y, f"The {link(SOURCE, 'BreastMNIST archive')} from {link('https://medmnist.com/', 'MedMNIST')} "
                  f"contains {data['total_images']} grayscale images at 128 × 128 pixels. I kept the official split of "
                  f"{train['n_images']} training, {val['n_images']} validation and {test['n_images']} test images. "
                  "I recoded the original malignant label from 0 to 1 so sensitivity measures the fraction "
                  f"of malignant images detected. The test set contains {test['n_malignant']} malignant "
                  f"and {test['n_benign_normal']} benign or normal images.")
    y = section(c, y-9, "3. Method")
    scales = ", ".join(f"({p}, {r})" for p, r in cfg["scales"])
    grid = " × ".join(map(str, cfg["grid"]))
    bins = " + ".join(str(p+2) for p, _ in cfg["scales"])
    steps = [
        f"<b>Encode texture.</b> Compare each pixel with circular neighbours at (P, R) = {scales} "
        "using bilinear interpolation. Set a bit if the neighbour is at least as bright as the centre. With at most two circular transitions, count the ones. "
        "Group all other patterns in one bin.",
        f"<b>Keep spatial information.</b> Divide each LBP map into a {grid} grid. Normalise each "
        f"cell histogram to sum to one. The three scales give {bins} bins per cell and "
        f"{cfg['feature_dim']} features per image.",
        f"<b>Fit the SVM.</b> Tune the classifier by five-fold cross-validation on the training set. Rank feature sets "
        f"by the average of training cross-validation AUC and validation AUC. The selected model uses standardised features, "
        f"a balanced {cfg['kernel'].upper()} kernel SVM (C = {cfg['C']:g}, gamma = {cfg['gamma']}) and sigmoid calibration.",
        f"<b>Train the CNN.</b> Train four convolutional blocks ({cnn['total_params']:,} parameters) from scratch "
        f"with weighted cross-entropy and training-only augmentation. Keep the checkpoint with the highest "
        f"validation AUC (epoch {cnn['best_epoch']}, seed {SEED}).",
        "<b>Choose cutoffs.</b> Maximise Youden's J (sensitivity + specificity - 1) on validation data "
        "for each model. Fix those cutoffs before evaluating the test images.",
    ]
    for i, step in enumerate(steps, 1):
        label(c, LEFT, y-11, f"{i}.", 11, "Strong", NAVY)
        y = paragraph(c, y, step, indent=18) - 5
    top = min(y-15, 290)
    bottom = pipeline(c, top, cfg, svm, cnn, splits)
    paragraph(c, bottom-7, "<i>Figure 1. The SVM uses local texture histograms. The CNN learns features directly from images.</i>",
              size=9, leading=11, color=MUTED, center=True)
    c.showPage()


def result_table(c, top, models, cfg):
    widths = [141, 48, 117, 52, 53, 52, WIDTH-463]
    fields = ["Method", "Val AUC", "Test AUC (95% CI)", "Cutoff", "Sens.", "Spec.", "F1"]
    grid = "×".join(map(str, cfg["grid"]))
    names = {"baseline_single_lbp": "Single LBP (8,1) + SVM",
             "baseline_chi2_knn": "3 radii + chi-square k-NN",
             "global_3radius_lbp": "3 radii, global + SVM",
             "main_lbp_svm": f"3 radii, {grid} grid + SVM",
             "small_cnn": "Small CNN"}
    rows = [("header", fields)]
    for key, model in models.items():
        lo, hi = model["test_auc_ci"]
        m = model["test_metrics_youden"]
        rows.append((key, [names[key], f"{model['val_auc']:.4f}",
                           f"{model['test_auc']:.4f} [{lo:.3f}, {hi:.3f}]", f"{model['tau_youden']:.4f}",
                           f"{m['sensitivity']:.4f}", f"{m['specificity']:.4f}", f"{m['f1']:.4f}"]))
    for i, (key, row) in enumerate(rows):
        height = 21 if i == 0 else 19
        fill = RED if i == 0 else ("#F7E8E6" if i % 2 else "#EAF2F7")
        c.setFillColor(HexColor(fill))
        c.rect(LEFT, top-height, WIDTH, height, fill=1, stroke=0)
        x = LEFT
        face = "Strong" if key in {"header", "main_lbp_svm"} else "Body"
        for j, (w, value) in enumerate(zip(widths, row)):
            label(c, x + (w/2 if j else 6), top-height/2-3.3, value,
                  9 if i == 0 else 9.3, face, "#FFFFFF" if i == 0 else INK,
                  center=j != 0, limit=w-(8 if not j else 3))
            x += w
        top -= height
    return top


def results_page(c, data, models, cfg, errors):
    frame(c, 2)
    svm, cnn = models["main_lbp_svm"], models["small_cnn"]
    sm, cm = svm["test_metrics_youden"], cnn["test_metrics_youden"]
    test = data["splits"]["test"]
    y = section(c, H-38, "4. Results")
    y = paragraph(c, y, f"All models used the same {test['n_images']} test images. The table shows "
                  "the validation cutoff for each model and its test scores. The 95% confidence intervals "
                  "for test AUC use 1,000 stratified bootstrap samples.")
    y = result_table(c, y-9, models, cfg)
    y = paragraph(c, y-5, "Sens. = sensitivity, Spec. = specificity. The bold row is the selected texture model.",
                  size=9, leading=11, color=MUTED)
    fig = ImageReader(str(RESULTS_DIR / "report_main_figure.png"))
    w, h = fig.getSize()
    height = WIDTH*h/w
    y -= height+14
    c.drawImage(fig, LEFT, y, WIDTH, height, mask="auto")
    c.linkURL(REPO+"/blob/main/results/report_main_figure.png", (LEFT, y, LEFT+WIDTH, y+height), thickness=0)
    y = paragraph(c, y-6, "<i>Figure 2. Test ROC curves (left) and confusion matrices for the grid SVM and CNN. "
                  "Rows show true labels.</i>", size=9, leading=11, color=MUTED, center=True)
    y = section(c, y-13, "5. Analysis")
    glob = models.get("global_3radius_lbp")
    compare = ""
    if glob:
        compare = (f"Test AUC rose from {glob['test_auc']:.4f} for global LBP to {svm['test_auc']:.4f} for the grid SVM. ")
        if glob["scales"] != svm["scales"]:
            compare += "Both the radii and grid changed, so their effects cannot be separated. "
    y = paragraph(c, y, compare + f"The grid SVM detected {sm['tp']} of {test['n_malignant']} malignant images "
                  f"and falsely flagged {sm['fp']} benign or normal images. The CNN detected {cm['tp']} "
                  f"and falsely flagged {cm['fp']}.")
    # Use real errors from this run even if the order of cases changes after retraining.
    misses = [r for r in errors if r["lbp_svm_err"] == "FN"]
    alarms = [r for r in errors if r["lbp_svm_err"] == "FP"]
    if misses and alarms:
        miss = min(misses, key=lambda r: int(r["test_index"]))
        alarm = next((r for r in alarms if r["test_index"] == "76"), alarms[0])
        cases = link(REPO+"/blob/main/results/failure_cases.csv", "test errors")
        y = paragraph(c, y-6, f"Among the {cases}, the SVM missed malignant image "
                      f"#{miss['test_index']} (score {float(miss['lbp_svm_prob']):.4f}) and flagged benign/normal "
                      f"image #{alarm['test_index']} (score {float(alarm['lbp_svm_prob']):.4f}). "
                      "Faint boundaries may weaken texture cues. Measurement marks can add sharp edges.")
    default = svm["test_metrics_default"]
    y = paragraph(c, y-7, f"At a cutoff of 0.50, the grid SVM missed {default['fn']} malignant images and gave "
                  f"{default['fp']} false alarms. At {svm['tau_youden']:.4f}, it missed {sm['fn']} and gave "
                  f"{sm['fp']} false alarms.")
    y = section(c, y-12, "6. Limits and next step")
    overlap = max(svm["test_auc_ci"][0], cnn["test_auc_ci"][0]) < min(svm["test_auc_ci"][1], cnn["test_auc_ci"][1])
    caveat = "The two AUC intervals overlap. " if overlap else ""
    duplicate = data["cross_split_exact_duplicates"]["train_test"]
    if duplicate:
        caveat += f"The official training and test sets share {'one' if duplicate == 1 else duplicate} identical image{'s' if duplicate != 1 else ''}. "
    y = paragraph(c, y, caveat + "A follow-up should separate patients across splits and repeat the comparison "
                  "with measurement marks masked. These results are for coursework, not clinical use.")
    if y < 128:
        raise ValueError(f"Too little space for references: {y:.1f} pt")
    y = min(y-14, 146)
    c.setStrokeColor(HexColor("#C7D2D9"))
    c.line(LEFT, y, LEFT+WIDTH, y)
    y = paragraph(c, y-7, "<b>Sources.</b> COM404 notes, lectures 7, 10, 11 and 13. Yang et al., "
                  f"{link('https://medmnist.com/', 'MedMNIST v2')} (2023), based on BUSI (Al-Dhabyani et al., 2020). "
                  "Ojala et al., multiresolution local binary patterns (2002).", size=9.2, leading=12, color=MUTED)
    paragraph(c, y-5, "<b>AI assistance.</b> Google Antigravity (Gemini) assisted with implementation and drafting. "
              "ChatGPT assisted with testing, documentation, report editing and layout.",
              size=9.2, leading=12, color=MUTED)
    c.showPage()


def generate_report() -> Path:
    """Render in memory so that a bad input never overwrites the previous report."""
    data = json.loads((RESULTS_DIR/"dataset_summary.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR/"metrics_summary.json").read_text(encoding="utf-8"))
    models = {m["key"]: m for m in summary["models"]}
    cfg = summary["main_lbp_config"]
    with (RESULTS_DIR/"failure_cases.csv").open(encoding="utf-8-sig", newline="") as f:
        errors = list(csv.DictReader(f))

    fonts()
    out = BytesIO()
    c = Canvas(out, pagesize=A4, pageCompression=1)
    c.setTitle(f"{PROJECT_CODE} | {PROJECT_TITLE}")
    c.setAuthor(STUDENT_NAME_EN)
    c.setSubject(f"{COURSE_NAME} | {UNIVERSITY_NAME} | {STUDY_MODE.split(' (')[0]}")
    c.setCreator("COM404 | CV-034 | src/generate_report.py")
    methods_page(c, data, cfg, models["main_lbp_svm"], models["small_cnn"])
    results_page(c, data, models, cfg, errors)
    c.save()
    dest = REPORT_DIR/"report.pdf"
    dest.write_bytes(out.getvalue())
    return dest


if __name__ == "__main__":
    print("Generated report:", generate_report())
