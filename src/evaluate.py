"""Leak-free threshold selection on validation and single-pass test evaluation & plotting."""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    CLASS_NAMES,
    MODELS_DIR,
    PRIMARY_LBP_SCALES,
    RAW_NPZ_PATH,
    RESULTS_DIR,
    SEED,
)
from src.features import (
    chi_square_distance,
    compute_lbp_riu2_map,
    extract_multiscale_lbp_features,
)
from src.model import SmallCNN
from src.prepare_data import load_breastmnist

# Colorblind-friendly palette consistent with COM404 Course Notes styling
COLORS = {
    "main_lbp": "#0F6270",
    "global_lbp": "#2A9D8F",
    "cnn": "#D97706",
    "single_lbp": "#6B7280",
    "chi2_knn": "#7C3AED",
}


def _load_pickle(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        return pickle.load(f)


def select_youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Choose threshold tau* on validation maximizing Youden's J = Sensitivity + Specificity - 1."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    valid = np.isfinite(thresholds) & (thresholds > 0.0) & (thresholds < 1.0)
    if not np.any(valid):
        return 0.5
    fpr_v, tpr_v, thr_v = fpr[valid], tpr[valid], thresholds[valid]
    j_scores = tpr_v - fpr_v
    best_j = np.max(j_scores)
    tied = np.where(np.isclose(j_scores, best_j))[0]
    best_idx = tied[int(np.argmin(np.abs(thr_v[tied] - 0.5)))]
    return float(thr_v[best_idx])


def select_screening_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_sensitivity: float = 0.90,
) -> float:
    """Choose highest validation threshold achieving sensitivity >= target_sensitivity."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    valid = np.isfinite(thresholds) & (thresholds > 0.0) & (thresholds < 1.0)
    if not np.any(valid):
        return 0.5
    fpr_v, tpr_v, thr_v = fpr[valid], tpr[valid], thresholds[valid]
    meets = np.where(tpr_v >= target_sensitivity)[0]
    if len(meets) == 0:
        return float(thr_v[int(np.argmax(tpr_v))])
    best_idx = meets[int(np.argmin(fpr_v[meets]))]
    return float(thr_v[best_idx])


def bootstrap_auc_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> Tuple[float, float]:
    """Stratified bootstrap 95% confidence interval for ROC-AUC."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        p_samp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_samp = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_samp, n_samp])
        aucs[b] = roc_auc_score(y_true[idx], probs[idx])
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute Lecture 10 binary screening metrics at a given decision threshold."""
    preds = (probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = float(precision_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    acc = float(accuracy_score(y_true, preds))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    return {
        "threshold": round(float(threshold), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
    }


def predict_cnn_probs(
    ckpt: Dict[str, Any],
    images: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Run deterministic inference with SmallCNN and measure total seconds."""
    model = SmallCNN(num_classes=2, dropout=0.3)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    mean = float(ckpt["train_mean"])
    std = float(ckpt["train_std"])
    t0 = time.perf_counter()
    arr = (images.astype(np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(arr).unsqueeze(1)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().astype(np.float64)
    elapsed = time.perf_counter() - t0
    return probs, elapsed


def plot_lbp_visualization(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    out_path: Path,
) -> float:
    """Plot Malignant vs Benign/Normal scans, multi-scale riu2 maps, and class-mean histograms."""
    mal_idx = int(np.where(train_labels == 1)[0][0])
    ben_idx = int(np.where(train_labels == 0)[0][0])

    # Compute class-mean global 3-radius riu2 histograms on training data
    feats = extract_multiscale_lbp_features(train_images, PRIMARY_LBP_SCALES, grid=(1, 1))
    mean_mal = np.mean(feats[train_labels == 1], axis=0)
    mean_ben = np.mean(feats[train_labels == 0], axis=0)
    mean_chi2 = chi_square_distance(mean_mal, mean_ben)

    fig = plt.figure(figsize=(12.2, 6.2), dpi=300)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.05], hspace=0.36, wspace=0.16)

    samples = [
        (0, train_images[mal_idx], f"Malignant (train #{mal_idx})", "#B22222"),
        (1, train_images[ben_idx], f"Benign/Normal (train #{ben_idx})", "#0F6270"),
    ]
    for row, img, row_lbl, col_hex in samples:
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax0.set_title("Ultrasound Input (128×128)" if row == 0 else "", fontsize=9)
        ax0.set_ylabel(row_lbl, fontsize=9, fontweight="bold", color=col_hex)
        ax0.set_xticks([])
        ax0.set_yticks([])

        for c_idx, (P, R) in enumerate(PRIMARY_LBP_SCALES, start=1):
            ax = fig.add_subplot(gs[row, c_idx])
            lmap = compute_lbp_riu2_map(img, P=P, R=R)
            im = ax.imshow(lmap, cmap="viridis", vmin=0, vmax=P + 1)
            if row == 0:
                ax.set_title(f"LBP riu2 (P={P}, R={R})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    ax_hist = fig.add_subplot(gs[2, :])
    bins = np.arange(len(mean_mal))
    width = 0.42
    ax_hist.bar(
        bins - width / 2,
        mean_mal,
        width=width,
        color="#B22222",
        alpha=0.82,
        label="Malignant class mean (n=147)",
    )
    ax_hist.bar(
        bins + width / 2,
        mean_ben,
        width=width,
        color="#0F6270",
        alpha=0.82,
        label="Benign/Normal class mean (n=399)",
    )
    ax_hist.axvline(9.5, color="#444444", linestyle="--", linewidth=0.9)
    ax_hist.axvline(27.5, color="#444444", linestyle="--", linewidth=0.9)
    y_max = float(max(mean_mal.max(), mean_ben.max()))
    ax_hist.set_ylim(0.0, y_max * 1.34)
    ax_hist.text(4.5, y_max * 1.21, "(8,1) [10 bins]", ha="center", fontsize=8, fontweight="bold")
    ax_hist.text(18.5, y_max * 1.21, "(16,2) [18 bins]", ha="center", fontsize=8, fontweight="bold")
    ax_hist.text(40.5, y_max * 1.21, "(24,3) [26 bins]", ha="center", fontsize=8, fontweight="bold")
    ax_hist.set_xlabel("Concatenated Multi-Scale LBP riu2 Histogram Bin Index (54-D)", fontsize=9)
    ax_hist.set_ylabel("Mean Normalized Frequency", fontsize=9)
    ax_hist.set_title(
        f"Training Class-Mean 3-Radius LBP Histograms (χ² distance between class means = {mean_chi2:.5f})",
        fontsize=9.5,
    )
    ax_hist.legend(
        loc="upper center",
        bbox_to_anchor=(0.66, 0.86),
        ncol=2,
        fontsize=8.2,
        frameon=True,
    )
    ax_hist.grid(axis="y", alpha=0.25)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return float(mean_chi2)


def _draw_confusion_matrix(
    ax: plt.Axes,
    metrics: Dict[str, Any],
    title: str,
    cmap_name: str = "Blues",
) -> None:
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=np.int64)
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    ax.imshow(cm_pct, cmap=cmap_name, vmin=0, vmax=100)

    labels = ["Benign/Normal", "Malignant"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Predicted Class", fontsize=9)
    ax.set_ylabel("Actual Class", fontsize=9)
    ax.set_title(title, fontsize=9.5, fontweight="bold")

    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            pct_val = cm_pct[i, j]
            text_color = "white" if pct_val > 52 else "#111827"
            ax.text(
                j,
                i,
                f"{cell_tags[i][j]} = {cm[i, j]}\n({pct_val:.1f}%)",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color=text_color,
            )


def plot_roc_curves(
    model_results: List[Dict[str, Any]],
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=300)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9CA3AF", linewidth=1.1, label="Random (AUC = 0.500)")

    for item in model_results:
        fpr, tpr, _ = roc_curve(y_test, item["test_probs"])
        auc_val = item["test_auc"]
        lo, hi = item["test_auc_ci"]
        ax.plot(
            fpr,
            tpr,
            color=item["color"],
            linestyle=item["linestyle"],
            linewidth=item["linewidth"],
            label=f"{item['short_label']} (AUC={auc_val:.3f} [{lo:.3f},{hi:.3f}])",
        )
        # Mark chosen validation operating point on test ROC
        op = item["test_metrics_youden"]
        op_fpr = op["fp"] / max(op["fp"] + op["tn"], 1)
        op_tpr = op["sensitivity"]
        ax.scatter(
            [op_fpr],
            [op_tpr],
            color=item["color"],
            edgecolors="black",
            s=48,
            zorder=5,
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax.set_title("BreastMNIST Test ROC Curves & Operating Thresholds", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.grid(alpha=0.25)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices_pair(
    lbp_res: Dict[str, Any],
    cnn_res: Dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), dpi=300)
    _draw_confusion_matrix(
        axes[0],
        lbp_res["test_metrics_youden"],
        f"{lbp_res['short_label']} (τ*={lbp_res['tau_youden']:.3f})\n"
        f"Sens={lbp_res['test_metrics_youden']['sensitivity']:.3f}, "
        f"Spec={lbp_res['test_metrics_youden']['specificity']:.3f}",
        cmap_name="GnBu",
    )
    _draw_confusion_matrix(
        axes[1],
        cnn_res["test_metrics_youden"],
        f"{cnn_res['short_label']} (τ*={cnn_res['tau_youden']:.3f})\n"
        f"Sens={cnn_res['test_metrics_youden']['sensitivity']:.3f}, "
        f"Spec={cnn_res['test_metrics_youden']['specificity']:.3f}",
        cmap_name="Oranges",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_report_main_figure(
    model_results: List[Dict[str, Any]],
    lbp_res: Dict[str, Any],
    cnn_res: Dict[str, Any],
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    """Create the wide 3-panel composite figure for the 2-page PDF report and README."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.32, 1.0, 1.0]})

    ax_roc = axes[0]
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#9CA3AF", linewidth=1.0, label="Chance (0.500)")
    for item in model_results:
        fpr, tpr, _ = roc_curve(y_test, item["test_probs"])
        ax_roc.plot(
            fpr,
            tpr,
            color=item["color"],
            linestyle=item["linestyle"],
            linewidth=item["linewidth"],
            label=f"{item['short_label']} ({item['test_auc']:.3f})",
        )
        op = item["test_metrics_youden"]
        ax_roc.scatter(
            [op["fp"] / max(op["fp"] + op["tn"], 1)],
            [op["sensitivity"]],
            color=item["color"],
            edgecolors="black",
            s=40,
            zorder=5,
        )
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel("False Positive Rate (1 − Spec.)", fontsize=9)
    ax_roc.set_ylabel("True Positive Rate (Sens.)", fontsize=9)
    ax_roc.set_title("(a) Test ROC Curves & AUC", fontsize=9.5, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax_roc.grid(alpha=0.25)

    _draw_confusion_matrix(
        axes[1],
        lbp_res["test_metrics_youden"],
        f"(b) {lbp_res['short_label']}\n"
        f"τ*={lbp_res['tau_youden']:.3f} | Sens={lbp_res['test_metrics_youden']['sensitivity']:.3f}, "
        f"Spec={lbp_res['test_metrics_youden']['specificity']:.3f}",
        cmap_name="GnBu",
    )
    _draw_confusion_matrix(
        axes[2],
        cnn_res["test_metrics_youden"],
        f"(c) {cnn_res['short_label']}\n"
        f"τ*={cnn_res['tau_youden']:.3f} | Sens={cnn_res['test_metrics_youden']['sensitivity']:.3f}, "
        f"Spec={cnn_res['test_metrics_youden']['specificity']:.3f}",
        cmap_name="Oranges",
    )

    plt.tight_layout(w_pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cnn_training_curves(
    history_path: Path,
    best_epoch: int,
    out_path: Path,
) -> None:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_auc = [h["train_auc"] for h in history]
    va_auc = [h["val_auc"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)
    axes[0].plot(epochs, tr_loss, label="Train Loss", color="#0F6270", linewidth=1.8)
    axes[0].plot(epochs, va_loss, label="Validation Loss", color="#D97706", linewidth=1.8)
    axes[0].axvline(best_epoch, linestyle="--", color="#374151", linewidth=1.1, label=f"Best epoch ({best_epoch})")
    axes[0].set_xlabel("Epoch", fontsize=9.5)
    axes[0].set_ylabel("Weighted Cross-Entropy Loss", fontsize=9.5)
    axes[0].set_title("Small CNN Loss vs Epoch", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, tr_auc, label="Train ROC-AUC", color="#0F6270", linewidth=1.8)
    axes[1].plot(epochs, va_auc, label="Validation ROC-AUC", color="#D97706", linewidth=1.8)
    axes[1].axvline(best_epoch, linestyle="--", color="#374151", linewidth=1.1, label=f"Best epoch ({best_epoch})")
    axes[1].set_xlabel("Epoch", fontsize=9.5)
    axes[1].set_ylabel("ROC-AUC", fontsize=9.5)
    axes[1].set_title("Small CNN ROC-AUC vs Epoch", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_tradeoff(
    lbp_res: Dict[str, Any],
    cnn_res: Dict[str, Any],
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    thresholds = np.linspace(0.05, 0.95, 91)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    for ax, res in zip(axes, [lbp_res, cnn_res]):
        sens_list, spec_list = [], []
        probs = res["test_probs"]
        for t in thresholds:
            m = compute_binary_metrics(y_test, probs, float(t))
            sens_list.append(m["sensitivity"])
            spec_list.append(m["specificity"])
        ax.plot(thresholds, sens_list, color="#B22222", linewidth=2.0, label="Sensitivity (Malignant Recall)")
        ax.plot(thresholds, spec_list, color="#0F6270", linewidth=2.0, label="Specificity (Benign/Normal Recall)")
        ax.axvline(res["tau_youden"], color="#111827", linestyle="--", linewidth=1.3, label=f"Val Youden τ*={res['tau_youden']:.3f}")
        ax.axvline(0.50, color="#6B7280", linestyle=":", linewidth=1.2, label="Default τ=0.50")
        ax.axvline(res["tau_screen"], color="#7C3AED", linestyle="-.", linewidth=1.2, label=f"Val ≥90% Sens τ={res['tau_screen']:.3f}")
        ax.set_xlabel("Decision Threshold τ on P(Malignant)", fontsize=9.5)
        ax.set_ylabel("Score", fontsize=9.5)
        ax.set_ylim(-0.02, 1.03)
        ax.set_title(res["short_label"], fontsize=10, fontweight="bold")
        ax.legend(loc="lower left", fontsize=7.6)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_failure_cases(
    test_images: np.ndarray,
    failure_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot up to 6 concrete failure cases (3 False Negatives + 3 False Positives)."""
    fn_df = failure_df[failure_df["true_label"] == 1].head(3)
    fp_df = failure_df[failure_df["true_label"] == 0].head(3)
    selected = pd.concat([fn_df, fp_df], axis=0)
    if len(selected) == 0:
        return

    n_cols = min(3, max(len(fn_df), len(fp_df)))
    fig, axes = plt.subplots(2, max(n_cols, 1), figsize=(11.5, 6.2), dpi=300)
    if n_cols == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for r_idx, sub_df in enumerate([fn_df, fp_df]):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(sub_df):
                ax.axis("off")
                continue
            row = sub_df.iloc[c_idx]
            t_idx = int(row["test_index"])
            img = test_images[t_idx]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            true_str = CLASS_NAMES[int(row["true_label"])]
            err_tag = "False Neg." if int(row["true_label"]) == 1 else "False Pos."
            ax.set_title(
                f"test #{t_idx} | True: {true_str} ({err_tag})\n"
                f"LBP+SVM p={row['lbp_svm_prob']:.2f} ({row['lbp_svm_err']}) | "
                f"CNN p={row['cnn_prob']:.2f} ({row['cnn_err']})",
                fontsize=8.2,
            )

    fig.suptitle("Representative Test-Set Misclassifications (BreastMNIST Test Split)", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_breastmnist(RAW_NPZ_PATH, auto_download=False)
    X_train_img, y_train = dataset["train_images"], dataset["train_labels"]
    X_val_img, y_val = dataset["val_images"], dataset["val_labels"]
    X_test_img, y_test = dataset["test_images"], dataset["test_labels"]

    # Load all trained models
    single_bundle = _load_pickle(MODELS_DIR / "baseline_single_lbp_svm.pkl")
    knn_bundle = _load_pickle(MODELS_DIR / "baseline_chi2_knn.pkl")
    global_bundle = _load_pickle(MODELS_DIR / "global_3radius_lbp_svm.pkl")
    main_bundle = _load_pickle(MODELS_DIR / "main_lbp_svm.pkl")
    cnn_ckpt = torch.load(MODELS_DIR / "small_cnn.pt", map_location="cpu", weights_only=False)

    same_global_and_main = (
        tuple(global_bundle["scales"]) == tuple(main_bundle["scales"])
        and tuple(global_bundle["grid"]) == tuple(main_bundle["grid"])
    )

    specs = [
        ("baseline_single_lbp", "Single LBP (8,1) + SVM", single_bundle, COLORS["single_lbp"], ":", 1.6),
        ("baseline_chi2_knn", "3-Radius LBP + χ² k-NN", knn_bundle, COLORS["chi2_knn"], "-.", 1.6),
    ]
    if not same_global_and_main:
        specs.append(
            ("global_3radius_lbp", "3-Radius LBP (Global) + SVM", global_bundle, COLORS["global_lbp"], "--", 1.8)
        )
    main_label = (
        "3-Radius LBP (Grid) + SVM" if tuple(main_bundle["grid"]) != (1, 1) else "3-Radius LBP + SVM"
    )
    specs.append(("main_lbp_svm", main_label, main_bundle, COLORS["main_lbp"], "-", 2.3))

    model_results: List[Dict[str, Any]] = []
    for key, short_label, bundle, color, ls, lw in specs:
        scales = bundle["scales"]
        grid = bundle["grid"]
        model = bundle["model"]

        X_va = extract_multiscale_lbp_features(X_val_img, scales=scales, grid=grid)
        t0 = time.perf_counter()
        X_te = extract_multiscale_lbp_features(X_test_img, scales=scales, grid=grid)
        val_probs = model.predict_proba(X_va)[:, 1]
        test_probs = model.predict_proba(X_te)[:, 1]
        infer_ms = (time.perf_counter() - t0) * 1000.0 / len(y_test)

        tau_youden = select_youden_threshold(y_val, val_probs)
        tau_screen = select_screening_threshold(y_val, val_probs, target_sensitivity=0.90)

        val_auc = float(roc_auc_score(y_val, val_probs))
        test_auc = float(roc_auc_score(y_test, test_probs))
        ci_lo, ci_hi = bootstrap_auc_ci(y_test, test_probs, n_boot=1000, seed=SEED)

        model_results.append(
            {
                "key": key,
                "short_label": short_label,
                "full_name": bundle["name"],
                "scales": [list(s) for s in scales],
                "grid": list(grid),
                "feature_dim": int(bundle["feature_dim"]),
                "train_cv_auc": round(float(bundle["train_cv_auc"]), 4),
                "val_auc": round(val_auc, 4),
                "test_auc": round(test_auc, 4),
                "test_auc_ci": [round(ci_lo, 4), round(ci_hi, 4)],
                "tau_youden": round(tau_youden, 4),
                "tau_screen": round(tau_screen, 4),
                "val_metrics_youden": compute_binary_metrics(y_val, val_probs, tau_youden),
                "test_metrics_youden": compute_binary_metrics(y_test, test_probs, tau_youden),
                "test_metrics_default": compute_binary_metrics(y_test, test_probs, 0.50),
                "test_metrics_screen": compute_binary_metrics(y_test, test_probs, tau_screen),
                "infer_ms_per_img": round(infer_ms, 2),
                "test_probs": test_probs,
                "color": color,
                "linestyle": ls,
                "linewidth": lw,
            }
        )

    # Evaluate Small CNN
    cnn_val_probs, _ = predict_cnn_probs(cnn_ckpt, X_val_img)
    cnn_test_probs, cnn_infer_sec = predict_cnn_probs(cnn_ckpt, X_test_img)
    cnn_infer_ms = cnn_infer_sec * 1000.0 / len(y_test)

    cnn_tau_youden = select_youden_threshold(y_val, cnn_val_probs)
    cnn_tau_screen = select_screening_threshold(y_val, cnn_val_probs, target_sensitivity=0.90)
    cnn_val_auc = float(roc_auc_score(y_val, cnn_val_probs))
    cnn_test_auc = float(roc_auc_score(y_test, cnn_test_probs))
    cnn_ci_lo, cnn_ci_hi = bootstrap_auc_ci(y_test, cnn_test_probs, n_boot=1000, seed=SEED)

    cnn_result = {
        "key": "small_cnn",
        "short_label": "Small CNN (4 blocks)",
        "full_name": f"Small CNN ({cnn_ckpt['total_params']:,} params, from scratch)",
        "scales": None,
        "grid": None,
        "feature_dim": int(cnn_ckpt["total_params"]),
        "train_cv_auc": None,
        "val_auc": round(cnn_val_auc, 4),
        "test_auc": round(cnn_test_auc, 4),
        "test_auc_ci": [round(cnn_ci_lo, 4), round(cnn_ci_hi, 4)],
        "tau_youden": round(cnn_tau_youden, 4),
        "tau_screen": round(cnn_tau_screen, 4),
        "val_metrics_youden": compute_binary_metrics(y_val, cnn_val_probs, cnn_tau_youden),
        "test_metrics_youden": compute_binary_metrics(y_test, cnn_test_probs, cnn_tau_youden),
        "test_metrics_default": compute_binary_metrics(y_test, cnn_test_probs, 0.50),
        "test_metrics_screen": compute_binary_metrics(y_test, cnn_test_probs, cnn_tau_screen),
        "infer_ms_per_img": round(cnn_infer_ms, 2),
        "test_probs": cnn_test_probs,
        "color": COLORS["cnn"],
        "linestyle": "-",
        "linewidth": 2.3,
        "best_epoch": int(cnn_ckpt["best_epoch"]),
        "total_params": int(cnn_ckpt["total_params"]),
    }
    model_results.append(cnn_result)

    # Save main test comparison CSV
    summary_rows = []
    threshold_rows = []
    for item in model_results:
        tm = item["test_metrics_youden"]
        summary_rows.append(
            {
                "model": item["short_label"],
                "val_auc": item["val_auc"],
                "test_auc": item["test_auc"],
                "auc_95ci": f"[{item['test_auc_ci'][0]:.3f}, {item['test_auc_ci'][1]:.3f}]",
                "chosen_threshold": item["tau_youden"],
                "sensitivity": tm["sensitivity"],
                "specificity": tm["specificity"],
                "balanced_accuracy": tm["balanced_accuracy"],
                "f1": tm["f1"],
                "accuracy": tm["accuracy"],
                "tn": tm["tn"],
                "fp": tm["fp"],
                "fn": tm["fn"],
                "tp": tm["tp"],
                "infer_ms_per_img": item["infer_ms_per_img"],
            }
        )
        for op_name, m_key in (
            ("Default (0.50)", "test_metrics_default"),
            ("Val Youden-J*", "test_metrics_youden"),
            ("Val Screen (>=90% Sens)", "test_metrics_screen"),
        ):
            opm = item[m_key]
            threshold_rows.append(
                {
                    "model": item["short_label"],
                    "operating_point": op_name,
                    "threshold": opm["threshold"],
                    "sensitivity": opm["sensitivity"],
                    "specificity": opm["specificity"],
                    "balanced_accuracy": opm["balanced_accuracy"],
                    "f1": opm["f1"],
                    "accuracy": opm["accuracy"],
                    "tn": opm["tn"],
                    "fp": opm["fp"],
                    "fn": opm["fn"],
                    "tp": opm["tp"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(RESULTS_DIR / "threshold_comparison.csv", index=False)

    # Failure cases comparison between main LBP+SVM and Small CNN
    main_lbp_res = next(r for r in model_results if r["key"] == "main_lbp_svm")
    lbp_preds = (main_lbp_res["test_probs"] >= main_lbp_res["tau_youden"]).astype(np.int64)
    cnn_preds = (cnn_result["test_probs"] >= cnn_result["tau_youden"]).astype(np.int64)

    fail_rows = []
    for idx in range(len(y_test)):
        yt = int(y_test[idx])
        lp = int(lbp_preds[idx])
        cp = int(cnn_preds[idx])
        if lp != yt or cp != yt:
            fail_rows.append(
                {
                    "test_index": idx,
                    "true_label": yt,
                    "true_class": CLASS_NAMES[yt],
                    "lbp_svm_prob": round(float(main_lbp_res["test_probs"][idx]), 4),
                    "lbp_svm_pred": lp,
                    "lbp_svm_err": "OK" if lp == yt else ("FN" if yt == 1 else "FP"),
                    "cnn_prob": round(float(cnn_result["test_probs"][idx]), 4),
                    "cnn_pred": cp,
                    "cnn_err": "OK" if cp == yt else ("FN" if yt == 1 else "FP"),
                    "both_wrong": bool((lp != yt) and (cp != yt)),
                    "img_mean": round(float(X_test_img[idx].mean()), 2),
                    "img_std": round(float(X_test_img[idx].std()), 2),
                }
            )
    failure_df = pd.DataFrame(fail_rows)
    if not failure_df.empty:
        failure_df = failure_df.sort_values(
            by=["both_wrong", "lbp_svm_err"], ascending=[False, True]
        ).reset_index(drop=True)
    failure_df.to_csv(RESULTS_DIR / "failure_cases.csv", index=False)

    # Generate all visualizations
    mean_chi2 = plot_lbp_visualization(
        X_train_img, y_train, RESULTS_DIR / "lbp_visualization.png"
    )
    plot_roc_curves(model_results, y_test, RESULTS_DIR / "roc_curves.png")
    plot_confusion_matrices_pair(
        main_lbp_res, cnn_result, RESULTS_DIR / "confusion_matrices.png"
    )
    plot_report_main_figure(
        model_results, main_lbp_res, cnn_result, y_test, RESULTS_DIR / "report_main_figure.png"
    )
    plot_cnn_training_curves(
        RESULTS_DIR / "cnn_history.json",
        best_epoch=cnn_result["best_epoch"],
        out_path=RESULTS_DIR / "cnn_training_curves.png",
    )
    plot_threshold_tradeoff(
        main_lbp_res, cnn_result, y_test, RESULTS_DIR / "threshold_tradeoff.png"
    )
    plot_failure_cases(X_test_img, failure_df, RESULTS_DIR / "failure_cases.png")

    # Serialize clean JSON summary (excluding raw numpy arrays)
    json_models = []
    for item in model_results:
        clean = {k: v for k, v in item.items() if k not in ("test_probs", "color", "linestyle", "linewidth")}
        json_models.append(clean)

    payload = {
        "class_mean_chi2_distance": round(mean_chi2, 6),
        "main_lbp_config": {
            "name": main_bundle["name"],
            "scales": [list(s) for s in main_bundle["scales"]],
            "grid": list(main_bundle["grid"]),
            "feature_dim": int(main_bundle["feature_dim"]),
            "kernel": main_bundle["kernel"],
            "C": main_bundle["C"],
            "gamma": str(main_bundle["gamma"]),
            "train_cv_auc": round(float(main_bundle["train_cv_auc"]), 4),
        },
        "global_3r_lbp_config": {
            "name": global_bundle["name"],
            "scales": [list(s) for s in global_bundle["scales"]],
            "grid": list(global_bundle["grid"]),
            "feature_dim": int(global_bundle["feature_dim"]),
            "kernel": global_bundle["kernel"],
            "C": global_bundle["C"],
            "gamma": str(global_bundle["gamma"]),
            "train_cv_auc": round(float(global_bundle["train_cv_auc"]), 4),
        },
        "models": json_models,
    }
    (RESULTS_DIR / "metrics_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    print("=== BreastMNIST Held-Out Test Evaluation (n=156) ===")
    print(summary_df.to_string(index=False))
    print("\nSaved all metrics and figures to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
