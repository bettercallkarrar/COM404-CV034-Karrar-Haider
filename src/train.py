"""Train all baselines, multi-scale 3-radius LBP+SVM models, and Small CNN without test leakage."""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    MODELS_DIR,
    PRIMARY_LBP_SCALES,
    RAW_NPZ_PATH,
    RESULTS_DIR,
    SEED,
    SINGLE_LBP_SCALES,
    WIDER_LBP_SCALES,
)
from src.features import (
    chi_square_distance_matrix,
    compute_lbp_riu2_map,
    descriptor_length,
    lbp_riu2_histogram,
)
from src.model import (
    Chi2KNNClassifier,
    SmallCNN,
    build_svm_pipeline,
    cnn_architecture_table,
    set_all_seeds,
)
from src.prepare_data import load_breastmnist


def _format_scales(scales: Sequence[Tuple[int, float]]) -> str:
    return "+".join(f"({P},{R})" for P, R in scales)


def _extract_cached_features(
    images: np.ndarray,
    scales: Sequence[Tuple[int, float]],
    grid: Tuple[int, int],
    map_cache: Dict[Tuple[str, int, float], List[np.ndarray]],
    split_tag: str,
) -> np.ndarray:
    """Compute LBP maps once per (split, P, R) and aggregate histograms for any grid."""
    n_imgs = len(images)
    dim = descriptor_length(scales, grid)
    out = np.empty((n_imgs, dim), dtype=np.float64)

    scale_maps: List[Tuple[int, List[np.ndarray]]] = []
    for P, R in scales:
        key = (split_tag, P, R)
        if key not in map_cache:
            map_cache[key] = [compute_lbp_riu2_map(img, P=P, R=R) for img in images]
        scale_maps.append((P, map_cache[key]))

    for i in range(n_imgs):
        parts = [
            lbp_riu2_histogram(maps[i], P=P, grid=grid, normalize=True)
            for P, maps in scale_maps
        ]
        out[i] = np.concatenate(parts, axis=0)
    return out


def _cv_mean_auc_standard_svm(
    X: np.ndarray,
    y: np.ndarray,
    kernel: str,
    C: float,
    gamma: Any,
    cv: StratifiedKFold,
    seed: int,
) -> float:
    """Fast 5-fold mean ROC-AUC using decision_function (monotone with Platt scaling)."""
    fold_aucs = []
    for tr_idx, va_idx in cv.split(X, y):
        clf = build_svm_pipeline(
            kernel=kernel, C=C, gamma=gamma, class_weight="balanced", seed=seed, calibrate=False
        )
        clf.fit(X[tr_idx], y[tr_idx])
        scores = clf.decision_function(X[va_idx])
        fold_aucs.append(float(roc_auc_score(y[va_idx], scores)))
    return float(np.mean(fold_aucs))


def _cv_mean_auc_chi2_svm(
    dist_train_full: np.ndarray,
    y: np.ndarray,
    C: float,
    gamma: Any,
    cv: StratifiedKFold,
    seed: int,
) -> float:
    """Fast 5-fold mean ROC-AUC using a precomputed training chi-square distance matrix."""
    fold_aucs = []
    for tr_idx, va_idx in cv.split(dist_train_full, y):
        d_tr = dist_train_full[np.ix_(tr_idx, tr_idx)]
        d_va = dist_train_full[np.ix_(va_idx, tr_idx)]
        if gamma == "scale":
            triu = d_tr[np.triu_indices_from(d_tr, k=1)]
            mean_d = float(np.mean(triu)) if triu.size > 0 else 1.0
            gamma_val = 1.0 / max(mean_d, 1e-8)
        else:
            gamma_val = float(gamma)

        K_tr = np.exp(-gamma_val * d_tr)
        K_va = np.exp(-gamma_val * d_va)
        svc = SVC(C=C, kernel="precomputed", class_weight="balanced", random_state=seed)
        svc.fit(K_tr, y[tr_idx])
        scores = svc.decision_function(K_va)
        fold_aucs.append(float(roc_auc_score(y[va_idx], scores)))
    return float(np.mean(fold_aucs))


def tune_svm_on_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    kernels: Sequence[str] = ("linear", "rbf", "chi2"),
    seed: int = SEED,
) -> Dict[str, Any]:
    """Tune SVM kernel & hyperparameters via 5-fold CV on train; refit calibrated SVM."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    candidates: List[Dict[str, Any]] = []

    dist_train_full = (
        chi_square_distance_matrix(X_train, X_train) if "chi2" in kernels else None
    )

    for kernel in kernels:
        if kernel == "linear":
            for c in (0.05, 0.1, 0.5, 1.0, 3.0, 10.0):
                cv_auc = _cv_mean_auc_standard_svm(X_train, y_train, "linear", c, "scale", cv, seed)
                candidates.append({"kernel": "linear", "C": c, "gamma": "scale", "cv_auc": cv_auc})
        elif kernel == "rbf":
            for c in (0.1, 0.5, 1.0, 3.0, 10.0, 30.0):
                for g in ("scale", 0.01, 0.05, 0.1):
                    cv_auc = _cv_mean_auc_standard_svm(X_train, y_train, "rbf", c, g, cv, seed)
                    candidates.append({"kernel": "rbf", "C": c, "gamma": g, "cv_auc": cv_auc})
        elif kernel == "chi2":
            assert dist_train_full is not None
            for c in (0.1, 0.5, 1.0, 3.0, 10.0, 30.0):
                for g in ("scale", 0.5, 1.0, 2.0, 5.0):
                    cv_auc = _cv_mean_auc_chi2_svm(dist_train_full, y_train, c, g, cv, seed)
                    candidates.append({"kernel": "chi2", "C": c, "gamma": g, "cv_auc": cv_auc})
        else:
            raise ValueError(f"Unsupported kernel: {kernel}")

    best_cfg = max(candidates, key=lambda d: d["cv_auc"])
    best_model = build_svm_pipeline(
        kernel=best_cfg["kernel"],
        C=best_cfg["C"],
        gamma=best_cfg["gamma"],
        class_weight="balanced",
        seed=seed,
        calibrate=True,
    )
    t0 = time.perf_counter()
    best_model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    val_probs = best_model.predict_proba(X_val)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_probs))

    return {
        "model": best_model,
        "kernel": best_cfg["kernel"],
        "C": best_cfg["C"],
        "gamma": best_cfg["gamma"],
        "train_cv_auc": float(best_cfg["cv_auc"]),
        "val_auc": val_auc,
        "fit_seconds": fit_seconds,
    }


def tune_chi2_knn_on_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Tune Lecture 7/11 chi-square k-NN strictly via 5-fold CV on training split."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    candidates: List[Dict[str, Any]] = []
    for k in (3, 5, 7, 9, 11, 15):
        for w in ("distance", "uniform"):
            fold_aucs = []
            for tr_idx, va_idx in cv.split(X_train, y_train):
                clf = Chi2KNNClassifier(n_neighbors=k, weights=w)
                clf.fit(X_train[tr_idx], y_train[tr_idx])
                probs = clf.predict_proba(X_train[va_idx])[:, 1]
                fold_aucs.append(float(roc_auc_score(y_train[va_idx], probs)))
            candidates.append(
                {"n_neighbors": k, "weights": w, "cv_auc": float(np.mean(fold_aucs))}
            )

    best_cfg = max(candidates, key=lambda d: d["cv_auc"])
    model = Chi2KNNClassifier(
        n_neighbors=best_cfg["n_neighbors"],
        weights=best_cfg["weights"],
    )
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0
    val_probs = model.predict_proba(X_val)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_probs))

    return {
        "model": model,
        "n_neighbors": best_cfg["n_neighbors"],
        "weights": best_cfg["weights"],
        "train_cv_auc": float(best_cfg["cv_auc"]),
        "val_auc": val_auc,
        "fit_seconds": fit_seconds,
    }


class UltrasoundDataset(Dataset):
    """PyTorch Dataset applying train-only augmentation and train-computed normalization."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        mean: float,
        std: float,
        augment: bool = False,
        seed: int = SEED,
    ) -> None:
        self.images = images
        self.labels = labels.astype(np.int64)
        self.mean = float(mean)
        self.std = float(std)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def _augment_pil(self, img_u8: np.ndarray) -> np.ndarray:
        pil_img = Image.fromarray(img_u8, mode="L")
        if self.rng.random() < 0.5:
            pil_img = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
        angle = float(self.rng.uniform(-10.0, 10.0))
        dx = float(self.rng.uniform(-6.0, 6.0))
        dy = float(self.rng.uniform(-6.0, 6.0))
        pil_img = pil_img.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            translate=(dx, dy),
            fillcolor=0,
        )
        arr = np.asarray(pil_img, dtype=np.float32)
        gain = float(self.rng.uniform(0.90, 1.10))
        bias = float(self.rng.uniform(-10.0, 10.0))
        arr = np.clip(arr * gain + bias, 0.0, 255.0)
        return arr / 255.0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        if self.augment:
            arr = self._augment_pil(img)
        else:
            arr = img.astype(np.float32) / 255.0
        norm = (arr - self.mean) / self.std
        tensor = torch.from_numpy(norm).unsqueeze(0).to(torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label


def train_small_cnn(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    val_images: np.ndarray,
    val_labels: np.ndarray,
    seed: int = SEED,
    max_epochs: int = 55,
    patience: int = 16,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Dict[str, Any]:
    """Train SmallCNN from scratch with class weighting and validation early stopping."""
    set_all_seeds(seed)
    device = torch.device("cpu")

    train_float = train_images.astype(np.float32) / 255.0
    train_mean = float(np.mean(train_float))
    train_std = max(float(np.std(train_float)), 1e-6)

    train_ds = UltrasoundDataset(
        train_images, train_labels, mean=train_mean, std=train_std, augment=True, seed=seed
    )
    train_eval_ds = UltrasoundDataset(
        train_images, train_labels, mean=train_mean, std=train_std, augment=False, seed=seed
    )
    val_ds = UltrasoundDataset(
        val_images, val_labels, mean=train_mean, std=train_std, augment=False, seed=seed
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=64, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    weights = len(train_labels) / (2.0 * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model = SmallCNN(num_classes=2, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-5
    )

    history: List[Dict[str, float]] = []
    best_val_auc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    epochs_no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            tr_probs, tr_targets = [], []
            for xb, yb in train_eval_loader:
                probs = torch.softmax(model(xb.to(device)), dim=1)[:, 1]
                tr_probs.append(probs.cpu().numpy())
                tr_targets.append(yb.numpy())
            tr_auc = float(roc_auc_score(np.concatenate(tr_targets), np.concatenate(tr_probs)))

            val_loss_sum = 0.0
            val_seen = 0
            val_probs, val_targets = [], []
            for xb, yb in val_loader:
                logits = model(xb.to(device))
                vloss = criterion(logits, yb.to(device))
                val_loss_sum += float(vloss.item()) * len(yb)
                val_seen += len(yb)
                probs = torch.softmax(logits, dim=1)[:, 1]
                val_probs.append(probs.cpu().numpy())
                val_targets.append(yb.numpy())
            val_loss = val_loss_sum / max(val_seen, 1)
            val_auc = float(roc_auc_score(np.concatenate(val_targets), np.concatenate(val_probs)))

        train_loss = running_loss / max(n_seen, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_auc": tr_auc,
                "val_auc": val_auc,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        improved = (val_auc > best_val_auc + 1e-4) or (
            abs(val_auc - best_val_auc) <= 1e-4 and val_loss < best_val_loss
        )
        if improved:
            best_val_auc = val_auc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  [CNN Epoch {epoch:02d}/{max_epochs}] "
                f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                f"train_auc={tr_auc:.4f}, val_auc={val_auc:.4f}",
                flush=True,
            )
        if epochs_no_improve >= patience:
            print(
                f"  [CNN Early Stop] epoch={epoch}, best_epoch={best_epoch} (val_auc={best_val_auc:.4f})",
                flush=True,
            )
            break

    train_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    total_params = sum(p.numel() for p in model.parameters())

    return {
        "model": model,
        "state_dict": best_state,
        "train_mean": train_mean,
        "train_std": train_std,
        "class_weights": weights.tolist(),
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "best_val_loss": best_val_loss,
        "total_params": int(total_params),
        "train_seconds": train_seconds,
        "history": history,
    }


def _save_pickle_bundle(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f)


def main() -> None:
    set_all_seeds(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_breastmnist(RAW_NPZ_PATH, auto_download=True)
    X_train_img = dataset["train_images"]
    y_train = dataset["train_labels"]
    X_val_img = dataset["val_images"]
    y_val = dataset["val_labels"]

    print(
        f"Training strictly on train ({len(y_train)}) + val ({len(y_val)}); "
        f"test split untouched.",
        flush=True,
    )

    map_cache: Dict[Tuple[str, int, float], List[np.ndarray]] = {}

    # 1. Baseline 1: Single-scale LBP (8, 1) + SVM
    print("\n[1/4] Training Baseline 1: Single-scale LBP_riu2 (8,1) + SVM...", flush=True)
    t_feat = time.perf_counter()
    X_tr_single = _extract_cached_features(X_train_img, SINGLE_LBP_SCALES, (1, 1), map_cache, "train")
    X_va_single = _extract_cached_features(X_val_img, SINGLE_LBP_SCALES, (1, 1), map_cache, "val")
    single_feat_sec = time.perf_counter() - t_feat
    res_single = tune_svm_on_train(X_tr_single, y_train, X_va_single, y_val, seed=SEED)
    print(
        f"  Best Single LBP+SVM: kernel={res_single['kernel']}, C={res_single['C']}, "
        f"gamma={res_single['gamma']}, CV AUC={res_single['train_cv_auc']:.4f}, "
        f"Val AUC={res_single['val_auc']:.4f}",
        flush=True,
    )
    _save_pickle_bundle(
        MODELS_DIR / "baseline_single_lbp_svm.pkl",
        {
            "name": "Baseline: Single-Scale LBP (8,1) + SVM",
            "scales": SINGLE_LBP_SCALES,
            "grid": (1, 1),
            "feature_dim": X_tr_single.shape[1],
            "model": res_single["model"],
            "kernel": res_single["kernel"],
            "C": res_single["C"],
            "gamma": res_single["gamma"],
            "train_cv_auc": res_single["train_cv_auc"],
            "val_auc": res_single["val_auc"],
            "feature_seconds": single_feat_sec,
            "fit_seconds": res_single["fit_seconds"],
        },
    )

    # 2. Baseline 2: Multi-scale 3-radius LBP + chi^2 k-NN (Lecture 7 Slide 33)
    print("\n[2/4] Training Baseline 2: 3-radius LBP_riu2 + chi^2 k-NN...", flush=True)
    t_feat = time.perf_counter()
    X_tr_p3 = _extract_cached_features(X_train_img, PRIMARY_LBP_SCALES, (1, 1), map_cache, "train")
    X_va_p3 = _extract_cached_features(X_val_img, PRIMARY_LBP_SCALES, (1, 1), map_cache, "val")
    p3_feat_sec = time.perf_counter() - t_feat
    res_knn = tune_chi2_knn_on_train(X_tr_p3, y_train, X_va_p3, y_val, seed=SEED)
    print(
        f"  Best chi^2 k-NN: k={res_knn['n_neighbors']} ({res_knn['weights']}), "
        f"CV AUC={res_knn['train_cv_auc']:.4f}, Val AUC={res_knn['val_auc']:.4f}",
        flush=True,
    )
    _save_pickle_bundle(
        MODELS_DIR / "baseline_chi2_knn.pkl",
        {
            "name": "Baseline: 3-Radius LBP + Chi2 k-NN",
            "scales": PRIMARY_LBP_SCALES,
            "grid": (1, 1),
            "feature_dim": X_tr_p3.shape[1],
            "model": res_knn["model"],
            "n_neighbors": res_knn["n_neighbors"],
            "weights": res_knn["weights"],
            "train_cv_auc": res_knn["train_cv_auc"],
            "val_auc": res_knn["val_auc"],
            "feature_seconds": p3_feat_sec,
            "fit_seconds": res_knn["fit_seconds"],
        },
    )

    # 3. Main Method Ablation: Single-radius vs Multi-scale 3-radius LBP_riu2 + SVM
    print("\n[3/4] Running Main Method Ablation (scales x spatial grid x SVM kernel)...", flush=True)
    ablation_configs = [
        (((8, 1),), (1, 1), "Single-scale (8,1) global"),
        (((16, 2),), (1, 1), "Single-scale (16,2) global"),
        (((24, 3),), (1, 1), "Single-scale (24,3) global"),
        (PRIMARY_LBP_SCALES, (1, 1), "3-radius (8,1)+(16,2)+(24,3) global"),
        (PRIMARY_LBP_SCALES, (2, 2), "3-radius (8,1)+(16,2)+(24,3) 2x2 grid"),
        (PRIMARY_LBP_SCALES, (4, 4), "3-radius (8,1)+(16,2)+(24,3) 4x4 grid"),
        (WIDER_LBP_SCALES, (1, 1), "3-radius (8,1)+(16,3)+(24,5) global"),
        (WIDER_LBP_SCALES, (2, 2), "3-radius (8,1)+(16,3)+(24,5) 2x2 grid"),
        (WIDER_LBP_SCALES, (4, 4), "3-radius (8,1)+(16,3)+(24,5) 4x4 grid"),
    ]

    ablation_rows: List[Dict[str, Any]] = []
    three_radius_candidates: List[Dict[str, Any]] = []
    global_three_radius_candidates: List[Dict[str, Any]] = []

    for scales, grid, label in ablation_configs:
        t_feat = time.perf_counter()
        X_tr = _extract_cached_features(X_train_img, scales, grid, map_cache, "train")
        X_va = _extract_cached_features(X_val_img, scales, grid, map_cache, "val")
        feat_sec = time.perf_counter() - t_feat

        res = tune_svm_on_train(X_tr, y_train, X_va, y_val, seed=SEED)
        dim = descriptor_length(scales, grid)
        row = {
            "variant": label,
            "scales": _format_scales(scales),
            "n_radii": len(scales),
            "grid": f"{grid[0]}x{grid[1]}",
            "feature_dim": dim,
            "best_kernel": res["kernel"],
            "best_C": res["C"],
            "best_gamma": str(res["gamma"]),
            "train_cv_auc": round(res["train_cv_auc"], 4),
            "val_auc": round(res["val_auc"], 4),
            "mean_cv_val_auc": round(0.5 * (res["train_cv_auc"] + res["val_auc"]), 4),
            "feature_sec": round(feat_sec, 3),
            "fit_sec": round(res["fit_seconds"], 3),
        }
        ablation_rows.append(row)
        print(
            f"  {label:<38s} | dim={dim:3d} | {res['kernel']:<6s} C={res['C']:<4} "
            f"| CV={res['train_cv_auc']:.4f} | Val={res['val_auc']:.4f}",
            flush=True,
        )

        if len(scales) == 3:
            bundle = {
                "name": label,
                "scales": scales,
                "grid": grid,
                "feature_dim": dim,
                "model": res["model"],
                "kernel": res["kernel"],
                "C": res["C"],
                "gamma": res["gamma"],
                "train_cv_auc": res["train_cv_auc"],
                "val_auc": res["val_auc"],
                "feature_seconds": feat_sec,
                "fit_seconds": res["fit_seconds"],
            }
            three_radius_candidates.append(bundle)
            if grid == (1, 1):
                global_three_radius_candidates.append(bundle)

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(RESULTS_DIR / "ablation_val_results.csv", index=False)

    best_3r_overall = max(
        three_radius_candidates,
        key=lambda b: (0.5 * (b["train_cv_auc"] + b["val_auc"]), b["val_auc"]),
    )
    best_3r_global = max(
        global_three_radius_candidates,
        key=lambda b: (0.5 * (b["train_cv_auc"] + b["val_auc"]), b["val_auc"]),
    )

    print(
        f"\n  Selected Main 3-Radius LBP+SVM : {best_3r_overall['name']} "
        f"(CV={best_3r_overall['train_cv_auc']:.4f}, Val={best_3r_overall['val_auc']:.4f})",
        flush=True,
    )
    print(
        f"  Selected Global 3-Radius LBP+SVM: {best_3r_global['name']} "
        f"(CV={best_3r_global['train_cv_auc']:.4f}, Val={best_3r_global['val_auc']:.4f})",
        flush=True,
    )

    _save_pickle_bundle(MODELS_DIR / "main_lbp_svm.pkl", best_3r_overall)
    _save_pickle_bundle(MODELS_DIR / "global_3radius_lbp_svm.pkl", best_3r_global)

    # 4. Comparison Model: Small CNN trained from scratch (Lecture 13)
    print("\n[4/4] Training Comparison Model: Small CNN (4 conv blocks, from scratch)...", flush=True)
    cnn_res = train_small_cnn(X_train_img, y_train, X_val_img, y_val, seed=SEED)
    print(
        f"  Best Small CNN: epoch={cnn_res['best_epoch']}, params={cnn_res['total_params']:,}, "
        f"Val AUC={cnn_res['best_val_auc']:.4f}, Val Loss={cnn_res['best_val_loss']:.4f}, "
        f"time={cnn_res['train_seconds']:.1f}s",
        flush=True,
    )

    torch.save(
        {
            "state_dict": cnn_res["state_dict"],
            "train_mean": cnn_res["train_mean"],
            "train_std": cnn_res["train_std"],
            "class_weights": cnn_res["class_weights"],
            "best_epoch": cnn_res["best_epoch"],
            "best_val_auc": cnn_res["best_val_auc"],
            "best_val_loss": cnn_res["best_val_loss"],
            "total_params": cnn_res["total_params"],
            "train_seconds": cnn_res["train_seconds"],
        },
        MODELS_DIR / "small_cnn.pt",
    )

    arch_rows = cnn_architecture_table(cnn_res["model"])
    arch_df = pd.DataFrame(arch_rows)
    arch_df.to_csv(RESULTS_DIR / "cnn_architecture.csv", index=False)

    (RESULTS_DIR / "cnn_history.json").write_text(
        json.dumps(cnn_res["history"], indent=2), encoding="utf-8"
    )
    print("\nTraining completed successfully. Artifacts saved under models/ and results/.", flush=True)


if __name__ == "__main__":
    main()
