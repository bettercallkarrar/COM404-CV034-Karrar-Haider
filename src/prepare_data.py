"""Dataset loading, clinical label remapping, integrity auditing, and sample visualization."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.download_data import compute_md5, download_breastmnist_128
from src.config import (
    BREASTMNIST_128_MD5,
    CLASS_NAMES,
    IMAGE_SIZE,
    RAW_NPZ_PATH,
    RESULTS_DIR,
    SEED,
)


def remap_clinical_labels(raw_labels: np.ndarray) -> np.ndarray:
    """Map raw BreastMNIST labels (0=malignant, 1=normal/benign) to clinical binary labels.

    Clinical convention:
        1 = Malignant (positive class for screening sensitivity)
        0 = Benign/Normal (negative class for screening specificity)
    """
    raw = np.asarray(raw_labels).reshape(-1)
    if not np.all(np.isin(raw, [0, 1])):
        raise ValueError(f"Expected binary labels in {{0, 1}}, got {np.unique(raw)}")
    return (raw == 0).astype(np.int64)


def _normalize_image_array(arr: np.ndarray, split_name: str) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3 or arr.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Unexpected {split_name} image shape {arr.shape}; "
            f"expected (N, {IMAGE_SIZE}, {IMAGE_SIZE})"
        )
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def load_breastmnist(
    npz_path: Path = RAW_NPZ_PATH,
    auto_download: bool = True,
) -> Dict[str, np.ndarray]:
    """Load the official BreastMNIST 128x128 train/val/test split with clinical labels."""
    npz_path = Path(npz_path)
    if not npz_path.exists():
        if not auto_download:
            raise FileNotFoundError(
                f"Dataset not found at {npz_path}. Run `python data/download_data.py` first."
            )
        download_breastmnist_128(output_path=npz_path)

    with np.load(npz_path) as data:
        required_keys = {
            "train_images",
            "train_labels",
            "val_images",
            "val_labels",
            "test_images",
            "test_labels",
        }
        missing = required_keys - set(data.files)
        if missing:
            raise KeyError(f"Missing keys in {npz_path}: {sorted(missing)}")

        train_images = _normalize_image_array(data["train_images"], "train")
        val_images = _normalize_image_array(data["val_images"], "val")
        test_images = _normalize_image_array(data["test_images"], "test")

        raw_train_labels = np.asarray(data["train_labels"]).reshape(-1).astype(np.int64)
        raw_val_labels = np.asarray(data["val_labels"]).reshape(-1).astype(np.int64)
        raw_test_labels = np.asarray(data["test_labels"]).reshape(-1).astype(np.int64)

    return {
        "train_images": train_images,
        "train_labels": remap_clinical_labels(raw_train_labels),
        "val_images": val_images,
        "val_labels": remap_clinical_labels(raw_val_labels),
        "test_images": test_images,
        "test_labels": remap_clinical_labels(raw_test_labels),
        "raw_train_labels": raw_train_labels,
        "raw_val_labels": raw_val_labels,
        "raw_test_labels": raw_test_labels,
    }


def _image_hashes(images: np.ndarray) -> list[str]:
    return [hashlib.md5(img.tobytes()).hexdigest() for img in images]


def audit_dataset(
    dataset: Dict[str, np.ndarray],
    npz_path: Path = RAW_NPZ_PATH,
) -> Dict[str, Any]:
    """Verify integrity, class counts, intensity statistics, and cross-split duplicates."""
    splits_summary: Dict[str, Any] = {}
    hashes_by_split: Dict[str, set[str]] = {}
    total_images = 0

    for split in ("train", "val", "test"):
        imgs = dataset[f"{split}_images"]
        labels = dataset[f"{split}_labels"]
        raw_labels = dataset[f"raw_{split}_labels"]

        if len(imgs) != len(labels):
            raise ValueError(f"{split}: image count ({len(imgs)}) != label count ({len(labels)})")
        if np.isnan(imgs).any():
            raise ValueError(f"{split}: NaN values detected in images")

        n_total = int(len(labels))
        n_malignant = int(np.sum(labels == 1))
        n_benign = int(np.sum(labels == 0))
        total_images += n_total

        h_list = _image_hashes(imgs)
        h_set = set(h_list)
        hashes_by_split[split] = h_set

        splits_summary[split] = {
            "n_images": n_total,
            "n_malignant": n_malignant,
            "n_benign_normal": n_benign,
            "malignant_ratio": round(n_malignant / n_total, 4),
            "raw_label_0_count": int(np.sum(raw_labels == 0)),
            "raw_label_1_count": int(np.sum(raw_labels == 1)),
            "unique_hashes": len(h_set),
            "within_split_duplicates": n_total - len(h_set),
            "pixel_min": int(imgs.min()),
            "pixel_max": int(imgs.max()),
            "pixel_mean": round(float(imgs.mean()), 2),
            "pixel_std": round(float(imgs.std()), 2),
        }

    train_val_overlap = len(hashes_by_split["train"] & hashes_by_split["val"])
    train_test_overlap = len(hashes_by_split["train"] & hashes_by_split["test"])
    val_test_overlap = len(hashes_by_split["val"] & hashes_by_split["test"])

    file_md5 = compute_md5(npz_path) if Path(npz_path).exists() else None

    return {
        "dataset": "BreastMNIST (MedMNIST v2+)",
        "resolution": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
        "total_images": total_images,
        "file_md5": file_md5,
        "expected_md5": BREASTMNIST_128_MD5,
        "md5_verified": file_md5 == BREASTMNIST_128_MD5,
        "label_mapping": {
            "clinical_0": CLASS_NAMES[0],
            "clinical_1": CLASS_NAMES[1],
            "remapping_rule": "y_clinical = 1 if y_raw == 0 (malignant) else 0 (normal/benign)",
        },
        "splits": splits_summary,
        "cross_split_exact_duplicates": {
            "train_val": train_val_overlap,
            "train_test": train_test_overlap,
            "val_test": val_test_overlap,
        },
    }


def save_sample_grid(
    dataset: Dict[str, np.ndarray],
    out_path: Path = RESULTS_DIR / "sample_images.png",
    n_per_class: int = 6,
    seed: int = SEED,
) -> Path:
    """Save a 2xN visual inspection grid of Malignant vs Benign/Normal training scans."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    imgs = dataset["train_images"]
    labels = dataset["train_labels"]

    mal_idx = rng.choice(np.where(labels == 1)[0], size=n_per_class, replace=False)
    ben_idx = rng.choice(np.where(labels == 0)[0], size=n_per_class, replace=False)

    fig, axes = plt.subplots(2, n_per_class, figsize=(12.5, 5.2), dpi=300)
    row_specs = [
        (0, mal_idx, "Malignant (y = 1)", "#B22222"),
        (1, ben_idx, "Benign / Normal (y = 0)", "#0F6270"),
    ]

    for row, indices, row_title, color in row_specs:
        for col, idx in enumerate(indices):
            ax = axes[row, col]
            img = imgs[idx]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(1.4)
            ax.set_title(
                f"train #{idx}\nμ={img.mean():.0f}, σ={img.std():.0f}",
                fontsize=8.5,
                pad=4,
                color="#222222",
            )
        axes[row, 0].set_ylabel(row_title, fontsize=10, fontweight="bold", color=color, labelpad=8)

    fig.suptitle(
        "BreastMNIST (128×128) — Representative Ultrasound Training Scans",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.03, hspace=0.36, wspace=0.12)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_breastmnist(RAW_NPZ_PATH, auto_download=True)
    summary = audit_dataset(dataset, RAW_NPZ_PATH)

    summary_path = RESULTS_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    sample_fig = save_sample_grid(dataset, RESULTS_DIR / "sample_images.png")

    print("=== BreastMNIST 128x128 Dataset Audit ===")
    print(f"Total images : {summary['total_images']} ({summary['resolution']})")
    print(f"MD5 verified : {summary['md5_verified']} ({summary['file_md5']})")
    for split, info in summary["splits"].items():
        print(
            f"  {split:<5s}: {info['n_images']:3d} imgs | "
            f"Malignant (y=1): {info['n_malignant']:3d} ({info['malignant_ratio']*100:4.1f}%) | "
            f"Benign/Normal (y=0): {info['n_benign_normal']:3d} | "
            f"μ={info['pixel_mean']:.1f}, σ={info['pixel_std']:.1f}"
        )
    print(f"Cross-split exact duplicates: {summary['cross_split_exact_duplicates']}")
    print(f"Saved summary : {summary_path}")
    print(f"Saved samples : {sample_fig}")


if __name__ == "__main__":
    main()
