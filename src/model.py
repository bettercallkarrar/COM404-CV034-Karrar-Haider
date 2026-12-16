"""Classification models aligned with COM404 Lectures 7, 11, and 13."""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import chi_square_distance_matrix


def set_all_seeds(seed: int = 42) -> None:
    """Fix all RNG seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


class Chi2KNNClassifier(BaseEstimator, ClassifierMixin):
    """k-Nearest Neighbour classifier using exact chi-square histogram distance (Lectures 7 & 11)."""

    def __init__(self, n_neighbors: int = 5, weights: str = "distance") -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Chi2KNNClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self.classes_ = np.unique(y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        dists = chi_square_distance_matrix(X_arr, self.X_train_)
        k = min(self.n_neighbors, self.X_train_.shape[0])
        nn_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
        nn_dists = np.take_along_axis(dists, nn_idx, axis=1)
        nn_labels = self.y_train_[nn_idx]

        n_classes = len(self.classes_)
        probs = np.zeros((X_arr.shape[0], n_classes), dtype=np.float64)
        if self.weights == "uniform":
            w = np.ones_like(nn_dists, dtype=np.float64)
        elif self.weights == "distance":
            w = 1.0 / np.maximum(nn_dists, 1e-8)
        else:
            raise ValueError(f"Unsupported weights='{self.weights}'; use 'uniform' or 'distance'")

        for c_idx, cls in enumerate(self.classes_):
            probs[:, c_idx] = np.sum(w * (nn_labels == cls), axis=1)

        row_sums = np.sum(probs, axis=1, keepdims=True)
        probs = np.divide(probs, row_sums, out=np.full_like(probs, 1.0 / n_classes), where=row_sums > 0)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class Chi2KernelSVM(BaseEstimator, ClassifierMixin):
    """SVM with exponential chi-square kernel K(h, k) = exp(-gamma * chi^2(h, k)) and Platt probability output."""

    def __init__(
        self,
        C: float = 1.0,
        gamma: Union[float, str] = "scale",
        class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
        random_state: int = 42,
        calibrate: bool = True,
    ) -> None:
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight
        self.random_state = random_state
        self.calibrate = calibrate

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Chi2KernelSVM":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        self.X_train_ = X_arr
        self.classes_ = np.unique(y_arr)

        dist_train = chi_square_distance_matrix(X_arr, X_arr)
        return self.fit_from_distance_matrix(dist_train, y_arr)

    def fit_from_distance_matrix(
        self, dist_train: np.ndarray, y: np.ndarray
    ) -> "Chi2KernelSVM":
        """Fit using a precomputed (N_train, N_train) chi-square distance matrix."""
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        self.classes_ = np.unique(y_arr)

        if self.gamma == "scale":
            triu = dist_train[np.triu_indices_from(dist_train, k=1)]
            mean_d = float(np.mean(triu)) if triu.size > 0 else 1.0
            self.gamma_value_ = 1.0 / max(mean_d, 1e-8)
        else:
            self.gamma_value_ = float(self.gamma)

        K_train = np.exp(-self.gamma_value_ * dist_train)
        base_svc = SVC(
            C=self.C,
            kernel="precomputed",
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        if self.calibrate:
            self.clf_ = CalibratedClassifierCV(
                base_svc, cv=5, method="sigmoid", ensemble=False
            )
            self.clf_.fit(K_train, y_arr)
        else:
            self.clf_ = base_svc.fit(K_train, y_arr)
        return self

    def _kernel_matrix(self, X: np.ndarray) -> np.ndarray:
        dist = chi_square_distance_matrix(np.asarray(X, dtype=np.float64), self.X_train_)
        return np.exp(-self.gamma_value_ * dist)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        K = self._kernel_matrix(X)
        if hasattr(self.clf_, "decision_function"):
            return self.clf_.decision_function(K)
        return self.clf_.predict_proba(K)[:, 1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self.clf_, "predict_proba"):
            raise RuntimeError("Chi2KernelSVM was fit with calibrate=False; no predict_proba.")
        return self.clf_.predict_proba(self._kernel_matrix(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf_.predict(self._kernel_matrix(X))


def build_svm_pipeline(
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: Union[float, str] = "scale",
    class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
    seed: int = 42,
    calibrate: bool = True,
) -> Union[Pipeline, Chi2KernelSVM]:
    """Create an SVM classifier with Platt-scaled probability output (CalibratedClassifierCV)."""
    if kernel == "chi2":
        return Chi2KernelSVM(
            C=C,
            gamma=gamma,
            class_weight=class_weight,
            random_state=seed,
            calibrate=calibrate,
        )
    if kernel not in ("linear", "rbf", "poly"):
        raise ValueError(f"Unsupported SVM kernel: {kernel}")

    svc_kwargs: Dict[str, Any] = {
        "kernel": kernel,
        "C": C,
        "class_weight": class_weight,
        "random_state": seed,
    }
    if kernel != "linear":
        svc_kwargs["gamma"] = gamma

    base_svc = SVC(**svc_kwargs)
    svm_step: Any = (
        CalibratedClassifierCV(base_svc, cv=5, method="sigmoid", ensemble=False)
        if calibrate
        else base_svc
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", svm_step),
    ])


class SmallCNN(nn.Module):
    """Compact 4-block CNN for 128x128 grayscale ultrasound classification (Lecture 13)."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.classifier(x)


def cnn_architecture_table(
    model: SmallCNN,
    input_shape: Tuple[int, int, int] = (1, 128, 128),
) -> List[Dict[str, Any]]:
    """Compute exact layer output sizes and parameter counts using Lecture 13 formulas."""
    c, h, w = input_shape
    rows: List[Dict[str, Any]] = []

    def _add_conv_block(name: str, seq: nn.Sequential, is_last: bool) -> None:
        nonlocal c, h, w
        conv = seq[0]
        k = conv.kernel_size[0]
        s = conv.stride[0]
        p = conv.padding[0]
        c_out = conv.out_channels
        h_out = (h + 2 * p - k) // s + 1
        w_out = (w + 2 * p - k) // s + 1
        conv_params = (k * k * c + 1) * c_out
        bn_params = 2 * c_out
        rows.append(
            {
                "layer": f"{name}.conv (3x3, S={s}, P={p}) + BN + ReLU",
                "output_shape": f"{h_out}x{w_out}x{c_out}",
                "params": conv_params + bn_params,
                "formula": f"({k}*{k}*{c}+1)*{c_out} + 2*{c_out}",
            }
        )
        c, h, w = c_out, h_out, w_out
        if not is_last:
            h //= 2
            w //= 2
            rows.append(
                {
                    "layer": f"{name}.maxpool (2x2, S=2)",
                    "output_shape": f"{h}x{w}x{c}",
                    "params": 0,
                    "formula": "0",
                }
            )
        else:
            h, w = 1, 1
            rows.append(
                {
                    "layer": f"{name}.global_avg_pool (16x16 -> 1x1)",
                    "output_shape": f"1x1x{c}",
                    "params": 0,
                    "formula": "0",
                }
            )

    _add_conv_block("block1", model.block1, is_last=False)
    _add_conv_block("block2", model.block2, is_last=False)
    _add_conv_block("block3", model.block3, is_last=False)
    _add_conv_block("block4", model.block4, is_last=True)

    fc = model.classifier[2]
    fc_params = (fc.in_features + 1) * fc.out_features
    rows.append(
        {
            "layer": f"classifier.dropout({model.classifier[1].p}) + linear({fc.in_features}->{fc.out_features})",
            "output_shape": f"{fc.out_features}",
            "params": fc_params,
            "formula": f"({fc.in_features}+1)*{fc.out_features}",
        }
    )
    return rows
