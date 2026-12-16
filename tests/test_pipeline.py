"""Unit and mathematical verification tests aligned with COM404 Lectures 7, 10, 11, and 13."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import (
    chi_square_distance,
    chi_square_distance_matrix,
    compute_lbp_riu2_map,
    descriptor_length,
    extract_lbp_descriptor,
    extract_multiscale_lbp_features,
    lbp_basic_pixel_patch,
    lbp_riu2_histogram,
)
from src.prepare_data import remap_clinical_labels


def test_lecture7_slide28_worked_example() -> None:
    """Verify exact Lecture 7 Slide 28 worked example (gc=90 -> code=69, U=6, ri=21, riu2=9)."""
    patch = np.array(
        [
            [54, 120, 36],
            [78, 90, 145],
            [12, 100, 88],
        ],
        dtype=np.float64,
    )
    res = lbp_basic_pixel_patch(patch)
    assert res["code"] == 69
    assert res["U"] == 6
    assert res["ri"] == 21
    assert res["riu2"] == 9


def test_lecture7_slide31_worked_example() -> None:
    """Verify exact Lecture 7 Slide 31 worked example (gc=50 -> code=193, U=2, ri=7, riu2=3)."""
    patch = np.array(
        [
            [30, 25, 20],
            [22, 50, 90],
            [28, 95, 100],
        ],
        dtype=np.float64,
    )
    # Wait: Slide 31 table: p=0 E=90, p=1 NE=30, p=2 N=25, p=3 NW=20, p=4 W=22, p=5 SW=28, p=6 S=95, p=7 SE=100
    patch_slide31 = np.array(
        [
            [20, 25, 30],
            [22, 50, 90],
            [28, 95, 100],
        ],
        dtype=np.float64,
    )
    res = lbp_basic_pixel_patch(patch_slide31)
    assert res["code"] == 193
    assert res["U"] == 2
    assert res["ri"] == 7
    assert res["riu2"] == 3


def test_lecture7_notes_q71_equality_convention() -> None:
    """Verify Course Notes Q7.1 (p. 64): s(gp - gc) = 1 when gp == gc."""
    patch = np.array(
        [
            [60, 75, 40],
            [30, 50, 55],
            [50, 20, 65],
        ],
        dtype=np.float64,
    )
    res = lbp_basic_pixel_patch(patch)
    assert res["code"] == 173
    assert res["U"] == 6
    assert res["ri"] == 91
    assert res["riu2"] == 9


def test_lecture7_circular_riu2_matches_q72_bilinear_interpolation() -> None:
    """Verify circular (8, 1) bilinear interpolation matches Course Notes Q7.2 (p. 65-66)."""
    # Q7.2 patch: center=50, E=70, N=40, NE=90, W=45, NW=35
    # Choose SW=55, S=60, SE=80 as shown in the Q7.2 diagram (p. 65)
    patch = np.array(
        [
            [35, 40, 90],
            [45, 50, 70],
            [55, 60, 80],
        ],
        dtype=np.float64,
    )
    # p=0 (E=70>=50)->1, p=1 (72.07>=50)->1, p=2 (N=40<50)->0, p=3 (39.39<50)->0,
    # p=4 (W=45<50)->0, p=5 (interp SW: 0.0858*50+0.2071*45+0.2071*60+0.5*55 = 53.54>=50)->1,
    # p=6 (S=60>=50)->1, p=7 (interp SE: >=50)->1
    # Bits p0..p7 = 1, 1, 0, 0, 0, 1, 1, 1 -> U=2, ones=5 -> riu2=5
    lmap = compute_lbp_riu2_map(patch, P=8, R=1)
    assert lmap.shape == (1, 1)
    assert int(lmap[0, 0]) == 5


def test_flat_image_gives_uniform_8_for_p8() -> None:
    """Verify s(0) = 1 makes constant patches yield riu2 == P without float rounding noise."""
    flat = np.full((32, 32), 127.0, dtype=np.float64)
    for P, R in ((8, 1), (16, 2), (24, 3)):
        lmap = compute_lbp_riu2_map(flat, P=P, R=R)
        assert np.all(lmap == P)


def test_monotonic_illumination_invariance() -> None:
    """Verify Lecture 7 Slide 32: affine gain/offset is exact under bilinear LBP; gamma is exact on grid pixels."""
    rng = np.random.default_rng(42)
    img = rng.integers(10, 200, size=(48, 48), dtype=np.uint8).astype(np.float64)

    # Affine gain + offset (commutes with bilinear interpolation -> 100% bit-identical)
    img_affine = 0.5 * img + 10.0
    for P, R in ((8, 1), (16, 2), (24, 3)):
        map_orig = compute_lbp_riu2_map(img, P=P, R=R)
        map_aff = compute_lbp_riu2_map(img_affine, P=P, R=R)
        assert np.array_equal(map_orig, map_aff)

    # Non-linear monotonic gamma: exact on uninterpolated cardinal pixels (P=4, R=1)
    # and near-identical (>98%) under bilinear interpolation (Jensen's inequality effect)
    img_gamma = 255.0 * np.power(img / 255.0, 0.7)
    assert np.array_equal(
        compute_lbp_riu2_map(img, P=4, R=1),
        compute_lbp_riu2_map(img_gamma, P=4, R=1),
    )
    m_orig = compute_lbp_riu2_map(img, P=8, R=1)
    m_gam = compute_lbp_riu2_map(img_gamma, P=8, R=1)
    assert np.mean(m_orig == m_gam) > 0.94
    h_orig = lbp_riu2_histogram(m_orig, P=8)
    h_gam = lbp_riu2_histogram(m_gam, P=8)
    assert chi_square_distance(h_orig, h_gam) < 5e-3


def test_rotation_invariance_90_degrees() -> None:
    """Verify exact 90/180/270-degree rotation invariance of global LBP riu2 histograms."""
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    scales = ((8, 1), (16, 2), (24, 3))
    h0 = extract_lbp_descriptor(img, scales=scales, grid=(1, 1))
    for k_rot in (1, 2, 3):
        img_rot = np.rot90(img, k=k_rot)
        hk = extract_lbp_descriptor(img_rot, scales=scales, grid=(1, 1))
        assert np.allclose(h0, hk, atol=1e-12)


def test_lecture7_notes_q75_chi_square_distance() -> None:
    """Verify Course Notes Q7.5 (p. 69): chi^2(q, r1)=0.00606, chi^2(q, r2)=0.1898."""
    q = np.array([0.05, 0.08, 0.06, 0.12, 0.20, 0.14, 0.09, 0.11, 0.07, 0.08])
    r1 = np.array([0.04, 0.07, 0.07, 0.13, 0.22, 0.13, 0.08, 0.12, 0.06, 0.08])
    r2 = np.array([0.10, 0.05, 0.04, 0.06, 0.10, 0.08, 0.07, 0.15, 0.20, 0.15])

    d1 = chi_square_distance(q, r1)
    d2 = chi_square_distance(q, r2)
    assert np.isclose(d1, 0.00606, atol=1e-4)
    assert np.isclose(d2, 0.1898, atol=1e-4)

    # Zero-bin skipping check
    a = np.array([0.0, 0.5, 0.5])
    b = np.array([0.0, 0.5, 0.5])
    assert chi_square_distance(a, b) == 0.0
    mat = chi_square_distance_matrix(np.vstack([q]), np.vstack([r1, r2]))
    assert np.allclose(mat[0], [d1, d2], atol=1e-12)


def test_descriptor_dimensions_and_normalization() -> None:
    """Verify 3-radius global (54-D) and spatial grid (216-D, 864-D) dimensions and unit sums."""
    scales = ((8, 1), (16, 2), (24, 3))
    assert descriptor_length(scales, (1, 1)) == 54
    assert descriptor_length(scales, (2, 2)) == 216
    assert descriptor_length(scales, (4, 4)) == 864

    batch = np.random.default_rng(0).integers(0, 256, size=(3, 128, 128), dtype=np.uint8)
    f_global = extract_multiscale_lbp_features(batch, scales=scales, grid=(1, 1))
    assert f_global.shape == (3, 54)
    # 3 scales, each normalized to 1.0 -> total sum = 3.0
    assert np.allclose(np.sum(f_global, axis=1), 3.0)

    f_grid = extract_multiscale_lbp_features(batch, scales=scales, grid=(2, 2))
    assert f_grid.shape == (3, 216)
    # 3 scales x 4 grid cells -> total sum = 12.0
    assert np.allclose(np.sum(f_grid, axis=1), 12.0)


def test_clinical_label_remapping_and_invalid_inputs() -> None:
    """Verify raw 0->1 (Malignant), raw 1->0 (Benign/Normal), and invalid input errors."""
    raw = np.array([0, 1, 0, 1, 1])
    mapped = remap_clinical_labels(raw)
    assert np.array_equal(mapped, np.array([1, 0, 1, 0, 0]))

    with pytest.raises(ValueError):
        remap_clinical_labels(np.array([0, 2]))
    with pytest.raises(ValueError):
        compute_lbp_riu2_map(np.zeros((10, 10, 3)), P=8, R=1)
    with pytest.raises(ValueError):
        compute_lbp_riu2_map(np.zeros((4, 4)), P=8, R=3)


def test_cnn_architecture_shapes_and_param_count() -> None:
    """Verify Lecture 13 SmallCNN forward shape and hand-calculated parameter count."""
    import torch
    from src.model import SmallCNN, cnn_architecture_table

    model = SmallCNN(num_classes=2, dropout=0.3)
    x = torch.randn(4, 1, 128, 128)
    out = model(x)
    assert out.shape == (4, 2)

    table = cnn_architecture_table(model, input_shape=(1, 128, 128))
    table_params = sum(row["params"] for row in table)
    actual_params = sum(p.numel() for p in model.parameters())
    assert table_params == actual_params == 60706


def test_svm_probability_output_and_chi2_knn() -> None:
    """Verify RBF SVM, chi^2-kernel SVM, and chi^2 k-NN output valid probability distributions."""
    from src.model import Chi2KNNClassifier, build_svm_pipeline

    rng = np.random.default_rng(123)
    X_neg = rng.dirichlet(np.ones(10) * 2.0, size=24)
    X_pos = rng.dirichlet(np.arange(1, 11, dtype=np.float64), size=24)
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * 24 + [1] * 24, dtype=np.int64)

    for clf in (
        build_svm_pipeline(kernel="rbf", C=1.0, gamma="scale", seed=42),
        build_svm_pipeline(kernel="chi2", C=1.0, gamma="scale", seed=42),
        Chi2KNNClassifier(n_neighbors=5, weights="distance"),
    ):
        clf.fit(X, y)
        probs = clf.predict_proba(X)
        assert probs.shape == (48, 2)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-7)


def test_threshold_selection_bounds() -> None:
    """Verify Lecture 10 Slide 6-7 binary confusion metrics and Youden-J threshold selection."""
    from src.evaluate import compute_binary_metrics, select_youden_threshold

    y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.int64)
    scores = np.array([0.99, 0.91, 0.85, 0.74, 0.70, 0.61, 0.55, 0.40], dtype=np.float64)

    tau = select_youden_threshold(y_true, scores)
    assert 0.0 < tau < 1.0
    m = compute_binary_metrics(y_true, scores, threshold=0.60)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (4, 2, 0, 2)
    assert m["sensitivity"] == 1.0
    assert m["specificity"] == 0.5

