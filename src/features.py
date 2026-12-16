"""Local Binary Patterns (LBP) feature extraction and chi-square distance (Lecture 7).

Implements the exact mathematical definitions from COM404 Lecture 7:
  - Circular sampling x_p = c + R * (cos(2*pi*p/P), -sin(2*pi*p/P)) with bilinear interpolation
  - Uniformity measure U = sum |s_p - s_{(p+1) mod P}|
  - Rotation-invariant uniform mapping riu2 (P + 2 labels: 0..P for U <= 2, P+1 otherwise)
  - Multi-scale global and spatial-grid normalized histograms
  - Chi-square histogram distance chi^2(h, k) = sum_i (h_i - k_i)^2 / (h_i + k_i)
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np


def _validate_2d_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Input image is empty")
    return arr.astype(np.float64, copy=False)


def lbp_basic_pixel_patch(patch_3x3: np.ndarray) -> Dict[str, int]:
    """Compute basic 8-bit LBP, uniformity U, LBP^ri, and LBP^riu2 on a 3x3 patch.

    Follows Lecture 7 Slide 27-28 convention:
      p = 0 is East, then counter-clockwise: E, NE, N, NW, W, SW, S, SE.
    """
    patch = np.asarray(patch_3x3, dtype=np.float64)
    if patch.shape != (3, 3):
        raise ValueError(f"Expected a (3, 3) patch, got shape {patch.shape}")

    gc = patch[1, 1]
    # Order: E, NE, N, NW, W, SW, S, SE
    coords = ((1, 2), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0), (2, 1), (2, 2))
    bits = [1 if patch[r, c] >= gc else 0 for r, c in coords]

    code = sum(bit << p for p, bit in enumerate(bits))
    transitions = sum(abs(bits[p] - bits[(p + 1) % 8]) for p in range(8))

    # Minimum integer over all 8 circular bit rotations
    rotations = [
        ((code >> shift) | (code << (8 - shift))) & 0xFF for shift in range(8)
    ]
    ri = min(rotations)
    riu2 = sum(bits) if transitions <= 2 else 9

    return {
        "code": int(code),
        "U": int(transitions),
        "ri": int(ri),
        "riu2": int(riu2),
    }


def compute_lbp_riu2_map(image: np.ndarray, P: int, R: float) -> np.ndarray:
    """Compute the rotation-invariant uniform LBP^(riu2)_{P, R} label map.

    Args:
        image: 2D grayscale image of shape (H, W).
        P: Number of circular sampling points (e.g. 8, 16, 24).
        R: Sampling radius in pixels (e.g. 1, 2, 3).

    Returns:
        2D integer label map of shape (H - 2*pad, W - 2*pad) with values in [0, P + 1],
        where pad = ceil(R) excludes border pixels needing out-of-bounds extrapolation.
    """
    if P < 1:
        raise ValueError(f"P must be >= 1, got {P}")
    if R <= 0:
        raise ValueError(f"R must be > 0, got {R}")

    img = _validate_2d_image(image)
    h, w = img.shape
    pad = int(np.ceil(R))
    if h <= 2 * pad or w <= 2 * pad:
        raise ValueError(
            f"Image shape {(h, w)} is too small for radius R={R} (requires > {2 * pad})"
        )

    ys = np.arange(pad, h - pad, dtype=np.float64)[:, None]
    xs = np.arange(pad, w - pad, dtype=np.float64)[None, :]
    center = img[pad : h - pad, pad : w - pad]

    # Guard against 1e-15 bilinear rounding error on flat regions (g_p == g_c)
    tol = 1e-11 * max(1.0, float(np.max(np.abs(img))))

    bits = np.empty((P, h - 2 * pad, w - 2 * pad), dtype=np.uint8)
    for p in range(P):
        angle = 2.0 * np.pi * p / P
        dx = R * np.cos(angle)
        dy = -R * np.sin(angle)  # image y axis points downward (Lecture 7 Sec. 7.2)

        # Snap values within machine epsilon of an integer to exact integer offsets
        if abs(dx - round(dx)) < 1e-12:
            dx = float(round(dx))
        if abs(dy - round(dy)) < 1e-12:
            dy = float(round(dy))

        sample_x = xs + dx
        sample_y = ys + dy

        x0 = np.floor(sample_x).astype(np.intp)
        y0 = np.floor(sample_y).astype(np.intp)
        fx = sample_x - x0
        fy = sample_y - y0

        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)

        g00 = img[y0, x0]
        g10 = img[y0, x1]
        g01 = img[y1, x0]
        g11 = img[y1, x1]

        interp = (
            g00 * (1.0 - fx) * (1.0 - fy)
            + g10 * fx * (1.0 - fy)
            + g01 * (1.0 - fx) * fy
            + g11 * fx * fy
        )
        bits[p] = ((interp - center) >= -tol).astype(np.uint8)

    # Number of circular 0/1 transitions U = sum |s_p - s_{(p+1) mod P}|
    rolled = np.roll(bits, shift=-1, axis=0)
    transitions = np.sum(np.abs(bits.astype(np.int16) - rolled.astype(np.int16)), axis=0)
    ones_count = np.sum(bits, axis=0, dtype=np.int16)

    riu2_map = np.where(transitions <= 2, ones_count, P + 1).astype(np.uint8)
    return riu2_map


def lbp_riu2_histogram(
    lbp_map: np.ndarray,
    P: int,
    grid: Tuple[int, int] = (1, 1),
    normalize: bool = True,
) -> np.ndarray:
    """Compute a global (1x1) or spatial-grid (Gy x Gx) LBP^(riu2) histogram."""
    n_bins = P + 2
    gy, gx = grid
    if gy < 1 or gx < 1:
        raise ValueError(f"Grid dimensions must be >= 1, got {grid}")

    h, w = lbp_map.shape
    row_edges = np.linspace(0, h, gy + 1, dtype=int)
    col_edges = np.linspace(0, w, gx + 1, dtype=int)

    hist_parts = []
    for r in range(gy):
        for c in range(gx):
            cell = lbp_map[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            counts = np.bincount(cell.ravel(), minlength=n_bins)[:n_bins].astype(np.float64)
            if normalize:
                total = counts.sum()
                if total > 0:
                    counts /= total
            hist_parts.append(counts)

    return np.concatenate(hist_parts, axis=0)


def extract_lbp_descriptor(
    image: np.ndarray,
    scales: Sequence[Tuple[int, float]],
    grid: Tuple[int, int] = (1, 1),
) -> np.ndarray:
    """Extract concatenated multi-scale LBP^(riu2) histograms for one image."""
    scale_hists = []
    for P, R in scales:
        lbp_map = compute_lbp_riu2_map(image, P=P, R=R)
        hist = lbp_riu2_histogram(lbp_map, P=P, grid=grid, normalize=True)
        scale_hists.append(hist)
    return np.concatenate(scale_hists, axis=0)


def descriptor_length(
    scales: Sequence[Tuple[int, float]],
    grid: Tuple[int, int] = (1, 1),
) -> int:
    """Return total feature dimension for given (P, R) scales and spatial grid."""
    return int(grid[0] * grid[1] * sum(P + 2 for P, _ in scales))


def extract_multiscale_lbp_features(
    images: Iterable[np.ndarray],
    scales: Sequence[Tuple[int, float]],
    grid: Tuple[int, int] = (1, 1),
) -> np.ndarray:
    """Extract multi-scale LBP^(riu2) feature matrix of shape (N, D) for a collection of images."""
    img_arr = np.asarray(images)
    if img_arr.ndim == 4 and img_arr.shape[-1] == 1:
        img_arr = img_arr[..., 0]
    if img_arr.ndim != 3:
        raise ValueError(f"Expected batch of images (N, H, W), got shape {img_arr.shape}")

    n_images = img_arr.shape[0]
    dim = descriptor_length(scales, grid)
    features = np.empty((n_images, dim), dtype=np.float64)

    for idx in range(n_images):
        features[idx] = extract_lbp_descriptor(img_arr[idx], scales=scales, grid=grid)

    return features


def chi_square_distance(h: np.ndarray, k: np.ndarray) -> float:
    """Compute chi-square histogram distance (Lecture 7 Sec. 7.4):

        chi^2(h, k) = sum_i (h_i - k_i)^2 / (h_i + k_i)

    Bins where h_i + k_i == 0 are skipped.
    """
    h_arr = np.asarray(h, dtype=np.float64).ravel()
    k_arr = np.asarray(k, dtype=np.float64).ravel()
    if h_arr.shape != k_arr.shape:
        raise ValueError(f"Histogram shapes must match, got {h_arr.shape} vs {k_arr.shape}")
    denom = h_arr + k_arr
    mask = denom > 0.0
    if not np.any(mask):
        return 0.0
    diff = h_arr[mask] - k_arr[mask]
    return float(np.sum((diff * diff) / denom[mask]))


def chi_square_distance_matrix(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute pairwise chi-square distance matrix of shape (len(X), len(Y))."""
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)
    if X_arr.ndim != 2 or Y_arr.ndim != 2 or X_arr.shape[1] != Y_arr.shape[1]:
        raise ValueError(
            f"Expected 2D arrays with matching columns, got {X_arr.shape} and {Y_arr.shape}"
        )

    n_x, n_y = X_arr.shape[0], Y_arr.shape[0]
    dist = np.empty((n_x, n_y), dtype=np.float64)
    # Chunk along X to bound peak memory while staying fully vectorized
    chunk_size = 128
    for start in range(0, n_x, chunk_size):
        end = min(start + chunk_size, n_x)
        x_blk = X_arr[start:end, None, :]  # (C, 1, D)
        y_blk = Y_arr[None, :, :]          # (1, N_y, D)
        denom = x_blk + y_blk
        num = (x_blk - y_blk) ** 2
        ratio = np.divide(num, denom, out=np.zeros_like(denom), where=denom > 0.0)
        dist[start:end] = np.sum(ratio, axis=2)
    return dist
