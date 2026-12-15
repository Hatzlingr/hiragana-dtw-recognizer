"""Constrained 2D Dynamic Time Warping (DTW) for multi-stroke trajectories.

Primary backend: ``dtaidistance.dtw_ndim`` with Sakoe-Chiba band (``window=6``)
and compiled C-extension acceleration (``use_c=True`` when ``dtw_cc`` is
available). Automatically falls back to ``fastdtw`` + ``scipy`` Euclidean
distance if ``dtaidistance`` cannot be imported.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    from dtaidistance import dtw as _dtw
    from dtaidistance import dtw_ndim as _dtw_ndim

    ACTIVE_BACKEND = "dtaidistance"
    HAS_C_EXTENSION = getattr(_dtw, "dtw_cc", None) is not None
except ImportError:
    _dtw = None
    _dtw_ndim = None
    ACTIVE_BACKEND = "fastdtw"
    HAS_C_EXTENSION = False

try:
    from fastdtw import fastdtw as _fastdtw
    from scipy.spatial.distance import euclidean as _euclidean
except ImportError:
    _fastdtw = None
    _euclidean = None

DTW_WINDOW = 6


def _ensure_2d_contiguous(stroke: np.ndarray) -> np.ndarray:
    """Validate strict 2D ``(N, 2)`` shape and return a C-contiguous float64 array."""
    arr = np.asarray(stroke, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        raise ValueError(
            f"Stroke for DTW must be a non-empty 2D array of shape (N, 2); got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Stroke coordinates for DTW must be finite numbers.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def get_dtw_backend_info() -> dict[str, object]:
    """Return active DTW backend metadata for diagnostics and UI badges."""
    return {
        "backend": ACTIVE_BACKEND,
        "c_extension": HAS_C_EXTENSION,
        "default_window": DTW_WINDOW,
    }


def _stroke_dtw_dtaidistance(
    s1: np.ndarray,
    s2: np.ndarray,
    window: int,
    return_path: bool,
) -> float | tuple[float, list[tuple[int, int]]]:
    """Exact 2D DTW via ``dtaidistance.dtw_ndim`` normalized by ``sqrt(len(s1))``."""
    if _dtw_ndim is None or _dtw is None:
        raise RuntimeError("dtaidistance backend is not available.")

    norm_factor = float(np.sqrt(len(s1)))
    if not return_path:
        raw = _dtw_ndim.distance(s1, s2, window=window, use_c=HAS_C_EXTENSION)
        return float(raw / norm_factor)

    raw, paths = _dtw_ndim.warping_paths(s1, s2, window=window)
    path = [(int(i), int(j)) for i, j in _dtw.best_path(paths)]
    return float(raw / norm_factor), path


def _stroke_dtw_fastdtw(
    s1: np.ndarray,
    s2: np.ndarray,
    window: int,
    return_path: bool,
) -> float | tuple[float, list[tuple[int, int]]]:
    """Fallback 2D DTW via ``fastdtw`` normalized by warping path length."""
    if _fastdtw is None or _euclidean is None:
        raise RuntimeError("fastdtw fallback backend is not available.")

    raw, raw_path = _fastdtw(s1, s2, radius=window, dist=_euclidean)
    path = [(int(i), int(j)) for i, j in raw_path]
    norm_dist = float(raw / len(path))
    if return_path:
        return norm_dist, path
    return norm_dist


def compute_stroke_dtw(
    stroke_a: np.ndarray,
    stroke_b: np.ndarray,
    window: int = DTW_WINDOW,
    return_path: bool = False,
    backend: str | None = None,
) -> float | tuple[float, list[tuple[int, int]]]:
    """Compute length-normalized 2D DTW distance between two preprocessed strokes.

    Args:
        stroke_a: C-contiguous ``np.float64`` array of shape ``(N, 2)``.
        stroke_b: C-contiguous ``np.float64`` array of shape ``(N, 2)``.
        window: Sakoe-Chiba warping window radius (default ``6``).
        return_path: When ``True``, also return the optimal warping path as a
            list of ``(i, j)`` index pairs.
        backend: Optional override (``"dtaidistance"`` or ``"fastdtw"``). Uses
            ``ACTIVE_BACKEND`` when ``None``.

    Returns:
        Normalized DTW distance, or ``(distance, path)`` when ``return_path=True``.
    """
    s1 = _ensure_2d_contiguous(stroke_a)
    s2 = _ensure_2d_contiguous(stroke_b)

    selected = ACTIVE_BACKEND if backend is None else backend
    if selected == "dtaidistance":
        return _stroke_dtw_dtaidistance(s1, s2, window=window, return_path=return_path)
    if selected == "fastdtw":
        return _stroke_dtw_fastdtw(s1, s2, window=window, return_path=return_path)
    raise ValueError(f"Unsupported DTW backend: {selected!r}")


def compute_character_distance(
    strokes_a: Sequence[np.ndarray],
    strokes_b: Sequence[np.ndarray],
    window: int = DTW_WINDOW,
    backend: str | None = None,
) -> tuple[float, list[float]]:
    """Aggregate per-stroke 2D DTW distances across two equal-stroke characters.

    Args:
        strokes_a: Sequence of ``S`` preprocessed strokes ``(N, 2)``.
        strokes_b: Sequence of ``S`` preprocessed strokes ``(N, 2)``.
        window: Sakoe-Chiba warping window radius.
        backend: Optional DTW backend override.

    Returns:
        Tuple of ``(mean_distance, per_stroke_distances)``.
    """
    if len(strokes_a) != len(strokes_b):
        raise ValueError(
            f"Stroke count mismatch: {len(strokes_a)} vs {len(strokes_b)}."
        )
    if len(strokes_a) == 0:
        raise ValueError("Cannot compute distance for empty stroke sequences.")

    dists: list[float] = []
    for s_a, s_b in zip(strokes_a, strokes_b):
        d = compute_stroke_dtw(
            s_a,
            s_b,
            window=window,
            return_path=False,
            backend=backend,
        )
        assert isinstance(d, float)
        dists.append(d)

    return float(np.mean(dists)), dists
