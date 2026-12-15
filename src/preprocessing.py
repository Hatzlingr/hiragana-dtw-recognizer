"""Whole-character geometric normalization and per-stroke arc-length resampling.

Preprocessing pipeline for online handwritten Hiragana strokes:
1. Drop empty strokes and validate 2D ``[x, y]`` points.
2. Whole-character centering and aspect-ratio-preserving uniform scaling
   (computed over ALL strokes combined so inter-stroke layout is preserved).
3. Per-stroke arc-length resampling to ``N = 32`` evenly spaced points as
   C-contiguous ``np.float64`` arrays of shape ``(32, 2)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

NUM_POINTS = 32
EPS = 1e-6

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATES_DIR = PROJECT_ROOT / "data" / "templates"
DEFAULT_SANITY_PLOT_PATH = PROJECT_ROOT / "outputs" / "plots" / "sanity_preprocessing.png"


def _validate_and_clean_strokes(
    strokes: Sequence[Sequence[Sequence[float]]],
) -> list[np.ndarray]:
    """Remove empty strokes and convert each non-empty stroke to ``(M, 2)`` float64."""
    cleaned: list[np.ndarray] = []
    for stroke in strokes:
        if stroke is None or len(stroke) == 0:
            continue
        arr = np.asarray(stroke, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(
                f"Each stroke must have shape (M, 2); got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Stroke coordinates must be finite numbers.")
        cleaned.append(arr)

    if not cleaned:
        raise ValueError("Input contains no non-empty strokes.")
    return cleaned


def normalize_character(strokes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Center and uniformly scale all strokes using one global bounding box.

    Preserves aspect ratio and relative stroke spacing by dividing both X and Y
    by the same scalar ``half_scale = max(width, height) / 2.0``.
    """
    all_pts = np.vstack(strokes)
    min_x, min_y = float(np.min(all_pts[:, 0])), float(np.min(all_pts[:, 1]))
    max_x, max_y = float(np.max(all_pts[:, 0])), float(np.max(all_pts[:, 1]))

    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    half_scale = max(max_x - min_x, max_y - min_y) / 2.0
    if half_scale < EPS:
        half_scale = 1.0

    center = np.array([cx, cy], dtype=np.float64)
    return [(pts - center) / half_scale for pts in strokes]


def resample_stroke_arclength(
    pts: np.ndarray,
    num_points: int = NUM_POINTS,
) -> np.ndarray:
    """Resample a single 2D stroke to ``num_points`` along cumulative arc length.

    Returns a C-contiguous ``np.float64`` array of shape ``(num_points, 2)``.
    """
    if num_points < 2:
        raise ValueError(f"num_points must be >= 2; got {num_points}.")

    if len(pts) == 1:
        repeated = np.tile(pts[0], (num_points, 1))
        return np.ascontiguousarray(repeated, dtype=np.float64)

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum_len[-1])

    if total_len < EPS:
        repeated = np.tile(pts[0], (num_points, 1))
        return np.ascontiguousarray(repeated, dtype=np.float64)

    target_lens = np.linspace(0.0, total_len, num_points)
    x_new = np.interp(target_lens, cum_len, pts[:, 0])
    y_new = np.interp(target_lens, cum_len, pts[:, 1])

    resampled = np.column_stack((x_new, y_new))
    return np.ascontiguousarray(resampled, dtype=np.float64)


def preprocess_strokes(
    strokes: Sequence[Sequence[Sequence[float]]],
    num_points: int = NUM_POINTS,
) -> list[np.ndarray]:
    """Run whole-character normalization and per-stroke arc-length resampling.

    Args:
        strokes: Raw list of strokes, each a sequence of ``[x, y]`` points.
        num_points: Target number of points per stroke (default ``32``).

    Returns:
        List of ``S`` C-contiguous ``np.float64`` arrays of shape ``(num_points, 2)``.
    """
    cleaned = _validate_and_clean_strokes(strokes)
    normalized = normalize_character(cleaned)
    return [
        resample_stroke_arclength(stroke, num_points=num_points)
        for stroke in normalized
    ]


def generate_sanity_plot(
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    output_path: Path = DEFAULT_SANITY_PLOT_PATH,
    num_points: int = NUM_POINTS,
) -> Path:
    """Plot raw vs. preprocessed strokes for し (1), こ (2), and あ (3).

    Applies ``ax.invert_yaxis()`` and ``ax.set_aspect('equal')`` on every axis
    so characters render upright from top-left origin coordinates.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # Prefer a Japanese-capable font on Windows/Linux/macOS when available.
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("Meiryo", "Yu Gothic", "MS Gothic", "Noto Sans CJK JP", "Hiragino Sans"):
        if candidate in available_fonts:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False

    targets = [
        ("03057", "し", "shi"),
        ("03053", "こ", "ko"),
        ("03042", "あ", "a"),
    ]
    stroke_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    fig, axes = plt.subplots(2, len(targets), figsize=(12, 8), dpi=150)
    fig.suptitle(
        f"Preprocessing Sanity Check: Raw KanjiVG vs. Normalized & Arc-Length Resampled (N={num_points})",
        fontsize=13,
        fontweight="bold",
    )

    for col, (unicode_hex, char, romaji) in enumerate(targets):
        tpl_path = templates_dir / f"{unicode_hex}.json"
        data = json.loads(tpl_path.read_text(encoding="utf-8"))
        raw_strokes = [np.asarray(s, dtype=np.float64) for s in data["strokes"]]
        proc_strokes = preprocess_strokes(data["strokes"], num_points=num_points)

        # Row 0: Raw KanjiVG strokes
        ax_raw = axes[0, col]
        for idx, s in enumerate(raw_strokes):
            color = stroke_colors[idx % len(stroke_colors)]
            ax_raw.plot(s[:, 0], s[:, 1], "-", color=color, linewidth=2.0, alpha=0.85, label=f"S{idx + 1}")
            ax_raw.scatter(s[0, 0], s[0, 1], color=color, s=36, zorder=5)
            ax_raw.annotate(
                str(idx + 1),
                (s[0, 0], s[0, 1]),
                textcoords="offset points",
                xytext=(5, -5),
                fontsize=9,
                fontweight="bold",
                color=color,
            )
        ax_raw.set_title(f"Raw: {char} ({romaji}) — {len(raw_strokes)} stroke(s)")
        ax_raw.set_xlim(0, 109)
        ax_raw.set_ylim(0, 109)
        ax_raw.invert_yaxis()
        ax_raw.set_aspect("equal")
        ax_raw.grid(True, linestyle="--", alpha=0.3)
        ax_raw.set_xlabel("x (SVG px)")
        if col == 0:
            ax_raw.set_ylabel("y (SVG px, downward)")

        # Row 1: Preprocessed strokes (N=32 evenly spaced along arc length)
        ax_proc = axes[1, col]
        for idx, s in enumerate(proc_strokes):
            color = stroke_colors[idx % len(stroke_colors)]
            ax_proc.plot(s[:, 0], s[:, 1], "-", color=color, linewidth=1.6, alpha=0.75)
            ax_proc.scatter(s[:, 0], s[:, 1], color=color, s=18, zorder=4, label=f"S{idx + 1} (N={len(s)})")
            ax_proc.scatter(s[0, 0], s[0, 1], color=color, edgecolor="black", s=50, zorder=6)
            ax_proc.annotate(
                str(idx + 1),
                (s[0, 0], s[0, 1]),
                textcoords="offset points",
                xytext=(5, -5),
                fontsize=9,
                fontweight="bold",
                color=color,
            )
        ax_proc.axhline(0.0, color="gray", linewidth=0.7, linestyle=":")
        ax_proc.axvline(0.0, color="gray", linewidth=0.7, linestyle=":")
        ax_proc.set_title(f"Preprocessed: {char} ({romaji}) — N={num_points}")
        ax_proc.set_xlim(-1.2, 1.2)
        ax_proc.set_ylim(-1.2, 1.2)
        ax_proc.invert_yaxis()
        ax_proc.set_aspect("equal")
        ax_proc.grid(True, linestyle="--", alpha=0.3)
        ax_proc.set_xlabel("x (normalized)")
        if col == 0:
            ax_proc.set_ylabel("y (normalized, downward)")
        ax_proc.legend(loc="lower right", fontsize=8, framealpha=0.85)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    out = generate_sanity_plot()
    print(f"Saved preprocessing sanity plot to: {out}")
