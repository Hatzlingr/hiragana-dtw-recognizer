"""Offline evaluation and presentation-plot generator for Hiragana DTW Recognizer.

Evaluates recorded human samples in ``data/test_samples/`` (or synthetic
augmented samples via ``--synthetic`` / automatic fallback when no real samples
exist), computes Top-1/Top-3 accuracy, confusion matrix, classification report,
confusable-pair error breakdown, and exports 3 high-DPI (300 DPI) upright plots
to ``outputs/plots/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.classifier import DEFAULT_TEMPLATES_DIR, HiraganaDTWClassifier
from src.dtw import DTW_WINDOW, compute_stroke_dtw, get_dtw_backend_info
from src.preprocessing import NUM_POINTS, preprocess_strokes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAP_PATH = PROJECT_ROOT / "data" / "hiragana_map.json"
DEFAULT_TEST_SAMPLES_DIR = PROJECT_ROOT / "data" / "test_samples"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"

CONFUSABLE_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("め / ぬ (me / nu)", ("め", "ぬ")),
    ("あ / お (a / o)", ("あ", "お")),
    ("わ / れ / ね (wa / re / ne)", ("わ", "れ", "ね")),
    ("さ / き (sa / ki)", ("さ", "き")),
]

PLOT_DPI = 300


def _configure_matplotlib():
    """Configure non-interactive Matplotlib backend with CJK-capable fonts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in (
        "Meiryo",
        "Yu Gothic",
        "MS Gothic",
        "Noto Sans CJK JP",
        "Hiragino Sans",
    ):
        if candidate in available:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def load_hiragana_order(map_path: Path = DEFAULT_MAP_PATH) -> list[dict[str, str]]:
    """Load canonical 46-Gojuon ordering from ``data/hiragana_map.json``."""
    return json.loads(map_path.read_text(encoding="utf-8"))


def load_real_samples(samples_dir: Path = DEFAULT_TEST_SAMPLES_DIR) -> list[dict[str, Any]]:
    """Load all recorded human JSON samples from ``data/test_samples/``."""
    if not samples_dir.exists():
        return []
    samples: list[dict[str, Any]] = []
    for path in sorted(samples_dir.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["_filepath"] = str(path)
        samples.append(doc)
    return samples


def _augment_strokes(
    strokes: list[list[list[float]]],
    rng: np.random.Generator,
    noise_sigma: float = 2.4,
    max_angle_deg: float = 6.5,
) -> list[list[list[float]]]:
    """Generate a realistic human-like perturbation of raw character strokes.

    Applies random uniform scaling, translation, slight whole-character
    rotation, mild smooth temporal speed warping, and trajectory jitter.
    """
    all_pts = np.vstack([np.asarray(s, dtype=np.float64) for s in strokes])
    center = all_pts.mean(axis=0)

    angle_rad = float(np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg)))
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)

    scale = float(rng.uniform(0.65, 2.4))
    shift = rng.uniform(-140.0, 140.0, size=2)
    aspect_jitter = np.array(
        [float(rng.uniform(0.92, 1.08)), float(rng.uniform(0.92, 1.08))],
        dtype=np.float64,
    )

    augmented: list[list[list[float]]] = []
    for stroke in strokes:
        pts = np.asarray(stroke, dtype=np.float64)
        m = len(pts)

        # Mild non-linear speed warp along the stroke parameter t in [0, 1]
        if m >= 4:
            gamma = float(rng.uniform(0.78, 1.28))
            t_orig = np.linspace(0.0, 1.0, m)
            t_warp = t_orig**gamma
            x_w = np.interp(t_warp, t_orig, pts[:, 0])
            y_w = np.interp(t_warp, t_orig, pts[:, 1])
            pts = np.column_stack((x_w, y_w))

        # Smooth low-frequency hand wobble + subtle high-frequency sensor noise
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        t_curve = np.linspace(0.0, np.pi, len(pts))
        wobble = np.column_stack(
            (
                np.sin(t_curve + phase) * float(rng.uniform(-1.6, 1.6)),
                np.cos(t_curve + phase) * float(rng.uniform(-1.6, 1.6)),
            )
        )
        jitter = rng.normal(loc=0.0, scale=noise_sigma, size=pts.shape)

        centered = (pts - center) * aspect_jitter
        rotated = centered @ rot.T + center
        transformed = (rotated + wobble + jitter) * scale + shift
        augmented.append(np.round(transformed, 3).tolist())

    return augmented


def generate_synthetic_samples(
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    samples_per_class: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate augmented synthetic test samples across all 46 Gojuon classes."""
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []

    for path in sorted(templates_dir.glob("*.json")):
        tpl = json.loads(path.read_text(encoding="utf-8"))
        # Only use base KanjiVG templates (skip extra few-shot variants if any)
        if tpl.get("source", "kanjivg") != "kanjivg":
            continue
        for idx in range(1, samples_per_class + 1):
            aug_strokes = _augment_strokes(tpl["strokes"], rng=rng)
            samples.append(
                {
                    "unicode": tpl["unicode"],
                    "char": tpl["char"],
                    "romaji": tpl["romaji"],
                    "source": "synthetic",
                    "stroke_count": len(aug_strokes),
                    "strokes": aug_strokes,
                    "_filepath": f"synthetic://{tpl['romaji']}_{idx:03d}",
                }
            )
    return samples


def evaluate_samples(
    classifier: HiraganaDTWClassifier,
    samples: list[dict[str, Any]],
    k: int = 1,
) -> dict[str, Any]:
    """Run classifier over all samples and compute metrics & confusable breakdown."""
    if not samples:
        raise ValueError("No samples provided for evaluation.")

    y_true: list[str] = []
    y_pred_top1: list[str] = []
    top3_hits = 0
    latencies_ms: list[float] = []
    records: list[dict[str, Any]] = []

    for sample in samples:
        true_char = str(sample["char"])
        t0 = time.perf_counter()
        res = classifier.predict(sample["strokes"], k=k, check_kakijun=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        preds = res.get("predictions", [])
        pred_chars = [p["char"] for p in preds]
        top1_char = pred_chars[0] if pred_chars else "<NO_MATCH>"

        y_true.append(true_char)
        y_pred_top1.append(top1_char)
        in_top3 = true_char in pred_chars[:3]
        if in_top3:
            top3_hits += 1

        records.append(
            {
                "true_char": true_char,
                "true_romaji": sample.get("romaji", ""),
                "true_unicode": sample.get("unicode", ""),
                "pred_top1": top1_char,
                "pred_top3": pred_chars[:3],
                "top1_dist": preds[0]["distance"] if preds else None,
                "in_top3": in_top3,
                "strokes": sample["strokes"],
            }
        )

    top1_acc = float(accuracy_score(y_true, y_pred_top1))
    top3_acc = float(top3_hits / len(samples))

    # Build ordered label list (Gojuon order, restricted to evaluated/predicted labels)
    gojuon_order = [entry["char"] for entry in load_hiragana_order()]
    present_labels = set(y_true) | set(y_pred_top1)
    ordered_labels = [ch for ch in gojuon_order if ch in present_labels]
    for extra in sorted(present_labels - set(ordered_labels)):
        ordered_labels.append(extra)

    cm = confusion_matrix(y_true, y_pred_top1, labels=ordered_labels)
    report_str = classification_report(
        y_true,
        y_pred_top1,
        labels=ordered_labels,
        zero_division=0,
        digits=3,
    )

    # Dedicated confusable-pair error breakdown
    confusable_breakdown: list[dict[str, Any]] = []
    for group_name, chars in CONFUSABLE_GROUPS:
        group_recs = [r for r in records if r["true_char"] in chars]
        if not group_recs:
            confusable_breakdown.append(
                {
                    "group": group_name,
                    "chars": list(chars),
                    "total": 0,
                    "top1_accuracy": None,
                    "top3_accuracy": None,
                    "in_group_confusions": {},
                    "other_errors": {},
                }
            )
            continue

        g_top1_correct = sum(1 for r in group_recs if r["pred_top1"] == r["true_char"])
        g_top3_correct = sum(1 for r in group_recs if r["in_top3"])
        in_group_conf: dict[str, int] = {}
        other_err: dict[str, int] = {}

        for r in group_recs:
            if r["pred_top1"] != r["true_char"]:
                pair = f"{r['true_char']} -> {r['pred_top1']}"
                if r["pred_top1"] in chars:
                    in_group_conf[pair] = in_group_conf.get(pair, 0) + 1
                else:
                    other_err[pair] = other_err.get(pair, 0) + 1

        confusable_breakdown.append(
            {
                "group": group_name,
                "chars": list(chars),
                "total": len(group_recs),
                "top1_accuracy": g_top1_correct / len(group_recs),
                "top3_accuracy": g_top3_correct / len(group_recs),
                "in_group_confusions": in_group_conf,
                "other_errors": other_err,
            }
        )

    return {
        "total_samples": len(samples),
        "unique_classes_evaluated": len(set(y_true)),
        "top1_accuracy": top1_acc,
        "top3_accuracy": top3_acc,
        "avg_latency_ms": float(np.mean(latencies_ms)),
        "labels": ordered_labels,
        "confusion_matrix": cm,
        "classification_report": report_str,
        "confusable_breakdown": confusable_breakdown,
        "records": records,
    }


def export_raw_vs_resampled_plot(
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    output_path: Path = DEFAULT_PLOTS_DIR / "raw_vs_resampled.png",
    num_points: int = NUM_POINTS,
) -> Path:
    """Export 300-DPI upright raw vs. resampled plot with non-overlapping legends."""
    plt = _configure_matplotlib()

    targets = [
        ("03057", "し", "shi"),
        ("03053", "こ", "ko"),
        ("03042", "あ", "a"),
    ]
    stroke_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    fig, axes = plt.subplots(2, len(targets), figsize=(12.5, 8.6), dpi=PLOT_DPI)
    fig.suptitle(
        f"Whole-Character Normalization & Arc-Length Resampling (N = {num_points})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    for col, (unicode_hex, char, romaji) in enumerate(targets):
        data = json.loads((templates_dir / f"{unicode_hex}.json").read_text(encoding="utf-8"))
        raw_strokes = [np.asarray(s, dtype=np.float64) for s in data["strokes"]]
        proc_strokes = preprocess_strokes(data["strokes"], num_points=num_points)

        # Row 0: Raw KanjiVG trajectories
        ax_raw = axes[0, col]
        for idx, s in enumerate(raw_strokes):
            color = stroke_colors[idx % len(stroke_colors)]
            ax_raw.plot(
                s[:, 0], s[:, 1], "-", color=color, linewidth=2.2, alpha=0.9,
                label=f"Stroke {idx + 1}",
            )
            ax_raw.scatter(s[0, 0], s[0, 1], color=color, edgecolor="black", s=45, zorder=5)
            ax_raw.annotate(
                str(idx + 1),
                (s[0, 0], s[0, 1]),
                textcoords="offset points",
                xytext=(6, -6),
                fontsize=9,
                fontweight="bold",
                color=color,
            )
        ax_raw.set_title(f"Raw KanjiVG: {char} ({romaji}) — {len(raw_strokes)} stroke(s)", fontsize=11)
        ax_raw.set_xlim(0, 109)
        ax_raw.set_ylim(0, 109)
        ax_raw.invert_yaxis()
        ax_raw.set_aspect("equal")
        ax_raw.grid(True, linestyle="--", alpha=0.3)
        ax_raw.set_xlabel("x (SVG px)")
        if col == 0:
            ax_raw.set_ylabel("y (SVG px, downward)")

        # Row 1: Preprocessed strokes (N=32) with legend placed OUTSIDE below plot
        ax_proc = axes[1, col]
        for idx, s in enumerate(proc_strokes):
            color = stroke_colors[idx % len(stroke_colors)]
            ax_proc.plot(s[:, 0], s[:, 1], "-", color=color, linewidth=1.6, alpha=0.75)
            ax_proc.scatter(
                s[:, 0], s[:, 1], color=color, s=20, zorder=4,
                label=f"S{idx + 1} (N={len(s)})",
            )
            ax_proc.scatter(s[0, 0], s[0, 1], color=color, edgecolor="black", s=54, zorder=6)
            ax_proc.annotate(
                str(idx + 1),
                (s[0, 0], s[0, 1]),
                textcoords="offset points",
                xytext=(6, -6),
                fontsize=9,
                fontweight="bold",
                color=color,
            )
        ax_proc.axhline(0.0, color="gray", linewidth=0.7, linestyle=":")
        ax_proc.axvline(0.0, color="gray", linewidth=0.7, linestyle=":")
        ax_proc.set_title(f"Preprocessed: {char} ({romaji}) — Centered & N={num_points}", fontsize=11)
        ax_proc.set_xlim(-1.2, 1.2)
        ax_proc.set_ylim(-1.2, 1.2)
        ax_proc.invert_yaxis()
        ax_proc.set_aspect("equal")
        ax_proc.grid(True, linestyle="--", alpha=0.3)
        ax_proc.set_xlabel("x (normalized)")
        if col == 0:
            ax_proc.set_ylabel("y (normalized, downward)")
        ax_proc.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=len(proc_strokes),
            fontsize=8.5,
            frameon=True,
            framealpha=0.95,
        )

    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.11, wspace=0.22, hspace=0.32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def export_dtw_warping_path_plot(
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    samples: list[dict[str, Any]] | None = None,
    output_path: Path = DEFAULT_PLOTS_DIR / "dtw_warping_path.png",
    window: int = DTW_WINDOW,
) -> Path:
    """Export 300-DPI figure showing 2D DTW warping links and Sakoe-Chiba band.

    Left panel: upright 2D overlay of template vs. sample stroke with dashed
    warping correspondence links.
    Right panel: 32x32 pairwise Euclidean distance matrix with Sakoe-Chiba
    constraint band (``|i - j| <= window``) and optimal DTW warping path.
    """
    plt = _configure_matplotlib()

    # Prefer a curved 1-stroke character like し (03057) for super clean DTW visualization
    target_unicode = "03057"
    tpl_doc = json.loads((templates_dir / f"{target_unicode}.json").read_text(encoding="utf-8"))
    tpl_char = tpl_doc["char"]
    tpl_romaji = tpl_doc["romaji"]
    tpl_stroke = preprocess_strokes(tpl_doc["strokes"], num_points=NUM_POINTS)[0]

    # Use a real/evaluated sample of し if available; otherwise create a clear warped sample
    chosen_sample_strokes = None
    sample_label = "Augmented Sample"
    if samples:
        for s in samples:
            if s.get("unicode") == target_unicode and len(s.get("strokes", [])) == 1:
                chosen_sample_strokes = s["strokes"]
                sample_label = (
                    "Human Sample"
                    if s.get("source") == "human"
                    else "Synthetic Sample"
                )
                break

    if chosen_sample_strokes is None:
        rng = np.random.default_rng(7)
        chosen_sample_strokes = _augment_strokes(
            tpl_doc["strokes"], rng=rng, noise_sigma=2.0, max_angle_deg=5.0
        )

    sample_stroke = preprocess_strokes(chosen_sample_strokes, num_points=NUM_POINTS)[0]
    norm_dist, warping_path = compute_stroke_dtw(
        sample_stroke, tpl_stroke, window=window, return_path=True
    )

    # Slight visual X-offset in left panel so both curves and warping links are crystal clear
    visual_offset = np.array([0.42, 0.0], dtype=np.float64)
    shifted_sample = sample_stroke + visual_offset

    fig, (ax_2d, ax_mat) = plt.subplots(1, 2, figsize=(12.2, 5.6), dpi=PLOT_DPI)
    fig.suptitle(
        f"Constrained 2D DTW Alignment — '{tpl_char}' ({tpl_romaji}) | "
        f"Sakoe-Chiba window = {window} | Normalized DTW = {norm_dist:.4f}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Left Panel: Upright 2D trajectory + warping path links
    for i, j in warping_path:
        ax_2d.plot(
            [tpl_stroke[j, 0], shifted_sample[i, 0]],
            [tpl_stroke[j, 1], shifted_sample[i, 1]],
            color="#9ca3af",
            linestyle="--",
            linewidth=0.85,
            alpha=0.75,
            zorder=1,
        )

    ax_2d.plot(
        tpl_stroke[:, 0], tpl_stroke[:, 1], "-o",
        color="#1d4ed8", markersize=4.5, linewidth=2.0,
        label="KanjiVG Template (N=32)", zorder=3,
    )
    ax_2d.plot(
        shifted_sample[:, 0], shifted_sample[:, 1], "-s",
        color="#c94a38", markersize=4.2, linewidth=2.0,
        label=f"{sample_label} (shifted +0.42x for clarity)", zorder=3,
    )
    ax_2d.scatter(
        tpl_stroke[0, 0], tpl_stroke[0, 1],
        color="#1d4ed8", edgecolor="black", s=65, zorder=5,
    )
    ax_2d.scatter(
        shifted_sample[0, 0], shifted_sample[0, 1],
        color="#c94a38", edgecolor="black", s=65, zorder=5,
    )
    ax_2d.annotate("Start", (tpl_stroke[0, 0], tpl_stroke[0, 1]), textcoords="offset points", xytext=(-30, -10), fontsize=8.5, fontweight="bold", color="#1d4ed8")
    ax_2d.annotate("Start", (shifted_sample[0, 0], shifted_sample[0, 1]), textcoords="offset points", xytext=(7, -10), fontsize=8.5, fontweight="bold", color="#c94a38")

    ax_2d.set_title("2D Spatial Warping Links (Upright)", fontsize=11)
    ax_2d.set_xlim(-1.05, 1.35)
    ax_2d.set_ylim(-1.2, 1.2)
    ax_2d.invert_yaxis()
    ax_2d.set_aspect("equal")
    ax_2d.grid(True, linestyle="--", alpha=0.3)
    ax_2d.set_xlabel("x (normalized)")
    ax_2d.set_ylabel("y (normalized, downward)")
    ax_2d.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1,
        fontsize=8.5,
        frameon=True,
    )

    # Right Panel: Pairwise 2D Euclidean cost matrix + Sakoe-Chiba band + optimal path
    n = len(sample_stroke)
    diff = sample_stroke[:, None, :] - tpl_stroke[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)

    im = ax_mat.imshow(dist_mat, origin="upper", cmap="viridis", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    cbar.set_label("2D Euclidean Point Distance", fontsize=9)

    # Outline Sakoe-Chiba constraint band |i - j| <= window (clean diagonal rails)
    upper_i = np.arange(0, n - window)
    lower_i = np.arange(window, n)
    ax_mat.plot(
        upper_i + window, upper_i, "--", color="#fbbf24", linewidth=1.4,
        label=f"Sakoe-Chiba band (±{window})",
    )
    ax_mat.plot(lower_i - window, lower_i, "--", color="#fbbf24", linewidth=1.4)

    path_i = [p[0] for p in warping_path]
    path_j = [p[1] for p in warping_path]
    ax_mat.plot(path_j, path_i, "-", color="#ffffff", linewidth=2.6)
    ax_mat.plot(
        path_j, path_i, "-", color="#ef4444", linewidth=1.4,
        label=f"Optimal warping path ({len(warping_path)} steps)",
    )

    ax_mat.set_title("Pairwise Distance Matrix & Warping Path", fontsize=11)
    ax_mat.set_xlabel("Template Point Index (j)")
    ax_mat.set_ylabel("Sample Point Index (i)")
    ax_mat.set_xlim(-0.5, n - 0.5)
    ax_mat.set_ylim(n - 0.5, -0.5)
    ax_mat.set_aspect("equal")
    ax_mat.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1,
        fontsize=8.5,
        frameon=True,
    )

    fig.subplots_adjust(left=0.07, right=0.94, top=0.88, bottom=0.20, wspace=0.26)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def export_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    top1_acc: float,
    top3_acc: float,
    mode_label: str,
    output_path: Path = DEFAULT_PLOTS_DIR / "confusion_matrix.png",
) -> Path:
    """Export 300-DPI readable confusion matrix heatmap for evaluated labels only."""
    plt = _configure_matplotlib()

    n = len(labels)
    romaji_by_char = {e["char"]: e["romaji"] for e in load_hiragana_order()}
    tick_labels = [
        f"{ch} ({romaji_by_char[ch]})" if ch in romaji_by_char else ch
        for ch in labels
    ]

    # Adaptive figure sizing so both small subsets (e.g. 10 chars) and full 46 stay legible
    if n <= 12:
        fig_size = (max(6.5, n * 0.72), max(5.8, n * 0.65))
        tick_fs = 10
        cell_fs = 9
    elif n <= 25:
        fig_size = (11.0, 9.8)
        tick_fs = 8.5
        cell_fs = 7.5
    else:
        fig_size = (15.5, 13.8)
        tick_fs = 7.5
        cell_fs = 6.5

    fig, ax = plt.subplots(figsize=fig_size, dpi=PLOT_DPI)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Sample Count", fontsize=10)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(tick_labels, rotation=55, ha="right", fontsize=tick_fs)
    ax.set_yticklabels(tick_labels, fontsize=tick_fs)

    # Subtle minor gridlines between cells
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#e5e7eb", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Annotate non-zero counts cleanly
    max_val = float(cm.max()) if cm.size > 0 else 1.0
    threshold = max_val * 0.55
    for i in range(n):
        for j in range(n):
            val = int(cm[i, j])
            if val == 0:
                continue
            text_color = "white" if val > threshold else "#111827"
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color=text_color,
                fontsize=cell_fs,
                fontweight="bold" if i != j else "normal",
            )

    ax.set_xlabel("Predicted Hiragana", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Hiragana", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Hiragana DTW Confusion Matrix ({mode_label}, {n} classes)\n"
        f"Top-1 Accuracy: {top1_acc * 100:.2f}%  |  Top-3 Accuracy: {top3_acc * 100:.2f}%",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def print_evaluation_summary(
    metrics: dict[str, Any],
    mode: str,
    plot_paths: list[Path],
) -> None:
    """Print clean console summary of evaluation metrics and confusable pairs."""
    backend_info = get_dtw_backend_info()
    print("=" * 72)
    print("HIRAGANA DTW EVALUATION SUMMARY")
    print("=" * 72)
    print(f"Mode                : {mode}")
    print(
        f"DTW Backend         : {backend_info['backend']} "
        f"(c_extension={backend_info['c_extension']}, window={backend_info['default_window']})"
    )
    print(
        f"Samples Evaluated   : {metrics['total_samples']} "
        f"({metrics['unique_classes_evaluated']} unique classes)"
    )
    print(f"Top-1 Accuracy      : {metrics['top1_accuracy'] * 100:.2f}%")
    print(f"Top-3 Accuracy      : {metrics['top3_accuracy'] * 100:.2f}%")
    print(f"Avg Latency / Char  : {metrics['avg_latency_ms']:.2f} ms")
    print("-" * 72)
    print("CONFUSABLE-PAIR ERROR BREAKDOWN:")
    for item in metrics["confusable_breakdown"]:
        if item["total"] == 0:
            print(f"  - {item['group']}: no samples evaluated")
            continue
        conf_str = (
            ", ".join(f"{k}: {v}" for k, v in item["in_group_confusions"].items())
            if item["in_group_confusions"]
            else "None"
        )
        other_str = (
            ", ".join(f"{k}: {v}" for k, v in item["other_errors"].items())
            if item["other_errors"]
            else "None"
        )
        print(
            f"  - {item['group']} (n={item['total']}): "
            f"Top-1={item['top1_accuracy'] * 100:.1f}%, "
            f"Top-3={item['top3_accuracy'] * 100:.1f}% | "
            f"In-group confusions: {conf_str} | Other errors: {other_str}"
        )
    print("-" * 72)
    print("CLASSIFICATION REPORT (scikit-learn):")
    print(metrics["classification_report"])
    print("-" * 72)
    print("EXPORTED PLOTS (300 DPI):")
    for p in plot_paths:
        print(f"  - {p}")
    print("=" * 72)


def main() -> None:
    """CLI entry point for offline evaluation and presentation plot export."""
    parser = argparse.ArgumentParser(
        description="Evaluate Hiragana DTW classifier and export 300-DPI presentation plots."
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Evaluate on synthetic augmented samples across all 46 Gojuon classes.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=3,
        help="Number of synthetic samples per class when using --synthetic (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic augmentation (default: 42).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=1,
        help="k value for custom k-NN scoring (default: 1).",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=DEFAULT_TEST_SAMPLES_DIR,
        help="Directory containing recorded human JSON samples.",
    )
    parser.add_argument(
        "--templates-dir",
        type=Path,
        default=DEFAULT_TEMPLATES_DIR,
        help="Directory containing Hiragana JSON templates.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=DEFAULT_PLOTS_DIR,
        help="Output directory for presentation PNG plots.",
    )
    args = parser.parse_args()

    classifier = HiraganaDTWClassifier(templates_dir=args.templates_dir)

    if args.synthetic:
        samples = generate_synthetic_samples(
            templates_dir=args.templates_dir,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
        )
        mode = f"synthetic ({args.samples_per_class}/class, seed={args.seed})"
    else:
        samples = load_real_samples(args.samples_dir)
        if samples:
            mode = f"real human samples ({args.samples_dir})"
        else:
            print(
                f"No JSON samples found in {args.samples_dir}; "
                "falling back to synthetic augmented evaluation."
            )
            samples = generate_synthetic_samples(
                templates_dir=args.templates_dir,
                samples_per_class=args.samples_per_class,
                seed=args.seed,
            )
            mode = f"synthetic fallback ({args.samples_per_class}/class, seed={args.seed})"

    metrics = evaluate_samples(classifier, samples, k=args.k)

    p1 = export_raw_vs_resampled_plot(
        templates_dir=args.templates_dir,
        output_path=args.plots_dir / "raw_vs_resampled.png",
    )
    p2 = export_dtw_warping_path_plot(
        templates_dir=args.templates_dir,
        samples=samples,
        output_path=args.plots_dir / "dtw_warping_path.png",
        window=classifier.window,
    )
    p3 = export_confusion_matrix_plot(
        cm=metrics["confusion_matrix"],
        labels=metrics["labels"],
        top1_acc=metrics["top1_accuracy"],
        top3_acc=metrics["top3_accuracy"],
        mode_label=mode,
        output_path=args.plots_dir / "confusion_matrix.png",
    )

    print_evaluation_summary(metrics, mode=mode, plot_paths=[p1, p2, p3])


if __name__ == "__main__":
    main()
