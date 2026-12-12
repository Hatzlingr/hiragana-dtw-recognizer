"""Stroke-count pre-filtered custom k-NN Hiragana classifier with lazy kakijun.

Loads and preprocesses all ``*.json`` templates from ``data/templates/`` once
at initialization (automatically supporting few-shot multi-template expansion).
Classification uses manual k-NN ranking over constrained 2D DTW distances (no
``scikit-learn`` classifier) plus lightweight stroke-direction and lazy
stroke-order (kakijun) diagnostics.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.dtw import (
    ACTIVE_BACKEND,
    DTW_WINDOW,
    compute_character_distance,
    compute_stroke_dtw,
)
from src.preprocessing import NUM_POINTS, preprocess_strokes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATES_DIR = PROJECT_ROOT / "data" / "templates"

KAKIJUN_ORDER_THRESHOLD = 0.30
KAKIJUN_IMPROVEMENT_RATIO = 0.75


@dataclass(frozen=True)
class TemplateRecord:
    """In-memory representation of a preprocessed Hiragana template."""

    unicode: str
    char: str
    romaji: str
    source: str
    stroke_count: int
    strokes: list[np.ndarray]
    filepath: Path


class HiraganaDTWClassifier:
    """Online handwritten Hiragana recognizer using 2D DTW + custom k-NN."""

    def __init__(
        self,
        templates_dir: Path = DEFAULT_TEMPLATES_DIR,
        window: int = DTW_WINDOW,
        num_points: int = NUM_POINTS,
        order_threshold: float = KAKIJUN_ORDER_THRESHOLD,
        improvement_ratio: float = KAKIJUN_IMPROVEMENT_RATIO,
        backend: str | None = None,
    ) -> None:
        self.templates_dir = Path(templates_dir)
        self.window = window
        self.num_points = num_points
        self.order_threshold = order_threshold
        self.improvement_ratio = improvement_ratio
        self.backend = ACTIVE_BACKEND if backend is None else backend

        self.templates: list[TemplateRecord] = []
        self.templates_by_stroke_count: dict[int, list[TemplateRecord]] = {}
        self.reload_templates()

    def reload_templates(self) -> int:
        """Load and preprocess all ``*.json`` templates in ``templates_dir``."""
        self.templates.clear()
        self.templates_by_stroke_count.clear()

        if not self.templates_dir.exists():
            raise FileNotFoundError(
                f"Templates directory does not exist: {self.templates_dir}"
            )

        for path in sorted(self.templates_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            proc_strokes = preprocess_strokes(
                data["strokes"], num_points=self.num_points
            )
            stroke_count = len(proc_strokes)
            record = TemplateRecord(
                unicode=str(data["unicode"]),
                char=str(data["char"]),
                romaji=str(data["romaji"]),
                source=str(data.get("source", "kanjivg")),
                stroke_count=stroke_count,
                strokes=proc_strokes,
                filepath=path,
            )
            self.templates.append(record)
            self.templates_by_stroke_count.setdefault(stroke_count, []).append(record)

        if not self.templates:
            raise ValueError(
                f"No template JSON files found in {self.templates_dir}."
            )
        return len(self.templates)

    def _check_stroke_directions(
        self,
        aligned_input: Sequence[np.ndarray],
        template_strokes: Sequence[np.ndarray],
        fwd_dists: Sequence[float],
    ) -> list[int]:
        """Return 1-based indices of strokes drawn in the reverse direction."""
        reversed_indices: list[int] = []
        for idx, (in_stroke, tpl_stroke, d_fwd) in enumerate(
            zip(aligned_input, template_strokes, fwd_dists), start=1
        ):
            rev_stroke = np.ascontiguousarray(in_stroke[::-1], dtype=np.float64)
            d_rev = compute_stroke_dtw(
                rev_stroke,
                tpl_stroke,
                window=self.window,
                return_path=False,
                backend=self.backend,
            )
            assert isinstance(d_rev, float)
            if d_rev < self.improvement_ratio * d_fwd:
                reversed_indices.append(idx)
        return reversed_indices

    def _diagnose_kakijun(
        self,
        proc_input: Sequence[np.ndarray],
        candidates: Sequence[TemplateRecord],
        best_normal_tpl: TemplateRecord,
        best_normal_dist: float,
        best_normal_stroke_dists: Sequence[float],
        force_order_check: bool = False,
    ) -> dict[str, Any]:
        """Run lightweight direction check and lazy order-permutation diagnostics."""
        stroke_count = len(proc_input)
        checked_permutations = False
        order_correct = True
        detected_order = list(range(1, stroke_count + 1))
        matched_tpl = best_normal_tpl
        aligned_input = list(proc_input)
        aligned_stroke_dists = list(best_normal_stroke_dists)

        should_check_order = (2 <= stroke_count <= 4) and (
            best_normal_dist > self.order_threshold or force_order_check
        )

        if should_check_order:
            checked_permutations = True
            identity = tuple(range(stroke_count))
            best_perm_dist = float("inf")
            best_perm: tuple[int, ...] | None = None
            best_perm_tpl: TemplateRecord | None = None
            best_perm_stroke_dists: list[float] = []

            for perm in itertools.permutations(range(stroke_count)):
                if perm == identity:
                    continue
                perm_input = [proc_input[i] for i in perm]
                for tpl in candidates:
                    dist, per_stroke = compute_character_distance(
                        perm_input,
                        tpl.strokes,
                        window=self.window,
                        backend=self.backend,
                    )
                    if dist < best_perm_dist:
                        best_perm_dist = dist
                        best_perm = perm
                        best_perm_tpl = tpl
                        best_perm_stroke_dists = per_stroke

            if (
                best_perm is not None
                and best_perm_tpl is not None
                and best_perm_dist < self.improvement_ratio * best_normal_dist
            ):
                order_correct = False
                detected_order = [i + 1 for i in best_perm]
                matched_tpl = best_perm_tpl
                aligned_input = [proc_input[i] for i in best_perm]
                aligned_stroke_dists = best_perm_stroke_dists

        reversed_strokes = self._check_stroke_directions(
            aligned_input,
            matched_tpl.strokes,
            aligned_stroke_dists,
        )

        # If forward matching had high error (e.g., a 1-stroke char drawn
        # backwards misclassified as another char), check whether reversing
        # strokes against another filtered candidate yields a much better match.
        reversed_alt_match = False
        if (
            order_correct
            and not reversed_strokes
            and best_normal_dist > self.order_threshold
        ):
            best_rev_dist = float("inf")
            best_rev_tpl: TemplateRecord | None = None
            best_rev_indices: list[int] = []

            for tpl in candidates:
                cand_dists: list[float] = []
                cand_rev_indices: list[int] = []
                for idx, (in_stroke, tpl_stroke) in enumerate(
                    zip(proc_input, tpl.strokes), start=1
                ):
                    d_fwd = compute_stroke_dtw(
                        in_stroke,
                        tpl_stroke,
                        window=self.window,
                        return_path=False,
                        backend=self.backend,
                    )
                    rev_stroke = np.ascontiguousarray(
                        in_stroke[::-1], dtype=np.float64
                    )
                    d_rev = compute_stroke_dtw(
                        rev_stroke,
                        tpl_stroke,
                        window=self.window,
                        return_path=False,
                        backend=self.backend,
                    )
                    assert isinstance(d_fwd, float) and isinstance(d_rev, float)
                    if d_rev < self.improvement_ratio * d_fwd:
                        cand_dists.append(d_rev)
                        cand_rev_indices.append(idx)
                    else:
                        cand_dists.append(d_fwd)

                mean_cand_dist = float(np.mean(cand_dists))
                if cand_rev_indices and mean_cand_dist < best_rev_dist:
                    best_rev_dist = mean_cand_dist
                    best_rev_tpl = tpl
                    best_rev_indices = cand_rev_indices

            if (
                best_rev_tpl is not None
                and best_rev_dist < self.improvement_ratio * best_normal_dist
            ):
                matched_tpl = best_rev_tpl
                reversed_strokes = best_rev_indices
                reversed_alt_match = True

        if order_correct and not reversed_strokes:
            message = "Stroke order and direction look correct."
        elif order_correct and reversed_strokes and reversed_alt_match:
            message = (
                f"Stroke(s) {reversed_strokes} appear drawn in the reverse direction "
                f"(matches '{matched_tpl.char}' / {matched_tpl.romaji} when reversed)."
            )
        elif order_correct and reversed_strokes:
            message = (
                f"Stroke order looks correct, but stroke(s) {reversed_strokes} "
                f"appear drawn in the reverse direction."
            )
        elif not order_correct and not reversed_strokes:
            message = (
                f"Stroke order appears incorrect for '{matched_tpl.char}' "
                f"({matched_tpl.romaji}); matched permutation order {detected_order}."
            )
        else:
            message = (
                f"Stroke order appears incorrect for '{matched_tpl.char}' "
                f"({matched_tpl.romaji}); matched permutation order {detected_order} "
                f"and stroke(s) {reversed_strokes} appear reversed."
            )

        result: dict[str, Any] = {
            "checked_permutations": checked_permutations,
            "order_correct": order_correct,
            "detected_order": detected_order,
            "reversed_strokes": reversed_strokes,
            "message": message,
        }
        if not order_correct or reversed_alt_match:
            result["matched_char"] = matched_tpl.char
            result["matched_romaji"] = matched_tpl.romaji
            result["matched_unicode"] = matched_tpl.unicode
        return result

    def predict(
        self,
        strokes: Sequence[Sequence[Sequence[float]]],
        k: int = 1,
        check_kakijun: bool = True,
        force_order_check: bool = False,
        top_n: int = 3,
    ) -> dict[str, Any]:
        """Classify raw handwritten strokes into Top-3 Hiragana predictions.

        Args:
            strokes: Raw strokes as nested ``[x, y]`` lists or numpy arrays.
            k: Number of nearest templates per class to average (``k=1`` uses
                the minimum template distance per class).
            check_kakijun: Run stroke direction + lazy order diagnostics.
            force_order_check: Force order permutation check regardless of
                ``order_threshold``.
            top_n: Number of top unique Hiragana classes to return (default 3).

        Returns:
            Structured prediction dictionary conforming to ``SPEC.md``.
        """
        proc_input = preprocess_strokes(strokes, num_points=self.num_points)
        stroke_count = len(proc_input)

        candidates = self.templates_by_stroke_count.get(stroke_count, [])
        if not candidates:
            return {
                "status": "no_match",
                "backend": self.backend,
                "input_stroke_count": stroke_count,
                "predictions": [],
                "kakijun": None,
            }

        class_dists: dict[str, list[float]] = {}
        class_meta: dict[str, TemplateRecord] = {}
        best_normal_dist = float("inf")
        best_normal_tpl: TemplateRecord = candidates[0]
        best_normal_stroke_dists: list[float] = []

        for tpl in candidates:
            dist, per_stroke = compute_character_distance(
                proc_input,
                tpl.strokes,
                window=self.window,
                backend=self.backend,
            )
            class_dists.setdefault(tpl.unicode, []).append(dist)
            class_meta.setdefault(tpl.unicode, tpl)

            if dist < best_normal_dist:
                best_normal_dist = dist
                best_normal_tpl = tpl
                best_normal_stroke_dists = per_stroke

        ranked_classes: list[tuple[float, TemplateRecord]] = []
        for unicode_hex, dists in class_dists.items():
            dists_sorted = sorted(dists)
            k_eff = max(1, min(int(k), len(dists_sorted)))
            score = (
                dists_sorted[0]
                if k_eff == 1
                else float(np.mean(dists_sorted[:k_eff]))
            )
            ranked_classes.append((score, class_meta[unicode_hex]))

        ranked_classes.sort(key=lambda item: item[0])

        predictions = [
            {
                "char": tpl.char,
                "romaji": tpl.romaji,
                "unicode": tpl.unicode,
                "distance": round(float(score), 6),
            }
            for score, tpl in ranked_classes[:top_n]
        ]

        kakijun = None
        if check_kakijun:
            kakijun = self._diagnose_kakijun(
                proc_input=proc_input,
                candidates=candidates,
                best_normal_tpl=best_normal_tpl,
                best_normal_dist=best_normal_dist,
                best_normal_stroke_dists=best_normal_stroke_dists,
                force_order_check=force_order_check,
            )

        return {
            "status": "ok",
            "backend": self.backend,
            "input_stroke_count": stroke_count,
            "predictions": predictions,
            "kakijun": kakijun,
        }
