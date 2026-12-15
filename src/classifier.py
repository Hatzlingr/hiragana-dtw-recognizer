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

    def _find_best_permutation(
        self,
        proc_input: Sequence[np.ndarray],
        candidate_fwd_dists: Sequence[tuple[TemplateRecord, list[float]]],
    ) -> tuple[float, tuple[int, ...] | None, TemplateRecord | None, list[float]]:
        """Search all non-identity stroke permutations using a cached SxS DTW matrix.

        Reuses diagonal forward distances already computed during classification,
        reducing 4-stroke permutation DTW calls from 92 to 12 per template.
        """
        stroke_count = len(proc_input)
        identity = tuple(range(stroke_count))
        non_identity_perms = [
            perm for perm in itertools.permutations(range(stroke_count)) if perm != identity
        ]

        best_dist = float("inf")
        best_perm: tuple[int, ...] | None = None
        best_tpl: TemplateRecord | None = None
        best_per_stroke: list[float] = []

        for tpl, diag_dists in candidate_fwd_dists:
            pair_dists: list[list[float]] = [
                [0.0] * stroke_count for _ in range(stroke_count)
            ]
            for in_idx in range(stroke_count):
                for tpl_idx in range(stroke_count):
                    if in_idx == tpl_idx:
                        pair_dists[in_idx][tpl_idx] = diag_dists[in_idx]
                    else:
                        d = compute_stroke_dtw(
                            proc_input[in_idx],
                            tpl.strokes[tpl_idx],
                            window=self.window,
                            return_path=False,
                            backend=self.backend,
                        )
                        assert isinstance(d, float)
                        pair_dists[in_idx][tpl_idx] = d

            for perm in non_identity_perms:
                per_stroke = [
                    pair_dists[perm[tpl_idx]][tpl_idx]
                    for tpl_idx in range(stroke_count)
                ]
                dist = float(np.mean(per_stroke))
                if dist < best_dist:
                    best_dist = dist
                    best_perm = perm
                    best_tpl = tpl
                    best_per_stroke = per_stroke

        return best_dist, best_perm, best_tpl, best_per_stroke

    def _find_reversed_candidate(
        self,
        proc_input: Sequence[np.ndarray],
        candidate_fwd_dists: Sequence[tuple[TemplateRecord, list[float]]],
    ) -> tuple[float, TemplateRecord | None, list[int]]:
        """Check whether reversing strokes matches another filtered candidate better.

        Reuses already-computed forward stroke distances to avoid duplicate DTW calls.
        """
        rev_input = [
            np.ascontiguousarray(stroke[::-1], dtype=np.float64)
            for stroke in proc_input
        ]
        best_rev_dist = float("inf")
        best_rev_tpl: TemplateRecord | None = None
        best_rev_indices: list[int] = []

        for tpl, fwd_dists in candidate_fwd_dists:
            cand_dists: list[float] = []
            cand_rev_indices: list[int] = []
            for idx, (rev_stroke, tpl_stroke, d_fwd) in enumerate(
                zip(rev_input, tpl.strokes, fwd_dists), start=1
            ):
                d_rev = compute_stroke_dtw(
                    rev_stroke,
                    tpl_stroke,
                    window=self.window,
                    return_path=False,
                    backend=self.backend,
                )
                assert isinstance(d_rev, float)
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

        return best_rev_dist, best_rev_tpl, best_rev_indices

    @staticmethod
    def _format_kakijun_message(
        order_correct: bool,
        reversed_strokes: Sequence[int],
        reversed_alt_match: bool,
        matched_tpl: TemplateRecord,
        detected_order: Sequence[int],
    ) -> str:
        """Build a concise human-readable kakijun feedback message."""
        if order_correct and not reversed_strokes:
            return "Stroke order and direction look correct."
        if order_correct and reversed_alt_match:
            return (
                f"Stroke(s) {list(reversed_strokes)} appear drawn in the reverse direction "
                f"(matches '{matched_tpl.char}' / {matched_tpl.romaji} when reversed)."
            )
        if order_correct:
            return (
                f"Stroke order looks correct, but stroke(s) {list(reversed_strokes)} "
                f"appear drawn in the reverse direction."
            )
        if not reversed_strokes:
            return (
                f"Stroke order appears incorrect for '{matched_tpl.char}' "
                f"({matched_tpl.romaji}); matched permutation order {list(detected_order)}."
            )
        return (
            f"Stroke order appears incorrect for '{matched_tpl.char}' "
            f"({matched_tpl.romaji}); matched permutation order {list(detected_order)} "
            f"and stroke(s) {list(reversed_strokes)} appear reversed."
        )

    def _diagnose_kakijun(
        self,
        proc_input: Sequence[np.ndarray],
        candidate_fwd_dists: Sequence[tuple[TemplateRecord, list[float]]],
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
            best_perm_dist, best_perm, best_perm_tpl, best_perm_stroke_dists = (
                self._find_best_permutation(proc_input, candidate_fwd_dists)
            )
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
        # backwards misclassified as another char), check reversed candidates.
        reversed_alt_match = False
        if (
            order_correct
            and not reversed_strokes
            and best_normal_dist > self.order_threshold
        ):
            best_rev_dist, best_rev_tpl, best_rev_indices = (
                self._find_reversed_candidate(proc_input, candidate_fwd_dists)
            )
            if (
                best_rev_tpl is not None
                and best_rev_dist < self.improvement_ratio * best_normal_dist
            ):
                matched_tpl = best_rev_tpl
                reversed_strokes = best_rev_indices
                reversed_alt_match = True

        message = self._format_kakijun_message(
            order_correct=order_correct,
            reversed_strokes=reversed_strokes,
            reversed_alt_match=reversed_alt_match,
            matched_tpl=matched_tpl,
            detected_order=detected_order,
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
        best_by_class: dict[str, tuple[float, TemplateRecord, list[float]]] = {}
        candidate_fwd_dists: list[tuple[TemplateRecord, list[float]]] = []

        for tpl in candidates:
            dist, per_stroke = compute_character_distance(
                proc_input,
                tpl.strokes,
                window=self.window,
                backend=self.backend,
            )
            class_dists.setdefault(tpl.unicode, []).append(dist)
            class_meta.setdefault(tpl.unicode, tpl)
            candidate_fwd_dists.append((tpl, per_stroke))

            prev_best = best_by_class.get(tpl.unicode)
            if prev_best is None or dist < prev_best[0]:
                best_by_class[tpl.unicode] = (dist, tpl, per_stroke)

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

        top1_unicode = ranked_classes[0][1].unicode
        best_normal_dist, best_normal_tpl, best_normal_stroke_dists = best_by_class[
            top1_unicode
        ]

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
                candidate_fwd_dists=candidate_fwd_dists,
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
