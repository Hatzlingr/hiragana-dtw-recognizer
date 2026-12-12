
# AI Agent Rules & Guardrails

Project: **Online Handwritten Hiragana Recognition using Stroke Trajectory & Dynamic Time Warping (DTW)** for a Pattern Recognition (*Pengenalan Pola*) course.

Read `SPEC.md` and `TASKS.md` completely before writing any code.

## 1. Execution Discipline

- **One phase at a time:** Strictly execute ONLY the requested phase from `TASKS.md`. Do not jump ahead.
- **Single source of truth:** Never alter JSON schemas, coordinate formats, or folder paths defined in `SPEC.md` without explicit approval.
- **Verify every phase:** Run the phase's verification script/test and report concrete results (counts, shapes, timing, pass/fail) before stopping.
- **Explainable code:** Write clean Python 3.10+ with type hints and concise docstrings suitable for live code walkthroughs in class.

## 2. Library vs. Manual Code Policy

- **ALLOWED LIBRARIES:**
  - `numpy` (array ops, preprocessing, math)
  - `dtaidistance` (**PRIMARY** exact 2D DTW via `dtw_ndim` with Sakoe-Chiba `window`)
  - `fastdtw` + `scipy` (`scipy.spatial.distance.euclidean`) (**FALLBACK** only if `dtaidistance` is unavailable)
  - `svgpathtools` (KanjiVG Bezier curve extraction)
  - `matplotlib` (debug & presentation plots)
  - `scikit-learn` (**ONLY** for metrics: `accuracy_score`, `confusion_matrix`, `classification_report`)
  - `flask` (lightweight web server for HTML5 Canvas demo & recorder)
  - Standard library (`urllib.request`, `json`, `pathlib`, `itertools`, `xml.etree.ElementTree`)
- **FORBIDDEN:**
  - Deep learning / OCR / CV libraries (`torch`, `tensorflow`, `keras`, `easyocr`, `pytesseract`, `opencv-python`).
  - `sklearn.neighbors.KNeighborsClassifier` (never delegate classification to `scikit-learn`).
  - Heavy frontend stacks (React, Vue, Next.js, Tailwind build tools, FastAPI). Use **Flask + Vanilla HTML/CSS/JS + HTML5 Canvas** only.
- **MANDATORY MANUAL IMPLEMENTATIONS:**
  1. `src/preprocessing.py`: Whole-character centering, aspect-ratio preserving scaling, and per-stroke arc-length resampling (`N = 32`).
  2. `src/dtw.py`: Backend wrapper (`dtaidistance.dtw_ndim` + `fastdtw` fallback) and multi-stroke aggregation.
  3. `src/classifier.py`: Stroke-count pre-filtering, custom k-NN Top-3 ranking, and lazy *kakijun* (order & direction) diagnostics.

## 3. Critical Anti-Bug Guardrails (NEVER VIOLATE)

1. **Whole-Character Normalization ONLY:** Compute global `min_x, max_x, min_y, max_y` across **all points of all strokes combined**. NEVER normalize strokes independently (this destroys relative stroke layout, e.g., collapsing `こ` into overlapping lines).
2. **Preserve Aspect Ratio:** Divide both X and Y by the **same single scalar** based on `max(width, height)`. Guard against zero division (`half_scale < 1e-6`).
3. **Arc-Length Resampling ONLY:** Resample each stroke to `N = 32` points by interpolating along **cumulative Euclidean arc length**. NEVER resample by array index (`np.linspace(0, len(pts)-1, 32)`).
4. **Strict 2D Contiguous Arrays for DTW:** Pass strokes to DTW as C-contiguous `np.float64` arrays of shape `(32, 2)`. NEVER flatten `(32, 2)` into 1D `(64,)`.
5. **Upright Matplotlib Plots:** SVG KanjiVG and HTML5 Canvas both use top-left `(0, 0)` with Y increasing downward. Always apply `ax.invert_yaxis()` and `ax.set_aspect('equal')` on every character plot.
