
# Execution Roadmap

Execute strictly ONE phase per turn. Stop and report verification output before proceeding.

## Phase 1: Skeleton, 46-Hiragana Map, Auto-Downloader & SVG Parser

**Build:**

1. Create directory structure from `SPEC.md` and `requirements.txt`.
2. Create `data/hiragana_map.json` with all 46 standard Gojuon Hiragana (`あ`–`ん`, accurate 5-digit lowercase hex Unicode & romaji).
3. Implement `src/parser.py` with CLI support to:
   - Auto-download the 46 KanjiVG `.svg` files into `data/raw/` via `urllib.request`.
   - Parse stroke paths (`kvg:*-s*`) via `svgpathtools` into `data/templates/<unicode>.json`.

**Done When:**

- `data/hiragana_map.json` has exactly 46 unique Gojuon entries (no dakuten, small kana, `ゐ`, `ゑ`).
- Running `python -m src.parser` downloads 46 SVGs and writes 46 schema-valid JSONs to `data/templates/`.
- Spot check confirms stroke counts: `し=1`, `こ=2`, `あ=3`, `ほ=4`.

---

## Phase 2: Preprocessing & Visual Sanity Check

**Build:**

1. Implement `src/preprocessing.py` (whole-character centering, aspect-ratio scaling, arc-length resampling to `N=32`, C-contiguous `float64`).
2. Generate `outputs/plots/sanity_preprocessing.png` comparing raw vs. preprocessed strokes for `し` (1), `こ` (2), and `あ` (3).

**Done When:**

- Every resampled stroke has exact shape `(32, 2)` and `dtype=float64`.
- Plot renders all characters **upright** (`ax.invert_yaxis()`), multi-stroke spacing on `こ` and `あ` is preserved, and the 32 sample points are evenly spaced along each curve.

---

## Phase 3: Constrained 2D DTW, Custom k-NN, Lazy Kakijun & Unit Tests

**Build:**

1. Implement `src/dtw.py` using `dtaidistance.dtw_ndim` (`window=6`) with automatic `fastdtw` fallback and multi-stroke aggregation.
2. Implement `HiraganaDTWClassifier` in `src/classifier.py` (pre-filter, custom k-NN Top-3, lazy *kakijun* check, multi-template loader).
3. Write `tests/test_pipeline.py` testing:
   - 100% Top-1 self-match across all 46 KanjiVG templates (distance ~0.0).
   - Translated + scaled + slight Gaussian noise still matches Top-1.
   - Lazy *kakijun* stays skipped (`checked_permutations=False`) on clean match, and triggers `order_correct=False` when strokes of `こ` are swapped.
   - Reversed stroke on `し` triggers `reversed_strokes=[1]`.
   - Latency benchmark for single prediction (< 100ms on CPU).

**Done When:**

- `pytest tests/test_pipeline.py` passes 100% and prints active DTW backend (`dtaidistance` preferred).
- Zero forbidden imports (`KNeighborsClassifier`, deep learning/OCR libs) and zero 1D flattening.

---

## Phase 4: Flask + HTML5 Canvas Demo & Sample Recorder

**Build:**

1. Implement `app/demo.py`, `app/templates/index.html`, `app/templates/record.html`, `app/static/canvas.js`, and `app/static/style.css`.
2. Wire `/api/predict`, `/api/record`, and `/api/characters` matching `SPEC.md`.
3. Show stroke numbers on canvas, Top-3 prediction bars with DTW distances, active backend badge, and *kakijun* feedback banner.

**Done When:**

- `python -m app.demo` serves cleanly on `http://127.0.0.1:5000`.
- Drawing `あ`, `こ`, `し` returns accurate Top-3 predictions in < 150ms.
- `/record` saves valid JSON files into `data/test_samples/` with auto-incrementing IDs.

---

## Phase 5: Evaluation Script & Presentation Plots

**Build:**

1. Implement `src/evaluator.py` using `scikit-learn` (`accuracy_score`, `confusion_matrix`, `classification_report`) over `data/test_samples/`.
2. Report Top-1 accuracy, Top-3 accuracy, and dedicated error breakdown for confusable groups (`め/ぬ`, `あ/お`, `わ/れ/ね`, `さ/き`).
3. Export 3 high-DPI upright plots to `outputs/plots/`:
   - `raw_vs_resampled.png`
   - `dtw_warping_path.png` (2D warping links between sample and template)
   - `confusion_matrix.png`

**Done When:**

- `python -m src.evaluator` runs cleanly (handling both populated `test_samples/` and a `--synthetic` fallback mode if samples aren't recorded yet) and saves all 3 legible PNGs.
