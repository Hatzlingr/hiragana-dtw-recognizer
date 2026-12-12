
# Technical Specification

## 1. Scope & Deliverables

- **Classes:** Exactly **46 standard Gojuon Hiragana** (`あ` through `ん`, Unicode `03042`–`03093` filtered to basic kana).
- **Excluded:** Dakuten/handakuten (`が`, `ぱ`, etc.), small kana (`ぁ`, `っ`, `ゃ`, etc.), and archaic kana (`ゐ`, `ゑ`).
- **Deliverables:**
  1. Auto-downloader + KanjiVG SVG parser producing 46 clean JSON templates.
  2. Modular preprocessing, constrained 2D DTW, custom k-NN Top-3, and lazy *kakijun* engine.
  3. Flask + HTML5 Canvas web app for **Live Demo** (`/`) and **Human Sample Recording** (`/record`).
  4. Offline evaluator generating Top-1/Top-3 accuracy, confusion matrix, confusable-pair error report (`め/ぬ`, `あ/お`, `わ/れ/ね`, `さ/き`), and presentation PNG plots.

---

## 2. Architecture & Dependencies

```text
hiragana-dtw-recognizer/
├── RULES.md
├── SPEC.md
├── TASKS.md
├── requirements.txt
├── data/
│   ├── hiragana_map.json       # 46 Gojuon entries: unicode, char, romaji
│   ├── raw/                    # 46 auto-downloaded KanjiVG .svg files
│   ├── templates/              # KanjiVG JSON templates (+ optional few-shot human templates)
│   └── test_samples/           # Human-drawn test samples from /record
├── src/
│   ├── __init__.py
│   ├── parser.py               # Auto-downloads 46 KanjiVG SVGs + parses to JSON templates
│   ├── preprocessing.py        # Whole-char normalization + arc-length resampling (N=32)
│   ├── dtw.py                  # dtaidistance.dtw_ndim (window=6) + fastdtw fallback + multi-stroke
│   ├── classifier.py           # Pre-filter + custom k-NN Top-3 + lazy kakijun check
│   └── evaluator.py            # Metrics + presentation plots in outputs/plots/
├── app/
│   ├── demo.py                 # Flask server + JSON APIs
│   ├── templates/
│   │   ├── index.html          # Live Demo UI
│   │   └── record.html         # Sample Recorder UI
│   └── static/
│       ├── style.css
│       └── canvas.js           # Pointer-event HTML5 Canvas (mouse + touchpad)
├── tests/
│   └── test_pipeline.py        # Automated pytest verification
└── outputs/
    └── plots/                  # Upright Matplotlib PNGs for slides
```

**`requirements.txt`:**

```text
numpy>=1.26.0
dtaidistance>=2.3.12
fastdtw>=0.3.4
scipy>=1.11.0
svgpathtools>=1.6.1
matplotlib>=3.8.0
scikit-learn>=1.4.0
flask>=3.0.0
pytest>=8.0.0
```

---

## 3. Data Schemas & API Contracts

### Coordinate Rules

- Top-left origin `(0, 0)`, Y increases downward.
- Points are strictly 2-element numeric lists `[x, y]` (never `{"x": ..., "y": ...}`).
- No timestamps in preprocessing/DTW; list index order encodes time.

### `data/hiragana_map.json`

```json
[
  { "unicode": "03042", "char": "あ", "romaji": "a" },
  { "unicode": "03053", "char": "こ", "romaji": "ko" }
]
```

### Template (`data/templates/<unicode>.json` or `<unicode>_<variant>.json`) & Sample (`data/test_samples/<romaji>_<id>.json`)

```json
{
  "unicode": "03053",
  "char": "こ",
  "romaji": "ko",
  "source": "kanjivg",
  "stroke_count": 2,
  "strokes": [
    [[34.75, 26.88], [52.10, 25.90], [65.30, 25.20]],
    [[30.00, 68.12], [56.80, 73.10], [72.00, 71.50]]
  ]
}
```

*(For `test_samples/`, `"source"` may be `"human"` or `"author": "user"`. Loader in `classifier.py` reads all `*.json` files in `data/templates/`, automatically supporting few-shot multi-template expansion if human variants are added later.)*

### Flask Endpoints (`app/demo.py`)

- `GET /` — Live Demo UI.
- `GET /record` — Test Sample Recorder UI.
- `GET /api/characters` — Returns `hiragana_map.json` with current sample counts per character.
- `POST /api/predict`
  - Request: `{"strokes": [[[x, y], ...], ...], "k": 1, "check_kakijun": true}`
  - Response:
    ```json
    {
      "status": "ok",
      "backend": "dtaidistance",
      "input_stroke_count": 2,
      "predictions": [
        { "char": "こ", "romaji": "ko", "unicode": "03053", "distance": 0.142 },
        { "char": "い", "romaji": "i", "unicode": "03044", "distance": 0.581 },
        { "char": "り", "romaji": "ri", "unicode": "0308a", "distance": 0.612 }
      ],
      "kakijun": {
        "checked_permutations": false,
        "order_correct": true,
        "detected_order": [1, 2],
        "reversed_strokes": [],
        "message": "Stroke order and direction look correct."
      }
    }
    ```
- `POST /api/record`
  - Request: `{"unicode": "03053", "char": "こ", "romaji": "ko", "author": "user", "strokes": [...]}`
  - Response: `{"status": "saved", "filepath": "data/test_samples/ko_001.json", "sample_count_for_char": 1}`

---

## 4. Algorithmic Specification

### 4.1 KanjiVG Auto-Downloader & SVG Parser (`src/parser.py`)

- **Auto-download:** Fetch only the 46 required SVGs using stdlib `urllib.request` from:
  `https://raw.githubusercontent.com/KanjiVG/kanjivg/master/kanji/{unicode}.svg`
  Save to `data/raw/{unicode}.svg` (skip if file already exists; add `--force` flag to re-download).
- **SVG Parsing:** Extract only stroke `<path>` elements whose `id` matches `kvg:{unicode}-s*` (inside `kvg:StrokePaths_*`), preserving exact document order (official Japanese *kakijun*). Ignore `<text>` stroke numbers.
- Sample each Bezier path densely (`M = 64` points) via `svgpathtools` into `[z.real, z.imag]` points and save clean JSON to `data/templates/{unicode}.json`.

### 4.2 Whole-Character Preprocessing (`src/preprocessing.py`)

Default `NUM_POINTS = 32`. Input: raw `strokes`. Output: list of `S` contiguous `np.float64` arrays of shape `(32, 2)`.

1. Remove empty strokes; raise `ValueError` if none remain.
2. **Global Bounding Box:** Concatenate all points across all strokes -> `min_x, min_y`, `max_x, max_y`.
   - `cx = (min_x + max_x) / 2.0`, `cy = (min_y + max_y) / 2.0`.
   - `half_scale = max(max_x - min_x, max_y - min_y) / 2.0`; if `half_scale < 1e-6`, set `half_scale = 1.0`.
3. **Center & Uniform Scale:** Map every point `(x, y)` to `[(x - cx) / half_scale, (y - cy) / half_scale]`.
4. **Per-Stroke Arc-Length Resampling:**
   - If stroke has 1 point or total arc length `L < 1e-6`, repeat that point `N` times.
   - Compute `seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)` and `cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))`.
   - Interpolate `x` and `y` independently at `np.linspace(0.0, L, N)` using `np.interp`, stack into `(N, 2)`, and wrap with `np.ascontiguousarray(..., dtype=np.float64)`.

### 4.3 Multi-Stroke Constrained DTW (`src/dtw.py`)

Default Sakoe-Chiba constraint: `DTW_WINDOW = 6` (prevents excessive temporal distortion between confusable pairs like `め/ぬ` and `し/く`).

- **Primary Backend (`dtaidistance`):**
  - Distance-only (fast path for classification):
    `raw = dtw_ndim.distance(s1, s2, window=window)` -> `norm_dist = float(raw / np.sqrt(len(s1)))`.
  - With warping path (only when `return_path=True`, e.g., for slide plots):
    `raw, paths = dtw_ndim.warping_paths(s1, s2, window=window)`; `path = dtw.best_path(paths)`; `norm_dist = float(raw / np.sqrt(len(s1)))`.
- **Fallback Backend (`fastdtw`):** Automatically used if `dtaidistance` import fails:
  - `raw, path = fastdtw(s1, s2, radius=window, dist=euclidean)`; `norm_dist = float(raw / len(path))`.
- **Multi-Stroke Aggregation (`compute_character_distance`):**
  - Requires `len(strokes_a) == len(strokes_b)`.
  - Compute `compute_stroke_dtw(strokes_a[i], strokes_b[i], window=window, return_path=False)` for each stroke `i`, return `(float(np.mean(dists)), dists)`.

### 4.4 Pre-Filtering, Custom k-NN & Lazy Kakijun (`src/classifier.py`)

Class `HiraganaDTWClassifier` loads and preprocesses all JSON files from `data/templates/` once at init.

1. **Stroke-Count Pre-Filtering:** Filter templates where `tpl.stroke_count == len(input_strokes)`. If empty, return `status="no_match"`.
2. **Custom k-NN Scoring (NO `sklearn`):**
   - Compute `compute_character_distance` against every filtered template.
   - Group scores by class (`unicode`): if `k == 1`, take minimum distance per class; if `k > 1` (few-shot mode), average the smallest `min(k, len(class_dists))` distances per class.
   - Sort ascending and return **Top-3** unique classes.
3. **Lazy Kakijun Diagnostics:**
   - **Direction Check (always lightweight — runs only against Top-1 template):** For each aligned stroke pair, compare `d_fwd` vs. `d_rev` using `input_stroke[::-1]`. If `d_rev < 0.75 * d_fwd`, flag 1-based stroke index in `reversed_strokes`.
   - **Lazy Order Permutation Check (`2 <= S <= 4`):** Run ONLY when `best_normal_dist > KAKIJUN_ORDER_THRESHOLD` (default `0.30`) or when `force_order_check=True`. Test all non-identity permutations (`itertools.permutations(range(S))`) across filtered candidates; if `best_perm_dist < 0.75 * best_normal_dist`, set `order_correct = False`, report the matched character and `detected_order` (1-based), and re-run direction check on the permuted alignment.

### 4.5 Canvas UX (`app/static/canvas.js`)

- Pointer Events (`pointerdown`, `pointermove`, `pointerup`, `pointerleave`) with `touch-action: none` for smooth touchpad drawing.
- Draw subtle stroke numbers (`1`, `2`, `3`...) at each stroke's starting point.
- Controls: **Predict**, **Undo Stroke**, **Clear**.
