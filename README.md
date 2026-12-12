# Online Handwritten Hiragana Recognition using 2D DTW & Stroke Trajectories

A lightweight, fully explainable **Pattern Recognition (*Pengenalan Pola*)** system for recognizing all **46 standard Gojuon Hiragana** (`あ`–`ん`) in real time from online stroke trajectories—**without deep learning or OCR frameworks**.

It pairs whole-character geometric normalization, arc-length resampling, Sakoe-Chiba constrained 2D Dynamic Time Warping (`dtaidistance` C-extension), manual k-NN Top-3 ranking, and **lazy *kakijun* (stroke order & direction) diagnostics**, wrapped in a clean **Flask + Vanilla HTML5 Canvas** web demo and sample recorder.

---

## Highlights

- **46 Standard Gojuon Classes (`あ`–`ん`):** Automated KanjiVG downloader and Bezier stroke parser preserving official Japanese stroke order (*kakijun*).
- **Real-Time CPU Inference (~1–2 ms):** Uses C-accelerated `dtaidistance.dtw_ndim` (`window = 6`) with $O(1)$ stroke-count pre-filtering and automatic `fastdtw` fallback.
- **Lazy *Kakijun* Diagnostics:** Flags reversed stroke directions and incorrect stroke ordering (including candidate-level detection for swapped strokes like `こ` and backwards single-stroke characters like `し`) without slowing down clean inputs.
- **Zero Heavy Frameworks:** Pure Python 3.10+, NumPy, Flask, and Vanilla HTML/CSS/JS Pointer-Events Canvas (works smoothly with mouse, touchpad, and stylus).
- **Presentation-Ready Evaluation:** Automated Top-1/Top-3 accuracy, confusion matrix, confusable-pair error analysis (`め/ぬ`, `あ/お`, `わ/れ/ね`, `さ/き`), and 300-DPI upright plots.

---

## Method Pipeline

```text
Raw Pointer Strokes [[[x, y], ...], ...]
        │
        ▼
1. Whole-Character Normalization (src/preprocessing.py)
   • Global bounding box across ALL strokes combined (preserves inter-stroke layout)
   • Center at (0, 0) & uniform scale by half_scale = max(W, H) / 2 (preserves aspect ratio)
        │
        ▼
2. Per-Stroke Arc-Length Resampling (src/preprocessing.py)
   • Interpolate along cumulative Euclidean arc length to N = 32 points per stroke
   • Strict C-contiguous float64 arrays of shape (32, 2) — never flattened to 1D
        │
        ▼
3. Stroke-Count Pre-Filtering & Constrained 2D DTW (src/dtw.py)
   • Compare only against templates matching input stroke count S ∈ {1, 2, 3, 4}
   • Primary: dtaidistance.dtw_ndim (Sakoe-Chiba window = 6, C-ext), normalized by sqrt(N)
   • Fallback: fastdtw + scipy Euclidean distance if dtaidistance is unavailable
   • Multi-stroke score = mean per-stroke normalized DTW distance
        │
        ▼
4. Manual k-NN Top-3 Ranking & Lazy Kakijun (src/classifier.py)
   • Custom per-class k-NN aggregation (supports few-shot multi-template expansion)
   • Always runs lightweight Top-1 direction check (d_rev < 0.75 * d_fwd)
   • Lazily checks stroke-order permutations (2 <= S <= 4) & candidate reversals ONLY
     when best normal distance > 0.30 (zero overhead on clean matches)
```

---

## Visual Previews

### 1. Whole-Character Normalization & Arc-Length Resampling (`N = 32`)
![Raw vs Resampled Hiragana Strokes](outputs/plots/raw_vs_resampled.png)

### 2. Constrained 2D DTW Alignment & Sakoe-Chiba Band (`window = 6`)
![2D DTW Warping Path and Sakoe-Chiba Cost Matrix](outputs/plots/dtw_warping_path.png)

### 3. 46-Class Confusion Matrix (`--synthetic` Benchmark)
![Hiragana DTW Confusion Matrix](outputs/plots/confusion_matrix.png)

---

## Verified Benchmarks

| Check / Benchmark | Result |
| :--- | :--- |
| Automated unit & pipeline tests (`pytest tests/test_pipeline.py`) | **9 / 9 passed** |
| KanjiVG template self-match (all 46 Gojuon characters) | **100.00% Top-1** (`dist ≈ 0.0`) |
| Single prediction latency (2-stroke bucket, 17 templates, C-ext active) | **~2.2 ms** on CPU |
| Synthetic augmented evaluation (138 samples, 46 classes, seed 42) | **100.00% Top-1 / 100.00% Top-3** (`1.22 ms` avg) |

---

## Project Structure

```text
hiragana-dtw-recognizer/
├── data/
│   ├── hiragana_map.json        # 46 standard Gojuon entries (unicode, char, romaji)
│   ├── raw/                     # Auto-downloaded KanjiVG .svg files (gitignored)
│   ├── templates/               # 46 parsed KanjiVG JSON templates (+ optional human variants)
│   └── test_samples/            # Human-drawn test samples saved from /record
├── src/
│   ├── parser.py                # KanjiVG SVG auto-downloader & Bezier stroke parser
│   ├── preprocessing.py         # Whole-char normalization & arc-length resampling (N=32)
│   ├── dtw.py                   # Constrained 2D DTW (dtaidistance + fastdtw fallback)
│   ├── classifier.py            # Pre-filter, manual k-NN Top-3, lazy kakijun diagnostics
│   └── evaluator.py             # Top-1/Top-3 metrics, confusable pairs, 300-DPI plots
├── api/
│   └── index.py                 # Vercel serverless Flask entrypoint
├── app/
│   ├── demo.py                  # Flask server & JSON APIs (/, /record, /api/*)
│   ├── templates/               # index.html (Live Demo) & record.html (Sample Recorder)
│   └── static/                  # canvas.js (Pointer Events) & style.css
├── tests/
│   └── test_pipeline.py         # Pytest suite (accuracy, invariance, kakijun, guardrails)
├── outputs/
│   └── plots/                   # Presentation-ready 300-DPI upright PNGs
├── vercel.json                  # Vercel routing config
├── requirements.txt             # Lean runtime dependencies (Flask, NumPy, dtaidistance)
└── requirements-dev.txt         # Full local dev, parser, testing & plotting dependencies
```

---

## Quickstart

### 1. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### 2. Download KanjiVG SVGs & Build the 46 JSON Templates
*(Skips already-downloaded files; pass `--force` to re-download.)*
```bash
python -m src.parser
```

### 3. Run the Test Suite
```bash
pytest -v tests/test_pipeline.py
```

### 4. Launch the Live Demo & Human Sample Recorder
```bash
python -m app.demo
```
- **Live Demo:** `http://127.0.0.1:5000/` — draw any Hiragana character to see Top-3 predictions, DTW distance bars, inference latency, and *kakijun* feedback.
- **Sample Recorder:** `http://127.0.0.1:5000/record` — quickly collect human handwritten test samples into `data/test_samples/` (enabled locally by default; disabled on Vercel via `ENABLE_RECORDER=false`).

### 5. Deploy to Vercel (Free Hobby Tier)
1. Push this repository to GitHub.
2. Import the repository at [vercel.com/new](https://vercel.com/new) and click **Deploy** (zero extra config needed — `vercel.json`, `api/index.py`, and lean `requirements.txt` are preconfigured).

### 6. Run Offline Evaluation & Export 300-DPI Plots
```bash
# Synthetic augmented benchmark across all 46 Gojuon classes:
python -m src.evaluator --synthetic

# Evaluate real human samples recorded in data/test_samples/:
python -m src.evaluator
```

---

## Attribution & License

Hiragana reference stroke trajectories in `data/templates/` are derived from **KanjiVG** (Copyright © Ulrich Apel, [kanjivg.tagaini.net](https://kanjivg.tagaini.net/)), licensed under the **Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)** license ([creativecommons.org/licenses/by-sa/3.0](https://creativecommons.org/licenses/by-sa/3.0/)). Any redistribution of the derived KanjiVG template data must retain attribution to KanjiVG and be shared under a compatible CC BY-SA 3.0 license.
