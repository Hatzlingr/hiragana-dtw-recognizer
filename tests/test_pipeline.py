"""Automated Phase 3 pipeline verification tests."""

from __future__ import annotations

import ast
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from src.classifier import HiraganaDTWClassifier
from src.dtw import (
    ACTIVE_BACKEND,
    DTW_WINDOW,
    HAS_C_EXTENSION,
    compute_stroke_dtw,
    get_dtw_backend_info,
)
from src.preprocessing import NUM_POINTS, preprocess_strokes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "data" / "templates"
SRC_DIR = PROJECT_ROOT / "src"

FORBIDDEN_MODULES = {
    "torch",
    "tensorflow",
    "keras",
    "easyocr",
    "pytesseract",
    "cv2",
}


@pytest.fixture(scope="module")
def classifier() -> HiraganaDTWClassifier:
    """Shared classifier loaded with all 46 KanjiVG templates."""
    return HiraganaDTWClassifier(templates_dir=TEMPLATES_DIR)


def _load_template(unicode_hex: str) -> dict:
    path = TEMPLATES_DIR / f"{unicode_hex}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_dtw_backend_and_guardrails() -> None:
    """Verify primary backend, C-extension availability, warping path, fallback, and 2D guardrail."""
    info = get_dtw_backend_info()
    print(f"\n[DTW Backend Info] {info}")
    assert ACTIVE_BACKEND == "dtaidistance"
    assert HAS_C_EXTENSION is True
    assert info["default_window"] == DTW_WINDOW == 6

    shi = _load_template("03057")
    s = preprocess_strokes(shi["strokes"])[0]
    assert s.shape == (NUM_POINTS, 2)
    assert s.dtype == np.float64
    assert s.flags.c_contiguous

    # Warping path mode on primary backend
    dist, path = compute_stroke_dtw(s, s, window=DTW_WINDOW, return_path=True)
    assert dist == pytest.approx(0.0, abs=1e-9)
    assert len(path) >= NUM_POINTS
    assert path[0] == (0, 0) and path[-1] == (NUM_POINTS - 1, NUM_POINTS - 1)

    # Fallback backend sanity check
    fb_dist = compute_stroke_dtw(s, s, window=DTW_WINDOW, return_path=False, backend="fastdtw")
    assert fb_dist == pytest.approx(0.0, abs=1e-9)

    # Strict 2D guardrail: flattened 1D (64,) array must be rejected
    with pytest.raises(ValueError):
        compute_stroke_dtw(s.reshape(-1), s.reshape(-1))


def test_all_46_templates_self_match(classifier: HiraganaDTWClassifier) -> None:
    """Every KanjiVG template must achieve 100% Top-1 self-match with distance ~0.0."""
    tpl_files = sorted(TEMPLATES_DIR.glob("*.json"))
    assert len(tpl_files) == 46

    for path in tpl_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        res = classifier.predict(data["strokes"], k=1, check_kakijun=True)
        assert res["status"] == "ok"
        assert res["backend"] == ACTIVE_BACKEND
        assert res["input_stroke_count"] == data["stroke_count"]
        assert len(res["predictions"]) >= 1

        top1 = res["predictions"][0]
        assert top1["char"] == data["char"], f"Expected {data['char']}, got {top1['char']}"
        assert top1["unicode"] == data["unicode"]
        assert top1["distance"] == pytest.approx(0.0, abs=1e-6)

        # Clean self-match must skip expensive order permutations
        assert res["kakijun"] is not None
        assert res["kakijun"]["checked_permutations"] is False
        assert res["kakijun"]["order_correct"] is True
        assert res["kakijun"]["reversed_strokes"] == []


def test_translation_scale_and_noise_invariance(classifier: HiraganaDTWClassifier) -> None:
    """Translated, uniformly scaled, and slightly noisy inputs still match Top-1."""
    rng = np.random.default_rng(42)
    sample_unicodes = [
        "03057",  # し (1)
        "03093",  # ん (1)
        "03053",  # こ (2)
        "03081",  # め (2)
        "0306c",  # ぬ (2)
        "03042",  # あ (3)
        "0307b",  # ほ (4)
    ]

    for unicode_hex in sample_unicodes:
        data = _load_template(unicode_hex)
        scale = float(rng.uniform(0.5, 4.0))
        shift = rng.uniform(-250.0, 250.0, size=2)
        noisy_strokes = []
        for stroke in data["strokes"]:
            arr = np.asarray(stroke, dtype=np.float64)
            noise = rng.normal(loc=0.0, scale=0.8, size=arr.shape)
            transformed = (arr + noise) * scale + shift
            noisy_strokes.append(transformed.tolist())

        res = classifier.predict(noisy_strokes, k=1, check_kakijun=True)
        assert res["status"] == "ok"
        assert res["predictions"][0]["char"] == data["char"]
        assert res["kakijun"]["checked_permutations"] is False
        assert res["kakijun"]["order_correct"] is True


def test_lazy_kakijun_swapped_strokes_ko(classifier: HiraganaDTWClassifier) -> None:
    """Clean こ skips permutations; swapped strokes of こ trigger order_correct=False."""
    ko = _load_template("03053")

    clean_res = classifier.predict(ko["strokes"], k=1, check_kakijun=True)
    assert clean_res["predictions"][0]["char"] == "こ"
    assert clean_res["kakijun"]["checked_permutations"] is False
    assert clean_res["kakijun"]["order_correct"] is True

    swapped_strokes = [ko["strokes"][1], ko["strokes"][0]]
    swap_res = classifier.predict(swapped_strokes, k=1, check_kakijun=True)
    assert swap_res["status"] == "ok"
    assert swap_res["kakijun"]["checked_permutations"] is True
    assert swap_res["kakijun"]["order_correct"] is False
    assert swap_res["kakijun"]["detected_order"] == [2, 1]
    assert swap_res["kakijun"]["matched_char"] == "こ"
    assert swap_res["kakijun"]["reversed_strokes"] == []


def test_reversed_stroke_detection_shi(classifier: HiraganaDTWClassifier) -> None:
    """Drawing し backwards triggers reversed_strokes=[1]."""
    shi = _load_template("03057")
    reversed_shi = [list(reversed(shi["strokes"][0]))]

    res = classifier.predict(reversed_shi, k=1, check_kakijun=True)
    assert res["status"] == "ok"
    assert res["kakijun"] is not None
    assert res["kakijun"]["reversed_strokes"] == [1]


def test_no_match_for_unsupported_stroke_count(classifier: HiraganaDTWClassifier) -> None:
    """Inputs with stroke counts absent from templates return status='no_match'."""
    dummy_5_strokes = [[[0.0, float(i)], [10.0, float(i)]] for i in range(5)]
    res = classifier.predict(dummy_5_strokes)
    assert res["status"] == "no_match"
    assert res["input_stroke_count"] == 5
    assert res["predictions"] == []
    assert res["kakijun"] is None


def test_multi_template_few_shot_loader(tmp_path: Path) -> None:
    """Classifier loads extra <unicode>_<variant>.json files and supports k > 1."""
    for code in ("03053", "03044", "0308a"):  # こ, い, り (all 2-stroke)
        shutil.copy2(TEMPLATES_DIR / f"{code}.json", tmp_path / f"{code}.json")

    # Add a slightly perturbed human-style variant of こ
    ko_data = _load_template("03053")
    ko_variant = dict(ko_data)
    ko_variant["source"] = "human"
    ko_variant["strokes"] = [
        [[pt[0] + 0.5, pt[1] - 0.5] for pt in stroke]
        for stroke in ko_data["strokes"]
    ]
    (tmp_path / "03053_var1.json").write_text(
        json.dumps(ko_variant, ensure_ascii=False), encoding="utf-8"
    )

    clf = HiraganaDTWClassifier(templates_dir=tmp_path)
    assert len(clf.templates) == 4

    res = clf.predict(ko_data["strokes"], k=2, check_kakijun=True)
    assert res["status"] == "ok"
    assert len(res["predictions"]) == 3  # 3 unique classes despite 4 template files
    assert res["predictions"][0]["char"] == "こ"


def test_single_prediction_latency_under_100ms(classifier: HiraganaDTWClassifier) -> None:
    """Single CPU prediction must complete well under 100ms."""
    ko = _load_template("03053")  # 2-stroke bucket (largest bucket: 17 templates)
    # Warm-up
    classifier.predict(ko["strokes"], k=1, check_kakijun=True)

    runs = 20
    t0 = time.perf_counter()
    for _ in range(runs):
        classifier.predict(ko["strokes"], k=1, check_kakijun=True)
    avg_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    print(f"\n[Latency Benchmark] 2-stroke prediction (17 templates): {avg_ms:.2f} ms avg")
    assert avg_ms < 100.0


def test_no_forbidden_imports_in_src() -> None:
    """Verify zero forbidden libraries or KNeighborsClassifier imports in src/."""
    for py_file in sorted(SRC_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in FORBIDDEN_MODULES, (
                        f"Forbidden import {alias.name} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                root_mod = module.split(".")[0]
                assert root_mod not in FORBIDDEN_MODULES, (
                    f"Forbidden import from {module} in {py_file.name}"
                )
                for alias in node.names:
                    assert alias.name != "KNeighborsClassifier", (
                        f"Forbidden KNeighborsClassifier import in {py_file.name}"
                    )


def test_vercel_path_middleware_simulation() -> None:
    """Verify Vercel /api/index rewrites restore original PATH_INFO cleanly."""
    from api.index import app as vercel_app

    client = vercel_app.test_client()

    # Direct PATH_INFO="/api/index" must serve index.html (HTTP 200)
    r_root_direct = client.get("/api/index")
    assert r_root_direct.status_code == 200
    html_direct = r_root_direct.get_data(as_text=True)
    assert "Hiragana DTW Recognizer" in html_direct
    assert "Top-3 Predictions" in html_direct
    assert "Sample Recorder" not in html_direct

    # Rewrite with ?__path=/, /static/*, /api/characters, /api/predict
    r_root_qs = client.get("/api/index?__path=/")
    assert r_root_qs.status_code == 200
    assert "Hiragana DTW Recognizer" in r_root_qs.get_data(as_text=True)

    assert client.get("/api/index?__path=/static/canvas.js").status_code == 200
    assert client.get("/api/index?__path=/static/style.css").status_code == 200

    r_chars = client.get("/api/index?__path=/api/characters")
    assert r_chars.status_code == 200
    assert len(r_chars.get_json()) == 46

    ko = _load_template("03053")
    r_pred = client.post(
        "/api/index?__path=/api/predict",
        json={"strokes": ko["strokes"], "k": 1, "check_kakijun": True},
    )
    assert r_pred.status_code == 200
    assert r_pred.get_json()["predictions"][0]["char"] == "こ"

    # Header fallback when __path is absent
    r_hdr = client.get("/api/index", headers={"X-Matched-Path": "/api/characters"})
    assert r_hdr.status_code == 200
    assert len(r_hdr.get_json()) == 46

    # Recorder remains disabled (HTTP 403) in Vercel mode
    assert client.get("/api/index?__path=/record").status_code == 403
    assert (
        client.post(
            "/api/index?__path=/api/record",
            json={"unicode": "03053", "char": "こ", "romaji": "ko", "strokes": ko["strokes"]},
        ).status_code
        == 403
    )
