"""Flask server for Online Handwritten Hiragana DTW Live Demo & Recorder.

Endpoints:
    GET  /                Live Demo UI
    GET  /record          Human Test Sample Recorder UI
    GET  /api/characters  46 Gojuon Hiragana with current sample counts
    POST /api/predict     Predict Top-3 Hiragana + lazy kakijun diagnostics
    POST /api/record      Save a human-drawn sample to data/test_samples/
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from src.classifier import DEFAULT_TEMPLATES_DIR, HiraganaDTWClassifier
from src.dtw import ACTIVE_BACKEND, HAS_C_EXTENSION

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAP_PATH = PROJECT_ROOT / "data" / "hiragana_map.json"
DEFAULT_TEST_SAMPLES_DIR = PROJECT_ROOT / "data" / "test_samples"

_ROMAJI_SAFE_RE = re.compile(r"^[a-z]+$")


def _parse_bool_env(name: str, default: bool = True) -> bool:
    """Parse a boolean environment variable with a safe default."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _load_hiragana_map(map_path: Path) -> list[dict[str, str]]:
    with map_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _count_samples_by_unicode(samples_dir: Path) -> dict[str, int]:
    """Count existing saved JSON test samples grouped by Unicode code point."""
    counts: dict[str, int] = {}
    if not samples_dir.exists():
        return counts

    for path in samples_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            code = str(data.get("unicode", "")).strip().lower()
            if code:
                counts[code] = counts.get(code, 0) + 1
        except (OSError, json.JSONDecodeError):
            continue
    return counts


def _next_sample_filepath(samples_dir: Path, romaji: str) -> Path:
    """Return the next auto-incrementing ``<romaji>_<NNN>.json`` file path."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(romaji)}_(\d+)\.json$")
    max_id = 0
    for path in samples_dir.glob(f"{romaji}_*.json"):
        m = pattern.match(path.name)
        if m:
            max_id = max(max_id, int(m.group(1)))
    return samples_dir / f"{romaji}_{max_id + 1:03d}.json"


def _clean_raw_strokes(raw_strokes: Any) -> list[list[list[float]]]:
    """Validate and coerce incoming JSON strokes into strict ``[[x, y], ...]`` lists."""
    if not isinstance(raw_strokes, list) or len(raw_strokes) == 0:
        raise ValueError("'strokes' must be a non-empty list of strokes.")

    cleaned: list[list[list[float]]] = []
    for stroke in raw_strokes:
        if not isinstance(stroke, list) or len(stroke) == 0:
            continue
        pts: list[list[float]] = []
        for pt in stroke:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError("Each point must be a 2-element numeric list [x, y].")
            x, y = float(pt[0]), float(pt[1])
            pts.append([round(x, 3), round(y, 3)])
        if pts:
            cleaned.append(pts)

    if not cleaned:
        raise ValueError("No non-empty strokes provided.")
    return cleaned


def create_app(
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    test_samples_dir: Path = DEFAULT_TEST_SAMPLES_DIR,
    map_path: Path = DEFAULT_MAP_PATH,
    enable_recorder: bool | None = None,
) -> Flask:
    """Create and configure the Flask application instance."""
    flask_app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent / "static"),
    )
    flask_app.config["JSON_AS_ASCII"] = False
    flask_app.config["TEST_SAMPLES_DIR"] = Path(test_samples_dir)
    flask_app.config["MAP_PATH"] = Path(map_path)
    flask_app.config["ENABLE_RECORDER"] = (
        _parse_bool_env("ENABLE_RECORDER", default=True)
        if enable_recorder is None
        else bool(enable_recorder)
    )

    hiragana_map = _load_hiragana_map(Path(map_path))
    valid_by_unicode = {entry["unicode"]: entry for entry in hiragana_map}
    classifier = HiraganaDTWClassifier(templates_dir=templates_dir)

    @flask_app.route("/", methods=["GET"])
    def index() -> str:
        return render_template(
            "index.html",
            backend=ACTIVE_BACKEND,
            c_extension=HAS_C_EXTENSION,
            template_count=len(classifier.templates),
            enable_recorder=bool(flask_app.config["ENABLE_RECORDER"]),
        )

    @flask_app.route("/record", methods=["GET"])
    def record_page():
        if not flask_app.config["ENABLE_RECORDER"]:
            return (
                "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
                "<title>403 — Sample Recorder Disabled</title></head>"
                "<body style='font-family:system-ui,sans-serif;max-width:560px;margin:64px auto;padding:0 20px;'>"
                "<h1>403 Forbidden</h1>"
                "<p>The Sample Recorder is disabled in this public deployment "
                "(<code>ENABLE_RECORDER=false</code>).</p>"
                "<p><a href='/'>← Return to Live Demo</a></p></body></html>",
                403,
            )
        return render_template(
            "record.html",
            backend=ACTIVE_BACKEND,
            c_extension=HAS_C_EXTENSION,
        )

    @flask_app.route("/api/characters", methods=["GET"])
    def api_characters():
        samples_dir = Path(flask_app.config["TEST_SAMPLES_DIR"])
        counts = _count_samples_by_unicode(samples_dir)
        payload = [
            {
                "unicode": entry["unicode"],
                "char": entry["char"],
                "romaji": entry["romaji"],
                "sample_count": counts.get(entry["unicode"], 0),
            }
            for entry in hiragana_map
        ]
        return jsonify(payload)

    @flask_app.route("/api/predict", methods=["POST"])
    def api_predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return (
                jsonify({"status": "error", "message": "Invalid JSON request body."}),
                400,
            )

        try:
            strokes = _clean_raw_strokes(body.get("strokes"))
            k = int(body.get("k", 1))
            if k < 1:
                raise ValueError("'k' must be >= 1.")
        except (ValueError, TypeError) as err:
            return jsonify({"status": "error", "message": str(err)}), 400

        check_kakijun = bool(body.get("check_kakijun", True))
        force_order_check = bool(body.get("force_order_check", False))

        t0 = time.perf_counter()
        result = classifier.predict(
            strokes=strokes,
            k=k,
            check_kakijun=check_kakijun,
            force_order_check=force_order_check,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        result["latency_ms"] = latency_ms
        result["c_extension"] = HAS_C_EXTENSION
        return jsonify(result)

    @flask_app.route("/api/record", methods=["POST"])
    def api_record():
        if not flask_app.config["ENABLE_RECORDER"]:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Sample recorder is disabled in this deployment (ENABLE_RECORDER=false).",
                    }
                ),
                403,
            )

        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return (
                jsonify({"status": "error", "message": "Invalid JSON request body."}),
                400,
            )

        unicode_hex = str(body.get("unicode", "")).strip().lower()
        if unicode_hex not in valid_by_unicode:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Unknown Hiragana unicode: {unicode_hex!r}.",
                    }
                ),
                400,
            )

        canonical = valid_by_unicode[unicode_hex]
        romaji = canonical["romaji"]
        if not _ROMAJI_SAFE_RE.match(romaji):
            return (
                jsonify({"status": "error", "message": "Invalid romaji identifier."}),
                400,
            )

        try:
            strokes = _clean_raw_strokes(body.get("strokes"))
        except (ValueError, TypeError) as err:
            return jsonify({"status": "error", "message": str(err)}), 400

        author = str(body.get("author", "user")).strip() or "user"
        samples_dir = Path(flask_app.config["TEST_SAMPLES_DIR"])
        filepath = _next_sample_filepath(samples_dir, romaji)

        sample_doc = {
            "unicode": canonical["unicode"],
            "char": canonical["char"],
            "romaji": romaji,
            "source": "human",
            "author": author,
            "stroke_count": len(strokes),
            "strokes": strokes,
        }
        filepath.write_text(
            json.dumps(sample_doc, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        counts = _count_samples_by_unicode(samples_dir)
        try:
            rel_path = filepath.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel_path = filepath.as_posix()

        return jsonify(
            {
                "status": "saved",
                "filepath": rel_path,
                "sample_count_for_char": counts.get(unicode_hex, 1),
            }
        )

    return flask_app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
