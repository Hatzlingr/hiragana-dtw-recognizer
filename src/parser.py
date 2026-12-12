"""KanjiVG SVG auto-downloader and stroke-trajectory parser.

Downloads the 46 standard Gojuon Hiragana SVG files from KanjiVG and converts
each character's ordered Bezier stroke paths (``kvg:{unicode}-s*``) into a
clean JSON template under ``data/templates/{unicode}.json``.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from svgpathtools import parse_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAP_PATH = PROJECT_ROOT / "data" / "hiragana_map.json"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_TEMPLATES_DIR = PROJECT_ROOT / "data" / "templates"

KANJIVG_BASE_URL = (
    "https://raw.githubusercontent.com/KanjiVG/kanjivg/master/kanji/{unicode}.svg"
)
DEFAULT_SAMPLES_PER_STROKE = 64


def load_hiragana_map(map_path: Path = DEFAULT_MAP_PATH) -> list[dict[str, str]]:
    """Load and validate the 46-character Gojuon Hiragana map."""
    with map_path.open("r", encoding="utf-8") as f:
        entries: list[dict[str, str]] = json.load(f)

    for entry in entries:
        expected_hex = f"{ord(entry['char']):05x}"
        if entry["unicode"] != expected_hex:
            raise ValueError(
                f"Unicode mismatch for {entry['char']}: "
                f"got {entry['unicode']}, expected {expected_hex}"
            )
    return entries


def download_svg(
    unicode_hex: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
    timeout: float = 20.0,
    retries: int = 2,
) -> tuple[Path, bool]:
    """Download a single KanjiVG SVG if missing (or if ``force=True``).

    Returns:
        Tuple of ``(svg_path, was_downloaded)``.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    svg_path = raw_dir / f"{unicode_hex}.svg"

    if svg_path.exists() and not force:
        return svg_path, False

    url = KANJIVG_BASE_URL.format(unicode=unicode_hex)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "hiragana-dtw-recognizer/1.0"},
    )

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                svg_bytes = resp.read()
            svg_path.write_bytes(svg_bytes)
            return svg_path, True
        except (urllib.error.URLError, TimeoutError) as err:
            last_err = err
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Failed to download {url}: {last_err}") from last_err


def sample_svg_path(
    d_attr: str,
    num_samples: int = DEFAULT_SAMPLES_PER_STROKE,
) -> list[list[float]]:
    """Sample a KanjiVG SVG path ``d`` attribute into ``[x, y]`` coordinates."""
    path = parse_path(d_attr)
    if len(path) == 0:
        raise ValueError(f"Empty SVG path: {d_attr!r}")

    total_length = path.length()
    if total_length < 1e-9:
        z = path[0].start
        pt = [round(float(z.real), 4), round(float(z.imag), 4)]
        return [pt.copy() for _ in range(num_samples)]

    t_values = np.linspace(0.0, 1.0, num_samples)
    points: list[list[float]] = []
    for t in t_values:
        z = path.point(float(t))
        points.append([round(float(z.real), 4), round(float(z.imag), 4)])
    return points


def parse_kanjivg_svg(
    svg_path: Path,
    unicode_hex: str,
    num_samples: int = DEFAULT_SAMPLES_PER_STROKE,
) -> list[list[list[float]]]:
    """Extract ordered stroke trajectories from a KanjiVG SVG file.

    Selects only ``<path>`` elements inside ``kvg:StrokePaths_*`` whose ``id``
    starts with ``kvg:{unicode_hex}-s``, preserving official Japanese stroke
    order (kakijun).
    """
    tree = ET.parse(svg_path)
    root = tree.getroot()

    stroke_group = None
    for elem in root.iter():
        elem_id = elem.attrib.get("id", "")
        if elem_id.startswith("kvg:StrokePaths_"):
            stroke_group = elem
            break

    if stroke_group is None:
        raise ValueError(f"Missing kvg:StrokePaths_* group in {svg_path}")

    stroke_prefix = f"kvg:{unicode_hex}-s"
    strokes: list[list[list[float]]] = []

    for elem in stroke_group.iter():
        tag = elem.tag.split("}", 1)[-1]
        if tag != "path":
            continue
        elem_id = elem.attrib.get("id", "")
        if not elem_id.startswith(stroke_prefix):
            continue
        d_attr = elem.attrib.get("d", "").strip()
        if not d_attr:
            continue
        strokes.append(sample_svg_path(d_attr, num_samples=num_samples))

    if not strokes:
        raise ValueError(
            f"No stroke paths matching '{stroke_prefix}*' found in {svg_path}"
        )
    return strokes


def build_templates(
    map_path: Path = DEFAULT_MAP_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    num_samples: int = DEFAULT_SAMPLES_PER_STROKE,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download all 46 KanjiVG SVGs and write normalized JSON templates."""
    entries = load_hiragana_map(map_path)
    templates_dir.mkdir(parents=True, exist_ok=True)

    downloaded_count = 0
    skipped_count = 0
    generated_count = 0
    stroke_counts: dict[str, int] = {}

    for entry in entries:
        unicode_hex = entry["unicode"]
        char = entry["char"]
        romaji = entry["romaji"]

        svg_path, downloaded = download_svg(
            unicode_hex=unicode_hex,
            raw_dir=raw_dir,
            force=force_download,
        )
        if downloaded:
            downloaded_count += 1
        else:
            skipped_count += 1

        strokes = parse_kanjivg_svg(
            svg_path=svg_path,
            unicode_hex=unicode_hex,
            num_samples=num_samples,
        )

        template = {
            "unicode": unicode_hex,
            "char": char,
            "romaji": romaji,
            "source": "kanjivg",
            "stroke_count": len(strokes),
            "strokes": strokes,
        }

        out_path = templates_dir / f"{unicode_hex}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(template, f, ensure_ascii=False, indent=2)

        generated_count += 1
        stroke_counts[char] = len(strokes)

    return {
        "total_entries": len(entries),
        "downloaded": downloaded_count,
        "skipped": skipped_count,
        "generated": generated_count,
        "stroke_counts": stroke_counts,
    }


def main() -> None:
    """CLI entry point for downloading and parsing KanjiVG Hiragana templates."""
    parser = argparse.ArgumentParser(
        description="Download KanjiVG SVGs and generate Hiragana JSON templates."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download SVGs even if they already exist in data/raw/.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES_PER_STROKE,
        help=f"Number of sampled points per Bezier stroke (default: {DEFAULT_SAMPLES_PER_STROKE}).",
    )
    parser.add_argument(
        "--map",
        type=Path,
        default=DEFAULT_MAP_PATH,
        help="Path to hiragana_map.json.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory to store downloaded KanjiVG .svg files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_TEMPLATES_DIR,
        help="Directory to store generated template .json files.",
    )
    args = parser.parse_args()

    summary = build_templates(
        map_path=args.map,
        raw_dir=args.raw_dir,
        templates_dir=args.out_dir,
        num_samples=args.samples,
        force_download=args.force,
    )

    print(
        f"Completed: {summary['total_entries']} entries | "
        f"{summary['downloaded']} downloaded, {summary['skipped']} cached | "
        f"{summary['generated']} JSON templates written to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
