"""Vercel Serverless Function entrypoint for Hiragana DTW Recognizer."""

from __future__ import annotations

import os

# Disable Sample Recorder by default on Vercel's read-only serverless filesystem.
os.environ.setdefault("ENABLE_RECORDER", "false")

from app.demo import app  # noqa: E402, F401
