"""Vercel Serverless Function entrypoint for Hiragana DTW Recognizer.

Wraps the Flask WSGI app with ``VercelPathMiddleware`` so requests rewritten by
``vercel.json`` to ``/api/index`` (with ``?__path=/...`` or Vercel proxy
headers) restore the original ``PATH_INFO`` before reaching Flask's router.
"""

from __future__ import annotations

import os
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode

# Disable Sample Recorder by default on Vercel's read-only serverless filesystem.
os.environ.setdefault("ENABLE_RECORDER", "false")

from app.demo import create_app  # noqa: E402

_INDEX_PREFIX = "/api/index"
_ORIGINAL_PATH_HEADERS = (
    "HTTP_X_FORWARDED_URI",
    "HTTP_X_ORIGINAL_URL",
    "HTTP_X_VERCEL_ORIGINAL_PATH",
    "HTTP_X_MATCHED_PATH",
)


class VercelPathMiddleware:
    """Restore original request ``PATH_INFO`` after Vercel ``/api/index`` rewrites."""

    def __init__(self, wsgi_app: Callable[..., Any]) -> None:
        self.wsgi_app = wsgi_app

    def __call__(self, environ: dict[str, Any], start_response: Callable[..., Any]):
        query_string = environ.get("QUERY_STRING", "")
        path_info = environ.get("PATH_INFO", "/")
        script_name = environ.get("SCRIPT_NAME", "")

        # 1. Prefer explicit `__path` query parameter injected by vercel.json rewrite.
        if "__path=" in query_string:
            pairs = parse_qsl(query_string, keep_blank_values=True)
            restored_path: str | None = None
            remaining: list[tuple[str, str]] = []
            for key, value in pairs:
                if key == "__path" and restored_path is None:
                    restored_path = value
                else:
                    remaining.append((key, value))

            if restored_path is not None:
                # Strip any nested query string if present in restored_path
                clean_path = restored_path.split("?", 1)[0]
                if not clean_path.startswith("/"):
                    clean_path = "/" + clean_path
                environ["PATH_INFO"] = clean_path
                environ["QUERY_STRING"] = urlencode(remaining)
                return self.wsgi_app(environ, start_response)

        # 2. Fallback when Vercel calls /api/index directly (or via header forwarding).
        if path_info == _INDEX_PREFIX or path_info.startswith(_INDEX_PREFIX + "/"):
            header_path: str | None = None
            for header_key in _ORIGINAL_PATH_HEADERS:
                raw_val = (environ.get(header_key) or "").strip()
                if raw_val and not raw_val.startswith(_INDEX_PREFIX):
                    header_path = raw_val.split("?", 1)[0]
                    break

            if header_path:
                environ["PATH_INFO"] = (
                    header_path if header_path.startswith("/") else "/" + header_path
                )
            else:
                suffix = path_info[len(_INDEX_PREFIX) :]
                environ["PATH_INFO"] = suffix if suffix else "/"
        elif script_name and path_info.startswith(script_name):
            stripped = path_info[len(script_name) :]
            environ["PATH_INFO"] = stripped if stripped else "/"

        return self.wsgi_app(environ, start_response)


app = create_app()
app.wsgi_app = VercelPathMiddleware(app.wsgi_app)  # type: ignore[assignment]
