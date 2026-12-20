#!/usr/bin/env python3
"""Small HTTP OCR service for blogmn.net /lang-tools.

POST /ocr with the image bytes as the body (X-OCR-Layout: page|column|line, default page).
The answer is JSON: {"text": "...", "columns": [...]}. GET /health answers {"ok": true}.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ocr"))

MAX_BYTES = 30 << 20
_ocr = None
_lock = threading.Lock()


def get_ocr():
    global _ocr
    if _ocr is None:
        from mnocr import OCR

        ckpt = os.environ.get("MN_OCR_MODEL", str(ROOT / "models/ocr/best.pt"))
        device = os.environ.get("MN_OCR_DEVICE") or None
        _ocr = OCR(ckpt=ckpt, device=device)
    return _ocr


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.split("?")[0] in ("/health", "/healthz"):
            self._json(200, {"ok": True})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.split("?")[0] not in ("/ocr", "/"):
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0:
            self._json(400, {"error": "empty body"})
            return
        if length > MAX_BYTES:
            self._json(413, {"error": "image too large"})
            return
        raw = self.rfile.read(length)
        layout = self.headers.get("X-OCR-Layout", "page")
        if layout not in ("page", "column", "line"):
            layout = "page"
        try:
            with tempfile.NamedTemporaryFile(suffix=".img") as f:
                f.write(raw)
                f.flush()
                with _lock:
                    result = get_ocr().read(f.name, layout=layout)
            self._json(200, {"text": result.get("text", ""), "columns": result.get("columns", [])})
        except Exception as exc:  # model missing, bad image, ...
            self._json(500, {"error": str(exc)})

    def log_message(self, fmt: str, *args) -> None:
        return


def main() -> None:
    host = os.environ.get("MN_OCR_HOST", "127.0.0.1")
    port = int(os.environ.get("MN_OCR_PORT", "7861"))
    print(f"mn-ts-ocr listening on http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
