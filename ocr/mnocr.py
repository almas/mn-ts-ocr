"""Traditional Mongolian script OCR: page -> columns -> text.

Columns are read left to right, each top to bottom. Each column crop is rotated
90° counter-clockwise and recognized by the CRNN (ocr/model.py).
"""
from __future__ import annotations

import os, sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ocr"))
from model import CRNN, Codec

H = 48
CKPT = os.environ.get("MN_OCR_MODEL", str(ROOT / "models/ocr/best.pt"))


def load_gray(src) -> np.ndarray:
    if isinstance(src, np.ndarray):
        img = src
    else:
        img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        if img.shape[2] == 4:  # transparent background -> white
            a = img[:, :, 3:4].astype(np.float32) / 255
            img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink mask (1 = ink), robust to uneven lighting; inverts light-on-dark pages."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    k = max(15, (min(gray.shape) // 20) | 1)
    bw = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, k, 12)
    if bw.mean() > 0.5:
        bw = 1 - bw
    return bw


def _runs(mask: np.ndarray, min_gap: int, min_len: int):
    """[start, end) runs of True in a 1-D mask, merging gaps shorter than min_gap."""
    runs, s = [], None
    for i, v in enumerate(np.append(mask, False)):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if runs and s - runs[-1][1] < min_gap:
                runs[-1] = (runs[-1][0], i)
            else:
                runs.append((s, i))
            s = None
    return [(a, b) for a, b in runs if b - a >= min_len]


def find_columns(bw: np.ndarray):
    """Boxes (x0, y0, x1, y1) of text columns in reading order."""
    h, w = bw.shape
    prof = bw.sum(0).astype(np.float32)
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    thr = max(1.0, 0.02 * prof.max())
    cols = _runs(prof > thr, min_gap=2, min_len=4)
    if not cols:
        return []
    widths = np.array([b - a for a, b in cols])
    cw = float(np.median(widths))
    boxes = []
    for x0, x1 in cols:
        # very wide run = two columns touching: split at profile minima
        n = int(round((x1 - x0) / cw)) if cw > 0 else 1
        parts = [(x0, x1)]
        if n >= 2 and (x1 - x0) > 1.6 * cw:
            seg = prof[x0:x1]
            cuts = sorted(x0 + int(np.argmin(seg[int(k * len(seg) / n - cw / 3):int(k * len(seg) / n + cw / 3)]))
                          + int(k * len(seg) / n - cw / 3) for k in range(1, n))
            edges = [x0] + cuts + [x1]
            parts = list(zip(edges[:-1], edges[1:]))
        for a, b in parts:
            rows = bw[:, a:b].sum(1) > 0
            # split a column into blocks at big vertical gaps (paragraph / layout breaks)
            for y0, y1 in _runs(rows, min_gap=int(max(cw, 8) * 2.5), min_len=3):
                if (y1 - y0) * (b - a) > 30:
                    boxes.append((a, y0, b, y1))
    return boxes


class OCR:
    def __init__(self, ckpt: str = CKPT, device: str | None = None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location=self.dev)
        self.codec = Codec(ck["charset"])
        self.model = CRNN(len(ck["charset"]) + 1).to(self.dev).eval()
        self.model.load_state_dict(ck["model"])
        self.corrector = None
        from lexicon import LEX, Corrector
        if LEX.exists():
            self.corrector = Corrector()

    def _prep(self, crop: np.ndarray) -> np.ndarray:
        line = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        w = max(8, int(round(line.shape[1] * H / line.shape[0])))
        return cv2.resize(line, (w, H), interpolation=cv2.INTER_AREA)

    @torch.no_grad()
    def recognize_lines(self, lines: list[np.ndarray]) -> list[tuple[str, float]]:
        """Horizontal line images (already rotated), any height -> (text, confidence)."""
        out = []
        order = sorted(range(len(lines)), key=lambda i: lines[i].shape[1])
        res = [None] * len(lines)
        for k in range(0, len(order), 32):
            idx = order[k:k + 32]
            ims = [lines[i] if lines[i].shape[0] == H else
                   cv2.resize(lines[i], (max(8, int(lines[i].shape[1] * H / lines[i].shape[0])), H)) for i in idx]
            W = (max(i.shape[1] for i in ims) + 3) // 4 * 4
            x = np.stack([np.pad(i, ((0, 0), (0, W - i.shape[1])), mode="edge") for i in ims])
            x = torch.from_numpy(x).float().div_(127.5).sub_(1).unsqueeze(1).to(self.dev)
            p = self.model(x).float().softmax(-1)
            conf, ids = p.max(-1)
            for j, i in enumerate(idx):
                t = ims[j].shape[1] // 4
                res[i] = (self.codec.decode_greedy(ids[:t, j].tolist()), float(conf[:t, j].mean()))
        return res

    def read(self, src, layout: str = "page", correct: bool = True) -> dict:
        """layout: page (vertical columns), column (one vertical column), line (horizontal)."""
        gray = load_gray(src)
        if layout == "line":
            boxes = [(0, 0, gray.shape[1], gray.shape[0])]
            lines = [gray]
        elif layout == "column":
            boxes = [(0, 0, gray.shape[1], gray.shape[0])]
            lines = [self._prep(gray)]
        else:
            bw = binarize(gray)
            boxes = find_columns(bw)
            lines = []
            for x0, y0, x1, y1 in boxes:
                m = max(2, (x1 - x0) // 6)
                lines.append(self._prep(gray[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]))
        res = self.recognize_lines(lines) if lines else []
        fix = self.corrector.text if (correct and self.corrector) else (lambda t: t)
        cols = [{"box": [int(v) for v in b], "text": fix(t), "raw": t, "conf": round(c, 3)}
                for b, (t, c) in zip(boxes, res)]
        return {"text": "\n".join(c["text"] for c in cols), "columns": cols}
