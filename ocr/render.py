"""Synthetic training images for traditional Mongolian script OCR.

A vertical column rotated 90° counter-clockwise reads left-to-right, which is
exactly how the font shapes the text horizontally. So the recognizer works on
horizontal line images of height H; ocr/mnocr.py rotates real columns first.
"""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
H = 48
FA = ROOT / "third_party/fonts/Mongolian-Hudum-Fonts-Archive"
FONTS = [
    ("/usr/share/fonts/truetype/noto/NotoSansMongolian-Regular.ttf", 3),
    (str(FA / "MongolQagan-Regular.ttf"), 1),
    (str(FA / "MongolTolbo.ttf"), 1),
    (str(FA / "MongolSudar.ttf"), 3),
]
FONTS = [(f, w) for f, w in FONTS if Path(f).exists()]
INVISIBLE = set("\u180B\u180C\u180D\u180E\u180F\u200C\u200D\u202F ")


@lru_cache(maxsize=None)
def _cmap(path: str) -> frozenset:
    from fontTools.ttLib import TTFont
    return frozenset(TTFont(path, fontNumber=0).getBestCmap())


def fonts_for(text: str):
    need = {ord(c) for c in text if c not in INVISIBLE}
    return [(f, w) for f, w in FONTS if need <= _cmap(f)]


@lru_cache(maxsize=256)
def _font(path: str, size: int):
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)


def render_text(text: str, font: str, size: int) -> np.ndarray:
    """Black-on-white uint8 rendering, cropped to the ink with a small margin."""
    ft = _font(font, size)
    l, t, r, b = ft.getbbox(text, language="mn", direction="ltr")
    pad = size // 2
    img = Image.new("L", (r - l + 2 * pad, max(b - t, size) + 2 * pad), 255)
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=ft, fill=0, language="mn", direction="ltr")
    a = np.asarray(img)
    ys, xs = np.where(a < 128)
    if len(ys) == 0:
        return a
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    m = int(size * random.uniform(0.05, 0.35))
    return a[max(0, y0 - m):y1 + m + 1, max(0, x0 - m):x1 + m + 1]


def _paper(h, w):
    base = random.uniform(150, 255)
    bg = np.full((h, w), base, np.float32)
    if random.random() < 0.5:  # low-frequency paper unevenness
        n = cv2.resize(np.random.rand(max(2, h // 16), max(2, w // 16)).astype(np.float32), (w, h))
        bg += (n - 0.5) * random.uniform(0, 60)
    if random.random() < 0.3:  # gradient / shadow
        g = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        bg -= g * random.uniform(0, 50) if random.random() < 0.5 else g[:, ::-1] * random.uniform(0, 50)
    return bg


def augment(a: np.ndarray) -> np.ndarray:
    ink = 1.0 - a.astype(np.float32) / 255.0  # 1 = ink
    # stroke weight
    r = random.random()
    if r < 0.25:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8), iterations=1)
    elif r < 0.4:
        ink = cv2.erode(ink, np.ones((2, 2), np.uint8), iterations=1)
    h, w = ink.shape
    # shear / small rotation (column slightly tilted on the scan)
    if random.random() < 0.5:
        sh = random.uniform(-0.15, 0.15)
        ang = random.uniform(-1.5, 1.5)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        M[0, 1] += sh
        ink = cv2.warpAffine(ink, M, (w, h), borderValue=0)
    # horizontal stretch = glyph length variation in the column direction
    if random.random() < 0.5:
        ink = cv2.resize(ink, (max(8, int(w * random.uniform(0.8, 1.25))), h))
    # elastic-ish wobble along the line
    if random.random() < 0.25:
        h, w = ink.shape
        amp = random.uniform(0.5, 2.5)
        dy = (np.sin(np.arange(w) / random.uniform(20, 80) + random.uniform(0, 6)) * amp).astype(np.float32)
        mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        ink = cv2.remap(ink, mx, my + dy[None, :], cv2.INTER_LINEAR, borderValue=0)
    h, w = ink.shape
    # fragments of neighbouring columns bleeding in at the top / bottom
    if random.random() < 0.3:
        band = random.randint(1, max(2, h // 8))
        frag = (np.random.rand(band, w) < 0.15).astype(np.float32)
        frag = cv2.dilate(frag, np.ones((2, 6), np.uint8))
        if random.random() < 0.5:
            ink[:band] = np.maximum(ink[:band], frag)
        else:
            ink[-band:] = np.maximum(ink[-band:], frag)
    bg = _paper(h, w)
    ink_lvl = random.uniform(0, min(110, bg.mean() - 40))
    img = bg * (1 - ink) + ink_lvl * ink
    if random.random() < 0.5:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), random.uniform(0.3, 1.2))
    if random.random() < 0.5:
        img += np.random.randn(h, w).astype(np.float32) * random.uniform(2, 14)
    if random.random() < 0.15:  # salt & pepper specks
        m = np.random.rand(h, w)
        img[m < 0.003] = 0
        img[m > 0.997] = 255
    img = np.clip(img, 0, 255).astype(np.uint8)
    if random.random() < 0.4:
        q = random.randint(25, 90)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 0)
    if random.random() < 0.2:  # low resolution scan
        s = random.uniform(0.4, 0.8)
        img = cv2.resize(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                         (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.1:
        img = 255 - img  # white text on dark
    return img


def to_height(img: np.ndarray, h: int = H, max_w: int = 2000) -> np.ndarray:
    w = max(8, int(round(img.shape[1] * h / img.shape[0])))
    return cv2.resize(img, (min(w, max_w), h), interpolation=cv2.INTER_AREA)


def sample(text: str, aug: bool = True) -> np.ndarray:
    fs = fonts_for(text) or FONTS
    font = random.choices([f for f, _ in fs], [w for _, w in fs])[0]
    a = render_text(text, font, random.randint(26, 64))
    a = augment(a) if aug else a
    return to_height(a)


if __name__ == "__main__":
    lines = open(ROOT / "data/ocr_val.txt").read().split("\n")[:8]
    ims = [sample(t) for t in lines]
    W = max(i.shape[1] for i in ims)
    grid = np.vstack([np.pad(i, ((4, 4), (0, W - i.shape[1])), constant_values=255) for i in ims])
    cv2.imwrite("/tmp/claude-1000/s/419484682563/scratchpad/aug.png", grid[:, :1400])
