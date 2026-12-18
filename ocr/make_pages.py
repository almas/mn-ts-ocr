#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ocr"))
import render


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50, help="number of pages")
    p.add_argument("--out", type=Path, default=ROOT / "data/pages", help="output directory")
    p.add_argument("--seed", type=int, default=1, help="random seed")
    p.add_argument("--src", type=Path, default=ROOT / "data/ocr_val.txt", help="source text")
    return p.parse_args()


def load_lines(src: Path) -> list[str]:
    try:
        text = src.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []

    lines = text.splitlines()
    lines = lines[1500:]
    return [ln for ln in lines if ln.split()]


def choose_font(text: str) -> str:
    fonts = render.fonts_for(text)
    if not fonts:
        fonts = render.FONTS
    if not fonts:
        raise RuntimeError("No Mongolian fonts available")

    paths = [f for f, _ in fonts]
    weights = [w for _, w in fonts]
    return random.choices(paths, weights)[0]


def fill_columns(words: list[str], ncols: int, limit: int) -> list[str]:
    cols: list[str] = []
    i = 0

    for _ in range(ncols):
        if i >= len(words):
            break

        col_words = [words[i]]
        i += 1

        while i < len(words):
            candidate = " ".join(col_words + [words[i]])
            if len(candidate) <= limit:
                col_words.append(words[i])
                i += 1
            else:
                break

        cols.append(" ".join(col_words))

    return cols


def rotate_page(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    M[0, 2] += (new_w - w) / 2.0
    M[1, 2] += (new_h - h) / 2.0

    return cv2.warpAffine(
        img,
        M,
        (new_w, new_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def degrade_page(page: np.ndarray) -> np.ndarray:
    if random.random() >= 0.7:
        return page

    sigma = random.uniform(0.3, 1.0)
    page = cv2.GaussianBlur(page, (0, 0), sigma)

    std = random.uniform(2.0, 10.0)
    page = np.clip(page.astype(np.float32) + np.random.randn(*page.shape) * std, 0, 255)
    page = page.astype(np.uint8)

    angle = random.uniform(-1.0, 1.0)
    page = rotate_page(page, angle)

    quality = random.randint(40, 90)
    ok, enc = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        page = cv2.imdecode(enc, 0)

    return page


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    lines = load_lines(args.src)
    if not lines:
        print(0)
        return

    random.shuffle(lines)

    args.out.mkdir(parents=True, exist_ok=True)

    line_idx = 0
    written = 0

    for i in range(args.n):
        ncols = random.randint(3, 10)
        limit = random.randint(20, 45)

        words: list[str] = []
        while len(words) < ncols:
            if line_idx >= len(lines):
                random.shuffle(lines)
                line_idx = 0

            words.extend(lines[line_idx].split())
            line_idx += 1

        columns = fill_columns(words, ncols, limit)
        if not columns:
            continue

        page_text = " ".join(columns)
        S = random.randint(28, 48)

        try:
            font = choose_font(page_text)
        except RuntimeError:
            print(written)
            return

        col_imgs = []
        for col in columns:
            img = render.render_text(col, font, S)
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            col_imgs.append(img)

        top = random.randint(30, 80)
        bottom = top
        left = random.randint(40, 100)
        right = random.randint(40, 100)
        gap = random.randint(int(0.4 * S), int(1.2 * S))

        max_h = max(img.shape[0] for img in col_imgs)
        sum_w = sum(img.shape[1] for img in col_imgs)

        page_h = top + max_h + bottom
        page_w = left + sum_w + gap * (len(col_imgs) - 1) + right

        page = np.full((page_h, page_w), 255, np.uint8)

        x = left
        for img in col_imgs:
            h, w = img.shape
            page[top:top + h, x:x + w] = img
            x += w + gap

        page = degrade_page(page)

        png_path = args.out / f"page_{i:04d}.png"
        txt_path = args.out / f"page_{i:04d}.txt"

        cv2.imwrite(str(png_path), page)
        txt_path.write_text("\n".join(columns) + "\n", encoding="utf-8")

        written += 1

    print(written)


if __name__ == "__main__":
    main()
