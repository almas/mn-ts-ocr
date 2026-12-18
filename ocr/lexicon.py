"""Lexicon post-correction for letters that look identical in print.

Many traditional-script letters share a glyph in some positions (o/u, ö/ü,
t/d, medial a/e, ...). The recognizer cannot always tell them apart, so each
OCR word is mapped to the most frequent real word with the same *skeleton*
(the word with look-alike letters merged).

build:  python ocr/lexicon.py build      (from FineWeb-2 und_Mong + corpora)
"""
from __future__ import annotations

import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEX = ROOT / "models/ocr/lexicon.json"
# look-alike groups -> one representative
SKEL = str.maketrans({
    "ᠤ": "ᠣ",  # u -> o
    "ᠦ": "ᠥ",  # ü -> ö
    "ᠳ": "ᠲ",  # d -> t
    "ᠡ": "ᠠ",  # e -> a
    "ᠢ": "ᠶ",  # i -> y (medial)
    "ᠬ": "ᠭ",  # q -> g
    "ᠴ": "ᠵ",  # č -> ǰ
    "᠋": None, "᠌": None, "᠍": None, "᠏": None,  # FVS: not drawn separately
})
WORD = re.compile(r"[ᠠ-ᢪ᠋-᠏‌‍]+")


def skeleton(w: str) -> str:
    return w.translate(SKEL)


def build():
    import pyarrow.parquet as pq, unicodedata
    cnt = Counter()
    t = pq.read_table(ROOT / "data/fineweb2/data/und_Mong/train/000_00000.parquet", columns=["text"])
    for doc in t.column("text").to_pylist():
        cnt.update(WORD.findall(unicodedata.normalize("NFC", doc)))
    for f in ["data/lyrics_script.txt", "data/prose_script.txt"]:
        cnt.update(WORD.findall(open(ROOT / f).read()))
    lex = {w: n for w, n in cnt.items() if n >= 3}
    LEX.parent.mkdir(parents=True, exist_ok=True)
    json.dump(lex, open(LEX, "w"), ensure_ascii=False)
    print(len(lex), "words, tokens:", sum(lex.values()))


class Corrector:
    def __init__(self, path: Path = LEX, ratio: float = 20.0):
        self.freq = json.load(open(path))
        self.by_skel = defaultdict(list)
        for w, n in self.freq.items():
            self.by_skel[skeleton(w)].append((n, w))
        for v in self.by_skel.values():
            v.sort(reverse=True)
        self.ratio = ratio

    def word(self, w: str) -> str:
        cands = self.by_skel.get(skeleton(w))
        if not cands:
            return w
        best_n, best = cands[0]
        own = self.freq.get(w, 0)
        return best if best != w and best_n > self.ratio * max(own, 1) else w

    def text(self, s: str) -> str:
        return WORD.sub(lambda m: self.word(m.group(0)), s)


if __name__ == "__main__" and sys.argv[1:] == ["build"]:
    build()
