# mn-ts-ocr: Mongolian Traditional Script OCR

Image of vertical traditional Mongolian script → Unicode text; page → columns → lines.

| What it does | Engine | Measured |
|---|---|---|
| Image of vertical traditional script → Unicode text; page → columns → lines | CRNN-CTC trained here on synthetic renders of 304k real lines + 207k-word lexicon correction | *training; final numbers below when done* |

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup.sh                 # downloads the OCR fonts
python cli.py ocr page.png            # --layout column|line, --json for boxes
python app.py                         # web UI on http://127.0.0.1:7860 (MN_HOST / MN_PORT)
```

Add `--cpu` to run without a GPU.

## How it works

A vertical column rotated 90° counter-clockwise reads left-to-right,
exactly as the font shapes text horizontally, so the recognizer is a horizontal
line model (height 48). `ocr/render.py` renders real text (FineWeb-2 web text in
Unicode script, song lyrics, novel prose converted with gege-converter) in 4
fonts with heavy augmentation: stroke weight, skew, wobble, paper texture,
neighbouring-column bleed, blur, noise, JPEG, low resolution, inversion. Pages
are binarized, columns found from the vertical ink profile (touching columns
split at profile minima, blocks split at large gaps), then read left to right.
Finally `ocr/lexicon.py` fixes letters that print identically in some positions
(o/u, ö/ü, t/d, medial a/e, …) by choosing the most frequent real word with the
same visual skeleton. Each column in `--json` output keeps the `raw` reading too.

## Evaluation

```bash
python ocr/make_pages.py --n 40                   # synthetic vertical pages + ground truth
python ocr/eval_pages.py models/ocr/best.pt       # end-to-end page CER
```

## Retraining the OCR

```bash
python ocr/corpus.py            # lines + charset from data/fineweb2 (hf download HuggingFaceFW/fineweb-2 --repo-type dataset --include "data/und_Mong/*")
python ocr/lexicon.py build
CUDA_VISIBLE_DEVICES=2 python ocr/train.py --steps 60000 --workers 72
```

## Known limits

OCR has only been measured on synthetic pages. Real scans (old books,
  handwriting, decorative fonts, Menksoft-era print) will score worse; two font
  families give limited style variety. More OFL fonts or a few hundred
  hand-checked real lines would help most.

## Licenses

| Component | License | Commercial use |
|---|---|---|
| This repo's code (see LICENSE) | MIT | yes |
| OCR training text: FineWeb-2 `und_Mong` | ODC-By 1.0 | yes (attribution); text is not redistributed |
| OCR fonts: Noto Sans Mongolian, Mongol Qagan/Tolbo/Sudar | OFL-1.1 | yes |
| gege-converter (Cyrillic → script, used for extra text) | MIT | yes |
