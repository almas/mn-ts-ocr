"""End-to-end page CER on synthetic pages (data/pages/*.png + .txt)."""
import glob, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ocr"))
import jiwer
from mnocr import OCR
ckpt = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "models/ocr/best.pt")
ocr = OCR(ckpt)
refs, hyps, ncol_ok = [], [], 0
files = sorted(glob.glob(str(ROOT / "data/pages/page_*.png")))
for f in files:
    ref = open(f[:-4] + ".txt").read().strip()
    out = ocr.read(f)
    ncol_ok += len(out["columns"]) == len(ref.split("\n"))
    refs.append(ref.replace("\n", " ")); hyps.append(out["text"].replace("\n", " "))
print(f"pages={len(files)} column-count correct={ncol_ok}/{len(files)} page CER={jiwer.cer(refs, hyps)*100:.2f}%")
