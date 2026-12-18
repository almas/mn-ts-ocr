"""Line-level (raw vs lexicon-corrected) and page-level OCR evaluation."""
import random, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ocr"))
import jiwer, torch
from render import sample
from mnocr import OCR
ck = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "models/ocr/best.pt")
o = OCR(ck); print("checkpoint step", torch.load(ck, map_location="cpu")["step"])
lines = open(ROOT / "data/ocr_val.txt").read().split("\n")[1500:3000]
random.seed(5); np.random.seed(5)
hyp = [r[0] for r in o.recognize_lines([sample(t) for t in lines])]
cor = [o.corrector.text(h) for h in hyp]
print(f"augmented lines n={len(lines)}: CER raw {jiwer.cer(lines, hyp)*100:.2f}% -> corrected {jiwer.cer(lines, cor)*100:.2f}%; "
      f"WER raw {jiwer.wer(lines, hyp)*100:.2f}% -> corrected {jiwer.wer(lines, cor)*100:.2f}%")
random.seed(6); np.random.seed(6)
clean = [r[0] for r in o.recognize_lines([sample(t, aug=False) for t in lines[:500]])]
print(f"clean lines n=500: CER {jiwer.cer(lines[:500], [o.corrector.text(h) for h in clean])*100:.2f}%")
