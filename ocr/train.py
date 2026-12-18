"""Train the CRNN on synthetic renders of real script text.

usage: CUDA_VISIBLE_DEVICES=2 python ocr/train.py --steps 80000
"""
import argparse, math, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ocr"))
import jiwer
from model import CRNN, Codec
from render import sample

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=80000)
ap.add_argument("--bs", type=int, default=96)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--workers", type=int, default=40)
ap.add_argument("--out", default=str(ROOT / "models/ocr"))
ap.add_argument("--resume", default="")
a = ap.parse_args()
Path(a.out).mkdir(parents=True, exist_ok=True)
charset = open(ROOT / "ocr/charset.txt").read()
codec = Codec(charset)
MAXW = 1600


def crop_words(line: str) -> str:
    """Random word span so lengths vary from one word to a full line."""
    w = line.split(" ")
    if len(w) > 1 and random.random() < 0.6:
        i = random.randrange(len(w)); j = random.randint(i + 1, len(w))
        line = " ".join(w[i:j])
    return line


class Synth(IterableDataset):
    def __init__(self, lines): self.lines = lines

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        random.seed((wi.id if wi else 0) * 7919 + int(time.time() * 1000) % 100000)
        np.random.seed(random.randrange(2**31))
        while True:
            t = crop_words(random.choice(self.lines))
            try:
                img = sample(t)
            except Exception:
                continue
            if img.shape[1] > MAXW or len(codec.encode(t)) * 4 > img.shape[1] // 4 * 4:
                continue
            yield img, t


def collate(batch):
    W = max(i.shape[1] for i, _ in batch); W = (W + 3) // 4 * 4
    x = np.stack([np.pad(i, ((0, 0), (0, W - i.shape[1])), mode="edge") for i, _ in batch])
    x = torch.from_numpy(x).float().div_(127.5).sub_(1).unsqueeze(1)
    tg = [codec.encode(t) for _, t in batch]
    return x, torch.tensor(sum(tg, []), dtype=torch.long), torch.tensor([len(t) for t in tg]), [t for _, t in batch]


def evaluate(model, val, dev):
    model.eval(); refs, hyps = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(val), 64):
            x, _, _, txt = collate(val[i:i + 64])
            ids = model(x.to(dev)).argmax(-1).T.cpu().numpy()
            hyps += [codec.decode_greedy(r) for r in ids]; refs += txt
    model.train()
    return jiwer.cer(refs, hyps), refs, hyps


def main():
    train = open(ROOT / "data/ocr_train.txt").read().strip().split("\n")
    vlines = open(ROOT / "data/ocr_val.txt").read().strip().split("\n")[:1500]
    random.seed(123); np.random.seed(123)
    val = [(sample(t), t) for t in vlines]
    val = [(i, t) for i, t in val if i.shape[1] <= MAXW]
    dev = "cuda"
    model = CRNN(len(charset) + 1).to(dev)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); step = ck["step"]
    ctc = nn.CTCLoss(zero_infinity=True)
    dl = DataLoader(Synth(train), batch_size=a.bs, num_workers=a.workers, collate_fn=collate,
                    prefetch_factor=4, persistent_workers=True)
    best, t0, run = 1.0, time.time(), 0.0
    for x, tg, tl, _ in dl:
        x = x.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(x)
        lp = lo.float().log_softmax(-1)
        il = torch.full((x.shape[0],), lp.shape[0], dtype=torch.long)
        loss = ctc(lp, tg, il, tl)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step(); step += 1
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 200 == 0:
            print(f"step {step} loss {run:.3f} lr {sched.get_last_lr()[0]:.2e} {(time.time()-t0)/200:.3f}s/it", flush=True); t0 = time.time()
        if step % 2000 == 0 or step == a.steps:
            cer, refs, hyps = evaluate(model, val, dev)
            print(f"== step {step} val CER {cer*100:.2f}%  e.g. {refs[0]} -> {hyps[0]}", flush=True)
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "step": step, "charset": charset, "cer": cer}
            torch.save(ck, f"{a.out}/last.pt")
            if cer < best:
                best = cer; torch.save({"model": model.state_dict(), "charset": charset, "cer": cer, "step": step}, f"{a.out}/best.pt")
        if step >= a.steps:
            break


if __name__ == "__main__":
    main()
