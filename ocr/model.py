"""CRNN (CNN + BiLSTM + CTC) line recognizer for traditional Mongolian script."""
import torch
import torch.nn as nn


def block(i, o, pool):
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.MaxPool2d(pool) if pool else nn.Identity())


class CRNN(nn.Module):
    """Input: (B, 1, 48, W) -> logits (T=W/4, B, n_classes); class 0 = CTC blank."""

    def __init__(self, n_classes: int, hidden: int = 320):
        super().__init__()
        self.cnn = nn.Sequential(
            block(1, 64, (2, 2)),      # 24 x W/2
            block(64, 128, (2, 2)),    # 12 x W/4
            block(128, 256, (2, 1)),   # 6
            block(256, 384, (2, 1)),   # 3
            nn.Conv2d(384, 512, (3, 1), bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),  # 1
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, dropout=0.2)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)  # (T, B, C)
        f, _ = self.rnn(f)
        return self.fc(self.drop(f))


class Codec:
    def __init__(self, charset: str):
        self.chars = list(charset)
        self.idx = {c: i + 1 for i, c in enumerate(self.chars)}

    def encode(self, s: str):
        return [self.idx[c] for c in s if c in self.idx]

    def decode_greedy(self, ids):
        out, prev = [], 0
        for i in ids:
            if i != prev and i != 0:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)
