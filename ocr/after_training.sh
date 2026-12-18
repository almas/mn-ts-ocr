#!/usr/bin/env bash
# wait for the OCR training process, then evaluate the best checkpoint
cd "$(dirname "$0")/.."
while pgrep -f "ocr/train.py --steps 60000" >/dev/null; do sleep 120; done
{ date; CUDA_VISIBLE_DEVICES=2 .venv/bin/python ocr/final_eval.py; CUDA_VISIBLE_DEVICES=2 .venv/bin/python ocr/eval_pages.py; } > logs/ocr_final_eval.txt 2>&1
