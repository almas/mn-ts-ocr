from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import os

import numpy as np
import torch
import cv2
import gradio as gr

_MODELS = {}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_ocr():
    key = ("ocr", "default")
    if key not in _MODELS:
        from ocr.mnocr import OCR

        dev = _device()
        _MODELS[key] = OCR(device="cpu" if dev == "cpu" else None)
    return _MODELS[key]


def _to_rgb_bgr(image):
    image = np.asarray(image)

    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 1:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        rgb = np.ascontiguousarray(image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    return rgb, bgr


def ocr_read(image, layout):
    if image is None:
        return "", None

    rgb, bgr = _to_rgb_bgr(image)

    o = _get_ocr()
    r = o.read(bgr, layout=layout)

    text = r.get("text") or ""
    annotated = rgb.copy()

    for col in r.get("columns") or []:
        box = col.get("box")
        if box and len(box) == 4:
            x0, y0, x1, y1 = map(int, box)
            cv2.rectangle(annotated, (x0, y0), (x1, y1), (255, 0, 0), 2)

    return text, annotated


css = """
.mongol textarea {writing-mode: vertical-lr; font-family: "Noto Sans Mongolian", sans-serif; font-size: 22px; height: 420px;}
"""

with gr.Blocks(
    title="Монгол бичиг OCR / Mongolian traditional-script OCR",
    css=css,
) as demo:
    gr.Markdown("# Монгол бичиг OCR / Mongolian traditional-script OCR")

    with gr.Tab("Монгол бичиг OCR"):
        ocr_image = gr.Image(type="numpy", label="Image")
        ocr_layout = gr.Radio(
            choices=["page", "column", "line"],
            value="page",
            label="Layout",
        )
        ocr_btn = gr.Button("Read")
        ocr_text = gr.Textbox(label="Text", lines=12, elem_classes=["mongol"])
        ocr_out = gr.Image(label="Boxes", type="numpy")

        ocr_btn.click(
            fn=ocr_read,
            inputs=[ocr_image, ocr_layout],
            outputs=[ocr_text, ocr_out],
        )


if __name__ == "__main__":
    host = os.environ.get("MN_HOST", "127.0.0.1")
    port = int(os.environ.get("MN_PORT", "7860"))
    demo.launch(server_name=host, server_port=port)
