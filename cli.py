from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import argparse
import json


def cmd_ocr(args):
    from ocr.mnocr import OCR

    o = OCR(device="cpu" if args.cpu else None)
    multi = len(args.image) > 1

    for path in args.image:
        if multi:
            print(f"# {path}")

        r = o.read(path, layout=args.layout)

        if args.json:
            print(json.dumps(r, ensure_ascii=False))
        else:
            print(r["text"])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    ocr = sub.add_parser("ocr")
    ocr.add_argument("image", nargs="+")
    ocr.add_argument("--layout", default="page", choices=["page", "column", "line"])
    ocr.add_argument("--json", action="store_true")
    ocr.add_argument("--cpu", action="store_true")
    ocr.set_defaults(func=cmd_ocr)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
