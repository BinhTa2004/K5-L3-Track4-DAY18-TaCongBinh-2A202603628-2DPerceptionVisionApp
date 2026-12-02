"""CLI application: classify a batch, count accepted labels, export decisions."""
import argparse
import json
from pathlib import Path
from PIL import Image
import torch
from .common import Predictor, summarize

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path, nargs="+")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(4)
    predictor = Predictor()
    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(image.copy())
    decisions = predictor.predict(images)
    for decision, path in zip(decisions, args.images):
        decision["file"] = path.name
    result = {"threshold": predictor.threshold, "items": decisions, **summarize(decisions)}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)

if __name__ == "__main__":
    main()
