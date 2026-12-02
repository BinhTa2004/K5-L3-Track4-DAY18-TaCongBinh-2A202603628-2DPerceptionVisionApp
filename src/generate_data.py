"""Generate balanced sources, assigning source splits BEFORE rendering."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from .common import ROOT, CLASSES, sha256, write_json

SEED = 20261202

def split_for(source):
    return "train" if source < 28 else "val" if source < 34 else "test"

def render(source, label, index):
    rng = np.random.default_rng(SEED + source * 100_003 + index * 101 + label * 1009)
    session = np.random.default_rng(SEED + source * 997)
    scale, side = 3, 192
    bg = int(session.integers(205, 256))
    fg = int(session.integers(15, 105))
    blur = float(session.uniform(0, 0.65))
    noise = float(session.uniform(1, 7))
    image = Image.new("L", (side, side), bg)
    draw = ImageDraw.Draw(image)
    cx, cy = rng.uniform(25, 39, 2) * scale
    radius = rng.uniform(17, 25) * scale
    angle = rng.uniform(0, 2 * math.pi)
    # Every source has every class with the same style distribution.
    filled = bool(rng.random() > 0.35)
    stroke = int(rng.integers(2, 5)) * scale
    if label == 0:
        aspect = rng.uniform(0.9, 1.1)
        box = (cx - radius, cy - radius * aspect, cx + radius, cy + radius * aspect)
        draw.ellipse(box, fill=fg if filled else None, outline=fg, width=stroke)
    else:
        n = {1: 4, 2: 3, 3: 10}[label]
        points = []
        for j in range(n):
            r = radius * (0.46 if label == 3 and j % 2 else 1.0)
            a = angle + 2 * math.pi * j / n
            points.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        if filled:
            draw.polygon(points, fill=fg)
        else:
            draw.line(points + points[:1], fill=fg, width=stroke, joint="curve")
    image = image.resize((64, 64), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(blur))
    array = np.asarray(image, dtype=np.float32)
    # A faint illumination gradient and independent sensor-like noise.
    gradient = np.linspace(-5, 5, 64)[None, :]
    array = np.clip(array + gradient + rng.normal(0, noise, (64, 64)), 0, 255).astype(np.uint8)
    return Image.fromarray(array), {"filled": int(filled), "blur": blur, "noise": noise,
                                    "rotation": float(angle), "background": bg, "foreground": fg}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT / "dataset")
    args = ap.parse_args()
    out = args.output
    if (out / "manifest.csv").exists():
        raise SystemExit("Dataset already exists; use --output with another directory to reproduce.")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    hashes = set()
    for source in range(40):
        split = split_for(source)
        for label, name in enumerate(CLASSES):
            for index in range(24):
                image, metadata = render(source, label, index)
                relative = f"images/{split}/s{source:02d}-{name}-{index:02d}.png"
                path = out / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path)
                digest = sha256(path)
                assert digest not in hashes, "Duplicate rendered image."
                hashes.add(digest)
                rows.append(dict(path=relative, source=f"s{source:02d}", split=split,
                                 label=label, class_name=name, sha256=digest, **metadata))
        print(f"Generated source {source:02d}: {split}", flush=True)
    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    source_plan = {f"s{i:02d}": split_for(i) for i in range(40)}
    write_json(out / "provenance.json", {
        "generator": "src/generate_data.py", "generator_sha256": sha256(Path(__file__)),
        "seed": SEED, "image_size": 64, "sources": source_plan,
        "per_source_per_class": 24, "classes": CLASSES, "external_images": 0,
        "label_method": "Exact geometric primitive used by the renderer.",
        "split_rule": "Source s00..s27 train; s28..s33 val; s34..s39 test; fixed before rendering."})
    print("Complete:", len(rows), "images; manifest SHA256", sha256(out / "manifest.csv"))

if __name__ == "__main__":
    main()
