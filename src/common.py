"""Shared paths, preprocessing and inference contract."""
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("circle", "square", "triangle", "star")
NAMES = ("Hình tròn", "Hình vuông", "Tam giác", "Ngôi sao")
SIZE = 64

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def preprocess(image):
    image = ImageOps.exif_transpose(image)
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    background.alpha_composite(rgba)
    image = ImageOps.pad(background.convert("L"), (SIZE, SIZE),
                         method=Image.Resampling.LANCZOS, color=255)
    array = np.asarray(image, dtype=np.float32).copy() / 255
    return torch.from_numpy(array).unsqueeze(0).sub(0.5).div(0.5)

def load_rows(dataset=ROOT / "dataset"):
    import csv
    with (Path(dataset) / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def load_split(split, dataset=ROOT / "dataset"):
    rows = [row for row in load_rows(dataset) if row["split"] == split]
    if not rows:
        raise ValueError(f"Empty split: {split}")
    images = []
    for row in rows:
        with Image.open(Path(dataset) / row["path"]) as image:
            images.append(preprocess(image))
    return torch.stack(images), torch.tensor([int(r["label"]) for r in rows]), rows

def decide(probabilities, threshold):
    confidence, label = torch.as_tensor(probabilities).max(dim=-1)
    return [{"class": CLASSES[int(i)], "name": NAMES[int(i)],
             "confidence": round(float(p), 6), "accepted": float(p) >= threshold}
            for p, i in zip(confidence, label)]

def summarize(items):
    counts = {name: 0 for name in CLASSES}
    for item in items:
        if item["accepted"]:
            counts[item["class"]] += 1
    return {"counts": counts, "review": sum(not r["accepted"] for r in items),
            "total": len(items)}

def image_from_bytes(data):
    if len(data) > 5_000_000:
        raise ValueError("Ảnh vượt giới hạn 5 MB.")
    image = Image.open(io.BytesIO(data))
    if image.width * image.height > 16_000_000:
        raise ValueError("Ảnh vượt giới hạn 16 triệu pixel.")
    image.load()
    if float(preprocess(image).std()) < 0.01:
        raise ValueError("Ảnh gần như trống; hãy vẽ hoặc chọn một hình rõ nét.")
    return image

class Predictor:
    def __init__(self, model_dir=ROOT / "models"):
        from .model import ShapeCNN
        model_dir = Path(model_dir)
        self.selection = json.loads((model_dir / "selection.json").read_text(encoding="utf-8"))
        if sha256(model_dir / "final.pt") != self.selection["checkpoint_sha256"]:
            raise ValueError("Checkpoint differs from the frozen selection.")
        checkpoint = torch.load(model_dir / "final.pt", map_location="cpu", weights_only=True)
        self.model = ShapeCNN()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.threshold = self.selection["threshold"]

    @torch.inference_mode()
    def predict(self, images):
        x = torch.stack([preprocess(image) for image in images])
        probabilities = self.model(x).softmax(1)
        return decide(probabilities, self.threshold)
