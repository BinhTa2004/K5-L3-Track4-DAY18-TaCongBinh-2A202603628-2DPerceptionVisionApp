"""Evaluate the frozen model once on test; export predictions, real errors and metrics."""
import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from .common import ROOT, CLASSES, Predictor, load_split, sha256, write_json
from .train import logits_for

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    args = ap.parse_args()
    if (args.out / "test-metrics.json").exists():
        raise SystemExit("Test already evaluated; for a fixed-model reproducibility check use --out runs/retest.")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    predictor = Predictor(args.models)
    assert sha256(args.dataset / "manifest.csv") == predictor.selection["manifest_sha256"]
    x, y, rows = load_split("test", args.dataset)
    probabilities = logits_for(predictor.model, x).softmax(1)
    confidence, predictions = probabilities.max(1)
    correct = predictions == y
    accepted = confidence >= predictor.threshold
    cm = torch.zeros(4, 4, dtype=torch.int64)
    for true, pred in zip(y.tolist(), predictions.tolist()):
        cm[true, pred] += 1
    per_class = []
    for i, name in enumerate(CLASSES):
        tp = int(cm[i, i])
        precision = tp / max(1, int(cm[:, i].sum()))
        recall = tp / int(cm[i].sum())
        per_class.append({"class": name, "precision": precision, "recall": recall,
                          "f1": 2 * precision * recall / max(1e-12, precision + recall),
                          "support": int(cm[i].sum())})
    timings = []
    with torch.inference_mode():
        for i in range(95):
            start = time.perf_counter()
            predictor.model(x[:1])
            elapsed = (time.perf_counter() - start) * 1000
            if i >= 15:
                timings.append(elapsed)
    output = []
    for i, r in enumerate(rows):
        output.append({"path": r["path"], "source": r["source"], "true": CLASSES[int(y[i])],
                       "predicted": CLASSES[int(predictions[i])], "confidence": float(confidence[i]),
                       "accepted": bool(accepted[i]), "correct": bool(correct[i])})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "test-predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    errors_dir = args.out / "errors"
    errors_dir.mkdir(exist_ok=True)
    errors = []
    error_indices = torch.where(~correct)[0].tolist()
    # Pick the first three by manifest order, not just visually convenient examples.
    for n, i in enumerate(error_indices[:3], 1):
        r = output[i]
        card = Image.new("RGB", (520, 280), "#f1f5f9")
        with Image.open(args.dataset / r["path"]) as image:
            card.paste(image.resize((224, 224)).convert("RGB"), (16, 34))
        draw = ImageDraw.Draw(card)
        draw.text((260, 55), f"True: {r['true']}", fill="#172b3a")
        draw.text((260, 85), f"Predicted: {r['predicted']}", fill="#b42318")
        draw.text((260, 115), f"Confidence: {r['confidence']:.3f}", fill="#172b3a")
        draw.text((260, 145), "Accepted" if r["accepted"] else "Needs review", fill="#172b3a")
        draw.text((16, 10), r["path"], fill="#172b3a")
        filename = f"error-{n:02d}.png"
        card.save(errors_dir / filename)
        errors.append({**r, "image": f"errors/{filename}"})
    write_json(args.out / "errors.json", errors)
    canvas = Image.new("RGB", (560, 330), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), "Confusion matrix: true rows / predicted columns", fill="#172b3a")
    for j, name in enumerate(CLASSES):
        draw.text((140 + j*100, 45), name, fill="#172b3a")
    for i, name in enumerate(CLASSES):
        draw.text((20, 85 + i*58), name, fill="#172b3a")
        for j in range(4):
            value = int(cm[i, j])
            color = (220-int(140*value/144), 245-int(60*value/144), 250)
            draw.rectangle((125+j*100, 70+i*58, 220+j*100, 122+i*58), fill=color)
            draw.text((165+j*100, 88+i*58), str(value), fill="#172b3a")
    canvas.save(args.out / "confusion-matrix.png")
    metrics = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_images": len(y), "test_sources": len({r["source"] for r in rows}),
        "accuracy": float(correct.float().mean()),
        "macro_f1": float(np.mean([r["f1"] for r in per_class])),
        "errors": len(error_indices), "accepted": int(accepted.sum()),
        "coverage": float(accepted.float().mean()),
        "accepted_accuracy": float(correct[accepted].float().mean()) if accepted.any() else None,
        "review": int((~accepted).sum()), "threshold": predictor.threshold,
        "confusion_matrix": cm.tolist(), "per_class": per_class,
        "latency_p50_ms": float(np.median(timings)), "latency_p95_ms": float(np.percentile(timings,95)),
        "checkpoint_sha256": predictor.selection["checkpoint_sha256"],
        "manifest_sha256": predictor.selection["manifest_sha256"],
        "selection_frozen_at_utc": predictor.selection["frozen_at_utc"],
        "prediction_sha256": sha256(args.out / "test-predictions.csv"), "torch": torch.__version__}
    write_json(args.out / "test-metrics.json", metrics)
    summary = (f"Kết quả test: Accuracy = {metrics['accuracy']:.6f}\n"
               f"Macro-F1 = {metrics['macro_f1']:.6f}\n"
               f"Test images = {len(y)}; errors = {len(error_indices)}\n"
               f"Threshold = {predictor.threshold}; coverage = {metrics['coverage']:.6f}\n"
               f"Accepted accuracy = {metrics['accepted_accuracy']}\n"
               f"Checkpoint SHA256 = {metrics['checkpoint_sha256']}\n"
               f"Frozen before evaluation: {metrics['selection_frozen_at_utc']}\n"
               "Full per-class metrics, confusion matrix and latency: docs/test-metrics.json\n")
    (args.out / "test-metrics.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
